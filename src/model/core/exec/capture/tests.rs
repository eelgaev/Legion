use crate::ggml::Backend;
use crate::gguf::GgufFile;
use crate::model::core::{Executor, Group, Logits, Model, Pool, SeqInput};

use super::StateCapture;

const PROMPT: usize = 320;
const AT: usize = 128;

fn prompt() -> Vec<u32> {
    (0..PROMPT as u32).map(|i| 32 + (i * 13 + 7) % 90).collect()
}

/// The tiny qwen4exp (DeltaNet layers, the per-layer embedding's conv and n-gram history) on
/// the CPU: two sequence slots, two saved ones.
fn exec(gguf: &GgufFile) -> Executor {
    let mut b = Backend::cpu().unwrap();
    b.set_threads(1);
    b.set_use_ref(true);
    let host = b.buffer_type();
    let model = Model::load(gguf, |_| host).unwrap();
    Executor::new(model, b, 8, 2, 2).unwrap()
}

/// One prompt step of `prompt[from..to]` in `slot`: the last token's logits.
fn step(e: &mut Executor, slot: usize, prompt: &[u32], from: usize, to: usize) -> Vec<f32> {
    let blocks: Vec<u32> = (0..8).collect();
    let out = e
        .step(&[Group {
            slot,
            verify: false,
            seqs: vec![SeqInput {
                tokens: &prompt[from..to],
                n_past: from,
                blocks: &blocks,
                ring: 0,
                logits: Logits::Last,
                media: None,
                tree: None,
            }],
        }])
        .unwrap();
    out.rows.concat()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A state saved inside a prompt step: the step's logits are those of the same step without
/// it, and a prompt resumed from it gives the logits of a run whose step ended there (the
/// state the old save points copied) bit for bit.
#[test]
fn a_state_saved_inside_a_step_resumes_as_one_saved_at_a_step_end() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    crate::model::qwen4::tiny::write(&path, None, 5).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let prompt = prompt();

    let mut plain = exec(&gguf);
    let whole = step(&mut plain, 0, &prompt, 0, PROMPT);

    let mut cap = exec(&gguf);
    assert!(cap.can_capture_states());
    let asked = StateCapture {
        slot: 0,
        at: AT,
        saved: 1,
        between: false,
    };
    cap.set_state_captures(vec![asked]);
    let captured = step(&mut cap, 0, &prompt, 0, PROMPT);
    assert_eq!(cap.take_applied_captures(), [asked]);
    assert_eq!(bits(&captured), bits(&whole), "a capture changed the step");

    // The old way: a step ending at the point, then the rest.
    let mut cut = exec(&gguf);
    step(&mut cut, 0, &prompt, 0, AT);
    let reference = step(&mut cut, 0, &prompt, AT, PROMPT);

    // Resumed in the other slot from the saved state (the K/V of the first tokens is the
    // whole step's, in the same blocks).
    cap.copy_states(&[(Pool::Saved, 1, Pool::Seq, 1)]).unwrap();
    let resumed = step(&mut cap, 1, &prompt, AT, PROMPT);
    assert_eq!(bits(&resumed), bits(&reference), "resumed from the capture");
}

/// A point the step cannot split at (not a multiple of the alignment past the step's start) is
/// not taken, and the step runs as without it.
#[test]
fn an_unaligned_point_is_not_taken() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    crate::model::qwen4::tiny::write(&path, None, 5).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let prompt = prompt();
    let mut e = exec(&gguf);
    e.set_state_captures(vec![StateCapture {
        slot: 0,
        at: 100,
        saved: 0,
        between: false,
    }]);
    step(&mut e, 0, &prompt, 0, PROMPT);
    assert!(e.take_applied_captures().is_empty());
    // Requests last one step only.
    e.set_state_captures(vec![StateCapture {
        slot: 1,
        at: AT,
        saved: 0,
        between: false,
    }]);
    step(&mut e, 0, &prompt, 0, 64);
    assert!(e.take_applied_captures().is_empty());
}

/// #1434: states saved between the micro-chunks of one long step over two stages, alone and with
/// a decoding sequence riding ahead: the step's logits keep their bits, and each saved state is
/// the one a run whose steps end there has, on both stages.
#[test]
fn states_saved_between_micro_chunks_are_those_of_steps_that_end_there() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    crate::model::qwen4::tiny::write(&path, None, 5).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let prompt = prompt();
    let two = || {
        let cpu = || {
            let mut b = Backend::cpu().unwrap();
            b.set_threads(1);
            b.set_use_ref(true);
            b
        };
        let (b0, b1) = (cpu(), cpu());
        let host = b0.buffer_type();
        let model = Model::load(&gguf, |_| host).unwrap();
        let n = model.hp.n_layer;
        let mut e = Executor::new_staged(model, vec![(b0, 0..2), (b1, 2..n)], 16, 2, 2).unwrap();
        e.set_pipeline_micro(64);
        e.set_pipeline_riders(true);
        e
    };
    let blocks: Vec<u32> = (0..8).collect();
    let other: Vec<u32> = (8..16).collect();
    fn group<'a>(slot: usize, tokens: &'a [u32], n_past: usize, blocks: &'a [u32]) -> Group<'a> {
        Group {
            slot,
            verify: false,
            seqs: vec![SeqInput {
                tokens,
                n_past,
                blocks,
                ring: 0,
                logits: Logits::Last,
                media: None,
                tree: None,
            }],
        }
    }
    for rider in [false, true] {
        let groups = || {
            let mut g = Vec::new();
            if rider {
                g.push(group(0, &prompt[40..41], 40, &other));
            }
            g.push(group(1, &prompt, 0, &blocks));
            g
        };
        let warm = |e: &mut Executor| {
            if rider {
                e.step(&[group(0, &prompt[..40], 0, &other)]).unwrap();
            }
        };
        let mut plain = two();
        warm(&mut plain);
        let whole = plain.step(&groups()).unwrap().rows.concat();

        let mut e = two();
        warm(&mut e);
        assert_eq!(e.copy_points(&groups()), [64, 128, 192, 256]);
        let asked: Vec<StateCapture> = [(192, 0), (256, 1)]
            .map(|(at, saved)| StateCapture {
                slot: 1,
                at,
                saved,
                between: true,
            })
            .into();
        e.set_state_captures(asked.clone());
        let got = e.step(&groups()).unwrap().rows.concat();
        assert_eq!(e.take_applied_captures(), asked, "rider {rider}");
        assert_eq!(bits(&got), bits(&whole), "a save changed the step");

        let mut steps = two();
        for at in (0..256).step_by(64) {
            steps
                .step(&[group(1, &prompt[at..at + 64], at, &blocks)])
                .unwrap();
            if at + 64 >= 192 {
                let saved = (at + 64 - 192) / 64;
                assert_eq!(
                    e.state_digests(Pool::Saved, saved),
                    steps.state_digests(Pool::Seq, 1),
                    "after {} tokens, rider {rider}",
                    at + 64
                );
            }
        }
    }
}

/// #649: the same in a dataflow step (`--long-dataflow`) over two and three stages, with points
/// asked at an interval that is not the micro-chunk's: the step keeps its micro-chunks and its
/// logits' bits, and a prompt resumed from each state gives the reply of one read fresh in the
/// same chunks, its next tokens too.
#[test]
fn states_saved_in_a_dataflow_step_resume_as_a_fresh_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    crate::model::qwen4::tiny::write(&path, None, 5).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let prompt = prompt();
    let staged = |cuts: &[usize]| {
        let cpu = || {
            let mut b = Backend::cpu().unwrap();
            b.set_threads(1);
            b.set_use_ref(true);
            b
        };
        let first = cpu();
        let host = first.buffer_type();
        let model = Model::load(&gguf, |_| host).unwrap();
        let n = model.hp.n_layer;
        let mut stages = Vec::new();
        let mut from = 0;
        let mut b = Some(first);
        for &to in cuts.iter().chain([&n]) {
            stages.push((b.take().unwrap_or_else(cpu), from..to));
            from = to;
        }
        let mut e = Executor::new_staged(model, stages, 8, 2, 2).unwrap();
        e.set_pipeline_micro(64);
        e.set_dataflow(true);
        e
    };
    for cuts in [&[2][..], &[1, 2]] {
        let mut plain = staged(cuts);
        let whole = step(&mut plain, 0, &prompt, 0, PROMPT);

        let mut e = staged(cuts);
        assert!(!e.takes_prompt_cuts() && e.copies_past() == Some(64));
        let blocks: Vec<u32> = (0..8).collect();
        let starts = e.copy_points(&[Group {
            slot: 0,
            verify: false,
            seqs: vec![SeqInput {
                tokens: &prompt,
                n_past: 0,
                blocks: &blocks,
                ring: 0,
                logits: Logits::Last,
                media: None,
                tree: None,
            }],
        }]);
        assert_eq!(starts, [64, 128, 192, 256]);
        // A point every 96 tokens: 96, 192 and 288 go to 64, 192 and 256; two slots keep two.
        let points = crate::engine::saved_states::spaced_saves(&[96, 192, 288], &starts, 64);
        assert_eq!(points, [64, 192, 256]);
        let asked: Vec<StateCapture> = (points[1..].iter().enumerate())
            .map(|(saved, &at)| StateCapture {
                slot: 0,
                at,
                saved,
                between: true,
            })
            .collect();
        e.set_state_captures(asked.clone());
        let got = step(&mut e, 0, &prompt, 0, PROMPT);
        assert_eq!(e.take_applied_captures(), asked);
        assert_eq!(bits(&got), bits(&whole), "a save changed the step");

        for c in asked {
            e.copy_states(&[(Pool::Saved, c.saved, Pool::Seq, 1)])
                .unwrap();
            let resumed = step(&mut e, 1, &prompt, c.at, PROMPT);
            assert_eq!(bits(&resumed), bits(&whole), "resumed after {}", c.at);
            assert_eq!(
                e.state_digests(Pool::Seq, 1),
                plain.state_digests(Pool::Seq, 0),
                "the state after the prompt, resumed after {}",
                c.at
            );
        }
    }
}
