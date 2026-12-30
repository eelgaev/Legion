use super::*;
use crate::ggml::Backend;
use crate::gguf::GgufFile;
use crate::model::core::cvec::{ControlVector, Options};
use crate::model::core::tree::TreeRows;
use crate::model::core::{
    Attention, Executor, ImageSpan, KvRing, Media, Model, SeqInput, StepOutput, batch_shape,
};
use crate::model::gemma4::tiny;

/// The tiny model's layers, and the first that reads another's cache.
const N_LAYER: usize = tiny::PATTERN.len();
const FIRST: usize = N_LAYER - tiny::SHARED;
/// KV blocks (64 positions) of each sequence.
const BLOCKS: usize = 7;

/// A sequence's part of a step: its number, its tokens, the logits asked for.
type Part = (usize, usize, Logits);
/// A group: whether it verifies, its sequences (consecutive numbers).
type Parts = (bool, Vec<Part>);

/// Prompt group of one sequence.
fn chunk(seq: usize, n: usize, logits: Logits) -> Parts {
    (false, vec![(seq, n, logits)])
}

/// Decode group of the sequences `seqs`.
fn decode(seqs: std::ops::Range<usize>) -> Parts {
    (false, seqs.map(|s| (s, 1, Logits::Last)).collect())
}

fn token(seq: usize, pos: usize) -> u32 {
    ((pos * 7 + seq * 11 + 3) % 50) as u32
}

/// How a run is set up beside its steps.
#[derive(Clone, Default)]
struct Setup {
    paged: bool,
    /// Rings of this many positions for the sliding-window caches, cells gathered.
    ring: Option<usize>,
    /// Captured layers.
    hidden: Vec<usize>,
    /// The MTP assistant drafts.
    mtp: bool,
    /// A control vector in every layer, and each sequence's factor.
    steer: Vec<f32>,
    /// Sequence 0 has an image of 3 x 4 tokens from position 5.
    image: bool,
}

struct Files {
    dir: tempfile::TempDir,
    model: GgufFile,
    assistant: GgufFile,
}

fn files() -> Files {
    let dir = tempfile::tempdir().unwrap();
    let (m, a) = (dir.path().join("m.gguf"), dir.path().join("a.gguf"));
    tiny::write(&m, 3).unwrap();
    tiny::write_assistant(&a, 5).unwrap();
    Files {
        model: GgufFile::open(&m).unwrap(),
        assistant: GgufFile::open(&a).unwrap(),
        dir,
    }
}

fn executor(f: &Files, setup: &Setup) -> Executor {
    let mut b = Backend::cpu().unwrap();
    b.set_threads(1);
    let mut m = Model::load(&f.model, |_| b.buffer_type()).unwrap();
    if setup.mtp {
        m.load_mtp(&f.assistant, |_| b.buffer_type()).unwrap();
    }
    if !setup.steer.is_empty() {
        let path = f.dir.path().join("v.gguf");
        let mut w = crate::gguf::GgufWriter::new();
        let text = |s: &str| crate::gguf::Value::String(s.into());
        w.set("general.architecture", &text("controlvector"))
            .unwrap();
        w.set("controlvector.mode_hint", &text("project")).unwrap();
        let e = m.hp.n_embd as usize;
        for il in 0..N_LAYER {
            let v: Vec<f32> = (0..e).map(|i| ((i * (il + 3)) % 7) as f32 - 3.0).collect();
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let bytes: Vec<u8> = v.iter().flat_map(|x| (x / n).to_le_bytes()).collect();
            let name = format!("direction.{il}");
            w.add_tensor(&name, crate::ggml::types::F32, &[e as i64], &bytes)
                .unwrap();
        }
        w.write(&path).unwrap();
        let options = Options {
            path,
            scale: 1.0,
            layers: None,
            mode: None,
            default_on: false,
            override_weights: false,
        };
        let v = ControlVector::open(&options, &m.hp, "gemma4").unwrap();
        m.set_control_vector(Some(&v)).unwrap();
    }
    m.set_cell_gather(setup.ring.is_some());
    let ring = setup
        .ring
        .map(|n| KvRing::for_window(tiny::WINDOW as usize, n, 4));
    let stage = vec![(b, 0..N_LAYER)];
    let mut exec =
        Executor::new_staged_ring(m, stage, 4 * BLOCKS, 4, 0, ring, Default::default()).unwrap();
    exec.set_attention(match setup.paged {
        true => Attention::Paged,
        false => Attention::Gather,
    });
    exec.enable_spec(4).unwrap();
    if setup.mtp {
        exec.enable_mtp().unwrap();
    }
    exec.capture_hidden(setup.hidden.clone());
    for (slot, &c) in setup.steer.iter().enumerate() {
        exec.set_steer(slot, c);
    }
    exec
}

/// The outputs of `steps`, one after another; with the rows left out (`on`) or not. Also how
/// many rows the top layers of each step ran on (`None`: all of them).
fn run(
    f: &Files,
    setup: &Setup,
    steps: &[Vec<Parts>],
    on: bool,
) -> Vec<(StepOutput, Option<usize>)> {
    let mut exec = executor(f, setup);
    exec.set_reader_rows(on);
    let n_embd = exec.model().hp.n_embd as usize;
    let rows: Vec<f32> = (0..12 * n_embd)
        .map(|i| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0)
        .collect();
    let span = ImageSpan {
        start: 5,
        nx: 3,
        ny: 4,
        rows: rows.into(),
    };
    let media = Media::sequential(vec![span], n_embd);
    let blocks: Vec<Vec<u32>> = (0..4)
        .map(|s| (s * BLOCKS..(s + 1) * BLOCKS).map(|b| b as u32).collect())
        .collect();
    let text: Vec<Vec<u32>> = (0..4)
        .map(|s| (0..BLOCKS * 64).map(|p| token(s, p)).collect())
        .collect();
    let mut past = [0usize; 4];
    let mut out = Vec::new();
    for step in steps {
        let groups: Vec<Group<'_>> = (step.iter())
            .map(|(verify, seqs)| Group {
                slot: seqs[0].0,
                verify: *verify,
                seqs: (seqs.iter())
                    .map(|&(s, n, logits)| SeqInput {
                        tokens: &text[s][past[s]..past[s] + n],
                        n_past: past[s],
                        blocks: &blocks[s],
                        ring: s,
                        logits,
                        media: (setup.image && s == 0).then_some(&media),
                        tree: None,
                    })
                    .collect(),
            })
            .collect();
        let table = setup.paged.then_some(BLOCKS);
        let shape = exec.with_reader_rows(batch_shape(&groups, table, None), &groups, 1);
        let top = upper(&shape).map(Upper::n);
        let r = exec.step(&groups).unwrap();
        for g in &groups {
            if g.verify {
                let kept = g.seqs.iter().enumerate();
                let kept: Vec<_> = kept.map(|(i, s)| (g.slot + i, s.tokens.len())).collect();
                exec.commit(&kept).unwrap();
            }
        }
        for &(s, n, _) in step.iter().flat_map(|(_, seqs)| seqs) {
            past[s] += n;
        }
        out.push((r, top));
    }
    out
}

/// The largest difference of two rows, relative to the first's largest value (at least 1).
fn apart(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = a.iter().fold(1f32, |m, v| m.max(v.abs()));
    (a.iter().zip(b)).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

/// Whether every logits row of `steps` is the same with rows left out and without: bit for bit
/// (`exact`), or within rounding. The two runs' outputs, for more checks.
///
/// Rounding: a top layer that runs on one row multiplies its matrices by ggml's dot products,
/// on two or more by llamafile's `sgemm`, which adds the same products up in another order. So a
/// step whose top part has at least two rows gives the same bits, and one with a single row
/// those of a one-token step.
#[track_caller]
fn same(
    f: &Files,
    setup: &Setup,
    steps: &[Vec<Parts>],
    top: &[Option<usize>],
    exact: bool,
) -> [Vec<StepOutput>; 2] {
    let (all, some) = (run(f, setup, steps, false), run(f, setup, steps, true));
    assert!(all.iter().all(|(_, top)| top.is_none()));
    let tops: Vec<_> = some.iter().map(|(_, top)| *top).collect();
    assert_eq!(tops, top, "rows of the top layers");
    for (i, ((a, _), (b, _))) in all.iter().zip(&some).enumerate() {
        assert_eq!(a.argmax, b.argmax, "step {i}");
        assert_eq!(a.rows.len(), b.rows.len(), "step {i}");
        for (r, (x, y)) in a.rows.iter().zip(&b.rows).enumerate() {
            let d = apart(x, y);
            assert!(d <= if exact { 0.0 } else { 1e-4 }, "step {i} row {r}: {d}");
        }
    }
    [all, some].map(|v| v.into_iter().map(|(o, _)| o).collect())
}

/// Every way attention reads the caches.
fn attentions() -> [Setup; 4] {
    let plain = Setup::default();
    let paged = Setup {
        paged: true,
        ..plain.clone()
    };
    let ring = Setup {
        ring: Some(64),
        ..plain.clone()
    };
    let paged_ring = Setup {
        ring: Some(64),
        ..paged.clone()
    };
    [plain, paged, ring, paged_ring]
}

#[test]
fn a_prompts_last_row_as_before() {
    let f = files();
    for s in attentions() {
        // One chunk, then decode steps, which have no rows to leave out.
        let steps = [
            vec![chunk(0, 40, Logits::Last)],
            vec![decode(0..1)],
            vec![decode(0..1)],
        ];
        same(&f, &s, &steps, &[Some(1), None, None], false);
        // Its last two rows: `sgemm` either way.
        let steps = [vec![chunk(0, 40, Logits::Tail(2))], vec![decode(0..1)]];
        same(&f, &s, &steps, &[Some(2), None], true);
    }
}

#[test]
fn chunks_without_readers_fill_the_same_caches() {
    let f = files();
    for s in attentions() {
        // 200 positions: past the window of 8 and round the rings.
        let mut steps = vec![vec![chunk(0, 48, Logits::None)]; 4];
        steps.push(vec![chunk(0, 8, Logits::All)]);
        steps.push(vec![decode(0..1)]);
        let top = [Some(0), Some(0), Some(0), Some(0), None, None];
        same(&f, &s, &steps, &top, true);
    }
}

#[test]
fn several_chats_in_a_step() {
    let f = files();
    for s in attentions() {
        let steps = [
            // Rows of the middle and the last sequence of a group, and of a group of its own.
            vec![
                (
                    false,
                    vec![
                        (0, 20, Logits::None),
                        (1, 20, Logits::Tail(3)),
                        (2, 20, Logits::Tail(3)),
                    ],
                ),
                chunk(3, 33, Logits::Last),
            ],
            // A chunk nothing reads beside decoding chats, before and behind them.
            vec![chunk(0, 30, Logits::None), decode(1..4)],
            vec![decode(1..4), chunk(0, 30, Logits::Greedy)],
            vec![decode(0..4)],
        ];
        same(&f, &s, &steps, &[Some(7), Some(3), Some(4), None], true);
    }
}

#[test]
fn verify_groups_stay_whole() {
    let f = files();
    for s in attentions() {
        let steps = [
            vec![chunk(0, 20, Logits::Tail(2)), chunk(1, 9, Logits::None)],
            // Three real tokens of four, beside a chunk.
            vec![
                (true, vec![(0, 4, Logits::First(3))]),
                chunk(1, 25, Logits::Last),
            ],
            vec![(
                true,
                vec![(0, 4, Logits::First(4)), (1, 4, Logits::First(2))],
            )],
        ];
        same(&f, &s, &steps, &[Some(2), Some(5), None], true);
    }
}

/// A prompt scored from its middle on (prompt log probabilities), also with so long a tail that
/// its logits are computed apart from the step.
#[test]
fn scored_tails() {
    let f = files();
    for s in attentions() {
        let steps = [
            vec![chunk(0, 40, Logits::None)],
            vec![chunk(0, 40, Logits::Tail(30))],
            vec![chunk(0, 40, Logits::Tail(40))],
        ];
        same(&f, &s, &steps, &[Some(0), Some(30), None], true);
        let steps = [vec![
            chunk(0, 120, Logits::Tail(super::super::TAIL_PIECE + 6)),
            chunk(1, 20, Logits::Last),
        ]];
        let n = super::super::TAIL_PIECE + 7;
        same(&f, &s, &steps, &[Some(n)], true);
    }
}

/// DFlash takes every row of the layers it captures: only the layers above them leave rows out.
#[test]
fn a_drafters_captured_rows_are_all_there() {
    let f = files();
    let steps = [
        vec![chunk(0, 30, Logits::None)],
        vec![chunk(0, 30, Logits::Tail(2)), chunk(1, 12, Logits::None)],
    ];
    for (hidden, top) in [
        (vec![1, 2], [Some(0), Some(2)]),
        (vec![1, FIRST], [Some(0), Some(2)]),
        // The last layer, for no head that says it reads the last rows only.
        (vec![1, N_LAYER - 1], [None, None]),
    ] {
        let s = Setup {
            hidden: hidden.clone(),
            ..Default::default()
        };
        let [all, some] = same(&f, &s, &steps, &top, true);
        for (a, b) in all.iter().zip(&some) {
            assert_eq!(b.hidden.len(), hidden.len());
            assert!(a.hidden == b.hidden, "captured {hidden:?}");
        }
    }
}

/// The MTP assistant reads one residual row of a sequence, the last one kept: at its place in the
/// step's rows, whatever the step leaves out.
#[test]
fn the_assistants_rows_are_at_their_places() {
    let f = files();
    let s = Setup {
        hidden: vec![N_LAYER - 1],
        mtp: true,
        ..Default::default()
    };
    let steps = [
        vec![chunk(0, 30, Logits::None)],
        vec![chunk(0, 30, Logits::Last), chunk(1, 12, Logits::Last)],
        vec![
            decode(0..1),
            chunk(2, 16, Logits::None),
            chunk(1, 7, Logits::Last),
        ],
    ];
    let [all, some] = same(&f, &s, &steps, &[Some(0), Some(2), Some(2)], true);
    let width = all[0].hidden[0].len() / 30;
    assert!(some[0].hidden[0].is_empty());
    for (step, rows) in [(1, vec![29, 41]), (2, vec![0, 23])] {
        let (a, b) = (&all[step].hidden[0], &some[step].hidden[0]);
        assert_eq!(a.len(), b.len());
        for r in rows {
            let at = r * width..(r + 1) * width;
            assert!(a[at.clone()] == b[at], "step {step} row {r}");
        }
    }
}

/// A step of `tokens` of sequence 0.
fn alone<'a>(
    blocks: &'a [u32],
    tokens: &'a [u32],
    n_past: usize,
    logits: Logits,
) -> [Group<'a>; 1] {
    [Group {
        slot: 0,
        verify: false,
        seqs: vec![SeqInput {
            tokens,
            n_past,
            blocks,
            ring: 0,
            logits,
            media: None,
            tree: None,
        }],
    }]
}

/// The assistant's drafts after a prompt whose top layers ran on its last row.
#[test]
fn the_assistant_drafts_the_same() {
    let f = files();
    let setup = Setup {
        hidden: vec![N_LAYER - 1],
        mtp: true,
        ..Default::default()
    };
    let blocks: Vec<u32> = (0..BLOCKS as u32).collect();
    let drafts = |on: bool| {
        let mut exec = executor(&f, &setup);
        exec.set_reader_rows(on);
        let prompt: Vec<u32> = (0..50).map(|p| token(0, p)).collect();
        exec.step(&alone(&blocks, &prompt[..30], 0, Logits::None))
            .unwrap();
        let r = exec
            .step(&alone(&blocks, &prompt[30..], 30, Logits::Last))
            .unwrap();
        let mut h = r.hidden[0][19 * exec.mtp_width()..].to_vec();
        let mut t = vec![r.argmax[0]];
        for _ in 0..4 {
            let last = [*t.last().unwrap()];
            let d = exec
                .mtp_step(&alone(&blocks, &last, 50, Logits::Last), &h)
                .unwrap();
            t.push(d.argmax[0]);
            h = d.hidden.clone();
        }
        t
    };
    assert_eq!(drafts(true), drafts(false));
}

/// A control vector steers the layers below and above, each sequence by its own factor.
#[test]
fn steered_sequences() {
    let f = files();
    for mut s in attentions() {
        s.steer = vec![1.0, 0.0, 0.5, 0.0];
        let steps = [
            vec![
                (
                    false,
                    vec![
                        (0, 20, Logits::None),
                        (1, 20, Logits::Last),
                        (2, 20, Logits::Last),
                    ],
                ),
                chunk(3, 20, Logits::Tail(2)),
            ],
            vec![decode(1..4), chunk(0, 24, Logits::Tail(2))],
        ];
        let [_, steered] = same(&f, &s, &steps, &[Some(4), Some(5)], true);
        s.steer = Vec::new();
        let plain = run(&f, &s, &steps, true);
        assert!(apart(&steered[0].rows[1], &plain[0].0.rows[1]) > 1e-3);
    }
}

#[test]
fn picture_rows() {
    let f = files();
    for mut s in attentions() {
        s.image = true;
        let steps = [
            // The picture ends the first chunk; the second reads it.
            vec![chunk(0, 17, Logits::Tail(3))],
            vec![chunk(0, 20, Logits::None)],
            vec![chunk(0, 6, Logits::Tail(2))],
        ];
        let [_, with] = same(&f, &s, &steps, &[Some(3), Some(0), Some(2)], true);
        s.image = false;
        let without = run(&f, &s, &steps, true);
        assert!(apart(&with[2].rows[1], &without[2].0.rows[1]) > 1e-3);
    }
}

/// The part's groups and rows, without a model.
#[test]
fn parts_of_a_step() {
    let toks = [0u32; 40];
    let blocks = [0u32];
    let line = TreeRows::line(4).unwrap();
    let seq = |n: usize, n_past, logits, tree| SeqInput {
        tokens: &toks[..n],
        n_past,
        blocks: &blocks,
        ring: 0,
        logits,
        media: None,
        tree,
    };
    let group = |slot, verify, seqs| Group { slot, seqs, verify };
    let groups = [
        group(
            0,
            false,
            vec![
                seq(10, 0, Logits::Last, None),
                seq(10, 5, Logits::None, None),
                seq(10, 6, Logits::Tail(2), None),
                seq(10, 7, Logits::Tail(2), None),
            ],
        ),
        group(4, true, vec![seq(4, 9, Logits::First(2), Some(&line))]),
        // Rows from the front: kept whole.
        group(5, false, vec![seq(6, 0, Logits::First(2), None)]),
        group(6, false, vec![seq(8, 0, Logits::None, None)]),
    ];
    let shape = || batch_shape(&groups, Some(1), None);
    let part = |first, hidden: &[usize], head| {
        let s = with_upper(shape(), &groups, first, 7, hidden, head);
        assert!(s[1..].iter().all(|g| g.upper.is_none()));
        upper(&s).cloned()
    };
    let u = part(Some(4), &[], false).unwrap();
    assert_eq!((u.from, u.n(), u.last_hidden), (4, 15, false));
    let rows: Vec<i32> = [9, 28, 29, 38, 39].into_iter().chain(40..50).collect();
    assert_eq!(u.rows(&shape()), rows);
    let cut = u.cut(&groups);
    let brief: Vec<_> = (cut.iter())
        .map(|g| {
            (
                g.slot,
                g.seqs.len(),
                g.seqs[0].tokens.len(),
                g.seqs[0].n_past,
            )
        })
        .collect();
    assert_eq!(
        brief,
        [(0, 1, 1, 9), (2, 2, 2, 14), (4, 1, 4, 9), (5, 1, 6, 0)]
    );
    assert!(cut[2].seqs[0].tree.is_some());
    // The keys of the groups are those their data asks for.
    for (a, b) in batch_shape(&cut, Some(1), None).iter().zip(&u.groups) {
        assert_eq!(a, b);
    }
    // Captured rows go back to their places.
    let part_rows: Vec<f32> = (0..30).map(|x| x as f32 + 1.0).collect();
    let all = u.spread(&shape(), &part_rows);
    assert_eq!(all.len(), 58 * 2);
    assert_eq!((all[18], all[19], all[56]), (1.0, 2.0, 3.0));
    assert_eq!(all.iter().filter(|&&x| x != 0.0).count(), 30);

    // A drafter's captures raise the first layer, up to none left.
    assert_eq!(part(Some(4), &[1, 5], false).unwrap().from, 6);
    assert_eq!(part(Some(4), &[6], false), None);
    let head = part(Some(4), &[6], true).unwrap();
    assert_eq!((head.from, head.last_hidden), (4, true));
    assert_eq!(part(Some(4), &[2, 6], true), None);
    // No such layers (26B-A4B, 31B).
    assert_eq!(part(None, &[], false), None);
}

/// Models whose layers all keep a cache of their own have nothing to leave out.
#[test]
fn only_models_with_shared_caches() {
    let f = files();
    let hp = crate::model::core::Hparams::from_gguf(&f.model).unwrap();
    assert_eq!(hp.arch.reader_layers(&hp), Some(FIRST));
    let path = f.dir.path().join("n.gguf");
    crate::model::muse::tiny::write(&path, 3).unwrap();
    let hp = crate::model::core::Hparams::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
    assert_eq!(hp.arch.reader_layers(&hp), None);
}

#[test]
fn the_switch() {
    assert!(on_of(None) && on_of(Some("1")));
    assert!(!on_of(Some("0")) && !on_of(Some(" 0 ")));
}
