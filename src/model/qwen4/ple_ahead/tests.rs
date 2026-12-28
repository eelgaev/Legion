use super::*;

fn plain(v: Vec<f32>) -> PleBuf {
    PleBuf::Plain(v)
}

fn taken(a: &mut PleAhead, rows: &[i32]) -> Option<Vec<f32>> {
    a.take(rows).map(|v| v.to_vec())
}

#[test]
fn held_values_go_to_the_same_rows_only() {
    let mut a = PleAhead::default();
    assert_eq!(taken(&mut a, &[1, 2]), None);
    a.put(vec![1, 2], plain(vec![0.5, 1.5]));
    assert_eq!(taken(&mut a, &[1, 2]), Some(vec![0.5, 1.5]));
    assert_eq!(a.hits(), 1);
    // Taken once.
    assert_eq!(taken(&mut a, &[1, 2]), None);
    // Other rows: nothing, and the held values are gone.
    a.put(vec![1, 2], plain(vec![0.5, 1.5]));
    assert_eq!(taken(&mut a, &[1, 3]), None);
    assert_eq!(taken(&mut a, &[1, 2]), None);
    assert_eq!(a.hits(), 1);
    // The newest put wins.
    a.put(vec![4], plain(vec![4.0]));
    a.put(vec![5], plain(vec![5.0]));
    assert_eq!(taken(&mut a, &[5]), Some(vec![5.0]));
    assert_eq!(a.hits(), 2);
}

#[test]
fn big_buffers_are_reused_small_ones_are_not() {
    let mut a = PleAhead::default();
    let mut v = a.buffer(SPARE_MIN);
    assert_eq!(v.len(), SPARE_MIN);
    v[7] = 3.0;
    let at = v.as_ptr();
    a.give_back(v);
    // The same memory, at a shorter length too (stale values in place: the gather overwrites
    // them all).
    let v = a.buffer(SPARE_MIN);
    assert_eq!((v.as_ptr(), v[7]), (at, 3.0));
    a.give_back(v);
    // A small gather: a new buffer, and the big one is dropped.
    let v = a.buffer(16);
    assert_eq!(v[..], [0.0; 16]);
    a.give_back(v);
    assert_eq!(a.buffer(SPARE_MIN).len(), SPARE_MIN);
    assert!(a.spare.is_empty());
}

/// Page-locked buffers hold what a plain one does, and one stays for later prompts.
#[test]
fn locked_buffers_are_kept() {
    let mut a = PleAhead::default();
    a.lock_pages(true);
    let mut v = a.buffer(SPARE_MIN);
    v[7] = 3.0;
    let (at, locked) = (v.as_ptr(), matches!(v, PleBuf::Locked(..)));
    a.put(vec![1], v);
    let v = a.take(&[1]).unwrap();
    assert_eq!((v.len(), v.as_ptr(), v[7]), (SPARE_MIN, at, 3.0));
    a.give_back(v);
    // A decode step's small gather in between.
    let small = a.buffer(16);
    assert!(matches!(small, PleBuf::Plain(_)));
    a.give_back(small);
    if locked {
        assert_eq!(a.buffer(SPARE_MIN).as_ptr(), at);
    }
}

/// The tiny qwen4exp over two CPU stages, the per-layer n-gram embedding in the first, a
/// prompt in micro-chunks: rounds of both stages gather the next micro-chunk's rows ahead,
/// and the logits are bit-identical to the same steps without it.
#[test]
fn rows_gathered_ahead_change_no_bit() {
    use crate::ggml::Backend;
    use crate::model::core::{Executor, Group, Logits, Model, SeqInput};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    crate::model::qwen4::tiny::write(&path, None, 5).unwrap();
    let gguf = crate::gguf::GgufFile::open(&path).unwrap();
    let prompt: Vec<u32> = (0..70u32).map(|i| 32 + (i * 13 + 7) % 90).collect();
    let run = |ahead: bool| -> (Vec<f32>, u64) {
        let cpu = || {
            let mut b = Backend::cpu().unwrap();
            b.set_threads(1);
            b.set_use_ref(true);
            b
        };
        let (b0, b1) = (cpu(), cpu());
        // Both stages read host memory.
        let host = b0.buffer_type();
        let split = 2;
        assert!(super::super::tiny::N_LAYER > split);
        let model = Model::load(&gguf, |_| host).unwrap();
        let n = model.hp.n_layer;
        let mut exec =
            Executor::new_staged(model, vec![(b0, 0..split), (b1, split..n)], 8, 1, 0).unwrap();
        exec.set_pipeline_micro(16);
        exec.set_ple_ahead(ahead);
        let blocks: Vec<u32> = (0..8).collect();
        let mut rows = Vec::new();
        let mut n_past = 0;
        // Two prompt steps (the second continues the slot's n-gram history), then a decode one.
        for len in [50, 19, 1] {
            let out = exec
                .step(&[Group {
                    slot: 0,
                    verify: false,
                    seqs: vec![SeqInput {
                        tokens: &prompt[n_past..n_past + len],
                        n_past,
                        blocks: &blocks,
                        ring: 0,
                        logits: Logits::Last,
                        media: None,
                        tree: None,
                    }],
                }])
                .unwrap();
            rows.extend(out.rows.into_iter().flatten());
            n_past += len;
        }
        (rows, exec.ple_ahead_hits())
    };
    let (plain, no_hits) = run(false);
    let (ahead, hits) = run(true);
    assert_eq!(no_hits, 0);
    // 50 tokens in 4 micro-chunks and 19 in 2 over two stages: every micro-chunk after the
    // first of a step is filled after a round of both stages.
    assert_eq!(hits, 3 + 1);
    assert!(plain.iter().all(|x| x.is_finite()));
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&plain), bits(&ahead));
}

/// `Executor::set_prompt_stop` (#1467): a prompt step over two CPU stages that is told to stop runs
/// its first micro-chunk only, says so and gives no logits; the rest as a next step then gives
/// the bits of the whole step (the same micro-chunks). Not told, or told for a step before, it
/// runs whole.
#[test]
fn a_stopped_prompt_step_resumes_with_the_same_bits() {
    use crate::ggml::Backend;
    use crate::model::core::{Executor, Group, Logits, Model, SeqInput};
    use std::sync::Arc;
    use std::sync::atomic::AtomicU64;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    crate::model::qwen4::tiny::write(&path, None, 5).unwrap();
    let gguf = crate::gguf::GgufFile::open(&path).unwrap();
    let prompt: Vec<u32> = (0..64u32).map(|i| 32 + (i * 13 + 7) % 90).collect();
    // `stop`: told before the step (`Ok`), or that many microseconds into it.
    let run = |stop: Option<Result<bool, u64>>| -> (Vec<f32>, Vec<usize>) {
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
        let mut exec = Executor::new_staged(model, vec![(b0, 0..2), (b1, 2..n)], 8, 1, 0).unwrap();
        exec.set_pipeline_micro(16);
        let blocks: Vec<u32> = (0..8).collect();
        if let Some(on) = stop {
            assert!(exec.prompt_steps_stop());
            let flag = Arc::new(AtomicU64::new(u64::from(on == Ok(true))));
            exec.set_prompt_stop(flag.clone(), 0);
            if let Err(us) = on {
                std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_micros(us));
                    flag.store(1, std::sync::atomic::Ordering::Release);
                });
            }
        }
        let (mut rows, mut lens, mut n_past) = (Vec::new(), Vec::new(), 0);
        while n_past < prompt.len() {
            let out = exec
                .step(&[Group {
                    slot: 0,
                    verify: false,
                    seqs: vec![SeqInput {
                        tokens: &prompt[n_past..],
                        n_past,
                        blocks: &blocks,
                        ring: 0,
                        logits: Logits::Last,
                        media: None,
                        tree: None,
                    }],
                }])
                .unwrap();
            let ran = exec.take_prompt_ran();
            // No logits from a step that ended early.
            assert_eq!(out.rows.iter().flatten().count() == 0, ran.is_some());
            rows.extend(out.rows.into_iter().flatten());
            lens.push(ran.unwrap_or(prompt.len() - n_past));
            n_past += lens[lens.len() - 1];
        }
        (rows, lens)
    };
    let (whole, lens) = run(None);
    assert_eq!(lens, [64]);
    assert!(!whole.is_empty() && whole.iter().all(|x| x.is_finite()));
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let (idle, lens) = run(Some(Ok(false)));
    assert_eq!(lens, [64]);
    assert_eq!(bits(&whole), bits(&idle));
    let (stopped, lens) = run(Some(Ok(true)));
    assert_eq!(lens, [16, 48]);
    assert_eq!(bits(&whole), bits(&stopped));
    // Told at any moment of the step: it ends after some micro-chunk, and the token history the
    // n-gram rows are hashed from is that of what ran.
    for us in (0..40).map(|i| i * 250) {
        let (late, lens) = run(Some(Err(us)));
        assert!(lens.iter().all(|n| n % 16 == 0), "{lens:?}");
        assert_eq!(bits(&whole), bits(&late), "{us} us: {lens:?}");
    }
}
