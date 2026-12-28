use std::sync::{Arc, Mutex};

use super::*;
use crate::ggml::Backend;
use crate::gguf::GgufFile;
use crate::model::core::{Group, Logits, SeqInput, batch_shape};
use crate::model::nemochonk::tiny;

#[test]
fn rungs_keep_the_bits_first() {
    let volta = |k| Head::Volta {
        rows: volta_rows(k),
    };
    let r = rungs(500, volta(3072), true);
    // V100: 64 rows or more a piece (cuBLAS), the F16 copy cut by vocabulary rows; kept graphs,
    // then unified memory give the room before the kernel changes.
    assert_eq!((r[0].rows, r[0].vocab), (64, VOCAB_PIECE));
    assert!(!r[0].drop_kept && r[1].drop_kept && r[2].spill);
    assert!(r[..3].iter().all(|r| r.rows == 64));
    assert!(r[3..].iter().all(|r| r.rows == ALIKE_MIN && r.vocab == 0));
    // Gemma 4 31B's rows are longer: 128 at a time.
    assert!(
        rungs(500, volta(5376), true)[..3]
            .iter()
            .all(|r| r.rows == 128)
    );
    // MMQ tiles run whole: any piece past the matvecs.
    let r = rungs(500, Head::Alike, false);
    let rows: Vec<_> = r.iter().map(|r| r.rows).collect();
    assert_eq!(rows, [64, 32, 16, 64, 32, 16]);
    assert!(r.iter().all(|r| !r.spill));
    // Anything else: all rows at once, in unified memory too, before any piece.
    let r = rungs(500, Head::Other, true);
    assert!(r[..3].iter().all(|r| r.rows == 500));
    assert!(r[2].spill);
    assert_eq!(r[3].rows, 250);
    let last = r[r.len() - 1];
    assert_eq!((last.rows, last.spill), (8, true));
    let r = rungs(500, Head::Other, false);
    assert!(r[..2].iter().all(|r| r.rows == 500) && r.iter().all(|r| !r.spill));
}

#[test]
fn pieces_cover_every_row_once() {
    assert_eq!(pieces(128, 64), [(0, 0), (64, 0)]);
    // The last piece starts early, its first rows done already.
    assert_eq!(pieces(100, 64), [(0, 0), (36, 28)]);
    assert_eq!(pieces(10, 64), [(0, 0)]);
    for (n, per) in [(1, 16), (64, 64), (65, 64), (494, 64), (512, 512), (500, 8)] {
        let mut rows = Vec::new();
        for (first, had) in pieces(n, per) {
            assert!(first + per <= n.max(per));
            rows.extend(first + had..(first + per).min(n));
        }
        assert_eq!(rows, (0..n).collect::<Vec<_>>(), "{n} by {per}");
    }
}

#[test]
fn pool_copy_counts_ggmls_conversions() {
    let mib = |b: usize| b >> 20;
    // NemoChonk's Q8_0 head at once: what ran the V100 out of memory. In pieces: 48 MiB.
    assert_eq!(mib(pool_copy(true, false, 3072, 262_144, 512)), 1539);
    assert_eq!(mib(pool_copy(true, false, 3072, VOCAB_PIECE, 64)), 48);
    assert_eq!(pool_copy(true, false, 3072, 262_144, 63), 0);
    assert_eq!(pool_copy(false, true, 5376, 262_144, 8), 0);
    assert!(mib(pool_copy(false, true, 5376, 262_144, 16)) >= 512);
}

/// The tiny NemoChonk on the CPU, on one stage or two.
fn exec(dir: &tempfile::TempDir, stages: usize) -> Executor {
    let path = dir.path().join("tiny.gguf");
    tiny::write(&path, 5, 4096).unwrap();
    let cpu = || {
        let mut b = Backend::cpu().unwrap();
        b.set_threads(1);
        b
    };
    let b = cpu();
    let m = Model::load(&GgufFile::open(&path).unwrap(), |_| b.buffer_type()).unwrap();
    let n = m.hp.n_layer;
    let stages = match stages {
        1 => vec![(b, 0..n)],
        _ => vec![(b, 0..3), (cpu(), 3..n)],
    };
    Executor::new_staged_ring(m, stages, 16, 3, 0, None, Default::default()).unwrap()
}

fn seq<'a>(tokens: &'a [u32], blocks: &'a [u32], logits: Logits) -> SeqInput<'a> {
    SeqInput {
        tokens,
        n_past: 0,
        blocks,
        ring: 0,
        logits,
        media: None,
        tree: None,
    }
}

fn group(slot: usize, seqs: Vec<SeqInput<'_>>) -> Group<'_> {
    Group {
        slot,
        seqs,
        verify: false,
    }
}

fn prompt(n: u32) -> Vec<u32> {
    (0..n).map(|i| (i * 7 + 3) % 55).collect()
}

#[test]
fn a_long_tail_leaves_the_graph() {
    let p = prompt(100);
    let apart = |l| batch_shape(&[group(0, vec![seq(&p, &[0], l)])], None, None)[0].tail_apart;
    assert!(!apart(Logits::Tail(63)));
    assert!(apart(Logits::Tail(64)));
    // Rows of verify steps and whole outputs stay (the load counts drafts' rows).
    assert!(!apart(Logits::All) && !apart(Logits::First(80)));
    // Two short tails together ask for as many rows as a long one.
    let two = [
        group(0, vec![seq(&p, &[0], Logits::Tail(40))]),
        group(1, vec![seq(&p, &[1], Logits::Tail(40))]),
        group(2, vec![seq(&p, &[2], Logits::Last)]),
    ];
    let shape = batch_shape(&two, None, None);
    let apart: Vec<_> = shape.iter().map(|g| g.tail_apart).collect();
    assert_eq!(apart, [true, true, false]);
}

/// The tail's rows and picks are the ones a step returning every row gives, on one stage and on
/// two (in micro-chunks).
#[test]
fn tail_rows_are_the_steps_own() {
    let dir = tempfile::tempdir().unwrap();
    let p = prompt(150);
    for stages in [1, 2] {
        let step = |logits| {
            let mut e = exec(&dir, stages);
            e.set_pipeline_micro(if logits == Logits::All { 0 } else { 64 });
            e.step(&[group(0, vec![seq(&p, &[0, 1, 2], logits)])])
                .unwrap()
        };
        let all = step(Logits::All);
        let tail = step(Logits::Tail(140));
        assert!(tail.tail_error.is_none());
        assert_eq!((tail.rows.len(), tail.argmax.len()), (140, 140));
        for (i, (a, b)) in all.rows[10..].iter().zip(&tail.rows).enumerate() {
            assert_eq!(a.len(), b.len());
            let d = (a.iter().zip(b)).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(d < 1e-4, "{stages} stages, row {i}: {d}");
        }
        assert_eq!(all.argmax[10..], tail.argmax[..]);
    }
}

/// Beside other sequences the rows stay in the groups' order, the reader sees each tail row
/// once, and only the rows it keeps come back.
#[test]
fn a_reader_takes_the_tail_beside_other_rows() {
    let dir = tempfile::tempdir().unwrap();
    let (p, q) = (prompt(90), prompt(5));
    let groups = [
        group(0, vec![seq(&q, &[0], Logits::Last)]),
        group(1, vec![seq(&p, &[1, 3], Logits::Tail(80))]),
        group(2, vec![seq(&q, &[2], Logits::Last)]),
    ];
    let mut e = exec(&dir, 1);
    let whole = e.step(&groups).unwrap();
    assert_eq!(whole.rows.len(), 82);
    assert!(whole.rows.iter().all(|r| !r.is_empty()));

    let seen = Arc::new(Mutex::new(Vec::new()));
    let s = Arc::clone(&seen);
    let mut e = exec(&dir, 1);
    e.set_tail_use(TailUse::Read(Arc::new(move |at, row: &[f32]| {
        s.lock().unwrap().push((at, row.to_vec()));
        at == 80
    })));
    let read = e.step(&groups).unwrap();
    let mut seen = std::mem::take(&mut *seen.lock().unwrap());
    seen.sort_by_key(|r| r.0);
    assert_eq!(seen.len(), 80);
    for (i, (at, row)) in seen.iter().enumerate() {
        assert_eq!(*at, i + 1);
        assert_eq!(*row, whole.rows[*at]);
    }
    for (i, row) in read.rows.iter().enumerate() {
        let kept = [0, 80, 81].contains(&i);
        assert_eq!(!row.is_empty(), kept, "row {i}");
        if kept {
            assert_eq!((row, read.argmax[i]), (&whole.rows[i], whole.argmax[i]));
        }
    }

    // A rank that does not sample reads none of the tail.
    let mut e = exec(&dir, 1);
    e.set_tail_use(TailUse::Unread);
    assert!(
        e.step(&groups)
            .unwrap()
            .rows
            .iter()
            .all(|r| r.is_empty() || *r == whole.rows[0] || *r == whole.rows[81])
    );
}

/// Pieces of any number of rows give the logits of the head at once.
#[test]
fn pieces_give_the_rows_of_the_whole_head() {
    let dir = tempfile::tempdir().unwrap();
    let mut e = exec(&dir, 1);
    let width = e.hp().n_embd as usize;
    let n = 70;
    let t = TailRows {
        at: (0..n).collect(),
        x: (0..n * width)
            .map(|i| (i % 23) as f32 * 0.1 - 1.0)
            .collect(),
        tokens: n,
        prompt: true,
    };
    let mut run = |rows| {
        let mut out = StepOutput {
            argmax: vec![u32::MAX; n],
            rows: vec![Vec::new(); n],
            ..Default::default()
        };
        let w = Rung {
            rows,
            vocab: 0,
            spill: false,
            drop_kept: false,
        };
        e.tail_pieces(0, &t, w, false, &mut out).unwrap();
        out
    };
    let whole = run(n);
    for per in [16, 64, 128] {
        let got = run(per);
        assert_eq!(got.argmax, whole.argmax);
        for (a, b) in got.rows.iter().flatten().zip(whole.rows.iter().flatten()) {
            assert!((a - b).abs() < 1e-4, "{per} rows a piece: {a} and {b}");
        }
    }
}

/// On the GPU, a Q8_0 head over 200 rows at once against its best rung's pieces: the same bits
/// (cuBLAS on a V100, by vocabulary rows; MMQ elsewhere).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_pieces_have_the_bits_of_the_whole_head() {
    // Row lengths of the heads Legion serves.
    for k in [2048, 2560, 3072, 5376] {
        cuda_head_bits(k);
    }
}

#[cfg(feature = "cuda")]
fn cuda_head_bits(k: usize) {
    let mut gpu = crate::ggml::backend_by_name("CUDA0").unwrap();
    let (v, n) = (65536usize, 200usize);
    let volta = matches!(per_device::cc(0), Some((7, 0..=4)));
    let sms = per_device::sm_count(0) as i64;
    if !volta && !(ggml_unsplit(v as i64, 64, sms) && ggml_unsplit(v as i64, n as i64, sms)) {
        eprintln!("skipped: ggml splits this head's tiles on {sms} SMs");
        return;
    }
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut noise = |n: usize| -> Vec<f32> {
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        (0..n).map(|_| next()).collect()
    };
    let weights = Context::new(4, 0);
    let w = weights.new_tensor(types::Q8_0, &[k as i64, v as i64]);
    weights.alloc_tensors(gpu.buffer_type()).unwrap();
    w.set_bytes(&crate::ggml::quantize(types::Q8_0, &noise(k * v), k));
    let mut xs = noise(k * n);
    // Outliers, as activations have.
    xs.iter_mut().step_by(97).for_each(|x| *x *= 30.0);
    let mut run = |first: usize, rows: usize, vocab: usize| {
        let ctx = Context::new(64, 64);
        let x = ctx
            .new_tensor(types::F32, &[k as i64, rows as i64])
            .as_input();
        let mut graph = ctx.new_graph(64);
        let parts: Vec<_> = (0..v)
            .step_by(vocab)
            .map(|at| {
                let nb1 = w.nb()[1];
                let part = ctx.view_2d(w, [k as i64, vocab as i64], nb1, at * nb1);
                let t = ctx.mul_mat(part, x).as_output();
                graph.expand(t);
                (at, t)
            })
            .collect();
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .unwrap();
        x.set_f32(&xs[first * k..(first + rows) * k]);
        gpu.compute(&graph).unwrap();
        let mut out = vec![0f32; rows * v];
        for (at, t) in parts {
            for (row, part) in out.chunks_mut(v).zip(t.to_f32().chunks(vocab)) {
                row[at..at + vocab].copy_from_slice(part);
            }
        }
        out
    };
    let whole = run(0, n, v);
    let head = match volta {
        true => Head::Volta {
            rows: volta_rows(k),
        },
        false => Head::Alike,
    };
    let best = rungs(n, head, false)[0];
    let vocab = if best.vocab > 0 { best.vocab } else { v };
    for (first, _) in pieces(n, best.rows) {
        let got = run(first, best.rows, vocab);
        let want = &whole[first * v..(first + best.rows) * v];
        let differ = (got.iter().zip(want))
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differ, 0, "{k} a row, rows from {first}, {best:?}");
    }
}
