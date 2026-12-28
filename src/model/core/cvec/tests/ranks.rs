//! Tensor parallel ranks of a steered model (two threads, the pair all-reduce's CPU twin): what a
//! sub-layer writes is steered once, after the sum, on both ranks alike.

use std::sync::Arc;

use super::*;
use crate::model::core::StepOutput;
use crate::model::core::pair::sum::PairSum;
use crate::model::core::whole_experts::{RAN, tests::Meet};

/// Directions for every layer of the tiny model: unit ones.
fn vector(dir: &tempfile::TempDir, hp: &Hparams, mode: Mode) -> ControlVector {
    vector_for(dir, hp, mode, "nemochonk")
}

/// [`vector`] for a model of `arch`.
fn vector_for(dir: &tempfile::TempDir, hp: &Hparams, mode: Mode, arch: &str) -> ControlVector {
    let e = hp.n_embd as usize;
    let dirs: Vec<_> = (0..hp.n_layer)
        .map(|il| (il, 1, direction(e, il)))
        .collect();
    let mut o = options(file(dir, &dirs, &[]));
    o.mode = Some(mode);
    ControlVector::open(&o, hp, arch).unwrap()
}

/// `f` of both ranks' shares of `g` with `v` loaded on each, which must agree to the bit.
fn both<T: PartialEq + Send>(
    g: &GgufFile,
    v: Option<&ControlVector>,
    f: impl Fn(Model) -> T + Sync,
) -> T {
    both_from(g, v, usize::MAX, f)
}

/// [`both`] with whole experts in steps of at least `whole` tokens (`--tp-prefill experts`).
fn both_from<T: PartialEq + Send>(
    g: &GgufFile,
    v: Option<&ControlVector>,
    whole: usize,
    f: impl Fn(Model) -> T + Sync,
) -> T {
    let meet = Meet::new();
    let buft = cpu().buffer_type();
    let sum = Arc::new(PairSum::new([buft, buft], buft, 4096).unwrap());
    let run = |rank: usize| {
        let buft = cpu().buffer_type();
        let share = crate::tp_net::shard::view(g, rank, 2).unwrap();
        let mut m = Model::load(&share, |_| buft).unwrap();
        m.set_tp_pair(Some((sum.clone(), rank)));
        if g.architecture().as_deref() == Some("deepseek41") {
            m.set_tp_moe_ep(rank, 2, None).unwrap(); // its shares hold whole experts
        }
        m.set_control_vector(v).unwrap();
        if whole < usize::MAX {
            meet.join(&mut m, rank, whole);
        }
        f(m)
    };
    let (a, b) = std::thread::scope(|s| {
        let other = s.spawn(|| run(1));
        (run(0), other.join().unwrap())
    });
    assert!(!sum.failed());
    assert!(a == b, "the ranks differ");
    a
}

fn whole(g: &GgufFile, v: &ControlVector) -> Model {
    let mut m = Model::load(g, |_| cpu().buffer_type()).unwrap();
    m.set_control_vector(Some(v)).unwrap();
    m
}

fn close(want: &[f32], got: &[f32], tol: f32, what: &str) {
    assert_eq!(want.len(), got.len(), "{what}");
    let scale = want.iter().fold(1f32, |a, v| a.max(v.abs()));
    let diff = (want.iter().zip(got)).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
    assert!(diff <= tol * scale, "{what}: max |diff| {diff} of {scale}");
}

/// Every sub-layer's write under one factor, in steps that run the whole FFNs on both ranks (3
/// tokens) and that share them out by tokens (20): the write of one executor, without the direction
/// in `project` mode, and to the bit the one of ranks without a vector at factor 0.
#[test]
fn ranks_steer_the_summed_writes() {
    let dir = tempfile::tempdir().unwrap();
    check_writes(&dir, &tiny_gguf(&dir), "nemochonk", 2e-3);
}

/// The same for Qwen4 (DeltaNet, sparse attention, hyper-connections, half of every expert).
#[test]
fn qwen4_ranks_steer_the_summed_writes() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_qwen4(&dir);
    // Its matrices are Q8_0, so the CPU rounds what they multiply to int8. The ranks' sums differ
    // from one executor's in the last bit; where that makes an int8 round the other way, the write
    // moves by some 1e-3, and in the 20-token step so do the later tokens that read it. Which
    // values are that close to a tie depends on the CPU's kernels: one executor whose matmul
    // results are moved by one ulp at random is itself off by up to 8.1e-3 there (3000 runs over
    // five builds of the ARM kernels, 1 in 6 beyond 2e-3), but by 3e-7 at most in the 3-token
    // step. A wrong share is far outside: one token of one rank's part of one sum left out, or
    // taken from the token before, moves a write by 0.088 or more.
    check_writes(&dir, &g, "qwen4exp", 1e-2);
}

/// The same for DeepSeek V4.1.
#[test]
fn deepseek41_ranks_steer_the_summed_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ds.gguf");
    crate::model::deepseek41::tiny::write(&path, 3).unwrap();
    check_writes(&dir, &GgufFile::open(&path).unwrap(), "deepseek41", 2e-3);
}

/// The same for dense Qwen3.5, whose served steps steer after the residual sum instead.
#[test]
fn qwen35_ranks_steer_the_summed_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("q35.gguf");
    crate::model::qwen35::tiny::write(&path, &Default::default()).unwrap();
    check_writes(&dir, &GgufFile::open(&path).unwrap(), "qwen35", 2e-3);
}

/// Gemma 4, whose served steps steer after the residual sum too: the writes, and a batch of two
/// factors.
#[test]
fn gemma4_ranks_steer_the_summed_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("g4.gguf");
    crate::model::gemma4::tiny::write_dense(&path, 3).unwrap();
    let g = GgufFile::open(&path).unwrap();
    check_writes(&dir, &g, "gemma4", 2e-3);
    let hp = Hparams::from_gguf(&g).unwrap();
    each_factor(
        &g,
        &vector_for(&dir, &hp, Mode::Project, "gemma4"),
        usize::MAX,
    );
}

fn tiny_qwen4(dir: &tempfile::TempDir) -> GgufFile {
    let path = dir.path().join("q4.gguf");
    crate::model::qwen4::tiny::write_tp(&path, None, 3).unwrap();
    GgufFile::open(&path).unwrap()
}

/// `tol`: how far a write of the 20-token step may be from one executor's, of its scale (2e-3 in
/// the 3-token step).
fn check_writes(dir: &tempfile::TempDir, g: &GgufFile, arch: &str, tol: f32) {
    let hp = Hparams::from_gguf(g).unwrap();
    let e = hp.n_embd as usize;
    for (n, tol) in [(3u32, 2e-3), (20, tol)] {
        let toks: Vec<u32> = (0..n).map(|i| (i * 11 + 5) % 60).collect();
        let writes = |m: Model, c: f32| -> Vec<(String, Vec<f32>)> {
            let mut b = cpu();
            let mut st = m.new_state(b.buffer_type(), 64).unwrap();
            st.set_steer(c);
            m.prompt_writes(&mut b, &mut None, &mut st, &toks, 4)
                .unwrap()
                .into_iter()
                .map(|t| (t.name, t.data))
                .collect()
        };
        for mode in [Mode::Add, Mode::Project] {
            let v = vector_for(dir, &hp, mode, arch);
            let stock = both(g, None, |m| writes(m, 0.0));
            assert!(both(g, Some(&v), |m| writes(m, 0.0)) == stock, "off");
            let want = writes(whole(g, &v), 1.0);
            let got = both(g, Some(&v), |m| writes(m, 1.0));
            assert_eq!(want.len(), got.len());
            for ((name, w), (_, r)) in want.iter().zip(&got) {
                close(w, r, tol, &format!("{arch} {mode:?}, {n} tokens, {name}"));
                if mode == Mode::Project && !name.starts_with("resid") {
                    let u = direction(e, name.rsplit('-').next().unwrap().parse().unwrap());
                    let size = r.iter().fold(1f32, |m, x| m.max(x.abs()));
                    for h in r.chunks_exact(e) {
                        let along: f32 = h.iter().zip(&u).map(|(a, b)| a * b).sum();
                        assert!(along.abs() < 1e-5 * size, "{arch} {name}: {along}");
                    }
                }
            }
        }
    }
}

/// Muse Glimmer (#1437: its post norms come between the sum and the write): the writes, a batch of
/// two factors and "off", as above.
#[test]
fn muse_ranks_steer_after_the_post_norm() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("muse.gguf");
    crate::model::muse::tiny::write(&path, 5).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let hp = Hparams::from_gguf(&g).unwrap();
    assert_eq!(hp.n_embd as usize, E);
    let toks: Vec<u32> = (0..20).map(|i| (i * 11 + 5) % 60).collect();
    let writes = |m: Model, c: f32| -> Vec<(String, Vec<f32>)> {
        let mut b = cpu();
        let mut st = m.new_state(b.buffer_type(), 64).unwrap();
        st.set_steer(c);
        let w = m.prompt_writes(&mut b, &mut None, &mut st, &toks, 4);
        w.unwrap().into_iter().map(|t| (t.name, t.data)).collect()
    };
    for mode in [Mode::Add, Mode::Project] {
        let dirs: Vec<_> = (0..hp.n_layer).map(|il| (il, 1, unit(il))).collect();
        let mut o = options(file(&dir, &dirs, &[]));
        o.mode = Some(mode);
        let v = ControlVector::open(&o, &hp, crate::model::muse::ARCH).unwrap();
        let stock = both(&g, None, |m| writes(m, 0.0));
        assert!(both(&g, Some(&v), |m| writes(m, 0.0)) == stock, "off");
        let want = writes(whole(&g, &v), 1.0);
        let got = both(&g, Some(&v), |m| writes(m, 1.0));
        assert_eq!((want.len(), got.len()), (3 * hp.n_layer, 3 * hp.n_layer));
        for ((name, w), (_, r)) in want.iter().zip(&got) {
            close(w, r, 2e-3, &format!("{mode:?}, {name}"));
            if mode == Mode::Project && !name.starts_with("resid") {
                let u = unit(name.rsplit('-').next().unwrap().parse().unwrap());
                for h in r.as_chunks::<E>().0 {
                    let along: f32 = h.iter().zip(&u).map(|(a, b)| a * b).sum();
                    assert!(along.abs() < 1e-5, "{name}: {along}");
                }
            }
        }
        each_factor(&g, &v, usize::MAX);
    }
}

/// Two sequences of a batch with factors of their own.
#[test]
fn ranks_keep_each_sequences_factor() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_gguf(&dir);
    let v = vector(&dir, &Hparams::from_gguf(&g).unwrap(), Mode::Project);
    // The prompts' step (24 tokens) by rows, then by whole experts.
    for whole in [usize::MAX, 10] {
        let ran = RAN.load(std::sync::atomic::Ordering::Relaxed);
        each_factor(&g, &v, whole);
        let now = RAN.load(std::sync::atomic::Ordering::Relaxed);
        assert!(whole == usize::MAX || now > ran);
    }
}

/// The same for Qwen4, and for dense Qwen3.5, which adds the residual to the sum.
#[test]
fn qwen_ranks_keep_each_sequences_factor() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("q35.gguf");
    crate::model::qwen35::tiny::write(&path, &Default::default()).unwrap();
    let dense = GgufFile::open(&path).unwrap();
    for (g, arch) in [(tiny_qwen4(&dir), "qwen4exp"), (dense, "qwen35")] {
        let v = vector_for(&dir, &Hparams::from_gguf(&g).unwrap(), Mode::Project, arch);
        each_factor(&g, &v, usize::MAX);
    }
}

fn each_factor(g: &GgufFile, v: &ControlVector, at_least: usize) {
    let ranks =
        |v: Option<&ControlVector>, steer| both_from(g, v, at_least, |m| pair(m, cpu(), steer));
    let stock = ranks(None, [0.0; 2]);
    assert!(ranks(Some(v), [0.0; 2]) == stock);
    let mixed = ranks(Some(v), [0.7, 0.0]);
    assert!(mixed[1] == stock[1] && mixed[0] != stock[0]);
    for steer in [[0.7, 0.0], [1.0, 0.4]] {
        let want = pair(whole(g, v), cpu(), steer);
        let got = ranks(Some(v), steer);
        for s in 0..2 {
            for (i, (w, r)) in want[s].iter().zip(&got[s]).enumerate() {
                close(w, r, 2e-3, &format!("{steer:?}, sequence {s}, row {i}"));
            }
        }
    }
}

/// Verify steps whose drafts are partly rejected, committed on both ranks: the kept rows are those
/// of plain steered decoding on one executor.
#[test]
fn ranks_roll_back_steered_drafts() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_gguf(&dir);
    let v = vector(&dir, &Hparams::from_gguf(&g).unwrap(), Mode::Project);
    let blocks: Vec<u32> = (0..16).collect();
    let exec = |m: Model| {
        let n_layer = m.hp.n_layer;
        let stages = vec![(cpu(), 0..n_layer)];
        let mut e =
            Executor::new_staged_ring(m, stages, 16, 2, 0, None, Default::default()).unwrap();
        e.set_steer(0, 0.7);
        e
    };
    let step = |e: &mut Executor, tokens: &[u32], n_past: usize, verify: bool| -> StepOutput {
        e.step(&[Group {
            slot: 0,
            verify,
            seqs: vec![SeqInput {
                tokens,
                n_past,
                blocks: &blocks,
                ring: 0,
                logits: Logits::All,
                media: None,
                tree: None,
            }],
        }])
        .unwrap()
    };
    let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 4) % 50).collect();
    let mut one = exec(whole(&g, &v));
    let mut want = step(&mut one, &toks[..9], 0, false).rows;
    for i in 9..30 {
        want.extend(step(&mut one, &toks[i..=i], i, false).rows);
    }
    let kept = both(&g, Some(&v), |m| {
        let mut e = exec(m);
        e.enable_spec(4).unwrap();
        let mut rows = step(&mut e, &toks[..9], 0, false).rows;
        for keep in [3, 1, 4, 2, 1, 4] {
            let at = rows.len();
            let mut feed = toks[at..at + 4].to_vec();
            for t in &mut feed[keep..] {
                *t += 1; // a rejected draft
            }
            let out = step(&mut e, &feed, at, true);
            rows.extend(out.rows.into_iter().take(keep));
            e.commit(&[(0, keep)]).unwrap();
            e.wait_commit();
        }
        rows
    });
    assert_eq!(kept.len(), 24);
    for (i, (w, r)) in want.iter().zip(&kept).enumerate() {
        close(w, r, 2e-3, &format!("row {i}"));
    }
}
