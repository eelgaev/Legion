//! Two ranks of a tiny Qwen4 on threads of the CPU, their steps shared out by tokens or not.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use super::*;
use crate::ggml::Backend;
use crate::gguf::GgufFile;
use crate::model::core::cvec::{ControlVector, Mode, Options};
use crate::model::core::{Attention, Executor, Group, Logits, SeqInput};
use crate::model::qwen4::tiny;

/// A step: per chat, how many of its next tokens it reads (0: it is not in the step).
type Step = [usize; 2];

/// Every step's logits of two chats run by `m` and steered by factors `steer`, all rows of the
/// prompts.
fn chats(m: Model, attention: Attention, steps: &[Step], steer: [f32; 2]) -> Vec<Vec<f32>> {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(1);
    let stages = vec![(cpu, 0..m.hp.n_layer)];
    let mut e = Executor::new_staged_ring(m, stages, 16, 2, 0, None, Default::default()).unwrap();
    e.set_attention(attention);
    (0..2).for_each(|s| e.set_steer(s, steer[s]));
    let toks: [Vec<u32>; 2] = [3, 11].map(|k| (0..120).map(|i| (i * k + 5) % 50).collect());
    let blocks: [Vec<u32>; 2] = [(0..8).collect(), (8..16).collect()];
    let mut past = [0usize; 2];
    let mut rows = Vec::new();
    for step in steps {
        let groups: Vec<Group<'_>> = (0..2)
            .filter(|&s| step[s] > 0)
            .map(|s| Group {
                slot: s,
                verify: false,
                seqs: vec![SeqInput {
                    tokens: &toks[s][past[s]..past[s] + step[s]],
                    n_past: past[s],
                    blocks: &blocks[s],
                    ring: 0,
                    logits: Logits::All,
                    media: None,
                    tree: None,
                }],
            })
            .collect();
        rows.extend(e.step(&groups).unwrap().rows);
        (0..2).for_each(|s| past[s] += step[s]);
    }
    rows
}

/// [`chats`] on both ranks of `g`, sharing out steps of at least `min` tokens (0: none).
fn ranks(g: &GgufFile, attention: Attention, steps: &[Step], min: usize) -> Vec<Vec<f32>> {
    steered(g, attention, steps, min, None, [0.0; 2])
}

/// [`ranks`] with a control vector on both.
fn steered(
    g: &GgufFile,
    attention: Attention,
    steps: &[Step],
    min: usize,
    v: Option<&ControlVector>,
    steer: [f32; 2],
) -> Vec<Vec<f32>> {
    let buft = Backend::cpu().unwrap().buffer_type();
    let sum = Arc::new(PairSum::new([buft, buft], buft, 4096).unwrap());
    let run = |rank: usize| {
        let share = crate::tp_net::shard::view(g, rank, 2).unwrap();
        let mut m = Model::load(&share, |_| buft).unwrap();
        m.set_tp_pair(Some((sum.clone(), rank)));
        m.set_pair_shares(min);
        m.set_control_vector(v).unwrap();
        chats(m, attention, steps, steer)
    };
    let (a, b) = std::thread::scope(|s| {
        let other = s.spawn(|| run(1));
        (run(0), other.join().unwrap())
    });
    assert!(!sum.failed());
    assert!(a == b, "the ranks differ");
    a
}

/// Rows `want` and `got`, the same within rounding.
fn close(want: &[Vec<f32>], got: &[Vec<f32>], what: &str) {
    assert_eq!(want.len(), got.len(), "{what}");
    for (i, (w, r)) in want.iter().zip(got).enumerate() {
        let scale = w.iter().fold(1f32, |a, v| a.max(v.abs()));
        let diff = (w.iter().zip(r)).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        assert!(
            diff <= 2e-3 * scale,
            "{what} row {i}: max |diff| {diff} of {scale}"
        );
    }
}

/// A prompt, a second chat's prompt in a step with the first one decoding, an odd number of
/// tokens, a returning chat's long message, and small steps that are not shared out.
#[test]
fn steps_by_tokens_give_the_logits_of_steps_by_rows() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    tiny::write_tp_indexer(&path, 5).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let steps = [[40, 0], [1, 32], [1, 1], [33, 1], [3, 2], [1, 37], [1, 1]];
    for attention in [Attention::Paged, Attention::Gather] {
        let want = ranks(&g, attention, &steps, 0);
        let before = [0, 1].map(|i| GATHERS[i].load(Relaxed));
        let got = ranks(&g, attention, &steps, 16);
        let ran = [0, 1].map(|i| GATHERS[i].load(Relaxed) - before[i]);
        assert!(ran[0] > 0, "{attention:?}: no step was shared out");
        if attention == Attention::Paged {
            assert!(ran[1] > 0, "the scores were not shared out");
        }
        close(&want, &got, &format!("{attention:?}"));
    }
}

/// A control vector (#1435) in shared steps: each rank steers its own share, so a step of two chats
/// with factors of their own cuts through the longer one's tokens.
#[test]
fn steered_steps_by_tokens_give_the_logits_of_steps_by_rows() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    tiny::write_tp_indexer(&path, 5).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let hp = crate::model::Hparams::from_gguf(&g).unwrap();
    let file =
        crate::model::nemochonk::tiny::control_vector_for(dir.path(), 1, tiny::E, tiny::N_LAYER);
    let steps = [[40, 0], [1, 32], [1, 1], [10, 23], [3, 2]];
    for mode in [Mode::Add, Mode::Project] {
        let o = Options {
            path: file.clone(),
            scale: 0.2,
            layers: None,
            mode: Some(mode),
            default_on: true,
            override_weights: false,
        };
        let v = ControlVector::open(&o, &hp, "qwen4exp").unwrap();
        for steer in [[0.7, 0.0], [0.0, 0.7], [1.0, -0.4]] {
            let run = |min, v| steered(&g, Attention::Paged, &steps, min, v, steer);
            let want = run(0, Some(&v));
            let before = GATHERS[0].load(Relaxed);
            let got = run(16, Some(&v));
            assert!(GATHERS[0].load(Relaxed) > before, "no step was shared out");
            close(&want, &got, &format!("{mode:?} {steer:?}"));
            assert!(got != run(16, None), "{mode:?} {steer:?}: not steered");
        }
    }
}

/// Which steps are shared out depends on their tokens alone, the same on both ranks; none are
/// unless asked for, nor without a pair.
#[test]
fn only_big_steps_of_a_pair_that_asks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    tiny::write_tp(&path, None, 5).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let buft = Backend::cpu().unwrap().buffer_type();
    let mut m = Model::load(&g, |_| buft).unwrap();
    m.set_pair_shares(16);
    assert!(m.shares(0, 64).is_none());
    let sum = Arc::new(PairSum::new([buft, buft], buft, 4096).unwrap());
    for rank in 0..2 {
        m.set_tp_pair(Some((sum.clone(), rank)));
        m.set_pair_shares(0);
        assert!(m.shares(0, 64).is_none());
        m.set_pair_shares(16);
        assert!(m.shares(0, 15).is_none());
        let s = m.shares(0, 16).unwrap();
        assert_eq!((s.rank, s.ranks, s.net()), (rank, 2, None));
    }
}

/// `--tp-sum-bf16`: the sums of a layer's outputs, which Flash-Next's layers take from here, send
/// BF16; any other sum stays F32.
#[test]
fn layer_sums_may_send_bf16() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    tiny::write_tp(&path, None, 5).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let buft = Backend::cpu().unwrap().buffer_type();
    let mut m = Model::load(&g, |_| buft).unwrap();
    let sum = Arc::new(PairSum::new([buft, buft], buft, 4096).unwrap());
    m.set_tp_pair(Some((sum, 0)));
    let ctx = Context::new(16, 0);
    let x = ctx.new_tensor(crate::ggml::types::F32, &[64, 8]);
    for on in [true, false] {
        sum::HALF_HERE.set(Some(on));
        assert_eq!(sum::sends_half(m.tp_sum_shares(&ctx, 0, x, None)), on);
        assert!(!sum::sends_half(m.tp_sum(&ctx, x)));
    }
    sum::HALF_HERE.set(None);
}
