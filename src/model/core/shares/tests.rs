//! Two ranks of a tiny Qwen4 on threads of the CPU, their steps shared out by tokens or not.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use super::*;
use crate::ggml::Backend;
use crate::gguf::GgufFile;
use crate::model::core::{Attention, Executor, Group, Logits, SeqInput};
use crate::model::qwen4::tiny;

/// A step: per chat, how many of its next tokens it reads (0: it is not in the step).
type Step = [usize; 2];

/// Every step's logits of two chats run by `m`, all rows of the prompts.
fn chats(m: Model, attention: Attention, steps: &[Step]) -> Vec<Vec<f32>> {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(2);
    let stages = vec![(cpu, 0..m.hp.n_layer)];
    let mut e = Executor::new_staged_ring(m, stages, 16, 2, 0, None, Default::default()).unwrap();
    e.set_attention(attention);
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
    let buft = Backend::cpu().unwrap().buffer_type();
    let sum = Arc::new(PairSum::new([buft, buft], buft, 4096).unwrap());
    let run = |rank: usize| {
        let share = crate::tp_net::shard::view(g, rank, 2).unwrap();
        let mut m = Model::load(&share, |_| buft).unwrap();
        m.set_tp_pair(Some((sum.clone(), rank)));
        m.set_pair_shares(min);
        chats(m, attention, steps)
    };
    let (a, b) = std::thread::scope(|s| {
        let other = s.spawn(|| run(1));
        (run(0), other.join().unwrap())
    });
    assert!(!sum.failed());
    assert!(a == b, "the ranks differ");
    a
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
        assert_eq!(want.len(), got.len());
        for (i, (w, r)) in want.iter().zip(&got).enumerate() {
            let scale = w.iter().fold(1f32, |a, v| a.max(v.abs()));
            let diff = (w.iter().zip(r)).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            assert!(
                diff <= 2e-3 * scale,
                "{attention:?} row {i}: max |diff| {diff} of {scale}"
            );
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
    assert!(m.shares(64).is_none());
    let sum = Arc::new(PairSum::new([buft, buft], buft, 4096).unwrap());
    for rank in 0..2 {
        m.set_tp_pair(Some((sum.clone(), rank)));
        m.set_pair_shares(0);
        assert!(m.shares(64).is_none());
        m.set_pair_shares(16);
        assert!(m.shares(15).is_none());
        let s = m.shares(16).unwrap();
        assert_eq!((s.rank, s.ranks, s.net()), (rank, 2, None));
    }
}
