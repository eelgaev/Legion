//! Two ranks of the tiny model on two threads, their sums through the pair all-reduce's CPU
//! twin, give the whole model's logits.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use super::*;
use crate::ggml::Backend;
use crate::gguf::GgufFile;
use crate::model::core::Attention;
use crate::model::core::pair::sum::PairSum;
use crate::model::core::whole_experts::{RAN, tests::Meet};
use crate::model::nemochonk::tests::{max_diff, two_sequences_of};
use crate::model::nemochonk::tiny;

#[test]
fn every_token_runs_on_one_rank() {
    for n in SPLIT_TOKENS..40 {
        let (a, b) = (tokens_of(n, 0), tokens_of(n, 1));
        assert_eq!((a.0, a.0 + a.1, b.0 + b.1), (0, b.0, n));
        assert!(b.1 > 0 && a.1 - b.1 <= 1);
    }
}

/// Prompts in 16-token chunks (the whole FFNs shared out by tokens) past a small indexer
/// budget, then decode steps of two sequences (both ranks run those FFNs whole): on both
/// attention paths, with every expert in the ranks' memory and over an expert cache of each
/// rank's own; the prompts' experts by rows, and whole on one rank each.
#[test]
fn two_ranks_match_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    tiny::write(&path, 11, 8).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let buft = Backend::cpu().unwrap().buffer_type();
    for (attention, cache, by_expert) in [
        (Attention::Paged, None, false),
        (Attention::Gather, None, false),
        (Attention::Paged, Some(3), false),
        (Attention::Paged, None, true),
        (Attention::Gather, None, true),
        (Attention::Paged, Some(3), true),
    ] {
        let whole = Model::load(&g, |_| buft).unwrap();
        let (want, _) = two_sequences_of(whole, attention, None, None);
        let sum = Arc::new(PairSum::new([buft, buft], buft, 4096).unwrap());
        let meet = Meet::new();
        let ran = RAN.load(Relaxed);
        let run = |rank: usize| {
            let share = crate::tp_net::shard::view(&g, rank, 2).unwrap();
            let mut m = Model::load(&share, |_| buft).unwrap();
            m.set_tp_pair(Some((sum.clone(), rank)));
            if by_expert {
                // The prompts' 16-token chunks, not their shorter last ones nor decode steps.
                meet.join(&mut m, rank, 10);
            }
            two_sequences_of(m, attention, None, cache)
        };
        let ((a, stats), (b, _)) = std::thread::scope(|s| {
            let other = s.spawn(|| run(1));
            (run(0), other.join().unwrap())
        });
        assert!(!sum.failed());
        assert!(!by_expert || RAN.load(Relaxed) > ran);
        assert_eq!(cache.is_some(), stats.is_some_and(|s| s.hits > 0));
        // Both ranks hold the same sums, so the same logits.
        assert_eq!(a, b, "{attention:?}");
        assert_eq!(want.len(), a.len());
        // The order of the sums alone moves a row by at most some 1e-5 of its scale, but
        // attention reads every key and value back from the F16 cache, a chunk's own ones too,
        // where such a difference can round the other way: that moves the row and the later ones
        // that read it by some 1e-4. On the gather path ggml's CPU matmul can also round one
        // executor's queries to F16 but not a rank's (whose one head is contiguous), depending on
        // the CPU's kernels: that moves nearly every row by 1e-4. So no count of rows within 2e-5
        // is promised: one executor whose matmul results are moved by one ulp at random has 3 to
        // 16 of the first 16 there, and is off by up to 4.6e-4 (2000 runs over five builds of the
        // ARM kernels). The bound for every row is what finds a wrong share: one token of one
        // rank's part of one of the first chunk's sums left out, or taken from the token before,
        // moves a row by 0.042 or more.
        for (i, (w, r)) in want.iter().zip(&a).enumerate() {
            let (diff, scale) = max_diff(w, r);
            assert!(
                diff <= 2e-3 * scale.max(1.0),
                "{attention:?} cache {cache:?} whole {by_expert} row {i}: max |diff| {diff} of {scale}"
            );
        }
    }
}

/// A chat whose prompt is read by whole experts, decoded by rows, continued with a long message
/// that shares its first step with another chat's prompt and its later ones with that chat's
/// decoding: one executor's logits.
#[test]
fn a_returning_chat_mixes_with_others() {
    use crate::model::core::{Executor, Group, Logits, SeqInput};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    tiny::write(&path, 17, 16).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let cpu = || {
        let mut b = Backend::cpu().unwrap();
        b.set_threads(1);
        b
    };
    let toks: [Vec<u32>; 2] = [3, 11].map(|m| (0..90).map(|i| (i * m + 5) % 50).collect());
    let blocks: [Vec<u32>; 2] = [(0..8).collect(), (8..16).collect()];
    // Per step, the tokens of chat 0 and of chat 1.
    let steps = [
        [24, 0],
        [1, 0],
        [1, 0],
        [20, 18],
        [19, 1],
        [1, 21],
        [1, 1],
        [1, 1],
    ];
    let chat = |m: Model| -> Vec<Vec<f32>> {
        let stages = vec![(cpu(), 0..m.hp.n_layer)];
        let mut e =
            Executor::new_staged_ring(m, stages, 16, 2, 0, None, Default::default()).unwrap();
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
                        logits: Logits::Last,
                        media: None,
                        tree: None,
                    }],
                })
                .collect();
            rows.extend(e.step(&groups).unwrap().rows);
            for s in 0..2 {
                past[s] += step[s];
            }
        }
        rows
    };
    let buft = cpu().buffer_type();
    let want = chat(Model::load(&g, |_| buft).unwrap());
    let sum = Arc::new(PairSum::new([buft, buft], buft, 4096).unwrap());
    let meet = Meet::new();
    let run = |rank: usize| {
        let share = crate::tp_net::shard::view(&g, rank, 2).unwrap();
        let mut m = Model::load(&share, |_| buft).unwrap();
        m.set_tp_pair(Some((sum.clone(), rank)));
        meet.join(&mut m, rank, 10);
        chat(m)
    };
    let (a, b) = std::thread::scope(|s| {
        let other = s.spawn(|| run(1));
        (run(0), other.join().unwrap())
    });
    assert!(!sum.failed() && a == b);
    assert_eq!(want.len(), a.len());
    for (i, (w, r)) in want.iter().zip(&a).enumerate() {
        let (diff, scale) = max_diff(w, r);
        assert!(diff <= 2e-3 * scale.max(1.0), "row {i}: {diff} of {scale}");
    }
}
