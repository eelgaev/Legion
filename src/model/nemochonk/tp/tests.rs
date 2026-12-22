//! Two ranks of the tiny model on two threads, their sums through the pair all-reduce's CPU
//! twin, give the whole model's logits.

use std::sync::Arc;

use super::*;
use crate::ggml::Backend;
use crate::gguf::GgufFile;
use crate::model::core::Attention;
use crate::model::core::pair::sum::PairSum;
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
/// rank's own.
#[test]
fn two_ranks_match_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    tiny::write(&path, 11, 8).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let buft = Backend::cpu().unwrap().buffer_type();
    for (attention, cache) in [
        (Attention::Paged, None),
        (Attention::Gather, None),
        (Attention::Paged, Some(3)),
    ] {
        let whole = Model::load(&g, |_| buft).unwrap();
        let (want, _) = two_sequences_of(whole, attention, None, None);
        let sum = Arc::new(PairSum::new([buft, buft], buft, 4096).unwrap());
        let run = |rank: usize| {
            let share = crate::tp_net::shard::view(&g, rank, 2).unwrap();
            let mut m = Model::load(&share, |_| buft).unwrap();
            m.set_tp_pair(Some((sum.clone(), rank)));
            two_sequences_of(m, attention, None, cache)
        };
        let ((a, stats), (b, _)) = std::thread::scope(|s| {
            let other = s.spawn(|| run(1));
            (run(0), other.join().unwrap())
        });
        assert!(!sum.failed());
        assert_eq!(cache.is_some(), stats.is_some_and(|s| s.hits > 0));
        // Both ranks hold the same sums, so the same logits.
        assert_eq!(a, b, "{attention:?}");
        assert_eq!(want.len(), a.len());
        for (i, (w, r)) in want.iter().zip(&a).enumerate() {
            let (diff, scale) = max_diff(w, r);
            // The first chunk differs by the order of the sums alone. Later steps read the
            // earlier ones' keys and values from the F16 cache, where such a difference can
            // round the other way: the bound of the paged and gather paths' comparison.
            let tol = if i < 16 { 2e-5 } else { 2e-3 };
            assert!(
                diff <= tol * scale.max(1.0),
                "{attention:?} cache {cache:?} row {i}: max |diff| {diff} of {scale}"
            );
        }
    }
}
