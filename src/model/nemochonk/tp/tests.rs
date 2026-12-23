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
        let plan = crate::tp::plan(&[&g], 2).unwrap();
        let pair = |planned| {
            let sum = Arc::new(PairSum::new([buft, buft], buft, 4096).unwrap());
            let run = |rank: usize| {
                let share = if planned {
                    crate::tp::view(&g, 0, &plan, rank)
                } else {
                    crate::tp_net::shard::view(&g, rank, 2)
                }
                .unwrap();
                let mut m = Model::load(&share, |_| buft).unwrap();
                m.set_tp_pair(Some((sum.clone(), rank)));
                if planned {
                    m.set_tp_plan(&plan, rank);
                }
                two_sequences_of(m, attention, None, cache)
            };
            let ((a, stats), (b, _)) = std::thread::scope(|s| {
                let other = s.spawn(|| run(1));
                (run(0), other.join().unwrap())
            });
            assert!(!sum.failed());
            assert_eq!(cache.is_some(), stats.is_some_and(|s| s.hits > 0));
            assert_eq!(bits(&a), bits(&b));
            a
        };
        let a = pair(false);
        assert_eq!(bits(&a), bits(&pair(true)), "{attention:?} cache {cache:?}");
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

fn bits(rows: &[Vec<f32>]) -> Vec<u32> {
    rows.iter().flatten().map(|v| v.to_bits()).collect()
}

#[test]
fn planned_draft_resume_and_rollback() {
    use crate::model::core::{Executor, Logits, Pool};
    use crate::model::nemochonk::tests::{mtp_group, one_seq_step};
    let dir = tempfile::tempdir().unwrap();
    let (m, h) = (dir.path().join("m.gguf"), dir.path().join("h.gguf"));
    tiny::write_with_mtp(&m, &h, 13, 4096).unwrap();
    let files = [m, h].map(|p| GgufFile::open(p).unwrap());
    let plan = crate::tp::plan(&[&files[0], &files[1]], 2).unwrap();
    let cpu = Backend::cpu().unwrap().buffer_type();
    let pair = |planned| {
        let sum = Arc::new(PairSum::new([cpu; 2], cpu, 4096).unwrap());
        let run = |rank| {
            let share = |file: usize| {
                if planned {
                    crate::tp::view(&files[file], file as u32, &plan, rank)
                } else {
                    crate::tp_net::shard::view(&files[file], rank, 2)
                }
                .unwrap()
            };
            let mut model = Model::load(&share(0), |_| cpu).unwrap();
            model.load_mtp(&share(1), |_| cpu).unwrap();
            model.set_tp_pair(Some((sum.clone(), rank)));
            if planned {
                model.set_tp_plan(&plan, rank);
            }
            let mut b = Backend::cpu().unwrap();
            b.set_threads(1);
            let mut e = Executor::new(model, b, 16, 1, 1).unwrap();
            e.enable_spec(4).unwrap();
            e.enable_mtp().unwrap();
            e.capture_hidden(vec![tiny::MIXERS.len() - 1]);
            let p = [2, 5, 9, 4, 7];
            let start = one_seq_step(&mut e, &p, 0, Logits::All, false);
            let bonus = *start.argmax.last().unwrap();
            let blocks: Vec<_> = (0..16).collect();
            let input = [5, 9, 4, 7, bonus];
            let draft = e
                .mtp_step(
                    &[mtp_group(&input, 0, &blocks, Logits::All)],
                    &start.hidden[0],
                )
                .unwrap();
            e.copy_states(&[(Pool::Seq, 0, Pool::Saved, 0)]).unwrap();
            let feed = [bonus, *draft.argmax.last().unwrap(), 8, 11];
            let verify = one_seq_step(&mut e, &feed, p.len(), Logits::All, true);
            e.commit(&[(0, 2)]).unwrap();
            e.wait_commit();
            let next = one_seq_step(&mut e, &[13], p.len() + 2, Logits::All, false);
            e.copy_states(&[(Pool::Saved, 0, Pool::Seq, 0)]).unwrap();
            let resumed = one_seq_step(&mut e, &feed[..2], p.len(), Logits::All, false);
            let clean = one_seq_step(&mut e, &[13], p.len() + 2, Logits::All, false);
            assert_eq!(next.argmax, clean.argmax);
            let rows = [start, verify, next, resumed, clean].map(|o| bits(&o.rows));
            (rows, draft.argmax, bits(&[draft.pmax, draft.hidden]))
        };
        std::thread::scope(|s| {
            let other = s.spawn(|| run(1));
            let a = run(0);
            assert_eq!(a, other.join().unwrap());
            a
        })
    };
    assert_eq!(pair(false), pair(true));
}
