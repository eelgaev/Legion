//! Steps of two ranks with two stages each (`--tp 2 --gpus 4`, #1438), run directly: the ones the
//! engine only makes while an expert cache is lent, which needs a GPU.

use super::*;
use crate::ggml::Backend;
use crate::model::core::pair::sum::watch;
use crate::model::core::{Group, KV_BLOCK, Logits, SeqInput};
use crate::model::qwen4::tiny;

const MICRO: usize = 16;

/// An executor of the tiny model's share of `rank`, two stages split at layer `cut` (`None`: the
/// whole model on one stage).
fn executor(path: &std::path::Path, rank: Option<(usize, usize, Arc<PairSum>)>) -> Executor {
    let cpu = Backend::cpu().unwrap().buffer_type();
    let whole = GgufFile::open(path).unwrap();
    let share = match &rank {
        Some((rank, ..)) => tp_net::shard::view(&whole, *rank, 2).unwrap(),
        None => whole,
    };
    let mut model = Model::load(&share, |_| cpu).unwrap();
    let mut cuts = vec![0, tiny::N_LAYER];
    if let Some((rank, cut, sum)) = rank {
        model.set_tp_pair(Some((sum, rank)));
        model.set_tp_pair_layers(vec![0, cut]);
        cuts.insert(1, cut);
    }
    let stages = (cuts.windows(2))
        .map(|c| {
            // Two ranks with two stages: no more threads that spin while they wait.
            let mut cpu = Backend::cpu().unwrap();
            cpu.set_threads(1);
            (cpu, c[0]..c[1])
        })
        .collect();
    Executor::new_staged(model, stages, 16, 3, 0).unwrap()
}

/// Two sequences' prompts, then steps in which they decode beside a third one's long prompt: the
/// logits of every step.
fn run(exec: &mut Executor) -> Vec<Vec<f32>> {
    exec.set_pipeline_micro(MICRO);
    let text =
        |n: usize, k: u32| -> Vec<u32> { (0..n as u32).map(|i| (i * k + 7) % 251).collect() };
    let blocks: Vec<Vec<u32>> = (0..3).map(|s| (s * 5..s * 5 + 5).collect()).collect();
    let seq = |s: usize, tokens, n_past, logits| SeqInput {
        tokens,
        n_past,
        blocks: &blocks[s],
        ring: s,
        logits,
        media: None,
        tree: None,
    };
    let (a, b, long) = (text(40, 3), text(40, 5), text(3 * KV_BLOCK, 11));
    let next = [[[21u32], [90]], [[22], [91]]];
    let mut out = Vec::new();
    for (s, p) in [&a, &b].into_iter().enumerate() {
        let g = [Group {
            slot: s,
            seqs: vec![seq(s, &p[..], 0, Logits::Last)],
            verify: false,
        }];
        out.extend(exec.step(&g).unwrap().rows);
    }
    let half = long.len() / 2;
    for (i, piece) in [&long[..half], &long[half..]].into_iter().enumerate() {
        let riders = Group {
            slot: 0,
            seqs: vec![
                seq(0, &next[i][0], 40 + i, Logits::Last),
                seq(1, &next[i][1], 40 + i, Logits::Last),
            ],
            verify: false,
        };
        // Its first piece asks for nothing, the last one for a scored tail over two micro-chunks.
        let logits = [Logits::None, Logits::Tail(MICRO + 4)][i];
        let lead = Group {
            slot: 2,
            seqs: vec![seq(2, piece, i * half, logits)],
            verify: false,
        };
        exec.set_pipeline_riders(true);
        out.extend(exec.step(&[riders, lead]).unwrap().rows);
        // The setting is each step's own.
        exec.set_pipeline_riders(false);
        let alone = [Group {
            slot: 0,
            seqs: vec![seq(0, &[33], 41 + i, Logits::Last)],
            verify: false,
        }];
        if i == 1 {
            out.extend(exec.step(&alone).unwrap().rows);
        }
    }
    out
}

#[test]
fn sequences_beside_a_long_prompt_run_alike_on_both_ranks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("q4.gguf");
    tiny::write_tp(&path, None, 11).unwrap();
    let one = run(&mut executor(&path, None));
    let cpu = Backend::cpu().unwrap().buffer_type();
    for cut in 1..tiny::N_LAYER {
        let pair = || PairSum::new([cpu, cpu], cpu, 1 << 16).unwrap();
        let sum = Arc::new(pair().with_later(vec![pair()]));
        let (link, serve) = crate::node::local::local_link();
        let rank1 = std::thread::spawn({
            let (sum, path) = (sum.clone(), path.clone());
            move || {
                let exec = executor(&path, Some((1, cut, sum.clone())));
                check_exec(&exec, 2, false).unwrap();
                assert!(check_exec(&exec, 1, false).is_err());
                let via = Via::Pair {
                    sum,
                    end: End::Serve(serve),
                    halves: None,
                };
                follow(
                    exec,
                    Start {
                        rank: 1,
                        via,
                        settings: vec![],
                    },
                    16,
                    RingRoom {
                        bufts: vec![],
                        reserve: None,
                    },
                    None,
                    None,
                    2,
                );
            }
        });
        let rank0 = {
            let (sum, path) = (sum.clone(), path.clone());
            move || {
                let mut exec = executor(&path, Some((0, cut, sum.clone())));
                let via = Via::Pair {
                    sum: sum.clone(),
                    end: End::Lead(link, Some(rank1)),
                    halves: None,
                };
                let splits = PairSplits {
                    drafter: false,
                    head: false,
                };
                lead(
                    &mut exec,
                    Start {
                        rank: 0,
                        via,
                        settings: vec![],
                    },
                    16,
                    None,
                    splits,
                )
                .unwrap();
                run(&mut exec)
            }
        };
        let rank0 = std::thread::spawn(rank0);
        watch::wait(Some(&*sum), || rank0.is_finished()).unwrap();
        let two = rank0.join().unwrap();
        assert_eq!(sum.error(), None);
        assert_eq!(one.len(), two.len());
        for (i, (a, b)) in one.iter().zip(&two).enumerate() {
            assert_eq!(a.len(), b.len());
            let most = a.iter().fold(0f32, |m, v| m.max(v.abs()));
            let off = (a.iter().zip(b)).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(off <= 0.01 * most, "cut {cut}, row {i}: {off} of {most}");
        }
    }
}
