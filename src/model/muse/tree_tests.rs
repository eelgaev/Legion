//! Draft trees ([`crate::model::core::tree`], #1494) through Muse's layers: a tree's rows give
//! the logits their branches give as lines, and a kept path's keys, moved together, are the
//! line's.

use super::*;
use crate::ggml::Backend;
use crate::model::core::tree::{TreeKeep, TreeRows};
use crate::model::core::{Attention, Executor, Group, KV_BLOCK, KvRing, Logits, SeqInput};

/// One user's sequence of a test: its blocks and ring, and the tokens in its cache.
struct Seq {
    blocks: Vec<u32>,
    ring: usize,
    n_past: usize,
}

fn seqs(n: usize, positions: usize) -> Vec<Seq> {
    let per = positions.div_ceil(KV_BLOCK);
    (0..n)
        .map(|s| Seq {
            // Dealt in turn: no sequence's blocks lie together.
            blocks: (0..per).map(|b| (b * n + s) as u32).collect(),
            ring: s,
            n_past: 0,
        })
        .collect()
}

/// One step of every sequence's `rows` tokens (trees or lines).
fn step(
    exec: &mut Executor,
    seqs: &[Seq],
    rows: &[(&[u32], Option<&TreeRows>)],
    logits: Logits,
) -> crate::model::core::StepOutput {
    let seqs = (seqs.iter().zip(rows))
        .map(|(s, &(tokens, tree))| SeqInput {
            tokens,
            n_past: s.n_past,
            blocks: &s.blocks,
            ring: s.ring,
            logits,
            media: None,
            tree,
        })
        .collect();
    let group = Group {
        slot: 0,
        seqs,
        verify: true,
    };
    exec.step(&[group]).unwrap()
}

fn prefill(exec: &mut Executor, seqs: &mut [Seq], prompts: &[Vec<u32>], chunk: usize) {
    for (i, s) in seqs.iter_mut().enumerate() {
        for tokens in prompts[i].chunks(chunk) {
            let seq = SeqInput {
                tokens,
                n_past: s.n_past,
                blocks: &s.blocks,
                ring: s.ring,
                logits: Logits::Greedy,
                media: None,
                tree: None,
            };
            exec.step(&[Group {
                slot: i,
                seqs: vec![seq],
                verify: false,
            }])
            .unwrap();
            s.n_past += tokens.len();
        }
    }
}

/// The tokens on the way to row `i`.
fn branch(tree: &TreeRows, tokens: &[u32], i: usize) -> Vec<u32> {
    tree.path(i).iter().map(|&j| tokens[j]).collect()
}

#[test]
fn tree_rows_are_their_branches() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    tiny::write(&path, 3).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let cpu = || {
        let mut b = Backend::cpu().unwrap();
        b.set_threads(1);
        b
    };
    // The paged path is equal to the bit. The gathered one rounds: up to 1.01e-4 off on x86 with
    // AVX-512 (1.2e-4 on POWER9 after a kept path), where a plain line without any tree is 1.3e-4
    // off between ggml's default and reference kernels; an unmasked row is 0.47 off.
    let limits = Limits {
        paged: 1e-5,
        gather: 1e-3,
    };
    // One ends just before a block edge, so its tree crosses it.
    rows_are_their_branches(&gguf, tiny::WINDOW as usize, [61, 130], &cpu, limits);
}

/// How far a tree's row may be from its branch, by the attention path. Without a tree too, the
/// gathered path's matmuls round by where a row stands in the step, and a GPU's all do. The
/// gathered path also sums a tree's row with the masked ones between its own, and the F16 cache
/// can make a whole step of its last bit.
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub(crate) paged: f32,
    pub(crate) gather: f32,
}

/// A tiny model (`gguf`, its sliding window `window`), two sequences of `at` tokens: every row of
/// a tree of the first against its branch as a line, then the step after a kept path against the
/// step after the line; over blocks and rings, paged and gathered.
pub(crate) fn rows_are_their_branches(
    gguf: &GgufFile,
    window: usize,
    at: [usize; 2],
    backend: &dyn Fn() -> Backend,
    limits: Limits,
) {
    // 0 - 1 - 3 - 6    and off them 5 under 1, 7 under 4.
    //   \ 2 - 4 - 7
    let tree = TreeRows::new(&[0, 0, 1, 2, 1, 3, 4]).unwrap();
    let tokens = [9u32, 4, 31, 7, 12, 40, 22, 5];
    let line = [3u32, 17, 28];
    let (mut report, mut failed) = (Vec::new(), false);
    for (attention, ring, cells) in [
        (Attention::Paged, false, false),
        (Attention::Paged, true, false),
        (Attention::Gather, false, false),
        (Attention::Gather, true, false),
        (Attention::Gather, true, true),
    ] {
        let label = format!("{attention:?}, ring {ring}, cells {cells}");
        let new = || {
            let b = backend();
            let mut m = Model::load(gguf, |_| b.buffer_type()).unwrap();
            m.set_cell_gather(cells);
            let n = m.hp.n_layer;
            let ring = ring.then(|| KvRing::for_window(window, 64, 2));
            let types = Default::default();
            let mut e =
                Executor::new_staged_ring(m, vec![(b, 0..n)], 8, 2, 0, ring, types).unwrap();
            e.set_attention(attention);
            e.enable_spec(tokens.len()).unwrap();
            let mut s = seqs(2, 256);
            let prompt = |n: usize, k: u32| (0..n as u32).map(|i| (i * k + 3) % 50).collect();
            prefill(&mut e, &mut s, &[prompt(at[0], 7), prompt(at[1], 11)], 32);
            (e, s)
        };
        let (mut e, s) = new();
        let limit = match attention {
            Attention::Gather => limits.gather,
            _ => limits.paged,
        };
        let near = |a: &[f32], b: &[f32], what: &str| {
            let (diff, scale) = super::tests::max_diff(a, b);
            assert!(
                diff <= limit * scale.max(1.0),
                "{label}, {what}: {diff} of {scale}"
            );
        };
        let as_tree = (&tokens[..], Some(&tree));
        // Beside a line of as many rows, as a sequence that drafts no tree is.
        let both = step(&mut e, &s, &[as_tree, (&tokens[..], None)], Logits::All);
        let alone = step(&mut e, &s[1..], &[(&tokens[..], None)], Logits::All);
        for i in 0..tokens.len() {
            near(
                &both.rows[tokens.len() + i],
                &alone.rows[i],
                "the line beside",
            );
        }
        for i in 0..tokens.len() {
            // As long a line as the tree has rows, and as many logits: matmuls round by their shape.
            let mut b = branch(&tree, &tokens, i);
            let n = b.len();
            b.resize(tokens.len(), 1);
            let out = step(&mut e, &s[..1], &[(&b, None)], Logits::All);
            near(&both.rows[i], &out.rows[n - 1], &format!("row {i}"));
        }
        // Rows that see their whole step, as without the mask, are far outside that limit.
        let whole = step(&mut e, &s[..1], &[(&tokens[..], None)], Logits::All);
        for i in 2..tokens.len() {
            let (diff, _) = super::tests::max_diff(&both.rows[i], &whole.rows[i]);
            assert!(diff > 100.0 * limit, "{label}, row {i} unmasked: {diff}");
        }
        // A path kept, its keys moved together: the next step is the line's.
        let after = |keep: &[usize]| {
            let (mut e, mut s) = new();
            step(&mut e, &s[..1], &[as_tree], Logits::All);
            e.keep_tree_paths(&[TreeKeep {
                blocks: &s[0].blocks,
                ring: s[0].ring,
                n_past: s[0].n_past,
                path: keep,
            }])
            .unwrap();
            s[0].n_past += keep.len();
            step(&mut e, &s[..1], &[(&line, None)], Logits::All)
        };
        let want = |i: usize| {
            let (mut e, mut s) = new();
            // As long a line as the tree has rows here too; the next step writes over the filling.
            let mut b = branch(&tree, &tokens, i);
            let n = b.len();
            b.resize(tokens.len(), 1);
            step(&mut e, &s[..1], &[(&b, None)], Logits::All);
            s[0].n_past += n;
            step(&mut e, &s[..1], &[(&line, None)], Logits::All)
        };
        let worst = |keep: &[usize], i: usize| {
            let (a, b) = (after(keep), want(i));
            (0..line.len())
                .map(|r| {
                    let (diff, scale) = super::tests::max_diff(&a.rows[r], &b.rows[r]);
                    diff / scale.max(1.0)
                })
                .fold(0f32, f32::max)
        };
        // Rows 0 and 1 stand where they belong: no key moves. The last keep takes a row of
        // another branch at its end.
        let stay = worst(&tree.path(1), 1);
        let moved = worst(&tree.path(7), 7);
        let wrong = worst(&[0, 2, 4, 6], 7);
        report.push(format!(
            "{label}: no moves {stay:.2e}, moved {moved:.2e}, wrong row {wrong:.2e} (limit {limit:.0e})"
        ));
        failed |= stay > limit || moved > limit || wrong < 100.0 * limit;
    }
    let report = report.join("\n");
    println!("{report}");
    assert!(!failed, "the step after a kept path:\n{report}");
}

/// The real model, for #1494's first question: how close a tree's rows are to their branches as
/// lines, next to how close a line is to itself at other widths, and what the mask and the key
/// moves cost. Reads `LEGION_TEST_KV_MODEL` (the GGUF) and `LEGION_TEST_KV_TEXT` (a text file of
/// some 20,000 tokens or more).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU (compute capability 8.0+); needs a model (Muse Glimmer 1.5 GGUF); timing"]
fn cuda_real_model_tree_steps() {
    use crate::ggml::{DeviceKind, device_by_kind};
    use std::time::Instant;
    let gguf = std::env::var("LEGION_TEST_KV_MODEL").expect("LEGION_TEST_KV_MODEL");
    let gguf = GgufFile::open(gguf).unwrap();
    let text = std::env::var("LEGION_TEST_KV_TEXT").expect("LEGION_TEST_KV_TEXT");
    let text = std::fs::read_to_string(text).unwrap();
    let ids = crate::tokenizer::Tokenizer::from_gguf(&gguf)
        .unwrap()
        .encode(&text, true);
    let users = 4;
    // Two past the window, two inside it, none at a block's start.
    let lens = [3001usize, 700, 5010, 1530];
    assert!(ids.len() > lens.iter().sum::<usize>() + 40 * users);
    let gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let mut m = Model::load(&gguf, |_| gpu.buffer_type()).unwrap();
    m.set_cell_gather(false);
    let (n, window) = (m.hp.n_layer, m.hp.arch.swa_window());
    let ring = KvRing::for_window(window, 1024, users);
    let per = 6144;
    let blocks = users * per / KV_BLOCK;
    let types = Default::default();
    let mut e =
        Executor::new_staged_ring(m, vec![(gpu, 0..n)], blocks, users, 0, Some(ring), types)
            .unwrap();
    e.set_attention(Attention::Paged);
    e.enable_spec(32).unwrap();
    let mut s = seqs(users, per);
    let mut at = 0;
    let mut prompts = Vec::new();
    let mut next: Vec<Vec<u32>> = Vec::new();
    for l in lens {
        prompts.push(ids[at..at + l].to_vec());
        next.push(ids[at + l..at + l + 40].to_vec());
        at += l + 40;
    }
    prefill(&mut e, &mut s, &prompts, 1024);

    // A tree of `r` rows as growth would make one: the text itself as the main line (half the
    // rows), and side branches off its first rows, two rows each, of other tokens.
    let grown = |r: usize, next: &[u32]| -> (TreeRows, Vec<u32>) {
        let main = r / 2;
        let mut parents: Vec<usize> = (0..main - 1).collect();
        let mut tokens = next[..main].to_vec();
        while tokens.len() < r {
            let side = tokens.len() - main;
            // A side row hangs under main row `side / 2`, its child under it.
            parents.push(if side % 2 == 0 {
                side / 2
            } else {
                tokens.len() - 1
            });
            tokens.push(next[39 - side % 20]);
        }
        (TreeRows::new(&parents).unwrap(), tokens)
    };
    let log_softmax = |x: &[f32]| -> Vec<f64> {
        let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let l = x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln() + m;
        x.iter().map(|&v| v as f64 - l).collect()
    };
    // (max |logit difference|, the largest KL, argmaxes that differ, rows)
    let add = |acc: &mut (f32, f64, usize, usize), a: &[f32], b: &[f32]| {
        let top = |x: &[f32]| (0..x.len()).max_by(|&i, &j| x[i].total_cmp(&x[j]));
        let (p, q) = (log_softmax(a), log_softmax(b));
        let kl: f64 = p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum();
        acc.0 = acc.0.max(super::tests::max_diff(a, b).0);
        acc.1 = acc.1.max(kl);
        acc.2 += usize::from(top(a) != top(b));
        acc.3 += 1;
    };
    let widths = [8usize, 16, 24, 32];
    for u in 0..users {
        let s = &s[u..u + 1];
        let mut trees = (0f32, 0f64, 0, 0);
        let mut lines = (0f32, 0f64, 0, 0);
        for r in widths {
            let (tree, tokens) = grown(r, &next[u]);
            // A line given as a tree: the same bits.
            let line = TreeRows::line(r).unwrap();
            let a = step(&mut e, s, &[(&next[u][..r], None)], Logits::All).rows;
            let b = step(&mut e, s, &[(&next[u][..r], Some(&line))], Logits::All).rows;
            assert!(
                a == b,
                "user {u}: a line of {r} rows as a tree is not the line"
            );
            let got = step(&mut e, s, &[(&tokens, Some(&tree))], Logits::All).rows;
            for (i, got) in got.iter().enumerate() {
                let b = branch(&tree, &tokens, i);
                let alone = step(&mut e, s, &[(&b, None)], Logits::Last).rows;
                add(&mut trees, got, &alone[0]);
                // The same branch as the start of a longer line.
                for w in widths.into_iter().filter(|&w| w > b.len()) {
                    let mut long = b.clone();
                    long.extend_from_slice(&next[u][..w - b.len()]);
                    let first = Logits::First(b.len());
                    let wide = step(&mut e, s, &[(&long, None)], first).rows;
                    add(&mut lines, &wide[b.len() - 1], &alone[0]);
                }
            }
        }
        for (what, (diff, kl, top, n)) in [("tree", trees), ("line at other widths", lines)] {
            println!(
                "EXACT at {}: {what} against its branch alone: {n} rows, max |logit diff| \
                 {diff:.3e}, max KL {kl:.3e}, {top} other argmaxes",
                lens[u]
            );
        }
        // A kept path, then a step: against the line's.
        let (tree, tokens) = grown(32, &next[u]);
        let kept = tree.path(31);
        let mut after = Vec::new();
        for moved in [true, false] {
            if moved {
                step(&mut e, s, &[(&tokens, Some(&tree))], Logits::All);
                e.keep_tree_paths(&[TreeKeep {
                    blocks: &s[0].blocks,
                    ring: s[0].ring,
                    n_past: s[0].n_past,
                    path: &kept,
                }])
                .unwrap();
            } else {
                let b = branch(&tree, &tokens, 31);
                step(&mut e, s, &[(&b, None)], Logits::All);
            }
            let then = [Seq {
                blocks: s[0].blocks.clone(),
                ring: s[0].ring,
                n_past: s[0].n_past + kept.len(),
            }];
            after.push(step(&mut e, &then, &[(&next[u][20..28], None)], Logits::All).rows);
        }
        let mut acc = (0f32, 0f64, 0, 0);
        for (a, b) in after[0].iter().zip(&after[1]) {
            add(&mut acc, a, b);
        }
        println!(
            "EXACT at {}: the step after a kept path of {} rows: max |logit diff| {:.3e}, max \
             KL {:.3e}, {} other argmaxes",
            lens[u],
            kept.len(),
            acc.0,
            acc.1,
            acc.2
        );
    }

    // The cost: lines and trees of equal rows in turn, greedy rows as a verify step's.
    let median = |x: &mut Vec<f64>| {
        x.sort_by(f64::total_cmp);
        x[x.len() / 2]
    };
    for users in [1usize, 4] {
        for r in widths {
            let grown: Vec<_> = (0..users).map(|u| grown(r, &next[u])).collect();
            let s = &s[..users];
            let lines: Vec<_> = grown.iter().map(|g| (&g.1[..], None)).collect();
            let trees: Vec<_> = grown.iter().map(|g| (&g.1[..], Some(&g.0))).collect();
            let kept: Vec<_> = grown.iter().map(|g| g.0.path(r - 1)).collect();
            // The main line whole but its first row's sibling: the most moves a round has.
            let long: Vec<usize> = std::iter::once(0).chain(2..16.min(r)).collect();
            let keeps = |path: &dyn Fn(usize) -> Vec<usize>| -> Vec<Vec<usize>> {
                (0..users).map(path).collect()
            };
            let paths = [keeps(&|u| kept[u].clone()), keeps(&|_| long.clone())];
            let logits = Logits::FirstGreedy(r);
            let mut t: [Vec<f64>; 5] = Default::default();
            for i in 0..48 {
                let mut run = |e: &mut Executor, k: usize, paths: Option<&[Vec<usize>]>| {
                    let t0 = Instant::now();
                    let rows = if k == 0 { &lines } else { &trees };
                    step(e, s, rows, logits);
                    if let Some(paths) = paths {
                        let t1 = Instant::now();
                        let keeps: Vec<_> = (s.iter().zip(paths))
                            .map(|(s, path)| TreeKeep {
                                blocks: &s.blocks,
                                ring: s.ring,
                                n_past: s.n_past,
                                path,
                            })
                            .collect();
                        e.keep_tree_paths(&keeps).unwrap();
                        t[3].push(t1.elapsed().as_secs_f64() * 1e3);
                        e.quiesce().unwrap();
                        t[4].push(t1.elapsed().as_secs_f64() * 1e3);
                    }
                    t[if paths.is_some() { 2 } else { k }].push(t0.elapsed().as_secs_f64() * 1e3);
                };
                // The first rounds build the graphs.
                if i == 8 {
                    t = Default::default();
                    continue;
                }
                let order = if i % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] };
                for k in order {
                    match k {
                        2 => run(&mut e, 1, Some(&paths[i / 2 % 2])),
                        k => run(&mut e, k, None),
                    }
                }
            }
            let [line, tree, moved, launch, moves] = &mut t;
            println!(
                "COST {users} users, {r} rows: line {:.2} ms, tree {:.2} ms, tree and moves \
                 {:.2} ms; moves alone {:.3} ms ({:.3} ms on the host)",
                median(line),
                median(tree),
                median(moved),
                median(moves),
                median(launch)
            );
        }
    }
}
