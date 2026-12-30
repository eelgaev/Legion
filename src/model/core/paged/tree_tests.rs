//! Draft trees' rows ([`attention_tree`], #1494) against an f64 sum over each row's own keys (the
//! cached ones in its window, its ancestors, itself), and a line given as a tree against the line,
//! bit for bit.

use super::tests::{f16_bytes, max_abs_diff, noise, round_pool_f16};
use super::*;
use crate::ggml::{Backend, ComputeAllocator};
use crate::model::core::tree::TreeRows;
use crate::model::core::{KV_BLOCK, KvRing};

/// Parents of a tree of `n` rows, any earlier row each (so depths do not rise with the row).
fn parents(n: usize, seed: u64) -> Vec<usize> {
    let mut x = seed | 1;
    (0..n - 1)
        .map(|i| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Mostly the row before, else anywhere earlier.
            let r = (x >> 33) as usize;
            if r.is_multiple_of(3) {
                r / 3 % (i + 1)
            } else {
                i
            }
        })
        .collect()
}

/// One batch of trees (a sequence each, at `n_past`), the keys in blocks or in rings.
#[allow(clippy::too_many_arguments)]
fn tree_case(
    backend: &mut Backend,
    [d, n_head, n_head_kv]: [usize; 3],
    window: usize,
    ringed: bool,
    n_past: &[usize],
    trees: &[TreeRows],
    tol: f32,
) {
    let (ns, n_tok) = (n_past.len(), trees[0].len());
    let row = d * n_head_kv;
    let ring = KvRing::for_window(window, 64, ns);
    let width = if ringed {
        ring.blocks
    } else {
        (n_past.iter().max().unwrap() + n_tok).div_ceil(KV_BLOCK)
    };
    // Sequence s's entry e: blocks dealt in turn, so no sequence's lie together.
    let block = |s: usize, e: usize| if ringed { s * width + e } else { e * ns + s };
    let cell = |s: usize, p: usize| {
        let e = p / KV_BLOCK % if ringed { width } else { usize::MAX };
        block(s, e) * KV_BLOCK + p % KV_BLOCK
    };
    let cells = width * ns * KV_BLOCK;
    let ctx = Context::new(64, 64);
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input();
    let q = input(
        types::F32,
        &[d as i64, n_head as i64, n_tok as i64, ns as i64],
    );
    let k = input(types::F16, &[row as i64, cells as i64]);
    let v = input(types::F16, &[row as i64, cells as i64]);
    let table = input(types::I32, &[width as i64, ns as i64]);
    let past = |ne: usize| input(types::I32, &[(ns + 2 * n_tok * ne) as i64]);
    let (p_tree, p_line) = (past(ns), past(ns));
    let scratch_ne = scratch_shape(d as i64, n_head as i64, n_head_kv as i64, n_tok, ns);
    let scratch = input(types::F32, &scratch_ne);
    let scale = 1.0 / (d as f32).sqrt();
    let r = if ringed { width } else { 0 };
    let tree = |p: Tensor<'_>| {
        // SAFETY of lifetimes: the same context's tensors.
        ctx.view_1d(ctx.wrap(p.raw()), (2 * n_tok * ns) as i64, ns * 4)
    };
    let outs = [
        attention_tree(
            &ctx,
            q,
            k,
            v,
            table,
            p_tree,
            scratch,
            scale,
            window,
            r,
            tree(p_tree),
        ),
        attention_tree(
            &ctx,
            q,
            k,
            v,
            table,
            p_line,
            scratch,
            scale,
            window,
            r,
            tree(p_line),
        ),
        attention_with(&ctx, q, k, v, table, p_line, scratch, scale, window, r),
    ]
    .map(|o| o.as_output());
    let mut graph = ctx.new_graph(64);
    for o in outs {
        graph.expand(o);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let qv: Vec<f32> = noise(q.elements(), 5).iter().map(|x| 2.0 * x).collect();
    let (mut kv, mut vv) = (noise(k.elements(), 31), noise(v.elements(), 47));
    q.set_f32(&qv);
    k.set_bytes(&f16_bytes(&kv));
    v.set_bytes(&f16_bytes(&vv));
    round_pool_f16(&mut kv);
    round_pool_f16(&mut vv);
    let t: Vec<i32> = (0..ns)
        .flat_map(|s| (0..width).map(move |e| (s, e)))
        .map(|(s, e)| block(s, e) as i32)
        .collect();
    table.set_i32(&t);
    let first: Vec<i32> = n_past.iter().map(|&p| p as i32).collect();
    let line = TreeRows::line(n_tok).unwrap();
    let with = |rows: Vec<i32>| [first.clone(), rows].concat();
    p_tree.set_i32(&with(trees.iter().flat_map(|t| t.data()).collect()));
    p_line.set_i32(&with((0..ns).flat_map(|_| line.data()).collect()));
    backend.compute(&graph).unwrap();
    let [got, as_tree, as_line] = outs.map(|o| o.to_f32());
    assert_eq!(as_tree, as_line, "a line as a tree is the line");

    let g = n_head / n_head_kv;
    let mut want = Vec::with_capacity(got.len());
    for (s, tree) in trees.iter().enumerate() {
        for t in 0..n_tok {
            let pos = n_past[s] + tree.depth(t);
            let lo = if window > 0 {
                (pos + 1).saturating_sub(window)
            } else {
                0
            };
            let keys: Vec<usize> = (lo..n_past[s])
                .chain(tree.path(t).into_iter().map(|j| n_past[s] + j))
                .map(|p| cell(s, p) * row)
                .collect();
            for h in 0..n_head {
                let at = ((s * n_tok + t) * n_head + h) * d;
                let head = h / g * d;
                let dot = |c: &usize| -> f64 {
                    let k = &kv[c + head..][..d];
                    qv[at..at + d]
                        .iter()
                        .zip(k)
                        .map(|(a, b)| *a as f64 * *b as f64)
                        .sum()
                };
                let x: Vec<f64> = keys.iter().map(|c| dot(c) * scale as f64).collect();
                let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = x.iter().map(|x| (x - max).exp()).collect();
                let sum: f64 = w.iter().sum();
                want.extend((0..d).map(|i| {
                    let o: f64 = (keys.iter().zip(&w))
                        .map(|(c, w)| w * vv[c + head + i] as f64)
                        .sum();
                    (o / sum) as f32
                }));
            }
        }
    }
    let diff = max_abs_diff(&got, &want);
    println!(
        "d {d}, {n_head}/{n_head_kv} heads, {n_tok} rows, window {window}, ring {ringed}, at \
         {n_past:?}: max |diff| {diff:.2e}"
    );
    assert!(diff < tol, "max |diff| {diff}");
    if trees.iter().any(|t| *t != line) {
        assert_ne!(got, as_line, "a tree is not its rows as a line");
    }
}

/// Trees of every size around block edges, the window's start and a ring's end.
fn tree_cases(backend: &mut Backend, shape: [usize; 3], tol: f32) {
    let tree = |n: usize, seed: u64| TreeRows::new(&parents(n, seed)).unwrap();
    for n in [2, 3, 5, 8, 17, 31, 32] {
        for (window, ringed) in [(0, false), (70, false), (70, true)] {
            tree_case(backend, shape, window, ringed, &[60], &[tree(n, 7)], tol);
            // Past the ring's end and across a block edge, beside one that has just begun.
            let two = [tree(n, 11), tree(n, 23)];
            tree_case(backend, shape, window, ringed, &[310, 1], &two, tol);
        }
    }
}

#[test]
fn trees_see_their_path_only() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    // The CPU op rounds the query and the weights to F16. Gemma 4's sliding-window and global
    // layers have 2 and 8 query heads a kv head.
    for shape in [[16, 4, 2], [16, 16, 2]] {
        tree_cases(&mut cpu, shape, 2e-3);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU (compute capability 8.0+)"]
fn cuda_trees_see_their_path_only() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    // Muse Glimmer's heads, then Gemma 4 31B's sliding-window and global layers'.
    let shapes = [[128, 32, 2], [256, 32, 16], [512, 32, 4]];
    for shape in shapes {
        let [d, heads, kv] = shape.map(|x| x as i64);
        assert!(tree_supported(d, heads, kv));
        tree_cases(&mut gpu, shape, 1e-3);
    }
    // Long contexts, as a chat's.
    let trees: Vec<_> = (0..4)
        .map(|s| TreeRows::new(&parents(32, s + 40)).unwrap())
        .collect();
    let at = [5000, 2047, 2048, 63];
    for shape in shapes {
        for (window, ringed) in [(0, false), (1024, true), (2048, false), (2048, true)] {
            tree_case(&mut gpu, shape, window, ringed, &at, &trees, 1e-3);
        }
    }
}
