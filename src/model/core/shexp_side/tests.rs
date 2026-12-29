//! `--shexp-side`: the op against ggml's chain on the values the copies decode to, on the CPU and
//! (the kernels) on a GPU against the CPU.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};
use crate::hf::dense_fp8::{quantize_row, row_scale};

const K: usize = 256;
const FF: usize = 96;

fn noise(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

/// A copy of `rows` rows of `k` values: codes, scales, and the values they decode to.
fn copy_of(k: usize, rows: usize, seed: u64) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let vals = noise(k * rows, seed, 0.05);
    let (mut codes, mut scales, mut dec) = (vec![0u8; rows * k], Vec::new(), Vec::new());
    for r in 0..rows {
        let (row, out) = (&vals[r * k..][..k], &mut codes[r * k..][..k]);
        let s = row_scale(row).unwrap();
        quantize_row(row, s, out);
        dec.extend(out.iter().map(|&b| crate::model::fp8::e4m3_to_f32(b) * s));
        scales.push(s);
    }
    (codes, scales, dec)
}

/// The op's output and logits at `n` tokens, from FP8 copies or (`bf16`) BF16 matrices (`chain`:
/// ggml's nodes on the decoded values), with a node of the compute stream between the op and its
/// join.
fn run(b: &mut Backend, n: usize, chain: bool, bf16: bool) -> (Vec<f32>, Vec<f32>) {
    let copies =
        [(K, FF, 1), (K, FF, 2), (FF, K, 3)].map(|(k, m, seed)| (k, m, copy_of(k, m, seed)));
    let ctx = Context::new(64, 64);
    // The matrices (and `h`, which `fits` compares) in memory of their own, as a model's are: the
    // kernels start after the node, and a graph's buffer gives what only the node reads to the ops
    // between.
    let weights = Context::new(8, 0);
    let mut inputs = Vec::new();
    let ws = copies.each_ref().map(|(k, m, (codes, scales, dec))| {
        let ne = [*k as i64, *m as i64];
        if chain {
            let w = weights.new_tensor(types::F32, &ne);
            inputs.push((
                w,
                dec.iter()
                    .map(|v| match bf16 {
                        true => f32::from_bits(v.to_bits() & 0xffff_0000),
                        false => *v,
                    })
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ));
            (w, w)
        } else if bf16 {
            let w = weights.new_tensor(types::BF16, &ne);
            let top = |v: &f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
            inputs.push((w, dec.iter().flat_map(top).collect()));
            plain(w)
        } else {
            let w = weights.new_tensor(types::I8, &ne);
            let s = weights.new_tensor(types::F32, &[ne[1]]);
            inputs.push((w, codes.clone()));
            inputs.push((s, scales.iter().flat_map(|v| v.to_le_bytes()).collect()));
            (w, s)
        }
    });
    let gi = weights.new_tensor(types::F32, &[K as i64, 1]);
    let h = weights.new_tensor(types::F32, &[K as i64, n as i64]);
    weights.alloc_tensors(b.buffer_type()).unwrap();
    let mut graph = ctx.new_graph(64);
    let [gate, up, down] = ws;
    let (sh, g) = if chain {
        let act = ctx.swiglu_split(ctx.mul_mat(gate.0, h), ctx.mul_mat(up.0, h));
        (ctx.mul_mat(down.0, act), ctx.mul_mat(gi, h))
    } else {
        assert!(fits(gate, up, down, gi, h));
        let (node, sh, g) = shexp(&ctx, gate, up, down, gi, h);
        graph.expand(node);
        let beside = ctx.mul(h, h);
        graph.expand(beside);
        graph.expand(crate::model::core::l2_prefetch::side_join(
            &ctx,
            start(&ctx, node, beside),
            &[node, h],
        ));
        (sh, g)
    };
    let (sh, g) = (ctx.cont(sh).as_output(), ctx.cont(g).as_output());
    graph.expand(sh);
    graph.expand(g);
    ctx.alloc_graph(&graph, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    for (t, bytes) in &inputs {
        t.set_bytes(bytes);
    }
    gi.set_f32(&noise(K, 5, 0.1));
    h.set_f32(&noise(K * n, 6, 2.0));
    b.compute(&graph).unwrap();
    (sh.to_f32(), g.to_f32())
}

fn close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len());
    // `f32::max` drops a NaN.
    let finite = a.iter().chain(b).all(|v| v.is_finite());
    assert!(finite, "{what}: a value is not finite");
    let max = b.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let err = (a.iter().zip(b)).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(err < 1e-4 * max, "{what}: {err} of {max}");
}

#[test]
fn the_op_is_the_chain_on_decoded_copies() {
    let mut b = Backend::cpu().unwrap();
    for (n, bf16) in [(1, false), (4, false), (9, false), (1, true), (16, true)] {
        let (op, chain) = (run(&mut b, n, false, bf16), run(&mut b, n, true, bf16));
        close(&op.0, &chain.0, "output");
        close(&op.1, &chain.1, "gate logits");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_kernels_are_the_cpu_reference() {
    let Some(dev) = crate::ggml::gpu_device() else {
        eprintln!("skipped: no CUDA device");
        return;
    };
    let (mut gpu, mut cpu) = (dev.init().unwrap(), Backend::cpu().unwrap());
    for (n, bf16) in (1..=9)
        .map(|n| (n, false))
        .chain((1..=16).map(|n| (n, true)))
    {
        let (g, c) = (run(&mut gpu, n, false, bf16), run(&mut cpu, n, false, bf16));
        close(&g.0, &c.0, "output");
        close(&g.1, &c.1, "gate logits");
    }
}

#[test]
fn off_by_default_and_only_small_steps() {
    assert!(!on());
    let ctx = Context::new(16, 0);
    let copy = |k: usize, m: usize| {
        (
            ctx.new_tensor(types::I8, &[k as i64, m as i64]),
            ctx.new_tensor(types::F32, &[m as i64]),
        )
    };
    let (gate, up, down) = (copy(K, FF), copy(K, FF), copy(FF, K));
    let gi = ctx.new_tensor(types::F32, &[K as i64, 1]);
    let h = |n: i64| ctx.new_tensor(types::F32, &[K as i64, n]);
    assert!(fits(gate, up, down, gi, h(9)));
    assert!(!fits(gate, up, down, gi, h(10)));
    assert!(!fits(gate, down, down, gi, h(2)));
}

/// Stage graphs learn from the join which node forked, and from another join nothing.
#[test]
fn the_join_names_its_fork() {
    use crate::model::core::l2_prefetch::{fork_of, side_join};
    let ctx = Context::new(32, 0);
    let copy = |k: usize, m: usize| {
        (
            ctx.new_tensor(types::I8, &[k as i64, m as i64]),
            ctx.new_tensor(types::F32, &[m as i64]),
        )
    };
    let (gate, up, down) = (copy(K, FF), copy(K, FF), copy(FF, K));
    let gi = ctx.new_tensor(types::F32, &[K as i64, 1]);
    let h = ctx.new_tensor(types::F32, &[K as i64, 3]);
    let (node, ..) = shexp(&ctx, gate, up, down, gi, h);
    let beside = ctx.mul(h, h);
    // SAFETY: nodes of a live context.
    let fork = |t: Tensor<'_>| unsafe {
        fork_of(crate::ggml::op_of(t.raw()).unwrap(), &*t.raw()).map(|f| f as usize)
    };
    assert_eq!(
        fork(side_join(&ctx, beside, &[node, h])),
        Some(node.raw() as usize)
    );
    let started = start(&ctx, node, beside);
    assert_eq!(
        fork(side_join(&ctx, started, &[node, h])),
        Some(node.raw() as usize)
    );
    assert_eq!(fork(side_join(&ctx, beside, &[h])), None);
    assert_eq!((fork(node), fork(started)), (None, None));
}

/// The shared expert's output of `n` tokens with matrices of `(k, ff, m)`: [`wide`] beside another
/// node (`op`), or the nodes `Model::shexp` makes.
fn run_wide(
    b: &mut Backend,
    (k, ff, m): (usize, usize, usize),
    n: usize,
    small: SmallBatch,
    op: bool,
) -> Vec<f32> {
    let ctx = Context::new(64, 64);
    // In memory of their own: the graph's allocator gives an input's memory to later nodes, here to
    // one that runs beside the op.
    let own = Context::new(7, 0);
    let h = own.new_tensor(types::F32, &[k as i64, n as i64]);
    let mut inputs = Vec::new();
    let mut copy = |k: usize, m: usize, seed: u64| {
        let (codes, scales, _) = copy_of(k, m, seed);
        let w = own.new_tensor(types::I8, &[k as i64, m as i64]);
        let s = own.new_tensor(types::F32, &[m as i64]);
        inputs.push((w, codes));
        inputs.push((s, scales.iter().flat_map(|v| v.to_le_bytes()).collect()));
        (w, s)
    };
    let (gate, up, down) = (copy(k, ff, 1), copy(k, ff, 2), copy(ff, m, 3));
    own.alloc_tensors(b.buffer_type()).unwrap();
    let mut graph = ctx.new_graph(64);
    let sh = if op {
        assert!(fits_wide(gate, up, down, h, small));
        let (node, sh, rows) = wide(&ctx, gate, up, down, h, small);
        graph.expand(node);
        let beside = ctx.mul(h, h);
        graph.expand(crate::model::core::l2_prefetch::side_join(
            &ctx,
            beside,
            &[node, rows],
        ));
        sh
    } else {
        let [g, u] = [gate, up].map(|(w, s)| fp8::mul_mat_small(&ctx, w, h, Some(s), small));
        fp8::mul_mat_small(&ctx, down.0, ctx.swiglu_split(g, u), Some(down.1), small)
    };
    let sh = ctx.cont(sh).as_output();
    graph.expand(sh);
    ctx.alloc_graph(&graph, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    for (t, bytes) in &inputs {
        t.set_bytes(bytes);
    }
    h.set_f32(&noise(k * n, 6, 2.0));
    b.compute(&graph).unwrap();
    sh.to_f32()
}

#[test]
fn wide_steps_are_the_chain_on_the_cpu() {
    let mut b = Backend::cpu().unwrap();
    for n in [10, 32] {
        let small = SmallBatch::default();
        let [op, chain] = [true, false].map(|op| run_wide(&mut b, (K, FF, K), n, small, op));
        close(&op, &chain, "output");
    }
}

/// Beside other work, a wide step gives the bits of the nodes it stands for, every time: for Flash-Next's
/// shared expert whole and as a rank of two holds it, on both GEMMs.
#[test]
#[ignore = "needs a GPU (compute capability 8.0+)"]
fn wide_steps_keep_the_chains_bits() {
    let mut gpu = crate::ggml::gpu_device()
        .expect("a CUDA device")
        .init()
        .unwrap();
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let mut moved = 0;
    for shape in [(2560, 320, 2560), (2560, 640, 2560), (K, FF, K)] {
        for sliced_k in [true, false] {
            let small = SmallBatch {
                sliced_k,
                ..SmallBatch::default()
            };
            for n in [10, 17, 24, 28, 31, 32] {
                let chain = run_wide(&mut gpu, shape, n, small, false);
                let op = run_wide(&mut gpu, shape, n, small, true);
                assert!(op.iter().chain(&chain).all(|v| v.is_finite()));
                let (mut ops, mut chains) = (0, 0);
                for _ in 0..20 {
                    ops += usize::from(!same(&op, &run_wide(&mut gpu, shape, n, small, true)));
                    chains +=
                        usize::from(!same(&chain, &run_wide(&mut gpu, shape, n, small, false)));
                }
                let max = chain.iter().fold(1e-9f32, |m, v| m.max(v.abs()));
                let off = op
                    .iter()
                    .zip(&chain)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let err =
                    (op.iter().zip(&chain)).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / max;
                let what = format!(
                    "{shape:?}, {n} tokens, sliced {sliced_k}: {off} of {} values differ, at most \
                     {err:e}; of 20 repeats {ops} of the op and {chains} of the chain moved",
                    op.len()
                );
                if off + ops + chains > 0 {
                    eprintln!("NOTE {what}");
                    moved += 1;
                }
            }
        }
    }
    assert_eq!(moved, 0, "cases with other bits");
}

#[test]
fn which_steps_run_beside() {
    let ctx = Context::new(64, 0);
    let copy = |k: usize, m: usize| {
        (
            ctx.new_tensor(types::I8, &[k as i64, m as i64]),
            ctx.new_tensor(types::F32, &[m as i64]),
        )
    };
    let sliced = SmallBatch {
        sliced_k: true,
        ..SmallBatch::default()
    };
    let h = |n: i64| ctx.new_tensor(types::F32, &[K as i64, n]);
    let (gate, up, down) = (copy(K, FF), copy(K, FF), copy(FF, K));
    let taken = |n| fits_wide(gate, up, down, h(n), sliced);
    assert_eq!([9, 10, 32, 33].map(taken), [false, true, true, false]);
    // A down matmul on the sliced-K GEMM would read BF16 rows.
    let (gate, up, down) = (copy(K, 256), copy(K, 256), copy(256, K));
    assert!(!fits_wide(gate, up, down, h(28), sliced));
    // BF16 matrices have no GEMM here: the op of two kernels takes them up to 16 tokens.
    let bf16 = |k: usize, m: usize| plain(ctx.new_tensor(types::BF16, &[k as i64, m as i64]));
    let (g16, u16, d16) = (bf16(K, FF), bf16(K, FF), bf16(FF, K));
    let gi = ctx.new_tensor(types::F32, &[K as i64, 1]);
    assert!(fits(g16, u16, d16, gi, h(16)) && !fits(g16, u16, d16, gi, h(17)));
    assert!(!fits_wide(g16, u16, d16, h(12), sliced));
    // Launched where it stands: nothing to start after the experts.
    let (node, ..) = wide(&ctx, gate, up, down, h(10), SmallBatch::default());
    assert_eq!(start(&ctx, node, node).raw(), node.raw());
    // Gate and up may run on the other GEMM.
    let (gate, up, down) = (copy(K, FF), copy(K, FF), copy(FF, K));
    assert!(fits_wide(gate, up, down, h(28), SmallBatch::default()));
    // Off past 9 tokens unless `--shexp-side-max` says otherwise.
    assert_eq!(max(), MAX_TOKENS_FP8);
}

/// Up to 9 tokens (`--shexp-side` alone) the output has the bits of the chain on
/// `--fp8-small-batch-gemv`'s GEMV, as the module says; against the chain without that flag, whose GEMM
/// takes 5 tokens and more, this only reports.
#[test]
#[ignore = "needs a GPU (compute capability 8.0+)"]
fn narrow_steps_have_the_small_batch_gemvs_bits() {
    let mut gpu = crate::ggml::gpu_device()
        .expect("a CUDA device")
        .init()
        .unwrap();
    for n in 1..=MAX_TOKENS_FP8 as usize {
        let op = run_narrow(&mut gpu, n);
        assert!(op.iter().all(|v| v.is_finite()), "{n} tokens");
        for (gemv, sliced_k) in [(true, false), (false, false), (false, true)] {
            let small = SmallBatch {
                gemv,
                sliced_k,
                ..SmallBatch::default()
            };
            let chain = run_wide(&mut gpu, (2560, 320, 2560), n, small, false);
            let off = (op.iter().zip(&chain))
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            if gemv {
                assert_eq!(off, 0, "{n} tokens: other bits than the GEMV's chain");
            } else if off > 0 {
                eprintln!(
                    "NOTE narrow, {n} tokens, sliced {sliced_k}: {off} of {} values differ",
                    op.len()
                );
            }
        }
    }
}

/// [`shexp`]'s output with [`run_wide`]'s matrices at Flash-Next's sizes on a rank of two.
fn run_narrow(b: &mut Backend, n: usize) -> Vec<f32> {
    let (k, ff, m) = (2560usize, 320usize, 2560usize);
    let ctx = Context::new(64, 64);
    // In memory of their own: the graph's allocator gives an input's memory to later nodes, here to
    // one that runs beside the op.
    let own = Context::new(8, 0);
    let mut inputs = Vec::new();
    let mut copy = |k: usize, m: usize, seed: u64| {
        let (codes, scales, _) = copy_of(k, m, seed);
        let w = own.new_tensor(types::I8, &[k as i64, m as i64]);
        let s = own.new_tensor(types::F32, &[m as i64]);
        inputs.push((w, codes));
        inputs.push((s, scales.iter().flat_map(|v| v.to_le_bytes()).collect()));
        (w, s)
    };
    let (gate, up, down) = (copy(k, ff, 1), copy(k, ff, 2), copy(ff, m, 3));
    let gi = own.new_tensor(types::F32, &[k as i64, 1]);
    let h = own.new_tensor(types::F32, &[k as i64, n as i64]);
    own.alloc_tensors(b.buffer_type()).unwrap();
    let mut graph = ctx.new_graph(64);
    assert!(fits(gate, up, down, gi, h));
    let (node, sh, _) = shexp(&ctx, gate, up, down, gi, h);
    graph.expand(node);
    let beside = ctx.mul(h, h);
    graph.expand(beside);
    graph.expand(crate::model::core::l2_prefetch::side_join(
        &ctx,
        start(&ctx, node, beside),
        &[node, h],
    ));
    let sh = ctx.cont(sh).as_output();
    graph.expand(sh);
    ctx.alloc_graph(&graph, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    for (t, bytes) in &inputs {
        t.set_bytes(bytes);
    }
    gi.set_f32(&noise(k, 5, 0.1));
    h.set_f32(&noise(k * n, 6, 2.0));
    b.compute(&graph).unwrap();
    sh.to_f32()
}
