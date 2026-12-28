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
