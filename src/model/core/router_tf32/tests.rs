//! `router_tf32` on the CPU: which of a step's tokens take the chain, the TF32 roundings, and the
//! op against ggml's matmul (with and without a tail) on values whose sums are exact in any order.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// Deterministic values in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

#[test]
fn chain_tokens_take_whole_bitwise_calls() {
    // No grid: the step is one call, taken where its size is listed, in its order.
    assert_eq!(chain_tokens(2048, 256, 4096, 0, None), (4096, 352));
    assert_eq!(chain_tokens(2048, 256, 12288, 0, None), (12288, 0));
    assert_eq!(chain_tokens(2048, 256, 4095, 0, None).0, 0);
    assert_eq!(chain_tokens(2048, 256, 8192, 0, None).0, 0);
    // A 4,096 grid: whole cells on the chain, the last part on cuBLAS.
    assert_eq!(chain_tokens(2048, 256, 16384, 4096, None), (16384, 352));
    assert_eq!(chain_tokens(2048, 256, 12250, 4096, None), (8192, 352));
    assert_eq!(chain_tokens(2048, 256, 4157, 4096, None), (4096, 352));
    assert_eq!(chain_tokens(2048, 256, 61, 4096, None).0, 0);
    // Another router or grid: none.
    assert_eq!(chain_tokens(2560, 512, 16384, 4096, None).0, 0);
    assert_eq!(chain_tokens(2048, 256, 16384, 2048, None).0, 0);
    // Tools: everything, in the slices asked for.
    assert_eq!(chain_tokens(2560, 512, 12250, 4096, Some(64)), (12250, 64));
    assert_eq!(chain_tokens(64, 7, 20, 0, Some(0)), (20, 0));
}

#[test]
fn tf32_roundings() {
    let up = f32::from_bits(0x3f80_1000); // 1 + half a TF32 ulp: a tie
    assert_eq!(tf32(up, 0).to_bits(), 0x3f80_0000);
    assert_eq!(tf32(up, 1).to_bits(), 0x3f80_2000);
    assert_eq!(tf32(up, 2).to_bits(), 0x3f80_0000);
    let odd_tie = f32::from_bits(0x3f80_3000); // odd TF32 value + half an ulp
    assert_eq!(tf32(odd_tie, 2).to_bits(), 0x3f80_4000);
    let below = f32::from_bits(0x3f80_0fff);
    for r in 0..3 {
        assert_eq!(tf32(below, r).to_bits(), 0x3f80_0000);
        assert_eq!(tf32(-below, r).to_bits(), 0xbf80_0000);
        assert!(tf32(f32::INFINITY, r).is_infinite());
    }
}

/// The op (every router, `force(true)`) and ggml's F32 matmul over `n` tokens on the CPU, with
/// the op's tail of `tail` tokens from ggml's matmul of the last tokens.
fn pair(k: i64, m: i64, n: i64, tail: i64, round: i32, kslice: i32) -> [Vec<f32>; 2] {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(3);
    // Small integers in the weight and halves in x: exact in TF32, every order sums exactly.
    let wv: Vec<f32> = noise((k * m) as usize, 1)
        .iter()
        .map(|v| (v * 8.0).round())
        .collect();
    let xv: Vec<f32> = noise((k * n) as usize, 2)
        .iter()
        .map(|v| (v * 4.0).round() / 2.0)
        .collect();
    let ctx = Context::new(16, 16);
    let wb = ctx.new_tensor(types::BF16, &[k, m]).as_input();
    let wf = ctx.new_tensor(types::F32, &[k, m]).as_input();
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let nb1 = x.nb()[1];
    let op = if tail > 0 {
        let rest = ctx.view_2d(x, [k, tail], nb1, (n - tail) as usize * nb1);
        let t = ctx.mul_mat(wf, rest);
        ctx.external_with(
            &ROUTER_TF32,
            types::F32,
            [m, n, 1, 1],
            &[wb, x, t],
            &[round, kslice],
        )
    } else {
        ctx.external_with(
            &ROUTER_TF32,
            types::F32,
            [m, n, 1, 1],
            &[wb, x],
            &[round, kslice],
        )
    };
    let outs = [op, ctx.mul_mat(wf, x)].map(|t| t.as_output());
    let mut graph = ctx.new_graph(16);
    for t in outs {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let bytes: Vec<u8> = wv
        .iter()
        .flat_map(|f| ((f.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    wb.set_bytes(&bytes);
    wf.set_f32(&wv);
    x.set_f32(&xv);
    backend.compute(&graph).unwrap();
    outs.map(|t| t.to_f32())
}

#[test]
fn router_tf32_is_the_matmul_on_the_cpu() {
    for (k, m, n, tail) in [(64, 33, 20, 0), (128, 7, 24, 5), (256, 64, 40, 39)] {
        for round in 0..3 {
            for kslice in [0, 8, 24, 32] {
                let [op, mm] = pair(k, m, n, tail, round, kslice);
                assert_eq!(
                    op, mm,
                    "k {k} m {m} n {n} tail {tail} round {round} kslice {kslice}"
                );
            }
        }
    }
}

#[test]
fn router_tf32_shapes() {
    let ctx = Context::new(8, 0);
    let w = ctx.new_tensor(types::BF16, &[2048, 256]);
    let x = ctx.new_tensor(types::F32, &[2048, 4096]);
    assert!(fits(w, x));
    let other = ctx.new_tensor(types::F32, &[2560, 4096]);
    assert!(!fits(w, other));
    let bad = ctx.new_tensor(types::F32, &[2048, 256]);
    assert!(!fits_weight(bad));
    let short = ctx.new_tensor(types::BF16, &[48, 256]);
    assert!(!fits_weight(short));
}
