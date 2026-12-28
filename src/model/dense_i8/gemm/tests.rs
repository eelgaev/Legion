//! The int8 prompt matmul: the CPU ops against the decoded copies, the kernels against them.

use super::super::{block_scale, quantize};
use super::*;
use crate::ggml::{Backend, ComputeAllocator};

fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            // Values BF16 holds.
            f32::from_bits((s as f32 / u32::MAX as f32 * 2.0 - 1.0).to_bits() & 0xffff_0000)
        })
        .collect()
}

/// The values the codes of `x` stand for, as [`quantized`] rounds them.
fn decoded(x: &[f32]) -> Vec<f32> {
    (x.chunks(BLOCK))
        .flat_map(|v| {
            let max = v.iter().fold(0f32, |m, v| m.max(v.abs()));
            let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
            v.iter()
                .map(move |v| (v * inv).round_ties_even() * (max * (1.0 / 127.0)))
        })
        .collect()
}

/// Rows `w` of `k` values as codes, scales, and the values they stand for.
fn copy(w: &[f32], k: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let (m, blocks) = (w.len() / k, k / BLOCK);
    let mut codes = vec![0u8; w.len()];
    let mut scales = vec![0f32; m.next_multiple_of(TILE) * blocks];
    let mut dec = vec![0f32; w.len()];
    for r in 0..m {
        for b in 0..blocks {
            let at = r * k + b * BLOCK..r * k + (b + 1) * BLOCK;
            let s = block_scale(&w[at.clone()]);
            scales[scale_at(r, b, blocks)] = s;
            quantize(&w[at.clone()], s, &mut codes[at.clone()]);
            for i in at {
                dec[i] = codes[i] as i8 as f32 * s;
            }
        }
    }
    (codes, scales, dec)
}

/// The matmul of the copies of `ws` with `x`, its input F32 or BF16.
fn run(b: &mut Backend, ws: &[Vec<f32>], x: &[f32], k: usize, bf16: bool) -> Vec<f32> {
    let n = x.len() / k;
    let ctx = Context::new(32, 32);
    let copies: Vec<_> = ws.iter().map(|w| copy(w, k)).collect();
    let ts: Vec<_> = (copies.iter())
        .map(|(c, s, _)| {
            (
                ctx.new_tensor(types::I8, &[k as i64, (c.len() / k) as i64])
                    .as_input(),
                ctx.new_tensor(types::F32, &[s.len() as i64]).as_input(),
            )
        })
        .collect();
    let ty = if bf16 { types::BF16 } else { types::F32 };
    let xt = ctx.new_tensor(ty, &[k as i64, n as i64]).as_input();
    assert!(takes(&ts, k as i64, n as i64));
    let codes = ctx.shared_codes(xt, quantized);
    assert_eq!(ctx.shared_codes(xt, quantized).raw(), codes.raw());
    let out = mul_mats(&ctx, &ts, codes, n as i64).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    for ((c, s), (codes, scales, _)) in ts.iter().zip(&copies) {
        c.set_bytes(codes);
        s.set_f32(scales);
    }
    if bf16 {
        let b: Vec<u8> = (x.iter())
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        xt.set_bytes(&b);
    } else {
        xt.set_f32(x);
    }
    b.compute(&graph).unwrap();
    out.to_f32()
}

fn close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    // `f32::max` drops a NaN.
    let finite = a.iter().chain(b).all(|v| v.is_finite());
    assert!(finite, "{what}: a value is not finite");
    let max = b.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let err = (a.iter().zip(b)).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        a.len() == b.len() && err < tol * max,
        "{what}: {err} of {max}"
    );
}

#[test]
fn the_op_is_the_decoded_copies() {
    let (k, n) = (192, 259);
    let ws = [noise(k * 64, 1), noise(k * 32, 2)];
    let mut x = noise(k * n, 3);
    x[k..k + BLOCK].fill(0.0);
    let xd = decoded(&x);
    let wd: Vec<f32> = ws.iter().flat_map(|w| copy(w, k).2).collect();
    let want: Vec<f32> = (0..n * 96)
        .map(|i| {
            let (r, t) = (i % 96, i / 96);
            (0..k).map(|c| wd[r * k + c] * xd[t * k + c]).sum()
        })
        .collect();
    let mut cpu = Backend::cpu().unwrap();
    let got = run(&mut cpu, &ws, &x, k, false);
    close(&got, &want, 1e-5, "cpu");
    assert_eq!(got, run(&mut cpu, &ws, &x, k, true), "BF16 input");
}

#[test]
#[ignore = "needs a GPU (compute capability 8.0+)"]
fn the_kernels_are_the_cpu_ops() {
    let Some(mut gpu) = super::super::tests::gpu() else {
        return;
    };
    let mut cpu = Backend::cpu().unwrap();
    // One tile and several, copies that end inside a tile, a short last tile of tokens.
    let cases: [(usize, &[usize], usize); 5] = [
        (128, &[32], 256),
        (192, &[256, 32], 257),
        (1088, &[96, 32, 32, 160], 300),
        (2048, &[512, 32, 32], 389),
        (4096, &[288], 256),
    ];
    for (k, ms, n) in cases {
        let ws: Vec<_> = (ms.iter().enumerate())
            .map(|(i, m)| noise(k * m, 7 + i as u32))
            .collect();
        let mut x = noise(k * n, 5);
        x[..BLOCK].fill(0.0);
        let want = run(&mut cpu, &ws, &x, k, false);
        for bf16 in [false, true] {
            let got = run(&mut gpu, &ws, &x, k, bf16);
            close(
                &got,
                &want,
                1e-5,
                &format!("k {k} m {ms:?} n {n} bf16 {bf16}"),
            );
        }
    }
}
