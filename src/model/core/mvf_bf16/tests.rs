//! `mvf_bf16` against ggml's matmuls: on the CPU with values whose sums are exact in any order;
//! on CUDA (an ignored test) bit for bit.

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

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|f| ((f.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// The op's results and ggml's `mul_mat` of each weight (`rows`) over `n` tokens of `k`, as bits.
/// `exact`: small integers in the weights and halves in `x`, so every order sums exactly.
fn case(backend: &mut Backend, k: i64, rows: &[i64], n: i64, exact: bool) -> (Vec<u32>, Vec<u32>) {
    let ctx = Context::new(64, 64);
    let ws: Vec<Tensor<'_>> = rows
        .iter()
        .map(|&m| ctx.new_tensor(types::BF16, &[k, m]).as_input())
        .collect();
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let got: Vec<Tensor<'_>> = mul_mat(&ctx, &ws, x)
        .into_iter()
        .map(|t| ctx.cont(t).as_output())
        .collect();
    let want: Vec<Tensor<'_>> = ws.iter().map(|&w| ctx.mul_mat(w, x).as_output()).collect();
    let mut graph = ctx.new_graph(64);
    for &t in got.iter().chain(&want) {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    for (i, (w, &m)) in ws.iter().zip(rows).enumerate() {
        let v: Vec<f32> = noise((k * m) as usize, 3 + i as u64)
            .iter()
            .map(|v| if exact { (v * 8.0).round() } else { v * 0.04 })
            .collect();
        w.set_bytes(&bf16_bytes(&v));
    }
    let xv: Vec<f32> = noise((k * n) as usize, 17)
        .iter()
        .map(|v| if exact { (v * 4.0).round() / 2.0 } else { *v })
        .collect();
    x.set_f32(&xv);
    backend.compute(&graph).unwrap();
    let bits = |ts: &[Tensor<'_>]| -> Vec<u32> {
        ts.iter()
            .flat_map(|t| t.to_f32())
            .map(f32::to_bits)
            .collect()
    };
    (bits(&got), bits(&want))
}

#[test]
fn mvf_bf16_is_ggmls_matmuls() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    for (k, rows, n) in [
        (256, &[48, 48][..], 8),
        (256, &[48, 48][..], 1),
        (64, &[16, 48, 3][..], 5),
        (2, &[1][..], 2),
    ] {
        let (got, want) = case(&mut backend, k, rows, n, true);
        assert_eq!(got, want, "k {k}, rows {rows:?}, {n} tokens");
    }
}

#[test]
fn fits_takes_mul_mat_vec_f_shapes_only() {
    let ctx = Context::new(64, 16);
    let w = || ctx.new_tensor(types::BF16, &[5120, 48]);
    let x = |n: i64| ctx.new_tensor(types::F32, &[5120, n]);
    for n in 1..=MAX_TOKENS {
        assert!(fits(&[w(), w()], x(n)), "{n} tokens");
    }
    // ggml runs 9 tokens on cuBLAS.
    assert!(!fits(&[w(), w()], x(MAX_TOKENS + 1)));
    // 32 or 64 rows: ggml's mul_mat_f from 2 tokens.
    assert!(!fits(
        &[ctx.new_tensor(types::BF16, &[5120, 64]), w()],
        x(4)
    ));
    // an F16 or F32 weight, a mismatched input, an odd row, too many weights
    assert!(!fits(&[ctx.new_tensor(types::F16, &[5120, 48])], x(1)));
    assert!(!fits(&[ctx.new_tensor(types::F32, &[5120, 48])], x(1)));
    assert!(!fits(&[w()], ctx.new_tensor(types::F32, &[2048, 1])));
    assert!(!fits(
        &[ctx.new_tensor(types::BF16, &[63, 48])],
        ctx.new_tensor(types::F32, &[63, 1])
    ));
    assert!(!fits(&[w(), w(), w(), w(), w()], x(1)));
    assert!(!fits(&[], x(1)));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_mvf_bf16_has_ggmls_bits() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    if !device_supported() {
        return;
    }
    // Odd row counts: CTAs of two or four rows spanning two weights, and a short last CTA.
    for (k, rows) in [
        (5120, &[48, 48][..]),
        (2048, &[16, 48][..]),
        (4096, &[47, 17][..]),
    ] {
        for n in 1..=MAX_TOKENS {
            let (got, want) = case(&mut gpu, k, rows, n, false);
            let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(differ, 0, "k {k}, rows {rows:?}, {n} tokens");
        }
    }
}

#[test]
fn rows_per_cta_switch() {
    assert_eq!(rows_per_cta_from(None), 4);
    assert_eq!(rows_per_cta_from(Some("1")), 1);
    assert_eq!(rows_per_cta_from(Some(" 2 ")), 2);
    assert_eq!(rows_per_cta_from(Some("3")), 4);
}

/// One token through [`mul_mat_one`] (or, with `glu`, [`swiglu_one`] of two weights) and
/// through ggml's matmuls (and its SwiGLU), as F32 values.
fn case_one(backend: &mut Backend, k: i64, rows: &[i64], glu: bool) -> (Vec<f32>, Vec<f32>) {
    let ctx = Context::new(64, 64);
    let ws: Vec<Tensor<'_>> = rows
        .iter()
        .map(|&m| ctx.new_tensor(types::BF16, &[k, m]).as_input())
        .collect();
    let x = ctx.new_tensor(types::F32, &[k, 1]).as_input();
    let (got, want): (Vec<Tensor<'_>>, Vec<Tensor<'_>>) = if glu {
        let want = ctx.swiglu_split(ctx.mul_mat(ws[0], x), ctx.mul_mat(ws[1], x));
        (vec![swiglu_one(&ctx, ws[0], ws[1], x)], vec![want])
    } else {
        (
            mul_mat_one(&ctx, &ws, x)
                .into_iter()
                .map(|t| ctx.cont(t))
                .collect(),
            ws.iter().map(|&w| ctx.mul_mat(w, x)).collect(),
        )
    };
    let mut graph = ctx.new_graph(64);
    for &t in got.iter().chain(&want) {
        graph.expand(t.as_output());
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    for (i, (w, &m)) in ws.iter().zip(rows).enumerate() {
        let v: Vec<f32> = noise((k * m) as usize, 3 + i as u64)
            .iter()
            .map(|v| (v * 8.0).round())
            .collect();
        w.set_bytes(&bf16_bytes(&v));
    }
    let xv: Vec<f32> = noise(k as usize, 17)
        .iter()
        .map(|v| (v * 4.0).round() / 2.0)
        .collect();
    x.set_f32(&xv);
    backend.compute(&graph).unwrap();
    let vals = |ts: &[Tensor<'_>]| -> Vec<f32> { ts.iter().flat_map(|t| t.to_f32()).collect() };
    (vals(&got), vals(&want))
}

#[test]
fn mvf_bf16_one_is_ggmls_matmuls() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    // Exact sums: the same values in any order.
    for (k, rows) in [(256, &[64][..]), (512, &[33, 7][..]), (2, &[1][..])] {
        let (got, want) = case_one(&mut backend, k, rows, false);
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want), "k {k}, rows {rows:?}");
    }
    // The SwiGLU: exact sums, then ggml's SiLU against the reference's (close, not bitwise
    // on the CPU: ggml vectorizes its exp).
    let (got, want) = case_one(&mut backend, 256, &[40, 40], true);
    assert_eq!(got.len(), 40);
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1e-5 * w.abs().max(1.0), "{g} vs {w}");
    }
}

#[test]
fn fits_one_takes_one_token_bf16_only() {
    let ctx = Context::new(64, 16);
    let x = |k: i64, n: i64| ctx.new_tensor(types::F32, &[k, n]);
    let w = |k: i64, m: i64| ctx.new_tensor(types::BF16, &[k, m]);
    // Any row count at one token, multiples of 32 too (ggml's mul_mat_vec_f takes them all).
    assert!(fits_one(&[w(8192, 256)], x(8192, 1)));
    assert!(fits_one(&[w(256, 8192)], x(256, 1)));
    assert!(fits_one(&[w(2048, 512), w(2048, 512)], x(2048, 1)));
    assert!(fits_one(&[w(2048, 47)], x(2048, 1)));
    // Two tokens, an F32 or F16 weight, a mismatched or odd row, too many weights.
    assert!(!fits_one(&[w(2048, 512)], x(2048, 2)));
    assert!(!fits_one(
        &[ctx.new_tensor(types::F32, &[2048, 512])],
        x(2048, 1)
    ));
    assert!(!fits_one(
        &[ctx.new_tensor(types::F16, &[2048, 512])],
        x(2048, 1)
    ));
    assert!(!fits_one(&[w(2048, 512)], x(1024, 1)));
    assert!(!fits_one(&[w(63, 8)], x(63, 1)));
    let five = [w(64, 8), w(64, 8), w(64, 8), w(64, 8), w(64, 8)];
    assert!(!fits_one(&five, x(64, 1)));
    assert!(!fits_one(&[], x(64, 1)));
    // Not without CUDA and stage graphs (the CPU build never takes it).
    assert!(!takes_one(&[w(2048, 512)], x(2048, 1)) || cfg!(feature = "cuda"));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_mvf_bf16_one_has_ggmls_bits() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    if !device_supported() {
        return;
    }
    // Every rows-a-CTA choice, short last CTAs, rows past 16 words a thread, and the SwiGLU.
    for rpc in [0, 1, 2, 4, 8] {
        set_one_rpc(rpc);
        for (k, rows, glu) in [
            (8192, &[256][..], false),
            (256, &[8192][..], false),
            (512, &[2047][..], false),
            (2048, &[47, 17][..], false),
            (20480, &[33][..], false),
            (2048, &[512, 512][..], true),
            (2560, &[37, 37][..], true),
        ] {
            let (got, want) = case_one(&mut gpu, k, rows, glu);
            let differ = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(differ, 0, "rpc {rpc}, k {k}, rows {rows:?}, glu {glu}");
        }
    }
    set_one_rpc(0);
}
