//! The op's CPU reference against ggml's chain on the decoded copies, and the shapes it takes.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// Codes and row scales of `rows` rows of `k` values (`val(i)` the value at `i`), as the
/// `--dense-fp8` copy makes them ([`crate::hf::dense_fp8`]), and the values they decode to.
fn copy_of(rows: usize, k: usize, val: impl Fn(usize) -> f32) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    use crate::hf::dense_fp8::{quantize_row, row_scale};
    let (mut codes, mut scales, mut dec) = (vec![0u8; rows * k], Vec::new(), Vec::new());
    for r in 0..rows {
        let row: Vec<f32> = (0..k).map(|j| val(r * k + j)).collect();
        let s = row_scale(&row).unwrap();
        quantize_row(&row, s, &mut codes[r * k..(r + 1) * k]);
        scales.push(s);
        dec.extend(
            codes[r * k..(r + 1) * k]
                .iter()
                .map(|&b| crate::model::fp8::e4m3_to_f32(b) * s),
        );
    }
    (codes, scales, dec)
}

/// The op's mix and gate equal ggml's chain (down matmul, scale and SiLU, up matmul, gated
/// `hc_pre`) on the F32 values the copies decode to, at 1 to 8 tokens, to F32 rounding.
#[test]
fn cpu_reference_matches_the_chain_on_decoded_copies() {
    let (e, hc, rank) = (64i64, HC, 32i64);
    let k = e * hc;
    let val = |m: usize, d: f32| move |i: usize| ((i * m % 97) as f32 - 48.0) / d;
    let (dc, ds, dd) = copy_of(rank as usize, k as usize, val(31, 900.0));
    let (uc, us, ud) = copy_of(k as usize, rank as usize, val(17, 400.0));
    for n in [1i64, 3, 8] {
        let x_f: Vec<f32> = (0..(k * n) as usize).map(val(29, 30.0)).collect();
        let run = |ours: bool| -> Vec<f32> {
            let mut b = Backend::cpu().unwrap();
            b.set_threads(2);
            let w = Context::new(8, 0);
            let down = w.new_tensor(types::I8, &[k, rank]);
            let down_s = w.new_tensor(types::F32, &[rank]);
            let up = w.new_tensor(types::I8, &[rank, k]);
            let up_s = w.new_tensor(types::F32, &[k]);
            let down_f = w.new_tensor(types::F32, &[k, rank]);
            let up_f = w.new_tensor(types::F32, &[rank, k]);
            w.alloc_tensors(b.buffer_type()).unwrap();
            down.set_bytes(&dc);
            down_s.set_f32(&ds);
            up.set_bytes(&uc);
            up_s.set_f32(&us);
            down_f.set_f32(&dd);
            up_f.set_f32(&ud);
            let ctx = Context::new(16, 64);
            let xn = ctx.new_tensor(types::F32, &[k, n]);
            ctx.alloc_tensors(b.buffer_type()).unwrap();
            xn.set_f32(&x_f);
            let scale = 1.0 / hc as f32;
            let mixed = if ours {
                assert!(shape_fits((down, down_s), (up, up_s), xn, hc, true));
                mix(&ctx, (down, down_s), (up, up_s), xn, hc, scale)
            } else {
                let lo = ctx.silu(ctx.scale(ctx.mul_mat(down_f, xn), scale));
                let gate = ctx.mul_mat(up_f, lo);
                ctx.hc_pre_gated(
                    ctx.reshape_3d(xn, e, hc, n),
                    ctx.reshape_3d(gate, e, hc, n),
                    scale,
                )
            };
            let mixed = ctx.cont(mixed);
            let mut g = ctx.new_graph(64);
            g.expand(mixed);
            ctx.alloc_graph(&g, ComputeAllocator::new(b.buffer_type()))
                .unwrap();
            b.compute(&g).unwrap();
            mixed.to_f32()
        };
        let (am, bm) = (run(true), run(false));
        let rel = |a: &[f32], b: &[f32]| {
            let s = b.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
                / s
        };
        assert_eq!(am.len(), (e * n) as usize);
        assert!(am.iter().chain(&bm).all(|v| v.is_finite()), "{n} tokens");
        assert!(rel(&am, &bm) < 1e-4, "{n} tokens, mixed: {}", rel(&am, &bm));
    }
}

/// The shapes taken: Qwen4-35B-A3B's mixers (8192 x 256, 4 streams) at 1-8 tokens, not 9; not
/// BF16 matrices, other stream counts, ranks the up kernel does not hold, or strided tokens.
#[test]
fn shapes() {
    let ctx = Context::new(32, 0);
    let (k, rank) = (8192i64, 256i64);
    let down = ctx.new_tensor(types::I8, &[k, rank]);
    let down_s = ctx.new_tensor(types::F32, &[rank]);
    let up = ctx.new_tensor(types::I8, &[rank, k]);
    let up_s = ctx.new_tensor(types::F32, &[k]);
    let fits = |d, u, x, hc| shape_fits(d, u, x, hc, true);
    for n in 1..=MAX_TOKENS {
        let xn = ctx.new_tensor(types::F32, &[k, n]);
        assert!(fits((down, down_s), (up, up_s), xn, 4), "{n} tokens");
        assert!(!fits((down, down_s), (up, up_s), xn, 2), "2 streams");
    }
    let xn9 = ctx.new_tensor(types::F32, &[k, 9]);
    assert!(!fits((down, down_s), (up, up_s), xn9, 4), "9 tokens");
    let bf16 = ctx.new_tensor(types::BF16, &[k, rank]);
    let xn = ctx.new_tensor(types::F32, &[k, 2]);
    assert!(!fits((bf16, down_s), (up, up_s), xn, 4), "BF16 down");
    let short = ctx.new_tensor(types::F32, &[rank - 1]);
    assert!(
        !fits((down, short), (up, up_s), xn, 4),
        "scales of other rows"
    );
    let wide = ctx.new_tensor(types::I8, &[k, MAX_RANK + 8]);
    let wide_s = ctx.new_tensor(types::F32, &[MAX_RANK + 8]);
    let wide_up = ctx.new_tensor(types::I8, &[MAX_RANK + 8, k]);
    assert!(
        !fits((wide, wide_s), (wide_up, up_s), xn, 4),
        "rank too wide"
    );
    let big = ctx.new_tensor(types::F32, &[2 * k, 2]);
    let strided = ctx.view_2d(big, [k, 2], 2 * k as usize * 4, 0);
    assert!(
        !fits((down, down_s), (up, up_s), strided, 4),
        "strided tokens"
    );
    // Never without CUDA.
    if !cfg!(feature = "cuda") {
        assert!(!super::fits((down, down_s), (up, up_s), xn, 4));
    }
}

/// The reference SiLU is ggml's `silu(scale · x)`.
#[test]
fn lo_act_is_scaled_silu() {
    assert_eq!(lo_act(0.0, 0.25), 0.0);
    let v = lo_act(8.0, 0.25);
    assert!((v - 2.0 / (1.0 + (-2.0f32).exp())).abs() < 1e-6);
}

/// The tensor-core kernels take Flash-Next's and Qwen4-35B-A3B's mixers at 1-128 tokens, past 32 the
/// wide ones, and their node holds the down kernel's pieces for whole tiles.
#[test]
fn mma_shapes_and_tail() {
    for (k, rank) in [(10_240i64, 320i64), (8192, 256)] {
        for n in 0..=130 {
            let want = match n {
                1..=32 => Some(Kernels::Tile16),
                33..=128 => Some(Kernels::Wide),
                _ => None,
            };
            assert_eq!(mma_shape(k, rank, n), want, "{k} x {rank}, {n}");
        }
        assert_eq!(tail_values(k, rank, 7, Kernels::F32), rank * 7);
        for (n, whole) in [(7, 8), (9, 16), (28, 32)] {
            assert_eq!(
                tail_values(k, rank, n, Kernels::Tile16),
                rank * n + k / 1024 * whole * rank
            );
        }
        for (n, whole) in [(7, 32), (33, 64), (64, 64), (65, 128), (112, 128)] {
            assert_eq!(
                tail_values(k, rank, n, Kernels::Wide),
                rank * n + 16 * whole * rank
            );
        }
    }
    assert_eq!(mma_shape(10_240 + 512, 320, 7), None, "columns");
    assert_eq!(mma_shape(10_240, 328, 7), None, "rank");
    assert_eq!(mma_shape(10_240, 576, 7), None, "rank too wide");
    // Rows the wide blocks do not cut evenly: only the 16-row kernels.
    assert_eq!(mma_shape(10_240, 192, 32), Some(Kernels::Tile16));
    assert_eq!(mma_shape(10_240, 192, 33), None);
}

/// `--hc-fp8-mma` alone ends at 16 tokens as before; a higher `--hc-fp8-mma-max` adds the steps up to
/// it, and without `--hc-fp8-mma` none run there.
#[test]
fn mma_range() {
    let takes = |from, to| -> Vec<i64> { (1..=140).filter(|&n| in_range(from, to, n)).collect() };
    assert_eq!(takes(3, MMA_TOKENS), (3..=16).collect::<Vec<_>>());
    assert_eq!(takes(3, MMA_MAX_TOKENS), (3..=128).collect::<Vec<_>>());
    assert!(takes(0, MMA_MAX_TOKENS).is_empty());
}

/// On a GPU, the tensor-core kernels agree with the F32 ones at every tile count, whole and partial
/// tiles, to the BF16 rounding of the activations.
#[test]
#[ignore = "needs a GPU (compute capability 8.0+)"]
fn mma_agrees_with_the_f32_kernels() {
    if !mma_supported() {
        eprintln!("skipped: this build has no code for the GPU's BF16 tensor cores");
        return;
    }
    let dev = crate::ggml::gpu_device().expect("a CUDA device");
    let mut gpu = dev.init().expect("the GPU's backend");
    let tokens = [
        1, 7, 8, 9, 16, 17, 23, 24, 25, 28, 31, 32, 33, 63, 64, 65, 80, 97, 112, 128,
    ];
    for (e, rank) in [(2560, 320), (2048, 256)] {
        let rows = bench::run(&mut gpu, e, rank, &tokens, 2, 1).unwrap();
        let mma: Vec<_> = rows.iter().filter(|r| r.kernel != "fp8").collect();
        // The 16-row kernels up to 32 tokens, the wide ones at every size.
        assert_eq!(mma.len(), 12 + tokens.len());
        for r in mma {
            assert!(
                r.err < 0.05,
                "{e} x {rank}, {} at {} tokens: {}",
                r.kernel,
                r.tokens,
                r.err
            );
        }
    }
}

/// [`mix`] on the wide kernels and [`mix_rebuilt`] of the same step on `b`: `n` tokens of `HC` streams of
/// `e` values, a gate of rank `rank`. The weights are in a buffer of their own, as the engine's.
fn wide_and_rebuilt(
    b: &mut Backend,
    e: i64,
    rank: i64,
    n: i64,
    repeats: usize,
    (kernels, streams16): (Kernels, bool),
) -> Vec<(Vec<f32>, Vec<f32>)> {
    let k = e * HC;
    let val = |m: usize, d: f32| move |i: usize| ((i * m % 97) as f32 - 48.0) / d;
    let (dc, ds, _) = copy_of(rank as usize, k as usize, val(31, 900.0));
    let (uc, us, _) = copy_of(k as usize, rank as usize, val(17, 400.0));
    let (ku, hc) = (k as usize, HC as usize);
    let bf16 = crate::model::nvfp4_mm::bf16_bits;
    let round = |v: f32| {
        if streams16 {
            f32::from_bits(u32::from(bf16(v)) << 16)
        } else {
            v
        }
    };
    let res_f: Vec<f32> = (0..ku * n as usize)
        .map(|i| round(val(29, 7.3)(i)))
        .collect();
    let sc_f: Vec<f32> = (0..hc * n as usize)
        .map(|i| 0.21 + (i % 13) as f32 / 31.0)
        .collect();
    let ga_f: Vec<f32> = (0..ku).map(|i| 0.7 + (i % 89) as f32 / 113.0).collect();
    let xn_f: Vec<f32> = (0..ku * n as usize)
        .map(|i| (res_f[i] * sc_f[i / ku * hc + i % ku / e as usize]) * ga_f[i % ku])
        .collect();
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&v| bf16(v).to_ne_bytes()).collect() };
    let w = Context::new(16, 0);
    let (down, down_s) = (
        w.new_tensor(types::I8, &[k, rank]),
        w.new_tensor(types::F32, &[rank]),
    );
    let (up, up_s) = (
        w.new_tensor(types::I8, &[rank, k]),
        w.new_tensor(types::F32, &[k]),
    );
    let xn = w.new_tensor(types::F32, &[k, n]);
    let xnb = w.new_tensor(types::BF16, &[k, n]);
    let res_ty = if streams16 { types::BF16 } else { types::F32 };
    let res = w.new_tensor(res_ty, &[e, HC, n]);
    let sc = w.new_tensor(types::F32, &[HC, n]);
    let gamma = w.new_tensor(types::F32, &[k]);
    w.alloc_tensors(b.buffer_type()).unwrap();
    down.set_bytes(&dc);
    down_s.set_f32(&ds);
    up.set_bytes(&uc);
    up_s.set_f32(&us);
    xn.set_f32(&xn_f);
    xnb.set_bytes(&bytes(&xn_f));
    if streams16 {
        res.set_bytes(&bytes(&res_f));
    } else {
        res.set_f32(&res_f);
    }
    sc.set_f32(&sc_f);
    gamma.set_f32(&ga_f);
    let ctx = Context::new(32, 64);
    let scale = 1.0 / HC as f32;
    let (d, u) = ((down, down_s), (up, up_s));
    let a = ctx.cont(mix_on(&ctx, d, u, xn, HC, scale, kernels));
    let r = ctx.cont(mix_rebuilt_on(
        &ctx, d, u, xnb, res, sc, gamma, scale, kernels,
    ));
    let (a, r) = (a.as_output(), r.as_output());
    let mut g = ctx.new_graph(64);
    g.expand(a);
    g.expand(r);
    ctx.alloc_graph(&g, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    (0..repeats)
        .map(|_| {
            b.compute(&g).unwrap();
            (a.to_f32(), r.to_f32())
        })
        .collect()
}

/// The CPU reference of the rebuilt form: the plain one up to the down matmul's BF16 `xn`.
#[test]
fn cpu_reference_of_the_rebuilt_streams() {
    let mut b = Backend::cpu().unwrap();
    let forms = [
        (Kernels::Wide, false),
        (Kernels::Wide, true),
        (Kernels::Tile16, true),
    ];
    for (a, r) in forms
        .into_iter()
        .flat_map(|form| wide_and_rebuilt(&mut b, 256, 128, 3, 1, form))
    {
        // `f32::max` passes over a NaN.
        assert!(a.iter().chain(&r).all(|v| v.is_finite()));
        let top = a.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
        let d = a
            .iter()
            .zip(&r)
            .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(a.len() == 768 && d / top < 1e-2, "{}", d / top);
    }
}

/// On a GPU, the tensor-core kernels give the same bits from the norm's BF16 `xn`, its streams (F32 for
/// the wide ones, BF16 for both) and scales as from the F32 `xn` of those streams, at every tile size,
/// whole and partial, in every run.
#[test]
#[ignore = "needs a GPU (compute capability 8.0+)"]
fn rebuilt_streams_have_the_same_bits() {
    if !mma_supported() {
        eprintln!("skipped: this build has no code for the GPU's BF16 tensor cores");
        return;
    }
    let dev = crate::ggml::gpu_device().expect("a CUDA device");
    let mut gpu = dev.init().expect("the GPU's backend");
    for (e, rank) in [(2560, 320), (2048, 256)] {
        let wide = [33, 48, 64, 65, 80, 112, 127, 128];
        let steps = (wide.iter().map(|&n| (n, Kernels::Wide, false)))
            .chain(wide.iter().map(|&n| (n, Kernels::Wide, true)))
            .chain([1, 8, 9, 14, 16, 21, 28, 32].map(|n| (n, Kernels::Tile16, true)));
        for (n, kernels, streams16) in steps {
            let runs = wide_and_rebuilt(&mut gpu, e, rank, n, 10, (kernels, streams16));
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let first = bits(&runs[0].0);
            assert!(runs[0].0.iter().all(|v| v.is_finite()));
            for (i, (a, r)) in runs.iter().enumerate() {
                assert!(
                    bits(a) == first,
                    "{e} x {rank}, {n} tokens, {kernels:?}, run {i}: plain"
                );
                assert!(
                    bits(r) == first,
                    "{e} x {rank}, {n} tokens, {kernels:?} (BF16 streams: {streams16}), run {i}: rebuilt"
                );
            }
        }
    }
}
