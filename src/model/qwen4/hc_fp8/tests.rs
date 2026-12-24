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
                let (mixed, _) = mix(&ctx, (down, down_s), (up, up_s), xn, hc, scale, None);
                mixed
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
        assert!(rel(&am, &bm) < 1e-4, "{n} tokens, mixed: {}", rel(&am, &bm));
    }
}

/// With an inject matrix the mix and the gate keep their bits, and the logits are ggml's matmul
/// of it to F32 rounding.
#[test]
fn inject_rows_come_with_the_mix() {
    let (e, hc, rank, n) = (64i64, HC, 32i64, 3i64);
    let k = e * hc;
    let val = |m: usize, d: f32| move |i: usize| ((i * m % 97) as f32 - 48.0) / d;
    let (dc, ds, _) = copy_of(rank as usize, k as usize, val(31, 900.0));
    let (uc, us, _) = copy_of(k as usize, rank as usize, val(17, 400.0));
    let mut b = Backend::cpu().unwrap();
    let ctx = Context::new(32, 64);
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input();
    let (down, down_s) = (input(types::I8, &[k, rank]), input(types::F32, &[rank]));
    let (up, up_s) = (input(types::I8, &[rank, k]), input(types::F32, &[k]));
    let (xn, w) = (input(types::F32, &[k, n]), input(types::F32, &[k, hc]));
    let (d, u, s) = ((down, down_s), (up, up_s), 1.0 / hc as f32);
    let (plain, none) = mix(&ctx, d, u, xn, hc, s, None);
    let (mixed, inj) = mix(&ctx, d, u, xn, hc, s, Some(w));
    assert!(none.is_none());
    let outs = [plain, mixed, inj.unwrap(), ctx.mul_mat(w, xn)].map(|t| ctx.cont(t).as_output());
    let mut g = ctx.new_graph(64);
    for t in outs {
        g.expand(t);
    }
    ctx.alloc_graph(&g, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    assert!(inject_fits(w, xn, hc));
    assert!(!inject_fits(xn, xn, hc));
    down.set_bytes(&dc);
    down_s.set_f32(&ds);
    up.set_bytes(&uc);
    up_s.set_f32(&us);
    let vals = |len: i64, m, d| (0..len as usize).map(val(m, d)).collect::<Vec<f32>>();
    xn.set_f32(&vals(k * n, 29, 30.0));
    w.set_f32(&vals(k * hc, 13, 50.0));
    b.compute(&g).unwrap();
    let [plain, mixed, inj, want] = outs.map(|t| t.to_f32());
    assert_eq!(plain, mixed);
    for (a, b) in inj.iter().zip(&want) {
        assert!((a - b).abs() < 1e-3 * (1.0 + b.abs()), "{a} {b}");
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

/// The tensor-core kernels take Flash-Next's and Qwen4-35B-A3B's mixers at 1-32 tokens, and their node
/// holds the down kernel's column pieces for whole tiles of 8 tokens.
#[test]
fn mma_shapes_and_tail() {
    for (k, rank) in [(10_240i64, 320i64), (8192, 256)] {
        for n in 1..=36 {
            assert_eq!(
                mma_shape(k, rank, n),
                (1..=32).contains(&n),
                "{k} x {rank}, {n}"
            );
        }
        assert_eq!(tail_values(k, rank, 7, false), rank * 7);
        assert_eq!(
            tail_values(k, rank, 7, true),
            rank * 7 + k / 1024 * 8 * rank
        );
        assert_eq!(
            tail_values(k, rank, 9, true),
            rank * 9 + k / 1024 * 16 * rank
        );
        assert_eq!(
            tail_values(k, rank, 28, true),
            rank * 28 + k / 1024 * 32 * rank
        );
    }
    assert!(!mma_shape(10_240 + 512, 320, 7), "columns");
    assert!(!mma_shape(10_240, 328, 7), "rank");
    assert!(!mma_shape(10_240, 576, 7), "rank too wide");
}

/// `--hc-fp8-mma` alone ends at 16 tokens as before; a higher `--hc-fp8-mma-max` adds the steps up to
/// it, and without `--hc-fp8-mma` none run there.
#[test]
fn mma_range() {
    let takes = |from, to| -> Vec<i64> { (1..=40).filter(|&n| in_range(from, to, n)).collect() };
    assert_eq!(takes(3, MMA_TOKENS), (3..=16).collect::<Vec<_>>());
    assert_eq!(takes(3, MMA_MAX_TOKENS), (3..=32).collect::<Vec<_>>());
    assert!(takes(0, MMA_MAX_TOKENS).is_empty());
}

/// On a GPU, the tensor-core kernels agree with the F32 ones at every tile count, whole and partial
/// tiles, to the BF16 rounding of the activations.
#[test]
fn mma_agrees_with_the_f32_kernels() {
    if !mma_supported() {
        eprintln!("skipped: no GPU with BF16 tensor cores");
        return;
    }
    let dev = crate::ggml::gpu_device().expect("a CUDA device");
    let mut gpu = dev.init().expect("the GPU's backend");
    let tokens = [1, 7, 8, 9, 16, 17, 23, 24, 25, 28, 31, 32];
    for (e, rank) in [(2560, 320), (2048, 256)] {
        let rows = bench::run(&mut gpu, e, rank, &tokens, 2, 1).unwrap();
        let mma: Vec<_> = rows.iter().filter(|r| r.kernel == "mma").collect();
        assert_eq!(mma.len(), tokens.len());
        for r in mma {
            assert!(r.err < 0.05, "{e} x {rank}, {} tokens: {}", r.tokens, r.err);
        }
    }
}
