use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// A xorshift generator for the operands.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value in [-1, 1).
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
    }

    /// `len` int8 codes in -127..=127.
    fn codes(&mut self, len: usize) -> Vec<u8> {
        (0..len)
            .map(|_| ((self.next() >> 32) % 255) as i32 - 127)
            .map(|c| c as i8 as u8)
            .collect()
    }
}

/// Per-token rows: the largest magnitude maps to ±127, the scale is `amax / 127`, every code is
/// `x / s` rounded to nearest (ties to even), and an all-zero token gets scale 0 and zero codes.
#[test]
fn quantize_token_scales_by_amax() {
    let x = [0.5f32, -2.54, 1.0, 0.0, 0.01, -0.03];
    let (q, s) = quantize_token(&x);
    assert_eq!(s, 2.54 / 127.0);
    assert_eq!(q[1], -127, "-amax is -127");
    assert_eq!(q[3], 0);
    for (&v, &c) in x.iter().zip(&q) {
        assert!(
            (f32::from(c) * s - v).abs() <= s / 2.0 * 1.0001,
            "{v} -> {c}"
        );
    }
    // 0.5 * 127 / 2.54 = 25 exactly; 1.0 -> 50.
    assert_eq!(q[0], 25);
    assert_eq!(q[2], 50);
    let (q, s) = quantize_token(&[0.0; 8]);
    assert_eq!(s, 0.0);
    assert!(q.iter().all(|&c| c == 0));
    // Ties go to even: 2.5 and 3.5 at a scale of 1.
    let (q, _) = quantize_token(&[127.0, 2.5, 3.5, -2.5]);
    assert_eq!(&q[1..], &[2, 4, -2]);
}

/// The packed layout: codes first, then one F32 scale per token.
#[test]
fn layout_packs_codes_then_scales() {
    assert_eq!(layout(128, 3), (384, 396));
    assert_eq!(layout(2048, 0), (0, 0));
    assert!(takes_k(128) && takes_k(4096));
    assert!(!takes_k(64) && !takes_k(0) && !takes_k(200));
}

/// One CPU graph of `w` (`[k, m]`, scales per row) over `n` tokens: the W8A8 GEMM's bits and
/// the GEMV's values against plain references, and the quantization node's bytes.
fn cpu_case(k: i64, m: i64, n: i64, seed: u64) {
    let mut r = Rng(seed | 1);
    let codes = r.codes((k * m) as usize);
    let scales: Vec<f32> = (0..m).map(|_| 0.001 + 0.01 * r.unit().abs()).collect();
    // Tokens of different magnitudes, one all zero.
    let xs: Vec<f32> = (0..k * n)
        .map(|i| {
            let t = i / k;
            if t == 1 {
                0.0
            } else {
                r.unit() * 10f32.powi((t % 5) as i32 - 2)
            }
        })
        .collect();
    let ctx = Context::new(32, 32);
    let w = ctx.new_tensor(types::I8, &[k, m]).as_input();
    let sc = ctx.new_tensor(types::F32, &[m]).as_input();
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let q = mul_mat_q(&ctx, w, x, sc).as_output();
    let f = ctx
        .external_with(&I8_MM, types::F32, [m, n, 1, 1], &[w, sc, x], &[MODE_F32])
        .as_output();
    // SAFETY: a node of the live context.
    let xq = ctx.wrap(unsafe { (*q.raw()).src[2] }).as_output();
    let mut graph = ctx.new_graph(32);
    graph.expand(q);
    graph.expand(f);
    graph.expand(xq);
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(3);
    ctx.alloc_graph(&graph, ComputeAllocator::new(cpu.buffer_type()))
        .unwrap();
    w.set_bytes(&codes);
    sc.set_f32(&scales);
    x.set_f32(&xs);
    cpu.compute(&graph).unwrap();

    let (k, m, n) = (k as usize, m as usize, n as usize);
    let (cbytes, _) = layout(k as i64, n as i64);
    let packed = xq.bytes();
    let (got_q, got_q8) = (q.to_f32(), f.to_f32());
    for t in 0..n {
        let (tq, ts) = quantize_token(&xs[t * k..(t + 1) * k]);
        let qb: Vec<u8> = tq.iter().map(|&c| c as u8).collect();
        assert_eq!(&packed[t * k..(t + 1) * k], &qb[..], "token {t}'s codes");
        let s = f32::from_le_bytes(packed[cbytes + 4 * t..][..4].try_into().unwrap());
        assert_eq!(s, ts, "token {t}'s scale");
        for j in 0..m {
            let row = &codes[j * k..(j + 1) * k];
            let sum: i64 = row
                .iter()
                .zip(&tq)
                .map(|(&a, &b)| i64::from(a as i8) * i64::from(b))
                .sum();
            let want = sum as i32 as f32 * ts * scales[j];
            assert_eq!(
                got_q[t * m + j].to_bits(),
                want.to_bits(),
                "W8A8 ({j}, {t})"
            );
            let exact: f64 = row
                .iter()
                .zip(&xs[t * k..(t + 1) * k])
                .map(|(&a, &b)| f64::from(a as i8) * f64::from(b))
                .sum::<f64>()
                * f64::from(scales[j]);
            let tol = 1e-5 * row.len() as f64 * f64::from(scales[j]) * 127.0;
            let tol = tol
                * xs[t * k..(t + 1) * k]
                    .iter()
                    .fold(0f64, |a, &v| a.max(f64::from(v.abs())));
            assert!(
                (f64::from(got_q8[t * m + j]) - exact).abs() <= tol,
                "W8A16 ({j}, {t}): {} vs {exact}",
                got_q8[t * m + j]
            );
        }
    }
}

#[test]
fn cpu_matmuls_match_the_references() {
    cpu_case(128, 5, 3, 1);
    cpu_case(256, 9, 12, 2);
}

/// The GEMV's node for at most [`GEMV_MAX_N`] tokens, the activations as they are; a node of
/// strided rows is copied first.
#[test]
fn few_tokens_take_the_f32_gemv() {
    let ctx = Context::new(16, 16);
    let w = ctx.new_tensor(types::I8, &[128, 4]);
    let sc = ctx.new_tensor(types::F32, &[4]);
    let x = ctx.new_tensor(types::F32, &[128, 3]);
    let y = mul_mat(&ctx, w, x, sc);
    assert_eq!(y.ne(), [4, 3, 1, 1]);
    // SAFETY: a node of the live context.
    let (mode, src) = unsafe {
        (
            crate::ggml::external_params(&*y.raw())[0],
            (*y.raw()).src[2],
        )
    };
    assert_eq!(mode, MODE_F32);
    assert_eq!(src, x.raw(), "x read in place");
    let wide = ctx.new_tensor(types::F32, &[130, 3]);
    let v = ctx.view_2d(wide, [128, 3], wide.nb()[1], 0);
    let y = mul_mat(&ctx, w, v, sc);
    // SAFETY: as above.
    assert_ne!(
        unsafe { (*y.raw()).src[2] },
        v.raw(),
        "rows 520 bytes apart are copied"
    );
}

/// Matmuls of one activation share its quantization.
#[test]
fn one_quantization_per_activation() {
    let ctx = Context::new(16, 16);
    let x = ctx.new_tensor(types::F32, &[256, 40]);
    let (w1, w2) = (
        ctx.new_tensor(types::I8, &[256, 8]),
        ctx.new_tensor(types::I8, &[256, 16]),
    );
    let (s1, s2) = (
        ctx.new_tensor(types::F32, &[8]),
        ctx.new_tensor(types::F32, &[16]),
    );
    let (a, b) = (mul_mat_q(&ctx, w1, x, s1), mul_mat_q(&ctx, w2, x, s2));
    // SAFETY: nodes of the live context.
    unsafe {
        assert_eq!((*a.raw()).src[2], (*b.raw()).src[2]);
        assert_eq!((*(*a.raw()).src[2]).ne[0] as usize, layout(256, 40).1);
    }
}

/// The GPU's W8A8 GEMMs (skinny, 128 x 128 and 256 x 128 tiles, the TMA ones) give the CPU's
/// bits; the GEMV
/// matches the CPU to F32 rounding.
/// The GPU tests that force a GEMM or the register-fed GEMM's split (process-wide), one at a
/// time; both go back to the automatic pick when the guard drops, also on a panic.
#[cfg(feature = "cuda")]
struct ForceGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

#[cfg(feature = "cuda")]
impl Drop for ForceGuard {
    fn drop(&mut self) {
        force_gemm(Gemm::Auto);
        force_few(0);
        force_gemv_rows(0);
    }
}

#[cfg(feature = "cuda")]
fn force_guard() -> ForceGuard {
    static FORCE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ForceGuard(FORCE.lock().unwrap_or_else(|e| e.into_inner()))
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU with int8 tensor cores"]
fn cuda_matches_the_cpu() {
    let _force = force_guard();
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(8);
    for &(k, m, n) in &[
        (2048i64, 512i64, 1i64),
        (2048, 512, 8),
        (2048, 4096, 4),
        (4096, 2048, 3),
        (2048, 8192, 8),
        (2048, 512, 9),
        (2048, 384, 33),
        (4096, 256, 64),
        (2048, 640, 65),
        (2048, 4096, 1000),
        (2048, 8192, 4096),
    ] {
        let mut r = Rng(k as u64 * 31 + m as u64 * 7 + n as u64);
        let codes = r.codes((k * m) as usize);
        let scales: Vec<f32> = (0..m).map(|_| 0.001 + 0.01 * r.unit().abs()).collect();
        let xs: Vec<f32> = (0..k * n).map(|_| r.unit()).collect();
        let mut run = |b: &mut Backend| {
            let ctx = Context::new(32, 32);
            let w = ctx.new_tensor(types::I8, &[k, m]).as_input();
            let sc = ctx.new_tensor(types::F32, &[m]).as_input();
            let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
            let y = if n > GEMV_MAX_N {
                mul_mat_q(&ctx, w, x, sc)
            } else {
                ctx.external_with(&I8_MM, types::F32, [m, n, 1, 1], &[w, sc, x], &[MODE_F32])
            }
            .as_output();
            let mut graph = ctx.new_graph(32);
            graph.expand(y);
            ctx.alloc_graph(&graph, ComputeAllocator::new(b.buffer_type()))
                .unwrap();
            w.set_bytes(&codes);
            sc.set_f32(&scales);
            x.set_f32(&xs);
            b.compute(&graph).unwrap();
            y.to_f32()
        };
        let (g, c) = (run(&mut gpu), run(&mut cpu));
        if n > GEMV_MAX_N {
            assert!(
                g.iter().zip(&c).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{k} x {m} x {n}: the GEMM's bits"
            );
            // Each GEMM forced in turn (the TMA ones where the GPU and the shape take them).
            for f in Gemm::ALL {
                force_gemm(f);
                let g = run(&mut gpu);
                force_gemm(Gemm::Auto);
                assert!(
                    g.iter().zip(&c).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{k} x {m} x {n} {f:?}: the GEMM's bits"
                );
            }
        } else {
            for (a, b) in g.iter().zip(&c) {
                assert!(
                    (a - b).abs() <= 1e-4 * b.abs().max(1e-2),
                    "{k} x {m} x {n}: {a} vs {b}"
                );
            }
            // One, 2 and 4 rows a warp (#1394): the same bits.
            force_gemv_rows(1);
            let one = run(&mut gpu);
            for f in [2u8, 4] {
                force_gemv_rows(f);
                let g = run(&mut gpu);
                assert!(
                    g.iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{k} x {m} x {n}: {f} rows a warp"
                );
            }
            force_gemv_rows(0);
            assert!(
                g.iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{k} x {m} x {n}: the GEMV's pick"
            );
        }
    }
}

#[test]
fn gemv_rows_by_tokens() {
    // One token (decode) keeps a warp a row.
    assert_eq!(gemv_rows(1, 0), 1);
    assert_eq!(gemv_rows(1, 4), 1);
    assert_eq!(gemv_rows(GEMV_R2_TOKENS - 1, 0), 1);
    assert_eq!(gemv_rows(GEMV_R2_TOKENS, 0), 2);
    assert_eq!(gemv_rows(GEMV_R4_TOKENS, 0), 4);
    assert_eq!(gemv_rows(GEMV_MAX_N, 0), 4);
    // Forced.
    assert_eq!(gemv_rows(3, 4), 4);
    assert_eq!(gemv_rows(8, 1), 1);
    assert_eq!(gemv_rows(8, 3), 4);
}

/// The gate op's bytes: `x` times `sigmoid(g)` read through a view of heads, quantized as
/// [`quantize_token`] does.
#[test]
fn gate_quantize_matches_the_reference() {
    let (k, n) = (256i64, 3i64);
    let mut r = Rng(7);
    let xs: Vec<f32> = (0..k * n).map(|_| r.unit() * 3.0).collect();
    // The gate: 2 heads of 128 values inside rows of 512 floats (a query projection's gate).
    let gs: Vec<f32> = (0..512 * n).map(|_| r.unit() * 4.0).collect();
    let ctx = Context::new(16, 16);
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let gfull = ctx.new_tensor(types::F32, &[512, n]).as_input();
    let g = ctx.view_3d(gfull, [128, 2, n], [512 / 2 * 4, 512 * 4], 0);
    let xr = Rows {
        ld: k,
        run: k,
        stride: k,
    };
    let gr = Rows {
        ld: 512,
        run: 128,
        stride: 256,
    };
    let q = gate_quantize(&ctx, x, xr, g, gr, k, n).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(q);
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(2);
    ctx.alloc_graph(&graph, ComputeAllocator::new(cpu.buffer_type()))
        .unwrap();
    x.set_f32(&xs);
    gfull.set_f32(&gs);
    cpu.compute(&graph).unwrap();
    let got = q.bytes();
    let (codes, _) = layout(k, n);
    let (k, n) = (k as usize, n as usize);
    for t in 0..n {
        let mut v = xs[t * k..(t + 1) * k].to_vec();
        for (i, a) in v.iter_mut().enumerate() {
            let gv = gs[t * 512 + (i / 128) * 256 + i % 128];
            *a *= 1.0 / (1.0 + (-gv).exp());
        }
        let (tq, ts) = quantize_token(&v);
        let qb: Vec<u8> = tq.iter().map(|&c| c as u8).collect();
        assert_eq!(&got[t * k..(t + 1) * k], &qb[..], "token {t}");
        let s = f32::from_le_bytes(got[codes + 4 * t..][..4].try_into().unwrap());
        assert_eq!(s, ts);
    }
}

/// Several weights of one input in one GEMV node: each result as its own [`mul_mat`] gives it.
#[test]
fn many_weights_match_one_each() {
    let (k, n) = (256i64, 2i64);
    let ms = [8i64, 24, 16];
    let mut r = Rng(11);
    let ctx = Context::new(32, 32);
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let ws: Vec<_> = ms
        .iter()
        .map(|&m| {
            (
                ctx.new_tensor(types::I8, &[k, m]).as_input(),
                ctx.new_tensor(types::F32, &[m]).as_input(),
            )
        })
        .collect();
    let many = mul_mat_many(&ctx, &ws, x);
    let one: Vec<_> = ws.iter().map(|&(w, s)| mul_mat(&ctx, w, x, s)).collect();
    let mut graph = ctx.new_graph(32);
    for t in many.iter().chain(&one) {
        graph.expand(t.as_output());
    }
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(2);
    ctx.alloc_graph(&graph, ComputeAllocator::new(cpu.buffer_type()))
        .unwrap();
    x.set_f32(&(0..k * n).map(|_| r.unit()).collect::<Vec<_>>());
    for (&(w, s), &m) in ws.iter().zip(&ms) {
        w.set_bytes(&r.codes((k * m) as usize));
        s.set_f32(&(0..m).map(|_| 0.01 + r.unit().abs()).collect::<Vec<_>>());
    }
    cpu.compute(&graph).unwrap();
    for (i, (a, b)) in many.iter().zip(&one).enumerate() {
        assert_eq!(a.ne(), b.ne(), "weight {i}");
        assert_eq!(a.to_f32(), b.to_f32(), "weight {i}");
    }
}

/// #1392: [`quantize_dot`] against [`quantize`] and ggml's `mul_mat(w, x)` (ggml-cuda's
/// `mul_mat_vec_f`) on a GPU, the codes, the scales and the dots bit for bit, at a Basalt pack's
/// hidden size (2048) and prompt step sizes.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU with int8 tensor cores"]
fn cuda_quantize_dot_matches_quantize_and_ggml() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for &(k, n) in &[(2048i64, 9i64), (2048, 61), (2048, 4096), (2048, 16384)] {
        let mut r = Rng(k as u64 * 13 + n as u64);
        let xs: Vec<f32> = (0..k * n).map(|_| 4.0 * r.unit()).collect();
        let ws: Vec<f32> = (0..k).map(|_| 0.05 * r.unit()).collect();
        let ctx = Context::new(32, 32);
        let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
        let w = ctx.new_tensor(types::F32, &[k, 1]).as_input();
        assert!(quantize_dot_fits(x, w), "{k} x {n}");
        let (xq, g) = quantize_dot(&ctx, x, w);
        let (xq, g) = (ctx.cont(xq).as_output(), ctx.cont(g).as_output());
        let want_q = quantize(&ctx, x).as_output();
        let want_g = ctx.mul_mat(w, x).as_output();
        let mut graph = ctx.new_graph(32);
        for t in [xq, g, want_q, want_g] {
            graph.expand(t);
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .unwrap();
        x.set_f32(&xs);
        w.set_f32(&ws);
        gpu.compute(&graph).unwrap();
        assert_eq!(xq.bytes(), want_q.bytes(), "{k} x {n}: codes and scales");
        let (g, want_g) = (g.to_f32(), want_g.to_f32());
        let i = g
            .iter()
            .zip(&want_g)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(i.map(|i| (i, g[i], want_g[i])), None, "{k} x {n}: the dots");
    }
}

/// The TMA GEMM's routing: [`Gemm::Auto`] takes the three-stage 128 x 128 tile, a CTA a tile;
/// the 128 x 256 tile runs persistent CTAs over the SMs (the 128 x 128 one where m isn't a
/// multiple of 256); row-tile raster groups past 16 MiB of activations; none below 128 tokens,
/// off the K step or for the cp.async GEMMs.
#[test]
fn tma_route_picks_the_tile() {
    let l = |kernel, tiles, grid, group| {
        Some(TmaLaunch {
            kernel,
            tiles,
            grid,
            group,
        })
    };
    // A 4,096-token step on 48 SMs: 64 x 32 tiles.
    assert_eq!(
        tma_route(8192, 4096, 2048, 48, Gemm::Auto),
        l(2, 2048, 2048, 0)
    );
    assert_eq!(
        tma_route(8192, 4096, 2048, 48, Gemm::TmaBig),
        l(0, 1024, 48, 0)
    );
    assert_eq!(
        tma_route(384, 4096, 2048, 48, Gemm::TmaBig),
        l(1, 96, 96, 0)
    );
    assert_eq!(
        tma_route(8192, 4096, 2048, 48, Gemm::TmaMid),
        l(1, 2048, 2048, 0)
    );
    assert_eq!(
        tma_route(8192, 4096, 2048, 48, Gemm::TmaMidP),
        l(1, 2048, 48, 0)
    );
    assert_eq!(
        tma_route(8192, 4096, 2048, 48, Gemm::TmaMid3),
        l(2, 2048, 2048, 0)
    );
    // 1,000 tokens: 8 token tiles, the last one partial.
    assert_eq!(tma_route(256, 1000, 2048, 48, Gemm::Auto), l(2, 16, 16, 0));
    // 16,384 tokens of 2,048 (32 MiB): groups of 8 row tiles.
    assert_eq!(
        tma_route(4096, 16384, 2048, 48, Gemm::Auto),
        l(2, 4096, 4096, 8)
    );
    assert_eq!(tma_route(8192, 4096, 2048, 48, Gemm::CpAsync), None);
    assert_eq!(tma_route(8192, 127, 2048, 48, Gemm::Auto), None);
    assert_eq!(tma_route(8192, 4096, 2000, 48, Gemm::Auto), None);
    assert_eq!(tma_route(8000, 4096, 2048, 48, Gemm::Auto), None);
}

/// The register-fed GEMM's routing (#1394): 2 token tiles up to 16 tokens, 4 up to
/// [`FEW_MAX_N`]; a warp a tile from 2 tiles per SM (4 above 16 tokens), else 4; forced or off;
/// none past [`FEW_MAX_N`] tokens or for rows off its 16-row tiles.
#[test]
fn few_route_by_rows() {
    // 48 SMs: 8,192 rows are 512 tiles, 2,048 are 128, 1,536 are 96, 512 are 32.
    assert_eq!(few_route(&[8192], 9, 48, 0), Some((2, 1)));
    assert_eq!(few_route(&[8192, 4096], 16, 48, 0), Some((2, 1)));
    assert_eq!(few_route(&[2048], 16, 48, 0), Some((2, 1)));
    assert_eq!(few_route(&[1024, 512], 9, 48, 0), Some((2, 1)));
    assert_eq!(few_route(&[1024, 256], 9, 48, 0), Some((2, 4)));
    assert_eq!(few_route(&[512], 9, 48, 0), Some((2, 4)));
    assert_eq!(few_route(&[8192], 17, 48, 0), Some((4, 1)));
    assert_eq!(few_route(&[2048], FEW_MAX_N, 48, 0), Some((4, 4)));
    assert_eq!(few_route(&[4096], FEW_MAX_N, 48, 0), Some((4, 1)));
    // Forced.
    assert_eq!(few_route(&[8192], 9, 48, 4), Some((2, 4)));
    assert_eq!(few_route(&[512], 9, 48, 1), Some((2, 1)));
    assert_eq!(few_route(&[8192], 9, 48, FEW_OFF), None);
    // Not taken.
    assert_eq!(few_route(&[8192], FEW_MAX_N + 1, 48, 0), None);
    assert_eq!(few_route(&[8192], 0, 48, 0), None);
    assert_eq!(few_route(&[8200], 9, 48, 0), None);
    assert_eq!(few_route(&[4096, 24], 9, 48, 0), None);
    assert_eq!(few_route(&[], 9, 48, 0), None);
    // The GEMV's tokens always; past them where the GEMMs run (none on the CPU, whatever GPU
    // the host has: the route itself takes these weights).
    assert!(takes_many(GEMV_MAX_N, &[24, 8]));
    assert_eq!(
        takes_many(GEMV_MAX_N + 1, &[8192, 4096]),
        takes_gemm(GEMV_MAX_N + 1)
    );
}

/// Several weights of one input in one W8A8 node (the register-fed GEMM's, #1394): each result
/// has the bits its own [`mul_mat_q`] gives it.
#[test]
fn many_weights_w8a8_match_one_each() {
    let (k, n) = (256i64, 12i64);
    let ms = [32i64, 16, 48];
    let mut r = Rng(13);
    let ctx = Context::new(32, 32);
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let ws: Vec<_> = ms
        .iter()
        .map(|&m| {
            (
                ctx.new_tensor(types::I8, &[k, m]).as_input(),
                ctx.new_tensor(types::F32, &[m]).as_input(),
            )
        })
        .collect();
    let many = many_node(&ctx, &ws, x, true);
    let one: Vec<_> = ws.iter().map(|&(w, s)| mul_mat_q(&ctx, w, x, s)).collect();
    // SAFETY: nodes of the live context.
    unsafe {
        let p = crate::ggml::external_params(&*(*many[0].raw()).view_src);
        assert_eq!(p[..2], [MODE_Q, n as i32]);
        assert_eq!(
            (*(*many[0].raw()).view_src).src[2],
            (*one[0].raw()).src[2],
            "one quantization"
        );
    }
    let mut graph = ctx.new_graph(32);
    for t in many.iter().chain(&one) {
        graph.expand(t.as_output());
    }
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(2);
    ctx.alloc_graph(&graph, ComputeAllocator::new(cpu.buffer_type()))
        .unwrap();
    x.set_f32(&(0..k * n).map(|_| r.unit()).collect::<Vec<_>>());
    for (&(w, s), &m) in ws.iter().zip(&ms) {
        w.set_bytes(&r.codes((k * m) as usize));
        s.set_f32(&(0..m).map(|_| 0.01 + r.unit().abs()).collect::<Vec<_>>());
    }
    cpu.compute(&graph).unwrap();
    for (i, (a, b)) in many.iter().zip(&one).enumerate() {
        assert_eq!(a.ne(), b.ne(), "weight {i}");
        let (a, b) = (a.to_f32(), b.to_f32());
        assert!(
            a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "weight {i}"
        );
    }
}

/// #1394: the register-fed GEMM at 1-32 tokens on a GPU, with 1, 2 and 4 warps a tile and its
/// pick, gives the CPU's bits (as the skinny GEMM does), for one weight and for 2-3 weights in
/// one node.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU with int8 tensor cores"]
fn cuda_few_matches_the_cpu() {
    let _force = force_guard();
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(8);
    for &(k, ms, n) in &[
        (2048i64, &[512i64][..], 9i64),
        (2048, &[8192], 16),
        (4096, &[2048], 12),
        (512, &[2048], 11),
        (2048, &[4096], 1),
        (2048, &[1024], 24),
        (2048, &[256], 32),
        (2048, &[8192, 4096], 13),
        (2048, &[4096, 512, 512], 10),
        (2048, &[1024, 512], 20),
        // 12 tiles: four warps splitting k on any GPU of 4+ SMs.
        (2048, &[128, 64], 20),
    ] {
        let mut r = Rng(k as u64 * 17 + ms[0] as u64 * 5 + n as u64);
        let data: Vec<_> = ms
            .iter()
            .map(|&m| {
                (
                    r.codes((k * m) as usize),
                    (0..m)
                        .map(|_| 0.001 + 0.01 * r.unit().abs())
                        .collect::<Vec<f32>>(),
                )
            })
            .collect();
        let xs: Vec<f32> = (0..k * n).map(|_| r.unit()).collect();
        let run = |b: &mut Backend| {
            let ctx = Context::new(32, 32);
            let ws: Vec<_> = ms
                .iter()
                .map(|&m| {
                    (
                        ctx.new_tensor(types::I8, &[k, m]).as_input(),
                        ctx.new_tensor(types::F32, &[m]).as_input(),
                    )
                })
                .collect();
            let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
            let ys = if ws.len() > 1 {
                many_node(&ctx, &ws, x, true)
            } else {
                vec![mul_mat_q(&ctx, ws[0].0, x, ws[0].1)]
            };
            let mut graph = ctx.new_graph(32);
            for y in &ys {
                graph.expand(y.as_output());
            }
            ctx.alloc_graph(&graph, ComputeAllocator::new(b.buffer_type()))
                .unwrap();
            for ((w, s), (codes, scales)) in ws.iter().zip(&data) {
                w.set_bytes(codes);
                s.set_f32(scales);
            }
            x.set_f32(&xs);
            b.compute(&graph).unwrap();
            ys.iter().flat_map(|y| y.to_f32()).collect::<Vec<f32>>()
        };
        let c = run(&mut cpu);
        // Several weights in one node always take the automatic route (one warp a tile, or four
        // splitting k), so they run once; one weight runs every forced split and the skinny GEMM.
        for f in [0u8, 1, 2, 4, FEW_OFF] {
            if f != 0 && ms.len() > 1 {
                continue;
            }
            force_few(f);
            let g = run(&mut gpu);
            force_few(0);
            assert!(
                g.iter().zip(&c).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{k} x {ms:?} x {n}, forced {f}: the GEMM's bits"
            );
        }
    }
}

/// The shared expert's ops (#1394) at a Basalt pack's shapes, scaled down: gate and up in one
/// GEMV, ggml's SwiGLU, the down GEMV. `shexp_side` replaces them with one node (`side`), read
/// through its join; `ops` builds them as the model does without it.
fn shexp_graph(
    b: &mut Backend,
    (k, m, md, n): (i64, i64, i64, i64),
    side: bool,
    seed: u64,
) -> Vec<f32> {
    let mut r = Rng(seed);
    let ctx = Context::new(32, 32);
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let w = |kk: i64, mm: i64| {
        (
            ctx.new_tensor(types::I8, &[kk, mm]).as_input(),
            ctx.new_tensor(types::F32, &[mm]).as_input(),
        )
    };
    let (gate, up, down) = (w(k, m), w(k, m), w(m, md));
    let y = if side {
        assert!(shexp_fits(gate.0, up.0, down.0, x));
        let (sh, _) = shexp_side(&ctx, gate, up, down, x);
        crate::model::core::l2_prefetch::side_join_into(&ctx, sh, &[x])
    } else {
        let gu = mul_mat_many(&ctx, &[gate, up], x);
        mul_mat(&ctx, down.0, ctx.swiglu_split(gu[0], gu[1]), down.1)
    }
    .as_output();
    let mut graph = ctx.new_graph(32);
    graph.expand(y);
    ctx.alloc_graph(&graph, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    x.set_f32(&(0..k * n).map(|_| r.unit()).collect::<Vec<_>>());
    for (w, s) in [gate, up, down] {
        let (kk, mm) = (w.ne()[0], w.ne()[1]);
        w.set_bytes(&r.codes((kk * mm) as usize));
        s.set_f32(
            &(0..mm)
                .map(|_| 0.001 + 0.01 * r.unit().abs())
                .collect::<Vec<_>>(),
        );
    }
    b.compute(&graph).unwrap();
    assert_eq!(y.ne(), [md, n, 1, 1]);
    y.to_f32()
}

/// On the CPU the side node gives the values of the three ops (#1394; ggml's CPU SiLU may
/// round differently from the scalar one, so within a tolerance).
#[test]
fn shexp_side_matches_the_ops_on_the_cpu() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(2);
    for n in [1i64, 3, 8] {
        let shape = (256, 128, 384, n);
        let a = shexp_graph(&mut cpu, shape, true, 5 + n as u64);
        let b = shexp_graph(&mut cpu, shape, false, 5 + n as u64);
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() <= 1e-4 * b.abs().max(1e-2), "{n}: {a} vs {b}");
        }
    }
}

/// On a GPU the side-stream shared expert has the bits of the three ops it replaces (#1394),
/// at a Basalt pack's Qwen4-35B-A3B shapes (2048 -> 512 -> 2048) and verify step sizes.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_shexp_side_matches_the_ops() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for n in 1i64..=8 {
        let shape = (2048, 512, 2048, n);
        let a = shexp_graph(&mut gpu, shape, true, 9 + n as u64);
        let b = shexp_graph(&mut gpu, shape, false, 9 + n as u64);
        assert!(
            a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{n} tokens: the side node's bits"
        );
    }
}
