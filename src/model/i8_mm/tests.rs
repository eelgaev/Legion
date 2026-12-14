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

/// The packed layout: codes first, then one F32 scale per token, or per group of a token.
#[test]
fn layout_packs_codes_then_scales() {
    assert_eq!(layout(128, 3, 0), (384, 396));
    assert_eq!(layout(2048, 0, 0), (0, 0));
    assert_eq!(layout(128, 3, 32), (384, 384 + 4 * 12));
    assert_eq!(layout(256, 5, 128), (1280, 1280 + 4 * 10));
    assert!(takes_k(128) && takes_k(4096));
    assert!(!takes_k(64) && !takes_k(0) && !takes_k(200));
}

/// One CPU graph of `w` (`[k, m]`, scales per row) over `n` tokens: the W8A8 GEMM's bits and
/// the GEMV's values against plain references, and the quantization node's bytes.
fn cpu_case(k: i64, m: i64, n: i64, seed: u64) {
    cpu_case_g(k, m, n, seed, 0);
}

/// [`cpu_case`] with activation groups of `g` (0: per token): the codes, the group-major scales,
/// and the GEMM's bits as the folds of [`fold_width`] values in `k` order give them.
fn cpu_case_g(k: i64, m: i64, n: i64, seed: u64, g: i64) {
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
    let q = mul_mat_q_g(&ctx, w, x, sc, g).as_output();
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

    let (cbytes, total) = layout(k, n, g);
    let (k, m, n, gu) = (k as usize, m as usize, n as usize, g as usize);
    let packed = xq.bytes();
    assert_eq!(packed.len(), total);
    let (got_q, got_q8) = (q.to_f32(), f.to_f32());
    let scale_at = |i: usize| f32::from_le_bytes(packed[cbytes + 4 * i..][..4].try_into().unwrap());
    for t in 0..n {
        let (tq, ts) = quantize_groups(&xs[t * k..(t + 1) * k], gu);
        let qb: Vec<u8> = tq.iter().map(|&c| c as u8).collect();
        assert_eq!(&packed[t * k..(t + 1) * k], &qb[..], "token {t}'s codes");
        for (i, &s) in ts.iter().enumerate() {
            assert_eq!(scale_at(i * n + t), s, "token {t}'s scale {i}");
        }
        for j in 0..m {
            let row = &codes[j * k..(j + 1) * k];
            let dot = |r: std::ops::Range<usize>| -> i64 {
                row[r.clone()]
                    .iter()
                    .zip(&tq[r])
                    .map(|(&a, &b)| i64::from(a as i8) * i64::from(b))
                    .sum()
            };
            let want = if g == 0 {
                dot(0..k) as i32 as f32 * ts[0] * scales[j]
            } else {
                let fw = fold_width(g) as usize;
                (0..k / fw).fold(0f32, |acc, c| {
                    (dot(c * fw..c * fw + fw) as f32).mul_add(ts[c * fw / gu], acc)
                }) * scales[j]
            };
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

/// #1392 part 5: the same with K-group activations of 32, 64 and 128 values.
#[test]
fn cpu_grouped_matmuls_match_the_references() {
    for (i, g) in [32i64, 64, 128].into_iter().enumerate() {
        cpu_case_g(128, 5, 3, 3 + i as u64, g);
        cpu_case_g(256, 9, 12, 7 + i as u64, g);
    }
}

/// Groups: each group of a token is quantized on its own (its own amax), so a group of small
/// values keeps its resolution next to a large one; the per-token row rounds it to few codes.
#[test]
fn quantize_groups_scale_each_group() {
    let mut x = vec![0.01f32; 64];
    x[40] = 5.0;
    let (q, s) = quantize_groups(&x, 32);
    assert_eq!(s.len(), 2);
    assert_eq!(s[0], 0.01 / 127.0);
    assert_eq!(s[1], 5.0 / 127.0);
    assert!(q[..32].iter().all(|&c| c == 127));
    assert_eq!(q[40], 127);
    let (q0, s0) = quantize_groups(&x, 0);
    assert_eq!(s0, vec![5.0 / 127.0]);
    assert!(
        q0[..32].iter().all(|&c| c == 0),
        "per token: 0.01 rounds to 0"
    );
    let (qt, st) = quantize_token(&x);
    assert_eq!((q0, s0[0]), (qt, st));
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
        assert_eq!((*(*a.raw()).src[2]).ne[0] as usize, layout(256, 40, 0).1);
    }
}

/// The GPU's W8A8 GEMMs (skinny, 128 x 128 and 256 x 128 tiles; per-token and K-group
/// activations) give the CPU's bits; the GEMV matches the CPU to F32 rounding.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU with int8 tensor cores"]
fn cuda_matches_the_cpu() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(8);
    for g in ACT_GROUPS {
        for &(k, m, n) in &[
            (2048i64, 512i64, 1i64),
            (2048, 512, 8),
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
                    mul_mat_q_g(&ctx, w, x, sc, g)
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
            let (gpu_out, c) = (run(&mut gpu), run(&mut cpu));
            if n > GEMV_MAX_N {
                assert!(
                    gpu_out
                        .iter()
                        .zip(&c)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{k} x {m} x {n}, groups {g}: the GEMM's bits"
                );
            } else {
                for (a, b) in gpu_out.iter().zip(&c) {
                    assert!(
                        (a - b).abs() <= 1e-4 * b.abs().max(1e-2),
                        "{k} x {m} x {n}: {a} vs {b}"
                    );
                }
            }
        }
    }
}

/// The gate op's bytes: `x` times `sigmoid(g)` read through a view of heads, quantized as
/// [`quantize_token`] does (or per K group, [`quantize_groups`]).
#[test]
fn gate_quantize_matches_the_reference() {
    for group in ACT_GROUPS {
        gate_case(group);
    }
}

fn gate_case(group: i64) {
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
    let q = gate_quantize_g(&ctx, x, xr, g, gr, k, n, group).as_output();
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
    let (codes, _) = layout(k, n, group);
    let (k, n) = (k as usize, n as usize);
    for t in 0..n {
        let mut v = xs[t * k..(t + 1) * k].to_vec();
        for (i, a) in v.iter_mut().enumerate() {
            let gv = gs[t * 512 + (i / 128) * 256 + i % 128];
            *a *= 1.0 / (1.0 + (-gv).exp());
        }
        let (tq, ts) = quantize_groups(&v, group as usize);
        let qb: Vec<u8> = tq.iter().map(|&c| c as u8).collect();
        assert_eq!(
            &got[t * k..(t + 1) * k],
            &qb[..],
            "token {t}, groups {group}"
        );
        for (i, &want) in ts.iter().enumerate() {
            let at = codes + 4 * (i * n + t);
            let s = f32::from_le_bytes(got[at..][..4].try_into().unwrap());
            assert_eq!(s, want, "token {t}, scale {i}, groups {group}");
        }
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
