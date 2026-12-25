use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// Deterministic values in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// `norm_add` and ggml's `add(mul(rms_norm(x), w), a)` on `backend`: (op, chain).
fn case(backend: &mut Backend, ncols: i64, n: i64) -> (Vec<f32>, Vec<f32>) {
    let eps = 1e-6f32;
    let ctx = Context::new(32, 32);
    let x = ctx.new_tensor(types::F32, &[ncols, n]).as_input();
    let w = ctx.new_tensor(types::F32, &[ncols]).as_input();
    let a = ctx.new_tensor(types::F32, &[ncols, n]).as_input();
    let op = norm_add(&ctx, x, w, a, eps).as_output();
    let chain = ctx.add(ctx.mul(ctx.rms_norm(x, eps), w), a).as_output();
    let mut graph = ctx.new_graph(32);
    graph.expand(op);
    graph.expand(chain);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let xs: Vec<f32> = noise((ncols * n) as usize, 7)
        .iter()
        .enumerate()
        .map(|(i, v)| v * 10f32.powi((i / ncols as usize % 5) as i32 - 2))
        .collect();
    x.set_f32(&xs);
    w.set_f32(&noise(ncols as usize, 8));
    a.set_f32(&noise((ncols * n) as usize, 9));
    backend.compute(&graph).unwrap();
    (op.to_f32(), chain.to_f32())
}

/// Gemma 4 31B's width (the 1024-thread order) and a narrow one (the 256-thread order), at
/// decode and verify row counts.
const CASES: [(i64, i64); 5] = [(5376, 1), (5376, 4), (5376, 63), (1000, 3), (128, 16)];

#[test]
fn norm_add_matches_the_chain() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    for (ncols, n) in CASES {
        let (op, chain) = case(&mut backend, ncols, n);
        for (i, (p, q)) in op.iter().zip(&chain).enumerate() {
            assert!(
                (p - q).abs() <= 1e-4 * (1.0 + q.abs()),
                "{ncols}x{n} at {i}: {p} vs {q}"
            );
        }
    }
}

/// On a GPU the op is ggml-cuda's fused rms_norm + mul + add bit for bit.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_norm_add_is_the_fused_chain() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for (ncols, n) in CASES {
        let (op, chain) = case(&mut gpu, ncols, n);
        assert!(
            op.iter()
                .zip(&chain)
                .all(|(p, q)| p.to_bits() == q.to_bits()),
            "{ncols}x{n}: differs"
        );
    }
}

#[test]
fn fits_decode_shapes_only() {
    let f = types::F32;
    let x = |c: i64, n: i64| (f, [c, n, 1, 1], [4, 4 * c as usize, 0, 0]);
    let w = |c: i64| (f, [c, 1, 1, 1], true);
    let a = |c: i64, n: i64| (f, [c, n, 1, 1], true);
    let fits = cfg!(feature = "cuda");
    assert_eq!(norm_add_fits(x(5376, 1), w(5376), a(5376, 1)), fits);
    assert_eq!(norm_add_fits(x(5376, 64), w(5376), a(5376, 64)), fits);
    // Prompt steps keep ggml's kernel.
    assert!(!norm_add_fits(x(5376, 65), w(5376), a(5376, 65)));
    // The weight is one row of x's width; a has x's shape and is contiguous.
    assert!(!norm_add_fits(x(5376, 4), w(5375), a(5376, 4)));
    assert!(!norm_add_fits(
        x(5376, 4),
        (f, [5376, 4, 1, 1], true),
        a(5376, 4)
    ));
    assert!(!norm_add_fits(x(5376, 4), w(5376), a(5376, 3)));
    assert!(!norm_add_fits(
        x(5376, 4),
        w(5376),
        (f, [5376, 4, 1, 1], false)
    ));
    // F32 only, rows contiguous.
    assert!(!norm_add_fits(
        (types::F16, [5376, 4, 1, 1], [2, 2 * 5376, 0, 0]),
        w(5376),
        a(5376, 4)
    ));
    assert!(!norm_add_fits(
        (f, [5376, 4, 1, 1], [8, 8 * 5376, 0, 0]),
        w(5376),
        a(5376, 4)
    ));
    assert!(!norm_add_fits(
        (f, [5376, 4, 2, 1], [4, 4 * 5376, 0, 0]),
        w(5376),
        (f, [5376, 4, 2, 1], true)
    ));
}

#[test]
fn parts_spread_few_rows_wide() {
    assert_eq!(norm_add_parts(1), 6);
    assert_eq!(norm_add_parts(4), 6);
    assert_eq!(norm_add_parts(16), 6);
    assert_eq!(norm_add_parts(24), 4);
    assert_eq!(norm_add_parts(63), 1);
    assert_eq!(norm_add_parts(64), 1);
}

#[test]
fn off_by_default() {
    // Neither flag is on unless `legion serve` was given it; graphs off a meta device never
    // take the ops either way.
    assert!(!ARGMAX.load(Ordering::Relaxed));
    assert!(!NORM_ADD.load(Ordering::Relaxed));
}

/// `norm_add_norm` and ggml's nodes for the same thing on `backend`: (op's r and h, the
/// chain's r and h), with the layer scale `s` or without.
fn case2(backend: &mut Backend, ncols: i64, n: i64, scaled: bool) -> [Vec<f32>; 4] {
    let (eps, eps2) = (1e-6f32, 1e-3f32);
    let ctx = Context::new(48, 48);
    let x = ctx.new_tensor(types::F32, &[ncols, n]).as_input();
    let w = ctx.new_tensor(types::F32, &[ncols]).as_input();
    let a = ctx.new_tensor(types::F32, &[ncols, n]).as_input();
    let s = ctx.new_tensor(types::F32, &[1]).as_input();
    let w2 = ctx.new_tensor(types::F32, &[ncols]).as_input();
    let sc = scaled.then_some(s);
    let (r, h) = norm_add_norm(&ctx, x, w, a, sc, w2, (eps, eps2));
    let (r, h) = (r.as_output(), h.as_output());
    let mut cr = ctx.add(ctx.mul(ctx.rms_norm(x, eps), w), a);
    if scaled {
        cr = ctx.mul(cr, s);
    }
    let ch = ctx.mul(ctx.rms_norm(cr, eps2), w2).as_output();
    let cr = cr.as_output();
    let mut graph = ctx.new_graph(48);
    for t in [r, h, cr, ch] {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let xs: Vec<f32> = noise((ncols * n) as usize, 17)
        .iter()
        .enumerate()
        .map(|(i, v)| v * 10f32.powi((i / ncols as usize % 5) as i32 - 2))
        .collect();
    x.set_f32(&xs);
    w.set_f32(&noise(ncols as usize, 18));
    a.set_f32(&noise((ncols * n) as usize, 19));
    if scaled {
        s.set_f32(&[0.37]);
    }
    w2.set_f32(&noise(ncols as usize, 20));
    backend.compute(&graph).unwrap();
    [r.to_f32(), h.to_f32(), cr.to_f32(), ch.to_f32()]
}

#[test]
fn norm_add_norm_matches_the_chain() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    for (ncols, n) in CASES {
        for scaled in [false, true] {
            let [r, h, cr, ch] = case2(&mut backend, ncols, n, scaled);
            for (op, chain) in [(&r, &cr), (&h, &ch)] {
                assert_eq!(op.len(), (ncols * n) as usize);
                for (i, (p, q)) in op.iter().zip(chain).enumerate() {
                    assert!(
                        (p - q).abs() <= 1e-4 * (1.0 + q.abs()),
                        "{ncols}x{n} scaled {scaled} at {i}: {p} vs {q}"
                    );
                }
            }
        }
    }
}

/// `norm_add_norm_bf16`'s r, h and BF16 rows of h, and those of `norm_add_norm` and a cast.
fn case_bf16(backend: &mut Backend, ncols: i64, n: i64) -> [Vec<u32>; 6] {
    let eps = (1e-8f32, 1e-5f32);
    let ctx = Context::new(48, 48);
    let x = ctx.new_tensor(types::F32, &[ncols, n]).as_input();
    let w = ctx.new_tensor(types::F32, &[ncols]).as_input();
    let a = ctx.new_tensor(types::F32, &[ncols, n]).as_input();
    let w2 = ctx.new_tensor(types::F32, &[ncols]).as_input();
    let (r, h) = norm_add_norm_bf16(&ctx, x, w, a, w2, eps);
    let b = ctx.shared_cast(h, types::BF16).expect("the op's BF16 rows");
    let (cr, ch) = norm_add_norm(&ctx, x, w, a, None, w2, eps);
    let cb = ctx.cast(ch, types::BF16);
    let out = [
        r,
        h,
        ctx.cast(b, types::F32),
        cr,
        ch,
        ctx.cast(cb, types::F32),
    ]
    .map(|t| t.as_output());
    let mut graph = ctx.new_graph(48);
    for t in out {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    x.set_f32(&noise((ncols * n) as usize, 21));
    w.set_f32(&noise(ncols as usize, 22));
    a.set_f32(&noise((ncols * n) as usize, 23));
    w2.set_f32(&noise(ncols as usize, 24));
    backend.compute(&graph).unwrap();
    out.map(|t| t.to_f32().iter().map(|v| v.to_bits()).collect())
}

#[test]
fn norm_add_norm_bf16_is_the_op_and_its_cast() {
    let mut backend = Backend::cpu().unwrap();
    for (ncols, n) in CASES {
        let [r, h, b, cr, ch, cb] = case_bf16(&mut backend, ncols, n);
        assert!(r == cr && h == ch && b == cb, "{ncols}x{n}");
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_norm_add_norm_bf16_is_the_op_and_its_cast() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for (ncols, n) in CASES.into_iter().chain([(6656, 6), (6656, 20)]) {
        let [r, h, b, cr, ch, cb] = case_bf16(&mut gpu, ncols, n);
        assert!(r == cr && h == ch && b == cb, "{ncols}x{n}");
    }
}

/// On a GPU both outputs are ggml-cuda's kernels' bits (fused rms_norm + mul + add, the
/// broadcast mul, fused rms_norm + mul).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_norm_add_norm_is_the_chain() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for (ncols, n) in CASES {
        for scaled in [false, true] {
            let [r, h, cr, ch] = case2(&mut gpu, ncols, n, scaled);
            let same =
                |p: &[f32], q: &[f32]| p.iter().zip(q).all(|(p, q)| p.to_bits() == q.to_bits());
            assert!(same(&r, &cr), "{ncols}x{n} scaled {scaled}: r differs");
            assert!(same(&h, &ch), "{ncols}x{n} scaled {scaled}: h differs");
        }
    }
}

#[test]
fn norm_add_norm_fits_rows_in_registers() {
    let f = types::F32;
    let w2 = |c: i64| (f, [c, 1, 1, 1], true);
    let s = Some((f, [1, 1, 1, 1], true));
    assert!(norm_add_norm_fits([5376, 4, 1, 1], None, w2(5376)));
    assert!(norm_add_norm_fits([5376, 4, 1, 1], s, w2(5376)));
    assert!(norm_add_norm_fits([8192, 1, 1, 1], s, w2(8192)));
    assert!(!norm_add_norm_fits([8193, 1, 1, 1], s, w2(8193)));
    assert!(!norm_add_norm_fits([5376, 4, 1, 1], s, w2(5375)));
    assert!(!norm_add_norm_fits(
        [5376, 4, 1, 1],
        s,
        (f, [5376, 1, 1, 1], false)
    ));
    assert!(!norm_add_norm_fits(
        [5376, 4, 1, 1],
        Some((f, [2, 1, 1, 1], true)),
        w2(5376)
    ));
    assert!(!norm_add_norm_fits(
        [5376, 4, 1, 1],
        Some((types::F16, [1, 1, 1, 1], true)),
        w2(5376)
    ));
}

#[test]
fn fused_parts_and_argmax_parts() {
    assert_eq!(norm_add_norm_parts(1, false), 6);
    assert_eq!(norm_add_norm_parts(4, false), 6);
    assert_eq!(norm_add_norm_parts(8, false), 4);
    assert_eq!(norm_add_norm_parts(16, false), 2);
    assert_eq!(norm_add_norm_parts(63, false), 1);
    assert_eq!(norm_add_norm_parts(6, true), 6);
    assert_eq!(norm_add_norm_parts(64, true), 2);
    assert_eq!(argmax_parts(1), 64);
    assert_eq!(argmax_parts(2), 64);
    assert_eq!(argmax_parts(3), 42);
    assert_eq!(argmax_parts(4), 32);
    assert_eq!(argmax_parts(16), 32);
}

/// The split argmax and norm ops are Gemma 4's default only (#1361).
#[test]
fn on_by_default_for_gemma4_only() {
    assert!(default_on("gemma4"));
    for arch in ["qwen4exp", "qwen35", "glm5-next", "gemma3", ""] {
        assert!(!default_on(arch), "{arch}");
    }
}
