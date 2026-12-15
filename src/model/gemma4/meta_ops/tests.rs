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
