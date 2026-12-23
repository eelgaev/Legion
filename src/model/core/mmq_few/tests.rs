//! The op's shape checks, scratch layout and CPU reference (the GPU kernels against ggml and an f32
//! reference: `legion mmq-few-bench` on the GPU box).

use super::*;
use crate::ggml::{Backend, ComputeAllocator, quantize};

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
fn fits_shape_takes_nemochonk_expert_steps() {
    let ctx = Context::new(64, 0);
    let up = ctx.new_tensor(types::MXFP4, &[768, 4096, 512]);
    let down = ctx.new_tensor(types::MXFP4, &[4096, 768, 512]);
    let q8 = ctx.new_tensor(types::Q8_0, &[2048, 768, 128]);
    let q4k = ctx.new_tensor(types::Q4_K, &[2048, 768, 128]);
    let q5 = ctx.new_tensor(types::Q5_1, &[2048, 768, 128]);
    let x = |k, n_x, n| ctx.new_tensor(types::F32, &[k, n_x, n]);
    let ids = |n| ctx.new_tensor(types::I32, &[10, n]);
    for n in [1, 2, 8, 16, 24] {
        assert!(fits_shape(up, x(768, 1, n), ids(n)), "up at {n}");
        assert!(fits_shape(down, x(4096, 10, n), ids(n)), "down at {n}");
        assert!(fits_shape(q8, x(2048, 1, n), ids(n)), "q8_0 at {n}");
        assert!(fits_shape(q4k, x(2048, 1, n), ids(n)), "q4_k at {n}");
    }
    // Past the column groups, another type, a column count that is neither 1 nor n_used.
    assert!(!fits_shape(up, x(768, 1, 25), ids(25)));
    assert!(!fits_shape(q5, x(2048, 1, 16), ids(16)));
    assert!(!fits_shape(down, x(4096, 3, 16), ids(16)));
    // On no GPU (the default until the engine sets one), or switched off, nothing is used.
    assert!(!usable(up, x(768, 1, 16), ids(16)));
}

#[test]
fn min_tokens_per_gpu_and_type() {
    assert_eq!(min_tokens(types::MXFP4, GPU_GB10), 4);
    assert_eq!(min_tokens(types::Q4_K, GPU_GB10), 2);
    assert_eq!(min_tokens(types::Q8_0, GPU_MMA), 9);
    assert_eq!(min_tokens(types::MXFP4, GPU_NONE), 0);
    assert_eq!(class_for(Some((7, 0))), GPU_NONE);
    assert_eq!(class_for(Some((8, 9))), GPU_MMA);
    assert_eq!(class_for(Some((12, 1))), GPU_GB10);
    assert_eq!(class_for(None), GPU_NONE);
}

/// The node has `mul_mat_id`'s shape and sources and nothing else (a scratch tensor in the graph
/// moved the graph's layout, and with it ggml-cuda's fusions, #814).
#[test]
fn node_has_mul_mat_ids_sources_only() {
    let ctx = Context::new(64, 0);
    let down = ctx.new_tensor(types::MXFP4, &[4096, 768, 512]);
    let x = ctx.new_tensor(types::F32, &[4096, 10, 16]);
    let ids = ctx.new_tensor(types::I32, &[10, 16]);
    let want = ctx.mul_mat_id(down, x, ids);
    let out = mul_mat_id(&ctx, down, x, ids);
    assert_eq!(out.ne(), want.ne());
    assert_eq!(out.ty(), want.ty());
    // SAFETY: live nodes of `ctx`.
    let (o, m) = unsafe { (&*out.raw(), &*want.raw()) };
    assert_eq!(o.src[..3], m.src[..3]);
    assert!(o.src[3..].iter().all(|s| s.is_null()), "no other source");
}

/// Every split of a step's entries into experts fits the pair count the scratch holds: one pair
/// per used expert plus one per further 8 entries.
#[test]
fn npairs_max_bounds_every_grouping() {
    for (n_used, n, n_expert) in [
        (10, 16, 512),
        (10, 24, 512),
        (8, 3, 4),
        (4, 24, 16),
        (1, 1, 1),
    ] {
        let entries = n_used * n;
        let max = npairs_max(n_used, n, n_expert);
        // All entries on one expert, and the entries spread as evenly as they go over as many
        // experts as there are entries.
        assert!(entries.div_ceil(NCOLS) <= max);
        let uneven: usize = (0..n_expert.min(entries))
            .map(|e| {
                let c = entries / n_expert.min(entries)
                    + usize::from(e < entries % n_expert.min(entries));
                c.div_ceil(NCOLS)
            })
            .sum();
        assert!(
            uneven <= max,
            "{n_used} x {n} over {n_expert}: {uneven} > {max}"
        );
    }
}

/// A step whose activations would not fit the per-stream scratch stays on ggml.
#[test]
fn fits_shape_refuses_a_scratch_past_the_buffer() {
    let ctx = Context::new(64, 0);
    let wide = ctx.new_tensor(types::Q8_0, &[65536, 256, 512]);
    let x = ctx.new_tensor(types::F32, &[65536, 1, 24]);
    let ids = ctx.new_tensor(types::I32, &[10, 24]);
    assert!(scratch_layout(65536, 10, 24, 512).1 > SCRATCH_BYTES);
    assert!(!fits_shape(wide, x, ids));
    // NemoChonk's widest step fits.
    assert!(scratch_layout(4096, 10, 24, 512).1 <= SCRATCH_BYTES);
}

/// The CPU implementation (the wiring's reference) matches ggml's `mul_mat_id` on the CPU, a
/// skipped slot (id -1) gives zeros.
#[test]
fn cpu_reference_matches_ggml_mul_mat_id() {
    let (k, rows, n_expert, n_used, n) = (256usize, 32usize, 6usize, 3usize, 4usize);
    let w = noise(k * rows * n_expert, 3);
    let q = quantize(types::Q8_0, &w, k);
    let x = noise(k * n, 5);
    let mut ids: Vec<i32> = (0..n * n_used)
        .map(|i| ((i * 7 + i / 3) % n_expert) as i32)
        .collect();
    ids[4] = -1;
    let mut cpu = Backend::cpu().expect("cpu backend");
    let ctx = Context::new(16, 16);
    let wt = ctx.new_tensor(types::Q8_0, &[k as i64, rows as i64, n_expert as i64]);
    let xt = ctx.new_tensor(types::F32, &[k as i64, 1, n as i64]);
    let it = ctx.new_tensor(types::I32, &[n_used as i64, n as i64]);
    ctx.alloc_tensors(cpu.buffer_type()).unwrap();
    wt.set_bytes(&q);
    xt.set_f32(&x);
    it.set_i32(&ids);
    let ours = mul_mat_id(&ctx, wt, xt, it);
    let mut g = ctx.new_graph(16);
    g.expand(ours);
    ctx.alloc_graph(&g, ComputeAllocator::new(cpu.buffer_type()))
        .unwrap();
    cpu.compute(&g).unwrap();
    let got = ours.to_f32();
    // The f32 reference over the dequantized weights.
    let deq: Vec<f32> = (0..rows * n_expert)
        .flat_map(|r| {
            let rb = crate::ggml::row_size(types::Q8_0, k);
            crate::ggml::dequantize(types::Q8_0, &q[r * rb..][..rb], k)
        })
        .collect();
    for t in 0..n {
        for j in 0..n_used {
            let e = ids[t * n_used + j];
            for r in 0..rows {
                let v = got[(t * n_used + j) * rows + r];
                if e < 0 {
                    assert_eq!(v, 0.0, "skipped slot");
                    continue;
                }
                let row = &deq[(e as usize * rows + r) * k..][..k];
                let want: f32 = row.iter().zip(&x[t * k..][..k]).map(|(a, b)| a * b).sum();
                assert!(
                    (v - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "{t} {j} {r}: {v} vs {want}"
                );
            }
        }
    }
}

/// The plain-matmul op takes NemoChonk's Q8_0 projections of 1-24 columns with rows of 2,048+
/// values, nothing else; switched off (the default) nothing is used.
#[test]
fn fits_dense_takes_nemochonk_projections() {
    let ctx = Context::new(64, 0);
    let q = ctx.new_tensor(types::Q8_0, &[3072, 3072]);
    let down = ctx.new_tensor(types::Q8_0, &[4096, 3072]);
    let short = ctx.new_tensor(types::Q8_0, &[1536, 3072]);
    let q4k = ctx.new_tensor(types::Q4_K, &[3072, 3072]);
    let x = |k, n| ctx.new_tensor(types::F32, &[k, n]);
    for n in [1, 2, 8, 9, 16, 24] {
        assert!(fits_dense(q, x(3072, n)), "q at {n}");
        assert!(fits_dense(down, x(4096, n)), "down at {n}");
    }
    assert!(!fits_dense(q, x(3072, 25)), "past 24 columns");
    assert!(!fits_dense(short, x(1536, 4)), "fewer than 8 units a row");
    assert!(!fits_dense(q4k, x(3072, 4)), "Q8_0 only");
    assert!(
        !fits_dense(q, ctx.new_tensor(types::F32, &[3072, 4, 2])),
        "2D x only"
    );
    assert!(!dense_usable(q, x(3072, 16)));
    assert_eq!(dense_min_tokens(GPU_GB10), 2);
    assert_eq!(dense_min_tokens(GPU_MMA), 5);
    assert_eq!(dense_min_tokens(GPU_NONE), 0);
    assert!(dense_scratch_bytes(12288, 24) <= SCRATCH_BYTES);
}

/// With `--dense-mmq-few` the op takes NemoChonk's attention and DeltaProduct projections in the
/// steps `q8_group` would group too (2-8 columns on a GB10, 5-8 on other sm_80+ GPUs), so
/// `lmm_dense` leaves those steps to it; one column stays `q8_group`'s.
#[test]
fn dense_mmq_few_goes_before_q8_group() {
    use crate::model::core::q8_group;
    let ctx = Context::new(64, 0);
    let ws = [3072, 128, 128, 128].map(|rows| ctx.new_tensor(types::Q8_0, &[3072, rows]));
    for n in 1..=q8_group::MAX_TOKENS {
        let x = ctx.new_tensor(types::F32, &[3072, n]);
        assert!(q8_group::fits_all(&ws, x), "{n} columns");
        for w in ws {
            assert_eq!(dense_takes(GPU_GB10, w, x), n >= 2, "{n} columns");
            assert_eq!(dense_takes(GPU_MMA, w, x), n >= 5, "{n} columns");
            assert!(!dense_takes(GPU_NONE, w, x), "{n} columns");
            // Switched off (the default): `q8_group` keeps them all.
            assert!(!dense_usable(w, x));
        }
    }
}

/// Runs `node` (made in `ctx`, its inputs set) on the CPU backend and returns its values.
fn run_cpu(ctx: &Context, cpu: &mut Backend, node: Tensor<'_>) -> Vec<f32> {
    let mut g = ctx.new_graph(16);
    g.expand(node);
    ctx.alloc_graph(&g, ComputeAllocator::new(cpu.buffer_type()))
        .unwrap();
    cpu.compute(&g).unwrap();
    node.to_f32()
}

/// The plain-matmul op's CPU implementation matches ggml's `mul_mat` on the CPU, and with the
/// clamped squared ReLU folded in, ggml's five nodes after it.
#[test]
fn cpu_dense_matches_ggml_mul_mat_and_act() {
    let (k, rows, n) = (2048usize, 48usize, 11usize);
    let w = noise(k * rows, 7);
    let q = quantize(types::Q8_0, &w, k);
    let x: Vec<f32> = noise(k * n, 9).iter().map(|v| v * 4.0).collect();
    let mut cpu = Backend::cpu().expect("cpu backend");
    let ctx = Context::new(32, 16);
    let wt = ctx.new_tensor(types::Q8_0, &[k as i64, rows as i64]);
    let xt = ctx.new_tensor(types::F32, &[k as i64, n as i64]);
    ctx.alloc_tensors(cpu.buffer_type()).unwrap();
    wt.set_bytes(&q);
    xt.set_f32(&x);
    let ours = mul_mat(&ctx, wt, xt);
    assert_eq!(ours.ne(), [rows as i64, n as i64, 1, 1]);
    let got = run_cpu(&ctx, &mut cpu, ours);
    // The f32 reference over the dequantized weights (ggml's CPU matmul quantizes x, so it is
    // only near: checked loosely).
    let rb = crate::ggml::row_size(types::Q8_0, k);
    for t in 0..n {
        for r in 0..rows {
            let row = crate::ggml::dequantize(types::Q8_0, &q[r * rb..][..rb], k);
            let want: f32 = row.iter().zip(&x[t * k..][..k]).map(|(a, b)| a * b).sum();
            let v = got[t * rows + r];
            assert!(
                (v - want).abs() <= 1e-3 * want.abs().max(1.0),
                "{t} {r}: {v} vs {want}"
            );
        }
    }
    let ctx2 = Context::new(32, 16);
    let wt2 = ctx2.new_tensor(types::Q8_0, &[k as i64, rows as i64]);
    let xt2 = ctx2.new_tensor(types::F32, &[k as i64, n as i64]);
    ctx2.alloc_tensors(cpu.buffer_type()).unwrap();
    wt2.set_bytes(&q);
    xt2.set_f32(&x);
    let ggml = run_cpu(&ctx2, &mut cpu, ctx2.mul_mat(wt2, xt2));
    for (i, (a, b)) in got.iter().zip(&ggml).enumerate() {
        assert!((a - b).abs() <= 1.0, "{i}: {a} vs ggml {b}");
    }
    // Folded activation: the f32 values through relu(c tanh(x / c))^2.
    let ctx3 = Context::new(32, 16);
    let wt3 = ctx3.new_tensor(types::Q8_0, &[k as i64, rows as i64]);
    let xt3 = ctx3.new_tensor(types::F32, &[k as i64, n as i64]);
    ctx3.alloc_tensors(cpu.buffer_type()).unwrap();
    wt3.set_bytes(&q);
    xt3.set_f32(&x);
    let node = mul_mat(&ctx3, wt3, xt3);
    assert!(fuse_relu_clamp_sqr(node, 1.0 / 16.0, 16.0));
    assert!(!fuse_relu_clamp_sqr(node, 1.0 / 16.0, 16.0), "folded once");
    let acted = run_cpu(&ctx3, &mut cpu, node);
    for (i, (a, v)) in acted.iter().zip(&got).enumerate() {
        assert_eq!(
            a.to_bits(),
            relu_clamp_sqr(*v, 1.0 / 16.0, 16.0).to_bits(),
            "{i}"
        );
    }
    // Not one of the op's nodes: nothing folded.
    assert!(!fuse_relu_clamp_sqr(xt3, 1.0 / 16.0, 16.0));
}
