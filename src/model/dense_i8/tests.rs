//! The int8 dense matmul against the decoded copy, and the copy against its weights.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as f32 / u32::MAX as f32 * 2.0 - 1.0
        })
        .collect()
}

/// `w` (`m` rows of `k`) as codes, scales and the values they stand for.
fn copy(w: &[f32], k: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let (m, blocks) = (w.len() / k, k / BLOCK);
    let (mut codes, mut scales) = (vec![0u8; w.len()], vec![0f32; m * blocks]);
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

fn run(b: &mut Backend, w: &[f32], x: &[f32], k: usize) -> Vec<f32> {
    let (m, n) = (w.len() / k, x.len() / k);
    let (codes, scales, _) = copy(w, k);
    let ctx = Context::new(16, 16);
    let c = ctx.new_tensor(types::I8, &[k as i64, m as i64]).as_input();
    let s = ctx
        .new_tensor(types::F32, &[scales.len() as i64])
        .as_input();
    let xt = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
    let out = mul_mat(&ctx, c, xt, s).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    c.set_bytes(&codes);
    s.set_f32(&scales);
    xt.set_f32(x);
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
fn a_copy_is_within_half_a_step_of_its_weights() {
    let k = 256;
    let mut w = noise(k * 64, 1);
    w[..64].fill(0.0);
    let (_, scales, dec) = copy(&w, k);
    for (i, (a, b)) in w.iter().zip(&dec).enumerate() {
        let s = scales[scale_at(i / k, i % k / BLOCK, k / BLOCK)];
        assert!((a - b).abs() <= 0.5001 * s, "{i}: {a} {b} {s}");
    }
    let mut seen: Vec<usize> = (0..64 * 4).map(|i| scale_at(i / 4, i % 4, 4)).collect();
    seen.sort_unstable();
    assert!(seen.into_iter().eq(0..256));
    assert!(takes_shape(2048, 12288) && !takes_shape(2048, 48) && !takes_shape(64, 64));
}

#[test]
fn the_op_is_the_decoded_copy() {
    let (k, m) = (192, 64);
    let (w, x) = (noise(k * m, 2), noise(k * 3, 3));
    let dec = copy(&w, k).2;
    let want: Vec<f32> = (0..3 * m)
        .map(|i| {
            let (r, t) = (i % m, i / m);
            (0..k).map(|c| dec[r * k + c] * x[t * k + c]).sum()
        })
        .collect();
    close(
        &run(&mut Backend::cpu().unwrap(), &w, &x, k),
        &want,
        1e-5,
        "cpu",
    );
}

/// A GPU the kernels run on; `None`, said on stderr, where there is none.
pub(super) fn gpu() -> Option<Backend> {
    let gpu = crate::ggml::gpu_device().map(|d| d.init().unwrap());
    let cc = crate::model::dense_mv::compute_capability();
    if gpu.is_none() || !cc.is_some_and(runs_on) {
        eprintln!("skipped: no GPU of compute capability 8.0 or newer");
        return None;
    }
    gpu
}

#[test]
#[ignore = "needs a GPU (compute capability 8.0+)"]
fn the_kernel_is_the_cpu_reference() {
    let Some(mut gpu) = gpu() else { return };
    let mut cpu = Backend::cpu().unwrap();
    // One block a warp and fewer, more blocks than are in flight, a last short round.
    for (k, m) in [(128, 32), (512, 96), (2048, 128), (2624, 64), (4096, 32)] {
        let w = noise(k * m, 4);
        for n in 1..=MAX_TOKENS as usize {
            // Values BF16 holds, so the kernel's rounding of its input changes nothing.
            let x: Vec<f32> = noise(k * n, 5)
                .iter()
                .map(|v| f32::from_bits(v.to_bits() & 0xffff_0000))
                .collect();
            let (g, c) = (run(&mut gpu, &w, &x, k), run(&mut cpu, &w, &x, k));
            close(&g, &c, 2e-5, &format!("k {k} m {m} n {n}"));
        }
    }
}

/// Several copies in one launch: each result has the bits of its own launch.
fn one_launch_is_the_launches(b: &mut Backend) {
    let k = 512;
    for n in [1usize, 5, 9, 16] {
        let x = noise(k * n, 7);
        let ws: Vec<_> = [8192usize, 96, 32, 32]
            .iter()
            .enumerate()
            .map(|(i, m)| noise(k * m, 8 + i as u32))
            .collect();
        let ctx = Context::new(32, 32);
        let xt = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
        let copies: Vec<_> = ws.iter().map(|w| copy(w, k)).collect();
        let ts: Vec<_> = (copies.iter())
            .map(|(c, s, _)| {
                let m = (c.len() / k) as i64;
                (
                    ctx.new_tensor(types::I8, &[k as i64, m]).as_input(),
                    ctx.new_tensor(types::F32, &[s.len() as i64]).as_input(),
                )
            })
            .collect();
        assert!(takes_many(&ts, xt) && !takes_many(&ts[..1], xt));
        let outs = mul_mats(&ctx, &ts, xt);
        let outs: Vec<_> = outs.into_iter().map(|o| ctx.cont(o).as_output()).collect();
        let mut graph = ctx.new_graph(32);
        for &o in &outs {
            graph.expand(o);
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(b.buffer_type()))
            .unwrap();
        xt.set_f32(&x);
        for ((c, s), (codes, scales, _)) in ts.iter().zip(&copies) {
            c.set_bytes(codes);
            s.set_f32(scales);
        }
        b.compute(&graph).unwrap();
        for (o, w) in outs.iter().zip(&ws) {
            assert_eq!(o.to_f32(), run(b, w, &x, k), "n {n}");
        }
    }
}

#[test]
fn copies_in_one_launch_are_the_launches() {
    one_launch_is_the_launches(&mut Backend::cpu().unwrap());
}

#[test]
#[ignore = "needs a GPU (compute capability 8.0+)"]
fn copies_in_one_launch_are_the_launches_cuda() {
    if let Some(mut gpu) = gpu() {
        one_launch_is_the_launches(&mut gpu);
    }
}

/// A GPU without the tensor cores is refused at the load, with a way to start.
#[test]
fn older_gpus_are_refused() {
    for (cc, version) in [(70, "7.0"), (75, "7.5")] {
        let e = refused(1, "V100", cc).expect("refused");
        assert!(e.contains("GPU 1 (V100)") && e.contains(version), "{e}");
    }
    for cc in [80, 86, 89, 90, 121] {
        assert_eq!(refused(0, "GPU", cc), None);
    }
}

/// The matmul's time against the BF16 weight's (`dense_mv`), a DeltaNet layer's `qkv` + `z` and
/// output shapes.
#[test]
#[ignore = "needs a GPU (compute capability 8.0+); timing"]
fn cuda_bench() {
    let Some(mut gpu) = gpu() else { return };
    for (k, m) in [(2048i64, 12288i64), (4096, 2048), (2048, 9216)] {
        for n in [1i64, 4, 8, 16] {
            let time = |gpu: &mut Backend, i8_: bool| {
                // As many copies as fill 1 GiB, read in turn: none is in L2 when its turn comes.
                let layers = ((1usize << 30) / (k * m) as usize).min(32);
                let ctx = Context::new(256, 256);
                let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
                let mut graph = ctx.new_graph(256);
                for _ in 0..layers {
                    let out = if i8_ {
                        let w = ctx.new_tensor(types::I8, &[k, m]).as_input();
                        let s = ctx.new_tensor(types::F32, &[k / 64 * m]).as_input();
                        mul_mat(&ctx, w, x, s)
                    } else {
                        let w = ctx.new_tensor(types::BF16, &[k, m]).as_input();
                        if n > 1 {
                            crate::model::dense_mv::mul_mat(&ctx, &[w], x)[0]
                        } else {
                            ctx.mul_mat(w, x)
                        }
                    };
                    graph.expand(out.as_output());
                }
                ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                    .unwrap();
                x.set_f32(&noise((k * n) as usize, 6));
                gpu.compute(&graph).unwrap();
                let t = std::time::Instant::now();
                for _ in 0..20 {
                    gpu.compute(&graph).unwrap();
                }
                t.elapsed().as_secs_f64() * 1e6 / (20 * layers) as f64
            };
            let (a, b) = (time(&mut gpu, false), time(&mut gpu, true));
            let bytes = (k * m) as f64;
            println!(
                "{k} x {m}, {n} tokens: BF16 {a:.1} us ({:.0} GB/s), int8 {b:.1} us ({:.0} GB/s)",
                2.0 * bytes / a / 1e3,
                bytes * 1.0625 / b / 1e3
            );
        }
    }
}
