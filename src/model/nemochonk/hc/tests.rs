use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// The op's CPU reference against the graph it replaces (two matmuls and an add, then per read a
/// matmul, its RMS norm and the norm weight, or the read alone) on ggml's CPU backend.
#[test]
fn cpu_reference_matches_ggml_nodes() {
    let (e, n) = (64i64, 3i64);
    let eps = 1e-5f32;
    let val = |i: usize, a: usize, d: f32| ((i * a % 31) as f32 - 15.0) / d;
    let mut b = Backend::cpu().unwrap();
    b.set_threads(2);
    let ctx = Context::new(32, 128);
    let streams = ctx.new_tensor(types::F32, &[3, e * n]);
    let mix = ctx.new_tensor(types::F32, &[3, 3]);
    let w = ctx.new_tensor(types::F32, &[3]);
    let out = ctx.new_tensor(types::F32, &[e, n]);
    let rw = [
        ctx.new_tensor(types::F32, &[3]),
        ctx.new_tensor(types::F32, &[3]),
    ];
    let norm = ctx.new_tensor(types::F32, &[e]);
    ctx.alloc_tensors(b.buffer_type()).unwrap();
    streams.set_f32(
        &(0..3 * e * n)
            .map(|i| val(i as usize, 7, 5.0))
            .collect::<Vec<_>>(),
    );
    mix.set_f32(&(0..9).map(|i| val(i, 5, 9.0)).collect::<Vec<_>>());
    w.set_f32(&[0.5, -1.25, 2.0]);
    out.set_f32(
        &(0..e * n)
            .map(|i| val(i as usize, 11, 3.0))
            .collect::<Vec<_>>(),
    );
    rw[0].set_f32(&[0.7, 0.2, -0.4]);
    rw[1].set_f32(&[-0.3, 1.1, 0.6]);
    norm.set_f32(
        &(0..e)
            .map(|i| 1.0 + val(i as usize, 3, 40.0))
            .collect::<Vec<_>>(),
    );
    let reads = [
        Read {
            w: rw[0],
            norm: Some(norm),
        },
        Read {
            w: rw[1],
            norm: None,
        },
    ];
    let (ours, our_reads) = update(&ctx, streams, mix, w, out, &reads, eps, false);
    let wr = ctx.reshape_2d(w, 1, 3);
    let theirs = ctx.add(
        ctx.mul_mat(mix, streams),
        ctx.mul_mat(wr, ctx.reshape_2d(out, 1, e * n)),
    );
    let read = |rw| ctx.reshape_2d(ctx.mul_mat(rw, theirs), e, n);
    let their_reads = [ctx.mul(ctx.rms_norm(read(rw[0]), eps), norm), read(rw[1])];
    let mut g = ctx.new_graph(64);
    for t in [
        ours,
        theirs,
        our_reads[0],
        our_reads[1],
        their_reads[0],
        their_reads[1],
    ] {
        g.expand(t);
    }
    ctx.alloc_graph(&g, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    b.compute(&g).unwrap();
    let close = |a: Vec<f32>, b: Vec<f32>, what: &str| {
        assert_eq!(a.len(), b.len(), "{what}");
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!(
                (x - y).abs() <= 1e-4 * y.abs().max(1.0),
                "{what} {i}: {x} vs {y}"
            );
        }
    };
    close(ours.to_f32(), theirs.to_f32(), "streams");
    close(
        our_reads[0].to_f32(),
        their_reads[0].to_f32(),
        "normed read",
    );
    close(our_reads[1].to_f32(), their_reads[1].to_f32(), "plain read");
    // A CPU build's graphs never take it.
    if !crate::model::cluster_select::on_cuda() {
        assert!(!takes(e, n));
    }
}

/// Deterministic values in [-1, 1) without short periods (xorshift).
#[cfg(feature = "cuda")]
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

/// The kernel (`quant = true`, as the layers build it) on the GPU against ggml-cuda's nodes:
/// the streams and both reads, and the normed read's Q8_1 blocks against ggml's
/// `quantize_q8_1` of the same values (`q8_group`'s quantize op, its bits). The sub-layer's
/// output comes in strided columns for the op (ggml's reshape takes it contiguous, as the layer
/// makes it). On a V100, where the op is taken and the kernel follows cuBLAS's sum order, the
/// values are ggml's bit for bit (on both sides of `GEMV_READ`) and so are the blocks of
/// ggml's read; so they are on compute capability 8.9 (an L40S, CUDA 13.5) at NemoChonk's width; on
/// other GPUs (where the op is not taken) the values are checked to rounding and any bitwise
/// difference is printed.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_update_is_the_ggml_nodes_with_q8_1() {
    use crate::ggml::{DeviceKind, device_by_kind};
    use crate::model::core::q8_group;
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let cc = crate::model::dense_mv::compute_capability();
    let v100 = cc == Some(70);
    let eps = 1e-5f32;
    let mut mismatches = Vec::new();
    for (e, n, pad) in [
        (2048i64, 1i64, 0i64),
        (2048, 2, 64),
        (2048, 3, 0),
        (2048, 4, 32),
        (2048, 8, 0),
        (2048, 16, 96),
        (2048, 5, 0),
        (3072, 2, 0),
        (3072, 3, 32),
        (4096, 2, 0),
        (4096, 3, 0),
        (1024, 8, 0),
        (1024, 9, 0),
        (64, 5, 32),
        (64, 16, 0),
        (3072, 1, 0),
        (3072, 4, 0),
        (3072, 16, 32),
        (3072, 48, 0),
        (3072, 64, 0),
    ] {
        let ctx = Context::new(64, 128);
        let streams = ctx.new_tensor(types::F32, &[3, e * n]).as_input();
        let mix = ctx.new_tensor(types::F32, &[3, 3]).as_input();
        let w = ctx.new_tensor(types::F32, &[3]).as_input();
        let wide = ctx.new_tensor(types::F32, &[e + pad, n]).as_input();
        let rw = [
            ctx.new_tensor(types::F32, &[3]).as_input(),
            ctx.new_tensor(types::F32, &[3]).as_input(),
        ];
        let norm = ctx.new_tensor(types::F32, &[e]).as_input();
        let out = ctx.view_2d(wide, [e, n], wide.nb()[1], 0);
        let reads = [
            Read {
                w: rw[0],
                norm: Some(norm),
            },
            Read {
                w: rw[1],
                norm: None,
            },
        ];
        let (ours, our_reads) = update(&ctx, streams, mix, w, out, &reads, eps, true);
        let our_q8 = q8_group::quantized(&ctx, our_reads[0]).as_output();
        // ggml's quantize of the op's own read (a copy, so it is a node of its own).
        let q8_of_ours = q8_group::quantized(&ctx, ctx.cont(our_reads[0])).as_output();
        let wr = ctx.reshape_2d(w, 1, 3);
        let theirs = ctx.add(
            ctx.mul_mat(mix, streams),
            ctx.mul_mat(wr, ctx.reshape_2d(ctx.cont(out), 1, e * n)),
        );
        let read = |rw| ctx.reshape_2d(ctx.mul_mat(rw, theirs), e, n);
        let their_reads = [ctx.mul(ctx.rms_norm(read(rw[0]), eps), norm), read(rw[1])];
        let their_q8 = q8_group::quantized(&ctx, their_reads[0]).as_output();
        let outs = [
            ctx.cont(ours),
            theirs,
            ctx.cont(our_reads[0]),
            ctx.cont(our_reads[1]),
            their_reads[0],
            their_reads[1],
        ]
        .map(|t| t.as_output());
        let mut g = ctx.new_graph(128);
        for t in outs.iter().chain([&our_q8, &q8_of_ours, &their_q8]) {
            g.expand(*t);
        }
        ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
            .unwrap();
        streams.set_f32(&noise((3 * e * n) as usize, 7));
        mix.set_f32(&noise(9, 8).iter().map(|v| v + 0.3).collect::<Vec<_>>());
        w.set_f32(&[0.5, -1.25, 2.0]);
        wide.set_f32(
            &noise(((e + pad) * n) as usize, 9)
                .iter()
                .map(|v| v * 3.0)
                .collect::<Vec<_>>(),
        );
        rw[0].set_f32(&[0.7, 0.2, -0.4]);
        rw[1].set_f32(&[-0.3, 1.1, 0.6]);
        norm.set_f32(
            &noise(e as usize, 10)
                .iter()
                .map(|v| 1.0 + v / 4.0)
                .collect::<Vec<_>>(),
        );
        gpu.compute(&g).unwrap();
        let what = format!("{e} x {n} (pad {pad})");
        // The blocks are what quantize_q8_1 writes for the op's read, on any GPU.
        assert_eq!(
            our_q8.bytes(),
            q8_of_ours.bytes(),
            "{what}: Q8_1 blocks of the op's read"
        );
        let pairs = [
            ("streams", outs[0], outs[1]),
            ("normed read", outs[2], outs[4]),
            ("plain read", outs[3], outs[5]),
        ];
        for (name, a, b) in pairs {
            let (a, b) = (a.to_f32(), b.to_f32());
            assert_eq!(a.len(), b.len(), "{what}: {name}");
            let bad = a
                .iter()
                .zip(&b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            if bad > 0 {
                mismatches.push(format!("{what}: {name}: {bad} of {} differ", a.len()));
            }
            // Off a V100 ggml-cuda's F32 matmuls may run in TF32 (the GB10's cuBLAS does).
            let tol = if v100 { 1e-4 } else { 4e-3 };
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert!(
                    (x - y).abs() <= tol * y.abs().max(1.0),
                    "{what}: {name} {i}: {x} vs {y}"
                );
            }
        }
        if our_q8.bytes() != their_q8.bytes() {
            mismatches.push(format!("{what}: Q8_1 blocks differ from ggml's read's"));
        }
    }
    for m in &mismatches {
        eprintln!("nc_hc vs ggml-cuda: {m}");
    }
    if v100 {
        // 17 and more tokens are not taken there.
        mismatches.retain(|m| !m.starts_with("3072 x 48") && !m.starts_with("3072 x 64"));
        assert!(mismatches.is_empty(), "on a V100 the op is ggml's bits");
    }
    if cc == Some(89) {
        mismatches.retain(|m| m.starts_with("3072"));
        assert!(
            mismatches.is_empty(),
            "on 8.9 the op is ggml's bits at NemoChonk's width"
        );
    }
}

/// [`check_cublas`]'s comparison finds no differing value where the op is taken.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_check_finds_cublas_bits() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let cc = crate::model::dense_mv::compute_capability();
    if !matches!(cc, Some(70 | 89)) {
        println!("skipped: the op is not taken on {cc:?}");
        return;
    }
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .expect("no GPU device")
        .init()
        .unwrap();
    for n in [1, 2, 3, 4, 8, 16] {
        assert_eq!(differing(&mut gpu, 3072, n, 1e-5).unwrap(), 0, "{n} tokens");
    }
}

#[test]
fn each_gpu_has_its_own_order() {
    let o = |read, mix_tf32| Order { read, mix_tf32 };
    assert_eq!(Order::of(Some(70), 8192), o(0, false));
    assert_eq!(Order::of(Some(70), 9216), o(1, false));
    // One token of NemoChonk's 3072 values, then two.
    assert_eq!(Order::of(Some(89), 3072), o(2, true));
    assert_eq!(Order::of(Some(89), 6144), o(3, true));
    assert_eq!(Order::of(Some(89), 2048), o(2, false));
}

/// Ranks and replicas check their GPUs beside each other: one failure keeps the op off, before
/// or after another GPU's success.
#[test]
fn one_failed_check_keeps_the_op_off() {
    let none = Checks::new();
    assert!(!none.all_passed());
    none.add(true);
    none.add(true);
    assert!(none.all_passed());
    for order in [[true, false], [false, true]] {
        let checks = Checks::new();
        order.iter().for_each(|&passed| checks.add(passed));
        assert!(!checks.all_passed());
    }
}
