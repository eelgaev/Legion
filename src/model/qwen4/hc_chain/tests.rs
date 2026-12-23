//! The mixer chain's ops against ggml's: on the CPU (the references, within libm's `expf` and
//! summation order) and, ignored (needs a GPU), bit for bit against ggml-cuda's ops.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};
use crate::model::core::mmq_preq::tests::noise;

#[test]
fn chain_defaults_on() {
    assert!(on());
}

/// Which op a case builds.
#[derive(Clone, Copy, Debug)]
enum Op {
    LoAct,
    Combine,
    RmsMul,
    /// [`combine_rms`]'s normed streams (ggml's: the combine, then the norm of its result).
    CombineRms,
    /// [`combine_rms`]'s new streams.
    CombineRmsStreams,
}

/// Every op [`case`] builds.
const OPS: [Op; 5] = [
    Op::LoAct,
    Op::Combine,
    Op::RmsMul,
    Op::CombineRms,
    Op::CombineRmsStreams,
];

/// `op` as this module's node (`ours`) or ggml's ops on `backend`, `e` columns, 4 streams, `n`
/// tokens (for [`Op::LoAct`] `e · n` values): the result's bytes. The streams of
/// [`Op::RmsMul`] are a strided view (every other token of a wider tensor), as a mixer may get.
fn case(backend: &mut Backend, op: Op, ours: bool, e: i64, n: i64) -> Vec<u8> {
    let hc = 4i64;
    let ctx = Context::new(32, 32);
    let a = ctx.new_tensor(types::F32, &[e, hc, 2 * n]).as_input();
    let b = ctx.new_tensor(types::F32, &[e, n]).as_input();
    let c = ctx.new_tensor(types::F32, &[hc, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[e * hc]).as_input();
    let y = match op {
        Op::LoAct => {
            // A plain node to act on, as the down matmul's result is.
            let lo = ctx.cont(b);
            if ours {
                ctx.external_inplace(&HC_LO_ACT, lo, &[], &[0.25f32.to_bits() as i32])
            } else {
                ctx.silu(ctx.scale(lo, 0.25))
            }
        }
        Op::Combine => {
            let res = ctx.view_3d(a, [e, hc, n], [e as usize * 4, (e * hc) as usize * 4], 0);
            let inj = ctx.cont(c);
            if ours {
                combine(&ctx, b, res, inj)
            } else {
                let w = ctx.scale(ctx.sigmoid(ctx.scale(inj, 1.0 / hc as f32)), 2.0);
                ctx.hc_post(b, res, w)
            }
        }
        Op::RmsMul => {
            // Every other token: a token stride of two tokens' streams.
            let x = ctx.view_3d(
                a,
                [e, hc, n],
                [e as usize * 4, 2 * (e * hc) as usize * 4],
                0,
            );
            if ours {
                rms_mul(&ctx, x, g, 1e-6)
            } else {
                ctx.mul(ctx.rms_norm(x, 1e-6), ctx.reshape_2d(g, e, hc))
            }
        }
        Op::CombineRms | Op::CombineRmsStreams => {
            let res = ctx.view_3d(a, [e, hc, n], [e as usize * 4, (e * hc) as usize * 4], 0);
            let inj = ctx.cont(c);
            let (streams, xn) = if ours {
                combine_rms(&ctx, b, res, inj, g, 1e-6)
            } else {
                let w = ctx.scale(ctx.sigmoid(ctx.scale(inj, 1.0 / hc as f32)), 2.0);
                let s = ctx.hc_post(b, res, w);
                (s, ctx.mul(ctx.rms_norm(s, 1e-6), ctx.reshape_2d(g, e, hc)))
            };
            if matches!(op, Op::CombineRms) {
                xn
            } else {
                streams
            }
        }
    };
    let out = ctx.cont(y).as_output();
    let mut graph = ctx.new_graph(64);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // Only the inputs `op` reads are in the graph and get memory.
    let (uses_a, uses_b, uses_c, uses_g) = match op {
        Op::LoAct => (false, true, false, false),
        Op::Combine => (true, true, true, false),
        Op::RmsMul => (true, false, false, true),
        Op::CombineRms => (true, true, true, true),
        // ggml's streams come before the norm, the only reader of gamma.
        Op::CombineRmsStreams => (true, true, true, ours),
    };
    if uses_a {
        a.set_f32(&noise((e * hc * 2 * n) as usize, 71));
    }
    if uses_b {
        b.set_f32(
            &noise((e * n) as usize, 72)
                .iter()
                .map(|v| 8.0 * v)
                .collect::<Vec<_>>(),
        );
    }
    if uses_c {
        c.set_f32(
            &noise((hc * n) as usize, 73)
                .iter()
                .map(|v| 4.0 * v)
                .collect::<Vec<_>>(),
        );
    }
    if uses_g {
        g.set_f32(&noise((e * hc) as usize, 74));
    }
    backend.compute(&graph).unwrap();
    out.bytes()
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn cpu_ops_are_ggml_ops() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for op in OPS {
        for (e, n) in [(256, 1), (2560, 3), (96, 9)] {
            let (a, b) = (
                floats(&case(&mut cpu, op, true, e, n)),
                floats(&case(&mut cpu, op, false, e, n)),
            );
            assert_eq!(a.len(), b.len());
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-5 * (1.0 + b.abs()),
                    "{op:?} {e}x{n}, value {i}: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn fits_checks() {
    let ctx = Context::new(16, 16);
    let x = ctx.new_tensor(types::F32, &[2560, 4, 3]);
    let g = ctx.new_tensor(types::F32, &[2560 * 4]);
    let short = ctx.new_tensor(types::F32, &[2560]);
    // Never off a GPU.
    assert!(!rms_mul_fits(x, g, false));
    assert!(!rms_mul_fits(x, short, true));
    let out = ctx.new_tensor(types::F32, &[2560, 3]);
    let inj = ctx.new_tensor(types::F32, &[4, 3]);
    // A leaf inject (not a node ggml would take over in place) is not taken.
    assert!(!combine_fits(out, x, inj, true));
    assert!(!plain_node(inj));
    assert!(plain_node(ctx.cont(inj)));
}

/// Merged down + inject parts (#1228) go to the chain only where its ops read their strided
/// rows: with `--hc-chain-ggml` (chain off) or off a GPU, only one-token steps, whose parts are
/// contiguous.
#[test]
fn merged_parts_only_where_the_chain_reads_strides() {
    for n in [2, 3, 8] {
        assert!(!takes_merged_with(false, true, n), "chain off, {n} tokens");
        assert!(!takes_merged_with(true, false, n), "off a GPU, {n} tokens");
        assert!(!takes_merged_with(false, false, n));
        assert_eq!(takes_merged_with(true, true, n), cfg!(feature = "cuda"));
    }
    for (on, gpu) in [(false, false), (false, true), (true, false), (true, true)] {
        assert!(takes_merged_with(on, gpu, 1));
    }
}

/// ggml's chain on a strided part of a matmul's rows (a merged down + inject's down part)
/// gives each token's own rows: `lo_act` off the GPU equals it on the part made contiguous.
#[test]
fn lo_act_fallback_reads_each_tokens_rows() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(2);
    let (k, rows, part, n) = (64i64, 40i64, 32i64, 3i64);
    let run = |strided: bool, cpu: &mut Backend| {
        let ctx = Context::new(32, 32);
        let w = ctx.new_tensor(types::F32, &[k, rows]).as_input();
        let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
        let r = ctx.mul_mat(w, x);
        let lo = ctx.view_2d(r, [part, n], r.nb()[1], 0);
        let lo = if strided { lo } else { ctx.cont(lo) };
        assert_eq!(lo.is_contiguous(), !strided);
        let out = ctx.cont(lo_act(&ctx, lo, 0.25, false)).as_output();
        let mut graph = ctx.new_graph(64);
        graph.expand(out);
        ctx.alloc_graph(&graph, ComputeAllocator::new(cpu.buffer_type()))
            .unwrap();
        w.set_f32(&noise((k * rows) as usize, 3));
        x.set_f32(&noise((k * n) as usize, 4));
        cpu.compute(&graph).unwrap();
        floats(&out.bytes())
    };
    let (a, b) = (run(true, &mut cpu), run(false, &mut cpu));
    assert_eq!(a.len(), (part * n) as usize);
    assert_eq!(a, b);
}

/// On a GPU each op gives ggml-cuda's bits at qwen4exp's shape (2560 columns, 4 streams) and
/// the step sizes the chain runs (1-8 tokens) and a prompt's.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_ops_are_ggml_ops_bit_for_bit() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for op in OPS {
        for (e, n) in [
            (2560, 1),
            (2560, 3),
            (2560, 8),
            (2560, 300),
            (320, 2048),
            (96, 5),
        ] {
            let ours = case(&mut gpu, op, true, e, n);
            let ggml = case(&mut gpu, op, false, e, n);
            let diff = ours
                .chunks(4)
                .zip(ggml.chunks(4))
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(diff, 0, "{op:?} {e}x{n}: {diff} values moved");
        }
    }
}

/// The mixer's down matmul with the gate activation in its epilogue
/// ([`crate::model::dense_mv::mul_mat_act`], #1375) and the two ops it replaces (`ours` false:
/// the matmul, then [`lo_act_op`]), BF16 `[k, m]` weights and `n` tokens: the result's bytes.
fn down_act_case(backend: &mut Backend, ours: bool, k: i64, m: i64, n: i64) -> Vec<u8> {
    use crate::model::dense_mv;
    let ctx = Context::new(32, 32);
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let w = ctx.new_tensor(types::BF16, &[k, m]).as_input();
    let y = if ours {
        dense_mv::mul_mat_act(&ctx, w, x, 0.25)
    } else {
        lo_act_op(&ctx, dense_mv::mul_mat(&ctx, &[w], x)[0], 0.25)
    };
    let out = ctx.cont(y).as_output();
    let mut graph = ctx.new_graph(32);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    x.set_f32(
        &noise((k * n) as usize, 81)
            .iter()
            .map(|v| 4.0 * v)
            .collect::<Vec<_>>(),
    );
    let bf16: Vec<u8> = noise((k * m) as usize, 82)
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_ne_bytes())
        .collect();
    w.set_bytes(&bf16);
    backend.compute(&graph).unwrap();
    out.bytes()
}

#[test]
fn cpu_down_act_is_down_then_act() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for (k, m, n) in [(256, 64, 2), (512, 32, 9)] {
        let (a, b) = (
            down_act_case(&mut cpu, true, k, m, n),
            down_act_case(&mut cpu, false, k, m, n),
        );
        assert_eq!(a, b, "{k}x{m}, {n} tokens");
    }
}

/// On a GPU where the dense op runs, the down matmul with the activation in its epilogue gives
/// the bits of the matmul then the activation kernel, at Qwen4-35B-A3B's mixer shape (8,192 x
/// 256) and qwen4exp's (10,240 x 320), 2-16 tokens.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_down_act_is_down_then_act_bit_for_bit() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    if !crate::model::dense_mv::device_supported() {
        eprintln!("skipped: dense_mv: not supported on this GPU");
        return;
    }
    for (k, m) in [(8192, 256), (10240, 320)] {
        for n in 2..=16 {
            let ours = down_act_case(&mut gpu, true, k, m, n);
            let two = down_act_case(&mut gpu, false, k, m, n);
            let diff = ours
                .chunks(4)
                .zip(two.chunks(4))
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(diff, 0, "{k}x{m}, {n} tokens: {diff} values moved");
        }
    }
}

#[test]
fn mmvf_threads_is_ggmls_choice() {
    // Qwen4-35B-A3B's and qwen4exp's mixer widths (4 x 2,048 and 4 x 2,560) take 256 threads.
    assert_eq!(mmvf_threads(8192), 256);
    assert_eq!(mmvf_threads(10240), 256);
    assert_eq!(mmvf_threads(64), 32);
    // 448 values: 224 threads run one pair each, 256 too, so the first (224) stays.
    assert_eq!(mmvf_threads(448), 224);
}

#[test]
fn inject_mv_is_opt_in() {
    let ctx = Context::new(16, 16);
    let w = ctx.new_tensor(types::F32, &[8192, 4]);
    let xn = ctx.new_tensor(types::F32, &[8192, 4]);
    assert!(!INJECT_MV.load(Ordering::Relaxed));
    assert!(!inject_mv_fits(w, xn, true));
}

/// The inject op (`ours`) or ggml's `mul_mat` of F32 `[k, 4]` weights and `n` tokens: the
/// result's bytes.
fn inject_case(backend: &mut Backend, ours: bool, k: i64, n: i64) -> Vec<u8> {
    let ctx = Context::new(32, 32);
    let w = ctx.new_tensor(types::F32, &[k, 4]).as_input();
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let y = if ours {
        inject_mv(&ctx, w, x)
    } else {
        ctx.mul_mat(w, x)
    };
    let out = ctx.cont(y).as_output();
    let mut graph = ctx.new_graph(32);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    w.set_f32(&noise((k * 4) as usize, 91));
    x.set_f32(&noise((k * n) as usize, 92));
    backend.compute(&graph).unwrap();
    out.bytes()
}

#[test]
fn cpu_inject_mv_is_the_matmul() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for n in [2, 5, 8] {
        let a = floats(&inject_case(&mut cpu, true, 8192, n));
        let b = floats(&inject_case(&mut cpu, false, 8192, n));
        for (i, (a, b)) in a.iter().zip(&b).enumerate() {
            assert!(
                (a - b).abs() <= 1e-3 * (1.0 + b.abs()),
                "{n} tokens, value {i}: {a} vs {b}"
            );
        }
    }
}

/// On a GPU the inject op gives ggml-cuda's bits where ggml-cuda runs `mul_mat_vec_f` (1-3
/// tokens on tensor-core GPUs), and runs at 4-8 tokens (cuBLAS's TF32 there: close, not equal).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_inject_mv_is_ggmls_mmvf() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for k in [8192, 10240] {
        for n in 1..=8 {
            let ours = inject_case(&mut gpu, true, k, n);
            let ggml = inject_case(&mut gpu, false, k, n);
            if n <= 3 {
                assert_eq!(ours, ggml, "k {k}, {n} tokens");
            } else {
                for (a, b) in floats(&ours).iter().zip(&floats(&ggml)) {
                    assert!(
                        (a - b).abs() <= 1e-2 * (1.0 + b.abs()),
                        "k {k}, {n} tokens: {a} vs {b}"
                    );
                }
            }
        }
    }
}

/// [`rms_mul_q8`] on `backend` for `e` columns, 4 streams, `n` tokens: (its xn and Q8_1 blocks,
/// [`rms_mul`]'s xn and [`q8_group::quantized`]'s blocks of a copy of it).
fn q8_case(backend: &mut Backend, e: i64, n: i64) -> [Vec<u8>; 4] {
    let ctx = Context::new(32, 32);
    let x = ctx.new_tensor(types::F32, &[e, 4, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[e * 4]).as_input();
    let xn = rms_mul_q8(&ctx, x, g, 1e-6);
    assert!(q8_group::has_quantized(&ctx, xn));
    let ours_q = q8_group::quantized(&ctx, xn).as_output();
    let ours = ctx.cont(xn).as_output();
    let plain = ctx.cont(ctx.reshape_2d(rms_mul(&ctx, x, g, 1e-6), e * 4, n));
    let theirs_q = q8_group::quantized(&ctx, plain).as_output();
    let theirs = plain.as_output();
    let mut graph = ctx.new_graph(64);
    for t in [ours_q, ours, theirs_q, theirs] {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    x.set_f32(&noise((e * 4 * n) as usize, 75));
    g.set_f32(&noise((e * 4) as usize, 76));
    backend.compute(&graph).unwrap();
    [
        ours.bytes(),
        ours_q.bytes(),
        theirs.bytes(),
        theirs_q.bytes(),
    ]
}

/// The norm's own Q8_1 blocks are the quantize op's of its output, its F32 values unchanged.
#[test]
fn rms_mul_q8_writes_the_quantize_ops_blocks_cpu() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for (e, n) in [(2048, 1), (256, 3)] {
        let [xn, q, xn2, q2] = q8_case(&mut cpu, e, n);
        assert_eq!(xn, xn2, "{e}x{n}: xn");
        assert_eq!(q, q2, "{e}x{n}: Q8_1 blocks");
    }
}

/// The same on a GPU, bit for bit, at Qwen4-35B-A3B's width and 1-8 tokens.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_rms_mul_q8_writes_the_quantize_ops_blocks() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for (e, n) in [(2048, 1), (2048, 4), (2048, 8), (256, 3)] {
        let [xn, q, xn2, q2] = q8_case(&mut gpu, e, n);
        assert_eq!(xn, xn2, "{e}x{n}: xn");
        assert_eq!(q, q2, "{e}x{n}: Q8_1 blocks");
    }
}

/// [`combine_rms_q8`] on `backend` for `e` columns, 4 streams, `n` tokens: (its streams, xn and
/// Q8_1 blocks, [`combine_rms`]'s streams and xn and [`q8_group::quantized`]'s blocks of a copy
/// of that xn).
fn combine_q8_case(backend: &mut Backend, e: i64, n: i64) -> [Vec<u8>; 6] {
    let hc = 4i64;
    let ctx = Context::new(32, 32);
    let res = ctx.new_tensor(types::F32, &[e, hc, n]).as_input();
    let out = ctx.new_tensor(types::F32, &[e, n]).as_input();
    let inj_in = ctx.new_tensor(types::F32, &[hc, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[e * hc]).as_input();
    let inj = ctx.cont(inj_in);
    let (s, xn) = combine_rms_q8(&ctx, out, res, inj, g, 1e-6, &[]);
    assert!(q8_group::has_quantized(&ctx, xn));
    let ours_q = q8_group::quantized(&ctx, xn).as_output();
    let ours_s = ctx.cont(s).as_output();
    let ours = ctx.cont(xn).as_output();
    let (s2, xn2) = combine_rms(&ctx, out, res, inj, g, 1e-6);
    let theirs_s = ctx.cont(s2).as_output();
    let plain = ctx.cont(ctx.reshape_2d(ctx.cont(xn2), e * hc, n));
    let theirs_q = q8_group::quantized(&ctx, plain).as_output();
    let theirs = plain.as_output();
    let mut graph = ctx.new_graph(64);
    for t in [ours_q, ours_s, ours, theirs_s, theirs_q, theirs] {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    res.set_f32(&noise((e * hc * n) as usize, 81));
    out.set_f32(
        &noise((e * n) as usize, 82)
            .iter()
            .map(|v| 8.0 * v)
            .collect::<Vec<_>>(),
    );
    inj_in.set_f32(
        &noise((hc * n) as usize, 83)
            .iter()
            .map(|v| 4.0 * v)
            .collect::<Vec<_>>(),
    );
    g.set_f32(&noise((e * hc) as usize, 84));
    backend.compute(&graph).unwrap();
    [
        ours_s.bytes(),
        ours.bytes(),
        ours_q.bytes(),
        theirs_s.bytes(),
        theirs.bytes(),
        theirs_q.bytes(),
    ]
}

/// The combine-and-norm's own Q8_1 blocks are the quantize op's of its xn; its streams and xn
/// stay [`combine_rms`]'s.
#[test]
fn combine_rms_q8_writes_the_quantize_ops_blocks_cpu() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for (e, n) in [(2048, 1), (256, 3)] {
        let [s, xn, q, s2, xn2, q2] = combine_q8_case(&mut cpu, e, n);
        assert_eq!(s, s2, "{e}x{n}: streams");
        assert_eq!(xn, xn2, "{e}x{n}: xn");
        assert_eq!(q, q2, "{e}x{n}: Q8_1 blocks");
    }
}

/// The same on a GPU, bit for bit, at Qwen4-35B-A3B's width and 1-8 tokens.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_combine_rms_q8_writes_the_quantize_ops_blocks() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for (e, n) in [(2048, 1), (2048, 3), (2048, 8), (256, 3)] {
        let [s, xn, q, s2, xn2, q2] = combine_q8_case(&mut gpu, e, n);
        assert_eq!(s, s2, "{e}x{n}: streams");
        assert_eq!(xn, xn2, "{e}x{n}: xn");
        assert_eq!(q, q2, "{e}x{n}: Q8_1 blocks");
    }
}

/// [`rms_mul_mmq`] on `backend` for `e` columns, 4 streams, `n` tokens: (its xn and MMQ blocks,
/// [`rms_mul`]'s xn and [`shared_q8::blocks`] of a copy of it), the blocks without the padding.
/// The first 64 values of gamma are zero, so a group of zeros (amax 0) is in every token.
fn mmq_case(backend: &mut Backend, e: i64, n: i64) -> [Vec<u8>; 4] {
    use crate::model::core::shared_q8;
    let ctx = Context::new(32, 32);
    let x = ctx.new_tensor(types::F32, &[e, 4, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[e * 4]).as_input();
    let (xn, xq) = rms_mul_mmq(&ctx, x, g, 1e-6);
    let ours_q = ctx.cont(xq).as_output();
    let ours = ctx.cont(xn).as_output();
    let plain = ctx.cont(ctx.reshape_2d(rms_mul(&ctx, x, g, 1e-6), e * 4, n));
    let theirs_q = shared_q8::blocks(&ctx, plain).as_output();
    let theirs = plain.as_output();
    let mut graph = ctx.new_graph(64);
    for t in [ours_q, ours, theirs_q, theirs] {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    x.set_f32(&noise((e * 4 * n) as usize, 77));
    let mut gamma = noise((e * 4) as usize, 78);
    gamma[..64].fill(0.0);
    g.set_f32(&gamma);
    backend.compute(&graph).unwrap();
    let data = (e * 4 / mmq_preq::BLOCK * n) as usize * mmq_preq::BLOCK_BYTES;
    [
        ours.bytes(),
        ours_q.bytes()[..data].to_vec(),
        theirs.bytes(),
        theirs_q.bytes()[..data].to_vec(),
    ]
}

/// The norm's own MMQ blocks are the shared quantize op's of its output (the CPU reference of
/// ggml's `quantize_mmq_q8_1`), its F32 values unchanged.
#[test]
fn rms_mul_mmq_writes_the_shared_quantize_blocks_cpu() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for (e, n) in [(2048, 3), (128, 5)] {
        let [xn, q, xn2, q2] = mmq_case(&mut cpu, e, n);
        assert_eq!(xn, xn2, "{e}x{n}: xn");
        assert_eq!(q, q2, "{e}x{n}: MMQ blocks");
    }
}

/// The same on a GPU against ggml-cuda's own `quantize_mmq_q8_1`, bit for bit, at
/// Qwen4-35B-A3B's width and prompt-step sizes.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_rms_mul_mmq_writes_ggmls_mmq_blocks() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for (e, n) in [(2048, 256), (2048, 1000), (128, 5)] {
        let [xn, q, xn2, q2] = mmq_case(&mut gpu, e, n);
        assert_eq!(xn, xn2, "{e}x{n}: xn");
        assert_eq!(q, q2, "{e}x{n}: MMQ blocks");
    }
}

#[test]
fn rms_mul_mmq_needs_rows_of_512() {
    let ctx = Context::new(16, 16);
    let g = ctx.new_tensor(types::F32, &[2048 * 4]);
    let x = ctx.new_tensor(types::F32, &[2048, 4, 300]);
    assert!(!rms_mul_mmq_fits(x, g, false));
    assert_eq!(rms_mul_mmq_fits(x, g, true), cfg!(feature = "cuda"));
    let (g2, x2) = (
        ctx.new_tensor(types::F32, &[96 * 4]),
        ctx.new_tensor(types::F32, &[96, 4, 300]),
    );
    assert!(!rms_mul_mmq_fits(x2, g2, true));
}

/// [`rms_mul_mmq_scales`] and [`rms_mul_mmq`] on `backend` for `e` columns, 4 streams, `n`
/// tokens: (the scales op's blocks, `xn` rebuilt from its scales as the up-mix rebuilds it,
/// [`rms_mul_mmq`]'s blocks and `xn`), the blocks without the padding. The first 64 values of
/// gamma are zero, as in [`mmq_case`].
fn mmq_scales_case(backend: &mut Backend, e: i64, n: i64) -> [Vec<u8>; 4] {
    let ctx = Context::new(32, 32);
    let x = ctx.new_tensor(types::F32, &[e, 4, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[e * 4]).as_input();
    let (blocks, scales) = rms_mul_mmq_scales(&ctx, x, g, 1e-6);
    let (blocks, scales) = (blocks.as_output(), scales.as_output());
    let (xn, xq) = rms_mul_mmq(&ctx, x, g, 1e-6);
    let theirs_q = ctx.cont(xq).as_output();
    let theirs = ctx.cont(xn).as_output();
    let mut graph = ctx.new_graph(64);
    for t in [blocks, theirs_q, theirs] {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let xs = noise((e * 4 * n) as usize, 77);
    let mut gamma = noise((e * 4) as usize, 78);
    gamma[..64].fill(0.0);
    x.set_f32(&xs);
    g.set_f32(&gamma);
    backend.compute(&graph).unwrap();
    let sc = floats(&scales.bytes());
    let e = e as usize;
    let rebuilt: Vec<u8> = (0..xs.len())
        .flat_map(|j| {
            let (i, r) = (j % (4 * e), j / e);
            ((xs[j] * sc[r]) * gamma[i]).to_ne_bytes()
        })
        .collect();
    let data = (e as i64 * 4 / mmq_preq::BLOCK * n) as usize * mmq_preq::BLOCK_BYTES;
    [
        blocks.bytes()[..data].to_vec(),
        rebuilt,
        theirs_q.bytes()[..data].to_vec(),
        theirs.bytes(),
    ]
}

/// The norm writing scales in place of `xn` writes [`rms_mul_mmq`]'s blocks, and `xn` rebuilt
/// from its scales as `(x · scale) · gamma` is [`rms_mul_mmq`]'s `xn` bit for bit (#1375).
#[test]
fn rms_mul_mmq_scales_rebuild_xn_cpu() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for (e, n) in [(2048, 3), (128, 5)] {
        let [q, xn, q2, xn2] = mmq_scales_case(&mut cpu, e, n);
        assert_eq!(q, q2, "{e}x{n}: MMQ blocks");
        assert_eq!(xn, xn2, "{e}x{n}: rebuilt xn");
    }
}

/// The same on a GPU, at Qwen4-35B-A3B's width and prompt-step sizes.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_rms_mul_mmq_scales_rebuild_xn() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for (e, n) in [(2048, 256), (2048, 1000), (128, 5)] {
        let [q, xn, q2, xn2] = mmq_scales_case(&mut gpu, e, n);
        assert_eq!(q, q2, "{e}x{n}: MMQ blocks");
        assert_eq!(xn, xn2, "{e}x{n}: rebuilt xn");
    }
}

/// The mixer of a Q8_0 prompt step from the same inputs on `backend` (`on_gpu`: the GPU
/// kernels): with `rebuilt`, [`rms_mul_mmq_scales`] (blocks and scales, no `xn`), the down and
/// inject matmuls on its blocks and [`super::super::hc_up_mix::up_mix_rebuilt`]; else
/// [`rms_mul_mmq`] writing `xn`, the same matmuls and [`super::super::hc_up_mix::up_mix`] on
/// `xn`. Only the inject's and the mix's results are outputs, so ggml's allocator frees and
/// reuses the blocks, scales and `xn` as in a real graph (#1375). `e` columns, 4 streams, rank
/// `rank`, `n` tokens: the bytes of the inject and the mixed values.
fn mmq_scales_chain_case(
    backend: &mut Backend,
    on_gpu: bool,
    rebuilt: bool,
    e: i64,
    rank: i64,
    n: i64,
) -> [Vec<u8>; 2] {
    use super::super::hc_up_mix::{up_mix, up_mix_rebuilt};
    use crate::model::core::mmq_preq::tests::q8_0_matrix;
    let (hc, n_inj) = (4i64, 32i64);
    let k = e * hc;
    let scale = 1.0 / hc as f32;
    let ctx = Context::new(64, 64);
    let x = ctx.new_tensor(types::F32, &[e, hc, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[k]).as_input();
    let down = ctx.new_tensor(types::Q8_0, &[k, rank]).as_input();
    let inject = ctx.new_tensor(types::Q8_0, &[k, n_inj]).as_input();
    let up = ctx.new_tensor(types::Q8_0, &[rank, k]).as_input();
    let (inj, mixed) = if rebuilt {
        let (blocks, scales) = rms_mul_mmq_scales(&ctx, x, g, 1e-6);
        let lo = mmq_preq::mul_mat_cols(&ctx, down, blocks, n);
        let inj = mmq_preq::mul_mat_cols(&ctx, inject, blocks, n);
        let lo = lo_act(&ctx, lo, scale, on_gpu);
        (inj, up_mix_rebuilt(&ctx, up, lo, x, scales, g, hc, scale))
    } else {
        let (xn, blocks) = rms_mul_mmq(&ctx, x, g, 1e-6);
        let lo = mmq_preq::mul_mat(&ctx, down, blocks, xn);
        let inj = mmq_preq::mul_mat(&ctx, inject, blocks, xn);
        let lo = lo_act(&ctx, lo, scale, on_gpu);
        (inj, up_mix(&ctx, up, lo, xn, hc, scale))
    };
    let outs = [inj, mixed].map(|t| ctx.cont(t).as_output());
    let mut graph = ctx.new_graph(64);
    for t in outs {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    x.set_f32(&noise((k * n) as usize, 77));
    let mut gamma = noise(k as usize, 78);
    gamma[..64].fill(0.0);
    g.set_f32(&gamma);
    down.set_bytes(&q8_0_matrix(k as usize, rank as usize, 79));
    inject.set_bytes(&q8_0_matrix(k as usize, n_inj as usize, 80));
    up.set_bytes(&q8_0_matrix(rank as usize, k as usize, 81));
    backend.compute(&graph).unwrap();
    outs.map(|t| t.bytes())
}

/// The chain on the norm's scales (only its final results kept) gives the bytes of the chain on
/// the written `xn` (#1375), on the CPU (the references).
#[test]
fn mmq_scales_chain_is_the_xn_chain_cpu() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(4);
    for n in [3, 9] {
        let ours = mmq_scales_chain_case(&mut cpu, false, true, 128, 64, n);
        let xn = mmq_scales_chain_case(&mut cpu, false, false, 128, 64, n);
        assert!(floats(&ours[1]).iter().any(|v| *v != 0.0), "nothing mixed");
        assert!(ours == xn, "{n} tokens: the scales chain moved");
    }
}

/// The same on a GPU, at Qwen4-35B-A3B's width and prompt-step sizes.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU (compute capability 7.5+)"]
fn cuda_mmq_scales_chain_is_the_xn_chain() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for n in [256, 1000] {
        let ours = mmq_scales_chain_case(&mut gpu, true, true, 2048, 320, n);
        let xn = mmq_scales_chain_case(&mut gpu, true, false, 2048, 320, n);
        for (i, what) in ["inject", "mixed"].iter().enumerate() {
            let diff = floats(&ours[i])
                .iter()
                .zip(floats(&xn[i]))
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(diff, 0, "{n} tokens: {diff} {what} values moved");
        }
    }
}

#[test]
fn rms_mul_mmq_scales_needs_contiguous_streams() {
    let ctx = Context::new(16, 16);
    let g = ctx.new_tensor(types::F32, &[2048 * 4]);
    let x = ctx.new_tensor(types::F32, &[2048, 4, 300]);
    assert_eq!(rms_mul_mmq_scales_fits(x, g, true), cfg!(feature = "cuda"));
    let wide = ctx.new_tensor(types::F32, &[4096, 4, 300]);
    let view = ctx.view_3d(wide, [2048, 4, 300], [4096 * 4, 4096 * 16], 0);
    assert!(!rms_mul_mmq_scales_fits(view, g, true));
}
