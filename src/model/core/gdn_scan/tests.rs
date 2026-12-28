//! `gdn_scan` against ggml's `gated_delta_net`: on the CPU (its reference implementation, to
//! rounding), and on CUDA (ignored tests) bit for bit on compute capability 7.x.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// Deterministic values in [-1, 1).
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

/// Max |a - b| over max |b|.
fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
        / scale
}

/// A case: value heads `h`, q/k heads `n_qk`, tokens `nt`, sequences `ns`.
type Case = (i64, i64, i64, i64);

/// `gdn_scan` and ggml's `gated_delta_net` over the same inputs on `backend`, with q, k and v
/// views of one conv-like row per token as a DeltaNet layer has them: (op, ggml), the tokens'
/// outputs then the final states, and the milliseconds of `reps` more runs of each (0: none).
fn case(
    backend: &mut Backend,
    (h, n_qk, nt, ns): Case,
    reps: usize,
) -> (Vec<f32>, Vec<f32>, f64, f64) {
    let s = HEAD;
    let row = 2 * s * n_qk + s * h;
    let ctx = Context::new(32, 32);
    let conv = ctx.new_tensor(types::F32, &[row, nt, ns]).as_input();
    let g = ctx.new_tensor(types::F32, &[1, h, nt, ns]).as_input();
    let beta = ctx.new_tensor(types::F32, &[1, h, nt, ns]).as_input();
    let state = ctx.new_tensor(types::F32, &[s, s, h, ns]).as_input();
    let es = 4usize;
    let nb = [s as usize * es, row as usize * es, (row * nt) as usize * es];
    let q = ctx.view_4d(conv, [s, n_qk, nt, ns], nb, 0);
    let k = ctx.view_4d(conv, [s, n_qk, nt, ns], nb, (s * n_qk) as usize * es);
    let v = ctx.view_4d(conv, [s, h, nt, ns], nb, (2 * s * n_qk) as usize * es);
    let op = gdn_scan(&ctx, q, k, v, g, beta, state).as_output();
    let reference = ctx.gated_delta_net(q, k, v, g, beta, state, 1).as_output();
    assert_eq!(op.ne(), reference.ne(), "the op keeps ggml's shape");
    let mut op_graph = ctx.new_graph(16);
    op_graph.expand(op);
    let mut ref_graph = ctx.new_graph(16);
    ref_graph.expand(reference);
    let mut graph = ctx.new_graph(32);
    graph.expand(op);
    graph.expand(reference);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    fill([conv, g, beta, state], (h, n_qk, nt, ns));
    backend.compute(&graph).unwrap();
    let mut time = |graph: &crate::ggml::Graph<'_>| {
        if reps == 0 {
            return 0.0;
        }
        backend.compute(graph).unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            backend.compute(graph).unwrap();
        }
        t0.elapsed().as_secs_f64() * 1e3 / reps as f64
    };
    let (op_ms, ref_ms) = (time(&op_graph), time(&ref_graph));
    (op.to_f32(), reference.to_f32(), op_ms, ref_ms)
}

/// Sets a case's inputs (allocated): the conv-like rows (q and k unit rows, as the l2 norms
/// leave them), g < 0 (a decay), beta in (0, 1), and the first states.
fn fill([conv, g, beta, state]: [Tensor<'_>; 4], (h, n_qk, nt, ns): Case) {
    let s = HEAD;
    let row = 2 * s * n_qk + s * h;
    let mut x = noise((row * nt * ns) as usize, 1);
    for tok in x.chunks_mut(row as usize) {
        for head in tok[..(2 * s * n_qk) as usize].chunks_mut(s as usize) {
            let n = head.iter().map(|v| v * v).sum::<f32>().sqrt();
            head.iter_mut().for_each(|v| *v /= n);
        }
    }
    conv.set_f32(&x);
    let gb = (h * nt * ns) as usize;
    g.set_f32(
        &noise(gb, 2)
            .iter()
            .map(|v| 0.5 * (v - 1.0))
            .collect::<Vec<_>>(),
    );
    beta.set_f32(
        &noise(gb, 3)
            .iter()
            .map(|v| 0.5 * (v + 1.0))
            .collect::<Vec<_>>(),
    );
    state.set_f32(
        &noise((s * s * h * ns) as usize, 4)
            .iter()
            .map(|v| 0.1 * v)
            .collect::<Vec<_>>(),
    );
}

/// `gdn_scan` over one sequence's `nt` tokens whole and in two launches split at token `n0`,
/// the second from the first's final states, as a DeltaNet layer's halves run it under tensor
/// parallelism (`Model::delta_net_halves`, #1133): (whole, split), each the tokens' outputs
/// then the final states.
fn halves(backend: &mut Backend, (h, n_qk, nt): (i64, i64, i64), n0: i64) -> (Vec<f32>, Vec<f32>) {
    let s = HEAD;
    let row = 2 * s * n_qk + s * h;
    let ctx = Context::new(64, 64);
    let conv = ctx.new_tensor(types::F32, &[row, nt, 1]).as_input();
    let g = ctx.new_tensor(types::F32, &[1, h, nt, 1]).as_input();
    let beta = ctx.new_tensor(types::F32, &[1, h, nt, 1]).as_input();
    let state = ctx.new_tensor(types::F32, &[s, s, h, 1]).as_input();
    let es = 4usize;
    let nb = [s as usize * es, row as usize * es, (row * nt) as usize * es];
    let q = ctx.view_4d(conv, [s, n_qk, nt, 1], nb, 0);
    let k = ctx.view_4d(conv, [s, n_qk, nt, 1], nb, (s * n_qk) as usize * es);
    let v = ctx.view_4d(conv, [s, h, nt, 1], nb, (2 * s * n_qk) as usize * es);
    let whole = gdn_scan(&ctx, q, k, v, g, beta, state).as_output();
    let scan = |at: i64, len: i64, state| {
        let [q, k, v, g, beta] =
            [q, k, v, g, beta].map(|t| super::super::capture::tokens(&ctx, t, at, len));
        gdn_scan(&ctx, q, k, v, g, beta, state).as_output()
    };
    let state_of = |out, len: i64| {
        ctx.view_4d(
            out,
            [s, s, h, 1],
            [
                s as usize * es,
                (s * s) as usize * es,
                (s * s * h) as usize * es,
            ],
            (s * h * len) as usize * es,
        )
    };
    let a = scan(0, n0, state);
    let b = scan(n0, nt - n0, state_of(a, n0));
    let mut graph = ctx.new_graph(64);
    graph.expand(whole);
    graph.expand(b);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    fill([conv, g, beta, state], (h, n_qk, nt, 1));
    backend.compute(&graph).unwrap();
    // Half 0's tokens, then half 1's tokens and final states.
    let rows = (s * h * n0) as usize;
    let mut split = a.to_f32();
    split.truncate(rows);
    split.extend(b.to_f32());
    (whole.to_f32(), split)
}

/// Splits at odd tokens and inside the kernel's 8-token chunks, a tensor parallel rank's
/// share of Qwen3.8-27B's heads (24 value, 8 q/k).
const HALVES: [((i64, i64, i64), i64); 4] = [
    ((4, 2, 37), 18),
    ((4, 2, 70), 35),
    ((24, 8, 41), 20),
    ((24, 8, 64), 32),
];

/// The halves give every token's output and the final states the whole launch's bits.
fn assert_halves_exact(backend: &mut Backend) {
    for (c, n0) in HALVES {
        let (whole, split) = halves(backend, c, n0);
        assert_eq!(whole.len(), split.len(), "{c:?} at {n0}");
        let differ = whole
            .iter()
            .zip(&split)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(differ, 0, "{c:?} split at {n0}: {differ} values differ");
    }
}

#[test]
fn gdn_scan_halves_are_the_whole_launch() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    assert_halves_exact(&mut backend);
}

/// [`gdn_scan_halves_are_the_whole_launch`] on the GPU (its CUDA kernel), any architecture.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_gdn_scan_halves_are_the_whole_launch() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    assert_halves_exact(&mut gpu);
}

/// Prompt-sized groups: chunk tails (37 tokens), several sequences, ggml's q/k head broadcast.
const CASES: [Case; 4] = [(4, 2, 37, 1), (2, 2, 16, 3), (6, 3, 70, 2), (32, 16, 20, 1)];

#[test]
fn gdn_scan_matches_ggml() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    for c in CASES {
        let (op, reference, _, _) = case(&mut backend, c, 0);
        let r = rel(&op, &reference);
        assert!(r < 1e-5, "{c:?}: {r:e}");
    }
}

#[test]
fn fits_only_a_7x_gpu_prompt_group() {
    let ctx = Context::new(8, 8);
    let s = HEAD;
    let q = ctx.new_tensor(types::F32, &[s, 2, 64, 1]);
    let v = ctx.new_tensor(types::F32, &[s, 4, 64, 1]);
    let g = ctx.new_tensor(types::F32, &[1, 4, 64, 1]);
    let state = ctx.new_tensor(types::F32, &[s, s, 4, 1]);
    let backend = Backend::cpu().unwrap();
    ctx.alloc_tensors(backend.buffer_type()).unwrap();
    // A state in host memory (the CPU graph) keeps ggml's op whatever the GPU.
    assert!(!fits(q, v, g, state, 64, true));
    assert!(!fits(q, v, g, state, 1, true));
    assert!(!fits(q, v, g, state, 64, false));
}

/// On a 7.x GPU, and for the head counts ggml-cuda runs token after token on any, the op is
/// ggml-cuda's kernel bit for bit; elsewhere (ggml may run its chunked kernel there) it agrees to
/// rounding. With the time of each at qwen4exp's shape (48 value
/// heads, 16 q/k heads) and its prompt steps' 2058 and 4096 tokens.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_gdn_scan_is_ggml() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let sm7x = crate::residency::cuda::caps(0).is_some_and(|c| c.cc_major == 7);
    for c in CASES
        .into_iter()
        .chain([(48, 16, 4096, 1), (48, 16, 2058, 1), (32, 16, 1000, 2)])
        .chain([(24, 8, 2048, 1), (24, 24, 1536, 1)])
    {
        let reps = if c.0 == 48 || c.0 == 24 { 10 } else { 0 };
        let (op, reference, op_ms, ref_ms) = case(&mut gpu, c, reps);
        if reps > 0 {
            println!("gdn_scan {c:?}: {op_ms:.3} ms, ggml gated_delta_net {ref_ms:.3} ms");
        }
        if sm7x || super::super::gdn_mma::ggml_per_token(c.1, c.0) {
            let differ = op
                .iter()
                .zip(&reference)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            assert_eq!(
                differ,
                0,
                "{c:?}: {differ} values differ (rel {:e})",
                rel(&op, &reference)
            );
        } else {
            let r = rel(&op, &reference);
            assert!(r < 1e-4, "{c:?}: {r:e}");
        }
    }
}

/// Every shape of the kernel gives ggml-cuda's bits on a 7.x GPU; with the time of each for one GPU's
/// 32 value heads of Qwen4-35B-A3B and for a rank's 16 (`--tp 2`).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_gdn_scan_shapes() {
    use crate::ggml::{DeviceKind, device_by_kind};
    if crate::residency::cuda::caps(0).is_none_or(|c| c.cc_major != 7) {
        println!("skipped: only 7.x GPUs give ggml's bits and take these shapes");
        return;
    }
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .expect("no GPU device")
        .init()
        .unwrap();
    for c in [
        (16, 8, 8192, 1),
        (32, 16, 3072, 1),
        (16, 8, 611, 2),
        (48, 16, 2058, 1),
    ] {
        for shape in 0..=3 {
            SHAPE.set(shape);
            let (op, reference, op_ms, ref_ms) = case(&mut gpu, c, 10);
            println!("gdn_scan {c:?} shape {shape}: {op_ms:.3} ms, ggml {ref_ms:.3} ms");
            let differ = (op.iter().zip(&reference))
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            assert_eq!(differ, 0, "{c:?} shape {shape}");
        }
    }
}

#[test]
fn each_gpu_of_a_mixed_box_answers_for_itself() {
    use crate::hw::per_device::test_cc;
    use Takes::{All, No, PerToken};
    // The V100 (device 2) takes every prompt group, the GB10 (0), the L40S (1) and the RTX 5090
    // (4) the groups ggml-cuda runs token after token; whatever the engine's answer.
    for engine in [No, All, PerToken] {
        let picks: Vec<Takes> = (0..6)
            .map(|d| gpu_for_by(Some(d), engine, test_cc))
            .collect();
        assert_eq!(picks, [PerToken, PerToken, All, No, PerToken, No]);
        // A state that names no device: the engine's answer.
        assert_eq!(gpu_for_by(None, engine, test_cc), engine);
    }
    assert_eq!(gpu_takes(Some((7, 0))), All);
    assert_eq!(gpu_takes(Some((12, 1))), PerToken);
    assert_eq!(gpu_takes(Some((12, 0))), PerToken);
    assert_eq!(gpu_takes(Some((8, 9))), PerToken);
    let others = [Some((8, 0)), Some((8, 6)), Some((9, 0)), Some((10, 0))];
    for cc in others.into_iter().chain([None]) {
        assert_eq!(gpu_takes(cc), No, "{cc:?}");
    }
}

#[test]
fn a_12x_gpu_takes_only_the_groups_ggml_runs_token_after_token() {
    use super::super::gdn_mma::ggml_per_token;
    // Qwen3.8-27B on one GPU: 16 key, 48 value heads (ggml-cuda's chunked kernel on 12.x); a
    // tensor parallel rank's share: 8 and 24 (its per-token kernel).
    assert!(!ggml_per_token(16, 48));
    assert!(ggml_per_token(8, 24));
    assert!(!Takes::PerToken.group(ggml_per_token(16, 48)));
    assert!(Takes::PerToken.group(ggml_per_token(8, 24)));
    assert!(Takes::All.group(false) && Takes::All.group(true));
    assert!(!Takes::No.group(true));
}

/// A DeltaProduct layer's prompt group (NemoChonk: `h` heads of keys and values, `nt` delta-rule
/// steps, `ns` sequences): q, k and v contiguous, the values 64 wide and zero-padded to
/// [`HEAD`], the state's other columns zeros. [`gdn_scan_in_place`] over its 64 columns and ggml's
/// `gated_delta_net`: (op, ggml), each the first 64 outputs of every head and step, then the
/// states; and the milliseconds of `reps` more runs of each (0: none).
fn padded_case(
    backend: &mut Backend,
    (h, nt, ns): (i64, i64, i64),
    reps: usize,
) -> (Vec<f32>, Vec<f32>, f64, f64) {
    let (s, dv) = (HEAD, 64i64);
    let ctx = Context::new(32, 32);
    let t = |ne: &[i64]| ctx.new_tensor(types::F32, ne).as_input().as_output();
    let [q, k, v] = [(); 3].map(|()| t(&[s, h, nt, ns]));
    let (g, beta) = (t(&[1, h, nt, ns]), t(&[1, h, nt, ns]));
    let (state, state_ref) = (t(&[s, s, h, ns]), t(&[s, s, h, ns]));
    let op = gdn_scan_in_place(&ctx, [q, k, v, g, beta, state], dv).as_output();
    let reference = ctx
        .gated_delta_net(q, k, v, g, beta, state_ref, 1)
        .as_output();
    let (mut op_graph, mut ref_graph) = (ctx.new_graph(16), ctx.new_graph(16));
    op_graph.expand(op);
    ref_graph.expand(reference);
    let mut graph = ctx.new_graph(32);
    graph.expand(op);
    graph.expand(reference);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let n = q.elements();
    let unit = |seed| {
        let mut x = noise(n, seed);
        for row in x.chunks_mut(s as usize) {
            let len = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            row.iter_mut().for_each(|v| *v /= len);
        }
        x
    };
    // The rows of 128 with zeros past the first 64.
    let pad = |mut x: Vec<f32>| {
        for row in x.chunks_mut(s as usize) {
            row[dv as usize..].fill(0.0);
        }
        x
    };
    q.set_f32(&unit(1));
    k.set_f32(&unit(2));
    v.set_f32(&pad(noise(n, 3)));
    let gb = g.elements();
    g.set_f32(
        &noise(gb, 4)
            .iter()
            .map(|v| 0.05 * (v - 1.0))
            .collect::<Vec<_>>(),
    );
    beta.set_f32(
        &noise(gb, 5)
            .iter()
            .map(|v| 0.5 * (v + 1.0))
            .collect::<Vec<_>>(),
    );
    let mut st = noise(state.elements(), 6);
    for head in st.chunks_mut((s * s) as usize) {
        head[(dv * s) as usize..].fill(0.0);
    }
    let set = || {
        state.set_f32(&st);
        state_ref.set_f32(&st);
    };
    set();
    backend.compute(&graph).unwrap();
    let rows = (s * h * nt * ns) as usize;
    let first = |x: &[f32]| -> Vec<f32> {
        x[..rows]
            .chunks(s as usize)
            .flat_map(|r| r[..dv as usize].to_vec())
            .collect()
    };
    let r = reference.to_f32();
    let (mut a, mut b) = (first(&op.to_f32()), first(&r));
    a.extend(state.to_f32());
    b.extend(&r[rows..]);
    let mut time = |graph: &crate::ggml::Graph<'_>| {
        if reps == 0 {
            return 0.0;
        }
        backend.compute(graph).unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            backend.compute(graph).unwrap();
        }
        t0.elapsed().as_secs_f64() * 1e3 / reps as f64
    };
    let (op_ms, ref_ms) = (time(&op_graph), time(&ref_graph));
    set();
    (a, b, op_ms, ref_ms)
}

/// The groups of [`padded_case`]: NemoChonk's heads and a `--tp 2` rank's, steps with chunk tails.
const PADDED: [(i64, i64, i64); 4] = [(24, 111, 1), (12, 96, 2), (24, 1536, 1), (12, 1536, 1)];

#[test]
fn gdn_scan_of_padded_values_matches_ggml() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    for c in &PADDED[..2] {
        let (op, reference, _, _) = padded_case(&mut backend, *c, 0);
        let r = rel(&op, &reference);
        assert!(r < 1e-5, "{c:?}: {r:e}");
    }
}

/// Every shape of the kernel over the 64 columns of a DeltaProduct layer's values: ggml-cuda's
/// bits (its per-token kernel runs these head counts on every GPU), with the times.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_gdn_scan_of_padded_values_is_ggml() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for c in PADDED
        .into_iter()
        .chain([(24, 6144, 1), (12, 6144, 1), (24, 192, 4)])
    {
        for shape in 0..=3 {
            SHAPE.set(shape);
            let (op, reference, op_ms, ref_ms) = padded_case(&mut gpu, c, 20);
            SHAPE.set(0);
            let differ = (op.iter().zip(&reference))
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            println!(
                "gdn_scan {c:?} shape {shape}: {op_ms:.3} ms, ggml {ref_ms:.3} ms, {differ} differ"
            );
            assert_eq!(differ, 0, "{c:?} shape {shape}");
        }
    }
}

/// Times only: all 128 columns with the state in the tail, at 24 and 12 heads, every shape, and the
/// chunked kernel (`--gdn-mma`) beside ggml's per-token one.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU; timing"]
fn cuda_gdn_kernels_at_delta_product_heads() {
    use super::super::gdn_mma::{Schedule, force_schedule, gdn_mma, gpu_takes};
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .expect("no GPU device")
        .init()
        .unwrap();
    let chunked = gpu_takes(crate::hw::per_device::cc(0).map(|cc| cc.0));
    for (h, nt) in [(24, 1536), (24, 6144), (12, 1536), (12, 6144), (24, 512)] {
        for shape in 1..=3 {
            SHAPE.set(shape);
            let (_, _, a, b) = case(&mut gpu, (h, h, nt, 1), 20);
            println!("{h} heads, {nt} steps: scan shape {shape} {a:.3} ms, ggml {b:.3} ms");
        }
        SHAPE.set(0);
        // A V100 lacks the chunked kernel's tensor cores.
        if !chunked {
            continue;
        }
        let s = HEAD;
        let ctx = Context::new(16, 16);
        let row = 3 * s * h;
        let conv = ctx.new_tensor(types::F32, &[row, nt, 1]).as_input();
        let g = ctx.new_tensor(types::F32, &[1, h, nt, 1]).as_input();
        let beta = ctx.new_tensor(types::F32, &[1, h, nt, 1]).as_input();
        let state = ctx.new_tensor(types::F32, &[s, s, h, 1]).as_input();
        let nb = [s as usize * 4, row as usize * 4, (row * nt) as usize * 4];
        let part = |i: i64| ctx.view_4d(conv, [s, h, nt, 1], nb, (i * s * h) as usize * 4);
        let out = gdn_mma(&ctx, part(0), part(1), part(2), g, beta, state).as_output();
        let mut graph = ctx.new_graph(16);
        graph.expand(out);
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .unwrap();
        fill([conv, g, beta, state], (h, h, nt, 1));
        for sched in [
            Schedule::Heads,
            Schedule::Staged,
            Schedule::Pair,
            Schedule::Wide,
            Schedule::WideTwo,
            Schedule::SlicesTwo,
            Schedule::Slices,
        ] {
            force_schedule(Some(sched));
            gpu.compute(&graph).unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                gpu.compute(&graph).unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
            force_schedule(None);
            println!("{h} heads, {nt} steps: chunked {sched:?} {ms:.3} ms");
        }
    }
}
