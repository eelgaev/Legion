//! Tests of the repacked Q4_0 MMQ: the shapes it takes, its kernel tables, the CPU reference,
//! and (ignored, on a GPU of compute capability 12.x) its bits against ggml's `mul_mat` on the
//! weight as loaded, ggml's fused gate / up / GeGLU at one column against the repacked
//! matvec, and the time against ggml's MMQ.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};
use crate::model::core::mmq_preq::tests::noise;
use crate::model::q40_mv::repack_ref;
#[cfg(feature = "cuda")]
use crate::model::q40_mv::tests::input;
use crate::model::q40_mv::tests::{GEMMA, MTP, q4_0_matrix};

/// Columns the GPU checks run: every count to 16 from the op's first, then powers of two and
/// the op's last.
#[cfg(feature = "cuda")]
const COLS: [i64; 13] = [9, 10, 11, 12, 13, 14, 15, 16, 32, 64, 128, 256, 511];

#[test]
fn fits_shapes() {
    let ctx = Context::new(16, 16);
    let w = ctx.new_tensor(types::Q4_0, &[512, 256]);
    let x = |k: i64, n: i64| ctx.new_tensor(types::F32, &[k, n]);
    assert!(fits(w, x(512, 9), 48));
    assert!(fits(w, x(512, 511), 48));
    assert!(!fits(w, x(512, 8), 48));
    assert!(!fits(w, x(512, 512), 48));
    assert!(!fits(w, x(512, 9), 0));
    assert!(!fits(w, x(512, 9), MAX_CTAS + 1));
    // Rows not of whole tiles, K not of whole iterations, other types.
    let odd_rows = ctx.new_tensor(types::Q4_0, &[512, 96]);
    assert!(!fits(odd_rows, x(512, 9), 48));
    let odd_k = ctx.new_tensor(types::Q4_0, &[384, 256]);
    assert!(!fits(odd_k, x(384, 9), 48));
    let q8 = ctx.new_tensor(types::Q8_0, &[512, 256]);
    assert!(!fits(q8, x(512, 9), 48));
    // Gemma 4 31B's widest input fits the scratch at 511 columns.
    let down = ctx.new_tensor(types::Q4_0, &[21504, 5376]);
    assert!(fits(down, x(21504, 511), 48));
}

/// The table indices: the split kernels at `J / 8`, a CTA a tile 16 further, the fixups 32
/// further; every plan's width has a kernel (ggml's Q4_0 widths).
#[test]
fn kernel_indices() {
    for (k, rows) in GEMMA.into_iter().chain(MTP) {
        for n in MIN_TOKENS..=MAX_TOKENS {
            let p = plan(rows, k, n, 48);
            assert!(!p.fallback);
            assert!(
                [8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128].contains(&p.j),
                "{k}x{rows} n {n}: width {}",
                p.j
            );
            let kr = kernel(&p);
            assert_eq!(kr, (p.j / 8) as usize + if p.split() { 0 } else { 16 });
            assert!((1..=32).contains(&kr));
            assert_eq!(fixup_kernel(&p), 32 + (p.j / 8) as usize);
            assert!(smem(&p) <= 99 * 1024);
        }
    }
}

/// The op on the CPU (on repacked bytes) against the product of the dequantized weight (as
/// loaded) and the input quantized as ggml's DS4 blocks, in f64.
#[test]
fn cpu_mul_mat_is_the_dequantized_product() {
    let (k, rows) = (512usize, 256usize);
    let wb = q4_0_matrix(k, rows, 5);
    let rp = repack_ref(&wb, k, rows);
    for n in [9usize, 17] {
        let x = noise(k * n, 8 + n as u64);
        let ctx = Context::new(16, 16);
        let w = ctx
            .new_tensor(types::Q4_0, &[k as i64, rows as i64])
            .as_input();
        let xt = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
        let y = mul_mat_repacked(&ctx, w, xt, 48).as_output();
        let mut graph = ctx.new_graph(16);
        graph.expand(y);
        let mut backend = Backend::cpu().unwrap();
        backend.set_threads(4);
        ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
            .unwrap();
        w.set_bytes(&rp);
        xt.set_f32(&x);
        backend.compute(&graph).unwrap();
        let got = y.to_f32();
        assert_eq!(got.len(), rows * n);

        let row_bytes = k / 32 * 18;
        let mut worst = 0f64;
        for j in 0..n {
            let (q, d) = quantize_col(&x[j * k..(j + 1) * k]);
            for r in 0..rows {
                let wr = crate::ggml::dequantize(
                    types::Q4_0,
                    &wb[r * row_bytes..(r + 1) * row_bytes],
                    k,
                );
                let (mut want, mut mag) = (0f64, 0f64);
                for v in 0..k {
                    let t = f64::from(wr[v]) * f64::from(q[v]) * f64::from(d[v / 32]);
                    want += t;
                    mag += t.abs();
                }
                let g = f64::from(got[j * rows + r]);
                worst = worst.max((g - want).abs() / mag.max(1e-30));
            }
        }
        assert!(worst < 1e-5, "{n} columns: rel {worst:e}");
    }
}

/// ggml's SMs where the GPU is a compute capability 12.x one, else `None` (skipped).
#[cfg(feature = "cuda")]
fn gb10() -> Option<(Backend, i64)> {
    let sms = crate::hw::per_device::sms_if_cc12(0) as i64;
    crate::model::q40_mv::tests::gb10().map(|b| (b, sms))
}

/// On a GB10 the op on the repacked weight gives ggml-cuda's MMQ product on the weight as
/// loaded bit for bit, at Gemma 4 31B's and its MTP drafter's shapes and [`COLS`] columns.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_q40_mmq_is_ggml_bit_for_bit() {
    let Some((mut gpu, sms)) = gb10() else { return };
    let (mut checked, mut moved, mut split) = (0, 0, 0);
    for (k, rows) in GEMMA.into_iter().chain(MTP) {
        let wb = q4_0_matrix(k as usize, rows as usize, (k + rows) as u64);
        let rp = repack_ref(&wb, k as usize, rows as usize);
        let ctx = Context::new(128, 128);
        let w = ctx.new_tensor(types::Q4_0, &[k, rows]).as_input();
        let wr = ctx.new_tensor(types::Q4_0, &[k, rows]).as_input();
        let mut graph = ctx.new_graph(128);
        let mut cases = Vec::new();
        for n in COLS {
            let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
            let ggml = ctx.mul_mat(w, x).as_output();
            let ours = mul_mat_repacked(&ctx, wr, x, sms).as_output();
            graph.expand(ggml);
            graph.expand(ours);
            cases.push((n, x, ggml, ours));
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .unwrap();
        w.set_bytes(&wb);
        wr.set_bytes(&rp);
        for &(n, x, _, _) in &cases {
            x.set_f32(&input(k as usize, n as usize, (n * 7 + k) as u64));
        }
        gpu.compute(&graph).unwrap();
        for (n, _, ggml, ours) in cases {
            let p = plan(rows, k, n, sms);
            split += usize::from(p.split());
            let (want, got) = (ggml.bytes(), ours.bytes());
            let diff = got
                .chunks(4)
                .zip(want.chunks(4))
                .filter(|(a, b)| a != b)
                .count();
            if diff > 0 {
                let first = got
                    .chunks(4)
                    .zip(want.chunks(4))
                    .position(|(a, b)| a != b)
                    .unwrap();
                let f =
                    |b: &[u8]| f32::from_le_bytes(b[4 * first..4 * first + 4].try_into().unwrap());
                println!(
                    "{k}x{rows}, {n} columns (J {}, {} CTAs, split {}): {diff} values differ, first \
                     at {first}: {} vs ggml {}",
                    p.j,
                    p.ctas,
                    p.split(),
                    f(&got),
                    f(&want)
                );
            }
            moved += diff;
            checked += 1;
        }
    }
    println!("{checked} cases ({split} with split tiles), {moved} values differ");
    assert_eq!(moved, 0, "the op differs from ggml's MMQ");
}

/// On a GB10 ggml's `geglu_split(gate @ x, up @ x)` at one column (which ggml-cuda fuses into
/// one MMVQ launch) is the repacked matvec's gate and up products through ggml's GeGLU, bit
/// for bit, at Gemma 4 31B's and its MTP drafter's shapes.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_geglu_one_column_is_ggml_fused_bit_for_bit() {
    use crate::model::q40_mv;
    let Some((mut gpu, _)) = gb10() else { return };
    let mut moved = 0;
    for (k, rows) in GEMMA.into_iter().chain(MTP) {
        let wg = q4_0_matrix(k as usize, rows as usize, 3 * k as u64 + 1);
        let wu = q4_0_matrix(k as usize, rows as usize, 5 * rows as u64 + 2);
        let ctx = Context::new(64, 64);
        let [g, u, gr, ur] = [0; 4].map(|_| ctx.new_tensor(types::Q4_0, &[k, rows]).as_input());
        let x = ctx.new_tensor(types::F32, &[k, 1]).as_input();
        let ggml = ctx
            .geglu_split(ctx.mul_mat(g, x), ctx.mul_mat(u, x))
            .as_output();
        // The same products as outputs, which keeps ggml from fusing them, for the diagnosis.
        let (gm, um) = (ctx.mul_mat(g, x).as_output(), ctx.mul_mat(u, x).as_output());
        let unfused = ctx.geglu_split(gm, um).as_output();
        let (go, uo) = (
            q40_mv::mul_mat_repacked(&ctx, gr, x).as_output(),
            q40_mv::mul_mat_repacked(&ctx, ur, x).as_output(),
        );
        let ours = ctx.geglu_split(go, uo).as_output();
        let mut graph = ctx.new_graph(64);
        for t in [ggml, unfused, ours] {
            graph.expand(t);
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .unwrap();
        g.set_bytes(&wg);
        u.set_bytes(&wu);
        gr.set_bytes(&repack_ref(&wg, k as usize, rows as usize));
        ur.set_bytes(&repack_ref(&wu, k as usize, rows as usize));
        x.set_f32(&input(k as usize, 1, k as u64 + 9));
        gpu.compute(&graph).unwrap();
        let f = |t: Tensor| -> Vec<u32> {
            t.bytes()
                .chunks(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        let (want, got, unf) = (f(ggml), f(ours), f(unfused));
        let (gm, um, go, uo) = (f(gm), f(um), f(go), f(uo));
        let fl = f32::from_bits;
        let mut diff = 0;
        for i in 0..want.len() {
            if want[i] != got[i] {
                diff += 1;
                println!(
                    "{k}x{rows} row {i}: ours {:e} ({:#010x}), ggml fused {:e} ({:#010x}), \
                     unfused {:e} ({:#010x}); gate {:e} {}, up {:e} {}",
                    fl(got[i]),
                    got[i],
                    fl(want[i]),
                    want[i],
                    fl(unf[i]),
                    unf[i],
                    fl(gm[i]),
                    if gm[i] == go[i] { "same" } else { "DIFFERS" },
                    fl(um[i]),
                    if um[i] == uo[i] { "same" } else { "DIFFERS" },
                );
            }
        }
        if diff > 0 {
            println!("{k}x{rows}: {diff} values differ");
        }
        moved += diff;
    }
    println!("{} shapes, {moved} values differ", GEMMA.len() + MTP.len());
    assert_eq!(moved, 0, "the repacked GeGLU differs from ggml's fused one");
}

/// The time per call of ggml's MMQ (quantization, matmul, fixup) on the weight as loaded and of
/// the op on the repacked weight, at Gemma 4 31B's and its MTP drafter's shapes and [`COLS`]
/// columns: 16 calls a graph on two inputs in turn, over enough copies of the weight that they
/// do not stay in L2, the best of 5 runs after a first.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_q40_mmq_time() {
    const CALLS: usize = 16;
    let Some((mut gpu, sms)) = gb10() else { return };
    // Sums over the Gemma shapes and over all shapes: ggml, ours; and per column count.
    let (mut gemma, mut all) = ([0f64; 2], [0f64; 2]);
    let mut by_n = vec![[0f64; 2]; COLS.len()];
    for (si, (k, rows)) in GEMMA.into_iter().chain(MTP).enumerate() {
        let bytes = (k * rows) as usize / 32 * 18;
        let copies = (96usize << 20).div_ceil(bytes).clamp(1, CALLS);
        let wb = q4_0_matrix(k as usize, rows as usize, 11);
        let rp = repack_ref(&wb, k as usize, rows as usize);
        let mut line = Vec::new();
        for (ni, n) in COLS.into_iter().enumerate() {
            let mut ms = [0f64; 2];
            for (v, ms) in ms.iter_mut().enumerate() {
                let ctx = Context::new(256, 256);
                let ws: Vec<_> = (0..copies)
                    .map(|_| ctx.new_tensor(types::Q4_0, &[k, rows]).as_input())
                    .collect();
                let xs = [0, 1].map(|_| ctx.new_tensor(types::F32, &[k, n]).as_input().as_output());
                let mut graph = ctx.new_graph(256);
                let mut last = None;
                for c in 0..CALLS {
                    let (w, x) = (ws[c % copies], xs[c % 2]);
                    let y = if v == 0 {
                        ctx.mul_mat(w, x)
                    } else {
                        mul_mat_repacked(&ctx, w, x, sms)
                    };
                    graph.expand(y);
                    last = Some(y);
                }
                last.unwrap().as_output();
                ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                    .unwrap();
                for w in &ws {
                    w.set_bytes(if v == 0 { &wb } else { &rp });
                }
                for (s, x) in xs.iter().enumerate() {
                    x.set_f32(&input(k as usize, n as usize, 12 + s as u64));
                }
                gpu.compute(&graph).unwrap();
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let t0 = std::time::Instant::now();
                    gpu.compute(&graph).unwrap();
                    best = best.min(t0.elapsed().as_secs_f64() * 1e3 / CALLS as f64);
                }
                *ms = best;
            }
            for (t, m) in all.iter_mut().zip(ms) {
                *t += m;
            }
            for (t, m) in by_n[ni].iter_mut().zip(ms) {
                *t += m;
            }
            if si < GEMMA.len() {
                for (t, m) in gemma.iter_mut().zip(ms) {
                    *t += m;
                }
            }
            line.push(format!(
                "n{n} ggml {:.4} ours {:.4} ({:.3}x)",
                ms[0],
                ms[1],
                ms[0] / ms[1]
            ));
        }
        println!("{k}x{rows} ms:\n  {}", line.join("\n  "));
    }
    for (n, t) in COLS.iter().zip(&by_n) {
        println!(
            "all shapes, {n} columns, ms: ggml {:.3}, ours {:.3} ({:.3}x)",
            t[0],
            t[1],
            t[0] / t[1]
        );
    }
    for (label, t) in [("Gemma shapes", gemma), ("all shapes", all)] {
        println!(
            "{label}, all column counts, ms: ggml {:.3}, ours {:.3} ({:.3}x)",
            t[0],
            t[1],
            t[0] / t[1]
        );
    }
}
