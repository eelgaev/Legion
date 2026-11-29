//! Tests of the repacked Q4_0 matvec: ggml's warp choice, the layout and the CPU reference, and
//! (ignored, on a GPU of compute capability 12.x) its bits against ggml's `mul_mat` on the
//! weight as loaded and its time.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};
use crate::model::core::mmq_preq::tests::noise;

/// Gemma 4 31B's matmul weights, `[k, rows]`: FFN gate / up, FFN down, the local attention's
/// q and out, k / v, the global attention's q and out, its k.
pub(crate) const GEMMA: [(i64, i64); 8] = [
    (5376, 21504),
    (21504, 5376),
    (5376, 8192),
    (8192, 5376),
    (5376, 4096),
    (5376, 16384),
    (16384, 5376),
    (5376, 2048),
];

/// Its MTP drafter's: attention q (local, global), out (local, global), FFN gate / up, FFN down,
/// the post- and pre-projections.
pub(crate) const MTP: [(i64, i64); 7] = [
    (1024, 8192),
    (1024, 16384),
    (8192, 1024),
    (16384, 1024),
    (1024, 5376),
    (10752, 1024),
    (5376, 1024),
];

/// A Q4_0 matrix of `rows` rows of `k` values: random nibbles, scales in [0.002, 0.012).
pub(crate) fn q4_0_matrix(k: usize, rows: usize, seed: u64) -> Vec<u8> {
    let blocks = k * rows / QK;
    let qs = noise(blocks * 16, seed);
    let ds = noise(blocks, seed + 1);
    let mut out = Vec::with_capacity(blocks * BLOCK_BYTES);
    for (b, d) in ds.iter().enumerate() {
        // SAFETY: a plain conversion.
        let h = unsafe { ffi::ggml_fp32_to_fp16(0.007 + 0.005 * d) };
        out.extend_from_slice(&h.to_le_bytes());
        for q in &qs[b * 16..(b + 1) * 16] {
            out.push(((q + 1.0) * 128.0).min(255.0) as u8);
        }
    }
    out
}

/// Inputs over several magnitudes, an all-zero column and one of tiny values.
pub(crate) fn input(k: usize, n: usize, seed: u64) -> Vec<f32> {
    let mut x: Vec<f32> = noise(k * n, seed)
        .iter()
        .enumerate()
        .map(|(i, v)| v * 4f32.powi((i / k % 5) as i32 - 2))
        .collect();
    if n > 3 {
        x[k..2 * k].fill(0.0);
        x[3 * k..4 * k].iter_mut().for_each(|v| *v *= 1e-20);
    }
    x
}

#[test]
fn ggml_warps_at_gemma_shapes() {
    // One column: 168 blocks (5376) run 3 trips of 64 or 2 of 128 with a quarter idle.
    assert_eq!(ggml_warps(5376, 1), 4);
    assert_eq!(ggml_warps(21504, 1), 8);
    assert_eq!(ggml_warps(8192, 1), 8);
    assert_eq!(ggml_warps(16384, 1), 8);
    assert_eq!(ggml_warps(10752, 1), 8);
    // Under 64 blocks: ggml's small-K CTAs, 4 warps.
    assert_eq!(ggml_warps(1024, 1), 4);
    for n in 2..=4 {
        assert_eq!(ggml_warps(21504, n), 4);
        assert_eq!(ggml_warps(1024, n), 4);
    }
    for n in 5..=8 {
        assert_eq!(ggml_warps(21504, n), 2);
        assert_eq!(ggml_warps(5376, n), 2);
    }
}

/// One step in flight only where a thread has at most one: the k = 1024 MTP shapes.
#[test]
fn variant_for_gemma_shapes() {
    for (k, _) in GEMMA {
        for n in 1..=MAX_COLS {
            assert_eq!(variant_for(k, n), 0, "k {k}, {n} columns");
        }
    }
    for n in 1..=MAX_COLS {
        assert_eq!(variant_for(1024, n), 1, "{n} columns");
        assert_eq!(variant_for(10752, n), 0, "{n} columns");
    }
}

/// Every byte of the repacked layout holds one byte of the weight.
#[test]
fn layout_moves_every_byte_once() {
    for (k, rows) in [(128usize, 32usize), (512, 64), (1024, 96)] {
        let nb = k / QK;
        let mut seen = vec![0u8; rows * nb * BLOCK_BYTES];
        for r in 0..rows {
            for b in 0..nb {
                let s = scale_offset(k, r, b);
                seen[s..s + 2].iter_mut().for_each(|v| *v += 1);
                for q in 0..4 {
                    let o = quant_offset(k, r, b, q);
                    seen[o..o + 4].iter_mut().for_each(|v| *v += 1);
                }
            }
        }
        assert!(seen.iter().all(|&v| v == 1), "{k}x{rows}");
    }
}

/// The layout the prompt op's MMA lanes read: a 16-byte word holds word q of unit rows g,
/// g + 8, g + 16, g + 24; a stage's scales follow its 2048 bytes of quants.
#[test]
fn layout_is_the_prompt_ops() {
    let k = 256;
    // Row 8 j + g of unit 1, block 5 (stage 1, block 1 of it), word 2.
    let (j, g, bl, q) = (3, 5, 1, 2);
    let r = UNIT + 8 * j + g;
    let chunk = (2 + 1) * CHUNK;
    assert_eq!(
        quant_offset(k, r, 4 + bl, q),
        chunk + 4 * (((bl * 8 + g) * 4 + q) * 4 + j)
    );
    assert_eq!(
        scale_offset(k, r, 4 + bl),
        chunk + 2048 + 2 * ((bl * 8 + g) * 4 + j)
    );
}

#[test]
fn repack_ref_round_trips() {
    let (k, rows) = (384usize, 64usize);
    let src = q4_0_matrix(k, rows, 3);
    let out = repack_ref(&src, k, rows);
    assert_eq!(out.len(), src.len());
    let nb = k / QK;
    for r in 0..rows {
        for b in 0..nb {
            let blk = &src[(r * nb + b) * BLOCK_BYTES..][..BLOCK_BYTES];
            let s = scale_offset(k, r, b);
            assert_eq!(&out[s..s + 2], &blk[..2]);
            for q in 0..4 {
                let o = quant_offset(k, r, b, q);
                assert_eq!(&out[o..o + 4], &blk[2 + 4 * q..6 + 4 * q]);
            }
        }
    }
}

#[test]
fn fits_q4_0_units_of_stages() {
    let ctx = Context::new(16, 16);
    let w = ctx.new_tensor(types::Q4_0, &[512, 64]);
    let x1 = ctx.new_tensor(types::F32, &[512, 1]);
    let x8 = ctx.new_tensor(types::F32, &[512, 8]);
    let x9 = ctx.new_tensor(types::F32, &[512, 9]);
    assert!(fits(w, x1));
    assert!(fits(w, x8));
    assert!(!fits(w, x9));
    let odd_rows = ctx.new_tensor(types::Q4_0, &[512, 48]);
    assert!(!fits(odd_rows, x1));
    let odd_k = ctx.new_tensor(types::Q4_0, &[544, 64]);
    let xk = ctx.new_tensor(types::F32, &[544, 1]);
    assert!(!fits(odd_k, xk));
    let q8 = ctx.new_tensor(types::Q8_0, &[512, 64]);
    assert!(!fits(q8, x1));
}

/// The op on the CPU (on repacked bytes) against the product of the dequantized weight (as
/// loaded) and the dequantized Q8_1 activations in f64.
#[test]
fn cpu_mul_mat_is_the_dequantized_product() {
    let (k, rows) = (512usize, 64usize);
    let wb = q4_0_matrix(k, rows, 5);
    let rp = repack_ref(&wb, k, rows);
    for n in [1usize, 3, 8] {
        let x = noise(k * n, 8 + n as u64);
        let mut xq = vec![0u8; q8_1_bytes(k as i64, n as i64)];
        crate::model::core::q_small_m::quantize_ref(&x, k, n, &mut xq);

        let ctx = Context::new(16, 16);
        let w = ctx
            .new_tensor(types::Q4_0, &[k as i64, rows as i64])
            .as_input();
        let xt = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
        let y = mul_mat_repacked_as(&ctx, w, xt, 0, false).as_output();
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

        let row_bytes = k / QK * BLOCK_BYTES;
        let mut worst = 0f64;
        for r in 0..rows {
            let wr =
                crate::ggml::dequantize(types::Q4_0, &wb[r * row_bytes..(r + 1) * row_bytes], k);
            for j in 0..n {
                let (mut want, mut mag) = (0f64, 0f64);
                for v in 0..k {
                    let blk = &xq[(j * (k / QK) + v / QK) * Q8_1_BYTES..];
                    // SAFETY: a plain conversion.
                    let d = unsafe { ffi::ggml_fp16_to_fp32(u16::from_le_bytes([blk[0], blk[1]])) };
                    let t = f64::from(wr[v]) * f64::from(blk[4 + v % QK] as i8) * f64::from(d);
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

/// A GPU of compute capability 12.x (ggml's GB10 MMVQ table, whose warps the op copies), else
/// `None` (the check is skipped).
#[cfg(feature = "cuda")]
pub(crate) fn gb10() -> Option<Backend> {
    use crate::ggml::{DeviceKind, device_by_kind};
    if crate::hw::per_device::sms_if_cc12(0) == 0 {
        println!("no compute capability 12.x GPU: skipped");
        return None;
    }
    Some(
        device_by_kind(DeviceKind::Gpu)
            .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
            .expect("no GPU device")
            .init()
            .unwrap(),
    )
}

/// On a GB10 the op on the repacked weight gives ggml-cuda's MMVQ product on the weight as
/// loaded bit for bit, at Gemma 4 31B's and its MTP drafter's shapes and 1-8 columns, in every
/// variant as a programmatic dependent launch and in variant 0 as a plain one.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_q40_mv_is_ggml_bit_for_bit() {
    let runs: Vec<(i32, bool)> = (0..VARIANTS)
        .map(|v| (v, true))
        .chain([(0, false)])
        .collect();
    let Some(mut gpu) = gb10() else { return };
    let mut checked = 0;
    let mut moved = 0;
    for (k, rows) in GEMMA.into_iter().chain(MTP) {
        let wb = q4_0_matrix(k as usize, rows as usize, (k + rows) as u64);
        let rp = repack_ref(&wb, k as usize, rows as usize);
        let ctx = Context::new(128, 128);
        let w = ctx.new_tensor(types::Q4_0, &[k, rows]).as_input();
        let wr = ctx.new_tensor(types::Q4_0, &[k, rows]).as_input();
        let mut graph = ctx.new_graph(128);
        let mut cases = Vec::new();
        for n in 1..=MAX_COLS {
            let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
            let ggml = ctx.mul_mat(w, x).as_output();
            let ours: Vec<_> = runs
                .iter()
                .map(|&(v, pdl)| mul_mat_repacked_as(&ctx, wr, x, v, pdl).as_output())
                .collect();
            graph.expand(ggml);
            ours.iter().for_each(|&o| graph.expand(o));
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
            let want = ggml.bytes();
            for (o, (v, pdl)) in ours.iter().zip(&runs) {
                let diff = o
                    .bytes()
                    .chunks(4)
                    .zip(want.chunks(4))
                    .filter(|(a, b)| a != b)
                    .count();
                if diff > 0 {
                    println!(
                        "{k}x{rows}, {n} columns, variant {v}, pdl {pdl}: {diff} values differ"
                    );
                    moved += 1;
                }
                checked += 1;
            }
        }
    }
    println!("{checked} cases, {moved} with values that differ");
    assert_eq!(moved, 0, "values moved");
}

/// The time per call of ggml's MMVQ (quantization + matvec) on the weight as loaded and of the
/// op's variants (plain and programmatic dependent launches) on the repacked weight, at Gemma 4
/// 31B's and its MTP drafter's shapes and 1-8 columns: 16 calls a graph on two inputs in turn,
/// over enough copies of the weight that they do not stay in L2 (as in a decode step), the best
/// of 5 runs after a first.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_q40_mv_time() {
    const CALLS: usize = 16;
    let Some(mut gpu) = gb10() else { return };
    // ggml, then (variant, pdl): variant 0 plain, every variant as a programmatic dependent
    // launch.
    let runs: Vec<(i32, bool)> = [(0, false)]
        .into_iter()
        .chain((0..VARIANTS).map(|v| (v, true)))
        .collect();
    let name = |r: &(i32, bool)| format!("v{}{}", r.0, if r.1 { "p" } else { "" });
    let cases = 1 + runs.len();
    // Sums over the Gemma shapes and over all shapes: each run, and the variant `variant_for`
    // picks (as a programmatic dependent launch) in each cell.
    let mut gemma = vec![0f64; cases + 1];
    let mut all = vec![0f64; cases + 1];
    for (si, (k, rows)) in GEMMA.into_iter().chain(MTP).enumerate() {
        let bytes = (k * rows) as usize / QK * BLOCK_BYTES;
        // At least 96 MB of weights (the GB10's L2 is 24 MB), or one copy a call.
        let copies = (96usize << 20).div_ceil(bytes).clamp(1, CALLS);
        let wb = q4_0_matrix(k as usize, rows as usize, 11);
        let rp = repack_ref(&wb, k as usize, rows as usize);
        let mut line = Vec::new();
        for n in 1..=MAX_COLS {
            let mut ms = vec![0f64; cases];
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
                        let (var, pdl) = runs[v - 1];
                        mul_mat_repacked_as(&ctx, w, x, var, pdl)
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
            let picked = ms[2 + variant_for(k, n) as usize];
            for (i, m) in ms.iter().copied().chain([picked]).enumerate() {
                all[i] += m;
                if si < GEMMA.len() {
                    gemma[i] += m;
                }
            }
            let gbs = bytes as f64 / ms[0] / 1e6;
            let ours: Vec<String> = runs
                .iter()
                .zip(&ms[1..])
                .map(|(r, m)| format!("{} {m:.4} ({:.3}x)", name(r), ms[0] / m))
                .collect();
            line.push(format!(
                "n{n} ggml {:.4} ({gbs:.0} GB/s), {}",
                ms[0],
                ours.join(", ")
            ));
        }
        println!("{k}x{rows} ms:\n  {}", line.join("\n  "));
    }
    for (label, t) in [("Gemma shapes", &gemma), ("all shapes", &all)] {
        let ours: Vec<String> = runs
            .iter()
            .zip(&t[1..cases])
            .map(|(r, m)| format!("{} {m:.3} ({:.3}x)", name(r), t[0] / m))
            .collect();
        println!(
            "{label}, columns 1-8, ms: ggml {:.3}, {}, picked {:.3} ({:.3}x)",
            t[0],
            ours.join(", "),
            t[cases],
            t[0] / t[cases]
        );
    }
}
