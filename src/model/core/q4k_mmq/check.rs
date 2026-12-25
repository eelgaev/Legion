//! The op's bits and time against ggml's `mul_mat` on one GPU (#1460): for each Q4_K weight shape
//! and step size, one graph holds ggml's `mul_mat` and the op's result twice (the second reuses
//! the first one's quantized input), then graphs of copies of the weight on either side are
//! timed. Used by the hidden `legion q4k-mmq-check` subcommand (a build tree's binary on the GPU
//! box) and the CUDA test.

use super::{BLOCK_BYTES, MAX_COLS, MIN_COLS, QK, Variant, dims_fit, fits, mul_mat_as, variant};
use crate::ggml::{Backend, ComputeAllocator, Context, Graph, Tensor, ffi, types};

/// One weight at one step size.
#[derive(Clone, Debug)]
pub struct Check {
    pub k: usize,
    pub rows: usize,
    pub cols: usize,
    pub variant: Variant,
    pub outputs: usize,
    pub differing: usize,
    /// Weight bytes.
    pub bytes: usize,
    /// Best time per matmul, ggml's and the op's (seconds; 0 when not timed).
    pub ggml_secs: f64,
    pub op_secs: f64,
}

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

/// `blocks` Q4_K blocks: scales in [0.0005, 0.0015), min scales in [0.004, 0.012), every bit of
/// the 6-bit scales and mins and of the nibbles random.
pub(super) fn weights(blocks: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(blocks * BLOCK_BYTES);
    for ds in noise(blocks * 2, seed + 1).chunks(2) {
        // SAFETY: plain conversions.
        let (d, m) = unsafe {
            (
                ffi::ggml_fp32_to_fp16(0.001 + 0.0005 * ds[0]),
                ffi::ggml_fp32_to_fp16(0.008 + 0.004 * ds[1]),
            )
        };
        out.extend_from_slice(&d.to_le_bytes());
        out.extend_from_slice(&m.to_le_bytes());
        while out.len() % BLOCK_BYTES != 0 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            out.extend_from_slice(&((x >> 24) as u32).to_le_bytes());
        }
    }
    out
}

/// `n` columns of `k` values: noise with an all-zero block and one large value (the
/// quantization's corner cases).
pub(super) fn input(k: usize, n: usize, seed: u64) -> Vec<f32> {
    let mut xs = noise(k * n, seed);
    xs[32..64].fill(0.0);
    xs[k / 2 + 7] = 300.0;
    xs
}

/// Every weight of `weights_kr` (`(k, rows)`) at every step size of `cols` in every one of
/// `variants` (none: the one [`super::mul_mat`] takes) on `gpu` with `sms` SMs: the op's bits against ggml's
/// `mul_mat` and, with `rounds` > 0, the best time of each over graphs of copies of the weight
/// (at least `min_bytes` of weights a graph).
#[allow(clippy::too_many_arguments)]
pub fn check(
    gpu: &mut Backend,
    sms: i64,
    variants: &[Variant],
    weights_kr: &[(usize, usize)],
    cols: &[usize],
    rounds: usize,
    min_bytes: usize,
) -> Result<Vec<Check>, String> {
    if let Some(&(k, rows)) = weights_kr
        .iter()
        .find(|(k, r)| *k == 0 || k % QK != 0 || *r == 0)
    {
        return Err(format!(
            "{k} x {rows}: rows of whole {QK}-value blocks only"
        ));
    }
    if let Some(n) = cols
        .iter()
        .find(|&&n| !(MIN_COLS..=MAX_COLS).contains(&(n as i64)))
    {
        return Err(format!("{n} columns: {MIN_COLS} to {MAX_COLS} only"));
    }
    // Before a weight is allocated.
    for &(k, rows) in weights_kr {
        let fits = |n: usize| match (i64::try_from(k), i64::try_from(rows)) {
            (Ok(k), Ok(rows)) => dims_fit(k, rows, n as i64),
            _ => false,
        };
        if let Some(n) = cols.iter().find(|&&n| !fits(n)) {
            return Err(format!("{k} x {rows}, {n} columns: past the op's limits"));
        }
    }
    let mut out = Vec::new();
    for (wi, &(k, rows)) in weights_kr.iter().enumerate() {
        let blocks = rows * (k / QK);
        let bytes = blocks * BLOCK_BYTES;
        let copies = min_bytes.div_ceil(bytes).clamp(1, 64);
        let wctx = Context::new(copies + 1, 0);
        let ws: Vec<Tensor<'_>> = (0..copies)
            .map(|_| wctx.new_tensor(types::Q4_K, &[k as i64, rows as i64]))
            .collect();
        wctx.alloc_tensors(gpu.buffer_type())
            .map_err(|e| e.to_string())?;
        let data = weights(blocks, 2000 + wi as u64);
        for w in &ws {
            w.set_bytes(&data);
        }
        for &n in cols {
            let xs = input(k, n, 1000 + (wi * 256 + n) as u64);
            let dims = [k as i64, n as i64];
            let own = [variant(k as i64, rows as i64, sms)];
            for &v in if variants.is_empty() {
                &own[..]
            } else {
                variants
            } {
                let ctx = Context::new(16, 16);
                let x = ctx.new_tensor(types::F32, &dims).as_input();
                if !fits(ws[0], x) {
                    return Err(format!("{k} x {rows}, {n} columns: not the op's"));
                }
                let theirs = ctx.mul_mat(ws[0], x).as_output();
                let ours = mul_mat_as(&ctx, ws[0], x, sms, v).as_output();
                let again = mul_mat_as(&ctx, ws[0], x, sms, v).as_output();
                let mut graph = ctx.new_graph(16);
                for t in [theirs, ours, again] {
                    graph.expand(t);
                }
                ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                    .map_err(|e| e.to_string())?;
                x.set_f32(&xs);
                gpu.compute(&graph).map_err(|e| e.to_string())?;
                let want = theirs.to_f32();
                let differing = [ours, again]
                    .iter()
                    .map(|t| {
                        let got = t.to_f32();
                        (got.iter().zip(&want))
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count()
                    })
                    .sum();
                let [ggml_secs, op_secs] = if rounds > 0 {
                    times(gpu, sms, v, &ws, &xs, dims, rounds)?
                } else {
                    [0.0; 2]
                };
                out.push(Check {
                    k,
                    rows,
                    cols: n,
                    variant: v,
                    outputs: want.len(),
                    differing,
                    bytes,
                    ggml_secs,
                    op_secs,
                });
            }
        }
    }
    Ok(out)
}

/// The best time per matmul of ggml's `mul_mat` and of the op over one graph each of the weights
/// `ws`, an input of its own for each, the two taking turns.
fn times(
    gpu: &mut Backend,
    sms: i64,
    v: Variant,
    ws: &[Tensor<'_>],
    xs: &[f32],
    dims: [i64; 2],
    rounds: usize,
) -> Result<[f64; 2], String> {
    let size = 4 * ws.len() + 16;
    let ctxs = [false, true].map(|_| Context::new(size, size));
    let graphs: Vec<Graph<'_>> = [false, true]
        .iter()
        .zip(&ctxs)
        .map(|(&op, ctx)| {
            let mut g = ctx.new_graph(size);
            let mut inputs = Vec::new();
            for &w in ws {
                let x = ctx.new_tensor(types::F32, &dims).as_input();
                let y = if op {
                    mul_mat_as(ctx, w, x, sms, v)
                } else {
                    ctx.mul_mat(w, x)
                };
                g.expand(y.as_output());
                inputs.push(x);
            }
            ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
                .map_err(|e| e.to_string())?;
            for x in inputs {
                x.set_f32(xs);
            }
            Ok(g)
        })
        .collect::<Result<_, String>>()?;
    let mut best = [f64::MAX; 2];
    // Two warm-up turns each (the second captures), then the timed rounds.
    for r in 0..rounds + 2 {
        for (side, g) in graphs.iter().enumerate() {
            let t = std::time::Instant::now();
            gpu.compute(g).map_err(|e| e.to_string())?;
            if r > 1 {
                best[side] = best[side].min(t.elapsed().as_secs_f64() / ws.len() as f64);
            }
        }
    }
    Ok(best)
}
