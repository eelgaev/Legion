//! The Q4_0 tensor-core matmul in isolation (#1362): `w @ x` for a Q4_0 `[k, rows]` and 1-64
//! columns on one GPU, as ggml's `mul_mat` (MMVQ up to 8 columns, MMQ above) and as the op,
//! timed (the weight bytes over the time). Each timed graph reads distinct copies of the weight,
//! so that the GPU's L2 cache holds none of it. [`accuracy`] compares both with an F64 reference
//! of the same Q4_0 weights. Used by the hidden `legion q40-wmma-bench` subcommand (a build
//! tree's binary on the GPU box).

use super::{MAX_COLS, MIN_COLS, fits, force_splits, mul_mat, splits};
use crate::ggml::{Backend, ComputeAllocator, Context, Graph, Tensor, types};

/// What [`run`] and [`accuracy`] measure.
#[derive(Clone, Debug)]
pub struct Config {
    /// Weight shapes: values per row, rows.
    pub shapes: Vec<(usize, usize)>,
    /// Columns per step.
    pub cols: Vec<usize>,
    pub rounds: usize,
    /// Weight bytes a timed graph reads at least (copies of the weight, at most [`MAX_COPIES`]).
    pub min_bytes: usize,
}

/// Most copies of a weight a graph reads.
pub const MAX_COPIES: usize = 16;

impl Default for Config {
    /// Gemma 4 31B's matmuls as each GPU of two holds them under tensor parallelism (FFN
    /// gate/up, FFN down, attention q, out and k/v), then its whole FFN gate/up and down.
    fn default() -> Self {
        Self {
            shapes: vec![
                (5376, 10752),
                (10752, 5376),
                (5376, 4096),
                (4096, 5376),
                (5376, 2048),
                (5376, 21504),
                (21504, 5376),
            ],
            cols: vec![1, 4, 8, 12, 16, 32, 64],
            rounds: 5,
            min_bytes: 512 << 20,
        }
    }
}

/// One weight at one step on ggml's `mul_mat` (`op` false) or the op with `splits` K splits.
#[derive(Clone, Debug)]
pub struct Row {
    pub k: usize,
    pub rows: usize,
    pub cols: usize,
    pub op: bool,
    pub splits: i64,
    /// Best mean time per copy of the weight over the rounds (seconds).
    pub secs: f64,
    /// Weight bytes.
    pub bytes: f64,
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

/// `rows` Q4_0 rows of `k` values: up to 64 distinct rows (ggml's CPU quantization of noise),
/// repeated; `seed` picks them.
fn weights(k: usize, rows: usize, seed: u64) -> Vec<u8> {
    let distinct = rows.min(64);
    let pattern = crate::ggml::quantize(types::Q4_0, &noise(distinct * k, seed), k);
    let bytes = rows * crate::ggml::row_size(types::Q4_0, k);
    pattern.iter().copied().cycle().take(bytes).collect()
}

fn build<'a>(
    ctx: &'a Context,
    op: bool,
    ws: &[Tensor<'a>],
    k: usize,
    cols: usize,
) -> (Tensor<'a>, Graph<'a>) {
    let x = ctx
        .new_tensor(types::F32, &[k as i64, cols as i64])
        .as_input();
    let mut graph = ctx.new_graph(8 * ws.len() + 16);
    for &w in ws {
        let y = if op {
            mul_mat(ctx, w, x)
        } else {
            ctx.mul_mat(w, x)
        };
        graph.expand(y.as_output());
    }
    (x, graph)
}

fn check_shape(k: usize, rows: usize) -> Result<(), String> {
    let ctx = Context::new(4, 0);
    let w = ctx.new_tensor(types::Q4_0, &[k as i64, rows as i64]);
    let x = ctx.new_tensor(types::F32, &[k as i64, 1]);
    if !fits(w, x) {
        return Err(format!(
            "k {k}, rows {rows}: k a multiple of 128, rows of 128"
        ));
    }
    Ok(())
}

fn op_cols(cols: usize) -> bool {
    (MIN_COLS as usize..=MAX_COLS as usize).contains(&cols)
}

/// ggml and the op for every weight and step of `cfg` on `gpu`; the two take turns within a
/// round, the best round counts.
pub fn run(gpu: &mut Backend, cfg: &Config) -> Result<Vec<Row>, String> {
    let mut out = Vec::new();
    for &(k, rows) in &cfg.shapes {
        check_shape(k, rows)?;
        let bytes = rows * crate::ggml::row_size(types::Q4_0, k);
        let copies = cfg.min_bytes.div_ceil(bytes).clamp(1, MAX_COPIES);
        let wctx = Context::new(copies + 1, 0);
        let ws: Vec<Tensor<'_>> = (0..copies)
            .map(|_| wctx.new_tensor(types::Q4_0, &[k as i64, rows as i64]))
            .collect();
        wctx.alloc_tensors(gpu.buffer_type())
            .map_err(|e| e.to_string())?;
        for (i, w) in ws.iter().enumerate() {
            w.set_bytes(&weights(k, rows, 3 + i as u64));
        }
        for &cols in &cfg.cols {
            // ggml, then the op without K splits, then with the default splits if more.
            let auto = splits(k as i64, rows as i64);
            let mut ops: Vec<(bool, i64)> = vec![(false, 0)];
            if op_cols(cols) {
                ops.push((true, 1));
                if auto > 1 {
                    ops.push((true, auto));
                }
            }
            let ctxs: Vec<Context> = ops
                .iter()
                .map(|_| Context::new(16 * copies + 16, 8 * copies + 16))
                .collect();
            let graphs: Vec<_> = ops
                .iter()
                .zip(&ctxs)
                .map(|(&(op, s), ctx)| {
                    force_splits(op.then_some(s));
                    build(ctx, op, &ws, k, cols)
                })
                .collect();
            force_splits(None);
            let xs = noise(k * cols, 5 + cols as u64);
            for (ctx, (x, graph)) in ctxs.iter().zip(&graphs) {
                ctx.alloc_graph(graph, ComputeAllocator::new(gpu.buffer_type()))
                    .map_err(|e| e.to_string())?;
                x.set_f32(&xs);
            }
            let mut best = vec![f64::MAX; ops.len()];
            for round in 0..=cfg.rounds {
                for (vi, (_, graph)) in graphs.iter().enumerate() {
                    let t = std::time::Instant::now();
                    gpu.compute(graph)
                        .map_err(|e| format!("q4_0 {k}x{rows} {cols} cols: {e}"))?;
                    let secs = t.elapsed().as_secs_f64();
                    if round > 0 {
                        best[vi] = best[vi].min(secs / copies as f64);
                    }
                }
            }
            for (vi, &(op, splits)) in ops.iter().enumerate() {
                out.push(Row {
                    k,
                    rows,
                    cols,
                    op,
                    splits,
                    secs: best[vi],
                    bytes: bytes as f64,
                });
            }
        }
    }
    Ok(out)
}

/// One weight at one step in [`accuracy`]: the RMS and largest error of ggml's and of the op's
/// outputs against an F64 reference (relative to the reference's RMS), the op's largest
/// difference from ggml's, and whether a column's outputs depend on the other columns (the op
/// at `cols` against the op on the first column alone).
#[derive(Clone, Debug)]
pub struct Accuracy {
    pub k: usize,
    pub rows: usize,
    pub cols: usize,
    pub ggml_rms: f64,
    pub ggml_max: f64,
    pub op_rms: f64,
    pub op_max: f64,
    pub op_vs_ggml_max: f64,
    pub column_invariant: bool,
}

/// Both paths against an F64 reference for every weight and step of `cfg` on `gpu`.
pub fn accuracy(gpu: &mut Backend, cfg: &Config) -> Result<Vec<Accuracy>, String> {
    let mut out = Vec::new();
    for &(k, rows) in &cfg.shapes {
        check_shape(k, rows)?;
        let wb = weights(k, rows, 2000 + rows as u64);
        let rb = crate::ggml::row_size(types::Q4_0, k);
        let wf: Vec<Vec<f32>> = (0..rows.min(64))
            .map(|r| crate::ggml::dequantize(types::Q4_0, &wb[r * rb..(r + 1) * rb], k))
            .collect();
        for &cols in cfg.cols.iter().filter(|&&c| op_cols(c)) {
            let ctx = Context::new(64, 64);
            let x = ctx
                .new_tensor(types::F32, &[k as i64, cols as i64])
                .as_input();
            let x1 = ctx.new_tensor(types::F32, &[k as i64, 1]).as_input();
            let w = ctx
                .new_tensor(types::Q4_0, &[k as i64, rows as i64])
                .as_input();
            let reference = ctx.mul_mat(w, x).as_output();
            let op = mul_mat(&ctx, w, x).as_output();
            let op1 = mul_mat(&ctx, w, x1).as_output();
            let mut graph = ctx.new_graph(64);
            graph.expand(reference);
            graph.expand(op);
            graph.expand(op1);
            ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                .map_err(|e| e.to_string())?;
            let xs = noise(k * cols, 1000 + cols as u64);
            x.set_f32(&xs);
            x1.set_f32(&xs[..k]);
            w.set_bytes(&wb);
            gpu.compute(&graph)
                .map_err(|e| format!("q4_0 {k}x{rows} {cols} cols: {e}"))?;
            let (g, o, o1) = (reference.to_f32(), op.to_f32(), op1.to_f32());
            let (mut ref_sq, mut g_sq, mut o_sq) = (0f64, 0f64, 0f64);
            let (mut g_max, mut o_max, mut og_max) = (0f64, 0f64, 0f64);
            for j in 0..cols {
                let xj = &xs[j * k..(j + 1) * k];
                for r in 0..rows {
                    let wr = &wf[r % wf.len()];
                    let exact: f64 = wr
                        .iter()
                        .zip(xj)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum();
                    let (gv, ov) = (f64::from(g[j * rows + r]), f64::from(o[j * rows + r]));
                    ref_sq += exact * exact;
                    g_sq += (gv - exact).powi(2);
                    o_sq += (ov - exact).powi(2);
                    g_max = g_max.max((gv - exact).abs());
                    o_max = o_max.max((ov - exact).abs());
                    og_max = og_max.max((ov - gv).abs());
                }
            }
            let n = (rows * cols) as f64;
            let rms = (ref_sq / n).sqrt().max(1e-30);
            out.push(Accuracy {
                k,
                rows,
                cols,
                ggml_rms: (g_sq / n).sqrt() / rms,
                ggml_max: g_max / rms,
                op_rms: (o_sq / n).sqrt() / rms,
                op_max: o_max / rms,
                op_vs_ggml_max: og_max / rms,
                column_invariant: o[..rows]
                    .iter()
                    .zip(&o1)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            });
        }
    }
    Ok(out)
}
