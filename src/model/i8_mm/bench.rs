//! The W8A8 prompt GEMMs (#1392) timed on one GPU: the cp.async GEMMs (128 x 128 and 256 x 128
//! rows x tokens) against the TMA GEMMs (128 tokens x 256 rows, 128 x 128 in three forms), each forced in turn
//! ([`super::force_gemm`]), and the automatic pick, over the weight shapes of a Basalt pack's
//! dense projections. Each timed graph quantizes the activations once and runs
//! [`Config::copies`] GEMMs with weights of their own (so the weights don't stay in L2); a
//! graph with the quantization alone is subtracted. Every variant's outputs are compared bit
//! for bit with the cp.async GEMMs'. Used by the hidden `legion i8-mm-bench` subcommand (a build
//! tree's binary on the GPU box).

use super::{
    FEW_MAX_N, FEW_OFF, FEW_ROWS, GEMV_MAX_N, GEMV_SX, Gemm, force_few, force_gemm,
    force_gemv_rows, mul_mat, mul_mat_xq, quantize,
};
use crate::ggml::{Backend, ComputeAllocator, Context, Graph, Tensor, types};

/// What [`run`] measures.
#[derive(Clone, Debug)]
pub struct Config {
    /// Weight shapes `(m, k)`: m output rows over k.
    pub shapes: Vec<(i64, i64)>,
    /// Tokens of the step.
    pub tokens: Vec<i64>,
    /// GEMMs a graph chains, each with its own weight.
    pub copies: usize,
    pub rounds: usize,
}

impl Default for Config {
    /// qwen4exp's (Qwen4-35B-A3B) int8 projections at prompt steps of 4,096 tokens: GDN qkv and
    /// attention q (8192 x 2048), GDN z (4096 x 2048), GDN and attention out (2048 x 4096),
    /// shared expert down (2048 x 512), shared expert gate / up and attention k / v (512 x 2048).
    fn default() -> Self {
        Self {
            shapes: vec![
                (8192, 2048),
                (4096, 2048),
                (2048, 4096),
                (2048, 512),
                (512, 2048),
            ],
            tokens: vec![4096],
            copies: 6,
            rounds: 10,
        }
    }
}

/// The variants [`run`] times, in order; the first is the reference for the bits.
pub const VARIANTS: [(&str, Gemm); 6] = [
    ("cpasync", Gemm::CpAsync),
    ("tma_big", Gemm::TmaBig),
    ("tma_mid", Gemm::TmaMid),
    ("tma_midp", Gemm::TmaMidP),
    ("tma_mid3", Gemm::TmaMid3),
    ("auto", Gemm::Auto),
];

/// One variant at one shape and token count.
#[derive(Clone, Debug)]
pub struct Row {
    pub m: i64,
    pub k: i64,
    pub tokens: i64,
    pub variant: &'static str,
    /// Best mean time per GEMM over the rounds (seconds).
    pub secs: f64,
    /// Outputs whose bits differ from the cp.async GEMMs'.
    pub differing: usize,
}

/// A xorshift generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
    }
}

/// `copies` weights `[k, m]` with their row scales.
fn weights<'a>(
    ctx: &'a Context,
    gpu: &Backend,
    m: i64,
    k: i64,
    copies: usize,
) -> Result<Vec<(Tensor<'a>, Tensor<'a>)>, String> {
    let w: Vec<_> = (0..copies)
        .map(|_| {
            (
                ctx.new_tensor(types::I8, &[k, m]),
                ctx.new_tensor(types::F32, &[m]),
            )
        })
        .collect();
    ctx.alloc_tensors(gpu.buffer_type())
        .map_err(|e| e.to_string())?;
    for (i, (codes, scale)) in w.iter().enumerate() {
        let mut r = Rng(0x9E37_79B9 + 977 * i as u64 + (m * 31 + k) as u64);
        let bytes: Vec<u8> = (0..m * k)
            .map(|_| (((r.next() >> 32) % 255) as i32 - 127) as i8 as u8)
            .collect();
        codes.set_bytes(&bytes);
        scale.set_f32(
            &(0..m)
                .map(|_| 0.001 + 0.01 * r.unit().abs())
                .collect::<Vec<_>>(),
        );
    }
    Ok(w)
}

/// The quantization of `x` and (unless `quant_only`) every copy's GEMM of it.
fn build<'a>(
    ctx: &'a Context,
    w: &[(Tensor<'a>, Tensor<'a>)],
    x: Tensor<'a>,
    n: i64,
    quant_only: bool,
) -> (Graph<'a>, Vec<Tensor<'a>>) {
    let mut graph = ctx.new_graph(4 * w.len() + 8);
    let xq = quantize(ctx, x);
    let mut outs = Vec::new();
    if quant_only {
        graph.expand(xq.as_output());
    } else {
        for &(codes, scale) in w {
            let y = mul_mat_xq(ctx, codes, scale, xq, n).as_output();
            graph.expand(y);
            outs.push(y);
        }
    }
    (graph, outs)
}

/// Every variant at every shape and token count of `cfg` on `gpu`; the variants take turns
/// within a round, the best round counts. The automatic pick is back afterwards.
pub fn run(gpu: &mut Backend, cfg: &Config) -> Result<Vec<Row>, String> {
    if cfg.copies == 0 || cfg.rounds == 0 || cfg.tokens.iter().any(|&n| n < 1) {
        return Err(format!("copies > 0, rounds > 0, tokens > 0: {cfg:?}"));
    }
    if !super::tensor_cores() {
        return Err("i8-mm-bench: the W8A8 GEMMs need compute capability 8.0+".into());
    }
    let mut rows = Vec::new();
    let result = (|| {
        for &(m, k) in &cfg.shapes {
            if m % 128 != 0 || k % 128 != 0 {
                return Err(format!("{m} x {k}: m and k multiples of 128"));
            }
            let wctx = Context::new(2 * cfg.copies + 4, 0);
            let w = weights(&wctx, gpu, m, k, cfg.copies)?;
            for &n in &cfg.tokens {
                let mut r = Rng(0x51ED_270B + n as u64);
                let xs: Vec<f32> = (0..k * n).map(|_| r.unit()).collect();
                // The quantization alone, then one graph per variant.
                let ctxs: Vec<Context> = (0..=VARIANTS.len())
                    .map(|_| Context::new(4 * cfg.copies + 16, 4 * cfg.copies + 16))
                    .collect();
                let mut graphs = Vec::new();
                let mut outs = Vec::new();
                for (i, ctx) in ctxs.iter().enumerate() {
                    let x = ctx.new_tensor(types::F32, &[k, n]).as_input().as_output();
                    let (graph, o) = build(ctx, &w, x, n, i == 0);
                    ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                        .map_err(|e| e.to_string())?;
                    x.set_f32(&xs);
                    graphs.push(graph);
                    outs.push(o);
                }
                let mut best = vec![f64::MAX; graphs.len()];
                for round in 0..=cfg.rounds {
                    for (gi, graph) in graphs.iter().enumerate() {
                        force_gemm(if gi == 0 {
                            Gemm::Auto
                        } else {
                            VARIANTS[gi - 1].1
                        });
                        let t = std::time::Instant::now();
                        let res = gpu.compute(graph);
                        let secs = t.elapsed().as_secs_f64();
                        force_gemm(Gemm::Auto);
                        res.map_err(|e| format!("{m} x {k} x {n}: {e}"))?;
                        if round > 0 {
                            best[gi] = best[gi].min(secs);
                        }
                    }
                }
                let reference: Vec<Vec<u32>> = outs[1]
                    .iter()
                    .map(|y| y.to_f32().iter().map(|v| v.to_bits()).collect())
                    .collect();
                for (vi, (name, _)) in VARIANTS.iter().enumerate() {
                    let differing = outs[vi + 1]
                        .iter()
                        .zip(&reference)
                        .map(|(y, r)| {
                            y.to_f32()
                                .iter()
                                .zip(r)
                                .filter(|(a, b)| a.to_bits() != **b)
                                .count()
                        })
                        .sum();
                    rows.push(Row {
                        m,
                        k,
                        tokens: n,
                        variant: name,
                        secs: (best[vi + 1] - best[0]) / cfg.copies as f64,
                        differing,
                    });
                }
            }
        }
        Ok(())
    })();
    force_gemm(Gemm::Auto);
    result.map(|()| rows)
}

/// The GEMV's rows a warp [`gemv`] times, in order; the first is the reference for the bits.
pub const GEMV_VARIANTS: [(&str, u8); 7] = [
    ("rows1", 1),
    ("rows2", 2),
    ("rows4", 4),
    ("sx1", GEMV_SX | 1),
    ("sx2", GEMV_SX | 2),
    ("sx4", GEMV_SX | 4),
    ("pick", 0),
];

/// The F32 GEMV of 1-8 tokens (decode and verify steps, #1394) at one, two and four rows a warp
/// ([`force_gemv_rows`]), over the shapes and token counts of `cfg` (tokens past
/// [`GEMV_MAX_N`] are skipped); each timed graph runs [`Config::copies`] GEMVs with weights of
/// their own. Every variant's outputs are compared bit for bit with one row a warp's. The pick
/// is back afterwards.
pub fn gemv(gpu: &mut Backend, cfg: &Config) -> Result<Vec<Row>, String> {
    if cfg.copies == 0 || cfg.rounds == 0 || cfg.tokens.iter().any(|&n| n < 1) {
        return Err(format!("copies > 0, rounds > 0, tokens > 0: {cfg:?}"));
    }
    let mut rows = Vec::new();
    let result = (|| {
        for &(m, k) in &cfg.shapes {
            if k % 128 != 0 {
                return Err(format!("{m} x {k}: k a multiple of 128"));
            }
            let wctx = Context::new(2 * cfg.copies + 4, 0);
            let w = weights(&wctx, gpu, m, k, cfg.copies)?;
            for &n in cfg.tokens.iter().filter(|&&n| n <= GEMV_MAX_N) {
                let mut r = Rng(0x51ED_270B + n as u64);
                let xs: Vec<f32> = (0..k * n).map(|_| r.unit()).collect();
                let ctx = Context::new(4 * cfg.copies + 16, 4 * cfg.copies + 16);
                let x = ctx.new_tensor(types::F32, &[k, n]).as_input().as_output();
                let mut graph = ctx.new_graph(4 * w.len() + 8);
                let outs: Vec<Tensor<'_>> = (w.iter())
                    .map(|&(codes, scale)| {
                        let y = mul_mat(&ctx, codes, x, scale).as_output();
                        graph.expand(y);
                        y
                    })
                    .collect();
                ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                    .map_err(|e| e.to_string())?;
                x.set_f32(&xs);
                let mut best = [f64::MAX; GEMV_VARIANTS.len()];
                let mut bits: Vec<Vec<u32>> = Vec::new();
                // One token always runs one row a warp (decode): that variant alone.
                let variants = if n == 1 { 1 } else { GEMV_VARIANTS.len() };
                for round in 0..=cfg.rounds {
                    for (vi, &(_, f)) in GEMV_VARIANTS.iter().enumerate().take(variants) {
                        force_gemv_rows(f);
                        let t = std::time::Instant::now();
                        let res = gpu.compute(&graph);
                        let secs = t.elapsed().as_secs_f64();
                        force_gemv_rows(0);
                        res.map_err(|e| format!("{m} x {k} x {n}: {e}"))?;
                        if round > 0 {
                            best[vi] = best[vi].min(secs);
                        }
                        if round == cfg.rounds {
                            bits.push(
                                outs.iter()
                                    .flat_map(|y| y.to_f32())
                                    .map(f32::to_bits)
                                    .collect(),
                            );
                        }
                    }
                }
                for (vi, (name, _)) in GEMV_VARIANTS.iter().enumerate().take(variants) {
                    rows.push(Row {
                        m,
                        k,
                        tokens: n,
                        variant: name,
                        secs: best[vi] / cfg.copies as f64,
                        differing: bits[vi]
                            .iter()
                            .zip(&bits[0])
                            .filter(|(a, b)| a != b)
                            .count(),
                    });
                }
            }
        }
        Ok(())
    })();
    force_gemv_rows(0);
    result.map(|()| rows)
}

/// The W8A8 GEMM's variants [`few`] times at up to [`FEW_MAX_N`] tokens, in order: the skinny
/// cp.async GEMM (the reference for the bits), the register-fed one with 1, 2 and 4 warps a
/// tile, and its automatic pick.
pub const FEW_VARIANTS: [(&str, u8); 5] = [
    ("skinny", FEW_OFF),
    ("few_k1", 1),
    ("few_k2", 2),
    ("few_k4", 4),
    ("few", 0),
];

/// The W8A8 GEMMs of verify steps (9-32 tokens, #1394): the skinny cp.async GEMM against the
/// register-fed one ([`force_few`]) over the shapes and token counts of `cfg` (tokens past
/// [`FEW_MAX_N`] are skipped). Each timed graph quantizes the activations once and runs
/// [`Config::copies`] GEMMs with weights of their own; a graph with the quantization alone is
/// subtracted. Every variant's outputs are compared bit for bit with the skinny GEMM's. The
/// pick is back afterwards.
pub fn few(gpu: &mut Backend, cfg: &Config) -> Result<Vec<Row>, String> {
    if cfg.copies == 0 || cfg.rounds == 0 || cfg.tokens.iter().any(|&n| n < 1) {
        return Err(format!("copies > 0, rounds > 0, tokens > 0: {cfg:?}"));
    }
    if !super::tensor_cores() {
        return Err("i8-mm-bench --few: the W8A8 GEMMs need compute capability 8.0+".into());
    }
    let mut rows = Vec::new();
    let result = (|| {
        for &(m, k) in &cfg.shapes {
            if m <= 0 || m % FEW_ROWS != 0 {
                return Err(format!("{m} x {k}: m a positive multiple of {FEW_ROWS}"));
            }
            if k % 128 != 0 {
                return Err(format!("{m} x {k}: k a multiple of 128"));
            }
            let wctx = Context::new(2 * cfg.copies + 4, 0);
            let w = weights(&wctx, gpu, m, k, cfg.copies)?;
            for &n in cfg.tokens.iter().filter(|&&n| n <= FEW_MAX_N) {
                let mut r = Rng(0x51ED_270B + n as u64);
                let xs: Vec<f32> = (0..k * n).map(|_| r.unit()).collect();
                let ctxs: Vec<Context> = (0..2)
                    .map(|_| Context::new(4 * cfg.copies + 16, 4 * cfg.copies + 16))
                    .collect();
                let mut graphs = Vec::new();
                let mut outs = Vec::new();
                for (i, ctx) in ctxs.iter().enumerate() {
                    let x = ctx.new_tensor(types::F32, &[k, n]).as_input().as_output();
                    let (graph, o) = build(ctx, &w, x, n, i == 0);
                    ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                        .map_err(|e| e.to_string())?;
                    x.set_f32(&xs);
                    graphs.push(graph);
                    outs = o;
                }
                let mut quant = f64::MAX;
                let mut best = [f64::MAX; FEW_VARIANTS.len()];
                let mut bits: Vec<Vec<u32>> = Vec::new();
                for round in 0..=cfg.rounds {
                    let t = std::time::Instant::now();
                    gpu.compute(&graphs[0])
                        .map_err(|e| format!("{m} x {k} x {n}: {e}"))?;
                    if round > 0 {
                        quant = quant.min(t.elapsed().as_secs_f64());
                    }
                    for (vi, &(_, f)) in FEW_VARIANTS.iter().enumerate() {
                        force_few(f);
                        let t = std::time::Instant::now();
                        let res = gpu.compute(&graphs[1]);
                        let secs = t.elapsed().as_secs_f64();
                        force_few(0);
                        res.map_err(|e| format!("{m} x {k} x {n}: {e}"))?;
                        if round > 0 {
                            best[vi] = best[vi].min(secs);
                        }
                        if round == cfg.rounds {
                            bits.push(
                                outs.iter()
                                    .flat_map(|y| y.to_f32())
                                    .map(f32::to_bits)
                                    .collect(),
                            );
                        }
                    }
                }
                for (vi, (name, _)) in FEW_VARIANTS.iter().enumerate() {
                    rows.push(Row {
                        m,
                        k,
                        tokens: n,
                        variant: name,
                        secs: (best[vi] - quant) / cfg.copies as f64,
                        differing: bits[vi]
                            .iter()
                            .zip(&bits[0])
                            .filter(|(a, b)| a != b)
                            .count(),
                    });
                }
            }
        }
        Ok(())
    })();
    force_few(0);
    result.map(|()| rows)
}
