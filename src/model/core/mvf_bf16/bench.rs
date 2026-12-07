//! The op against ggml in isolation (#689): a DeltaNet layer's alpha and beta (BF16 `[k, 48]`
//! each by default, Qwen3.8-27B's) over 1-8 tokens on one GPU, once as ggml's two `mul_mat`s
//! (`mul_mat_vec_f`) and once as the op. Checks that every output has ggml's bits and times
//! both per layer. Used by `legion gdn-bench --ab` (a build tree's binary on the GPU box).

use super::{fits, mul_mat};
use crate::ggml::{Backend, ComputeAllocator, Context, Tensor, types};

/// Shapes and runs.
#[derive(Clone, Debug)]
pub struct Config {
    /// Row lengths (the model's hidden size).
    pub ks: Vec<usize>,
    /// Rows of each weight of a layer (alpha's, beta's).
    pub rows: Vec<usize>,
    /// Tokens per step.
    pub tokens: Vec<usize>,
    /// Layers, each with its own weights (more than the L2 cache holds, so the reads stream).
    pub layers: usize,
    /// Timed rounds (the best counts; ggml and the op take turns within a round).
    pub rounds: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            ks: vec![5120],
            rows: vec![48, 48],
            tokens: (1..=8).collect(),
            layers: 48,
            rounds: 5,
        }
    }
}

/// One variant at one shape and token count.
#[derive(Clone, Debug)]
pub struct Row {
    /// `ggml` or the op (`mvf`).
    pub variant: &'static str,
    pub k: usize,
    pub tokens: usize,
    /// Best mean time per layer over the rounds (seconds), the graph's launches included.
    pub secs: f64,
    /// Output values whose bits differ from ggml's.
    pub differ: usize,
    /// Output values compared.
    pub outputs: usize,
}

/// xorshift values in [-1, 1).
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

/// BF16 bytes of `v` (truncated).
fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|f| ((f.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

const VARIANTS: [&str; 2] = ["ggml", "mvf"];

/// ggml and the op at every shape and token count of `cfg` on `gpu`.
pub fn run(gpu: &mut Backend, cfg: &Config) -> Result<Vec<Row>, String> {
    if cfg.layers == 0 {
        return Err("--layers must be at least 1".into());
    }
    let mut out = Vec::new();
    let nw = cfg.rows.len();
    for &k in &cfg.ks {
        let wctx = Context::new(nw * cfg.layers + 2, 0);
        let ws: Vec<Vec<Tensor<'_>>> = (0..cfg.layers)
            .map(|_| {
                cfg.rows
                    .iter()
                    .map(|&m| wctx.new_tensor(types::BF16, &[k as i64, m as i64]))
                    .collect()
            })
            .collect();
        wctx.alloc_tensors(gpu.buffer_type())
            .map_err(|e| e.to_string())?;
        for (l, lw) in ws.iter().enumerate() {
            for (i, w) in lw.iter().enumerate() {
                let m = cfg.rows[i];
                let v: Vec<f32> = noise(k * m, (1 + 7 * l + i) as u64)
                    .iter()
                    .map(|v| v * 0.04)
                    .collect();
                w.set_bytes(&bf16_bytes(&v));
            }
        }
        for &n in &cfg.tokens {
            // Per layer: the matmuls or the op and its views, and the copies.
            let nodes = cfg.layers * (2 * nw + 2) + 8;
            let ctxs = [(); 2].map(|_| Context::new(nodes + 4, nodes + 4));
            let mut graphs = Vec::new();
            for (vi, ctx) in ctxs.iter().enumerate() {
                let x = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
                let mut graph = ctx.new_graph(nodes);
                if vi == 1 && !fits(&ws[0], x) {
                    return Err(format!("the op does not take k {k} at {n} tokens"));
                }
                let mut outs = Vec::new();
                for lw in &ws {
                    let ys = if vi == 0 {
                        lw.iter().map(|&w| ctx.mul_mat(w, x)).collect()
                    } else {
                        mul_mat(ctx, lw, x)
                    };
                    for y in ys {
                        // A contiguous copy, so both read back the same layout (the op's
                        // results are row views of one node); the same copy in both graphs.
                        let y = ctx.cont(y).as_output();
                        graph.expand(y);
                        outs.push(y);
                    }
                }
                ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                    .map_err(|e| e.to_string())?;
                graphs.push((x, graph, outs));
            }
            let xs = noise(k * n, (99 + n) as u64);
            let mut best = [f64::MAX; 2];
            let mut reference: Vec<u32> = Vec::new();
            let mut differ = [0usize; 2];
            for round in 0..=cfg.rounds.max(1) {
                let lead = round % 2;
                for vi in [lead, 1 - lead] {
                    let (x, graph, outs) = &graphs[vi];
                    x.set_f32(&xs);
                    let t = std::time::Instant::now();
                    gpu.compute(graph)
                        .map_err(|e| format!("{}: {e}", VARIANTS[vi]))?;
                    let secs = t.elapsed().as_secs_f64();
                    if round > 0 {
                        best[vi] = best[vi].min(secs / cfg.layers as f64);
                        continue;
                    }
                    let got: Vec<u32> = outs
                        .iter()
                        .flat_map(|o| o.to_f32())
                        .map(f32::to_bits)
                        .collect();
                    if vi == 0 {
                        reference = got;
                    } else {
                        differ[vi] = got.iter().zip(&reference).filter(|(a, b)| a != b).count();
                    }
                }
            }
            for (vi, name) in VARIANTS.iter().enumerate() {
                out.push(Row {
                    variant: name,
                    k,
                    tokens: n,
                    secs: best[vi],
                    differ: differ[vi],
                    outputs: reference.len(),
                });
            }
        }
    }
    Ok(out)
}

/// One shape of [`run_one`]: a weight `[k, m]` (two of them, gate and up, with `glu`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OneShape {
    pub k: usize,
    pub m: usize,
    /// A SwiGLU of two `[k, m]` weights ([`super::swiglu_one`] against ggml's fused pair).
    pub glu: bool,
    /// The router op instead ([`crate::model::core::router_mv::router_mv`], top 8, its BF16
    /// weight `[k, m]`), timed against [`super::mul_mat_one`] of the same weight.
    pub router: bool,
}

impl std::str::FromStr for OneShape {
    type Err = String;

    /// `KxM`, `KxM:glu` or `KxM:router`.
    fn from_str(s: &str) -> Result<Self, String> {
        let (dims, kind) = s.split_once(':').unwrap_or((s, ""));
        let (k, m) = dims
            .split_once('x')
            .ok_or_else(|| format!("{s}: KxM[:glu|:router]"))?;
        let num = |v: &str| v.trim().parse::<usize>().map_err(|e| format!("{s}: {e}"));
        Ok(Self {
            k: num(k)?,
            m: num(m)?,
            glu: kind == "glu",
            router: kind == "router",
        })
    }
}

/// One variant of [`run_one`] at one shape.
#[derive(Clone, Debug)]
pub struct OneRow {
    pub shape: OneShape,
    /// `ggml`, `one` (the launch's rows a CTA), `one/R` (R rows a CTA), or `router_mv`.
    pub variant: String,
    /// Best mean time per layer over the rounds (seconds), from captured stage graphs.
    pub secs: f64,
    /// Weight bytes a layer reads.
    pub bytes: usize,
    /// Output values whose bits differ from ggml's (the router: from `one`'s logits).
    pub differ: usize,
    pub outputs: usize,
}

/// One token's BF16 matvecs (#1242): ggml's `mul_mat_vec_f` (with the GLU: its fused pair)
/// against [`super::mul_mat_one`] / [`super::swiglu_one`] at the launch's rows a CTA and at
/// each of `rpcs`, every output checked for ggml's bits, each timed per layer as a captured
/// stage graph of `layers` layers (each with its own weights, so the reads stream from memory).
/// Needs stage graphs on (`GGML_CUDA_DISABLE_GRAPHS` set before CUDA starts).
pub fn run_one(
    gpu: &mut Backend,
    shapes: &[OneShape],
    rpcs: &[i32],
    min_layer_bytes: usize,
    rounds: usize,
) -> Result<Vec<OneRow>, String> {
    crate::ggml::stage_graph::set_safe_ops(crate::model::core::stage_ops::capture_safe);
    crate::ggml::stage_graph::set_enabled(true);
    let mut out = Vec::new();
    for &sh in shapes {
        let nw = if sh.glu { 2 } else { 1 };
        let bytes = nw * sh.k * sh.m * 2;
        // Enough layers that a graph reads `min_layer_bytes`, at least 8.
        let layers = min_layer_bytes.div_ceil(bytes).clamp(8, 1024);
        let wctx = Context::new(nw * layers + 2, 0);
        let ws: Vec<Vec<Tensor<'_>>> = (0..layers)
            .map(|_| {
                (0..nw)
                    .map(|_| wctx.new_tensor(types::BF16, &[sh.k as i64, sh.m as i64]))
                    .collect()
            })
            .collect();
        wctx.alloc_tensors(gpu.buffer_type())
            .map_err(|e| e.to_string())?;
        for (l, lw) in ws.iter().enumerate() {
            for (i, w) in lw.iter().enumerate() {
                let v: Vec<f32> = noise(sh.k * sh.m, (1 + 7 * l + i) as u64)
                    .iter()
                    .map(|v| v * 0.04)
                    .collect();
                w.set_bytes(&bf16_bytes(&v));
            }
        }
        // Variants: (name, rows a CTA for the op; -1 ggml, -2 router_mv).
        let mut variants: Vec<(String, i32)> = vec![
            (
                if sh.router {
                    "one".into()
                } else {
                    "ggml".into()
                },
                if sh.router { 0 } else { -1 },
            ),
            (
                if sh.router {
                    "router_mv".into()
                } else {
                    "one".into()
                },
                if sh.router { -2 } else { 0 },
            ),
        ];
        if !sh.router {
            variants.extend(rpcs.iter().map(|&r| (format!("one/{r}"), r)));
        }
        let nodes = layers * 4 + 8;
        let ctxs: Vec<Context> = variants
            .iter()
            .map(|_| Context::new(nodes + 4, nodes + 4))
            .collect();
        let mut graphs = Vec::new();
        for (vi, ctx) in ctxs.iter().enumerate() {
            let x = ctx.new_tensor(types::F32, &[sh.k as i64, 1]).as_input();
            let mut graph = ctx.new_graph(nodes);
            let mut outs = Vec::new();
            let rpc = variants[vi].1;
            for (l, lw) in ws.iter().enumerate() {
                let y = match rpc {
                    -1 if sh.glu => ctx.swiglu_split(ctx.mul_mat(lw[0], x), ctx.mul_mat(lw[1], x)),
                    -1 => ctx.mul_mat(lw[0], x),
                    -2 => {
                        let (logits, _, wts) =
                            crate::model::core::router_mv::router_mv(ctx, lw[0], x, 8, l);
                        graph.expand(wts);
                        logits
                    }
                    _ if sh.glu => super::swiglu_one(ctx, lw[0], lw[1], x),
                    _ => super::mul_mat_one(ctx, &lw[..1], x)[0],
                };
                let y = y.as_output();
                graph.expand(y);
                outs.push(y);
            }
            ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                .map_err(|e| e.to_string())?;
            graphs.push((x, graph, outs));
        }
        let xs = noise(sh.k, 99);
        let mut best = vec![f64::MAX; variants.len()];
        let mut differ = vec![0usize; variants.len()];
        let mut reference: Vec<u32> = Vec::new();
        // Run 0 checks the bits (a direct run), run 1 captures, the rest replay the capture.
        for round in 0..rounds.max(1) + 2 {
            for k in 0..variants.len() {
                let vi = (k + round) % variants.len();
                let (x, graph, outs) = &graphs[vi];
                super::set_one_rpc(variants[vi].1.max(0));
                x.set_f32(&xs);
                let t = std::time::Instant::now();
                gpu.compute(graph)
                    .map_err(|e| format!("{}: {e}", variants[vi].0))?;
                let secs = t.elapsed().as_secs_f64();
                if round >= 2 {
                    best[vi] = best[vi].min(secs / layers as f64);
                }
                if round == 0 {
                    let got: Vec<u32> = outs
                        .iter()
                        .flat_map(|o| o.to_f32())
                        .map(f32::to_bits)
                        .collect();
                    if vi == 0 {
                        reference = got;
                    } else {
                        differ[vi] = got.iter().zip(&reference).filter(|(a, b)| a != b).count();
                    }
                }
            }
        }
        super::set_one_rpc(0);
        for (vi, (name, _)) in variants.iter().enumerate() {
            out.push(OneRow {
                shape: sh,
                variant: name.clone(),
                secs: best[vi],
                bytes,
                differ: differ[vi],
                outputs: reference.len(),
            });
        }
    }
    Ok(out)
}
