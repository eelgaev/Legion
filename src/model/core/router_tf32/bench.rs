//! The F32 router's prompt-step logits in isolation (#1402): ggml's matmul of the F32 router
//! (cuBLAS on CUDA, per grid cell with their concats where a grid is set: the reference bits) and
//! the op on its BF16 copy ([`super::mul_mat`] as the model takes it), timed; [`check`] compares
//! every logit's bits for each TF32 rounding and k slicing of the op ([`super::ROUND`], every
//! call size taken). Used by the hidden `legion router-tf32-bench` subcommand (a build tree's
//! binary on the GPU box).

use super::{force, force_shape, mul_mat, set_kslice, set_rounding};
use crate::ggml::{Backend, ComputeAllocator, Context, Graph, Tensor, types};
use crate::model::core::router_cells;

/// What [`run`] and [`check`] measure.
#[derive(Clone, Debug)]
pub struct Config {
    /// Values per expert row.
    pub k: usize,
    /// Experts.
    pub m: usize,
    /// Step sizes (tokens).
    pub cols: Vec<usize>,
    /// The grid (`--prompt-step-grid`; 0: none) the reference cuts its matmuls at.
    pub cell: usize,
    pub rounds: usize,
    /// The op's tile shape (0: its own pick; see [`force_shape`]).
    pub shape: i32,
}

impl Default for Config {
    /// Qwen4-35B-A3B's router, a 4,096-token cell and a 16,384-token step on that grid.
    fn default() -> Self {
        Self {
            k: 2048,
            m: 256,
            cols: vec![4096, 16384],
            cell: 4096,
            rounds: 10,
            shape: 0,
        }
    }
}

/// One step size in [`run`]: best time of ggml's nodes and of the op (seconds).
#[derive(Clone, Debug)]
pub struct Row {
    pub cols: usize,
    pub ggml_secs: f64,
    pub op_secs: f64,
}

/// One step size and rounding in [`check`]: logits whose bits differ from ggml's of the cases
/// (inputs) compared.
#[derive(Clone, Debug)]
pub struct Check {
    pub cols: usize,
    pub round: i32,
    pub kslice: i32,
    pub cases: usize,
    pub logits: usize,
    pub differing: usize,
}

/// Deterministic values in [-amp, amp), each exact in BF16 when `bf16`.
fn noise(n: usize, seed: u64, amp: f32, bf16: bool) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let v = amp * ((x >> 40) as f32 / (1u64 << 23) as f32 - 1.0);
            if bf16 {
                f32::from_bits(v.to_bits() & 0xffff_0000)
            } else {
                v
            }
        })
        .collect()
}

/// The router as F32 and as its BF16 copy in `gpu`'s memory.
fn weights<'w>(wctx: &'w Context, gpu: &Backend, cfg: &Config) -> Result<[Tensor<'w>; 2], String> {
    let (k, m) = (cfg.k as i64, cfg.m as i64);
    let wf = wctx.new_tensor(types::F32, &[k, m]);
    let wb = wctx.new_tensor(types::BF16, &[k, m]);
    wctx.alloc_tensors(gpu.buffer_type())
        .map_err(|e| e.to_string())?;
    let v = noise(cfg.k * cfg.m, 11, 0.08, true);
    wf.set_f32(&v);
    let bytes: Vec<u8> = v
        .iter()
        .flat_map(|f| ((f.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    wb.set_bytes(&bytes);
    Ok([wf, wb])
}

/// ggml's logits (`op` false: the F32 router's matmul, per grid cell) or the op's for `x`.
fn logits<'a>(
    ctx: &'a Context,
    w: [Tensor<'a>; 2],
    x: Tensor<'a>,
    op: bool,
) -> Result<Tensor<'a>, String> {
    let mm = |t: Tensor<'a>| Ok::<_, String>(ctx.mul_mat(w[0], t));
    if op {
        mul_mat(ctx, w[1], x, mm)?.ok_or_else(|| "the op does not take this router".to_string())
    } else {
        router_cells::mul_mat(ctx, x, mm)
    }
}

fn setup(cfg: &Config, all: bool) -> Result<(), String> {
    if !super::device_supported() {
        return Err("this GPU does not run the op (compute capability 8.0+)".into());
    }
    router_cells::set_router_cell(cfg.cell);
    force(all);
    force_shape(cfg.shape);
    Ok(())
}

/// ggml's logits and the op's for every step size of `cfg` on `gpu`, taking turns within a
/// round; the best round counts.
pub fn run(gpu: &mut Backend, cfg: &Config) -> Result<Vec<Row>, String> {
    setup(cfg, false)?;
    let wctx = Context::new(2, 0);
    let w = weights(&wctx, gpu, cfg)?;
    // The model's default: the op only after the live check against this cuBLAS passed.
    let cctx = Context::new(64, 64);
    super::check_cublas(&cctx, std::slice::from_mut(gpu), w[1], |t| {
        Ok::<_, String>(cctx.mul_mat(w[0], t))
    });
    let mut out = Vec::new();
    for &n in &cfg.cols {
        let ctxs = [Context::new(256, 256), Context::new(256, 256)];
        let mut graphs: Vec<(Tensor<'_>, Graph<'_>)> = Vec::new();
        for (i, ctx) in ctxs.iter().enumerate() {
            let x = ctx
                .new_tensor(types::F32, &[cfg.k as i64, n as i64])
                .as_input();
            let l = logits(ctx, w, x, i == 1)?;
            let mut g = ctx.new_graph(256);
            g.expand(l.as_output());
            graphs.push((x, g));
        }
        let xs = noise(cfg.k * n, 5, 2.0, false);
        for (ctx, (x, g)) in ctxs.iter().zip(&graphs) {
            ctx.alloc_graph(g, ComputeAllocator::new(gpu.buffer_type()))
                .map_err(|e| e.to_string())?;
            x.set_f32(&xs);
        }
        let mut best = [f64::MAX; 2];
        for round in 0..=cfg.rounds {
            for (i, (_, g)) in graphs.iter().enumerate() {
                let t = std::time::Instant::now();
                gpu.compute(g)
                    .map_err(|e| format!("{n} cols {}: {e}", ["ggml", "op"][i]))?;
                if round > 0 {
                    best[i] = best[i].min(t.elapsed().as_secs_f64());
                }
            }
        }
        out.push(Row {
            cols: n,
            ggml_secs: best[0],
            op_secs: best[1],
        });
    }
    force(false);
    Ok(out)
}

/// The op's logits against ggml's in one graph, for every step size of `cfg` and every TF32
/// rounding on `gpu`: inputs of two sizes, and hidden-state-like ones (a few large values).
pub fn check(gpu: &mut Backend, cfg: &Config) -> Result<Vec<Check>, String> {
    setup(cfg, true)?;
    let wctx = Context::new(2, 0);
    let w = weights(&wctx, gpu, cfg)?;
    let mut out = Vec::new();
    for &n in &cfg.cols {
        // Every rounding, as one chain and in slices of 352 (cuBLAS's 6-way split-K of k =
        // 2,048), 512 and 1,024.
        let orders = (0..3).flat_map(|r| [0, 352, 512, 1024].map(|k| (r, k)));
        for (round, kslice) in orders {
            set_rounding(round);
            set_kslice(kslice);
            let ctx = Context::new(256, 256);
            let x = ctx
                .new_tensor(types::F32, &[cfg.k as i64, n as i64])
                .as_input();
            let outs =
                [logits(&ctx, w, x, false)?, logits(&ctx, w, x, true)?].map(|t| t.as_output());
            let mut graph = ctx.new_graph(256);
            for t in outs {
                graph.expand(t);
            }
            ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                .map_err(|e| e.to_string())?;
            let mut c = Check {
                cols: n,
                round,
                kslice,
                cases: 0,
                logits: 0,
                differing: 0,
            };
            for (seed, amp) in [(21u64, 1.0f32), (22, 30.0), (23, 0.0)] {
                let mut xs = noise(cfg.k * n, seed + n as u64, amp.max(1.0), false);
                if amp == 0.0 {
                    // A few outliers per token, as hidden states have.
                    for (i, v) in xs.iter_mut().enumerate() {
                        if i % 509 == 7 {
                            *v *= 300.0;
                        }
                    }
                }
                x.set_f32(&xs);
                gpu.compute(&graph).map_err(|e| format!("{n} cols: {e}"))?;
                let (r, o) = (outs[0].to_f32(), outs[1].to_f32());
                c.logits += r.len();
                c.differing += r
                    .iter()
                    .zip(&o)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count();
                c.cases += 1;
            }
            out.push(c);
        }
    }
    set_rounding(super::ROUND);
    set_kslice(0);
    force(false);
    Ok(out)
}
