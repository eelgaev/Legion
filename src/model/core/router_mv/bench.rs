//! The router op in isolation (#1242): per layer a BF16 router weight `[k, n_expert]` (the
//! copy [`super::fits`] takes) and, behind it, a BF16 `[k, 512]` matvec of the same input (as a
//! shared expert's projection follows the router in a decode step), once as ggml's two
//! `mul_mat`s (`mul_mat_vec_f`: the logits alone, no selection) and once as the op and ggml's
//! matmul, with the op's kernel as before #1242 (`late`) and as now (`early`). Every logit is
//! checked for ggml's bits and the two kernels' ids and weights against each other; each graph
//! is timed per layer as a captured stage graph. Used by `legion gdn-bench --router`.

use crate::ggml::{Backend, ComputeAllocator, Context, Tensor, types};

/// One router shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub k: usize,
    pub n_expert: usize,
    pub top: usize,
}

/// One variant at one shape.
#[derive(Clone, Debug)]
pub struct Row {
    pub shape: Shape,
    /// `ggml` (logits only), `late` or `early`.
    pub variant: &'static str,
    /// Best mean time per layer over the rounds (seconds).
    pub secs: f64,
    /// Logits whose bits differ from ggml's, plus ids and weights that differ from `late`'s.
    pub differ: usize,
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

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|f| ((f.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

const VARIANTS: [&str; 3] = ["ggml", "late", "early"];

/// The variants at every shape, `layers` layers a graph (each with its own weights), the best
/// of `rounds` replays. Needs stage graphs on (`GGML_CUDA_DISABLE_GRAPHS` set before CUDA).
pub fn run(
    gpu: &mut Backend,
    shapes: &[Shape],
    layers: usize,
    rounds: usize,
) -> Result<Vec<Row>, String> {
    if !(1..super::SLOTS).contains(&layers) {
        return Err(format!("layers: 1 to {}", super::SLOTS - 1));
    }
    crate::ggml::stage_graph::set_safe_ops(crate::model::core::stage_ops::capture_safe);
    crate::ggml::stage_graph::set_enabled(true);
    let mut out = Vec::new();
    for &sh in shapes {
        let (k, ne) = (sh.k as i64, sh.n_expert as i64);
        let wctx = Context::new(2 * layers + 2, 0);
        let ws: Vec<(Tensor<'_>, Tensor<'_>)> = (0..layers)
            .map(|_| {
                (
                    wctx.new_tensor(types::BF16, &[k, ne]),
                    wctx.new_tensor(types::BF16, &[k, 512]),
                )
            })
            .collect();
        wctx.alloc_tensors(gpu.buffer_type())
            .map_err(|e| e.to_string())?;
        for (l, (w, w2)) in ws.iter().enumerate() {
            let v: Vec<f32> = noise(sh.k * sh.n_expert, 1 + 2 * l as u64);
            w.set_bytes(&bf16_bytes(&v.iter().map(|v| v * 0.04).collect::<Vec<_>>()));
            let v: Vec<f32> = noise(sh.k * 512, 2 + 2 * l as u64);
            w2.set_bytes(&bf16_bytes(&v.iter().map(|v| v * 0.04).collect::<Vec<_>>()));
        }
        let nodes = layers * 6 + 8;
        let ctxs = [(); 3].map(|_| Context::new(nodes + 4, nodes + 4));
        let mut graphs = Vec::new();
        for (vi, ctx) in ctxs.iter().enumerate() {
            let x = ctx.new_tensor(types::F32, &[k, 1]).as_input();
            if vi > 0 && !super::fits(ws[0].0, x, sh.top as i64) {
                return Err(format!("router_mv does not take {sh:?}"));
            }
            let mut graph = ctx.new_graph(nodes);
            // Per layer: the logits, then (the op) the ids and weights.
            let mut outs: Vec<(Tensor<'_>, Option<(Tensor<'_>, Tensor<'_>)>)> = Vec::new();
            for (l, &(w, w2)) in ws.iter().enumerate() {
                let sel = if vi == 0 {
                    (ctx.mul_mat(w, x), None)
                } else {
                    let (lg, ids, wts) = super::router_mv(ctx, w, x, sh.top as i64, l);
                    (lg, Some((ids.as_output(), wts.as_output())))
                };
                let lg = sel.0.as_output();
                graph.expand(lg);
                if let Some((ids, wts)) = sel.1 {
                    graph.expand(ids);
                    graph.expand(wts);
                }
                graph.expand(ctx.mul_mat(w2, x).as_output());
                outs.push((lg, sel.1));
            }
            ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                .map_err(|e| e.to_string())?;
            graphs.push((x, graph, outs));
        }
        let xs = noise(sh.k, 99);
        let mut best = [f64::MAX; 3];
        let mut differ = [0usize; 3];
        let mut logits_ref: Vec<u32> = Vec::new();
        let mut sel_ref: Vec<u32> = Vec::new();
        // Run 0 checks the bits (a direct run), run 1 captures, the rest replay the capture.
        for round in 0..rounds.max(1) + 2 {
            for j in 0..3 {
                let vi = (j + round) % 3;
                let (x, graph, outs) = &graphs[vi];
                super::set_router_mv_early(vi != 1);
                x.set_f32(&xs);
                let t = std::time::Instant::now();
                gpu.compute(graph)
                    .map_err(|e| format!("{}: {e}", VARIANTS[vi]))?;
                let secs = t.elapsed().as_secs_f64();
                if round >= 2 {
                    best[vi] = best[vi].min(secs / layers as f64);
                }
                if round == 0 {
                    let logits: Vec<u32> = outs
                        .iter()
                        .flat_map(|o| o.0.to_f32())
                        .map(f32::to_bits)
                        .collect();
                    let sel: Vec<u32> = outs
                        .iter()
                        .filter_map(|o| o.1)
                        .flat_map(|(ids, wts)| {
                            let ids: Vec<u32> = ids
                                .bytes()
                                .chunks(4)
                                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect();
                            ids.into_iter()
                                .chain(wts.to_f32().into_iter().map(f32::to_bits))
                        })
                        .collect();
                    if vi == 0 {
                        logits_ref = logits;
                    } else {
                        differ[vi] = logits
                            .iter()
                            .zip(&logits_ref)
                            .filter(|(a, b)| a != b)
                            .count();
                        if vi == 1 {
                            sel_ref = sel;
                        } else {
                            differ[vi] += sel.iter().zip(&sel_ref).filter(|(a, b)| a != b).count();
                        }
                    }
                }
            }
        }
        super::set_router_mv_early(true);
        for (vi, name) in VARIANTS.iter().enumerate() {
            out.push(Row {
                shape: sh,
                variant: name,
                secs: best[vi],
                differ: differ[vi],
            });
        }
    }
    Ok(out)
}
