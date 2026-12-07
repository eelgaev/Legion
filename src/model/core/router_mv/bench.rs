//! The router op in isolation (#1242, #1265): per layer a BF16 router weight `[k, n_expert]` (the
//! copy [`super::fits`] takes) and, behind it, a BF16 `[k, 512]` matvec of the same input (as a
//! shared expert's projection follows the router in a decode step), once as ggml's two
//! `mul_mat`s (`mul_mat_vec_f`: the logits alone, no selection) and once per kernel variant as
//! the op and ggml's matmul. Checks, over 1-3 tokens and several inputs, every logit against
//! ggml's bits, the ids against a CPU top-k of those logits (descending, ties to the lower id),
//! and every variant's ids and weights against the first's; a quarter of the layers have
//! distinct rows, the rest repeat rows (pairs, 7 rows, 64 rows) so that logits tie within and
//! across lanes. Times each graph of one token per layer as a captured stage graph. Used by
//! `legion gdn-bench --router`.

use crate::ggml::{Backend, ComputeAllocator, Context, Tensor, types};

/// One router shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub k: usize,
    pub n_expert: usize,
    pub top: usize,
}

/// A kernel variant ([`super::set_tune`]).
#[derive(Clone, Copy, Debug)]
pub struct Variant {
    pub name: &'static str,
    pub tune: i32,
    pub rows: i32,
    /// Whether its outputs are checked (diagnostic variants skip work).
    pub check: bool,
}

const fn v(name: &'static str, tune: i32, rows: i32, check: bool) -> Variant {
    Variant {
        name,
        tune,
        rows,
        check,
    }
}

/// The op's variants; the first is the reference for ids and weights.
pub const VARIANTS: &[Variant] = &[
    v("old", 0, 1, true),
    v("keys.sync.mb6", 2 | 4 | 64, 1, true),
    v("keys.sync.mb6.early", 2 | 4 | 8 | 64, 1, true),
    v("ballot.sync.mb6.early", 3 | 4 | 8 | 64, 1, true),
    v("keys.acqrel.mb6.early", 2 | 128 | 8 | 64, 1, true),
    v("ballot.acqrel.mb6.early", 3 | 128 | 8 | 64, 1, true),
    v("ballot.acqrel.mb6", 3 | 128 | 64, 1, true),
    v("diag.nosel.sync.mb6", 4 | 16 | 64, 1, false),
    v("diag.nosel.acqrel.mb6", 128 | 16 | 64, 1, false),
    v("diag.nosync.mb6", 32 | 64, 1, false),
];

/// One variant (or `ggml`) at one shape.
#[derive(Clone, Debug)]
pub struct Row {
    pub shape: Shape,
    pub variant: &'static str,
    /// Best mean time per layer over the rounds (seconds).
    pub secs: f64,
    /// Logits whose bits differ from ggml's.
    pub logits_differ: usize,
    /// Ids that differ from the CPU top-k, plus ids and weights that differ from the reference
    /// variant's.
    pub sel_differ: usize,
    /// Tokens checked (rows of logits).
    pub checked: usize,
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

fn u32s(t: Tensor<'_>) -> Vec<u32> {
    t.bytes()
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Layer `l`'s router weight: distinct rows, or repeated ones (ties).
fn router_weight(k: usize, ne: usize, l: usize) -> Vec<f32> {
    let base = noise(k * ne, 1 + 2 * l as u64);
    let src = |e: usize| match l % 4 {
        0 => e,
        1 => e / 2 * 2,
        2 => e % 7,
        _ => e % 64,
    };
    let mut w = vec![0f32; k * ne];
    for e in 0..ne {
        let s = src(e);
        for c in 0..k {
            // Row 0's copies all zero in the 7-row layers.
            w[e * k + c] = if l % 4 == 2 && s == 0 {
                0.0
            } else {
                base[s * k + c] * 0.04
            };
        }
    }
    w
}

/// The `top` best of `row` (descending, ties to the lower id; -0 ties +0).
fn cpu_top(row: &[f32], top: usize) -> Vec<u32> {
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
    order[..top].iter().map(|&e| e as u32).collect()
}

type Outs<'a> = Vec<(Tensor<'a>, Option<(Tensor<'a>, Tensor<'a>)>)>;

/// The variants at every shape, `layers` layers a graph (each with its own weights), checked
/// over `inputs` inputs of 1-3 tokens, timed (one token) as the best of `rounds` replays. Needs
/// stage graphs on (`GGML_CUDA_DISABLE_GRAPHS` set before CUDA).
pub fn run(
    gpu: &mut Backend,
    shapes: &[Shape],
    layers: usize,
    rounds: usize,
    inputs: usize,
) -> Result<Vec<Row>, String> {
    if !(1..super::SLOTS).contains(&layers) {
        return Err(format!("layers: 1 to {}", super::SLOTS - 1));
    }
    crate::ggml::stage_graph::set_safe_ops(crate::model::core::stage_ops::capture_safe);
    crate::ggml::stage_graph::set_enabled(true);
    let nv = VARIANTS.len() + 1;
    let mut out = Vec::new();
    for &sh in shapes {
        let (k, ne, top) = (sh.k as i64, sh.n_expert as i64, sh.top);
        let wctx = Context::new(3 * layers + 2, 0);
        let ws: Vec<(Tensor<'_>, Tensor<'_>)> = (0..layers)
            .map(|_| {
                (
                    wctx.new_tensor(types::BF16, &[k, ne]),
                    wctx.new_tensor(types::BF16, &[k, 512]),
                )
            })
            .collect();
        // The routers' values as F32: ggml's reference for 2-3 tokens, where its BF16 matvec
        // sums otherwise than its F32 one (the op computes the F32 one from the BF16 copy).
        let wf: Vec<Tensor<'_>> = (0..layers)
            .map(|_| wctx.new_tensor(types::F32, &[k, ne]))
            .collect();
        wctx.alloc_tensors(gpu.buffer_type())
            .map_err(|e| e.to_string())?;
        for (l, (w, w2)) in ws.iter().enumerate() {
            let rw = bf16_bytes(&router_weight(sh.k, sh.n_expert, l));
            w.set_bytes(&rw);
            let rf: Vec<f32> = rw
                .chunks(2)
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                .collect();
            wf[l].set_f32(&rf);
            let v: Vec<f32> = noise(sh.k * 512, 2 + 2 * l as u64);
            w2.set_bytes(&bf16_bytes(&v.iter().map(|v| v * 0.04).collect::<Vec<_>>()));
        }
        let nodes = layers * 6 + 8;
        // Per token count, per variant (0: ggml): context, input, graph, outputs.
        let ctxs: Vec<Vec<Context>> = (0..3)
            .map(|_| {
                (0..nv)
                    .map(|_| Context::new(nodes + 4, nodes + 4))
                    .collect()
            })
            .collect();
        let mut graphs = Vec::new();
        for (nt, row) in ctxs.iter().enumerate() {
            let mut per = Vec::new();
            for (vi, ctx) in row.iter().enumerate() {
                let x = ctx.new_tensor(types::F32, &[k, nt as i64 + 1]).as_input();
                if vi > 0 && !super::fits(ws[0].0, x, top as i64) {
                    return Err(format!("router_mv does not take {sh:?}"));
                }
                let mut graph = ctx.new_graph(nodes);
                let mut outs: Outs<'_> = Vec::new();
                for (l, &(w, w2)) in ws.iter().enumerate() {
                    let sel = if vi == 0 {
                        // One token: ggml's BF16 matvec has the F32 one's bits (and is timed).
                        (ctx.mul_mat(if nt == 0 { w } else { wf[l] }, x), None)
                    } else {
                        let (lg, ids, wts) = super::router_mv(ctx, w, x, top as i64, l);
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
                per.push((x, graph, outs));
            }
            graphs.push(per);
        }
        let name = |vi: usize| {
            if vi == 0 {
                "ggml"
            } else {
                VARIANTS[vi - 1].name
            }
        };
        let set = |vi: usize| {
            if vi > 0 {
                super::set_tune(VARIANTS[vi - 1].tune, VARIANTS[vi - 1].rows);
            }
        };
        let mut logits_differ = vec![0usize; nv];
        let mut sel_differ = vec![0usize; nv];
        let mut checked = 0usize;
        // Checks: every input at 1-3 tokens.
        for (nt, per) in graphs.iter().enumerate() {
            for input in 0..inputs.max(1) {
                let xs = noise(sh.k * (nt + 1), 1000 + 10 * input as u64 + nt as u64);
                let mut logits_ref: Vec<u32> = Vec::new();
                let mut sel_ref: Vec<u32> = Vec::new();
                for vi in 0..nv {
                    if vi > 0 && !VARIANTS[vi - 1].check {
                        continue;
                    }
                    let (x, graph, outs) = &per[vi];
                    set(vi);
                    x.set_f32(&xs);
                    gpu.compute(graph)
                        .map_err(|e| format!("{}: {e}", name(vi)))?;
                    let logits: Vec<u32> = outs
                        .iter()
                        .flat_map(|o| o.0.to_f32())
                        .map(f32::to_bits)
                        .collect();
                    if vi == 0 {
                        checked += logits.len() / sh.n_expert;
                        logits_ref = logits;
                        continue;
                    }
                    logits_differ[vi] += logits
                        .iter()
                        .zip(&logits_ref)
                        .filter(|(a, b)| a != b)
                        .count();
                    let mut sel = Vec::new();
                    for (l, o) in outs.iter().enumerate() {
                        let (ids, wts) = o.1.expect("op outputs");
                        let ids = u32s(ids);
                        // The CPU top-k of ggml's logits of this layer, token by token.
                        for t in 0..=nt {
                            let off = (l * (nt + 1) + t) * sh.n_expert;
                            let row: Vec<f32> = logits_ref[off..off + sh.n_expert]
                                .iter()
                                .map(|&b| f32::from_bits(b))
                                .collect();
                            let want = cpu_top(&row, top);
                            sel_differ[vi] += ids[t * top..(t + 1) * top]
                                .iter()
                                .zip(&want)
                                .filter(|(a, b)| a != b)
                                .count();
                        }
                        sel.extend(ids);
                        sel.extend(wts.to_f32().into_iter().map(f32::to_bits));
                    }
                    if vi == 1 {
                        sel_ref = sel;
                    } else {
                        sel_differ[vi] += sel.iter().zip(&sel_ref).filter(|(a, b)| a != b).count();
                    }
                }
            }
        }
        // Times: one token; the first run captures, the rest replay.
        let xs = noise(sh.k, 99);
        let mut best = vec![f64::MAX; nv];
        for round in 0..rounds.max(1) + 1 {
            for j in 0..nv {
                let vi = (j + round) % nv;
                let (x, graph, _) = &graphs[0][vi];
                set(vi);
                x.set_f32(&xs);
                let t = std::time::Instant::now();
                gpu.compute(graph)
                    .map_err(|e| format!("{}: {e}", name(vi)))?;
                let secs = t.elapsed().as_secs_f64();
                if round >= 1 {
                    best[vi] = best[vi].min(secs / layers as f64);
                }
            }
        }
        super::set_tune(0, 1);
        for vi in 0..nv {
            out.push(Row {
                shape: sh,
                variant: name(vi),
                secs: best[vi],
                logits_differ: logits_differ[vi],
                sel_differ: sel_differ[vi],
                checked,
            });
        }
    }
    Ok(out)
}
