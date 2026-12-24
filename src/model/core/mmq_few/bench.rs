//! The op in isolation (#1414): NemoChonk's routed expert matmuls (MXFP4 up 768 -> 4096, down
//! 4096 -> 768, 512 experts, 10 used) and Q8_0 / Q4_K stacks at few-token steps on one GPU, ggml's
//! `mul_mat_id` against [`super::mul_mat_id`]. Times both and measures each one's error against an
//! f32 reference of the same quantized weights. Used by the hidden `legion mmq-few-bench`
//! subcommand (a build tree's binary on the GPU box).

use crate::ggml::{Backend, ComputeAllocator, Context, Tensor, quantize, types};

/// One op shape.
#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub name: &'static str,
    pub ty: u32,
    pub k: usize,
    pub rows: usize,
    /// One activation column per token (gate, up); else one per pair (down).
    pub shared_x: bool,
}

pub const CASES: [Case; 4] = [
    Case {
        name: "up MXFP4",
        ty: types::MXFP4,
        k: 768,
        rows: 4096,
        shared_x: true,
    },
    Case {
        name: "down MXFP4",
        ty: types::MXFP4,
        k: 4096,
        rows: 768,
        shared_x: false,
    },
    Case {
        name: "up Q8_0",
        ty: types::Q8_0,
        k: 2048,
        rows: 768,
        shared_x: true,
    },
    Case {
        name: "up Q4_K",
        ty: types::Q4_K,
        k: 2048,
        rows: 768,
        shared_x: true,
    },
];

/// What [`run`] measures.
#[derive(Clone, Debug)]
pub struct Config {
    pub n_expert: usize,
    pub n_used: usize,
    /// Distinct experts quantized (the stack repeats them; the addresses differ).
    pub distinct: usize,
    /// Copies of the stacks a timed graph holds (each op reads other memory than the last).
    pub layers: usize,
    pub toks: Vec<usize>,
    /// Id sets per round.
    pub sets: usize,
    pub rounds: usize,
    /// Case names to run (all when empty).
    pub cases: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            n_expert: 512,
            n_used: 10,
            distinct: 32,
            layers: 4,
            toks: vec![2, 4, 8, 12, 16, 24],
            sets: 4,
            rounds: 5,
            cases: Vec::new(),
        }
    }
}

/// One case at one step size.
#[derive(Clone, Debug)]
pub struct Row {
    pub case: &'static str,
    pub n_tok: usize,
    /// Best mean time per op over the rounds: ggml, the op (seconds).
    pub secs: [f64; 2],
    /// RMS error against the f32 reference over the reference's RMS: ggml, the op.
    pub err: [f64; 2],
    /// Mean bytes of the distinct experts an op reads (the floor of what it must stream).
    pub bytes: f64,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Distinct ids per token; tokens share about half of their experts with the token before (decode
/// sequences of one conversation pick alike).
fn ids(n_used: usize, n_tok: usize, n_expert: usize, seed: u64) -> Vec<i32> {
    let mut rng = Rng(seed | 1);
    let mut out: Vec<i32> = Vec::new();
    for t in 0..n_tok {
        let mut chosen: Vec<i32> = Vec::new();
        while chosen.len() < n_used {
            let e = if t > 0 && chosen.len() < n_used / 2 {
                out[(t - 1) * n_used + chosen.len()]
            } else {
                (rng.next() % n_expert as u64) as i32
            };
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        out.extend(chosen);
    }
    out
}

/// Every case at every step size of `cfg` on `gpu`; the two take turns within a round, the best
/// round counts.
pub fn run(gpu: &mut Backend, cfg: &Config) -> Result<Vec<Row>, String> {
    let mut rows = Vec::new();
    for c in CASES {
        if !cfg.cases.is_empty() && !cfg.cases.iter().any(|n| c.name.contains(n.as_str())) {
            continue;
        }
        let mut rng = Rng(7);
        let w: Vec<f32> = (0..c.k * c.rows * cfg.distinct)
            .map(|_| rng.f32() * 0.05)
            .collect();
        let q = quantize(c.ty, &w, c.k);
        let per = q.len() / cfg.distinct;
        let stack: Vec<u8> = (0..cfg.n_expert)
            .flat_map(|e| q[(e % cfg.distinct) * per..][..per].iter().copied())
            .collect();
        // The f32 reference's weights: the quantized ones dequantized.
        let row_bytes = crate::ggml::row_size(c.ty, c.k);
        let deq: Vec<Vec<f32>> = (0..cfg.distinct)
            .map(|d| {
                (0..c.rows)
                    .flat_map(|r| {
                        crate::ggml::dequantize(
                            c.ty,
                            &q[d * per + r * row_bytes..][..row_bytes],
                            c.k,
                        )
                    })
                    .collect()
            })
            .collect();
        for &n_tok in &cfg.toks {
            rows.push(case(gpu, cfg, c, &stack, &deq, n_tok)?);
        }
    }
    Ok(rows)
}

struct Built<'a> {
    xt: Tensor<'a>,
    its: Vec<Tensor<'a>>,
    outs: Vec<Tensor<'a>>,
}

fn case(
    gpu: &mut Backend,
    cfg: &Config,
    c: Case,
    stack: &[u8],
    deq: &[Vec<f32>],
    n_tok: usize,
) -> Result<Row, String> {
    let (layers, n_used, n_expert) = (cfg.layers, cfg.n_used, cfg.n_expert);
    let weights = Context::new(layers, 0);
    let shape = [c.k as i64, c.rows as i64, n_expert as i64];
    let ws: Vec<_> = (0..layers)
        .map(|_| weights.new_tensor(c.ty, &shape))
        .collect();
    weights
        .alloc_tensors(gpu.buffer_type())
        .map_err(|e| e.to_string())?;
    for w in &ws {
        w.set_bytes(stack);
    }
    let n_x = if c.shared_x { 1 } else { n_used };
    let mut rng = Rng(11 + n_tok as u64);
    let x: Vec<f32> = (0..c.k * n_x * n_tok).map(|_| rng.f32()).collect();
    let ctxs = [
        Context::new(1 + 8 * layers, 16 * layers + 8),
        Context::new(1 + 8 * layers, 16 * layers + 8),
    ];
    let mut built = Vec::new();
    let mut graphs = Vec::new();
    for (m, ctx) in ctxs.iter().enumerate() {
        let xt = ctx.new_tensor(types::F32, &[c.k as i64, n_x as i64, n_tok as i64]);
        let its: Vec<_> = (0..layers)
            .map(|_| ctx.new_tensor(types::I32, &[n_used as i64, n_tok as i64]))
            .collect();
        ctx.alloc_tensors(gpu.buffer_type())
            .map_err(|e| e.to_string())?;
        xt.set_f32(&x);
        let outs: Vec<_> = ws
            .iter()
            .zip(&its)
            .map(|(&w, &it)| {
                if m == 0 {
                    ctx.mul_mat_id(w, xt, it)
                } else {
                    super::mul_mat_id(ctx, w, xt, it)
                }
            })
            .collect();
        let mut graph = ctx.new_graph(16 * layers + 8);
        for o in &outs {
            graph.expand(*o);
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .map_err(|e| e.to_string())?;
        built.push(Built { xt, its, outs });
        graphs.push(graph);
    }
    let sets: Vec<Vec<Vec<i32>>> = (0..cfg.sets as u64)
        .map(|i| {
            (0..layers as u64)
                .map(|l| ids(n_used, n_tok, n_expert, 100 + 16 * i + l))
                .collect()
        })
        .collect();
    let expert_bytes = stack.len() as f64 / n_expert as f64;
    let distinct: usize = sets
        .iter()
        .flatten()
        .map(|ids| {
            let mut e = ids.clone();
            e.sort_unstable();
            e.dedup();
            e.len()
        })
        .sum();
    let bytes = distinct as f64 * expert_bytes / (sets.len() * layers) as f64;
    // The f32 reference of set 0, layer 0.
    let reference: Vec<f32> = {
        let ids0 = &sets[0][0];
        let mut out = Vec::with_capacity(n_tok * n_used * c.rows);
        for t in 0..n_tok {
            for j in 0..n_used {
                let e = ids0[t * n_used + j] as usize % cfg.distinct;
                let w = &deq[e];
                let xj = if c.shared_x { 0 } else { j };
                let xr = &x[(t * n_x + xj) * c.k..][..c.k];
                for r in 0..c.rows {
                    let row = &w[r * c.k..][..c.k];
                    out.push(row.iter().zip(xr).map(|(a, b)| a * b).sum::<f32>());
                }
            }
        }
        out
    };
    let rel = |got: &[f32]| {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (g, r) in got.iter().zip(&reference) {
            num += ((g - r) as f64).powi(2);
            den += (*r as f64).powi(2);
        }
        (num / den.max(1e-30)).sqrt()
    };
    let mut best = [f64::MAX; 2];
    let mut err = [0.0; 2];
    for round in 0..=cfg.rounds {
        let mut total = [0.0; 2];
        for (si, set) in sets.iter().enumerate() {
            for m in 0..2 {
                let b = &built[m];
                b.xt.set_f32(&x);
                for (it, ids) in b.its.iter().zip(set) {
                    it.set_i32(ids);
                }
                let t = std::time::Instant::now();
                gpu.compute(&graphs[m]).map_err(|e| e.to_string())?;
                total[m] += t.elapsed().as_secs_f64();
                if round == 0 && si == 0 {
                    err[m] = rel(&b.outs[0].to_f32());
                }
            }
        }
        // Round 0 is the warm-up and the check.
        if round > 0 {
            for m in 0..2 {
                best[m] = best[m].min(total[m] / (sets.len() * layers) as f64);
            }
        }
    }
    Ok(Row {
        case: c.name,
        n_tok,
        secs: best,
        err,
        bytes,
    })
}

/// NemoChonk's Q8_0 dense projections (`k`, `rows`): attention q, a DeltaProduct layer's k, the
/// shared expert's up and down.
pub const DENSE_CASES: [(&str, usize, usize); 4] = [
    ("q 3072", 3072, 3072),
    ("k 9216", 3072, 9216),
    ("shexp up", 3072, 4096),
    ("shexp dn", 4096, 3072),
];

/// One dense case at one step size, and its activation checks.
#[derive(Clone, Debug)]
pub struct DenseRow {
    pub row: Row,
    /// The clamped squared ReLU's one node over ggml's matmul has the bits of ggml's five nodes.
    pub act_node_bits: bool,
    /// The op with the activation folded in has the bits of the op then the one node.
    pub act_fold_bits: bool,
}

/// Every dense case at every step size of `cfg` on `gpu`: ggml's `mul_mat` against
/// [`super::mul_mat`], timed as [`run`] times the expert cases.
pub fn run_dense(gpu: &mut Backend, cfg: &Config) -> Result<Vec<DenseRow>, String> {
    let mut out = Vec::new();
    for (name, k, rows) in DENSE_CASES {
        if !cfg.cases.is_empty() && !cfg.cases.iter().any(|n| name.contains(n.as_str())) {
            continue;
        }
        let mut rng = Rng(5);
        let w: Vec<f32> = (0..k * rows).map(|_| rng.f32() * 0.05).collect();
        let q = quantize(types::Q8_0, &w, k);
        let row_bytes = crate::ggml::row_size(types::Q8_0, k);
        let deq: Vec<f32> = (0..rows)
            .flat_map(|r| crate::ggml::dequantize(types::Q8_0, &q[r * row_bytes..][..row_bytes], k))
            .collect();
        for &n_tok in &cfg.toks {
            out.push(dense_case(gpu, cfg, name, (k, rows), &q, &deq, n_tok)?);
        }
    }
    Ok(out)
}

fn dense_case(
    gpu: &mut Backend,
    cfg: &Config,
    name: &'static str,
    (k, rows): (usize, usize),
    q: &[u8],
    deq: &[f32],
    n_tok: usize,
) -> Result<DenseRow, String> {
    use crate::model::nemochonk::act;
    let layers = cfg.layers;
    let weights = Context::new(layers, 0);
    let ws: Vec<_> = (0..layers)
        .map(|_| weights.new_tensor(types::Q8_0, &[k as i64, rows as i64]))
        .collect();
    weights
        .alloc_tensors(gpu.buffer_type())
        .map_err(|e| e.to_string())?;
    for w in &ws {
        w.set_bytes(q);
    }
    let mut rng = Rng(13 + n_tok as u64);
    // Activations of a few units, so the clamp's tanh sees values past c.
    let x: Vec<f32> = (0..k * n_tok).map(|_| rng.f32() * 8.0).collect();
    let (c, inv) = (16.0f32, 1.0f32 / 16.0);
    let ctxs = [
        Context::new(1 + 8 * layers, 16 * layers + 8),
        Context::new(1 + 8 * layers, 16 * layers + 8),
    ];
    let mut graphs = Vec::new();
    let mut xs = Vec::new();
    let mut firsts = Vec::new();
    for (m, ctx) in ctxs.iter().enumerate() {
        let xt = ctx.new_tensor(types::F32, &[k as i64, n_tok as i64]);
        ctx.alloc_tensors(gpu.buffer_type())
            .map_err(|e| e.to_string())?;
        xt.set_f32(&x);
        let outs: Vec<_> = ws
            .iter()
            .map(|&w| {
                if m == 0 {
                    ctx.mul_mat(w, xt)
                } else {
                    super::mul_mat(ctx, w, xt)
                }
            })
            .collect();
        let mut graph = ctx.new_graph(16 * layers + 8);
        for o in &outs {
            graph.expand(*o);
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .map_err(|e| e.to_string())?;
        graphs.push(graph);
        xs.push(xt);
        firsts.push(outs[0]);
    }
    // The activation checks on the first weight, graphs of their own: ggml's five nodes against
    // the one node over ggml's matmul; the one node over the op against the op with it folded in.
    let mut check = |m: usize| -> Result<bool, String> {
        let ctx = Context::new(16, 32);
        let xt = ctx.new_tensor(types::F32, &[k as i64, n_tok as i64]);
        ctx.alloc_tensors(gpu.buffer_type())
            .map_err(|e| e.to_string())?;
        xt.set_f32(&x);
        let (a, b) = if m == 0 {
            let base = ctx.mul_mat(ws[0], xt);
            let five = ctx.sqr(ctx.relu(ctx.scale(ctx.tanh(ctx.scale(base, inv)), c)));
            (five, act::relu_clamp_sqr(&ctx, base, inv, c))
        } else {
            let base = super::mul_mat(&ctx, ws[0], xt);
            let folded = super::mul_mat(&ctx, ws[0], xt);
            assert!(super::fuse_relu_clamp_sqr(folded, inv, c));
            (act::relu_clamp_sqr(&ctx, base, inv, c), folded)
        };
        let mut graph = ctx.new_graph(32);
        graph.expand(a);
        graph.expand(b);
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .map_err(|e| e.to_string())?;
        gpu.compute(&graph).map_err(|e| e.to_string())?;
        let (a, b) = (a.to_f32(), b.to_f32());
        Ok(a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()))
    };
    let node_bits = check(0)?;
    let fold_bits = check(1)?;
    let reference: Vec<f32> = (0..n_tok)
        .flat_map(|t| {
            let xr = &x[t * k..][..k];
            (0..rows).map(move |r| {
                deq[r * k..][..k]
                    .iter()
                    .zip(xr)
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
            })
        })
        .collect();
    let rel = |got: &[f32]| {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (g, r) in got.iter().zip(&reference) {
            num += ((g - r) as f64).powi(2);
            den += (*r as f64).powi(2);
        }
        (num / den.max(1e-30)).sqrt()
    };
    let mut best = [f64::MAX; 2];
    let mut err = [0.0; 2];
    for round in 0..=cfg.rounds {
        for m in 0..2 {
            xs[m].set_f32(&x);
            let t = std::time::Instant::now();
            gpu.compute(&graphs[m]).map_err(|e| e.to_string())?;
            let dt = t.elapsed().as_secs_f64() / layers as f64;
            if round == 0 {
                err[m] = rel(&firsts[m].to_f32());
            } else {
                best[m] = best[m].min(dt);
            }
        }
    }
    Ok(DenseRow {
        row: Row {
            case: name,
            n_tok,
            secs: best,
            err,
            bytes: q.len() as f64,
        },
        act_node_bits: node_bits,
        act_fold_bits: fold_bits,
    })
}
