//! The mixer's combine-and-norm and down matmul of a prompt step with BF16 streams (#1183), timed
//! on one GPU: main's path (the norm writes `xnb`, ggml-cuda's cuBLAS GEMM reads it) against
//! the norm without `xnb` and [`super::mul_mat`] (each token tile, and the one chosen by step
//! size), and each norm alone, so the GEMMs' own times are the differences. Each timed graph
//! chains [`Config::copies`] mixers (each one's new streams the next one's) with down weights of
//! their own, as a step's layers. [`check`] compares the rebuilt B operand with `xnb` value for
//! value (one-hot down weights) and the output with cuBLAS's. Used by the hidden `legion
//! hc-down-bench` subcommand (a build tree's binary on the GPU box). Each of the kernels'
//! pipelines ([`super::PIPES`], #1392) is timed and checked as well: every one must give pipeline
//! 0's bits.

use super::super::hc_norm;
use super::{M, PIPES, force_nt, force_pipe, mul_mat};
use crate::ggml::{Backend, ComputeAllocator, Context, Graph, Tensor, types};
use crate::model::nvfp4_mm::bf16_bits;

/// What [`run`] and [`check`] measure.
#[derive(Clone, Debug)]
pub struct Config {
    /// Values per stream (qwen4exp: 2,560 in 4 streams).
    pub e: i64,
    /// Rows of the down weight (the rank: 320, or Qwen4-35B-A3B's 256).
    pub rank: i64,
    /// Tokens of the step.
    pub tokens: Vec<i64>,
    /// Mixers a graph chains, each with its own down weight.
    pub copies: usize,
    pub rounds: usize,
}

impl Default for Config {
    /// Qwen3.8-Flash-Next's mixer at prompt steps of 4,096 tokens and a tail step's 3,971.
    fn default() -> Self {
        Self {
            e: 2560,
            rank: M,
            tokens: vec![4096, 3971],
            copies: 8,
            rounds: 10,
        }
    }
}

/// The graphs [`run`] times besides the rebuilt GEMM's ([`gemm_variants`]): `fp8` is the
/// norm writing xn's FP8 image and the W8A8 down GEMM (`--hc-down-fp8`, #1392), `norm_fp8` that
/// norm alone (GPUs with FP8 tensor cores only).
const VARIANTS: [&str; 5] = ["main", "norm_xnb", "norm", "fp8", "norm_fp8"];

/// The rebuilt GEMM's variants: `p<pipe>` (token tile by step size) and `p<pipe>nt<NT>` for
/// every pipeline, with the pipeline and token tile each forces.
pub fn gemm_variants() -> Vec<(String, i32, i32)> {
    let mut v = Vec::new();
    for p in 0..PIPES {
        for nt in [0, 2, 3, 4] {
            let name = if nt == 0 {
                format!("p{p}")
            } else {
                format!("p{p}nt{nt}")
            };
            v.push((name, p, nt));
        }
    }
    v
}

/// One variant at one token count.
#[derive(Clone, Debug)]
pub struct Row {
    pub variant: String,
    pub tokens: i64,
    /// Best mean time per mixer over the rounds (seconds).
    pub secs: f64,
}

/// One comparison of [`check`].
#[derive(Clone, Debug)]
pub struct Check {
    pub tokens: i64,
    pub what: String,
    pub values: usize,
    /// Values that differ (bit for bit, or for `vs_cublas` none: see `rel`).
    pub differing: usize,
    /// Relative L2 distance (`vs_cublas`; 0 elsewhere).
    pub rel: f64,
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

fn bf16_bytes(x: impl Iterator<Item = f32>) -> Vec<u8> {
    x.flat_map(|v| bf16_bits(v).to_ne_bytes()).collect()
}

/// A mixer's weights: gamma, inject weights and down weight; and the down weight's FP8 codes
/// and row scales (`--hc-down-fp8`).
struct Weights<'a> {
    sets: Vec<[Tensor<'a>; 3]>,
    fp8: Vec<(Tensor<'a>, Tensor<'a>)>,
}

fn weights<'a>(ctx: &'a Context, gpu: &Backend, cfg: &Config) -> Result<Weights<'a>, String> {
    let k = cfg.e * 4;
    let sets: Vec<[Tensor<'a>; 3]> = (0..cfg.copies)
        .map(|_| {
            [
                ctx.new_tensor(types::F32, &[k]),
                ctx.new_tensor(types::F32, &[k, 4]),
                ctx.new_tensor(types::BF16, &[k, cfg.rank]),
            ]
        })
        .collect();
    let fp8: Vec<(Tensor<'a>, Tensor<'a>)> = (0..cfg.copies)
        .map(|_| {
            (
                ctx.new_tensor(types::I8, &[k, cfg.rank]),
                ctx.new_tensor(types::F32, &[cfg.rank]),
            )
        })
        .collect();
    ctx.alloc_tensors(gpu.buffer_type())
        .map_err(|e| e.to_string())?;
    for (i, (codes, scale)) in fp8.iter().enumerate() {
        let s = 10 * i as u64;
        codes.set_bytes(
            &noise((k * cfg.rank) as usize, s + 3)
                .into_iter()
                .map(|v| crate::model::fp8::f32_to_e4m3(224.0 * v))
                .collect::<Vec<_>>(),
        );
        scale.set_f32(&vec![0.02 / 224.0; cfg.rank as usize]);
    }
    for (i, [g, w, down]) in sets.iter().enumerate() {
        let s = 10 * i as u64;
        g.set_f32(
            &noise(k as usize, s + 1)
                .iter()
                .map(|v| 1.0 + 0.2 * v)
                .collect::<Vec<_>>(),
        );
        w.set_f32(
            &noise((k * 4) as usize, s + 2)
                .iter()
                .map(|v| v * 0.01)
                .collect::<Vec<_>>(),
        );
        down.set_bytes(&bf16_bytes(
            noise((k * cfg.rank) as usize, s + 3)
                .into_iter()
                .map(|v| 0.02 * v),
        ));
    }
    Ok(Weights { sets, fp8 })
}

/// A step's inputs: the BF16 streams, the block output and its inject weights.
struct Inputs<'a> {
    res: Tensor<'a>,
    out: Tensor<'a>,
    inj: Tensor<'a>,
}

/// The inputs, also marked as outputs: ggml's allocator would otherwise hand their memory to
/// later nodes once read, and the graph runs again without refilling them.
fn inputs<'a>(ctx: &'a Context, cfg: &Config, n: i64) -> Inputs<'a> {
    Inputs {
        res: ctx
            .new_tensor(types::BF16, &[cfg.e, 4, n])
            .as_input()
            .as_output(),
        out: ctx
            .new_tensor(types::F32, &[cfg.e, n])
            .as_input()
            .as_output(),
        inj: ctx.new_tensor(types::F32, &[4, n]).as_input().as_output(),
    }
}

fn fill(i: &Inputs<'_>, cfg: &Config, n: i64) {
    let n = n as usize;
    let e = cfg.e as usize;
    i.res.set_bytes(&bf16_bytes(
        noise(e * 4 * n, 91).into_iter().map(|v| 4.0 * v),
    ));
    i.out.set_f32(&noise(e * n, 92));
    i.inj.set_f32(&noise(4 * n, 93));
}

/// A graph chaining every copy's mixer front: `variant` of [`VARIANTS`].
fn build<'a>(ctx: &'a Context, w: &Weights<'a>, i: &Inputs<'a>, variant: &str) -> Graph<'a> {
    let mut graph = ctx.new_graph(16 * w.sets.len() + 16);
    let mut res = i.res;
    for (&[g, inj_w, down], &codes) in w.sets.iter().zip(&w.fp8) {
        let xnb = matches!(variant, "main" | "norm_xnb");
        let (next, lo) = if matches!(variant, "fp8" | "norm_fp8") {
            let (p, xq) =
                hc_norm::hc_post_norm_b16_fp8(ctx, res, i.out, i.inj, g, inj_w, 1e-6, down);
            let [e, hc, n, _] = p.res.ne();
            let lo = (variant == "fp8")
                .then(|| super::super::hc_down_fp8::mul_mat(ctx, codes, xq, e * hc, n));
            (p.res, lo.unwrap_or(xq))
        } else if xnb {
            let p = hc_norm::hc_post_norm_rebuilt_xnb(
                ctx, res, i.out, i.inj, g, inj_w, 1e-6, down, true,
            );
            let lo = (variant == "main").then(|| ctx.mul_mat(down, p.xnb));
            (p.res, lo.unwrap_or(p.xnb))
        } else {
            let p = hc_norm::hc_post_norm_b16_streams(ctx, res, i.out, i.inj, g, inj_w, 1e-6, down);
            let lo = (variant != "norm").then(|| mul_mat(ctx, down, p.res, p.scales, g));
            (p.res, lo.unwrap_or(p.scales))
        };
        graph.expand(lo.as_output());
        res = next;
    }
    graph.expand(res.as_output());
    graph
}

fn check_config(cfg: &Config) -> Result<(), String> {
    if cfg.copies == 0
        || cfg.rounds == 0
        || cfg.e % super::BK != 0
        || !super::RANKS.contains(&cfg.rank)
        || cfg.tokens.iter().any(|&n| n < 1)
    {
        return Err(format!(
            "copies > 0, rounds > 0, e a multiple of 32, rank 320 or 256, tokens > 0: {cfg:?}"
        ));
    }
    Ok(())
}

/// Every variant at every token count of `cfg` on `gpu`; the variants take turns within a
/// round, the best round counts. The token tile and pipeline are back to their defaults
/// afterwards.
pub fn run(gpu: &mut Backend, cfg: &Config) -> Result<Vec<Row>, String> {
    check_config(cfg)?;
    let wctx = Context::new(5 * cfg.copies + 4, 0);
    let w = weights(&wctx, gpu, cfg)?;
    // (name, graph variant, pipeline, token tile)
    let fp8 = crate::model::fp8::fp8_mma();
    let mut variants: Vec<(String, &str, i32, i32)> = VARIANTS
        .iter()
        .filter(|v| fp8 || !v.contains("fp8"))
        .map(|v| (v.to_string(), *v, -1, 0))
        .collect();
    for (name, p, nt) in gemm_variants() {
        variants.push((name, "rebuilt", p, nt));
    }
    let mut rows = Vec::new();
    for &n in &cfg.tokens {
        let mut graphs = Vec::new();
        let ctxs: Vec<Context> = variants
            .iter()
            .map(|_| Context::new(32 * cfg.copies + 32, 16 * cfg.copies + 16))
            .collect();
        for (ctx, (_, v, _, _)) in ctxs.iter().zip(&variants) {
            let i = inputs(ctx, cfg, n);
            let graph = build(ctx, &w, &i, v);
            ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                .map_err(|e| e.to_string())?;
            fill(&i, cfg, n);
            graphs.push(graph);
        }
        let mut best = vec![f64::MAX; variants.len()];
        for round in 0..=cfg.rounds {
            for (vi, (name, _, p, nt)) in variants.iter().enumerate() {
                force_pipe(*p);
                force_nt(*nt);
                let t = std::time::Instant::now();
                let r = gpu.compute(&graphs[vi]);
                let secs = t.elapsed().as_secs_f64();
                force_nt(0);
                force_pipe(-1);
                r.map_err(|e| format!("{n} tokens {name}: {e}"))?;
                if round > 0 {
                    best[vi] = best[vi].min(secs / cfg.copies as f64);
                }
            }
        }
        for (vi, (name, _, _, _)) in variants.iter().enumerate() {
            rows.push(Row {
                variant: name.clone(),
                tokens: n,
                secs: best[vi],
            });
        }
    }
    Ok(rows)
}

/// At every token count of `cfg`, one mixer: the norm without `xnb` writes main's streams,
/// scales and inject weights (bit for bit); [`super::mul_mat`] with one-hot down weights (row
/// `r` of weight `j` reads column `j · rank + r`) gives `xnb`'s values for every column and
/// token (each pipeline and token tile forced in turn); with a random down weight, its distance
/// to cuBLAS's GEMM of `xnb`, and each pipeline and token tile's output against pipeline 0's
/// with the tile chosen by step size, bit for bit (#1392).
pub fn check(gpu: &mut Backend, cfg: &Config) -> Result<Vec<Check>, String> {
    check_config(cfg)?;
    let k = cfg.e * 4;
    let m = cfg.rank;
    let hot_n = ((k + m - 1) / m) as usize;
    let wctx = Context::new(hot_n + 8, 0);
    let w = weights(
        &wctx,
        gpu,
        &Config {
            copies: 1,
            ..cfg.clone()
        },
    )?;
    let hctx = Context::new(hot_n + 1, 0);
    let hot: Vec<Tensor<'_>> = (0..hot_n)
        .map(|_| hctx.new_tensor(types::BF16, &[k, m]))
        .collect();
    hctx.alloc_tensors(gpu.buffer_type())
        .map_err(|e| e.to_string())?;
    for (j, h) in hot.iter().enumerate() {
        let mut v = vec![0f32; (k * m) as usize];
        for r in 0..m {
            v[(r * k + (j as i64 * m + r) % k) as usize] = 1.0;
        }
        h.set_bytes(&bf16_bytes(v.into_iter()));
    }
    let [g, inj_w, down] = w.sets[0];
    // `--hc-down-fp8` (#1392): the down weight as FP8 codes with one scale per row (amax / 448).
    let fp8 = crate::model::fp8::fp8_mma().then(|| {
        let (codes, scale) = w.fp8[0];
        let vals: Vec<f32> = down
            .bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits(u32::from(u16::from_ne_bytes(*b)) << 16))
            .collect();
        let mut q = vec![0u8; vals.len()];
        let mut scales = Vec::new();
        for (row, out) in vals.chunks(k as usize).zip(q.chunks_mut(k as usize)) {
            let s = crate::hf::dense_fp8::row_scale(row).expect("finite weights");
            crate::hf::dense_fp8::quantize_row(row, s, out);
            scales.push(s);
        }
        codes.set_bytes(&q);
        scale.set_f32(&scales);
        (codes, scale)
    });
    let mut out = Vec::new();
    for &n in &cfg.tokens {
        let ctx = Context::new(4 * hot_n + 64, 4 * hot_n + 64);
        let i = inputs(&ctx, cfg, n);
        let a = hc_norm::hc_post_norm_rebuilt_xnb(
            &ctx, i.res, i.out, i.inj, g, inj_w, 1e-6, down, true,
        );
        let b = hc_norm::hc_post_norm_b16_streams(&ctx, i.res, i.out, i.inj, g, inj_w, 1e-6, down);
        let f32_of = |t| ctx.cont(ctx.cast(t, types::F32)).as_output();
        let parts = [
            ("streams", f32_of(a.res), f32_of(b.res)),
            ("scales", f32_of(a.scales), f32_of(b.scales)),
            ("inject", f32_of(a.inject), f32_of(b.inject)),
        ];
        let xnb = f32_of(a.xnb);
        let hot_lo: Vec<Tensor<'_>> = hot
            .iter()
            .map(|&h| mul_mat(&ctx, h, b.res, b.scales, g).as_output())
            .collect();
        let lo = mul_mat(&ctx, down, b.res, b.scales, g).as_output();
        let lo_ref = ctx.mul_mat(down, a.xnb).as_output();
        let lo8 = fp8.filter(|_| n > 64).map(|codes| {
            let (_, xq) =
                hc_norm::hc_post_norm_b16_fp8(&ctx, i.res, i.out, i.inj, g, inj_w, 1e-6, down);
            let lo = super::super::hc_down_fp8::mul_mat(&ctx, codes, xq, k, n).as_output();
            (lo, ctx.cont(xq).as_output())
        });
        let mut graph = ctx.new_graph(4 * hot_n + 64);
        if let Some((t, xq)) = lo8 {
            graph.expand(t);
            graph.expand(xq);
        }
        for (_, x, y) in &parts {
            graph.expand(*x);
            graph.expand(*y);
        }
        for t in hot_lo.iter().chain([&xnb, &lo, &lo_ref]) {
            graph.expand(*t);
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .map_err(|e| e.to_string())?;
        fill(&i, cfg, n);
        // The output of pipeline 0 with the tile by step size, which the others must equal.
        let mut lo_first: Option<Vec<u8>> = None;
        for (name, pipe, nt) in gemm_variants() {
            force_pipe(pipe);
            force_nt(nt);
            let r = gpu.compute(&graph);
            force_nt(0);
            force_pipe(-1);
            r.map_err(|e| format!("{n} tokens {name}: {e}"))?;
            if lo_first.is_none() {
                for (what, x, y) in &parts {
                    let (x, y) = (x.bytes(), y.bytes());
                    out.push(Check {
                        tokens: n,
                        what: what.to_string(),
                        values: x.len() / 4,
                        differing: x
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .zip(y.as_chunks::<4>().0)
                            .filter(|(p, q)| p != q)
                            .count(),
                        rel: 0.0,
                    });
                }
                let (x, y) = (lo.to_f32(), lo_ref.to_f32());
                let (num, den) = x.iter().zip(&y).fold((0f64, 0f64), |(s, d), (&p, &q)| {
                    let diff = f64::from(p) - f64::from(q);
                    (s + diff * diff, d + f64::from(q) * f64::from(q))
                });
                out.push(Check {
                    tokens: n,
                    what: "vs_cublas".into(),
                    values: x.len(),
                    differing: x.iter().zip(&y).filter(|(p, q)| p != q).count(),
                    rel: (num / den.max(f64::MIN_POSITIVE)).sqrt(),
                });
                // The FP8 down matmul's distance to cuBLAS's (8-bit weights and xn: ~3%).
                if let Some((t, xq)) = lo8 {
                    // The image: every token's (v · scale) · g from the norm's own streams and
                    // scales, quantized as quantize_token does, bit for bit.
                    let (streams, scales, gamma) =
                        (parts[0].2.to_f32(), parts[1].2.to_f32(), g.to_f32());
                    let bytes = xq.bytes();
                    let (ku, nu, e) = (k as usize, n as usize, cfg.e as usize);
                    let mut differing = 0;
                    for tok in 0..nu {
                        let y: Vec<f32> = (0..ku)
                            .map(|v| (streams[tok * ku + v] * scales[tok * 4 + v / e]) * gamma[v])
                            .collect();
                        let (q, sc) = crate::model::fp8::quantize_token(&y);
                        differing += q
                            .iter()
                            .zip(&bytes[tok * ku..(tok + 1) * ku])
                            .filter(|(a, b)| a != b)
                            .count();
                        let at = ku * nu + 4 * tok;
                        let got =
                            f32::from_ne_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
                        differing += usize::from(got.to_bits() != sc.to_bits());
                    }
                    out.push(Check {
                        tokens: n,
                        what: "fp8_image".into(),
                        values: (ku + 1) * nu,
                        differing,
                        rel: 0.0,
                    });
                    let x = t.to_f32();
                    let (num, den) = x.iter().zip(&y).fold((0f64, 0f64), |(s, d), (&p, &q)| {
                        let diff = f64::from(p) - f64::from(q);
                        (s + diff * diff, d + f64::from(q) * f64::from(q))
                    });
                    out.push(Check {
                        tokens: n,
                        what: "fp8_vs_cublas".into(),
                        values: x.len(),
                        differing: x.iter().zip(&y).filter(|(p, q)| p != q).count(),
                        rel: (num / den.max(f64::MIN_POSITIVE)).sqrt(),
                    });
                }
                lo_first = Some(lo.bytes());
            } else if let Some(first) = &lo_first {
                let x = lo.bytes();
                out.push(Check {
                    tokens: n,
                    what: format!("lo_{name}"),
                    values: x.len() / 4,
                    differing: x
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(first.as_chunks::<4>().0)
                        .filter(|(p, q)| p != q)
                        .count(),
                    rel: 0.0,
                });
            }
            let want = xnb.to_f32();
            let mut differing = 0;
            let mut values = 0;
            for (j, h) in hot_lo.iter().enumerate() {
                let got = h.to_f32();
                for t in 0..n {
                    for r in 0..m {
                        let col = (j as i64 * m + r) % k;
                        values += 1;
                        // Equal values: a one-hot sum turns -0 into +0.
                        if got[(t * m + r) as usize] != want[(t * k + col) as usize] {
                            differing += 1;
                        }
                    }
                }
            }
            out.push(Check {
                tokens: n,
                what: format!("xnb_{name}"),
                values,
                differing,
                rel: 0.0,
            });
        }
    }
    Ok(out)
}
