//! The module's ops on one backend against a host reference in F64 (#1405, the sm_70 kernels):
//! the dense matmul and SwiGLU, the expert matmul (one input row per token, and one per pair as a
//! down projection reads it) and the clamped expert SwiGLU, each weight decoded from its NVFP4
//! bytes here and each input rounded to BF16 as the ops round it. An output passes within
//! [`TOL`] of the products' absolute sum (F32 sums; the SwiGLU's BF16 result also within its own
//! rounding). Used by the hidden `legion nvfp4-check` subcommand (a build tree's binary on the
//! GPU box) and by the unit tests on the CPU ops.

use super::{bf16_bits, mul_mat, mul_mat_id, swiglu, swiglu_id_clamped, takes};
use crate::ggml::{Backend, ComputeAllocator, Context, Tensor, types};

/// Largest error allowed, relative to the absolute sum of an output's products.
pub const TOL: f64 = 1e-4;

/// The clamp of the expert SwiGLU check (GLM-5.3-Flash's limit is of this size).
const LIMIT: f32 = 7.0;

/// One op at one step size.
#[derive(Clone, Debug)]
pub struct Check {
    pub op: &'static str,
    pub k: usize,
    pub m: usize,
    pub tokens: usize,
    pub outputs: usize,
    /// Outputs past the tolerance.
    pub bad: usize,
    /// Largest error over the output's tolerance scale (below [`TOL`] passes).
    pub max_err: f64,
    /// Mean microseconds per graph (the op and its input's BF16 cast), 0 without timed rounds.
    pub us: f64,
    /// FNV-1a of the outputs' bits: equal hashes from two builds mean bit-identical outputs.
    pub hash: u64,
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// In [-1, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// `blocks` random NVFP4 blocks: sub-block scales over the whole UE4M3 range (subnormals and
/// 0x7f, zero, included; the sign bit clear), random codes.
fn weights(blocks: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(blocks * 36);
    for _ in 0..blocks {
        for _ in 0..4 {
            out.push((rng.next() >> 20) as u8 & 0x7f);
        }
        for _ in 0..4 {
            out.extend(rng.next().to_le_bytes());
        }
    }
    out
}

/// A UE4M3 scale byte as the kernels read it (the sign bit ignored, 0x7f zero).
fn ue4m3(d: u8) -> f64 {
    let d = d & 0x7f;
    let (e, m) = ((d >> 3) as i32, (d & 7) as f64);
    match (d, e) {
        (0x7f, _) => 0.0,
        (_, 0) => m * 2f64.powi(-9),
        _ => (1.0 + m / 8.0) * 2f64.powi(e - 7),
    }
}

/// An E2M1 code's value.
fn e2m1(c: u8) -> f64 {
    const MAG: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(c & 7) as usize];
    if c & 8 != 0 { -v } else { v }
}

/// The values of NVFP4 rows of `k` (`bytes`: whole rows), as ggml's `dequantize_row_nvfp4`
/// lays them out: element `j < 8` of a 16-value sub-block in the low nibble of its code byte
/// `j`, element `j + 8` in that byte's high nibble.
/// Each value is exact in F32 (at most 6 significant bits).
pub fn decode(bytes: &[u8], k: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 36 * 64);
    for b in bytes.chunks_exact(36) {
        for s in 0..4 {
            let d = ue4m3(b[s]);
            let codes = &b[4 + 8 * s..12 + 8 * s];
            out.extend(codes.iter().map(|&c| (e2m1(c & 15) * d) as f32));
            out.extend(codes.iter().map(|&c| (e2m1(c >> 4) * d) as f32));
        }
    }
    debug_assert_eq!(out.len() % k, 0);
    out
}

/// `v` rounded to BF16, as the ops round their F32 inputs.
fn bf16(v: f32) -> f64 {
    f32::from_bits((bf16_bits(v) as u32) << 16) as f64
}

/// The sum of `w · x` over a row and the sum of the products' absolute values.
fn dot(w: &[f32], x: &[f64]) -> (f64, f64) {
    w.iter().zip(x).fold((0.0, 0.0), |(s, a), (&p, q)| {
        let v = p as f64 * q;
        (s + v, a + v.abs())
    })
}

/// `f(t)` for each of `n` tokens, concatenated in token order, the tokens split over threads.
fn per_token(n: usize, f: impl Fn(usize) -> Vec<(f64, f64)> + Sync) -> Vec<(f64, f64)> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |p| p.get())
        .clamp(1, n.max(1));
    let chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let parts: Vec<_> = (0..n)
            .step_by(chunk)
            .map(|t0| {
                let f = &f;
                s.spawn(move || (t0..(t0 + chunk).min(n)).flat_map(f).collect::<Vec<_>>())
            })
            .collect();
        parts
            .into_iter()
            .flat_map(|h| h.join().expect("reference thread"))
            .collect()
    })
}

fn silu(v: f64) -> f64 {
    v / (1.0 + (-v).exp())
}

/// Errors of `got` against `want`, each over its own scale: (outputs past [`TOL`], largest).
fn score(got: &[f64], want: &[(f64, f64)]) -> (usize, f64) {
    got.iter()
        .zip(want)
        .fold((0, 0f64), |(bad, max), (g, &(w, scale))| {
            let e = (g - w).abs() / scale.max(f64::MIN_POSITIVE);
            let e = if e.is_nan() { f64::INFINITY } else { e };
            (bad + usize::from(e > TOL), max.max(e))
        })
}

fn bf16_out(t: Tensor<'_>) -> Vec<f64> {
    t.bytes()
        .chunks_exact(2)
        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16) as f64)
        .collect()
}

/// Whether [`routing`] can pick `n_used` distinct experts of `n_expert` a token (it loops forever
/// past `n_expert`).
pub(super) fn expert_counts(n_expert: usize, n_used: usize) -> Result<(), String> {
    if n_used == 0 || n_used > n_expert {
        return Err(format!(
            "--n-used {n_used} wants 1 to --n-expert ({n_expert}) experts a token"
        ));
    }
    Ok(())
}

/// The routing of `n` tokens over `n_expert` experts, `n_used` distinct ones each: slot 0 is
/// always expert 0 (one expert with a pair per token, so it takes several token tiles), the
/// others random.
fn routing(n: usize, n_used: usize, n_expert: usize, seed: u64) -> Vec<i32> {
    let mut rng = Rng::new(seed);
    let mut ids = Vec::with_capacity(n * n_used);
    for _ in 0..n {
        let mut row = vec![0i32];
        while row.len() < n_used {
            let e = (rng.next() % n_expert as u64) as i32;
            if !row.contains(&e) {
                row.push(e);
            }
        }
        ids.extend(row);
    }
    ids
}

/// Every op at each of `toks` on `backend`: the dense ones on `[k, m]` weights for each of
/// `dense`, the expert ones on `n_expert` experts of `[k, m]` (gate and up) and `[m, k]` (down)
/// for `experts`, `n_used` a token. `rounds` timed runs per graph (0: the check alone).
pub fn check(
    backend: &mut Backend,
    dense: &[(usize, usize)],
    experts: Option<(usize, usize)>,
    n_expert: usize,
    n_used: usize,
    toks: &[usize],
    rounds: usize,
) -> Result<Vec<Check>, String> {
    if experts.is_some() {
        expert_counts(n_expert, n_used)?;
    }
    let mut out = Vec::new();
    for &(k, m) in dense {
        let wctx = Context::new(4, 0);
        let wg = wctx.new_tensor(types::NVFP4, &[k as i64, m as i64]);
        let wu = wctx.new_tensor(types::NVFP4, &[k as i64, m as i64]);
        let sg = wctx.new_tensor(types::F32, &[1]);
        let su = wctx.new_tensor(types::F32, &[1]);
        wctx.alloc_tensors(backend.buffer_type())
            .map_err(|e| e.to_string())?;
        let (bg, bu) = (weights(k * m / 64, 11), weights(k * m / 64, 12));
        wg.set_bytes(&bg);
        wu.set_bytes(&bu);
        let (fg, fu) = (0.002f32, 0.003f32);
        sg.set_f32(&[fg]);
        su.set_f32(&[fu]);
        if !takes(wg) {
            return Err("the NVFP4 ops do not take this backend's weights".into());
        }
        let (dg, du) = (decode(&bg, k), decode(&bu, k));
        for &n in toks {
            let x = noise(k * n, 100 + n as u64);
            let xb: Vec<f64> = x.iter().map(|&v| bf16(v)).collect();
            let rows = |w: &[f32], f: f32| {
                per_token(n, |t| {
                    (0..m)
                        .map(|j| {
                            let (s, a) = dot(&w[j * k..(j + 1) * k], &xb[t * k..(t + 1) * k]);
                            (s * f as f64, a * f as f64)
                        })
                        .collect()
                })
            };
            let (rg, ru) = (rows(&dg, fg), rows(&du, fu));
            // mul_mat: the gate weight
            let (got, us) = run(
                backend,
                &Context::new(16, 16),
                k,
                n,
                &x,
                rounds,
                |ctx, x| mul_mat(ctx, wg, x, Some(sg)),
            )?;
            out.push(row("mm", k, m, n, &got, &rg, us));
            // swiglu: silu(gate) * up, BF16 out
            let (got, us) = run(
                backend,
                &Context::new(16, 16),
                k,
                n,
                &x,
                rounds,
                |ctx, x| swiglu(ctx, wg, wu, x, Some(sg), Some(su)),
            )?;
            let want = glu_want(&rg, &ru, 0.0);
            out.push(row("glu", k, m, n, &got, &want, us));
        }
    }
    if let Some((k, m)) = experts {
        let e = n_expert;
        let wctx = Context::new(8, 0);
        let wg = wctx.new_tensor(types::NVFP4, &[k as i64, m as i64, e as i64]);
        let wu = wctx.new_tensor(types::NVFP4, &[k as i64, m as i64, e as i64]);
        let wd = wctx.new_tensor(types::NVFP4, &[m as i64, k as i64, e as i64]);
        let sg = wctx.new_tensor(types::F32, &[e as i64]);
        let su = wctx.new_tensor(types::F32, &[e as i64]);
        let sd = wctx.new_tensor(types::F32, &[e as i64]);
        wctx.alloc_tensors(backend.buffer_type())
            .map_err(|e| e.to_string())?;
        let (bg, bu, bd) = (
            weights(e * k * m / 64, 21),
            weights(e * k * m / 64, 22),
            weights(e * k * m / 64, 23),
        );
        wg.set_bytes(&bg);
        wu.set_bytes(&bu);
        wd.set_bytes(&bd);
        let scales = |seed: u64| -> Vec<f32> {
            let mut r = Rng::new(seed);
            (0..e).map(|_| 0.002 + 0.001 * r.unit()).collect()
        };
        let (fg, fu, fd) = (scales(31), scales(32), scales(33));
        sg.set_f32(&fg);
        su.set_f32(&fu);
        sd.set_f32(&fd);
        if !takes(wg) {
            return Err("the NVFP4 ops do not take this backend's experts".into());
        }
        let (dg, du, dd) = (decode(&bg, k), decode(&bu, k), decode(&bd, m));
        for &n in toks {
            let ids = routing(n, n_used, e, 200 + n as u64);
            let x = noise(k * n, 300 + n as u64);
            let xb: Vec<f64> = x.iter().map(|&v| bf16(v)).collect();
            // Each (token, slot): its expert's rows over its input row.
            let pairs = |w: &[f32], f: &[f32], rows: usize, kk: usize, xs: &[f64], n_x: usize| {
                per_token(n, |t| {
                    let mut r = Vec::with_capacity(rows * n_used);
                    for s in 0..n_used {
                        let ex = ids[t * n_used + s] as usize;
                        let xr = &xs[(t * n_x + if n_x == 1 { 0 } else { s }) * kk..][..kk];
                        for j in 0..rows {
                            let wr = &w[(ex * rows + j) * kk..][..kk];
                            let (sum, a) = dot(wr, xr);
                            r.push((sum * f[ex] as f64, a * f[ex] as f64));
                        }
                    }
                    r
                })
            };
            let (rg, ru) = (pairs(&dg, &fg, m, k, &xb, 1), pairs(&du, &fu, m, k, &xb, 1));
            // mul_mat_id: the gate experts, one input row per token
            let (got, us) = run_ids(
                backend,
                &Context::new(16, 16),
                &[k, 1, n],
                &x,
                &ids,
                rounds,
                |ctx, x, i| mul_mat_id(ctx, wg, x, i, Some(sg)),
            )?;
            out.push(row("mm_id", k, m, n, &got, &rg, us));
            // swiglu_id_clamped: the gate and up experts, GLM's clamp
            let (got, us) = run_ids(
                backend,
                &Context::new(16, 16),
                &[k, 1, n],
                &x,
                &ids,
                rounds,
                |ctx, x, i| swiglu_id_clamped(ctx, wg, wu, x, i, Some(sg), Some(su), LIMIT),
            )?;
            let want = glu_want(&rg, &ru, LIMIT as f64);
            out.push(row("glu_id", k, m, n, &got, &want, us));
            // mul_mat_id: the down experts, one input row per pair
            let h = noise(m * n_used * n, 400 + n as u64);
            let hb: Vec<f64> = h.iter().map(|&v| bf16(v)).collect();
            let rd = pairs(&dd, &fd, k, m, &hb, n_used);
            let (got, us) = run_ids(
                backend,
                &Context::new(16, 16),
                &[m, n_used, n],
                &h,
                &ids,
                rounds,
                |ctx, x, i| mul_mat_id(ctx, wd, x, i, Some(sd)),
            )?;
            out.push(row("mm_id_down", m, k, n, &got, &rd, us));
        }
    }
    Ok(out)
}

/// Values in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.unit()).collect()
}

/// The (clamped) SwiGLU of gate and up sums with their scales, as the check's (value, error
/// scale): the F32 sums' errors carried through, plus the BF16 rounding of the result.
fn glu_want(g: &[(f64, f64)], u: &[(f64, f64)], limit: f64) -> Vec<(f64, f64)> {
    g.iter()
        .zip(u)
        .map(|(&(gs, ga), &(us, ua))| {
            let (gc, uc) = if limit > 0.0 {
                (gs.min(limit), us.clamp(-limit, limit))
            } else {
                (gs, us)
            };
            let v = silu(gc) * uc;
            // d silu / dg <= 1.1; BF16 keeps 8 significant bits: its rounding is within
            // 2^-8 of v, so a tolerance scale of 2^-8 |v| / TOL covers it.
            let scale = 1.1 * ga * uc.abs() + silu(gc).abs() * ua + v.abs() * 2f64.powi(-8) / TOL;
            (v, scale)
        })
        .collect()
}

fn row(
    op: &'static str,
    k: usize,
    m: usize,
    n: usize,
    got: &[f64],
    want: &[(f64, f64)],
    us: f64,
) -> Check {
    let (bad, max_err) = if got.len() == want.len() {
        score(got, want)
    } else {
        (want.len().max(1), f64::INFINITY)
    };
    let hash = got.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
        v.to_bits()
            .to_le_bytes()
            .iter()
            .fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
    });
    Check {
        op,
        k,
        m,
        tokens: n,
        outputs: want.len(),
        bad,
        max_err,
        us,
        hash,
    }
}

/// One graph of `op` over an F32 input `x` of `[k, n]`: its outputs (F32 or BF16) and the mean
/// microseconds of `rounds` runs.
fn run<'c>(
    backend: &mut Backend,
    ctx: &'c Context,
    k: usize,
    n: usize,
    x: &[f32],
    rounds: usize,
    op: impl FnOnce(&'c Context, Tensor<'c>) -> Tensor<'c>,
) -> Result<(Vec<f64>, f64), String> {
    let xt = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
    let y = ctx.cont(op(ctx, xt)).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(y);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .map_err(|e| e.to_string())?;
    xt.set_f32(x);
    timed(backend, &graph, y, rounds)
}

/// [`run`] for the expert ops: an F32 input of `shape` (`[k, n_x, n]`) and the I32 routing
/// `ids` (`[n_used, n]`).
fn run_ids<'c>(
    backend: &mut Backend,
    ctx: &'c Context,
    shape: &[usize; 3],
    x: &[f32],
    ids: &[i32],
    rounds: usize,
    op: impl FnOnce(&'c Context, Tensor<'c>, Tensor<'c>) -> Tensor<'c>,
) -> Result<(Vec<f64>, f64), String> {
    let [k, n_x, n] = *shape;
    let xt = ctx
        .new_tensor(types::F32, &[k as i64, n_x as i64, n as i64])
        .as_input();
    let it = ctx
        .new_tensor(types::I32, &[(ids.len() / n) as i64, n as i64])
        .as_input();
    let y = ctx.cont(op(ctx, xt, it)).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(y);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .map_err(|e| e.to_string())?;
    xt.set_f32(x);
    let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    it.set_bytes(&bytes);
    timed(backend, &graph, y, rounds)
}

fn timed(
    backend: &mut Backend,
    graph: &crate::ggml::Graph<'_>,
    y: Tensor<'_>,
    rounds: usize,
) -> Result<(Vec<f64>, f64), String> {
    backend.compute(graph).map_err(|e| e.to_string())?;
    let got = if y.ty() == types::BF16 {
        bf16_out(y)
    } else {
        y.to_f32().into_iter().map(f64::from).collect()
    };
    let mut us = 0.0;
    if rounds > 0 {
        let t = std::time::Instant::now();
        for _ in 0..rounds {
            backend.compute(graph).map_err(|e| e.to_string())?;
        }
        us = t.elapsed().as_secs_f64() * 1e6 / rounds as f64;
    }
    Ok((got, us))
}
