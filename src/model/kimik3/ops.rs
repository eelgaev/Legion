//! Kimi-K3's own ops ([`crate::ggml::ExternalOp`]): the steps of the `kimi-k3` graph that
//! GLM-5.3-Flash's ops ([`crate::model::glm5next::ops`]: linear, RMS norm, KDA's convs, gate and
//! scan, the router, ...) do not cover. ggml only holds the tensors, views and reshapes; nothing
//! here is a ggml compute op.
//!
//! The CPU implementations are plain references (F32 math, sums in order, norms' sums in f64),
//! for tests and the CPU backend; the CUDA kernels are `src/cuda/kimik3.cu` ([`cuda`]),
//! launched from Rust. Formulas follow Moonshot's `modeling_kimi_linear.py` for Kimi-K3 (read
//! as a spec): the situ GLU of two products, `_apply_attn_res` and `KimiMLAAttention`'s
//! attention without RoPE.

use crate::ggml::{Context, ExternalOp, Tensor, external_params, ffi, types};

#[cfg(feature = "cuda")]
mod cuda;

macro_rules! external_op {
    ($static:ident, $name:literal, $cpu:ident, $cuda:ident) => {
        static $static: ExternalOp = ExternalOp {
            name: $name,
            cpu: $cpu,
            #[cfg(feature = "cuda")]
            cuda: Some(cuda::$cuda),
            #[cfg(not(feature = "cuda"))]
            cuda: None,
        };
    };
}

external_op!(SITU, "kimi_situ", cpu_situ, situ);
external_op!(RES_MIX, "kimi_res_mix", cpu_res_mix, res_mix);
external_op!(RES_PUSH, "kimi_res_push", cpu_res_push, res_push);
external_op!(ATTN, "kimi_attn", cpu_attn, attn);

/// The most values (blocks and the prefix sum) [`res_mix`] takes (`MIX_MAX` of the kernel).
pub const MIX_MAX: i64 = 16;

/// The widest key row [`attn`] takes (`ATTN_MAX_D`) and the widest value (`ATTN_PER` ×
/// `ATTN_THREADS`).
pub const ATTN_MAX_D: i64 = 1024;

/// Moonshot's situ GLU: `beta·tanh(g / beta)·sigmoid(g) · lbeta·tanh(u / lbeta)`, `g` and `u`
/// F32 of one shape (contiguous).
pub fn situ<'a>(
    ctx: &'a Context,
    g: Tensor<'a>,
    u: Tensor<'a>,
    beta: f32,
    lbeta: f32,
) -> Tensor<'a> {
    let (g, u) = (contiguous(g), contiguous(u));
    assert_eq!(g.ne(), u.ne(), "kimi_situ: shapes");
    assert!(
        g.ty() == types::F32 && u.ty() == types::F32,
        "kimi_situ: F32 in"
    );
    ctx.external_with(
        &SITU,
        types::F32,
        g.ne(),
        &[g, u],
        &[beta.to_bits() as i32, lbeta.to_bits() as i32],
    )
}

/// The attention residuals' mix (`_apply_attn_res`): over the values `[blocks.., prefix]`
/// (`blocks` F32 `[e, n, k]` from [`res_push`], `prefix` F32 `[e, n]`), per token
/// `score_v = Σ_i w_i · x_v,i / sqrt(mean(x_v²) + eps)`, softmax over the values, and
/// `Σ_v p_v · x_v`. `w` is F32 `[e]`: the norm's weight times the projection's. F32 `[e, n]`.
pub fn res_mix<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    prefix: Tensor<'a>,
    blocks: Option<Tensor<'a>>,
    eps: f32,
) -> Tensor<'a> {
    let prefix = contiguous(prefix);
    let [e, n, ..] = prefix.ne();
    let mut args = vec![w, prefix];
    if let Some(b) = blocks {
        assert_eq!(&b.ne()[..2], &[e, n], "kimi_res_mix: block shapes");
        assert!(b.ne()[2] < MIX_MAX, "kimi_res_mix: too many blocks");
        args.push(contiguous(b));
    }
    ctx.external_with(
        &RES_MIX,
        types::F32,
        [e, n, 1, 1],
        &args,
        &[eps.to_bits() as i32],
    )
}

/// The block stack `blocks` (F32 `[e, n, k]`, or none) with `x` (F32 `[e, n]`) after its
/// blocks: F32 `[e, n, k + 1]`.
pub fn res_push<'a>(ctx: &'a Context, blocks: Option<Tensor<'a>>, x: Tensor<'a>) -> Tensor<'a> {
    let x = contiguous(x);
    let [e, n, ..] = x.ne();
    let k = blocks.map_or(0, |b| b.ne()[2]);
    let mut args = vec![x];
    args.extend(blocks.map(contiguous));
    ctx.external(&RES_PUSH, types::F32, [e, n, k + 1, 1], &args)
}

/// Causal MLA attention over the latent cache: `q` F32 `[d, n_head, n]` (contiguous; the
/// absorbed queries, rows of the cache's width `d`), `cache` F16 `[d, cells]`, `table` I32
/// `[width, n_seqs]` (each sequence's KV blocks of `block` cells), `pos` I32 `[n]` (each
/// token's position). Token `t` of sequence `t / n_tok` at position `p` attends over the cells
/// of positions `0..=p`: softmax of `scale · q·row`, then the rows' first `dv` values summed.
/// `after` are cache writes to run first. F32 `[dv, n_head, n]`.
#[allow(clippy::too_many_arguments)]
pub fn attn<'a>(
    ctx: &'a Context,
    q: Tensor<'a>,
    cache: Tensor<'a>,
    table: Tensor<'a>,
    pos: Tensor<'a>,
    n_tok: i64,
    dv: i64,
    scale: f32,
    block: i64,
    after: &[Tensor<'a>],
) -> Tensor<'a> {
    let q = contiguous(q);
    let [d, h, n, _] = q.ne();
    assert_eq!(cache.ty(), types::F16, "kimi_attn: F16 cache");
    assert_eq!(cache.ne()[0], d, "kimi_attn: cache width");
    assert!(d <= ATTN_MAX_D && dv <= d, "kimi_attn: widths");
    assert_eq!(pos.ne()[0], n, "kimi_attn: positions");
    assert_eq!(n % n_tok, 0, "kimi_attn: whole sequences");
    let mut args = vec![q, cache, table, pos];
    args.extend_from_slice(after);
    ctx.external_with(
        &ATTN,
        types::F32,
        [dv, h, n, 1],
        &args,
        &[
            n_tok as i32,
            scale.to_bits() as i32,
            block as i32,
            dv as i32,
        ],
    )
}

/// `t` itself when contiguous; ops here never take a ggml copy, so a strided input is a bug.
fn contiguous(t: Tensor<'_>) -> Tensor<'_> {
    assert!(t.is_contiguous(), "kimik3 op input must be contiguous");
    t
}

// ---- CPU references ----

/// The rows `ith` of `nth` threads take out of `n`.
fn part(n: usize, ith: usize, nth: usize) -> std::ops::Range<usize> {
    let per = n.div_ceil(nth.max(1));
    (ith * per).min(n)..((ith + 1) * per).min(n)
}

fn f32_param(p: i32) -> f32 {
    f32::from_bits(p as u32)
}

/// `n` F32 values at byte offset `off` of `t`'s data.
unsafe fn f32s(t: &ffi::ggml_tensor, off: usize, n: usize) -> &[f32] {
    unsafe { std::slice::from_raw_parts((t.data as *const u8).add(off) as *const f32, n) }
}

/// The whole (contiguous) F32 data of `t`.
unsafe fn all_f32(t: &ffi::ggml_tensor) -> &[f32] {
    let n = (0..4).map(|i| t.ne[i] as usize).product();
    unsafe { f32s(t, 0, n) }
}

/// The destination's data as F32.
unsafe fn out_f32<'a>(dst: *const ffi::ggml_tensor, n: usize) -> &'a mut [f32] {
    unsafe { std::slice::from_raw_parts_mut((*dst).data as *mut f32, n) }
}

fn sigm(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// [`situ`] of one value pair.
pub(crate) fn situ_one(g: f32, u: f32, beta: f32, lbeta: f32) -> f32 {
    beta * (g / beta).tanh() * sigm(g) * (lbeta * (u / lbeta).tanh())
}

unsafe fn cpu_situ(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    unsafe {
        let (g, u) = (all_f32(&*dst.src[0]), all_f32(&*dst.src[1]));
        let p = external_params(dst);
        let (beta, lbeta) = (f32_param(p[0]), f32_param(p[1]));
        let out = out_f32(dst, g.len());
        for i in part(g.len(), ith, nth) {
            out[i] = situ_one(g[i], u[i], beta, lbeta);
        }
    }
}

unsafe fn cpu_res_mix(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    unsafe {
        let w = all_f32(&*dst.src[0]);
        let prefix = &*dst.src[1];
        let blocks = (!dst.src[2].is_null()).then(|| &*dst.src[2]);
        let eps = f32_param(external_params(dst)[0]);
        let (e, n) = (dst.ne[0] as usize, dst.ne[1] as usize);
        let k = blocks.map_or(0, |b| b.ne[2] as usize);
        let out = out_f32(dst, e * n);
        for t in part(n, ith, nth) {
            let mut vals: Vec<&[f32]> = (0..k)
                .map(|b| {
                    let b0 = blocks.unwrap();
                    f32s(b0, t * b0.nb[1] + b * b0.nb[2], e)
                })
                .collect();
            vals.push(f32s(prefix, t * prefix.nb[1], e));
            let score: Vec<f32> = vals
                .iter()
                .map(|x| {
                    let sq: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
                    let r = 1.0 / ((sq / e as f64) as f32 + eps).sqrt();
                    let d: f32 = x.iter().zip(w).map(|(a, b)| a * b).sum();
                    d * r
                })
                .collect();
            let m = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = score.iter().map(|s| (s - m).exp()).collect();
            let sum: f32 = ex.iter().sum();
            let o = &mut out[t * e..][..e];
            o.fill(0.0);
            for (x, p) in vals.iter().zip(&ex) {
                let p = p / sum;
                for (o, v) in o.iter_mut().zip(*x) {
                    *o += p * v;
                }
            }
        }
    }
}

unsafe fn cpu_res_push(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    unsafe {
        let x = &*dst.src[0];
        let blocks = (!dst.src[1].is_null()).then(|| &*dst.src[1]);
        let (e, n, k) = (dst.ne[0] as usize, dst.ne[1] as usize, dst.ne[2] as usize);
        let out = out_f32(dst, e * n * k);
        for r in part(n * k, ith, nth) {
            let (t, b) = (r % n, r / n);
            let src = if b == k - 1 {
                f32s(x, t * x.nb[1], e)
            } else {
                let s = blocks.unwrap();
                f32s(s, t * s.nb[1] + b * s.nb[2], e)
            };
            out[r * e..][..e].copy_from_slice(src);
        }
    }
}

unsafe fn cpu_attn(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    unsafe {
        let (q, cache, table, pos) = (&*dst.src[0], &*dst.src[1], &*dst.src[2], &*dst.src[3]);
        let p = external_params(dst);
        let (n_tok, scale, block, dv) =
            (p[0] as usize, f32_param(p[1]), p[2] as usize, p[3] as usize);
        let d = q.ne[0] as usize;
        let (h, n) = (dst.ne[1] as usize, dst.ne[2] as usize);
        let out = out_f32(dst, dv * h * n);
        let row = |c: usize| -> Vec<f32> {
            let r = (cache.data as *const u8).add(c * cache.nb[1]) as *const ffi::ggml_fp16_t;
            (0..d).map(|i| ffi::ggml_fp16_to_fp32(*r.add(i))).collect()
        };
        for idx in part(n * h, ith, nth) {
            let (t, hd) = (idx / h, idx % h);
            let s = t / n_tok;
            let at = *(pos.data as *const i32).add(t) as usize;
            let tab = (table.data as *const u8).add(s * table.nb[1]) as *const i32;
            let qr = f32s(q, hd * q.nb[1] + t * q.nb[2], d);
            let rows: Vec<Vec<f32>> = (0..=at)
                .map(|j| row(*tab.add(j / block) as usize * block + j % block))
                .collect();
            let sc: Vec<f32> = rows
                .iter()
                .map(|r| qr.iter().zip(r).map(|(a, b)| a * b).sum::<f32>() * scale)
                .collect();
            let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
            let sum: f32 = ex.iter().sum();
            let o = &mut out[idx * dv..][..dv];
            o.fill(0.0);
            for (r, w) in rows.iter().zip(&ex) {
                for (o, v) in o.iter_mut().zip(r) {
                    *o += w * v;
                }
            }
            for o in o.iter_mut() {
                *o /= sum;
            }
        }
    }
}

#[cfg(test)]
mod tests;
