//! NemoChonk's small elementwise chains as one external op each ([`crate::ggml::ExternalOp`],
//! CUDA kernels in `src/cuda/nc_ops.cu`) in decode-sized steps on CUDA (decode, MTP verify and
//! draft passes, up to [`MAX_TOKENS`] tokens), each with the bits of the ggml nodes it replaces:
//!
//! - [`router`]: the MoE router after its logits (`sigmoid`, the selection bias `add`,
//!   `argsort_top_k`, `get_rows`, and the weights' `sum_rows` / `clamp` / `div` and `scale`):
//!   eight launches per MoE layer, ggml's bitonic sort of all 512 experts among them, as one
//!   warp per token. Two nodes as [`crate::model::core::fused`]'s router: the ids (which launch
//!   nothing) and the weights, whose kernel writes both.
//! - [`act`]: the soft-clamped squared ReLU `relu(c · tanh(x / c))²` (`scale`, `tanh`, `scale`,
//!   `relu`, `sqr`: five launches) of the dense FFNs, the shared experts and the routed experts.
//! - [`decay`]: a DeltaProduct layer's `softplus(alpha + dt_bias) · A` (three launches).
//! - [`prep`]: a DeltaProduct layer's delta-rule inputs from its conv output: the query and
//!   the keys l2-normed (`rms_norm`, `scale`), the query and the decay padded to the layer's
//!   steps and the values to the key width (`pad`): five launches.
//! - [`out`]: a DeltaProduct layer's output gate and norm, `rms_norm(o · silu(gate)) · w`
//!   per head, from the delta rule's output where it is (`cont`, the gate, the norm: three).
//!
//! On by default (`legion serve --no-nc-ops` keeps ggml's nodes; `--no-nc-router` the
//! router's, [`set_router`]). The CPU implementations are the references.

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

#[cfg(test)]
mod tests;

static ROUTER_IDS: ExternalOp = ExternalOp {
    name: "nc_router_ids",
    cpu: cpu_router_ids,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_router_ids),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static ROUTER_W: ExternalOp = ExternalOp {
    name: "nc_router_w",
    cpu: cpu_router_w,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_router_w),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static ACT: ExternalOp = ExternalOp {
    name: "nc_act",
    cpu: cpu_act,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_act),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static DECAY: ExternalOp = ExternalOp {
    name: "nc_decay",
    cpu: cpu_decay,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_decay),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static PREP: ExternalOp = ExternalOp {
    name: "nc_prep",
    cpu: cpu_prep,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_prep),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static OUT: ExternalOp = ExternalOp {
    name: "nc_out",
    cpu: cpu_out,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_out),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Most tokens of a step that takes the ops (a 16-sequence verify step of 4 rows each).
pub const MAX_TOKENS: i64 = 64;

/// Most experts the router kernel takes (32 per lane of one warp).
const MAX_EXPERTS: i64 = 1024;

static ON: AtomicBool = AtomicBool::new(true);

/// Whether graphs built from now on take the ops (`legion serve --no-nc-ops`: `false`).
pub fn set_on(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

static ROUTER_ON: AtomicBool = AtomicBool::new(true);

/// Whether graphs built from now on take [`router`] (`legion serve --no-nc-router`: `false`).
/// The op computes the eight nodes' bits. It moves the graph's buffers, which used to move
/// greedy text: ggml-cuda fuses the routed experts' weighted sum into an FMA chain only where
/// the buffers do not overlap. The small steps now take that sum as `moe_combine`, always the
/// fused rounding, so the text no longer depends on the layout (2 V100s, #1414).
pub fn set_router(on: bool) {
    ROUTER_ON.store(on, Ordering::Relaxed);
}

/// [`takes`] for [`router`]: unless [`set_router`] turned it off.
pub fn takes_router(n: i64) -> bool {
    ROUTER_ON.load(Ordering::Relaxed) && takes(n)
}

/// Whether a step of `n` tokens takes the ops: graphs that run on CUDA
/// ([`crate::model::cluster_select::set_cuda`]), up to [`MAX_TOKENS`] tokens.
pub fn takes(n: i64) -> bool {
    ON.load(Ordering::Relaxed)
        && crate::model::cluster_select::on_cuda()
        && (1..=MAX_TOKENS).contains(&n)
}

/// The routing of `logits` (F32 `[n_expert, n]`, rows contiguous) with the selection bias
/// `bias` (`[n_expert]`): the `k` experts of the highest `sigmoid(logit) + bias` per token
/// (I32 `[k, n]`, descending; ties in ggml-cuda's bitonic order, [`bitonic_desc`]) and their
/// weights (F32 `[1, k, n]`): the sigmoids, with `norm` divided by their sum clamped below at
/// `clamp_min`, then times `scale` where it is `Some`. Whether the shapes fit: [`router_fits`].
pub fn router<'a>(
    ctx: &'a Context,
    logits: Tensor<'a>,
    bias: Tensor<'a>,
    k: i64,
    norm: bool,
    clamp_min: f32,
    scale: Option<f32>,
) -> (Tensor<'a>, Tensor<'a>) {
    let [_, n, _, _] = logits.ne();
    let ids = ctx.external_with(&ROUTER_IDS, types::I32, [k, n, 1, 1], &[logits, bias], &[]);
    let params = [
        i32::from(norm),
        clamp_min.to_bits() as i32,
        i32::from(scale.is_some()),
        scale.unwrap_or(1.0).to_bits() as i32,
    ];
    let w = ctx.external_with(
        &ROUTER_W,
        types::F32,
        [1, k, n, 1],
        &[logits, bias, ids],
        &params,
    );
    (ids, w)
}

/// Whether [`router`] takes `logits` and `bias` with `k` picks.
pub fn router_fits(logits: Tensor<'_>, bias: Tensor<'_>, k: i64) -> bool {
    let [ne, _, n2, n3] = logits.ne();
    logits.ty() == types::F32
        && bias.ty() == types::F32
        && logits.nb()[0] == 4
        && n2 == 1
        && n3 == 1
        && ne % 32 == 0
        && ne <= MAX_EXPERTS
        && bias.ne()[0] == ne
        && bias.is_contiguous()
        && (1..=32.min(ne)).contains(&k)
}

/// `relu(c · tanh(x / c))²` of `x` (F32, contiguous), or `relu(x)²` when `c` is 0.
pub fn act<'a>(ctx: &'a Context, x: Tensor<'a>, c: f32) -> Tensor<'a> {
    ctx.external_with(&ACT, types::F32, x.ne(), &[x], &[c.to_bits() as i32])
}

/// Whether [`act`] takes `x`.
pub fn act_fits(x: Tensor<'_>) -> bool {
    x.ty() == types::F32 && x.is_contiguous()
}

/// `softplus(alpha + dt) · a` of `alpha` (F32 `[heads, n]`, rows contiguous), `dt` and `a`
/// (`[heads]`): F32 `[heads, n]`.
pub fn decay<'a>(ctx: &'a Context, alpha: Tensor<'a>, dt: Tensor<'a>, a: Tensor<'a>) -> Tensor<'a> {
    ctx.external_with(&DECAY, types::F32, alpha.ne(), &[alpha, dt, a], &[])
}

/// Whether [`decay`] takes `alpha`, `dt` and `a`.
pub fn decay_fits(alpha: Tensor<'_>, dt: Tensor<'_>, a: Tensor<'_>) -> bool {
    let [h, _, n2, n3] = alpha.ne();
    let one = |t: Tensor<'_>| {
        t.ty() == types::F32 && t.is_contiguous() && t.ne()[0] == h && t.ne()[1..] == [1, 1, 1]
    };
    alpha.ty() == types::F32 && alpha.nb()[0] == 4 && n2 == 1 && n3 == 1 && one(dt) && one(a)
}

/// The shape of a DeltaProduct layer for [`prep`]: heads, key width `d`, value width `dv`,
/// rank `r`.
#[derive(Clone, Copy)]
pub struct PrepShape {
    pub heads: i64,
    pub d: i64,
    pub dv: i64,
    pub r: i64,
}

/// The delta-rule inputs of `x` (the conv output, F32 `[heads · (d + r · (d + dv)), n]`,
/// contiguous: each token's query `[d, heads]`, keys `[d, heads, r]`, values `[dv, heads, r]`)
/// and `decay` (F32 `[heads, n]`, rows contiguous): the query `rms_norm(·, eps) · scale` on
/// step `r - 1` of each token and zeros on the others, the keys likewise normed, the values
/// zero-padded to `d` (each `[d, heads, r, n]`), and the decay on step 0 and zeros on the
/// others (`[heads, r, n]`): what `pad_ext(scale(rms_norm(q)), [0, 0, r - 1, 0])`,
/// `scale(rms_norm(k))`, `pad(v, [d - dv, 0, 0, 0])` and `pad(decay, [0, r - 1, 0, 0])` give,
/// bit for bit, as contiguous views of one node.
pub fn prep<'a>(
    ctx: &'a Context,
    x: Tensor<'a>,
    decay: Tensor<'a>,
    shape: PrepShape,
    eps: f32,
    scale: f32,
) -> [Tensor<'a>; 4] {
    let PrepShape { heads, d, dv, r } = shape;
    let n = x.ne()[1];
    let part = heads * d * r * n;
    let params = [
        heads as i32,
        d as i32,
        dv as i32,
        r as i32,
        eps.to_bits() as i32,
        scale.to_bits() as i32,
    ];
    let node = ctx.external_with(
        &PREP,
        types::F32,
        [3 * part + heads * r * n, 1, 1, 1],
        &[x, decay],
        &params,
    );
    let nb = |w: i64| {
        [
            w as usize * 4,
            (w * heads) as usize * 4,
            (w * heads * r) as usize * 4,
        ]
    };
    let view = |at: i64| ctx.view_4d(node, [d, heads, r, n], nb(d), at as usize * 4);
    [
        view(0),
        view(part),
        view(2 * part),
        ctx.view_3d(
            node,
            [heads, r, n],
            [heads as usize * 4, (heads * r) as usize * 4],
            3 * part as usize * 4,
        ),
    ]
}

/// Whether [`prep`] takes `x` and `decay` of a layer of `shape`.
pub fn prep_fits(x: Tensor<'_>, decay: Tensor<'_>, shape: PrepShape) -> bool {
    let PrepShape { heads, d, dv, r } = shape;
    let [c, n, n2, n3] = x.ne();
    x.ty() == types::F32
        && x.is_contiguous()
        && c == heads * (d + r * (d + dv))
        && n2 == 1
        && n3 == 1
        && decay.ty() == types::F32
        && decay.nb()[0] == 4
        && decay.ne() == [heads, n, 1, 1]
        && (1..=256).contains(&d)
        && (1..=d).contains(&dv)
        && r >= 1
}

/// `rms_norm(o · silu(gate), eps) · w` per head of `o` (F32 `[dv, heads, n]`, rows contiguous,
/// any strides), `gate` (F32 `[dv · heads, n]`, rows contiguous) and `w` (F32, `dv · heads` or a
/// divisor of it, broadcast): F32 `[dv · heads, n]`, what `mul(rms_norm(reshape(mul(cont(o),
/// silu(gate)), [dv, heads, n])), w)` gives, bit for bit. Whether it fits: [`out_fits`].
pub fn out<'a>(
    ctx: &'a Context,
    o: Tensor<'a>,
    gate: Tensor<'a>,
    w: Tensor<'a>,
    eps: f32,
) -> Tensor<'a> {
    let [dv, heads, n, _] = o.ne();
    ctx.external_with(
        &OUT,
        types::F32,
        [dv * heads, n, 1, 1],
        &[o, gate, w],
        &[eps.to_bits() as i32],
    )
}

/// Whether [`out`] takes `o`, `gate` and `w`.
pub fn out_fits(o: Tensor<'_>, gate: Tensor<'_>, w: Tensor<'_>) -> bool {
    let [dv, heads, n, n3] = o.ne();
    let wl = w.elements() as i64;
    o.ty() == types::F32
        && o.nb()[0] == 4
        && n3 == 1
        && (1..=256).contains(&dv)
        && gate.ty() == types::F32
        && gate.nb()[0] == 4
        && gate.ne() == [dv * heads, n, 1, 1]
        && w.ty() == types::F32
        && w.is_contiguous()
        && wl > 0
        && (dv * heads) % wl == 0
}

/// ggml-cpu's `rms_norm` of `x` (the sum of squares in f64, `1 / sqrt(mean + eps)`).
fn rms_norm(x: &[f32], eps: f32, out: &mut [f32]) {
    let sum: f64 = x.iter().map(|&v| f64::from(v * v)).sum();
    let mean = (sum / x.len() as f64) as f32;
    let s = 1.0 / (mean + eps).sqrt();
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v * s;
    }
}

/// ggml's sigmoid (`1 / (1 + e^-x)`).
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// ggml's silu.
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// ggml's softplus.
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// Token `t`'s logits row of `l`.
///
/// # Safety
/// `l` is a host F32 tensor of at least `t + 1` rows.
unsafe fn row(l: &ffi::ggml_tensor, t: usize) -> &[f32] {
    // SAFETY: as the caller promises.
    unsafe {
        std::slice::from_raw_parts(
            (l.data as *const u8).add(t * l.nb[1]) as *const f32,
            l.ne[0] as usize,
        )
    }
}

/// The `k` experts of token `t` as the kernel (and ggml-cuda's argsort) picks them, with
/// their sigmoids.
///
/// # Safety
/// `l` and `b` are the router node's host sources.
unsafe fn pick(l: &ffi::ggml_tensor, b: &ffi::ggml_tensor, t: usize, k: usize) -> Vec<(i32, f32)> {
    // SAFETY: as the caller promises.
    unsafe {
        let r = row(l, t);
        let bias = std::slice::from_raw_parts(b.data as *const f32, r.len());
        let probs: Vec<f32> = r.iter().map(|&x| sigmoid(x)).collect();
        let sel: Vec<f32> = probs.iter().zip(bias).map(|(p, b)| p + b).collect();
        bitonic_desc(&sel)[..k]
            .iter()
            .map(|&e| (e as i32, probs[e]))
            .collect()
    }
}

/// ggml-cuda's descending argsort of `x` (argsort.cu's bitonic network over the row padded to
/// a power of 2, `bitonic_step`'s compare-exchanges stage by stage). It is not stable: tied
/// values come out in the network's order, which the router kernel reproduces.
pub(crate) fn bitonic_desc(x: &[f32]) -> Vec<usize> {
    let n = x.len();
    let pad = n.next_power_of_two();
    let mut d: Vec<usize> = (0..pad).collect();
    let mut k = 2;
    while k <= pad {
        let mut j = k / 2;
        while j > 0 {
            for col in 0..pad {
                let ixj = col ^ j;
                if ixj <= col {
                    continue;
                }
                let (a, b) = (d[col], d[ixj]);
                let swap = if col & k == 0 {
                    a >= n || (b < n && x[a] < x[b])
                } else {
                    b >= n || (a < n && x[a] > x[b])
                };
                if swap {
                    d.swap(col, ixj);
                }
            }
            j /= 2;
        }
        k *= 2;
    }
    d.truncate(n);
    d
}

unsafe fn cpu_router_ids(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `router`, host tensors.
    unsafe {
        let (l, b) = (&*dst.src[0], &*dst.src[1]);
        let k = dst.ne[0] as usize;
        for t in (ith..dst.ne[1] as usize).step_by(nth) {
            let out = (dst.data as *mut i32).add(t * k);
            for (r, (e, _)) in pick(l, b, t, k).into_iter().enumerate() {
                *out.add(r) = e;
            }
        }
    }
}

unsafe fn cpu_router_w(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `router`, host tensors.
    unsafe {
        let (l, b) = (&*dst.src[0], &*dst.src[1]);
        let p = crate::ggml::external_params(dst);
        let (norm, clamp_min) = (p[0] != 0, f32::from_bits(p[1] as u32));
        let scale = (p[2] != 0).then(|| f32::from_bits(p[3] as u32));
        let k = dst.ne[1] as usize;
        for t in (ith..dst.ne[2] as usize).step_by(nth) {
            let mut w: Vec<f32> = pick(l, b, t, k).into_iter().map(|(_, p)| p).collect();
            if norm {
                let sum = w.iter().sum::<f32>().max(clamp_min);
                w.iter_mut().for_each(|x| *x /= sum);
            }
            if let Some(s) = scale {
                w.iter_mut().for_each(|x| *x *= s);
            }
            let out = (dst.data as *mut f32).add(t * k);
            for (r, x) in w.into_iter().enumerate() {
                *out.add(r) = x;
            }
        }
    }
}

unsafe fn cpu_act(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `act`, host tensors, contiguous.
    unsafe {
        let x = &*dst.src[0];
        let c = f32::from_bits(crate::ggml::external_params(dst)[0] as u32);
        let len = (0..4).map(|i| dst.ne[i] as usize).product::<usize>();
        let (src, out) = (x.data as *const f32, dst.data as *mut f32);
        for i in (ith..len).step_by(nth) {
            let mut v = *src.add(i);
            if c > 0.0 {
                v = c * (v * (1.0 / c)).tanh();
            }
            let r = v.max(0.0);
            *out.add(i) = r * r;
        }
    }
}

unsafe fn cpu_decay(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `decay`, host tensors.
    unsafe {
        let (alpha, dt, a) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let h = dst.ne[0] as usize;
        let dt = std::slice::from_raw_parts(dt.data as *const f32, h);
        let a = std::slice::from_raw_parts(a.data as *const f32, h);
        for t in (ith..dst.ne[1] as usize).step_by(nth) {
            let r = row(alpha, t);
            let out = (dst.data as *mut f32).add(t * h);
            for i in 0..h {
                *out.add(i) = softplus(r[i] + dt[i]) * a[i];
            }
        }
    }
}

unsafe fn cpu_prep(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `prep`, host tensors.
    unsafe {
        let (x, decay) = (&*dst.src[0], &*dst.src[1]);
        let p = crate::ggml::external_params(dst);
        let (h, d, dv, r) = (p[0] as usize, p[1] as usize, p[2] as usize, p[3] as usize);
        let (eps, scale) = (f32::from_bits(p[4] as u32), f32::from_bits(p[5] as u32));
        let n = x.ne[1] as usize;
        let part = h * d * r * n;
        let (base, tok) = (dst.data as *mut f32, r * h * d);
        let mut y = vec![0.0f32; d];
        for t in (ith..n).step_by(nth) {
            let xr = std::slice::from_raw_parts(
                (x.data as *const u8).add(t * x.nb[1]) as *const f32,
                x.ne[0] as usize,
            );
            let dr = row(decay, t);
            // Only this token's parts of the four outputs: the workers write disjoint tokens.
            let at_t = t * tok;
            let qo = std::slice::from_raw_parts_mut(base.add(at_t), tok);
            let ko = std::slice::from_raw_parts_mut(base.add(part + at_t), tok);
            let vo = std::slice::from_raw_parts_mut(base.add(2 * part + at_t), tok);
            let go = std::slice::from_raw_parts_mut(base.add(3 * part + t * r * h), r * h);
            for s in 0..r {
                for j in 0..h {
                    let at = (s * h + j) * d;
                    // The query on the last step.
                    if s == r - 1 {
                        rms_norm(&xr[j * d..(j + 1) * d], eps, &mut y);
                        for (o, v) in qo[at..at + d].iter_mut().zip(&y) {
                            *o = v * scale;
                        }
                    } else {
                        qo[at..at + d].fill(0.0);
                    }
                    let k0 = h * d + (s * h + j) * d;
                    rms_norm(&xr[k0..k0 + d], eps, &mut y);
                    for (o, v) in ko[at..at + d].iter_mut().zip(&y) {
                        *o = v * scale;
                    }
                    let v0 = h * d * (1 + r) + (s * h + j) * dv;
                    let vt = &mut vo[at..at + d];
                    vt[..dv].copy_from_slice(&xr[v0..v0 + dv]);
                    vt[dv..].fill(0.0);
                    go[s * h + j] = if s == 0 { dr[j] } else { 0.0 };
                }
            }
        }
    }
}

unsafe fn cpu_out(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `out`, host tensors.
    unsafe {
        let (o, gate, w) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let eps = f32::from_bits(crate::ggml::external_params(dst)[0] as u32);
        let (dv, heads, n) = (o.ne[0] as usize, o.ne[1] as usize, o.ne[2] as usize);
        let wl = (0..4).map(|i| w.ne[i] as usize).product::<usize>();
        let w = std::slice::from_raw_parts(w.data as *const f32, wl);
        let mut y = vec![0.0f32; dv];
        let mut z = vec![0.0f32; dv];
        for t in (ith..n).step_by(nth) {
            let g = row(gate, t);
            for h in 0..heads {
                let orow = (o.data as *const u8).add(t * o.nb[2] + h * o.nb[1]) as *const f32;
                for i in 0..dv {
                    *y.get_unchecked_mut(i) = *orow.add(i) * silu(g[h * dv + i]);
                }
                rms_norm(&y, eps, &mut z);
                let out = (dst.data as *mut f32).add((t * heads + h) * dv);
                for i in 0..dv {
                    *out.add(i) = z[i] * w[(h * dv + i) % wl];
                }
            }
        }
    }
}

/// `legion_nc_router` (`src/cuda/nc_ops.cu`).
#[cfg(feature = "cuda")]
#[repr(C)]
struct Router {
    logits: *const f32,
    bias: *const f32,
    ids: *mut i32,
    w: *mut f32,
    ld: i64,
    n_expert: i32,
    k: i32,
    n: i32,
    norm: i32,
    scaled: i32,
    clamp_min: f32,
    scale: f32,
}

/// `legion_nc_act`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Act {
    x: *const f32,
    y: *mut f32,
    len: i64,
    clamped: i32,
    inv_c: f32,
    c: f32,
}

/// `legion_nc_decay`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Decay {
    alpha: *const f32,
    dt: *const f32,
    a: *const f32,
    dst: *mut f32,
    ld: i64,
    heads: i32,
    n: i32,
}

/// `legion_nc_out`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Out {
    o: *const f32,
    gate: *const f32,
    w: *const f32,
    dst: *mut f32,
    o_t: i64,
    o_h: i64,
    gate_ld: i64,
    heads: i32,
    dv: i32,
    n: i32,
    w_len: i32,
    eps: f32,
}

/// `legion_nc_prep`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Prep {
    x: *const f32,
    decay: *const f32,
    q: *mut f32,
    x_ld: i64,
    decay_ld: i64,
    heads: i32,
    d: i32,
    dv: i32,
    r: i32,
    n: i32,
    eps: f32,
    scale: f32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_nc_prep_launch(p: *const Prep, stream: *mut c_void) -> i32;
    fn legion_nc_out_launch(p: *const Out, stream: *mut c_void) -> i32;
    fn legion_nc_router_launch(p: *const Router, stream: *mut c_void) -> i32;
    fn legion_nc_act_launch(p: *const Act, stream: *mut c_void) -> i32;
    fn legion_nc_decay_launch(p: *const Decay, stream: *mut c_void) -> i32;
}

#[cfg(feature = "cuda")]
fn status(name: &str, r: i32) -> Result<(), String> {
    match r {
        0 => Ok(()),
        e => Err(format!("{name}: CUDA error {e}")),
    }
}

/// The ids node: the weights node's kernel writes the ids.
#[cfg(feature = "cuda")]
unsafe fn cuda_router_ids(_dst: &ffi::ggml_tensor, _stream: *mut c_void) -> Result<(), String> {
    Ok(())
}

#[cfg(feature = "cuda")]
unsafe fn cuda_router_w(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `router`, device tensors of the stream's device; nothing reads
    // the ids node's memory before this node.
    unsafe {
        let (l, b, ids) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let p = crate::ggml::external_params(dst);
        let r = Router {
            logits: l.data as *const f32,
            bias: b.data as *const f32,
            ids: ids.data as *mut i32,
            w: dst.data as *mut f32,
            ld: l.nb[1] as i64 / 4,
            n_expert: l.ne[0] as i32,
            k: dst.ne[1] as i32,
            n: dst.ne[2] as i32,
            norm: p[0],
            scaled: p[2],
            clamp_min: f32::from_bits(p[1] as u32),
            scale: f32::from_bits(p[3] as u32),
        };
        status("nc_router", legion_nc_router_launch(&r, stream))
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_act(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `act`, device tensors of the stream's device, contiguous.
    unsafe {
        let x = &*dst.src[0];
        let c = f32::from_bits(crate::ggml::external_params(dst)[0] as u32);
        let a = Act {
            x: x.data as *const f32,
            y: dst.data as *mut f32,
            len: (0..4).map(|i| dst.ne[i]).product(),
            clamped: i32::from(c > 0.0),
            inv_c: if c > 0.0 { 1.0 / c } else { 1.0 },
            c,
        };
        status("nc_act", legion_nc_act_launch(&a, stream))
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_decay(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `decay`, device tensors of the stream's device.
    unsafe {
        let (alpha, dt, a) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let d = Decay {
            alpha: alpha.data as *const f32,
            dt: dt.data as *const f32,
            a: a.data as *const f32,
            dst: dst.data as *mut f32,
            ld: alpha.nb[1] as i64 / 4,
            heads: dst.ne[0] as i32,
            n: dst.ne[1] as i32,
        };
        status("nc_decay", legion_nc_decay_launch(&d, stream))
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_prep(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `prep`, device tensors of the stream's device.
    unsafe {
        let (x, decay) = (&*dst.src[0], &*dst.src[1]);
        let p = crate::ggml::external_params(dst);
        let q = Prep {
            x: x.data as *const f32,
            decay: decay.data as *const f32,
            q: dst.data as *mut f32,
            x_ld: x.nb[1] as i64 / 4,
            decay_ld: decay.nb[1] as i64 / 4,
            heads: p[0],
            d: p[1],
            dv: p[2],
            r: p[3],
            n: x.ne[1] as i32,
            eps: f32::from_bits(p[4] as u32),
            scale: f32::from_bits(p[5] as u32),
        };
        status("nc_prep", legion_nc_prep_launch(&q, stream))
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_out(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `out`, device tensors of the stream's device.
    unsafe {
        let (o, gate, w) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let p = Out {
            o: o.data as *const f32,
            gate: gate.data as *const f32,
            w: w.data as *const f32,
            dst: dst.data as *mut f32,
            o_t: o.nb[2] as i64 / 4,
            o_h: o.nb[1] as i64 / 4,
            gate_ld: gate.nb[1] as i64 / 4,
            heads: o.ne[1] as i32,
            dv: o.ne[0] as i32,
            n: o.ne[2] as i32,
            w_len: (0..4).map(|i| w.ne[i]).product::<i64>() as i32,
            eps: f32::from_bits(crate::ggml::external_params(dst)[0] as u32),
        };
        status("nc_out", legion_nc_out_launch(&p, stream))
    }
}
