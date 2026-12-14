//! Int8-row matmuls (#1392): weights as int8 codes with one FP32 scale per output row, the form
//! Basalt's packs store their dense projections in (Basalt, github.com/jesdga95/basalt, MIT,
//! Jesús Gulfo: `include/basalt/prefill/i8_gemm.hpp`), read as stored.
//!
//! A weight is an `I8` tensor `[k, m]` (output row `j` is bytes `j·k .. (j+1)·k`) and its scale
//! an F32 `[m]` tensor (`<name>.scale`), listed under [`KEY`] so that
//! [`crate::model::core::linear::Linear::mul_mat`] routes it here. [`mul_mat`] picks by the
//! step's token count:
//!
//! - up to [`GEMV_MAX_N`] tokens (decode, and verify steps of few sequences): W8A16, the F32
//!   activations as they are; one warp per row converts the codes to F32 (exact) and sums the
//!   products in F32, then times the row's scale.
//! - more tokens (prompt steps, wide verify steps) on GPUs with int8 tensor cores (sm_80+): W8A8
//!   as Basalt runs its prompt steps. [`quantize`] gives every token its own scale
//!   `s = amax / 127` and codes `rint(x · (127 / amax))` clamped to ±127 (once per activation
//!   for all the matmuls that read it, [`Context::shared_node`]); the GEMMs sum each output over
//!   the whole `k` exactly in int32 on `mma.sync m16n8k32` s8 and scale it once,
//!   `(f32) sum · s_t · s_j`. Those bits depend neither on the token count nor on the GEMM's
//!   tile, so the CPU implementation has them too.
//! - K-group activations (#1392 part 5, opt-in, [`set_act_group`], `legion serve
//!   --i8-act-group`): every group of 32, 64 or 128 values of a token gets its own scale instead
//!   (the granularity of Q8_0's blocks at 32); the GEMMs fold each output's exact int32 sum over
//!   [`fold_width`] values of `k` into an F32 sum, `acc = fma((f32) sum, s_group, acc)` in `k`
//!   order, and scale by `s_j` at the end, again the same bits at any token count and tile.
//!
//! The kernels are `src/cuda/i8_mm.cu` (device code; launched from here).

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

#[cfg(test)]
mod tests;

/// The metadata key listing the int8-row weights (`I8` codes with an F32 `.scale` per row).
pub const KEY: &str = "legion.tensor_extra.int8_rows";

/// Most tokens the F32 GEMV takes in one launch; above, the W8A8 GEMMs (or, before sm_80, the
/// GEMV over chunks of this many).
pub const GEMV_MAX_N: i64 = 8;

/// `k` must be a multiple of this (the GEMMs' K step and the GEMV's 16-byte loads over a warp).
pub const K_ALIGN: i64 = 128;

/// [`Context::shared_node`] key of an activation's [`quantize`].
const QUANT_KEY: &str = "i8_quant";

/// The K-group sizes [`set_act_group`] takes (0: one scale a token).
pub const ACT_GROUPS: [i64; 4] = [0, 32, 64, 128];

static ACT_GROUP: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

/// The activations' scale granularity of the W8A8 prompt GEMMs (#1392 part 5, `legion serve
/// --i8-act-group`): one scale per token (0, the default, Basalt's recipe) or per group of 32,
/// 64 or 128 values of a token. Set before graphs are built.
pub fn set_act_group(g: i64) {
    assert!(ACT_GROUPS.contains(&g), "i8_mm: activation group {g}");
    ACT_GROUP.store(g, std::sync::atomic::Ordering::Relaxed);
}

/// [`set_act_group`]'s value.
pub fn act_group() -> i64 {
    ACT_GROUP.load(std::sync::atomic::Ordering::Relaxed)
}

/// The K values the W8A8 GEMMs sum in int32 before folding them into F32 with a group scale, for
/// groups of `g` (> 0): the group, at most 64 (one K step of the 128-row tile).
pub fn fold_width(g: i64) -> i64 {
    g.min(64)
}

/// How many F32 scales [`quantize`] writes for `n` tokens of `k` with groups of `g` (0: one a
/// token): group `i` of token `t` at `i · n + t`.
fn scale_count(k: i64, n: i64, g: i64) -> i64 {
    if g == 0 { n } else { k / g * n }
}

/// One token's int8 rows over groups of `g` values (0: the whole row, [`quantize_token`]): the
/// codes and each group's scale.
pub fn quantize_groups(x: &[f32], g: usize) -> (Vec<i8>, Vec<f32>) {
    if g == 0 {
        let (q, s) = quantize_token(x);
        return (q, vec![s]);
    }
    assert!(
        x.len() % g == 0,
        "i8_mm: {} values in groups of {g}",
        x.len()
    );
    let mut q = Vec::with_capacity(x.len());
    let mut s = Vec::with_capacity(x.len() / g);
    for c in x.chunks(g) {
        let (cq, cs) = quantize_token(c);
        q.extend(cq);
        s.push(cs);
    }
    (q, s)
}

static I8_QUANT: ExternalOp = ExternalOp {
    name: "i8_quant",
    cpu: cpu_quant,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::quant),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static I8_GATE: ExternalOp = ExternalOp {
    name: "i8_gate",
    cpu: cpu_gate,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::gate),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static I8_MM: ExternalOp = ExternalOp {
    name: "i8_mm",
    cpu: cpu_mm,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::mm),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Node parameter 0 of an [`I8_MM`] node: its input is F32 activations (the GEMV) or a
/// [`quantize`] (the GEMMs).
const MODE_F32: i32 = 0;
const MODE_Q: i32 = 1;

/// Where [`quantize`] puts `n` tokens of `k` with groups of `g` ([`set_act_group`]): the codes
/// `[k, n]` at 0, the F32 scales (`[n]`, or `[n, k / g]` group-major) at the returned offset,
/// and the total bytes.
pub fn layout(k: i64, n: i64, g: i64) -> (usize, usize) {
    let codes = (k * n) as usize;
    (codes, codes + 4 * scale_count(k, n, g) as usize)
}

/// One token's int8 row: its codes and its scale `amax / 127` (0 and zero codes for an all-zero
/// token), in IEEE F32 with round to nearest, ties to even: the CUDA kernel's bits.
pub fn quantize_token(x: &[f32]) -> (Vec<i8>, f32) {
    let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let q = x
        .iter()
        .map(|&v| (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8)
        .collect();
    (q, amax / 127.0)
}

/// Whether the current GPU has the int8 tensor cores the GEMMs run on (sm_80+); false without
/// CUDA (the CPU implements both paths; [`mul_mat_q`] takes the W8A8 one there).
fn tensor_cores() -> bool {
    crate::model::dense_mv::compute_capability().is_some_and(|cc| cc >= 80)
}

/// Whether [`mul_mat`] takes a weight of `k` values per row.
pub fn takes_k(k: i64) -> bool {
    k > 0 && k % K_ALIGN == 0
}

/// `x` (F32 `[k, n, ..]`) as per-token int8 rows: I8 `[layout(k, n, g).1]`, the codes `[k, n]`
/// then the F32 scales ([`quantize_groups`] of each token, `g` [`act_group`]).
pub fn quantize<'a>(ctx: &'a Context, x: Tensor<'a>) -> Tensor<'a> {
    quantize_g(ctx, x, act_group())
}

/// [`quantize`] with groups of `g`.
fn quantize_g<'a>(ctx: &'a Context, x: Tensor<'a>, g: i64) -> Tensor<'a> {
    let x = f32_rows(ctx, x);
    let [k, n1, n2, n3] = x.ne();
    assert!(k % 4 == 0, "int8 rows: k a multiple of 4, not {k}");
    assert!(g == 0 || k % g == 0, "int8 rows: k {k} in groups of {g}");
    let (_, total) = layout(k, n1 * n2 * n3, g);
    ctx.external_with(
        &I8_QUANT,
        types::I8,
        [total as i64, 1, 1, 1],
        &[x],
        &[g as i32],
    )
}

/// [`quantize`] of `x` (F32 `[k, n]`, rows as the kernels read them, see [`quantize_dot_fits`])
/// and `w · x` per token from one op reading `x` once (#1392): `(xq, g)`, `xq` the bytes of
/// [`quantize`]`(x)` and `g` F32 `[1, n]` with the bits of ggml-cuda's `mul_mat_vec_f` of `mul_mat(w,
/// x)` for `w` F32 `[k, 1]` (a MoE layer's shared-expert gate logit; the same order as
/// `fp8_act::plain_dot`'s). The node holds `xq`, then `g`.
pub fn quantize_dot<'a>(
    ctx: &'a Context,
    x: Tensor<'a>,
    w: Tensor<'a>,
) -> (Tensor<'a>, Tensor<'a>) {
    quantize_dot_g(ctx, x, w, act_group())
}

/// [`quantize_dot`] with groups of `g`.
fn quantize_dot_g<'a>(
    ctx: &'a Context,
    x: Tensor<'a>,
    w: Tensor<'a>,
    g: i64,
) -> (Tensor<'a>, Tensor<'a>) {
    assert!(quantize_dot_fits(x, w), "i8_mm::quantize_dot: shapes");
    let [k, n, _, _] = x.ne();
    assert!(g == 0 || k % g == 0, "int8 rows: k {k} in groups of {g}");
    let (_, total) = layout(k, n, g);
    let node = ctx.external_with(
        &I8_QUANT,
        types::I8,
        [total as i64 + 4 * n, 1, 1, 1],
        &[x, w],
        &[g as i32],
    );
    let xq = ctx.view_1d(node, total as i64, 0);
    let dot = ctx.reinterpret(ctx.view_1d(node, 4 * n, total), types::F32, [1, n, 1, 1]);
    (xq, dot)
}

/// Whether [`quantize_dot`] takes `x` and `w` with ggml-cuda's bits for the dot: `x` F32 `[k,
/// n]` (more than 8 tokens, the GEMMs' steps) whose rows the kernels read in place, `k` a
/// multiple of 4 for which ggml's `mul_mat_vec_f` block is 256 threads, `w` F32 `[k, 1]`
/// contiguous in GPU memory, on a CUDA build.
pub fn quantize_dot_fits(x: Tensor<'_>, w: Tensor<'_>) -> bool {
    let [k, n, n2, n3] = x.ne();
    cfg!(feature = "cuda")
        && x.ty() == types::F32
        && n2 == 1
        && n3 == 1
        && n > GEMV_MAX_N
        && k % 4 == 0
        && crate::model::fp8_act::mmvf_block(k) == 256
        && rows_in_place(x)
        && w.ty() == types::F32
        && w.is_contiguous()
        && w.ne() == [k, 1, 1, 1]
        && !w.is_host()
        && !w.is_meta()
}

/// Whether `x`'s [`quantize`] is shared already (some matmul made it, or [`share_quantize`]).
pub fn has_quantize(ctx: &Context, x: Tensor<'_>) -> bool {
    ctx.has_shared_node(x, QUANT_KEY)
}

/// Makes `xq` (a [`quantize_dot`]'s) the quantization every int8 GEMM over `x` reads.
pub fn share_quantize<'a>(ctx: &'a Context, x: Tensor<'a>, xq: Tensor<'a>) {
    let [k, n1, n2, n3] = x.ne();
    assert_eq!(
        xq.elements(),
        layout(k, n1 * n2 * n3, act_group()).1,
        "i8_mm::share_quantize: not the quantization of {:?}",
        x.ne()
    );
    ctx.set_shared_node(x, QUANT_KEY, xq);
}

/// Whether [`f32_rows`] leaves the F32 `x` as it is (the kernels read its rows in place).
fn rows_in_place(x: Tensor<'_>) -> bool {
    let [_, n1, n2, _] = x.ne();
    let nb = x.nb();
    // SAFETY: a tensor of the context.
    let offs = unsafe { (*x.raw()).view_offs };
    nb[0] == 4
        && nb[1] % 16 == 0
        && offs % 16 == 0
        && (n2 == 1 || nb[2] == nb[1] * n1 as usize)
        && (x.ne()[3] == 1 || nb[3] == nb[2] * n2 as usize)
}

/// `x` as F32 rows the kernels read: contiguous after its first dimension, rows 16-byte
/// aligned apart (a cast or a copy where it is not).
fn f32_rows<'a>(ctx: &'a Context, x: Tensor<'a>) -> Tensor<'a> {
    let x = if x.ty() == types::F32 {
        x
    } else {
        ctx.cast(x, types::F32)
    };
    if rows_in_place(x) { x } else { ctx.cont(x) }
}

/// `w · x` for an int8-row weight `w` (I8 `[k, m]`) with row scales `scale` (F32 `[m]`) and
/// activations `x` (`[k, n, ..]`): F32 `[m, n, ..]` (see the module docs for the kernels).
/// `k` must be [`takes_k`].
pub fn mul_mat<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    scale: Tensor<'a>,
) -> Tensor<'a> {
    let [k, m, w2, w3] = w.ne();
    assert_eq!(w.ty(), types::I8, "int8 rows are I8");
    assert_eq!([w2, w3], [1, 1], "int8 rows: a 2-D weight");
    assert!(takes_k(k), "int8 rows: k a multiple of {K_ALIGN}, not {k}");
    assert_eq!(x.ne()[0], k, "int8 rows: x has {} values, w {k}", x.ne()[0]);
    assert!(
        scale.ty() == types::F32 && scale.is_contiguous() && scale.elements() as i64 == m,
        "int8 rows: an F32 scale per row ({m})"
    );
    let [_, n1, n2, n3] = x.ne();
    if n1 * n2 * n3 > GEMV_MAX_N && tensor_cores() && !debug_a16() {
        mul_mat_q(ctx, w, x, scale)
    } else {
        let x = f32_rows(ctx, x);
        ctx.external_with(
            &I8_MM,
            types::F32,
            [m, n1, n2, n3],
            &[w, scale, x],
            &[MODE_F32],
        )
    }
}

/// `w_i · x` for 2 or 3 int8-row weights `ws` (`(weight, scale)`, one `k`) and at most
/// [`GEMV_MAX_N`] tokens of `x`, in one GEMV launch (a decode step's projections of one input):
/// each result F32 `[m_i, n]`, contiguous, the values [`mul_mat`]'s GEMV gives.
pub fn mul_mat_many<'a>(
    ctx: &'a Context,
    ws: &[(Tensor<'a>, Tensor<'a>)],
    x: Tensor<'a>,
) -> Vec<Tensor<'a>> {
    assert!(
        (2..=3).contains(&ws.len()),
        "int8 rows: {} weights",
        ws.len()
    );
    let k = ws[0].0.ne()[0];
    for &(w, s) in ws {
        assert!(
            w.ty() == types::I8 && w.ne()[0] == k && w.ne()[2] == 1 && w.ne()[3] == 1,
            "int8 rows: weights of one k"
        );
        assert!(
            s.ty() == types::F32 && s.is_contiguous() && s.elements() as i64 == w.ne()[1],
            "int8 rows: an F32 scale per row"
        );
    }
    assert!(takes_k(k) && x.ne()[0] == k, "int8 rows: k {k}");
    let x = f32_rows(ctx, x);
    let n: i64 = x.ne()[1..].iter().product();
    assert!(n <= GEMV_MAX_N, "int8 rows: {n} tokens in one GEMV");
    let mut args = vec![ws[0].0, ws[0].1, x];
    for &(w, s) in &ws[1..] {
        args.extend([w, s]);
    }
    let total: i64 = ws.iter().map(|w| w.0.ne()[1]).sum();
    let node = ctx.external_with(&I8_MM, types::F32, [total * n, 1, 1, 1], &args, &[MODE_F32]);
    let mut off = 0;
    ws.iter()
        .map(|&(w, _)| {
            let m = w.ne()[1];
            let v = ctx.view_2d(node, [m, n], m as usize * 4, off);
            off += (m * n) as usize * 4;
            v
        })
        .collect()
}

/// `LEGION_DEBUG_I8_A16=1` (debug, quality references): every step on the W8A16 GEMV, the
/// activations unrounded, however many tokens (slow for prompt steps).
fn debug_a16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LEGION_DEBUG_I8_A16").is_ok_and(|v| v == "1"))
}

/// `LEGION_DEBUG_I8_UNFUSED=gate|many|all` (debug, A/Bs): the gated projections on ggml's ops
/// and [`quantize`] (`gate`), each weight on its own GEMV (`many`), or both.
pub fn debug_unfused(what: &str) -> bool {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let v = V.get_or_init(|| std::env::var("LEGION_DEBUG_I8_UNFUSED").unwrap_or_default());
    v == what || v == "all"
}

/// [`mul_mat`]'s W8A8 path at any token count: `x` quantized ([`quantize`], once per `x` for
/// every matmul that reads it), then the int8 GEMM. Needs int8 tensor cores (sm_80+) on a GPU.
pub fn mul_mat_q<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    scale: Tensor<'a>,
) -> Tensor<'a> {
    mul_mat_q_g(ctx, w, x, scale, act_group())
}

/// [`mul_mat_q`] with activation groups of `g`.
fn mul_mat_q_g<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    scale: Tensor<'a>,
    g: i64,
) -> Tensor<'a> {
    let m = w.ne()[1];
    let [_, n1, n2, n3] = x.ne();
    let xq = ctx.shared_node(x, QUANT_KEY, || quantize_g(ctx, x, g));
    ctx.external_with(
        &I8_MM,
        types::F32,
        [m, n1, n2, n3],
        &[w, scale, xq],
        &[MODE_Q, g as i32],
    )
}

/// Where an operand of [`gate_quantize`] holds its values, in floats: value `i` of token `t` at
/// `t · ld + (i / run) · stride + i % run` (rows, or a view of heads in runs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub ld: i64,
    pub run: i64,
    pub stride: i64,
}

/// Most values a token [`gate_quantize`] takes (its CTA holds them in 48 KiB of shared memory).
pub const GATE_MAX_K: i64 = 12 * 1024;

/// `x · sigmoid(g)` for `n` tokens of `k` values (`x`, `g` F32 where [`Rows`] say) as
/// [`quantize`]'s per-token int8 rows, in one op: the gated values are never written as F32
/// (the sigmoid output gate in front of qwen4exp's `attn_output` and `ssm_out`, as
/// `crate::model::core::gate_q8` does for Q8_0 weights).
pub fn gate_quantize<'a>(
    ctx: &'a Context,
    x: Tensor<'a>,
    xr: Rows,
    g: Tensor<'a>,
    gr: Rows,
    k: i64,
    n: i64,
) -> Tensor<'a> {
    gate_quantize_g(ctx, x, xr, g, gr, k, n, act_group())
}

/// [`gate_quantize`] with groups of `group`.
#[allow(clippy::too_many_arguments)]
fn gate_quantize_g<'a>(
    ctx: &'a Context,
    x: Tensor<'a>,
    xr: Rows,
    g: Tensor<'a>,
    gr: Rows,
    k: i64,
    n: i64,
    group: i64,
) -> Tensor<'a> {
    assert!(takes_k(k) && k <= GATE_MAX_K, "i8_gate: {k} values a token");
    assert!(ACT_GROUPS.contains(&group), "i8_gate: groups of {group}");
    assert!(
        x.ty() == types::F32 && g.ty() == types::F32,
        "i8_gate: F32 operands"
    );
    for r in [xr, gr] {
        assert!(
            r.run > 0 && r.ld >= 0 && r.stride >= 0,
            "i8_gate: rows {r:?}"
        );
    }
    let (_, total) = layout(k, n, group);
    let params = [
        k, n, xr.ld, xr.run, xr.stride, gr.ld, gr.run, gr.stride, group,
    ]
    .map(|v| i32::try_from(v).expect("i8_gate: a parameter past i32"));
    ctx.external_with(
        &I8_GATE,
        types::I8,
        [total as i64, 1, 1, 1],
        &[x, g],
        &params,
    )
}

/// `w · xq` (F32 `[m, n]`) for `xq` a [`quantize`] or [`gate_quantize`] of `n` tokens (with
/// [`act_group`]'s groups): the W8A8 GEMMs.
pub fn mul_mat_xq<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    scale: Tensor<'a>,
    xq: Tensor<'a>,
    n: i64,
) -> Tensor<'a> {
    let m = w.ne()[1];
    let g = act_group() as i32;
    ctx.external_with(
        &I8_MM,
        types::F32,
        [m, n, 1, 1],
        &[w, scale, xq],
        &[MODE_Q, g],
    )
}

/// Whether the GEMMs run `n` tokens on this GPU (int8 tensor cores, more than
/// [`GEMV_MAX_N`] tokens): where [`gate_quantize`] and [`mul_mat_xq`] are the prompt path.
pub fn takes_gemm(n: i64) -> bool {
    n > GEMV_MAX_N && tensor_cores() && !debug_a16()
}

/// `x · sigmoid(g)`, as the kernel computes it.
fn gate_value(x: f32, g: f32) -> f32 {
    x * (1.0 / (1.0 + (-g).exp()))
}

unsafe fn cpu_gate(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `gate_quantize`, host tensors, rows as its parameters say.
    unsafe {
        let p = crate::ggml::external_params(dst);
        let [k, n, x_ld, x_run, x_stride, g_ld, g_run, g_stride, group] =
            std::array::from_fn(|i| p[i] as usize);
        let (x, g) = (dst.src[0].as_ref().unwrap(), dst.src[1].as_ref().unwrap());
        let at = |i: usize, run: usize, stride: usize| (i / run) * stride + i % run;
        let (codes, _) = layout(k as i64, n as i64, group as i64);
        let out = dst.data as *mut u8;
        let scales = out.add(codes) as *mut f32;
        let (xp, gp) = (x.data as *const f32, g.data as *const f32);
        for t in (ith..n).step_by(nth) {
            let mut v: Vec<f32> = (0..k)
                .map(|i| *xp.add(t * x_ld + at(i, x_run, x_stride)))
                .collect();
            for (i, a) in v.iter_mut().enumerate() {
                *a = gate_value(*a, *gp.add(t * g_ld + at(i, g_run, g_stride)));
            }
            let (q, s) = quantize_groups(&v, group);
            std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, out.add(t * k), k);
            for (i, s) in s.into_iter().enumerate() {
                scales.add(i * n + t).write_unaligned(s);
            }
        }
    }
}

unsafe fn cpu_quant(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `quantize`, host tensors, x rows as `f32_rows` left them.
    unsafe {
        let x = &*dst.src[0];
        let k = x.ne[0] as usize;
        let n = (x.ne[1] * x.ne[2] * x.ne[3]) as usize;
        let ld = x.nb[1] / 4;
        let group = crate::ggml::external_params(dst)[0] as usize;
        let (codes, total) = layout(k as i64, n as i64, group as i64);
        let out = dst.data as *mut u8;
        let scales = out.add(codes) as *mut f32;
        // `quantize_dot`: the dot with w after the quantization (in K order: the reference).
        let w = dst.src[1]
            .as_ref()
            .map(|w| std::slice::from_raw_parts(w.data as *const f32, k));
        for t in (ith..n).step_by(nth) {
            let row = std::slice::from_raw_parts((x.data as *const f32).add(t * ld), k);
            let (q, s) = quantize_groups(row, group);
            std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, out.add(t * k), k);
            for (i, s) in s.into_iter().enumerate() {
                scales.add(i * n + t).write_unaligned(s);
            }
            if let Some(w) = w {
                let d = row.iter().zip(w).fold(0f32, |a, (x, w)| x.mul_add(*w, a));
                (out.add(total) as *mut f32).add(t).write_unaligned(d);
            }
        }
    }
}

unsafe fn cpu_mm(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat`, host tensors.
    unsafe {
        let (w, sc, x) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let (k, m) = (w.ne[0] as usize, w.ne[1] as usize);
        let n = (dst.ne[1] * dst.ne[2] * dst.ne[3]) as usize;
        let wb = std::slice::from_raw_parts(w.data as *const i8, k * m);
        let ws = std::slice::from_raw_parts(sc.data as *const f32, m);
        let out = dst.data as *mut f32;
        let params = crate::ggml::external_params(dst);
        if params[0] == MODE_Q {
            let group = params[1] as usize;
            let xq = std::slice::from_raw_parts(x.data as *const i8, k * n);
            let (codes, _) = layout(k as i64, n as i64, group as i64);
            let xs = (x.data as *const u8).add(codes) as *const f32;
            let dot = |a: &[i8], b: &[i8]| -> i32 {
                a.iter()
                    .zip(b)
                    .map(|(&a, &b)| i32::from(a) * i32::from(b))
                    .sum()
            };
            for j in (ith..m).step_by(nth) {
                let row = &wb[j * k..(j + 1) * k];
                for t in 0..n {
                    let col = &xq[t * k..(t + 1) * k];
                    *out.add(t * m + j) = if group == 0 {
                        dot(row, col) as f32 * xs.add(t).read_unaligned() * ws[j]
                    } else {
                        // The GEMMs' order: each fold's int sum, in k order.
                        let fw = fold_width(group as i64) as usize;
                        let mut acc = 0f32;
                        for c in 0..k / fw {
                            let s = xs.add(c * fw / group * n + t).read_unaligned();
                            let r = c * fw..(c + 1) * fw;
                            acc = (dot(&row[r.clone()], &col[r]) as f32).mul_add(s, acc);
                        }
                        acc * ws[j]
                    };
                }
            }
        } else {
            // One weight, or several (`mul_mat_many`): each output after the one before.
            let n = (x.ne[1] * x.ne[2] * x.ne[3]) as usize;
            let ld = x.nb[1] / 4;
            let mut out = out;
            let mut weights = vec![(wb, ws, m)];
            for i in (3..dst.src.len() - 1).step_by(2) {
                let (Some(w), Some(s)) = (dst.src[i].as_ref(), dst.src[i + 1].as_ref()) else {
                    break;
                };
                let m = w.ne[1] as usize;
                weights.push((
                    std::slice::from_raw_parts(w.data as *const i8, k * m),
                    std::slice::from_raw_parts(s.data as *const f32, m),
                    m,
                ));
            }
            for (wb, ws, m) in weights {
                for j in (ith..m).step_by(nth) {
                    let row = &wb[j * k..(j + 1) * k];
                    for t in 0..n {
                        let col = std::slice::from_raw_parts((x.data as *const f32).add(t * ld), k);
                        let s: f32 = row.iter().zip(col).map(|(&a, &b)| f32::from(a) * b).sum();
                        *out.add(t * m + j) = s * ws[j];
                    }
                }
                out = out.add(m * n);
            }
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::{c_int, c_void};
    use std::sync::atomic::{AtomicI8, Ordering};

    use super::{GEMV_MAX_N, K_ALIGN, MODE_Q, fold_width, layout};

    /// The GEMMs' launches: kernel index (into `legion_i8_mm_kernels`) by tile, for per-token
    /// activations (`group` 0) or K groups (folded every 32 or 64 values).
    fn gemm_kernel(tile: usize, group: i64) -> usize {
        match group {
            0 => K_SKINNY + tile,
            g if fold_width(g) == 32 => K_GROUPED + tile,
            _ => K_GROUPED + GROUPED_TILES + tile,
        }
    }

    /// Slot of GEMM kernel `i` in `legion_i8_mm_smem` and `SMEM`.
    fn gemm_slot(i: usize) -> Option<usize> {
        if (K_SKINNY..K_GATE).contains(&i) {
            Some(i - K_SKINNY)
        } else if (K_GROUPED..KERNELS).contains(&i) {
            Some(GEMMS + i - K_GROUPED)
        } else {
            None
        }
    }
    use crate::ggml::ffi;

    /// `legion_i8_mm` in src/cuda/i8_mm.cu.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Params {
        w: *const i8,
        wscale: *const f32,
        x: *const f32,
        xq: *const i8,
        xs: *const f32,
        dst: *mut f32,
        k: i64,
        m: i64,
        n: i64,
        x_ld: i64,
        w_more: [*const i8; 2],
        wscale_more: [*const f32; 2],
        m_more: [i64; 2],
        group: i64,
    }

    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    /// Indices into `legion_i8_mm_kernels`: the quantization, the GEMV for 1 token (+ n - 1 for
    /// n tokens), the skinny GEMMs for 16 / 32 / 64 tokens a CTA, the 128 x 128 and 256 x 128
    /// GEMMs, the gate's quantization, the quantization with the dot, then the skinny and
    /// 128 x 128 GEMMs on K-group activations. `legion_i8_mm_smem` holds the GEMMs' shared
    /// memory in `gemm_slot` order.
    const K_QUANT: usize = 0;
    const K_GEMV: usize = 1;
    const K_SKINNY: usize = 9;
    const K_GATE: usize = 14;
    const K_QUANT_DOT: usize = 15;
    const K_GROUPED: usize = 16;
    const KERNELS: usize = 24;
    /// Tiles with a K-group form (skinny 16 / 32 / 64, 128 x 128), per fold width.
    const GROUPED_TILES: usize = 4;
    /// Tiles: skinny 16 / 32 / 64 tokens (`TILE_SKINNY + 0..3`), 128 x 128, 256 x 128 (only per
    /// token: the K-group form's F32 sums spill its registers).
    const TILE_SKINNY: usize = 0;
    const TILE_NARROW: usize = 3;
    const TILE_WIDE: usize = 4;
    const GEMMS: usize = 5;

    /// The 256-row tile where its tiles make at least this many waves of one CTA per SM (as
    /// the FP8 GEMM picks, src/cuda/fp8_mm.cu `GEMM8_WIDE_WAVES`), else the 128-row tile.
    const WIDE_WAVES: i64 = 8;

    /// Devices the shared-memory opt-ins cover.
    const DEVICES: usize = 64;

    unsafe extern "C" {
        static legion_i8_mm_kernels: [*const c_void; KERNELS];
        static legion_i8_mm_smem: [c_int; SLOTS];
        fn cudaLaunchKernel(
            func: *const c_void,
            grid: Dim3,
            block: Dim3,
            args: *mut *mut c_void,
            shared: usize,
            stream: *mut c_void,
        ) -> c_int;
        fn cudaGetDevice(device: *mut c_int) -> c_int;
        fn cudaDeviceGetAttribute(value: *mut c_int, attr: c_int, device: c_int) -> c_int;
        fn cudaFuncSetAttribute(func: *const c_void, attr: c_int, value: c_int) -> c_int;
        fn cudaGetLastError() -> c_int;
    }

    const FUNC_ATTR_MAX_DYNAMIC_SHARED: c_int = 8;
    const DEV_ATTR_SM_COUNT: c_int = 16;

    /// Each device's opt-in of each GEMM kernel (`gemm_slot`): 0 not yet, 1 done, -1 refused.
    static SMEM: [[AtomicI8; SLOTS]; DEVICES] =
        [const { [const { AtomicI8::new(0) }; SLOTS] }; DEVICES];

    /// GEMM kernels with a shared-memory size (`gemm_slot`).
    const SLOTS: usize = GEMMS + KERNELS - K_GROUPED;

    fn device() -> Result<c_int, String> {
        let mut dev = 0;
        // SAFETY: an out-parameter.
        if unsafe { cudaGetDevice(&mut dev) } != 0 || !(0..DEVICES as c_int).contains(&dev) {
            return Err("i8_mm: no current CUDA device".into());
        }
        Ok(dev)
    }

    fn sm_count(dev: c_int) -> i64 {
        let mut v = 0;
        // SAFETY: an out-parameter.
        if unsafe { cudaDeviceGetAttribute(&mut v, DEV_ATTR_SM_COUNT, dev) } != 0 {
            // SAFETY: clears the failed call's error.
            unsafe { cudaGetLastError() };
            return 1;
        }
        i64::from(v.max(1))
    }

    /// Kernel `i`'s launch with `p` (its parameter struct), with the GEMMs' dynamic shared
    /// memory (opted in first) or else `shared` bytes (at most 48 KiB, no opt-in).
    fn launch<P: Copy>(
        i: usize,
        grid: (u32, u32),
        block: u32,
        p: P,
        shared: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // SAFETY: constants of src/cuda/i8_mm.cu.
        let func = unsafe { legion_i8_mm_kernels[i] };
        let shared = if let Some(row) = gemm_slot(i) {
            // SAFETY: as above.
            let bytes = unsafe { legion_i8_mm_smem[row] };
            let slot = &SMEM[device()? as usize][row];
            let mut state = slot.load(Ordering::Relaxed);
            if state == 0 {
                // SAFETY: a kernel of the table and its shared memory size.
                state =
                    if unsafe { cudaFuncSetAttribute(func, FUNC_ATTR_MAX_DYNAMIC_SHARED, bytes) }
                        == 0
                    {
                        1
                    } else {
                        // SAFETY: clears the failed call's error.
                        unsafe { cudaGetLastError() };
                        -1
                    };
                slot.store(state, Ordering::Relaxed);
            }
            if state < 0 {
                return Err(format!("i8_mm: {bytes} bytes of shared memory refused"));
            }
            bytes as usize
        } else {
            shared
        };
        let mut p = p;
        let mut argv = [(&raw mut p).cast::<c_void>()];
        let grid = Dim3 {
            x: grid.0,
            y: grid.1,
            z: 1,
        };
        let block = Dim3 {
            x: block,
            y: 1,
            z: 1,
        };
        // SAFETY: a kernel of src/cuda/i8_mm.cu taking `P` (its parameter struct) by value
        // from the launch's copy of `p`; its pointers are device memory of the stream's device.
        match unsafe { cudaLaunchKernel(func, grid, block, argv.as_mut_ptr(), shared, stream) } {
            0 => Ok(()),
            e => Err(format!("i8_mm: CUDA error {e}")),
        }
    }

    fn blocks(n: i64, per: i64) -> Result<u32, String> {
        u32::try_from((n + per - 1) / per).map_err(|_| format!("i8_mm: {n} is too many"))
    }

    pub(super) unsafe fn quant(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `quantize`, device tensors.
        // `quantize_dot`: the gate vector w (source 1) at wscale, the dots after the scales.
        let dot = !dst.src[1].is_null();
        let group = i64::from(crate::ggml::external_params(dst)[0]);
        let p = unsafe {
            let x = &*dst.src[0];
            let (k, n) = (x.ne[0], x.ne[1] * x.ne[2] * x.ne[3]);
            let (codes, total) = layout(k, n, group);
            Params {
                w: std::ptr::null(),
                wscale: if dot {
                    (*dst.src[1]).data as *const f32
                } else {
                    std::ptr::null()
                },
                x: x.data as *const f32,
                xq: dst.data as *const i8,
                xs: (dst.data as *const u8).add(codes) as *const f32,
                dst: if dot {
                    (dst.data as *mut u8).add(total) as *mut f32
                } else {
                    std::ptr::null_mut()
                },
                k,
                m: 0,
                n,
                x_ld: (x.nb[1] / 4) as i64,
                w_more: [std::ptr::null(); 2],
                wscale_more: [std::ptr::null(); 2],
                m_more: [0; 2],
                group,
            }
        };
        if p.n == 0 {
            return Ok(());
        }
        let kernel = if dot { K_QUANT_DOT } else { K_QUANT };
        launch(kernel, (blocks(p.n, 1)?, 1), 256, p, 0, stream)
    }

    /// `legion_i8_gate` in src/cuda/i8_mm.cu.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GateParams {
        x: *const f32,
        g: *const f32,
        q: *mut i8,
        s: *mut f32,
        k: i64,
        n: i64,
        x_ld: i64,
        x_run: i64,
        x_stride: i64,
        g_ld: i64,
        g_run: i64,
        g_stride: i64,
        group: i64,
    }

    pub(super) unsafe fn gate(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        let p = crate::ggml::external_params(dst);
        let v = |i: usize| i64::from(p[i]);
        let (k, n) = (v(0), v(1));
        let (codes, _) = layout(k, n, v(8));
        // SAFETY: a node made by `gate_quantize`, device tensors.
        let gp = unsafe {
            GateParams {
                x: (*dst.src[0]).data as *const f32,
                g: (*dst.src[1]).data as *const f32,
                q: dst.data as *mut i8,
                s: (dst.data as *mut u8).add(codes) as *mut f32,
                k,
                n,
                x_ld: v(2),
                x_run: v(3),
                x_stride: v(4),
                g_ld: v(5),
                g_run: v(6),
                g_stride: v(7),
                group: v(8),
            }
        };
        if n == 0 {
            return Ok(());
        }
        launch(K_GATE, (blocks(n, 1)?, 1), 256, gp, 4 * k as usize, stream)
    }

    pub(super) unsafe fn mm(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        let params = crate::ggml::external_params(dst);
        let q = params[0] == MODE_Q;
        let group = if q { i64::from(params[1]) } else { 0 };
        // SAFETY: a node made by `mul_mat`, device tensors.
        let p = unsafe {
            let (w, sc, x) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
            let (k, m) = (w.ne[0], w.ne[1]);
            // The GEMV's node may hold several weights' outputs (`mul_mat_many`): its tokens
            // are its activations'.
            let n = if q {
                dst.ne[1] * dst.ne[2] * dst.ne[3]
            } else {
                x.ne[1] * x.ne[2] * x.ne[3]
            };
            let (codes, _) = layout(k, n, group);
            let more = |j: usize| dst.src[3 + 2 * j].as_ref().zip(dst.src[4 + 2 * j].as_ref());
            let (mut w_more, mut wscale_more, mut m_more) =
                ([std::ptr::null(); 2], [std::ptr::null(); 2], [0; 2]);
            for j in 0..2 {
                if let Some((wj, sj)) = more(j) {
                    w_more[j] = wj.data as *const i8;
                    wscale_more[j] = sj.data as *const f32;
                    m_more[j] = wj.ne[1];
                }
            }
            Params {
                w: w.data as *const i8,
                wscale: sc.data as *const f32,
                x: if q {
                    std::ptr::null()
                } else {
                    x.data as *const f32
                },
                xq: if q {
                    x.data as *const i8
                } else {
                    std::ptr::null()
                },
                xs: if q {
                    (x.data as *const u8).add(codes) as *const f32
                } else {
                    std::ptr::null()
                },
                dst: dst.data as *mut f32,
                k,
                m,
                n,
                x_ld: if q { k } else { (x.nb[1] / 4) as i64 },
                w_more,
                wscale_more,
                m_more,
                group,
            }
        };
        if p.n == 0 || p.m == 0 {
            return Ok(());
        }
        if p.k % K_ALIGN != 0 {
            return Err(format!("i8_mm: k {} is not a multiple of {K_ALIGN}", p.k));
        }
        if !q {
            let rows = p.m + p.m_more[0] + p.m_more[1];
            if rows != p.m && p.n > GEMV_MAX_N {
                return Err(format!("i8_mm: several weights over {} tokens", p.n));
            }
            // The GEMV, over chunks of GEMV_MAX_N tokens (more only before sm_80).
            let mut t0 = 0;
            while t0 < p.n {
                let c = (p.n - t0).min(GEMV_MAX_N);
                let part = Params {
                    // SAFETY: tokens t0.. of the node's activations and outputs.
                    x: unsafe { p.x.add((t0 * p.x_ld) as usize) },
                    dst: unsafe { p.dst.add((t0 * p.m) as usize) },
                    n: c,
                    ..p
                };
                launch(
                    K_GEMV + c as usize - 1,
                    (blocks(rows, 4)?, 1),
                    128,
                    part,
                    0,
                    stream,
                )?;
                t0 += c;
            }
            return Ok(());
        }
        let grouped = p.group > 0;
        let (i, grid, block) = if p.n <= 64 {
            let (tile, bn) = match p.n {
                ..=16 => (TILE_SKINNY, 16),
                17..=32 => (TILE_SKINNY + 1, 32),
                _ => (TILE_SKINNY + 2, 64),
            };
            let i = gemm_kernel(tile, p.group);
            (i, (blocks(p.m, 64)?, blocks(p.n, bn)?), 128)
        } else {
            let wide_tiles = p.m / 256 * ((p.n + 127) / 128);
            if !grouped && p.m % 256 == 0 && wide_tiles >= WIDE_WAVES * sm_count(device()?) {
                (
                    gemm_kernel(TILE_WIDE, 0),
                    (blocks(p.n, 128)?, blocks(p.m, 256)?),
                    256,
                )
            } else {
                (
                    gemm_kernel(TILE_NARROW, p.group),
                    (blocks(p.n, 128)?, blocks(p.m, 128)?),
                    256,
                )
            }
        };
        launch(i, grid, block, p, 0, stream)
    }
}
