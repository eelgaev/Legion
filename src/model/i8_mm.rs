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
//!   products in F32, then times the row's scale. From 4 tokens (verify steps) a warp takes 2
//!   or 4 rows, so each activation load serves them all ([`gemv_rows`], #1394), with the same
//!   sums.
//! - more tokens (prompt steps, wide verify steps) on GPUs with int8 tensor cores (sm_80+): W8A8
//!   as Basalt runs its prompt steps. [`quantize`] gives every token its own scale
//!   `s = amax / 127` and codes `rint(x · (127 / amax))` clamped to ±127 (once per activation
//!   for all the matmuls that read it, [`Context::shared_node`]); the GEMMs sum each output over
//!   the whole `k` exactly in int32 on `mma.sync m16n8k32` s8 and scale it once,
//!   `(f32) sum · s_t · s_j`. Those bits depend neither on the token count nor on the GEMM's
//!   tile, so the CPU implementation has them too. Up to [`FEW_MAX_N`] tokens (verify steps
//!   of 9-16 rows) a GEMM feeds the tensor cores from registers, a warp per 16 rows
//!   ([`few_route`], #1394), and takes [`mul_mat_many`]'s 2-3 weights in one launch.
//!
//! On compute capability 12.x (GB10) the GEMMs of 128+ tokens are fed by TMA
//! (`src/cuda/sm90/i8_gemm_tma.cuh`, a port of Basalt's i8 gemm_kernel; [`tma_route`]), with the
//! same bits.
//!
//! The kernels are `src/cuda/i8_mm.cu` (device code; launched from here).

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

pub mod bench;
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

static I8_SHEXP: ExternalOp = ExternalOp {
    name: "i8_shexp",
    cpu: cpu_shexp,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::shexp),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Fewest tokens a step has for [`shexp_side`]: verify steps (2-8 tokens: one user's, or a few
/// users'); one-token decode steps keep the shared expert on the compute stream.
pub const SHEXP_SIDE_MIN_N: i64 = 2;

/// Whether graphs built from now on may run a Basalt pack's shared expert on the side stream
/// ([`set_shexp_side`]).
static SHEXP_SIDE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Sets whether graphs built from now on run the int8 shared expert of steps of
/// [`SHEXP_SIDE_MIN_N`]-[`GEMV_MAX_N`] tokens on a side stream beside the routed experts
/// ([`shexp_side`], #1394): on by default; `legion serve --no-shexp-side` keeps it on the
/// compute stream after them (for comparisons).
pub fn set_shexp_side(on: bool) {
    SHEXP_SIDE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a step of `n` tokens runs the shared expert of int8 weights `gate`, `up` and `down`
/// over `x` as [`shexp_side`]: switched on, a CUDA build, `n` in
/// [`SHEXP_SIDE_MIN_N`]..=[`GEMV_MAX_N`], not split over devices, [`shexp_fits`].
pub fn takes_shexp_side(gate: Tensor<'_>, up: Tensor<'_>, down: Tensor<'_>, x: Tensor<'_>) -> bool {
    let n: i64 = x.ne()[1..].iter().product();
    SHEXP_SIDE.load(std::sync::atomic::Ordering::Relaxed)
        && cfg!(feature = "cuda")
        && (SHEXP_SIDE_MIN_N..=GEMV_MAX_N).contains(&n)
        && [gate, up, down].iter().all(|w| !w.is_meta())
        && shexp_fits(gate, up, down, x)
}

/// Whether [`shexp_side`] takes int8 weights `gate`, `up` (`[k, m]`, one shape) and `down`
/// (`[m, k_out]`) over `x` (F32 `[k, n]` rows in place, up to [`GEMV_MAX_N`] tokens that
/// [`takes_many`] takes for gate and up).
pub fn shexp_fits(gate: Tensor<'_>, up: Tensor<'_>, down: Tensor<'_>, x: Tensor<'_>) -> bool {
    let n: i64 = x.ne()[1..].iter().product();
    let (k, m) = (gate.ne()[0], gate.ne()[1]);
    (1..=GEMV_MAX_N).contains(&n)
        && [gate, up, down]
            .iter()
            .all(|w| w.ty() == types::I8 && w.ne()[2] == 1 && w.ne()[3] == 1)
        && up.ne()[..2] == [k, m]
        && down.ne()[0] == m
        && takes_k(k)
        && takes_k(m)
        && x.ty() == types::F32
        && x.ne()[0] == k
        && rows_in_place(x)
        && takes_many(n, &[m, m])
}

/// A step's shared expert `down · swiglu(gate · x, up · x)` for int8-row weights (`(weight,
/// scale)`, [`takes_shexp_side`]) in one node that runs on the side stream forked at it, beside
/// the routed experts (#1394; as Basalt runs its shared expert, github.com/jesdga95/basalt, MIT:
/// on a side stream of its step's graph). The kernels and values of the ops it replaces: the
/// gate and up GEMV as [`mul_mat_many`], ggml's SwiGLU, the down GEMV as [`mul_mat`]. Returns
/// (the F32 `[m_down, n]` result, the node): build the node into the graph before the routed
/// experts, and read the result only through [`crate::model::core::l2_prefetch::side_join_into`]
/// placed after them.
pub fn shexp_side<'a>(
    ctx: &'a Context,
    gate: (Tensor<'a>, Tensor<'a>),
    up: (Tensor<'a>, Tensor<'a>),
    down: (Tensor<'a>, Tensor<'a>),
    x: Tensor<'a>,
) -> (Tensor<'a>, Tensor<'a>) {
    assert!(shexp_fits(gate.0, up.0, down.0, x), "i8_shexp: shapes");
    for (w, s) in [gate, up, down] {
        assert!(
            s.ty() == types::F32 && s.is_contiguous() && s.elements() as i64 == w.ne()[1],
            "i8_shexp: an F32 scale per row"
        );
    }
    let n: i64 = x.ne()[1..].iter().product();
    let (m, md) = (gate.0.ne()[1], down.0.ne()[1]);
    // The down output, then gate and up, then their SwiGLU.
    let total = (md + 3 * m) * n;
    let node = ctx.external(
        &I8_SHEXP,
        types::F32,
        [total, 1, 1, 1],
        &[gate.0, gate.1, x, up.0, up.1, down.0, down.1],
    );
    (ctx.view_2d(node, [md, n], md as usize * 4, 0), node)
}

/// Node parameter 0 of an [`I8_MM`] node: its input is F32 activations (the GEMV) or a
/// [`quantize`] (the GEMMs).
const MODE_F32: i32 = 0;
const MODE_Q: i32 = 1;

/// Where [`quantize`] puts `n` tokens of `k`: the codes `[k, n]` at 0, the F32 scales `[n]` at
/// the returned offset, and the total bytes.
pub fn layout(k: i64, n: i64) -> (usize, usize) {
    let codes = (k * n) as usize;
    (codes, codes + 4 * n as usize)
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

/// `x` (F32 `[k, n, ..]`) as per-token int8 rows: I8 `[layout(k, n).1]`, the codes `[k, n]`
/// then the tokens' F32 scales ([`quantize_token`] each).
pub fn quantize<'a>(ctx: &'a Context, x: Tensor<'a>) -> Tensor<'a> {
    let x = f32_rows(ctx, x);
    let [k, n1, n2, n3] = x.ne();
    assert!(k % 4 == 0, "int8 rows: k a multiple of 4, not {k}");
    let (_, total) = layout(k, n1 * n2 * n3);
    ctx.external(&I8_QUANT, types::I8, [total as i64, 1, 1, 1], &[x])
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
    assert!(quantize_dot_fits(x, w), "i8_mm::quantize_dot: shapes");
    let [k, n, _, _] = x.ne();
    let (_, total) = layout(k, n);
    let node = ctx.external(
        &I8_QUANT,
        types::I8,
        [total as i64 + 4 * n, 1, 1, 1],
        &[x, w],
    );
    let xq = ctx.view_1d(node, total as i64, 0);
    let g = ctx.reinterpret(ctx.view_1d(node, 4 * n, total), types::F32, [1, n, 1, 1]);
    (xq, g)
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
        layout(k, n1 * n2 * n3).1,
        "i8_mm::share_quantize: not the quantization of {:?}",
        x.ne()
    );
    ctx.set_shared_node(x, QUANT_KEY, xq);
}

/// For a node made by [`quantize`] or [`quantize_dot`]: its F32 activations `[k, n]` and, for
/// [`quantize_dot`], the dot's F32 `[k]` vector (null for [`quantize`]); `None` for any other
/// node. The node holds the codes `[k, n]`, the scales at [`layout`]`(k, n).0`, then (dot) the
/// dots `[n]` at [`layout`]`(k, n).1`.
///
/// # Safety
/// `node` is a valid tensor; its sources valid tensors.
pub(crate) unsafe fn quant_node(
    node: *const ffi::ggml_tensor,
) -> Option<(*mut ffi::ggml_tensor, *mut ffi::ggml_tensor)> {
    // SAFETY: the caller's.
    unsafe {
        let op = crate::ggml::op_of(node)?;
        (std::ptr::eq(op, &I8_QUANT) && !(*node).src[0].is_null())
            .then(|| ((*node).src[0], (*node).src[1]))
    }
}

/// Runs the [`quantize`] or [`quantize_dot`] node `node` on `stream` (as its op would), for a
/// producer that was to write its values and could not (#1392).
///
/// # Safety
/// `node` is such a node of an allocated graph whose source holds its values, device tensors of
/// the stream's device.
#[cfg(feature = "cuda")]
pub(crate) unsafe fn launch_quant(
    node: &ffi::ggml_tensor,
    stream: *mut std::os::raw::c_void,
) -> Result<(), String> {
    // SAFETY: the caller's.
    unsafe { cuda::quant(node, stream) }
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
        && (x.ne()[3] == 1 || nb[3] == nb[1] * n1 as usize * n2 as usize)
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

/// `w_i · x` for 2 or 3 int8-row weights `ws` (`(weight, scale)`, one `k`) and `n` tokens of
/// `x` that [`takes_many`], in one launch (a decode or verify step's projections of one input):
/// each result F32 `[m_i, n]`, contiguous, the values [`mul_mat`] gives it (the GEMV up to
/// [`GEMV_MAX_N`] tokens, above the register-fed W8A8 GEMM over `x`'s shared [`quantize`]).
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
    let n: i64 = x.ne()[1..].iter().product();
    let ms: Vec<i64> = ws.iter().map(|w| w.0.ne()[1]).collect();
    assert!(
        takes_many(n, &ms),
        "int8 rows: {n} tokens of {ms:?} rows in one launch"
    );
    many_node(ctx, ws, x, n > GEMV_MAX_N)
}

/// [`mul_mat_many`]'s node: the GEMV's (`q` false) or the W8A8 GEMM's over `x`'s shared
/// [`quantize`] (the register-fed GEMM on a GPU, which alone takes several weights there).
pub(crate) fn many_node<'a>(
    ctx: &'a Context,
    ws: &[(Tensor<'a>, Tensor<'a>)],
    x: Tensor<'a>,
    q: bool,
) -> Vec<Tensor<'a>> {
    let n: i64 = x.ne()[1..].iter().product();
    let ms: Vec<i64> = ws.iter().map(|w| w.0.ne()[1]).collect();
    let (x, params) = if q {
        let xq = ctx.shared_node(x, QUANT_KEY, || quantize(ctx, x));
        (xq, [MODE_Q, i32::try_from(n).expect("int8 rows: tokens")])
    } else {
        (f32_rows(ctx, x), [MODE_F32, 0])
    };
    let mut args = vec![ws[0].0, ws[0].1, x];
    for &(w, s) in &ws[1..] {
        args.extend([w, s]);
    }
    let total: i64 = ms.iter().sum();
    let node = ctx.external_with(&I8_MM, types::F32, [total * n, 1, 1, 1], &args, &params);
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
    let m = w.ne()[1];
    let [_, n1, n2, n3] = x.ne();
    let xq = ctx.shared_node(x, QUANT_KEY, || quantize(ctx, x));
    ctx.external_with(
        &I8_MM,
        types::F32,
        [m, n1, n2, n3],
        &[w, scale, xq],
        &[MODE_Q],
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

/// The last element of its operand [`Rows`] `r` addresses for `n` tokens of `k` values:
/// token `t`'s value `i` is at `t·ld + (i / run)·stride + i % run`. The largest is the last
/// token's at `k - 1`, or (a stride below the run) at the end of the run before the last.
pub fn rows_last(r: Rows, k: i64, n: i64) -> i64 {
    let at = |i: i64| (i / r.run) * r.stride + i % r.run;
    let last_run = (k - 1) / r.run * r.run;
    let inner = if last_run > 0 {
        at(k - 1).max(at(last_run - 1))
    } else {
        at(k - 1)
    };
    (n - 1) * r.ld + inner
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
    assert!(takes_k(k) && k <= GATE_MAX_K, "i8_gate: {k} values a token");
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
    // Every value the rows address lies in its operand: inside the floats its shape and
    // strides span (`ggml_nbytes`, which covers a strided view of heads too).
    for (t, r) in [(x, xr), (g, gr)] {
        let floats = (t.nbytes() / 4) as i64;
        assert!(
            n > 0 && rows_last(r, k, n) < floats,
            "i8_gate: rows {r:?} of {k} x {n} past {floats} values"
        );
    }
    let (_, total) = layout(k, n);
    let params = [k, n, xr.ld, xr.run, xr.stride, gr.ld, gr.run, gr.stride]
        .map(|v| i32::try_from(v).expect("i8_gate: a parameter past i32"));
    ctx.external_with(
        &I8_GATE,
        types::I8,
        [total as i64, 1, 1, 1],
        &[x, g],
        &params,
    )
}

/// `w · xq` (F32 `[m, n]`) for `xq` a [`quantize`] or [`gate_quantize`] of `n` tokens: the
/// W8A8 GEMMs.
pub fn mul_mat_xq<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    scale: Tensor<'a>,
    xq: Tensor<'a>,
    n: i64,
) -> Tensor<'a> {
    let m = w.ne()[1];
    assert!(
        xq.ty() == types::I8 && xq.elements() == layout(w.ne()[0], n).1,
        "i8_mm: {} packed bytes for {n} tokens of {} values",
        xq.elements(),
        w.ne()[0]
    );
    ctx.external_with(&I8_MM, types::F32, [m, n, 1, 1], &[w, scale, xq], &[MODE_Q])
}

/// Whether the GEMMs run `n` tokens on this GPU (int8 tensor cores, more than
/// [`GEMV_MAX_N`] tokens): where [`gate_quantize`] and [`mul_mat_xq`] are the prompt path.
pub fn takes_gemm(n: i64) -> bool {
    n > GEMV_MAX_N && tensor_cores() && !debug_a16()
}

/// Fewest tokens the GEMMs fed by TMA take (one 128-token tile; below, the skinny and 128 x 128
/// GEMMs).
pub const TMA_MIN_N: i64 = 128;

/// Activation bytes above which the TMA GEMMs raster in groups of row tiles (as the cp.async
/// GEMMs' grouped_tile: the activations no longer stay in L2 over a row tile's sweep).
const TMA_GROUPED_BYTES: i64 = 16 << 20;
/// Row tiles a raster group.
const TMA_GROUP: i64 = 8;

/// Which prompt GEMM [`mul_mat_xq`] runs (#1392): [`Gemm::Auto`] picks ([`Gemm::TmaMid3`] on
/// compute capability 12.x, else the cp.async GEMMs); the others force one for `legion
/// i8-mm-bench`. Every choice gives the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Gemm {
    Auto = 0,
    /// The cp.async GEMMs (128 x 128 or 256 x 128 rows x tokens).
    CpAsync = 1,
    /// The TMA GEMM, 128 tokens x 256 rows, persistent CTAs (one per SM) where its tiles exceed
    /// the SMs.
    TmaBig = 2,
    /// The TMA GEMM, 128 tokens x 128 rows, two stages, a CTA a tile.
    TmaMid = 3,
    /// [`Gemm::TmaMid`] with persistent CTAs.
    TmaMidP = 4,
    /// The TMA GEMM, 128 tokens x 128 rows, three stages, a CTA a tile.
    TmaMid3 = 5,
}

impl Gemm {
    pub const ALL: [Gemm; 6] = [
        Gemm::Auto,
        Gemm::CpAsync,
        Gemm::TmaBig,
        Gemm::TmaMid,
        Gemm::TmaMidP,
        Gemm::TmaMid3,
    ];
}

static GEMM: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(Gemm::Auto as u8);

/// Forces the prompt GEMM for later launches (a development knob of `legion i8-mm-bench`).
pub fn force_gemm(g: Gemm) {
    GEMM.store(g as u8, std::sync::atomic::Ordering::Relaxed);
}

fn forced_gemm() -> Gemm {
    let v = GEMM.load(std::sync::atomic::Ordering::Relaxed);
    Gemm::ALL
        .into_iter()
        .find(|g| *g as u8 == v)
        .unwrap_or(Gemm::Auto)
}

/// Tokens from which the GEMV takes 2 and 4 rows a warp ([`gemv_rows`]): with a warp a row,
/// every row re-reads each token's activations through L1, and from about 5 tokens that, not
/// the weight stream, sets its time. On a GB10 (Basalt's pack of Qwen4-35B-A3B) GDN's qkv and
/// gate weights (12,288 x 2,048) took 242 µs at 8 tokens against 109 µs at one, and a verify
/// step of 8 rows ran 36.5 ms against 32.7 ms for 9 rows on the W8A8 GEMMs (#1394). Four rows a
/// warp: 120 µs at 8 tokens, 118 at 6 (171); at 4 tokens two rows a warp gain ~4%; at 2-3 more
/// rows a warp are ~1-5% slower. The same for matrices of 512-8,192 rows.
const GEMV_R2_TOKENS: i64 = 4;
const GEMV_R4_TOKENS: i64 = 5;

static GEMV_ROWS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Forces the GEMV's rows a warp (1, 2 or 4; 0: [`gemv_rows`] picks) for later launches of 2-8
/// tokens (a development knob of `legion i8-mm-bench`). Every choice gives the same bits.
pub fn force_gemv_rows(r: u8) {
    GEMV_ROWS.store(r, std::sync::atomic::Ordering::Relaxed);
}

fn forced_gemv_rows() -> u8 {
    GEMV_ROWS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Rows a warp of the GEMV of `n` tokens: 1 below [`GEMV_R2_TOKENS`] (decode), then 2, and 4
/// from [`GEMV_R4_TOKENS`], unless `forced` (1, 2 or 4) says. Every choice gives the same bits.
pub fn gemv_rows(n: i64, forced: u8) -> i64 {
    if n < 2 {
        return 1;
    }
    match forced {
        1 | 2 | 4 => i64::from(forced),
        _ if n >= GEMV_R4_TOKENS => 4,
        _ if n >= GEMV_R2_TOKENS => 2,
        _ => 1,
    }
}

/// Most tokens the register-fed W8A8 GEMM takes ([`few_route`], #1394): verify steps of 9-16
/// rows on a Basalt pack.
pub const FEW_MAX_N: i64 = 32;

/// Rows of its tiles: it takes weights whose rows are a multiple of this.
pub const FEW_ROWS: i64 = 16;

/// [`force_few`]'s value that keeps the skinny cp.async GEMM for one weight.
pub const FEW_OFF: u8 = 255;

static FEW: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Forces the register-fed GEMM's warps a tile (1, 2 or 4) or [`FEW_OFF`] (the skinny GEMM; 0:
/// [`few_route`] picks) for later launches of one weight (a development knob of `legion
/// i8-mm-bench`). Every choice gives the same bits.
pub fn force_few(v: u8) {
    FEW.store(v, std::sync::atomic::Ordering::Relaxed);
}

fn forced_few() -> u8 {
    FEW.load(std::sync::atomic::Ordering::Relaxed)
}

/// The register-fed GEMM's launch for `n` tokens of weights of `ms` rows over `sms` SMs: its
/// token tiles of 8 (2 up to 16 tokens, else 4) and its warps a 16-row tile, unless `forced`
/// says (1, 2 or 4; [`FEW_OFF`]: none). One warp a tile from 2 tiles per SM (4 above 16
/// tokens), else 4 splitting `k`. On a GB10 (48 SMs, k 2,048, 9-16 tokens) one warp a tile
/// ran 8,192 rows in 67 µs against 97 for the skinny GEMM and 80 with 4 warps; 512 rows ran
/// 4.0 µs with 4 warps against 6.0 (skinny) and 6.0 with one (#1394).
/// `None` where it doesn't take them: more than [`FEW_MAX_N`] tokens, rows not a multiple of
/// [`FEW_ROWS`].
pub fn few_route(ms: &[i64], n: i64, sms: i64, forced: u8) -> Option<(i64, i64)> {
    if forced == FEW_OFF
        || !(1..=FEW_MAX_N).contains(&n)
        || ms.is_empty()
        || ms.iter().any(|&m| m <= 0 || m % FEW_ROWS != 0)
    {
        return None;
    }
    let tiles = ms.iter().sum::<i64>() / FEW_ROWS;
    let per_sm = if n <= 16 { 2 } else { 4 };
    let ks = match forced {
        1 | 2 | 4 => i64::from(forced),
        _ if tiles >= per_sm * sms => 1,
        _ => 4,
    };
    Some((if n <= 16 { 2 } else { 4 }, ks))
}

/// Whether [`mul_mat_many`] takes `n` tokens of weights of `ms` rows: the GEMV's up to
/// [`GEMV_MAX_N`], the register-fed GEMM's above on GPUs with int8 tensor cores.
pub fn takes_many(n: i64, ms: &[i64]) -> bool {
    n <= GEMV_MAX_N || (takes_gemm(n) && few_route(ms, n, 1, 0).is_some())
}

/// A TMA GEMM launch ([`tma_route`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TmaLaunch {
    /// Index into `legion_i8_tma_kernels`: 0 the 128 x 256 tile, 1 the 128 x 128 one, 2 the
    /// 128 x 128 one with three stages.
    pub kernel: usize,
    pub tiles: i64,
    /// CTAs (fewer than `tiles`: persistent, each loops over every grid-th tile).
    pub grid: i64,
    /// Row tiles a raster group (0: every token tile of a row tile, then the next row tile).
    pub group: i64,
}

/// The TMA GEMM's launch for `m` rows x `n` tokens over `k` on `sms` SMs. [`Gemm::Auto`] takes
/// the 128 x 128 tile with three stages, a CTA a tile: on a GB10 it was the fastest form at
/// every Qwen4-35B-A3B projection shape and step size measured (Basalt's own routing, the
/// 128 x 256 tile on persistent CTAs at these shapes, was slower). `None` where the shape
/// doesn't fit the kernels (k a multiple of 128, m of 128, at least [`TMA_MIN_N`] tokens) or
/// `force` is no TMA GEMM.
pub fn tma_route(m: i64, n: i64, k: i64, sms: i64, force: Gemm) -> Option<TmaLaunch> {
    if n < TMA_MIN_N || k % 128 != 0 || m % 128 != 0 || sms < 1 {
        return None;
    }
    let tok = (n + 127) / 128;
    let mid_tiles = m / 128 * tok;
    let big = (m % 256 == 0).then(|| m / 256 * tok);
    let group = if n * k > TMA_GROUPED_BYTES {
        TMA_GROUP
    } else {
        0
    };
    let mid = |kernel: usize, persist: bool| TmaLaunch {
        kernel,
        tiles: mid_tiles,
        grid: if persist {
            mid_tiles.min(sms)
        } else {
            mid_tiles
        },
        group,
    };
    let big_launch = |b: i64| TmaLaunch {
        kernel: 0,
        tiles: b,
        grid: b.min(sms),
        group,
    };
    match (force, big) {
        (Gemm::CpAsync, _) => None,
        (Gemm::TmaMid, _) => Some(mid(1, false)),
        (Gemm::TmaMidP, _) => Some(mid(1, true)),
        (Gemm::TmaMid3 | Gemm::Auto, _) => Some(mid(2, false)),
        (Gemm::TmaBig, Some(b)) => Some(big_launch(b)),
        (Gemm::TmaBig, None) => Some(mid(1, false)),
    }
}
/// `x · sigmoid(g)`, as the kernel computes it.
fn gate_value(x: f32, g: f32) -> f32 {
    x * (1.0 / (1.0 + (-g).exp()))
}

unsafe fn cpu_gate(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `gate_quantize`, host tensors, rows as its parameters say.
    unsafe {
        let p = crate::ggml::external_params(dst);
        let [k, n, x_ld, x_run, x_stride, g_ld, g_run, g_stride] =
            std::array::from_fn(|i| p[i] as usize);
        let (x, g) = (dst.src[0].as_ref().unwrap(), dst.src[1].as_ref().unwrap());
        let at = |i: usize, run: usize, stride: usize| (i / run) * stride + i % run;
        let (codes, _) = layout(k as i64, n as i64);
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
            let (q, s) = quantize_token(&v);
            std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, out.add(t * k), k);
            scales.add(t).write_unaligned(s);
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
        let (codes, total) = layout(k as i64, n as i64);
        let out = dst.data as *mut u8;
        let scales = out.add(codes) as *mut f32;
        // `quantize_dot`: the dot with w after the quantization (in K order: the reference).
        let w = dst.src[1]
            .as_ref()
            .map(|w| std::slice::from_raw_parts(w.data as *const f32, k));
        for t in (ith..n).step_by(nth) {
            let row = std::slice::from_raw_parts((x.data as *const f32).add(t * ld), k);
            let (q, s) = quantize_token(row);
            std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, out.add(t * k), k);
            scales.add(t).write_unaligned(s);
            if let Some(w) = w {
                let d = row.iter().zip(w).fold(0f32, |a, (x, w)| x.mul_add(*w, a));
                (out.add(total) as *mut f32).add(t).write_unaligned(d);
            }
        }
    }
}

unsafe fn cpu_mm(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat`, `mul_mat_q`, `mul_mat_xq` or `many_node`, host tensors.
    unsafe {
        let (w, x) = (&*dst.src[0], &*dst.src[2]);
        let k = w.ne[0] as usize;
        let params = crate::ggml::external_params(dst);
        let q = params[0] == MODE_Q;
        // One weight, or several (`many_node`): each output after the one before.
        let mut weights = Vec::new();
        for i in std::iter::once(0).chain((3..dst.src.len() - 1).step_by(2)) {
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
        let mut out = dst.data as *mut f32;
        if q {
            // A many node's tokens are its parameter; one weight's, its shape.
            let n = if params[1] > 0 {
                params[1] as usize
            } else {
                (dst.ne[1] * dst.ne[2] * dst.ne[3]) as usize
            };
            let xq = std::slice::from_raw_parts(x.data as *const i8, k * n);
            let (codes, _) = layout(k as i64, n as i64);
            let xs = (x.data as *const u8).add(codes) as *const f32;
            for (wb, ws, m) in weights {
                for j in (ith..m).step_by(nth) {
                    let row = &wb[j * k..(j + 1) * k];
                    for t in 0..n {
                        let col = &xq[t * k..(t + 1) * k];
                        let sum: i32 = row
                            .iter()
                            .zip(col)
                            .map(|(&a, &b)| i32::from(a) * i32::from(b))
                            .sum();
                        *out.add(t * m + j) = sum as f32 * xs.add(t).read_unaligned() * ws[j];
                    }
                }
                out = out.add(m * n);
            }
        } else {
            let n = (x.ne[1] * x.ne[2] * x.ne[3]) as usize;
            let ld = x.nb[1] / 4;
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

/// [`shexp_side`] on the CPU (thread 0 alone: the three steps depend on each other), with the
/// sums of [`cpu_mm`]'s GEMV and ggml's SwiGLU.
unsafe fn cpu_shexp(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    if ith != 0 {
        return;
    }
    // SAFETY: a node made by `shexp_side`, host tensors.
    unsafe {
        let s = |i: usize| &*dst.src[i];
        let (wg, sg, x, wu, su, wd, sd) = (s(0), s(1), s(2), s(3), s(4), s(5), s(6));
        let (k, m, md) = (x.ne[0] as usize, wg.ne[1] as usize, wd.ne[1] as usize);
        let n = (x.ne[1] * x.ne[2] * x.ne[3]) as usize;
        let ld = x.nb[1] / 4;
        let rows = |w: &ffi::ggml_tensor, s: &ffi::ggml_tensor, kk: usize, mm: usize| {
            (
                std::slice::from_raw_parts(w.data as *const i8, kk * mm),
                std::slice::from_raw_parts(s.data as *const f32, mm),
            )
        };
        let dot = |row: &[i8], col: &[f32]| -> f32 {
            row.iter().zip(col).map(|(&a, &b)| f32::from(a) * b).sum()
        };
        let ((g, gs), (u, us), (d, ds)) =
            (rows(wg, sg, k, m), rows(wu, su, k, m), rows(wd, sd, m, md));
        let out = std::slice::from_raw_parts_mut(dst.data as *mut f32, (md + 3 * m) * n);
        let (sh, rest) = out.split_at_mut(md * n);
        let (gu, act) = rest.split_at_mut(2 * m * n);
        for t in 0..n {
            let col = std::slice::from_raw_parts((x.data as *const f32).add(t * ld), k);
            for j in 0..m {
                gu[t * m + j] = dot(&g[j * k..(j + 1) * k], col) * gs[j];
                gu[m * n + t * m + j] = dot(&u[j * k..(j + 1) * k], col) * us[j];
            }
        }
        for i in 0..m * n {
            let v = gu[i];
            act[i] = v / (1.0 + (-v).exp()) * gu[m * n + i];
        }
        for t in 0..n {
            let col = &act[t * m..(t + 1) * m];
            for j in 0..md {
                sh[t * md + j] = dot(&d[j * m..(j + 1) * m], col) * ds[j];
            }
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::{c_int, c_void};
    use std::sync::atomic::{AtomicI8, Ordering};

    use super::{
        FEW_ROWS, GEMV_MAX_N, Gemm, K_ALIGN, MODE_Q, few_route, forced_few, forced_gemm,
        forced_gemv_rows, gemv_rows, layout, tma_route,
    };
    use crate::ggml::ffi;
    use crate::model::wgmma_gemm::launch::{TensorMap, map_2d};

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
    }

    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    /// Indices into `legion_i8_mm_kernels`: the quantization, the GEMV for 1 token (+ n - 1 for
    /// n tokens), the skinny GEMMs for 16 / 32 / 64 tokens a CTA, the 128 x 128 and 256 x 128
    /// GEMMs, then the GEMV for 2 tokens (+ n - 2 for n) with 2 and with 4 rows a warp, then the
    /// register-fed GEMM for 2 and 4 token tiles with 1, 2 and 4 warps a tile.
    /// `legion_i8_mm_smem` holds the GEMMs' shared memory from `K_SKINNY` on.
    const K_QUANT: usize = 0;
    const K_GEMV: usize = 1;
    const K_SKINNY: usize = 9;
    const K_NARROW: usize = 12;
    const K_WIDE: usize = 13;
    const K_GATE: usize = 14;
    const K_QUANT_DOT: usize = 15;
    const K_GEMV_R2: usize = 16;
    const K_GEMV_R4: usize = 23;
    const K_FEW: usize = 30;
    const K_SWIGLU: usize = 36;
    const KERNELS: usize = 37;

    /// The 256-row tile where its tiles make at least this many waves of one CTA per SM (as
    /// the FP8 GEMM picks, src/cuda/fp8_mm.cu `GEMM8_WIDE_WAVES`), else the 128-row tile.
    const WIDE_WAVES: i64 = 8;

    /// Devices the shared-memory opt-ins cover.
    const DEVICES: usize = 64;

    /// `legion_i8_tma` in src/cuda/i8_mm.cu: the GEMM fed by TMA (#1392).
    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    struct TmaParams {
        x: TensorMap,
        w: TensorMap,
        xs: *const f32,
        wscale: *const f32,
        dst: *mut f32,
        m: c_int,
        n: c_int,
        k_tiles: c_int,
        tok_tiles: c_int,
        tiles: c_int,
        row_tiles: c_int,
        group: c_int,
    }

    /// The TMA kernels (`legion_i8_tma_kernels`).
    const TMA_KERNELS: usize = 3;

    /// `legion_i8_tma_cfg` columns: dynamic shared memory, rows and tokens a tile, threads.
    const TMA_SMEM: usize = 0;
    const TMA_BR: usize = 1;
    const TMA_BT: usize = 2;
    const TMA_NT: usize = 3;

    /// Per device: whether the TMA GEMMs run there (0 not yet asked, 1 yes, -1 no), and each
    /// kernel's shared-memory opt-in (0 not yet, 1 done, -1 refused).
    static TMA_DEVICE: [AtomicI8; DEVICES] = [const { AtomicI8::new(0) }; DEVICES];
    static TMA_SMEM_IN: [[AtomicI8; TMA_KERNELS]; DEVICES] =
        [const { [const { AtomicI8::new(0) }; TMA_KERNELS] }; DEVICES];

    unsafe extern "C" {
        static legion_i8_tma_kernels: [*const c_void; TMA_KERNELS];
        static legion_i8_tma_cfg: [[c_int; 4]; TMA_KERNELS];
        static legion_i8_mm_kernels: [*const c_void; KERNELS];
        static legion_i8_mm_smem: [c_int; 5];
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

    /// Each device's opt-in of each GEMM (from `K_SKINNY`): 0 not yet, 1 done, -1 refused.
    static SMEM: [[AtomicI8; K_GATE - K_SKINNY]; DEVICES] =
        [const { [const { AtomicI8::new(0) }; K_GATE - K_SKINNY] }; DEVICES];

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
        let shared = if (K_SKINNY..K_GATE).contains(&i) {
            // SAFETY: as above.
            let bytes = unsafe { legion_i8_mm_smem[i - K_SKINNY] };
            let slot = &SMEM[device()? as usize][i - K_SKINNY];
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

    const DEV_ATTR_CC_MAJOR: c_int = 75;

    /// Whether device `dev` runs the TMA GEMMs by default: compute capability 12.x (consumer
    /// Blackwell, the GB10 where they were measured, as fp8_mm.cu's gemm8_tma_device).
    fn tma_device(dev: c_int) -> bool {
        let slot = &TMA_DEVICE[dev as usize];
        let mut s = slot.load(Ordering::Relaxed);
        if s == 0 {
            let mut major = 0;
            // SAFETY: an out-parameter.
            let ok = unsafe { cudaDeviceGetAttribute(&mut major, DEV_ATTR_CC_MAJOR, dev) } == 0;
            if !ok {
                // SAFETY: clears the failed call's error.
                unsafe { cudaGetLastError() };
            }
            s = if ok && major == 12 { 1 } else { -1 };
            slot.store(s, Ordering::Relaxed);
        }
        s > 0
    }

    /// The GEMM fed by TMA for `p` (W8A8, `p.n` >= TMA_MIN_N tokens), as [`tma_route`] picks or
    /// `force` says; `Ok(false)` where it doesn't take the operands (then the cp.async GEMMs run).
    fn mm_tma(p: &Params, force: Gemm, stream: *mut c_void) -> Result<bool, String> {
        let dev = device()?;
        if force == Gemm::CpAsync || (force == Gemm::Auto && !tma_device(dev)) {
            return Ok(false);
        }
        let Some(route) = tma_route(p.m, p.n, p.k, sm_count(dev), force) else {
            return Ok(false);
        };
        // The 16-byte stores and the scales' 8-byte loads.
        if (p.dst as usize) % 16 != 0 || (p.wscale as usize) % 8 != 0 {
            return Ok(false);
        }
        let i = route.kernel;
        // SAFETY: constants of src/cuda/i8_mm.cu.
        let (cfg, func) = unsafe { (legion_i8_tma_cfg[i], legion_i8_tma_kernels[i]) };
        let (br, bt) = (i64::from(cfg[TMA_BR]), i64::from(cfg[TMA_BT]));
        let (Some(x), Some(w)) = (
            map_2d(
                0,
                p.xq as *const u8,
                p.k as u64,
                p.n as u64,
                p.k as u64,
                128,
                bt as u32,
            )?,
            map_2d(
                0,
                p.w as *const u8,
                p.k as u64,
                p.m as u64,
                p.k as u64,
                128,
                br as u32,
            )?,
        ) else {
            return Ok(false);
        };
        let slot = &TMA_SMEM_IN[dev as usize][i];
        let mut state = slot.load(Ordering::Relaxed);
        if state == 0 {
            // SAFETY: a kernel of the table and its shared memory size.
            state = if unsafe {
                cudaFuncSetAttribute(func, FUNC_ATTR_MAX_DYNAMIC_SHARED, cfg[TMA_SMEM])
            } == 0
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
            return Ok(false);
        }
        let int = |v: i64| c_int::try_from(v).map_err(|_| format!("i8_mm: {v} past i32"));
        let mut tp = TmaParams {
            x,
            w,
            xs: p.xs,
            wscale: p.wscale,
            dst: p.dst,
            m: int(p.m)?,
            n: int(p.n)?,
            k_tiles: int(p.k / 128)?,
            tok_tiles: int((p.n + bt - 1) / bt)?,
            tiles: int(route.tiles)?,
            row_tiles: int(p.m / br)?,
            group: int(route.group)?,
        };
        let mut argv = [(&raw mut tp).cast::<c_void>()];
        let grid = Dim3 {
            x: u32::try_from(route.grid).map_err(|_| format!("i8_mm: grid {}", route.grid))?,
            y: 1,
            z: 1,
        };
        let block = Dim3 {
            x: cfg[TMA_NT] as u32,
            y: 1,
            z: 1,
        };
        // SAFETY: a kernel of src/cuda/i8_mm.cu taking `legion_i8_tma` by value from `tp`; its
        // pointers and tensor maps are device memory of the stream's device.
        match unsafe {
            cudaLaunchKernel(
                func,
                grid,
                block,
                argv.as_mut_ptr(),
                cfg[TMA_SMEM] as usize,
                stream,
            )
        } {
            0 => Ok(true),
            e => Err(format!("i8_mm: TMA GEMM CUDA error {e}")),
        }
    }

    fn blocks(n: i64, per: i64) -> Result<u32, String> {
        u32::try_from((n + per - 1) / per).map_err(|_| format!("i8_mm: {n} is too many"))
    }

    pub(super) unsafe fn quant(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `quantize`, device tensors.
        // `quantize_dot`: the gate vector w (source 1) at wscale, the dots after the scales.
        let dot = !dst.src[1].is_null();
        let p = unsafe {
            let x = &*dst.src[0];
            let (k, n) = (x.ne[0], x.ne[1] * x.ne[2] * x.ne[3]);
            let (codes, total) = layout(k, n);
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
    }

    pub(super) unsafe fn gate(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        let p = crate::ggml::external_params(dst);
        let v = |i: usize| i64::from(p[i]);
        let (k, n) = (v(0), v(1));
        let (codes, _) = layout(k, n);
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
            }
        };
        if n == 0 {
            return Ok(());
        }
        launch(K_GATE, (blocks(n, 1)?, 1), 256, gp, 4 * k as usize, stream)
    }

    /// The F32 GEMV of `p` (W8A16, its activations F32 rows), over chunks of [`GEMV_MAX_N`]
    /// tokens (more only before sm_80); several weights only up to [`GEMV_MAX_N`] tokens.
    fn gemv(p: Params, stream: *mut c_void) -> Result<(), String> {
        let rows = p.m + p.m_more[0] + p.m_more[1];
        if rows != p.m && p.n > GEMV_MAX_N {
            return Err(format!("i8_mm: several weights over {} tokens", p.n));
        }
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
            let r = gemv_rows(c, forced_gemv_rows());
            let i = match r {
                1 => K_GEMV + c as usize - 1,
                2 => K_GEMV_R2 + c as usize - 2,
                _ => K_GEMV_R4 + c as usize - 2,
            };
            launch(i, (blocks(rows, 4 * r)?, 1), 128, part, 0, stream)?;
            t0 += c;
        }
        Ok(())
    }

    pub(super) unsafe fn mm(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        let q = crate::ggml::external_params(dst)[0] == MODE_Q;
        // SAFETY: a node made by `mul_mat`, device tensors.
        let p = unsafe {
            let (w, sc, x) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
            let (k, m) = (w.ne[0], w.ne[1]);
            // A node may hold several weights' outputs (`many_node`): its tokens are its
            // activations' (the GEMV) or its parameter (the GEMM).
            let many_n = i64::from(crate::ggml::external_params(dst)[1]);
            let n = if !q {
                x.ne[1] * x.ne[2] * x.ne[3]
            } else if many_n > 0 {
                many_n
            } else {
                dst.ne[1] * dst.ne[2] * dst.ne[3]
            };
            let (codes, _) = layout(k, n);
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
            }
        };
        if p.n == 0 || p.m == 0 {
            return Ok(());
        }
        if p.k % K_ALIGN != 0 {
            return Err(format!("i8_mm: k {} is not a multiple of {K_ALIGN}", p.k));
        }
        let rows = p.m + p.m_more[0] + p.m_more[1];
        if !q {
            return gemv(p, stream);
        }
        // Few tokens (verify steps, #1394): the register-fed GEMM, the only one of several
        // weights; for one weight a forced prompt GEMM ([`force_gemm`]) or [`force_few`] says.
        let ms: Vec<i64> = std::iter::once(p.m)
            .chain(p.m_more.iter().copied().filter(|&m| m > 0))
            .collect();
        let forced = if ms.len() > 1 {
            0
        } else if forced_gemm() != Gemm::Auto {
            super::FEW_OFF
        } else {
            forced_few()
        };
        if let Some((nt, ks)) = few_route(&ms, p.n, sm_count(device()?), forced) {
            let i = K_FEW + if nt == 2 { 0 } else { 3 } + ks.trailing_zeros() as usize;
            return launch(i, (blocks(rows / FEW_ROWS, 4 / ks)?, 1), 128, p, 0, stream);
        }
        if ms.len() > 1 {
            return Err(format!("i8_mm: weights of {ms:?} rows over {} tokens", p.n));
        }
        if mm_tma(&p, forced_gemm(), stream)? {
            return Ok(());
        }
        let (i, grid, block) = if p.n <= 64 {
            let (i, bn) = match p.n {
                ..=16 => (K_SKINNY, 16),
                17..=32 => (K_SKINNY + 1, 32),
                _ => (K_SKINNY + 2, 64),
            };
            (i, (blocks(p.m, 64)?, blocks(p.n, bn)?), 128)
        } else {
            let wide_tiles = p.m / 256 * ((p.n + 127) / 128);
            if p.m % 256 == 0 && wide_tiles >= WIDE_WAVES * sm_count(device()?) {
                (K_WIDE, (blocks(p.n, 128)?, blocks(p.m, 256)?), 256)
            } else {
                (K_NARROW, (blocks(p.n, 128)?, blocks(p.m, 128)?), 256)
            }
        };
        launch(i, grid, block, p, 0, stream)
    }

    /// `legion_i8_swiglu` in src/cuda/i8_mm.cu.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SwigluParams {
        g: *const f32,
        u: *const f32,
        dst: *mut f32,
        k: i64,
    }

    /// A node made by [`super::shexp_side`]: the shared expert's gate and up GEMV (one launch),
    /// their SwiGLU and the down GEMV, on the side stream forked from `stream` here; the join
    /// node after the routed experts brings it back.
    pub(super) unsafe fn shexp(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `shexp_side`: weights, scales and F32 rows of x, device
        // tensors; dst holds the down output, then gate and up, then the SwiGLU.
        let (p_gu, p_act, p_down) = unsafe {
            let s = |i: usize| &*dst.src[i];
            let (wg, sg, x, wu, su, wd, sd) = (s(0), s(1), s(2), s(3), s(4), s(5), s(6));
            let (k, n) = (x.ne[0], x.ne[1] * x.ne[2] * x.ne[3]);
            let (mg, mu, md) = (wg.ne[1], wu.ne[1], wd.ne[1]);
            let out = dst.data as *mut f32;
            let gu = out.add((md * n) as usize);
            let act = gu.add(((mg + mu) * n) as usize);
            let none = Params {
                w: std::ptr::null(),
                wscale: std::ptr::null(),
                x: std::ptr::null(),
                xq: std::ptr::null(),
                xs: std::ptr::null(),
                dst: std::ptr::null_mut(),
                k: 0,
                m: 0,
                n,
                x_ld: 0,
                w_more: [std::ptr::null(); 2],
                wscale_more: [std::ptr::null(); 2],
                m_more: [0; 2],
            };
            let gate_up = Params {
                w: wg.data as *const i8,
                wscale: sg.data as *const f32,
                x: x.data as *const f32,
                dst: gu,
                k,
                m: mg,
                x_ld: (x.nb[1] / 4) as i64,
                w_more: [wu.data as *const i8, std::ptr::null()],
                wscale_more: [su.data as *const f32, std::ptr::null()],
                m_more: [mu, 0],
                ..none
            };
            let swiglu = SwigluParams {
                g: gu,
                u: gu.add((mg * n) as usize),
                dst: act,
                k: mg * n,
            };
            let down = Params {
                w: wd.data as *const i8,
                wscale: sd.data as *const f32,
                x: act,
                dst: out,
                k: wd.ne[0],
                m: md,
                x_ld: wd.ne[0],
                ..none
            };
            (gate_up, swiglu, down)
        };
        if p_gu.n == 0 {
            return Ok(());
        }
        if p_gu.k % K_ALIGN != 0 || p_down.k % K_ALIGN != 0 || p_gu.n > GEMV_MAX_N {
            return Err(format!(
                "i8_shexp: k {} / {} over {} tokens",
                p_gu.k, p_down.k, p_gu.n
            ));
        }
        crate::model::core::l2_prefetch::on_side(stream, |s| {
            gemv(p_gu, s)?;
            launch(K_SWIGLU, (blocks(p_act.k, 256)?, 1), 256, p_act, 0, s)?;
            gemv(p_down, s)
        })
    }
}
