//! qwen4exp's hyper-connection mixer at one-token steps with Q8_0 mixer weights on a GB10
//! (#1228): Qwen4-35B-A3B's GGUF, whose merged `hc_*_down_inject` keeps the mixer on ggml's
//! chain ([`super::hc::fits`] takes an F32 inject only).
//!
//! There, per mixer, ggml-cuda runs `quantize_q8_1` + `mul_mat_vec_q` for the down rows (with
//! the inject rows of the merged weight, #1228), Legion's scale and SiLU of the low-rank gate
//! ([`super::hc_chain::lo_act`]), `quantize_q8_1` + `mul_mat_vec_q` for the up rows, then
//! Legion's gated `hc_pre` ([`super::hc_mix16::hc_pre`]). Two external ops
//! ([`crate::ggml::ExternalOp`], kernels in `src/cuda/hc_mv1.cu`) take that over with the same
//! bits:
//!
//! - [`down`]: ggml's one-column Q8_0 mmvq (its warps per CTA, `MMVQ_PARAMETERS_GB10`'s wider
//!   CTA where it halves the K loop, [`ggml_warps`]; its K loop, products and cross-warp and warp
//!   sums) on the blocks of ggml's own `quantize_q8_1` ([`q8_group::quantized`]), every K step's
//!   weights loaded before the first product, the gate rows' scale and SiLU applied before the
//!   store (the lo_act launch goes).
//! - [`up_mix`]: the gate quantized as `quantize_q8_1` does, in each CTA, the up rows of the
//!   four streams of one value as ggml's one-column mmvq sums them at the rank's width (its
//!   small-K variant: one warp's sum of one product a lane), and ggml's gated `hc_pre` of them,
//!   the gates kept in registers (the up quantize and `hc_pre` launches go).
//!
//! At 2-8 tokens (MTP verify groups, a few users; #1228 round 3) the same ops run ggml's
//! `mul_mat_vec_q<Q8_0, n>` layout for the down rows (two rows a CTA, 4 warps up to 4 columns and
//! 2 above, every column's sums of a row in one thread's registers) and the up-mix for each
//! token (ggml's up mmvq leaves its small-K variant there but sums a row the same way). The
//! normed streams' Q8_1 blocks come from the norm itself ([`super::hc_chain::rms_mul_q8`]) where
//! it runs as Legion's op, so the down matvec has no quantize launch before it.
//!
//! Taken where [`down_fits`]: CUDA, 1 to [`MAX_TOKENS`] tokens, Q8_0 weights in the memory of
//! one GPU that is a GB10 (compute capability 12.1, where ggml's GB10 mmvq table applies and
//! where it was measured; the weight's own device, [`on_gb10`]). On by default there; `legion
//! serve --hc-mv1-ggml` keeps ggml's matvecs ([`set_hc_mv1`]), and so does `--hc-chain-ggml`,
//! which asks for ggml's scale and SiLU of the gate. The CPU
//! implementations are references (dequantized weights, plain F32 sums).

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};
use crate::model::core::q8_group;

static HC_MV1_DOWN: ExternalOp = ExternalOp {
    name: "hc_mv1_down",
    cpu: cpu_down,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_down),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static HC_MV1_UP_MIX: ExternalOp = ExternalOp {
    name: "hc_mv1_up_mix",
    cpu: cpu_up_mix,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_up_mix),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Values per Q8_0 / Q8_1 block.
const GROUP: i64 = 32;

/// Bytes of a Q8_0 block: an F16 scale, 32 int8.
const Q8_0_BYTES: usize = 34;

/// ggml's Q8_0 blocks per warp and K step (`vdr * warp_size / qi` = 2 * 32 / 8).
const BLOCKS_PER_WARP_STEP: i64 = 8;

/// ggml's warps per CTA for one column on its generic table (and the GB10's base).
const GGML_WARPS: i64 = 4;

/// Most K steps a thread of the down kernel holds (`MAX_IT` in `src/cuda/hc_mv1.cu`).
const MAX_STEPS: i64 = 8;

/// Most Q8_0 blocks of an up row ([`up_mix`]: `UP_BLOCKS`; ggml's small-K variant with one
/// busy warp).
pub const UP_MAX_BLOCKS: i64 = 8;

/// Streams the up-mix kernel is built for.
pub const HC: i64 = 4;

/// Most tokens a step the ops take (ggml-cuda's `MMVQ_MAX_BATCH_SIZE`; more go to its MMQ).
pub const MAX_TOKENS: i64 = 8;

/// The compute capability the ops run on by default: a GB10.
const GB10_CC: i32 = 121;

/// Whether graphs built from now on may take the ops (on by default).
static ON: AtomicBool = AtomicBool::new(true);

/// Sets whether graphs built from now on run the one-token Q8_0 mixer matvecs as this module's
/// ops where they apply (`legion serve --hc-mv1-ggml` turns them off; the same bits either way).
pub fn set_hc_mv1(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// See [`set_hc_mv1`].
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// ggml-cuda's warps per CTA for a one-column Q8_0 mmvq whose rows have `blocks` blocks, on a
/// GB10 (`gb10`) or not, where it does not take its small-K variant (`blocks` of at least
/// [`GGML_WARPS`] K steps' worth): its GB10 table doubles them when that halves the K loop with
/// at most an eighth of the wider CTA idle (`should_halve_iters`).
pub fn ggml_warps(blocks: i64, gb10: bool) -> i64 {
    let per = GGML_WARPS * BLOCKS_PER_WARP_STEP;
    let iters = (blocks + per - 1) / per;
    let wide = (blocks + 2 * per - 1) / (2 * per);
    let idle = wide * 2 - iters;
    if gb10 && idle * 8 <= wide * 2 {
        2 * GGML_WARPS
    } else {
        GGML_WARPS
    }
}

/// ggml-cuda's warps per CTA for a Q8_0 mmvq of `n` columns (1 to [`MAX_TOKENS`]) whose rows
/// have `blocks` blocks: [`ggml_warps`] at one column, its generic table's 4 up to 4 columns and
/// 2 above (the GB10 table widens one column only).
pub fn ggml_warps_n(n: i64, blocks: i64, gb10: bool) -> i64 {
    match n {
        1 => ggml_warps(blocks, gb10),
        2..=4 => GGML_WARPS,
        _ => GGML_WARPS / 2,
    }
}

/// Whether ggml-cuda takes its one-column small-K variant for rows of `blocks` blocks (more
/// rows per CTA; [`up_mix`]'s layout, never [`down`]'s).
pub fn ggml_small_k(blocks: i64) -> bool {
    blocks < GGML_WARPS * BLOCKS_PER_WARP_STEP
}

/// Whether graphs built now may take the ops: on and built with CUDA. Each weight's device
/// decides the rest ([`on_gb10`]).
pub fn enabled() -> bool {
    on() && cfg!(feature = "cuda")
}

/// Whether the weight `w` lives on a GB10 (its own device, not the calling thread's: a box may
/// hold GPUs of different kinds). Weights on other devices, or on none, keep ggml's matvecs.
pub fn on_gb10(w: Tensor<'_>) -> bool {
    gb10_by(w.cuda_device(), crate::hw::per_device::compute_capability)
}

/// [`on_gb10`] of the device `dev` with the compute capabilities `cc_of` gives.
fn gb10_by(dev: Option<usize>, cc_of: impl FnOnce(usize) -> Option<i32>) -> bool {
    dev.is_some_and(|d| cc_of(d) == Some(GB10_CC))
}

/// Whether `w` is a Q8_0 matrix in one GB10's memory ([`on_gb10`]) of rows of `k` values, whole
/// blocks between rows.
fn q8_rows(w: Tensor<'_>, k: i64) -> bool {
    q8_layout(w, k) && on_gb10(w)
}

/// [`q8_rows`] whatever GPU `w` is on.
fn q8_layout(w: Tensor<'_>, k: i64) -> bool {
    let [wk, rows, w2, w3] = w.ne();
    let nb = w.nb();
    w.ty() == types::Q8_0
        && !w.is_host()
        && !w.is_meta()
        && wk == k
        && rows > 0
        && rows <= i32::MAX as i64
        && w2 == 1
        && w3 == 1
        && nb[0] == Q8_0_BYTES
        && nb[1].is_multiple_of(2)
        && nb[1] >= k as usize / GROUP as usize * Q8_0_BYTES
}

/// Whether `x` is 1 to [`MAX_TOKENS`] F32 columns of `k` values, each contiguous, columns a
/// whole number of floats apart and at least `k` (`packed`: exactly `k`).
fn columns(x: Tensor<'_>, k: i64, packed: bool) -> bool {
    let [xk, n, x2, x3] = x.ne();
    let nb = x.nb();
    x.ty() == types::F32
        && xk == k
        && (1..=MAX_TOKENS).contains(&n)
        && x2 == 1
        && x3 == 1
        && nb[0] == 4
        && nb[1].is_multiple_of(4)
        && if packed {
            n == 1 || nb[1] == k as usize * 4
        } else {
            nb[1] >= k as usize * 4 && nb[1] / 4 <= i32::MAX as usize
        }
}

/// Whether [`down`] computes `w @ xn` as ggml's mmvq would: a Q8_0 `w` (`[k, rows]`, at least
/// `rank` rows), `k` a multiple of 32 whose blocks ggml runs without its small-K variant, `xn`
/// 1 to [`MAX_TOKENS`] packed F32 columns ([`down_fits_shape`]); `w` on a GB10 ([`on_gb10`]),
/// whose mmvq table sets the warps.
pub fn down_fits(w: Tensor<'_>, rank: i64, xn: Tensor<'_>) -> bool {
    let [k, n, _, _] = xn.ne();
    columns(xn, k, true) && down_fits_shape(w, rank, k, n)
}

/// [`down_fits`] before `xn` exists (the norm writes its Q8_1 blocks only for a matvec that will
/// read them): `n` columns of `k` values. One column: the kernel holds a thread's K steps
/// ([`MAX_STEPS`]); more: an even row count (ggml's two rows a CTA).
pub fn down_fits_shape(w: Tensor<'_>, rank: i64, k: i64, n: i64) -> bool {
    on_gb10(w) && down_shape(w, rank, k, n)
}

/// [`down_fits_shape`] whatever GPU `w` is on (the warps of ggml's GB10 mmvq table).
fn down_shape(w: Tensor<'_>, rank: i64, k: i64, n: i64) -> bool {
    let blocks = k / GROUP;
    let per_step = ggml_warps(blocks, true) * BLOCKS_PER_WARP_STEP;
    let rows = w.ne()[1];
    k > 0
        && k % GROUP == 0
        && k <= i32::MAX as i64
        && (1..=MAX_TOKENS).contains(&n)
        && q8_layout(w, k)
        && (0..=rows).contains(&rank)
        && !ggml_small_k(blocks)
        && if n == 1 {
            blocks <= MAX_STEPS * per_step
        } else {
            rows % 2 == 0 && rows * n <= i32::MAX as i64
        }
}

/// Whether [`up_mix`] takes `up` (Q8_0 `[rank, hc · e]`), `lo` (1 to [`MAX_TOKENS`] F32 columns
/// of `rank` values, columns any whole number of floats apart: rows of [`down`]'s node) and
/// `xn` (as many packed F32 columns of `hc · e`): [`HC`] streams, a rank of whole blocks up to
/// [`UP_MAX_BLOCKS`] (ggml's small-K width).
pub fn up_mix_fits(up: Tensor<'_>, lo: Tensor<'_>, xn: Tensor<'_>, hc: i64) -> bool {
    let rank = lo.ne()[0];
    let [k, n, _, _] = xn.ne();
    hc == HC
        && rank > 0
        && rank % GROUP == 0
        && rank / GROUP <= UP_MAX_BLOCKS
        && ggml_small_k(rank / GROUP)
        && k % hc == 0
        && k <= i32::MAX as i64
        && lo.ne()[1] == n
        && columns(lo, rank, false)
        && columns(xn, k, true)
        && q8_rows(up, rank)
        && up.ne()[1] == k
}

/// The down projection of the normed streams `xn` (`n` F32 columns) by the Q8_0 rows of `w`
/// (the down rows, then any others, e.g. a GGUF's merged inject rows): F32 `[rows, n]`, the
/// first `rank` rows as [`super::hc_chain::lo_act`] leaves them (`silu(scale · x)`), the others
/// as the matmul writes them. Needs [`down_fits`].
pub fn down<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    xn: Tensor<'a>,
    rank: i64,
    scale: f32,
) -> Tensor<'a> {
    let rows = w.ne()[1];
    let [k, n, _, _] = xn.ne();
    let nw = ggml_warps_n(n, k / GROUP, on_gb10(w));
    let xq = q8_group::quantized(ctx, xn);
    ctx.external_with(
        &HC_MV1_DOWN,
        types::F32,
        [rows, n, 1, 1],
        &[w, xn, xq],
        &[rank as i32, scale.to_bits() as i32, nw as i32],
    )
}

/// Whether `t` is a node made by [`down`] (whose row views the combine reads in place).
///
/// # Safety
/// `t` points to a valid tensor.
pub unsafe fn is_down(t: *const ffi::ggml_tensor) -> bool {
    // SAFETY: the caller's.
    unsafe { crate::ggml::op_of(t) }.is_some_and(|op| std::ptr::eq(op, &HC_MV1_DOWN))
}

/// `hc_pre(xn, up @ lo, scale)` (ggml's gated hc_pre of the streams `xn`, `[e · hc, n]`, by the
/// gates of the up projection of `lo`), F32 `[e, n]`. Needs [`up_mix_fits`].
pub fn up_mix<'a>(
    ctx: &'a Context,
    up: Tensor<'a>,
    lo: Tensor<'a>,
    xn: Tensor<'a>,
    hc: i64,
    scale: f32,
) -> Tensor<'a> {
    let [k, n, _, _] = xn.ne();
    let e = k / hc;
    ctx.external_with(
        &HC_MV1_UP_MIX,
        types::F32,
        [e, n, 1, 1],
        &[up, lo, xn],
        &[hc as i32, scale.to_bits() as i32],
    )
}

fn param(dst: &ffi::ggml_tensor, i: usize) -> i32 {
    crate::ggml::external_params(dst)[i]
}

/// Row `r` of the Q8_0 matrix `w` (`k` values), dequantized.
///
/// # Safety
/// `w` is a host Q8_0 tensor with a row `r` of `k` values.
unsafe fn q8_row(w: &ffi::ggml_tensor, r: usize, k: usize) -> Vec<f32> {
    unsafe {
        let row = (w.data as *const u8).add(r * w.nb[1]);
        (0..k)
            .map(|i| {
                let b = row.add(i / GROUP as usize * Q8_0_BYTES);
                let d = ffi::ggml_fp16_to_fp32(u16::from_le_bytes([*b, *b.add(1)]));
                d * (*b.add(2 + i % GROUP as usize) as i8) as f32
            })
            .collect()
    }
}

/// ggml's `silu(scale(x, s))` (as [`super::hc_chain`]'s reference).
fn lo_act(x: f32, s: f32) -> f32 {
    let v = s * x;
    v / (1.0 + (-v).exp())
}

unsafe fn cpu_down(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `down`: host tensors, `w` Q8_0, `xn` one F32 column.
    unsafe {
        let (w, xn) = (&*dst.src[0], &*dst.src[1]);
        let (k, n) = (xn.ne[0] as usize, xn.ne[1] as usize);
        let rank = param(dst, 0) as usize;
        let scale = f32::from_bits(param(dst, 1) as u32);
        let rows = w.ne[1] as usize;
        let out = dst.data as *mut f32;
        for r in (ith..rows).step_by(nth) {
            let wr = q8_row(w, r, k);
            for t in 0..n {
                let x = std::slice::from_raw_parts(
                    (xn.data as *const u8).add(t * xn.nb[1]) as *const f32,
                    k,
                );
                let v: f32 = wr.iter().zip(x).map(|(a, b)| a * b).sum();
                *out.add(t * rows + r) = if r < rank { lo_act(v, scale) } else { v };
            }
        }
    }
}

unsafe fn cpu_up_mix(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `up_mix`: host tensors, `up` Q8_0, `lo` and `xn` F32 columns.
    unsafe {
        let (up, lo, xn) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let rank = lo.ne[0] as usize;
        let hc = param(dst, 0) as usize;
        let scale = f32::from_bits(param(dst, 1) as u32);
        let (e, n) = (dst.ne[0] as usize, dst.ne[1] as usize);
        let out = dst.data as *mut f32;
        for i in (ith..e).step_by(nth) {
            let rows: Vec<Vec<f32>> = (0..hc).map(|c| q8_row(up, c * e + i, rank)).collect();
            for t in 0..n {
                let l = std::slice::from_raw_parts(
                    (lo.data as *const u8).add(t * lo.nb[1]) as *const f32,
                    rank,
                );
                let x = (xn.data as *const u8).add(t * xn.nb[1]) as *const f32;
                let mut sum = 0f32;
                for (c, row) in rows.iter().enumerate() {
                    let g: f32 = row.iter().zip(l).map(|(a, b)| a * b).sum();
                    sum += *x.add(c * e + i) * (1.0 / (1.0 + (-g).exp()));
                }
                *out.add(t * e + i) = scale * sum;
            }
        }
    }
}

/// `legion_hc_mv1` of `src/cuda/hc_mv1.cu`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Params {
    w: *const c_void,
    w_nb1: i64,
    xq: *const c_void,
    lo: *const f32,
    xn: *const f32,
    dst: *mut f32,
    k: i32,
    rows: i32,
    rank: i32,
    nw: i32,
    e: i32,
    hc: i32,
    scale: f32,
    bias: f32,
    n: i32,
    lo_ld: i32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_hc_mv1_down_launch(p: *const Params, stream: *mut c_void) -> i32;
    fn legion_hc_mv1_up_mix_launch(p: *const Params, stream: *mut c_void) -> i32;
}

#[cfg(feature = "cuda")]
fn launched(name: &str, e: i32) -> Result<(), String> {
    match e {
        0 => Ok(()),
        e => Err(format!("{name}: error {e}")),
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_down(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `down` (its shapes passed `down_fits`), device tensors of the
    // stream's device.
    unsafe {
        let (w, xn, xq) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let p = Params {
            w: w.data as *const c_void,
            w_nb1: w.nb[1] as i64,
            xq: xq.data as *const c_void,
            lo: std::ptr::null(),
            xn: std::ptr::null(),
            dst: dst.data as *mut f32,
            k: xn.ne[0] as i32,
            rows: w.ne[1] as i32,
            rank: param(dst, 0),
            nw: param(dst, 2),
            e: 0,
            hc: 0,
            scale: f32::from_bits(param(dst, 1) as u32),
            bias: 0.0,
            n: xn.ne[1] as i32,
            lo_ld: 0,
        };
        launched("hc_mv1_down", legion_hc_mv1_down_launch(&p, stream))
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_up_mix(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `up_mix` (its shapes passed `up_mix_fits`), device tensors of the
    // stream's device.
    unsafe {
        let (up, lo, xn) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let p = Params {
            w: up.data as *const c_void,
            w_nb1: up.nb[1] as i64,
            xq: std::ptr::null(),
            lo: lo.data as *const f32,
            xn: xn.data as *const f32,
            dst: dst.data as *mut f32,
            k: lo.ne[0] as i32,
            rows: up.ne[1] as i32,
            rank: 0,
            nw: 0,
            e: dst.ne[0] as i32,
            hc: param(dst, 0),
            scale: f32::from_bits(param(dst, 1) as u32),
            bias: 0.0,
            n: dst.ne[1] as i32,
            lo_ld: (lo.nb[1] / 4) as i32,
        };
        launched("hc_mv1_up_mix", legion_hc_mv1_up_mix_launch(&p, stream))
    }
}

#[cfg(test)]
mod tests;
