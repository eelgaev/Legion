//! A Basalt pack's hyper-connection mixer after its norm at one-token steps, from the pack's FP8
//! mixer rows as stored (#1392): E4M3 codes with one scale per row, which the loader also maps in
//! place next to the BF16 copies it makes of them ([`names`]). One external op
//! ([`crate::ggml::ExternalOp`], kernels in `src/cuda/hc_pack8.cu`) of two kernels in place of
//! the one-token BF16 path's four (ggml-cuda's `mul_mat_vec_f` of the down matrix, the gate's
//! scale and SiLU, `mul_mat_vec_f` of the up matrix, the gated `hc_pre`):
//!
//! - the down matvec with the scale and SiLU in its epilogue, into the node's tail;
//! - the up matvec for the `hc` rows of each value (`c · e + i`) and the gated mix of the
//!   streams, the gates in registers.
//!
//! The final mixers (`output_hc`, the MTP head's `nextn.hc_head`) run ggml's plain ops after the
//! up matvec instead of the gated `hc_pre` (sigmoid, mul, the streams' adds, scale): the op's
//! second kernel then replays those. Where the mixer has inject weights (the layers' mixers, F32
//! `[hc · e, hc]`), one more CTA of the down kernel makes `inject @ xn` with ggml's one-token
//! `mul_mat_vec_f` arithmetic, in place of that matvec's own launch (#1392 round 2).
//!
//! Steps of 2-16 tokens (verify steps, several sequences) read the same rows through
//! [`crate::model::dense_mv::mul_mat_w8`]: ggml's `mul_mat_f` bits of the BF16 copies, which that
//! path runs, then the same gated mix.
//!
//! Each weight is rebuilt in registers as the BF16 value the loader made of it (code times
//! scale, exact in F32, rounded once to nearest even: [`crate::basalt`]'s widening), and each
//! sum is `mul_mat_vec_f`'s, in its order (ggml's block size, one FMA per value, its warp and
//! block reductions, as [`crate::model::core::mvf_bf16`] replays it), with the activation and
//! the mix in the expressions of Legion's `hc_lo_act` and `hc_mix16` kernels: every output has
//! the BF16 path's bits, from half the weight bytes (2 x 2 MiB a mixer on Qwen4-35B-A3B instead
//! of 2 x 4 MiB) and two launches less. On by default where it fits; `legion serve
//! --hc-pack-bf16` keeps the BF16 path (for comparisons). The CPU implementation is a reference
//! (plain F32 sums of the same weights).

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

static HC_PACK8: ExternalOp = ExternalOp {
    name: "hc_pack8",
    cpu: cpu_mix,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_mix),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Streams the kernels are built for.
pub const HC: i64 = 4;

/// Most values of the low-rank gate: rows of up to 512 values, where ggml's block size gives
/// each thread of `mul_mat_vec_f` one pair (the up kernel's replay holds one).
pub const MAX_RANK: i64 = 512;

/// Most values a down row may have: one row's codes and its 32 warp sums (128 bytes) fit the
/// down kernel's 48 KiB of shared memory (`DOWN_SMEM` in `src/cuda/hc_pack8.cu`; four rows'
/// fit up to 12,160 values, two rows' up to 24,448, and the kernel picks the most that fit).
pub const MAX_K: i64 = 48 * 1024 - 128;

static ON: AtomicBool = AtomicBool::new(true);

/// Rows a CTA of the down kernel takes from now on: 0 the default, or 1, 2 or 4 (tests and
/// tuning: the same bits).
#[cfg(feature = "cuda")]
static DOWN_ROWS: AtomicI32 = AtomicI32::new(0);

/// [`DOWN_ROWS`] (tests).
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn force_down_rows(rows: i32) {
    DOWN_ROWS.store(rows, Ordering::Relaxed);
}

/// Whether graphs built from now on run a Basalt pack's one-token mixers on its FP8 rows (on by
/// default, the same bits); off keeps the BF16 copies' path (`legion serve --hc-pack-bf16`).
pub fn set_on(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Whether graphs built now read a pack's FP8 mixer rows ([`set_on`]): this op at one token, and
/// [`crate::model::dense_mv::mul_mat_w8`] at 2-16 tokens.
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The names the loader gives the FP8 codes (`I8 [k, rows]`, as stored) and the row scales
/// (F32 `[rows]`, the pack's BF16 widened) of the mixer matrix `name` (`<base>.weight`):
/// `<base>.hcf8.weight` and `<base>.hcf8.scale`.
pub fn names(name: &str) -> (String, String) {
    let base = name.strip_suffix(".weight").unwrap_or(name);
    (format!("{base}.hcf8.weight"), format!("{base}.hcf8.scale"))
}

/// Whether `name` is a mixer matrix the ops read, whose codes the loader maps: a layer's
/// attention or FFN mixer's down or up matrix (`blk.<il>.hc_{attn,ffn}_{down,up}.weight`, the
/// MTP layer's too), the final mixer's (`output_hc_{down,up}.weight`) or the MTP head's output
/// mixer's (`blk.<il>.nextn.hc_head_{down,up}.weight`; those two mix the streams with ggml's
/// plain ops, which the op replays too).
pub fn takes_name(name: &str) -> bool {
    if matches!(name, "output_hc_down.weight" | "output_hc_up.weight") {
        return true;
    }
    name.strip_prefix("blk.").is_some_and(|r| {
        r.split_once('.').is_some_and(|(il, rest)| {
            !il.is_empty()
                && il.bytes().all(|c| c.is_ascii_digit())
                && matches!(
                    rest,
                    "hc_attn_down.weight"
                        | "hc_attn_up.weight"
                        | "hc_ffn_down.weight"
                        | "hc_ffn_up.weight"
                        | "nextn.hc_head_down.weight"
                        | "nextn.hc_head_up.weight"
                )
        })
    })
}

/// Whether `t` is a contiguous 2-D FP8 matrix (I8 `[k, rows]`) in the memory of one GPU (`host`:
/// or host memory, for tests).
fn codes(t: Tensor<'_>, k: i64, rows: i64, host: bool) -> bool {
    t.ty() == types::I8
        && (host || !t.is_host())
        && !t.is_meta()
        && t.is_contiguous()
        && t.ne() == [k, rows, 1, 1]
}

/// Whether `t` is the F32 row scales of a matrix of `rows` rows, contiguous, on the GPU (`host`:
/// or in host memory).
fn scales(t: Tensor<'_>, rows: i64, host: bool) -> bool {
    t.ty() == types::F32
        && (host || !t.is_host())
        && !t.is_meta()
        && t.is_contiguous()
        && t.elements() as i64 == rows
}

/// Whether [`mix`] takes the mixer with the down rows `down` (codes `[hc · e, rank]` and row
/// scales), the up rows `up` (codes `[rank, hc · e]` and row scales) and the normed streams `xn`
/// (one F32 column of `hc · e` values): the op on ([`set_on`]), CUDA, [`HC`] streams, rows of
/// whole 16-byte chunks up to [`MAX_K`], an even rank up to [`MAX_RANK`], Legion's mixer chain
/// and gated mix not switched off for comparisons; and the inject weights `inject` if given
/// ([`inject_fits`]).
pub fn fits(
    down: (Tensor<'_>, Tensor<'_>),
    up: (Tensor<'_>, Tensor<'_>),
    xn: Tensor<'_>,
    hc: i64,
    inject: Option<Tensor<'_>>,
) -> bool {
    cfg!(feature = "cuda")
        && ON.load(Ordering::Relaxed)
        // `--hc-chain-ggml` / `--hc-pre-ggml` (comparisons): ggml's elementwise ops and gated
        // mix, which this op would replace.
        && super::hc_chain::on()
        && super::hc_mix16::pre_on()
        && shape_fits(down, up, xn, hc, false)
        && inject.is_none_or(|w| inject_fits(w, xn.ne()[0], hc, false))
}

/// Whether the op also takes the mixer's inject weights `w` (`inject @ xn`, the per-stream
/// weights of the block's combine): F32 `[k, hc]`, contiguous, in the memory of one GPU (`host`:
/// or host memory, for tests).
fn inject_fits(w: Tensor<'_>, k: i64, hc: i64, host: bool) -> bool {
    w.ty() == types::F32
        && (host || !w.is_host())
        && !w.is_meta()
        && w.is_contiguous()
        && w.ne() == [k, hc, 1, 1]
}

/// [`fits`] whatever the build and the switch: the shapes and types the kernels take, in GPU
/// memory (`host`: or host memory, for tests).
fn shape_fits(
    down: (Tensor<'_>, Tensor<'_>),
    up: (Tensor<'_>, Tensor<'_>),
    xn: Tensor<'_>,
    hc: i64,
    host: bool,
) -> bool {
    let [k, n, x2, x3] = xn.ne();
    let rank = down.0.ne()[1];
    hc == HC
        && k > 0
        && k % (16 * hc) == 0
        && k <= MAX_K
        && rank > 0
        && rank % 2 == 0
        && rank <= MAX_RANK
        && n == 1
        && x2 == 1
        && x3 == 1
        && xn.ty() == types::F32
        && xn.is_contiguous()
        && (host || !xn.is_host())
        && codes(down.0, k, rank, host)
        && scales(down.1, rank, host)
        && codes(up.0, rank, k, host)
        && scales(up.1, k, host)
}

/// The mixed block input `scale · Σ_c xn_c · sigmoid(up · silu(down · xn / hc))` (`[e, 1]` F32)
/// of the normed streams `xn` (`[hc · e, 1]`) with the mixer's FP8 rows `down` and `up` (codes,
/// row scales): `gated`, with the bits of the layers' gated `hc_pre`; else with those of the
/// final mixers' plain ops (sigmoid, mul, the streams' adds, scale). With `inject` (F32
/// `[hc · e, hc]`), also `inject @ xn` (`[hc, 1]`, ggml's one-token matvec bits). Needs
/// [`fits`]. The node holds the low-rank gate after the mix, then the inject weights.
#[allow(clippy::too_many_arguments)]
pub fn mix<'a>(
    ctx: &'a Context,
    down: (Tensor<'a>, Tensor<'a>),
    up: (Tensor<'a>, Tensor<'a>),
    xn: Tensor<'a>,
    hc: i64,
    scale: f32,
    gated: bool,
    inject: Option<Tensor<'a>>,
) -> (Tensor<'a>, Option<Tensor<'a>>) {
    let k = xn.ne()[0];
    let (e, rank) = (k / hc, down.0.ne()[1]);
    let n_inj = if inject.is_some() { hc } else { 0 };
    let mut srcs = vec![down.0, down.1, up.0, up.1, xn];
    srcs.extend(inject);
    let node = ctx.external_with(
        &HC_PACK8,
        types::F32,
        [e + rank + n_inj, 1, 1, 1],
        &srcs,
        &[
            hc as i32,
            scale.to_bits() as i32,
            e as i32,
            i32::from(!gated),
        ],
    );
    let mixed = ctx.view_2d(node, [e, 1], e as usize * 4, 0);
    let inj = inject.map(|_| ctx.view_2d(node, [hc, 1], hc as usize * 4, (e + rank) as usize * 4));
    (mixed, inj)
}

/// Whether `t` is the inject part of a [`mix`] node (a view of its tail), which the block's
/// combine reads in place.
pub(crate) fn is_inject(t: Tensor<'_>) -> bool {
    // SAFETY: a live tensor and its view source; the fields are read only.
    unsafe {
        let src = (*t.raw()).view_src;
        !src.is_null()
            && crate::ggml::op_of(src).is_some_and(|op| std::ptr::eq(op, &HC_PACK8))
            && !(*src).src[5].is_null()
    }
}

fn param(dst: &ffi::ggml_tensor, i: usize) -> i32 {
    crate::ggml::external_params(dst)[i]
}

/// The BF16 value the loader makes of the E4M3 code `b` with the row scale `s` (code times
/// scale, rounded once to nearest even), widened to F32.
pub(crate) fn weight(b: u8, s: f32) -> f32 {
    let v = crate::hf::nvfp4::e4m3_to_f32(b) * s;
    f32::from_bits(u32::from(crate::hf::nvfp4::f32_to_bf16(v)) << 16)
}

/// Row `r` of the FP8 codes `w` (`k` values) as the loader's BF16 values with its scale.
///
/// # Safety
/// `w` is a host I8 tensor with a row `r` of `k` bytes, `s` a host F32 tensor with `r + 1`
/// values or more.
unsafe fn row(w: &ffi::ggml_tensor, s: &ffi::ggml_tensor, r: usize, k: usize) -> Vec<f32> {
    unsafe {
        let codes = std::slice::from_raw_parts((w.data as *const u8).add(r * w.nb[1]), k);
        let sc = *(s.data as *const f32).add(r);
        codes.iter().map(|&b| weight(b, sc)).collect()
    }
}

unsafe fn cpu_mix(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    // The gate is needed whole before the mix: one thread does both (a reference).
    if ith != 0 {
        return;
    }
    // SAFETY: a node made by `mix`: host tensors of the shapes `fits` checked.
    unsafe {
        let (dw, ds, uw, us, xn) = (
            &*dst.src[0],
            &*dst.src[1],
            &*dst.src[2],
            &*dst.src[3],
            &*dst.src[4],
        );
        let hc = param(dst, 0) as usize;
        let scale = f32::from_bits(param(dst, 1) as u32);
        let e = param(dst, 2) as usize;
        let (k, rank) = (e * hc, dw.ne[1] as usize);
        let out = dst.data as *mut f32;
        let x = std::slice::from_raw_parts(xn.data as *const f32, k);
        let lo: Vec<f32> = (0..rank)
            .map(|r| {
                let v: f32 = row(dw, ds, r, k).iter().zip(x).map(|(a, b)| a * b).sum();
                super::hc_fp8::lo_act(v, 1.0 / hc as f32)
            })
            .collect();
        // (The gated and the plain mix are the same sum; only their roundings differ.)
        for i in 0..e {
            let mut sum = 0f32;
            for c in 0..hc {
                let g: f32 = row(uw, us, c * e + i, rank)
                    .iter()
                    .zip(&lo)
                    .map(|(a, b)| a * b)
                    .sum();
                sum += x[c * e + i] * (1.0 / (1.0 + (-g).exp()));
            }
            *out.add(i) = scale * sum;
        }
        for (j, v) in lo.iter().enumerate() {
            *out.add(e + j) = *v;
        }
        if !dst.src[5].is_null() {
            let w = &*dst.src[5];
            for c in 0..hc {
                let r = std::slice::from_raw_parts(
                    (w.data as *const u8).add(c * w.nb[1]) as *const f32,
                    k,
                );
                *out.add(e + rank + c) = r.iter().zip(x).map(|(a, b)| a * b).sum();
            }
        }
    }
}

/// `legion_hc_pack8` of `src/cuda/hc_pack8.cu`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Params {
    down: *const u8,
    down_s: *const f32,
    up: *const u8,
    up_s: *const f32,
    xn: *const f32,
    lo: *mut f32,
    dst: *mut f32,
    k: i32,
    rank: i32,
    e: i32,
    lo_scale: f32,
    lo_bias: f32,
    scale: f32,
    down_rows: i32,
    inj: *const f32,
    inj_out: *mut f32,
    plain: i32,
    mix_bias: f32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_hc_pack8_launch(p: *const Params, stream: *mut c_void) -> i32;
}

#[cfg(feature = "cuda")]
unsafe fn cuda_mix(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `mix` (its shapes passed `fits`), device tensors of the stream's
    // device.
    unsafe {
        let (dw, ds, uw, us, xn) = (
            &*dst.src[0],
            &*dst.src[1],
            &*dst.src[2],
            &*dst.src[3],
            &*dst.src[4],
        );
        let hc = param(dst, 0);
        let e = param(dst, 2);
        let rank = dw.ne[1] as i32;
        let inj = dst.src[5];
        let p = Params {
            down: dw.data as *const u8,
            down_s: ds.data as *const f32,
            up: uw.data as *const u8,
            up_s: us.data as *const f32,
            xn: xn.data as *const f32,
            lo: (dst.data as *mut f32).add(e as usize),
            dst: dst.data as *mut f32,
            k: e * hc,
            rank,
            e,
            lo_scale: 1.0 / hc as f32,
            // ggml_scale's bias, a kernel argument there too.
            lo_bias: 0.0,
            scale: f32::from_bits(param(dst, 1) as u32),
            down_rows: DOWN_ROWS.load(Ordering::Relaxed),
            inj: if inj.is_null() {
                std::ptr::null()
            } else {
                (*inj).data as *const f32
            },
            inj_out: if inj.is_null() {
                std::ptr::null_mut()
            } else {
                (dst.data as *mut f32).add((e + rank) as usize)
            },
            plain: param(dst, 3),
            // ggml_scale's bias, a kernel argument there too.
            mix_bias: 0.0,
        };
        match legion_hc_pack8_launch(&p, stream) {
            0 => Ok(()),
            err => Err(format!("hc_pack8: error {err}")),
        }
    }
}

#[cfg(test)]
mod tests;
