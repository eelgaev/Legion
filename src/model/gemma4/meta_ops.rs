//! Gemma 4's small decode-step ops as Legion kernels on a tensor-parallel meta device (#1131):
//! `legion serve --meta-argmax` and `--meta-norm-add`, off by default.
//!
//! On a meta device (`--tp` on one machine) every node runs as a ggml-cuda kernel on each GPU,
//! and two of those use a handful of the GPU's SMs on a decode step of Gemma 4 31B over two
//! V100s:
//! - the greedy pick over the 262,144-token vocabulary: ggml's `argmax_f32`, one block a row,
//!   ~50-90 us a launch, in the verify step and every MTP draft pass. `--meta-argmax` runs
//!   [`crate::model::cluster_select::argmax`] instead, each row split over up to 64 blocks
//!   and joined in order, the same pick (ties included);
//! - the post-attention and post-FFN norms with their residual add, right after the
//!   all-reduces: ggml's fused `rms_norm + mul + add`, one block a row. `--meta-norm-add` runs
//!   [`norm_add`] instead, every row over several blocks that each compute the row's sum in
//!   ggml's order (the same bits) and write a slice of it.
//!
//! The ops run on the meta device through [`crate::ggml::meta_ext`] (each GPU runs them on its
//! own mirrored copy of the inputs). Steps of more rows than [`NORM_ADD_MAX_ROWS`] and
//! [`crate::model::cluster_select::MAX_ARGMAX_ROWS`] keep ggml's kernels: prompt steps, except
//! prompts that short, which take the ops too (the same bits either way).

use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(feature = "cuda")]
use std::os::raw::c_void;

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

#[cfg(test)]
mod tests;

static ARGMAX: AtomicBool = AtomicBool::new(false);
static NORM_ADD: AtomicBool = AtomicBool::new(false);

/// `--meta-argmax`: Gemma 4's greedy picks on a meta device as Legion's split argmax (graphs
/// built from now on; meta backends made from now on run external ops).
pub fn set_meta_argmax(on: bool) {
    ARGMAX.store(on, Ordering::Relaxed);
    if on {
        crate::ggml::meta_ext::set_enabled(true);
    }
}

/// `--meta-norm-add`: Gemma 4's post-attention and post-FFN norms with their residual add on
/// a meta device as [`norm_add`] (graphs built from now on; meta backends made from now on run
/// external ops).
pub fn set_meta_norm_add(on: bool) {
    NORM_ADD.store(on, Ordering::Relaxed);
    if on {
        crate::ggml::meta_ext::set_enabled(true);
    }
}

/// Each row's argmax of logits `x` made with the head weight `w`: on a meta device with
/// `--meta-argmax`, Legion's split argmax (ggml's pick bit for bit); otherwise
/// [`crate::model::cluster_select::argmax_of`].
pub(crate) fn argmax_of<'a>(ctx: &'a Context, x: Tensor<'a>, w: Tensor<'_>) -> Tensor<'a> {
    if w.is_meta() && ARGMAX.load(Ordering::Relaxed) && crate::ggml::meta_ext::enabled() {
        crate::model::cluster_select::argmax(ctx, x)
    } else {
        crate::model::cluster_select::argmax_of(ctx, x, w)
    }
}

/// Most rows [`norm_add`] takes: decode and verify steps (up to 63 rows with
/// `--spec-max-rows 63`) and prompts of up to 64 tokens; longer prompt steps keep ggml's kernel
/// (one block a row already fills the GPU there).
pub const NORM_ADD_MAX_ROWS: i64 = 64;

/// Whether [`norm_add`] takes `add(mul(rms_norm(x), w), a)`: `--meta-norm-add`, `w` on a meta
/// device, and the shapes ggml-cuda fuses into one rms_norm kernel: F32 `x` and `a` of the
/// same 2-D shape with at most [`NORM_ADD_MAX_ROWS`] rows, rows contiguous, `a` contiguous, an
/// F32 `w` of one contiguous row of `x`'s width.
pub(crate) fn takes_norm_add(x: Tensor<'_>, w: Tensor<'_>, a: Tensor<'_>) -> bool {
    NORM_ADD.load(Ordering::Relaxed)
        && crate::ggml::meta_ext::enabled()
        && w.is_meta()
        && norm_add_fits(
            (x.ty(), x.ne(), x.nb()),
            (w.ty(), w.ne(), w.is_contiguous()),
            (a.ty(), a.ne(), a.is_contiguous()),
        )
}

type Shape = (ffi::ggml_type, [i64; 4], [usize; 4]);
type Plain = (ffi::ggml_type, [i64; 4], bool);

/// The shape test of [`takes_norm_add`].
pub(crate) fn norm_add_fits(x: Shape, w: Plain, a: Plain) -> bool {
    let (xt, xne, xnb) = x;
    let [c, n, x2, x3] = xne;
    cfg!(feature = "cuda")
        && xt == types::F32
        && w.0 == types::F32
        && a.0 == types::F32
        && x2 == 1
        && x3 == 1
        && (1..=i32::MAX as i64).contains(&c)
        && (1..=NORM_ADD_MAX_ROWS).contains(&n)
        && xnb[0] == 4
        && w.1 == [c, 1, 1, 1]
        && w.2
        && a.1 == xne
        && a.2
}

static NORM_ADD_OP: ExternalOp = ExternalOp {
    name: "gemma_norm_add",
    cpu: cpu_norm_add,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_norm_add),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// `add(mul(rms_norm(x, eps), w), a)` ([`takes_norm_add`] must hold): F32 `[ncols, n]`, on a
/// GPU the bits of ggml-cuda's fused kernel.
pub(crate) fn norm_add<'a>(
    ctx: &'a Context,
    x: Tensor<'a>,
    w: Tensor<'a>,
    a: Tensor<'a>,
    eps: f32,
) -> Tensor<'a> {
    let [c, n, _, _] = x.ne();
    ctx.external_with(
        &NORM_ADD_OP,
        types::F32,
        [c, n, 1, 1],
        &[x, w, a],
        &[eps.to_bits() as i32],
    )
}

/// Blocks a row of [`norm_add`] for `rows` rows: about 96 blocks in all, 1 to 6 a row.
pub(crate) fn norm_add_parts(rows: i64) -> i32 {
    (96 / rows.max(1)).clamp(1, 6) as i32
}

unsafe fn cpu_norm_add(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `norm_add`, host tensors. The reference for tests (sums in f32
    // left to right, not ggml-cuda's order).
    unsafe {
        let eps = f32::from_bits(crate::ggml::external_params(dst)[0] as u32);
        let (x, w, a) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let (c, n) = (x.ne[0] as usize, x.ne[1] as usize);
        let w = std::slice::from_raw_parts(w.data as *const f32, c);
        let out = dst.data as *mut f32;
        for t in (ith..n).step_by(nth) {
            let row = (x.data as *const u8).add(t * x.nb[1]) as *const f32;
            let row = std::slice::from_raw_parts(row, c);
            let ar = (a.data as *const u8).add(t * a.nb[1]) as *const f32;
            let ar = std::slice::from_raw_parts(ar, c);
            let mean = row.iter().map(|v| v * v).sum::<f32>() / c as f32;
            let scale = 1.0 / (mean + eps).sqrt();
            for i in 0..c {
                *out.add(t * c + i) = scale * row[i] * w[i] + ar[i];
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[repr(C)]
struct NormAdd {
    x: *const f32,
    x_ld: i64,
    w: *const f32,
    a: *const f32,
    a_ld: i64,
    out: *mut f32,
    ncols: i32,
    n_rows: i32,
    parts: i32,
    eps: f32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_norm_add_launch(p: *const NormAdd, stream: *mut c_void) -> i32;
}

#[cfg(feature = "cuda")]
unsafe fn cuda_norm_add(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `norm_add`, device tensors of the stream's device.
    unsafe {
        let (x, w, a) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let p = NormAdd {
            x: x.data as *const f32,
            x_ld: (x.nb[1] / 4) as i64,
            w: w.data as *const f32,
            a: a.data as *const f32,
            a_ld: (a.nb[1] / 4) as i64,
            out: dst.data as *mut f32,
            ncols: x.ne[0] as i32,
            n_rows: x.ne[1] as i32,
            parts: norm_add_parts(x.ne[1]),
            eps: f32::from_bits(crate::ggml::external_params(dst)[0] as u32),
        };
        match legion_norm_add_launch(&p, stream) {
            0 => Ok(()),
            -1 => Err(format!("gemma_norm_add: shape {:?} unsupported", x.ne)),
            e => Err(format!("gemma_norm_add: CUDA error {e}")),
        }
    }
}
