//! Gemma 4's small decode-step ops as Legion kernels on a tensor-parallel meta device (#1131):
//! `legion serve --meta-argmax` and `--meta-norm-add`, on by default for Gemma 4 (#1361,
//! [`default_on`]; `--no-meta-argmax` / `--no-meta-norm-add` keep ggml's kernels).
//!
//! On a meta device (`--tp` on one machine) every node runs as a ggml-cuda kernel on each GPU,
//! and two of those use a handful of the GPU's SMs on a decode step of Gemma 4 31B over two
//! V100s:
//! - the greedy pick over the 262,144-token vocabulary: ggml's `argmax_f32`, one block a row,
//!   ~50-90 us a launch, in the verify step and every MTP draft pass. `--meta-argmax` runs
//!   [`crate::model::cluster_select::argmax_split`] instead, each row split over 32 to 64
//!   blocks ([`argmax_parts`]) and joined in order, the same pick (ties included);
//! - the post-attention and post-FFN norms with their residual add, right after the
//!   all-reduces: ggml's fused `rms_norm + mul + add`, one block a row. `--meta-norm-add` runs
//!   [`norm_add`] instead, every row over several blocks that each compute the row's sum in
//!   ggml's order (the same bits) and write a slice of it; where the next node is the norm
//!   that reads the new residual (the FFN's pre-norm, the next layer's attention pre-norm
//!   behind the layer scale), [`norm_add_norm`] makes both in one kernel.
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

/// Whether a model of architecture `arch` takes [`set_meta_argmax`] and [`set_meta_norm_add`]
/// where `--meta-argmax` / `--meta-norm-add` (or their `--no-` forms) are not given: Gemma 4
/// (#1361). Both keep ggml's bits; on Gemma 4 31B over two V100s (`--tp 2`, MTP k=3) they took
/// det 1-user decode from 96.7 to 99.5 tok/s, prefill flat. They act on meta devices only
/// (`--tp` on one machine); other architectures keep ggml's kernels.
pub fn default_on(arch: &str) -> bool {
    arch == "gemma4"
}

/// Applies [`default_on`] for `arch` to the switches not given (`argmax` / `norm_add`
/// `None`), before the meta backends are made.
pub fn apply_defaults(arch: &str, argmax: Option<bool>, norm_add: Option<bool>) {
    if !default_on(arch) {
        return;
    }
    if argmax.is_none() {
        set_meta_argmax(true);
    }
    if norm_add.is_none() {
        set_meta_norm_add(true);
    }
}

/// Each row's argmax of logits `x` made with the head weight `w`: on a meta device with
/// `--meta-argmax`, Legion's split argmax (ggml's pick bit for bit); otherwise
/// [`crate::model::cluster_select::argmax_of`].
pub(crate) fn argmax_of<'a>(ctx: &'a Context, x: Tensor<'a>, w: Tensor<'_>) -> Tensor<'a> {
    if w.is_meta() && ARGMAX.load(Ordering::Relaxed) && crate::ggml::meta_ext::enabled() {
        crate::model::cluster_select::argmax_split(ctx, x, argmax_parts(x.ne()[1]))
    } else {
        crate::model::cluster_select::argmax_of(ctx, x, w)
    }
}

/// CTAs a row of [`argmax_of`]'s split argmax for `rows` rows: 64 for one or two rows, fewer
/// for more, 32 from 4 rows (V100, 262,144 columns, us for 1 / 3 / 4 rows: 64 CTAs 4.9 / 7.2 /
/// 8.5, 48 CTAs 5.3 / 6.6 / 8.1, 32 CTAs 5.5 / 7.5 / 7.6; 128 or more only slower).
pub(crate) fn argmax_parts(rows: i64) -> i64 {
    (128 / rows.max(1)).clamp(32, 64)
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

/// Whether tensor-parallel ranks (one executor per GPU, no meta device) run
/// `add(mul(rms_norm(x), w), a)` as [`norm_add`] (and with `w2` the next norm as
/// [`norm_add_norm`]): the shapes those take, on V100s and on compute capability 8.9 (L40S),
/// where ggml's one block a row was measured. The op follows the ranks' sum, which cuts the
/// CUDA graph there already. Weights in host memory (ranks on the CPU backend) keep ggml's
/// ops: the CPU version of this op is not bit-equal to them.
pub(crate) fn rank_takes(x: Tensor<'_>, w: Tensor<'_>, a: Tensor<'_>) -> bool {
    matches!(crate::model::dense_mv::compute_capability(), Some(70 | 89))
        && !w.is_meta()
        && !w.is_host()
        && norm_add_fits(
            (x.ty(), x.ne(), x.nb()),
            (w.ty(), w.ne(), w.is_contiguous()),
            (a.ty(), a.ne(), a.is_contiguous()),
        )
}

/// Whether what [`rank_takes`] takes for `x` can also make the norm with weight `w2` that reads
/// the sum ([`norm_add_norm`], without a scale).
pub(crate) fn rank_takes_norm(x: Tensor<'_>, w2: Tensor<'_>) -> bool {
    !w2.is_meta() && norm_add_norm_fits(x.ne(), None, (w2.ty(), w2.ne(), w2.is_contiguous()))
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

/// Widest rows [`norm_add_norm`] takes (its kernel keeps a row in registers, 8 columns a
/// thread).
pub const NORM_ADD_NORM_MAX_COLS: i64 = 8192;

/// Whether [`norm_add_norm`] takes `add(mul(rms_norm(x), w), a)` (which [`takes_norm_add`]
/// must take), times the scalar `s` if any, normed again with the weight `w2`: `w2` an F32
/// contiguous row of `x`'s width on the meta device, `s` an F32 `[1]`, rows of at most
/// [`NORM_ADD_NORM_MAX_COLS`].
pub(crate) fn takes_norm_add_norm(x: Tensor<'_>, s: Option<Tensor<'_>>, w2: Tensor<'_>) -> bool {
    w2.is_meta()
        && norm_add_norm_fits(
            x.ne(),
            s.map(|s| (s.ty(), s.ne(), s.is_contiguous())),
            (w2.ty(), w2.ne(), w2.is_contiguous()),
        )
}

/// The shape test of [`takes_norm_add_norm`] (beyond [`norm_add_fits`]).
pub(crate) fn norm_add_norm_fits(xne: [i64; 4], s: Option<Plain>, w2: Plain) -> bool {
    let c = xne[0];
    c <= NORM_ADD_NORM_MAX_COLS
        && w2 == (types::F32, [c, 1, 1, 1], true)
        && s.is_none_or(|s| s == (types::F32, [1, 1, 1, 1], true))
}

static NORM_ADD_NORM_OP: ExternalOp = ExternalOp {
    name: "gemma_norm_add_norm",
    cpu: cpu_norm_add_norm,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_norm_add_norm),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// [`norm_add`] times the scalar `s` (if any) and the next norm of that, as one op (both
/// [`takes_norm_add`] and [`takes_norm_add_norm`] must hold): `(r, h)` with
/// `r = add(mul(rms_norm(x, eps), w), a) [* s]` and `h = mul(rms_norm(r, eps2), w2)`, F32
/// `[ncols, n]` views of one node; on a GPU each the bits of ggml-cuda's kernels for the same
/// nodes. A Gemma layer's post-norm + residual add with the next norm that reads the residual
/// (the FFN's pre-norm, or the next layer's attention pre-norm behind the layer scale).
pub(crate) fn norm_add_norm<'a>(
    ctx: &'a Context,
    x: Tensor<'a>,
    w: Tensor<'a>,
    a: Tensor<'a>,
    s: Option<Tensor<'a>>,
    w2: Tensor<'a>,
    (eps, eps2): (f32, f32),
) -> (Tensor<'a>, Tensor<'a>) {
    let [c, n, _, _] = x.ne();
    let mut args = vec![x, w, a, w2];
    args.extend(s);
    let t = ctx.external_with(
        &NORM_ADD_NORM_OP,
        types::F32,
        [c, n, 2, 1],
        &args,
        &[eps.to_bits() as i32, eps2.to_bits() as i32],
    );
    let row = 4 * c as usize;
    let plane = row * n as usize;
    (
        ctx.view_2d(t, [c, n], row, 0),
        ctx.view_2d(t, [c, n], row, plane),
    )
}

/// [`norm_add_norm`] without a scale, and `h` as BF16 from the same launch, the bits of
/// ggml-cuda's cast of it: what the cast of `h` for a BF16 matmul returns from now on
/// ([`Context::set_shared_cast`]). `x` of an even number of values.
pub(crate) fn norm_add_norm_bf16<'a>(
    ctx: &'a Context,
    x: Tensor<'a>,
    w: Tensor<'a>,
    a: Tensor<'a>,
    w2: Tensor<'a>,
    (eps, eps2): (f32, f32),
) -> (Tensor<'a>, Tensor<'a>) {
    let [c, n, _, _] = x.ne();
    let plane = c * n;
    assert_eq!(plane % 2, 0, "norm_add_norm_bf16: an odd number of values");
    // Two planes of F32 and one of BF16.
    let t = ctx.external_with(
        &NORM_ADD_NORM_OP,
        types::F32,
        [2 * plane + plane / 2, 1, 1, 1],
        &[x, w, a, w2],
        &[eps.to_bits() as i32, eps2.to_bits() as i32, 1],
    );
    let (row, bytes) = (4 * c as usize, 4 * plane as usize);
    let h = ctx.view_2d(t, [c, n], row, bytes);
    let b = ctx.view_1d(t, plane / 2, 2 * bytes);
    ctx.set_shared_cast(
        h,
        types::BF16,
        ctx.reinterpret(b, types::BF16, [c, n, 1, 1]),
    );
    (ctx.view_2d(t, [c, n], row, 0), h)
}

/// Whether `dst` is [`norm_add_norm_bf16`]'s node: then its BF16 plane, behind the two of
/// `values` F32 each.
unsafe fn bf16_plane(dst: &ffi::ggml_tensor, values: usize) -> Option<*mut u16> {
    // SAFETY: a node of `NORM_ADD_NORM_OP`; the third parameter is 0 where it was not given.
    (crate::ggml::external_params(dst)[2] != 0)
        .then(|| unsafe { (dst.data as *mut f32).add(2 * values) as *mut u16 })
}

/// Blocks a row of [`norm_add_norm`] for `rows` rows: about 32 blocks in all, 1 to 6 a row
/// (its 1,024-thread blocks keep a row in registers, one block an SM; V100, 5,376 columns, us
/// at 4 / 16 / 63 rows: 6 a row 4.9 / 9.2 / 20.8, 32 in all 4.9 / 5.2 / 7.3); on compute
/// capability 8.9 (`ada`: an L40S's 142 SMs) about 128 in all.
pub(crate) fn norm_add_norm_parts(rows: i64, ada: bool) -> i32 {
    let all = if ada { 128 } else { 32 };
    (all / rows.max(1)).clamp(1, 6) as i32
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

unsafe fn cpu_norm_add_norm(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `norm_add_norm`, host tensors. The reference for tests (sums in
    // f32 left to right, not ggml-cuda's order).
    unsafe {
        let eps = [0, 1].map(|i| f32::from_bits(crate::ggml::external_params(dst)[i] as u32));
        let (x, w, a, w2) = (&*dst.src[0], &*dst.src[1], &*dst.src[2], &*dst.src[3]);
        let s = (!dst.src[4].is_null()).then(|| *((*dst.src[4]).data as *const f32));
        let (c, n) = (x.ne[0] as usize, x.ne[1] as usize);
        let w = std::slice::from_raw_parts(w.data as *const f32, c);
        let w2 = std::slice::from_raw_parts(w2.data as *const f32, c);
        let out = dst.data as *mut f32;
        let bf16 = bf16_plane(dst, c * n);
        let rms = |v: &[f32], eps: f32| {
            1.0 / (v.iter().map(|v| v * v).sum::<f32>() / c as f32 + eps).sqrt()
        };
        for t in (ith..n).step_by(nth) {
            let row = (x.data as *const u8).add(t * x.nb[1]) as *const f32;
            let row = std::slice::from_raw_parts(row, c);
            let ar = (a.data as *const u8).add(t * a.nb[1]) as *const f32;
            let ar = std::slice::from_raw_parts(ar, c);
            let scale = rms(row, eps[0]);
            let r: Vec<f32> = (0..c)
                .map(|i| {
                    let v = scale * row[i] * w[i] + ar[i];
                    s.map_or(v, |s| v * s)
                })
                .collect();
            let scale2 = rms(&r, eps[1]);
            for i in 0..c {
                *out.add(t * c + i) = r[i];
                let h = scale2 * r[i] * w2[i];
                *out.add((n + t) * c + i) = h;
                if let Some(b) = bf16 {
                    *b.add(t * c + i) = crate::model::nvfp4_mm::bf16_bits(h);
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[repr(C)]
struct NormAddNorm {
    x: *const f32,
    x_ld: i64,
    w: *const f32,
    a: *const f32,
    a_ld: i64,
    s: *const f32,
    w2: *const f32,
    out: *mut f32,
    out_bf16: *mut c_void,
    ncols: i32,
    n_rows: i32,
    parts: i32,
    eps: f32,
    eps2: f32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_norm_add_norm_launch(p: *const NormAddNorm, stream: *mut c_void) -> i32;
}

#[cfg(feature = "cuda")]
unsafe fn cuda_norm_add_norm(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `norm_add_norm`, device tensors of the stream's device.
    unsafe {
        let (x, w, a, w2) = (&*dst.src[0], &*dst.src[1], &*dst.src[2], &*dst.src[3]);
        let s = dst.src[4];
        let p = NormAddNorm {
            x: x.data as *const f32,
            x_ld: (x.nb[1] / 4) as i64,
            w: w.data as *const f32,
            a: a.data as *const f32,
            a_ld: (a.nb[1] / 4) as i64,
            s: if s.is_null() {
                std::ptr::null()
            } else {
                (*s).data as *const f32
            },
            w2: w2.data as *const f32,
            out: dst.data as *mut f32,
            out_bf16: bf16_plane(dst, (x.ne[0] * x.ne[1]) as usize)
                .map_or(std::ptr::null_mut(), |b| b as *mut c_void),
            ncols: x.ne[0] as i32,
            n_rows: x.ne[1] as i32,
            parts: norm_add_norm_parts(
                x.ne[1],
                crate::model::dense_mv::compute_capability() == Some(89),
            ),
            eps: f32::from_bits(crate::ggml::external_params(dst)[0] as u32),
            eps2: f32::from_bits(crate::ggml::external_params(dst)[1] as u32),
        };
        match legion_norm_add_norm_launch(&p, stream) {
            0 => Ok(()),
            -1 => Err(format!("gemma_norm_add_norm: shape {:?} unsupported", x.ne)),
            e => Err(format!("gemma_norm_add_norm: CUDA error {e}")),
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
