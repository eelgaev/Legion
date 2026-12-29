//! Int8 copies of BF16 dense projections for small steps (`legion serve --dense-int8`, #1375).
//!
//! A decode step of a few sequences reads every BF16 projection once, at the GPU's memory speed:
//! on an L40S writing with 16 users, 4.2 of a Qwen4-35B-A3B step's 22 ms. FP8 copies
//! (`--dense-fp8`) halve the bytes and round to 4 significant bits. These halve them too, but
//! keep 8 bits against the largest of each 64 values of a row: an eighth of FP8's squared error
//! on normally distributed weights. The activations stay 16 bits, as with the BF16 weights.
//!
//! A copy is I8 `[k, m]` with F32 scales `[m * k / 64]`, stored `[m / 32][k / 64][32]`
//! ([`scale_at`]): what tells it from an FP8 copy, whose scales are one a row. The matmul is
//! `src/cuda/dense_i8.cu`, for up to [`MAX_TOKENS`] tokens.

#[cfg(feature = "cuda")]
use std::ffi::c_void;

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

pub mod gemm;

/// Values a scale covers.
pub const BLOCK: usize = 64;

/// Rows whose scales lie together.
const TILE: usize = 32;

/// Most tokens the matmul takes.
pub const MAX_TOKENS: i64 = 16;

static DENSE_I8: ExternalOp = ExternalOp {
    name: "dense_i8",
    cpu: cpu_dense_i8,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_dense_i8),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Whether the matmuls' kernels run on compute capability `cc` (10 * major + minor): they are BF16
/// and int8 tensor core code, sm_80+.
pub fn runs_on(cc: i32) -> bool {
    cc >= 80
}

/// Why the copies cannot run on GPU `dev` (`name`, compute capability `cc`), if they cannot. The
/// load asks before it reads a weight: a step that reads a copy has no other matmul for it.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn refused(dev: usize, name: &str, cc: i32) -> Option<String> {
    (!runs_on(cc)).then(|| {
        format!(
            "--dense-int8 needs GPUs of compute capability 8.0 or newer, and GPU {dev} ({name}) \
             has {}.{}: start without it (the projections then run from their BF16 weights)",
            cc / 10,
            cc % 10
        )
    })
}

/// Whether a weight of `m` rows of `k` values can have a copy.
pub fn takes_shape(k: usize, m: usize) -> bool {
    k > BLOCK && k.is_multiple_of(BLOCK) && m > 0 && m.is_multiple_of(TILE)
}

/// Where the scale of block `b` of row `r` lies, for rows of `blocks` blocks.
pub fn scale_at(r: usize, b: usize, blocks: usize) -> usize {
    (r / TILE * blocks + b) * TILE + r % TILE
}

/// The scale of a block: its largest magnitude is code 127. 0 for a block of zeros.
pub fn block_scale(block: &[f32]) -> f32 {
    block.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0
}

/// `block`'s codes at scale `s` ([`block_scale`]): `w / s` rounded to nearest even.
pub fn quantize(block: &[f32], s: f32, out: &mut [u8]) {
    for (o, &v) in out.iter_mut().zip(block) {
        let q = if s > 0.0 {
            (v / s).round_ties_even().clamp(-127.0, 127.0)
        } else {
            0.0
        };
        *o = q as i8 as u8;
    }
}

/// Whether `w` and `scale` are such a copy.
pub fn is_copy(w: Tensor<'_>, scale: Tensor<'_>) -> bool {
    let [k, m, a, b] = w.ne();
    w.ty() == types::I8
        && scale.ty() == types::F32
        && [a, b] == [1, 1]
        && takes_shape(k as usize, m as usize)
        && scale.elements() as i64 == m * k / BLOCK as i64
}

/// `w @ x` as F32 `[m, n]` for a copy ([`is_copy`]) and an F32 `x` `[k, n]` of 1 to
/// [`MAX_TOKENS`] tokens.
pub fn mul_mat<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    scale: Tensor<'a>,
) -> Tensor<'a> {
    let n: i64 = x.ne()[1..].iter().product();
    assert!(
        is_copy(w, scale)
            && w.is_contiguous()
            && scale.is_contiguous()
            && x.ty() == types::F32
            && x.ne()[0] == w.ne()[0]
            && (n == x.ne()[1] || x.is_contiguous())
            && (1..=MAX_TOKENS).contains(&n),
        "dense_i8: w {:?} scale {:?} x {:?}",
        w.ne(),
        scale.ne(),
        x.ne()
    );
    let [_, n1, n2, n3] = x.ne();
    ctx.external(
        &DENSE_I8,
        types::F32,
        [w.ne()[1], n1, n2, n3],
        &[x, w, scale],
    )
}

/// Most copies [`mul_mats`] takes.
pub const MAX_PARTS: usize = 4;

/// Whether [`mul_mats`] takes the copies `ws` with an `x` of this shape.
pub fn takes_many(ws: &[(Tensor<'_>, Tensor<'_>)], x: Tensor<'_>) -> bool {
    let [k, n, n2, n3] = x.ne();
    (2..=MAX_PARTS).contains(&ws.len())
        && x.ty() == types::F32
        && [n2, n3] == [1, 1]
        && (1..=MAX_TOKENS).contains(&n)
        && ws.iter().all(|&(w, s)| {
            is_copy(w, s) && w.ne()[0] == k && w.is_contiguous() && s.is_contiguous()
        })
}

/// [`mul_mat`] of `x` with each of the copies `ws` in one launch ([`takes_many`]): the same
/// bits. The results lie one after another in one node, each contiguous.
pub fn mul_mats<'a>(
    ctx: &'a Context,
    ws: &[(Tensor<'a>, Tensor<'a>)],
    x: Tensor<'a>,
) -> Vec<Tensor<'a>> {
    assert!(takes_many(ws, x), "dense_i8: shapes");
    let n = x.ne()[1];
    let rows: i64 = ws.iter().map(|w| w.0.ne()[1]).sum();
    let mut src = vec![x];
    src.extend(ws.iter().flat_map(|&(w, s)| [w, s]));
    let node = ctx.external(&DENSE_I8, types::F32, [rows, n, 1, 1], &src);
    let mut at = 0;
    ws.iter()
        .map(|(w, _)| {
            let m = w.ne()[1];
            let v = ctx.view_2d(node, [m, n], m as usize * 4, at);
            at += (m * n) as usize * 4;
            v
        })
        .collect()
}

/// The copies of a node of [`mul_mat`] or [`mul_mats`]: codes, scales, and where in the output
/// the result starts (in values).
///
/// # Safety
/// `dst` is such a node; the tensors live as long as it.
unsafe fn parts(
    dst: &ffi::ggml_tensor,
) -> impl Iterator<Item = (&ffi::ggml_tensor, &ffi::ggml_tensor, usize)> {
    let n = dst.ne[1..].iter().product::<i64>() as usize;
    let mut at = 0;
    dst.src[1..]
        .chunks(2)
        .take_while(|s| s.len() == 2 && !s[0].is_null())
        .map(move |s| {
            // SAFETY: the caller's.
            let (w, sc) = unsafe { (&*s[0], &*s[1]) };
            at += w.ne[1] as usize * n;
            (w, sc, at - w.ne[1] as usize * n)
        })
}

unsafe fn cpu_dense_i8(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat` or `mul_mats`, host tensors; threads write disjoint rows'
    // outputs.
    unsafe {
        let x = &*dst.src[0];
        let k = x.ne[0] as usize;
        let n = dst.ne[1..].iter().product::<i64>() as usize;
        for (w, sc, at) in parts(dst) {
            let (m, out) = (w.ne[1] as usize, (dst.data as *mut f32).add(at));
            for r in (ith..m).step_by(nth) {
                let codes = std::slice::from_raw_parts((w.data as *const i8).add(r * k), k);
                let row: Vec<f32> = (codes.iter().enumerate())
                    .map(|(i, &c)| {
                        c as f32 * *(sc.data as *const f32).add(scale_at(r, i / BLOCK, k / BLOCK))
                    })
                    .collect();
                for t in 0..n {
                    let x = std::slice::from_raw_parts(
                        (x.data as *const u8).add(t * x.nb[1]) as *const f32,
                        k,
                    );
                    let v: f32 = row.iter().zip(x).map(|(w, x)| w * x).sum();
                    out.add(t * m + r).write(v);
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_dense_i8(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    /// `legion_dense_i8_part` of `src/cuda/dense_i8.cu`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Part {
        w: *const i8,
        scale: *const f32,
        dst: *mut f32,
        m: i64,
    }
    /// `legion_dense_i8` of `src/cuda/dense_i8.cu`.
    #[repr(C)]
    struct Params {
        part: [Part; MAX_PARTS],
        x: *const f32,
        x_ld: i64,
        k: i32,
        n: i32,
        parts: i32,
    }
    unsafe extern "C" {
        fn legion_dense_i8_launch(p: *const Params, stream: *mut c_void) -> std::ffi::c_int;
    }
    let none = Part {
        w: std::ptr::null(),
        scale: std::ptr::null(),
        dst: std::ptr::null_mut(),
        m: 0,
    };
    // SAFETY: a node made by `mul_mat` or `mul_mats`, device tensors of the stream's device.
    let e = unsafe {
        let x = &*dst.src[0];
        let mut p = Params {
            part: [none; MAX_PARTS],
            x: x.data as *const f32,
            x_ld: (x.nb[1] / 4) as i64,
            k: x.ne[0] as i32,
            n: dst.ne[1..].iter().product::<i64>() as i32,
            parts: 0,
        };
        for (w, sc, at) in parts(dst) {
            p.part[p.parts as usize] = Part {
                w: w.data as *const i8,
                scale: sc.data as *const f32,
                dst: (dst.data as *mut f32).add(at),
                m: w.ne[1],
            };
            p.parts += 1;
        }
        legion_dense_i8_launch(&p, stream)
    };
    match e {
        0 => Ok(()),
        e => Err(format!("dense_i8: CUDA error {e}")),
    }
}

#[cfg(test)]
mod tests;
