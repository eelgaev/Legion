//! A quantized output head on a V100 in steps of 64 rows or more, by parts of the vocabulary
//! (#1478).
//!
//! From [`MIN_COLS`] columns on, ggml-cuda multiplies a quantized matrix on a V100 (tensor cores
//! for F16, none for int8) through cuBLAS, over an F16 copy of the whole matrix it takes from its
//! memory pool in one piece. For an output head that is 1.5 to 2.6 GiB, which no load leaves
//! free, and ggml aborts the process when the pool cannot grow. A matmul of [`PART`] vocabulary
//! rows at a time copies only those (168 MiB for Gemma 4 31B's), and the pool uses the same
//! memory for every part. At 64 columns it costs about 1 ms (Gemma's head 16.6 -> 17.8 ms).
//!
//! cuBLAS picks its kernel by shape, and another kernel sums in another order. Random heads of
//! 1,024 to 6,656 values a row gave the whole matmul's bits at 64 columns, a full verify step
//! of 16 users with 3 drafts or of 4 with blocks of 16; from 96 on some differ in the last
//! ones. Slices of fewer than 64 columns would run MMQ instead, 1.5-3x as fast at 64, but its
//! int8 activations change nearly every logit.

use crate::ggml::{Context, Tensor};

#[cfg(test)]
mod tests;

/// ggml-cuda's `MMQ_DP4A_MAX_BATCH_SIZE`: with fewer columns a V100 runs MMQ, without a copy.
const MIN_COLS: i64 = 64;

/// Vocabulary rows of a part. Matrices of fewer than two parts stay whole: every layer's.
const PART: i64 = 16_384;

/// The parts of `m` vocabulary rows: each one's first row and its rows. The last one has the
/// remainder too, as cuBLAS takes another kernel for a thin one.
fn parts(m: i64) -> Vec<(i64, i64)> {
    let n = (m / PART).max(1);
    (0..n)
        .map(|i| (i * PART, if i + 1 == n { m - i * PART } else { PART }))
        .collect()
}

/// ggml's `w @ x`; a quantized `w` with parts on a V100 over [`MIN_COLS`] columns or more by them.
/// `hint` marks each matmul with the precisions its weight takes.
pub(super) fn mul_mat<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    hint: impl Fn(Tensor<'a>),
) -> Tensor<'a> {
    let takes = x.ne()[1] >= MIN_COLS
        && w.ne()[1] >= 2 * PART
        && [w.ne()[2], w.ne()[3], x.ne()[2], x.ne()[3]] == [1; 4]
        // SAFETY: a type query.
        && unsafe { crate::ggml::ffi::ggml_is_quantized(w.ty()) };
    if takes && on_volta(w) {
        by_parts(ctx, w, x, hint)
    } else {
        let res = ctx.mul_mat(w, x);
        hint(res);
        res
    }
}

/// Whether a V100 holds `w`. A meta device's tensors name no GPU: then the engine's.
fn on_volta(w: Tensor<'_>) -> bool {
    let engine = crate::model::dense_mv::compute_capability() == Some(70);
    crate::hw::per_device::pick(w.cuda_device(), engine, |cc| cc == Some((7, 0)))
}

/// The matmuls of the parts, joined two by two (each logit is copied once a level).
fn by_parts<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    hint: impl Fn(Tensor<'a>),
) -> Tensor<'a> {
    let ([k, m, ..], row) = (w.ne(), w.nb()[1]);
    let mut outs: Vec<_> = (parts(m).into_iter())
        .map(|(at, rows)| {
            let res = ctx.mul_mat(ctx.view_2d(w, [k, rows], row, at as usize * row), x);
            hint(res);
            res
        })
        .collect();
    while outs.len() > 1 {
        outs = (outs.chunks(2))
            .map(|p| match *p {
                [a, b] => ctx.concat(a, b, 0),
                _ => p[0],
            })
            .collect();
    }
    outs[0]
}
