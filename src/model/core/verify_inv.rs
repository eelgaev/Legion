//! Batch-invariant rows for wide verify steps (#1394).
//!
//! A verify step of more than [`crate::model::dense_mv::MAX_TOKENS`] tokens for one sequence
//! (`--spec-k 16` and up) puts some small matmuls on ggml-cuda's cuBLAS path, and there a
//! token's result depends on where it sits in the step: a DeltaNet layer's alpha and beta (BF16
//! `[2048, 32]` on Qwen4-35B-A3B) and the MoE router's logits differ in their last bits for the
//! same input row at row 3 and at row 8 of a 17-token step. Two runs that cut the same tokens
//! into steps at other places (with and without `--spec-draft-vocab-list`, which only changes
//! which drafts are accepted) then drift apart, though every row is computed from the same
//! inputs.
//!
//! While such a step's graph is built ([`step`]), those matmuls take kernels that sum each
//! output in one fixed order whatever the step: BF16 weights of any size the wide chain
//! (`dense_mv::mul_mat_wide_chain`, one chain over K per output), F32 routers with a BF16 copy
//! Legion's router kernel (`legion_router`), and every other plain matmul ggml would hand to
//! cuBLAS (the hyper-connection mixers' F32 and BF16 matrices, built with `Context::mul_mat`)
//! [`mul_mat`]: the wide chain, or 16-column matmuls over the zero-padded columns, the step
//! size whose kernels give each row the same bits anywhere in it. Steps of up to 16 tokens per
//! sequence (every default `--spec-k`) are not touched, so their bits stay as they are.
//! `legion serve --no-verify-invariant` turns it off.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

use super::GroupShape;
use crate::ggml::Tensor;

#[cfg(test)]
mod tests;

/// Whether graphs built from now on make wide verify steps' rows batch-invariant
/// ([`set_verify_invariant`]).
static ON: AtomicBool = AtomicBool::new(true);

thread_local! {
    /// The graph this thread builds is a wide verify step's ([`step`]).
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// Sets whether graphs built from now on give wide verify steps (more than 16 tokens for a
/// sequence) batch-invariant rows (`legion serve --no-verify-invariant` turns it off).
pub fn set_verify_invariant(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Whether a step of `shape` takes the batch-invariant kernels: switched on and a verify group
/// of more than [`crate::model::dense_mv::MAX_TOKENS`] tokens per sequence.
pub(crate) fn takes(shape: &[GroupShape]) -> bool {
    ON.load(Ordering::Relaxed)
        && shape
            .iter()
            .any(|g| g.verify && g.n_tok as i64 > crate::model::dense_mv::MAX_TOKENS)
}

/// Whether the graph being built on this thread is a wide verify step's ([`step`]).
pub(crate) fn active() -> bool {
    ACTIVE.with(|a| a.get())
}

/// Marks the graph of `shape` this thread builds until the guard drops ([`takes`]).
pub(crate) fn step(shape: &[GroupShape]) -> Guard {
    let prev = ACTIVE.with(|a| a.replace(takes(shape)));
    Guard { prev }
}

/// Puts back the previous state ([`step`]).
pub(crate) struct Guard {
    prev: bool,
}

impl Drop for Guard {
    fn drop(&mut self) {
        ACTIVE.with(|a| a.set(self.prev));
    }
}

/// Columns a chunk of [`mul_mat`] takes: the widest step whose matmuls give every row the same
/// bits wherever it sits ([`crate::model::dense_mv::MAX_TOKENS`]).
const CHUNK: i64 = crate::model::dense_mv::MAX_TOKENS;

/// `w @ x` for [`crate::ggml::Context::mul_mat`] in a wide verify step's graph ([`active`]),
/// where ggml-cuda would run it on cuBLAS: a 2D F32, F16 or BF16 `w` on a GPU over 2D `x` of
/// [`CHUNK`] + 1 to [`crate::model::dense_mv::WIDE_CHAIN_MAX_TOKENS`] columns. A BF16 `w` the
/// wide chain fits runs there; any other runs as matmuls of [`CHUNK`] columns each over `x`
/// padded with zero columns, the last ones dropped. `None`: ggml's `mul_mat` as it is.
pub(crate) fn mul_mat<'a>(
    ctx: &'a crate::ggml::Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
) -> Option<Tensor<'a>> {
    use crate::ggml::types;
    use crate::model::dense_mv;
    if !active() {
        return None;
    }
    let [k, m, w2, w3] = w.ne();
    let [_, n, x2, x3] = x.ne();
    let plain = matches!(w.ty(), types::F32 | types::F16 | types::BF16);
    if !plain
        || [w2, w3, x2, x3] != [1, 1, 1, 1]
        || !(CHUNK + 1..=dense_mv::WIDE_CHAIN_MAX_TOKENS).contains(&n)
        || x.ty() != types::F32
        || w.is_host()
        || w.is_meta()
        || k <= 0
    {
        return None;
    }
    if w.ty() == types::BF16 && dense_mv::fits_wide_chain(w, x) && dense_mv::device_supported() {
        return Some(dense_mv::mul_mat_wide_chain(ctx, w, x));
    }
    let chunks = (n + CHUNK - 1) / CHUNK;
    let x = if x.is_contiguous() { x } else { ctx.cont(x) };
    let xp = ctx.pad(x, [0, (chunks * CHUNK - n) as i32, 0, 0]);
    let row = xp.nb()[1];
    let mut out: Option<Tensor<'a>> = None;
    for c in 0..chunks {
        let part = ctx.view_2d(xp, [k, CHUNK], row, c as usize * CHUNK as usize * row);
        let r = ctx.mul_mat(w, part);
        out = Some(match out {
            Some(o) => ctx.concat(o, r, 1),
            None => r,
        });
    }
    let out = out.expect("at least one chunk");
    Some(ctx.cont(ctx.view_2d(out, [m, n], out.nb()[1], 0)))
}
