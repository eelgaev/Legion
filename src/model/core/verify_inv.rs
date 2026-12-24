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

/// Marks (or unmarks) the graph this thread builds until the guard drops, whatever its shape
/// (tests of the kernels [`step`] picks).
#[cfg(test)]
pub(crate) fn mark(on: bool) -> Guard {
    let prev = ACTIVE.with(|a| a.replace(on));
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

/// How [`mul_mat`] runs a matmul of `n` columns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Route {
    /// ggml's `mul_mat` as it is (at most [`CHUNK`] columns, or not a plain F32/F16/BF16 one).
    Ggml,
    /// Wide chains in the one fixed order ([`crate::model::dense_mv::chain_order`]) over pieces
    /// of these column counts, in order: each [`CHUNK`] + 1 to
    /// [`crate::model::dense_mv::WIDE_CHAIN_MAX_TOKENS`], as even as they go.
    Chain(Vec<i64>),
    /// This many matmuls of [`CHUNK`] columns over the columns padded with zeros.
    Chunks(i64),
}

/// [`Route`] for `n` columns: `plain` a 2D F32/F16/BF16 matmul [`mul_mat`] may take, `chain` a
/// BF16 one whose pieces the wide chain fits ([`crate::model::dense_mv::fits_wide_chain_cols`]).
/// Every width over [`CHUNK`] takes it, however many sequences make the step (#1394: three at
/// `--spec-k 16` are 51 columns).
pub(crate) fn route(plain: bool, chain: bool, n: i64) -> Route {
    if !plain || n <= CHUNK {
        return Route::Ggml;
    }
    if chain {
        let max = crate::model::dense_mv::WIDE_CHAIN_MAX_TOKENS;
        let pieces = (n + max - 1) / max;
        let (base, extra) = (n / pieces, n % pieces);
        return Route::Chain((0..pieces).map(|i| base + i64::from(i < extra)).collect());
    }
    Route::Chunks((n + CHUNK - 1) / CHUNK)
}

/// `w @ x` for [`crate::ggml::Context::mul_mat`] in a wide verify step's graph ([`active`]),
/// where ggml-cuda would run it on cuBLAS: a 2D F32, F16 or BF16 `w` on a GPU over 2D F32 `x`
/// of more than [`CHUNK`] columns, as [`route`] says. `None`: ggml's `mul_mat` as it is.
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
    let [k, _, w2, w3] = w.ne();
    let [_, n, x2, x3] = x.ne();
    let plain = matches!(w.ty(), types::F32 | types::F16 | types::BF16)
        && [w2, w3, x2, x3] == [1, 1, 1, 1]
        && x.ty() == types::F32
        && !w.is_host()
        && !w.is_meta()
        && k > 0;
    let chain = plain
        && w.ty() == types::BF16
        && dense_mv::fits_wide_chain_cols(w, x)
        && dense_mv::device_supported();
    match route(plain, chain, n) {
        Route::Ggml => None,
        Route::Chain(pieces) => Some(chain_pieces(ctx, w, x, &pieces)),
        Route::Chunks(chunks) => Some(chunked(ctx, w, x, chunks)),
    }
}

/// [`Route::Chain`]: a wide chain over each piece of `x`'s columns, in order, the results
/// side by side (F32 `[m, n]`).
pub(crate) fn chain_pieces<'a>(
    ctx: &'a crate::ggml::Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    pieces: &[i64],
) -> Tensor<'a> {
    let (k, nb1) = (x.ne()[0], x.nb()[1]);
    let mut out: Option<Tensor<'a>> = None;
    let mut col = 0;
    for &p in pieces {
        let part = ctx.view_2d(x, [k, p], nb1, col as usize * nb1);
        let r = crate::model::dense_mv::mul_mat_wide_chain(ctx, w, part);
        out = Some(match out {
            Some(o) => ctx.concat(o, r, 1),
            None => r,
        });
        col += p;
    }
    out.expect("at least one piece")
}

/// [`Route::Chunks`]: `chunks` matmuls of [`CHUNK`] columns of `x` padded with zero columns,
/// the padding's results dropped (F32 `[m, n]`, contiguous).
pub(crate) fn chunked<'a>(
    ctx: &'a crate::ggml::Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    chunks: i64,
) -> Tensor<'a> {
    let [k, n, _, _] = x.ne();
    let m = w.ne()[1];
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
    ctx.cont(ctx.view_2d(out, [m, n], out.nb()[1], 0))
}
