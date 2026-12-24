//! The layers of one rank under tensor parallelism over a GPU pair (`--tp 2`, #1439), loaded
//! from its share of the model ([`crate::tp_net::shard::nemochonk`]).
//!
//! A layer makes one exchange. The routed experts' router reads the streams before the layer's
//! mixer, so their part (this rank's rows of every expert, summed over the choices, at the
//! latent width) is ready beside the mixer's part (this rank's heads through its columns of the
//! output projection), and [`Model::nemochonk_sum_pair`] sums both in one message of `n_embd +
//! latent` values a token. The sum comes before the routed experts' RMS norm, which needs all of
//! it.
//!
//! The FFNs both ranks hold whole (the shared expert with the latent projection back up, the
//! dense MLPs at both ends) are per token: a step of at least [`SPLIT_TOKENS`] tokens runs half
//! of its tokens on each rank and gathers them ([`Model::nemochonk_by_tokens`], a second
//! exchange, the bits of the unsplit kernels), a smaller one runs all of them on both, which
//! costs less than the exchange it saves.

#[cfg(test)]
mod tests;

use crate::ggml::{Context, Tensor};
use crate::model::core::{Model, ModelError};

/// Tokens from which an FFN both ranks hold whole is shared out by tokens.
pub const SPLIT_TOKENS: i64 = 4;

/// The tokens `(first, count)` of a step of `n` that rank `rank` of two runs.
pub(super) fn tokens_of(n: i64, rank: usize) -> (i64, i64) {
    let first = n - n / 2;
    if rank == 0 {
        (0, first)
    } else {
        (first, n - first)
    }
}

impl Model {
    /// `a` (`[wa, n]`) and `b` (`[wb, n]`) summed over the ranks in one message.
    pub(super) fn nemochonk_sum_pair<'a>(
        &self,
        ctx: &'a Context,
        a: Tensor<'a>,
        b: Tensor<'a>,
    ) -> (Tensor<'a>, Tensor<'a>) {
        let (sa, sb) = (a.ne(), b.ne());
        let (la, lb) = (sa[0] * sa[1], sb[0] * sb[1]);
        // One after the other, so that each half of the sum is contiguous.
        let flat = |t: Tensor<'a>, l: i64| {
            ctx.reshape_1d(if t.is_contiguous() { t } else { ctx.cont(t) }, l)
        };
        let sum = self.tp_sum(ctx, ctx.concat(flat(a, la), flat(b, lb), 0));
        let part = |l: i64, at: i64, s: [i64; 4]| {
            ctx.view_2d(sum, [s[0], l / s[0]], s[0] as usize * 4, at as usize * 4)
        };
        (part(la, 0, sa), part(lb, la, sb))
    }

    /// `f` of the `n` columns of `xs`, a function of each column alone whose weights every rank
    /// holds: `f(xs)` itself without tensor parallelism or in a small step, else half of the
    /// columns on each rank, gathered (a sum in which the other rank's columns are 0).
    pub(super) fn nemochonk_by_tokens<'a>(
        &'a self,
        ctx: &'a Context,
        n: i64,
        xs: &[Tensor<'a>],
        f: impl Fn(&[Tensor<'a>]) -> Result<Tensor<'a>, ModelError>,
    ) -> Result<Tensor<'a>, ModelError> {
        let rank = match self.tp_rank() {
            Some(r) if n >= SPLIT_TOKENS => r,
            _ => return f(xs),
        };
        let (at, len) = tokens_of(n, rank);
        let mine: Vec<Tensor<'a>> = (xs.iter())
            .map(|x| ctx.view_2d(*x, [x.ne()[0], len], x.nb()[1], at as usize * x.nb()[1]))
            .collect();
        let y = f(&mine)?;
        let y = ctx.pad_ext(y, [0, at as i32, 0, 0], [0, (n - at - len) as i32, 0, 0]);
        Ok(self.tp_sum(ctx, y))
    }
}
