//! Steps whose per-token work is shared out by tokens between the tensor-parallel ranks (Megatron's
//! sequence parallelism): over machines with `--tp-seq-par` ([`crate::tp_net::seq_par`], #751), on
//! a GPU pair with `--tp-prefill tokens` ([`super::pair::sum`], #1465). Between the sums every rank
//! would otherwise do the same work on every token (Qwen4's hyper-connection mixers, the sparse
//! attention's scores). A layer gathers its input from the ranks' shares ([`Shares::all_gather`])
//! and leaves each rank the sum of its own share ([`Shares::reduce_scatter`]).

#[cfg(test)]
mod tests;

use super::Model;
use super::pair::sum::{self, PairSum};
use crate::ggml::{Context, Tensor};
use crate::tp_net::seq_par;

/// The fewest tokens of a step a GPU pair shares out: smaller ones (decoding, drafts, a prompt's
/// short last step) do the work on both GPUs, as without `--tp-prefill tokens`.
/// (Tests run small steps.)
pub const PAIR_MIN_TOKENS: usize = if cfg!(test) { 12 } else { 256 };

/// A step's ranks, each with a share of its tokens.
#[derive(Clone, Copy)]
pub(crate) struct Shares<'m> {
    pub rank: usize,
    pub ranks: usize,
    via: Via<'m>,
}

#[derive(Clone, Copy)]
enum Via<'m> {
    /// The communicator over machines.
    Net(i32),
    Pair(&'m PairSum),
}

/// How many nodes of a pair's graphs gathered columns ([`Shares::all_gather`]) and picks
/// ([`Shares::all_gather_i32`]), for tests of what was shared out.
#[cfg(test)]
pub(crate) static GATHERS: [std::sync::atomic::AtomicUsize; 2] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 2];

#[cfg(test)]
fn count(what: usize) {
    GATHERS[what].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

impl<'m> Shares<'m> {
    /// The communicator over machines; `None` on a GPU pair.
    pub fn net(&self) -> Option<i32> {
        match self.via {
            Via::Net(c) => Some(c),
            Via::Pair(_) => None,
        }
    }

    /// Rank 0's columns of `cols` with the cut `cut` ([`seq_par::share_cut`]).
    fn first(&self, cols: usize, cut: usize) -> usize {
        seq_par::share_cut(cols, 0, self.ranks, cut).1
    }

    /// The sum over the ranks of `x` (F32 `[row, cols]`), this rank's [`seq_par::share`] of the
    /// columns only.
    pub fn reduce_scatter<'a>(&self, ctx: &'a Context, x: Tensor<'a>) -> Tensor<'a> {
        match self.via {
            Via::Net(c) => seq_par::reduce_scatter(ctx, c, x),
            Via::Pair(p) => {
                let cut = self.first(x.ne()[1] as usize, 0);
                sum::reduce_scatter(ctx, p, self.rank, x, cut)
            }
        }
    }

    /// Every rank's share of the columns, from this one's `x` (F32 `[row, share]`).
    pub fn all_gather<'a>(&self, ctx: &'a Context, x: Tensor<'a>, cols: i64) -> Tensor<'a> {
        match self.via {
            Via::Net(c) => seq_par::all_gather(ctx, c, x, cols),
            Via::Pair(p) => {
                #[cfg(test)]
                count(0);
                sum::all_gather(ctx, p, self.rank, x, cols, self.first(cols as usize, 0))
            }
        }
    }

    /// [`Self::all_gather`] as BF16 where the columns travel so ([`seq_par::all_gather_bf16`]);
    /// `None` otherwise: a pair's always travel in F32.
    pub fn all_gather_bf16<'a>(
        &self,
        ctx: &'a Context,
        x: Tensor<'a>,
        cols: i64,
    ) -> Option<Tensor<'a>> {
        seq_par::all_gather_bf16(ctx, self.net()?, x, cols)
    }

    /// [`Self::all_gather`] of I32 columns, exactly, of the shares [`seq_par::share_cut`] makes of
    /// `cut`.
    pub fn all_gather_i32<'a>(
        &self,
        ctx: &'a Context,
        x: Tensor<'a>,
        cols: i64,
        cut: usize,
    ) -> Tensor<'a> {
        match self.via {
            Via::Net(c) => seq_par::all_gather_i32(ctx, c, x, cols, cut),
            Via::Pair(p) => {
                #[cfg(test)]
                count(1);
                sum::all_gather(ctx, p, self.rank, x, cols, self.first(cols as usize, cut))
            }
        }
    }
}

impl Model {
    /// Steps of at least `min_tokens` tokens share out their per-token work by tokens between the
    /// GPUs of a pair ([`Self::set_tp_pair`]) from now on; 0 (the default): none do. Both ranks
    /// must set the same. Only architectures that ask for [`Self::shares`] have such work.
    pub fn set_pair_shares(&mut self, min_tokens: usize) {
        self.pair_shares = min_tokens;
    }

    /// The ranks' shares in layer `il` when a step of `n` tokens is shared out by tokens; the same
    /// answer on every rank, as it depends on `il` and `n` alone.
    pub(crate) fn shares(&self, il: usize, n: i64) -> Option<Shares<'_>> {
        if let Some((sum, rank)) = self.pair_sum_at(il) {
            let min = self.pair_shares.max(2) as i64;
            return (self.pair_shares > 0 && n >= min).then_some(Shares {
                rank,
                ranks: 2,
                via: Via::Pair(sum),
            });
        }
        let (c, rank, ranks) = self.tp_seq_par(n)?;
        Some(Shares {
            rank,
            ranks,
            via: Via::Net(c),
        })
    }

    /// [`Self::tp_sum_layer`] of layer `il`, or with `s` the sum of this rank's share of `x`'s
    /// columns only.
    pub(crate) fn tp_sum_shares<'a>(
        &self,
        ctx: &'a Context,
        il: usize,
        x: Tensor<'a>,
        s: Option<Shares<'_>>,
    ) -> Tensor<'a> {
        match s {
            Some(s) => s.reduce_scatter(ctx, x),
            None => self.tp_sum_layer(ctx, il, x),
        }
    }
}
