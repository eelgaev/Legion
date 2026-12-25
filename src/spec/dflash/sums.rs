//! What the shares of a split DFlash drafter ([`super::TpShare`]) sum through: the communicator
//! of tensor parallelism over machines, or the all-reduce of a pair of GPUs in this process
//! (`--tp 2`, one rank per GPU, #1437).

use std::sync::Arc;

use crate::ggml::{Context, Tensor};
use crate::model::core::pair::sum::{self, PairSum};
use crate::tp_net;

/// The target's own all-reduce, which the drafter's passes use between its steps.
#[derive(Clone)]
pub enum DraftSums {
    /// A communicator over machines ([`tp_net::register`]).
    Net(i32),
    /// The GPUs of a pair, one rank each.
    Pair(Arc<PairSum>),
}

impl std::fmt::Debug for DraftSums {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Net(c) => write!(f, "Net({c})"),
            Self::Pair(_) => f.write_str("Pair"),
        }
    }
}

impl DraftSums {
    /// `x` of rank `rank` summed over the ranks: the same bits on each.
    pub(crate) fn all_reduce<'a>(
        &self,
        ctx: &'a Context,
        rank: usize,
        x: Tensor<'a>,
    ) -> Tensor<'a> {
        match self {
            Self::Net(c) => tp_net::all_reduce(ctx, *c, x),
            Self::Pair(s) => sum::all_reduce(ctx, s, rank, x),
        }
    }

    /// [`Self::all_reduce`] of a layer's activations, which may cross as BF16
    /// ([`sum::set_half`]).
    pub(crate) fn all_reduce_layer<'a>(
        &self,
        ctx: &'a Context,
        rank: usize,
        x: Tensor<'a>,
    ) -> Tensor<'a> {
        match self {
            Self::Net(_) => self.all_reduce(ctx, rank, x),
            Self::Pair(s) => sum::all_reduce_layer(ctx, s, rank, x),
        }
    }

    /// The all-reduces rank `rank` has run so far.
    pub(crate) fn all_reduces(&self, rank: usize) -> Option<u32> {
        match self {
            Self::Net(c) => Some(tp_net::comm(*c)?.all_reduces()),
            Self::Pair(s) => Some(s.all_reduces(rank) as u32),
        }
    }

    /// Why no further sum can run, if one failed.
    pub(crate) fn error(&self) -> Option<String> {
        match self {
            Self::Net(c) => tp_net::comm(*c)?.error(),
            Self::Pair(s) => s.error(),
        }
    }

    /// Fails the ranks' sums for good, so that the others' waits end now.
    pub(crate) fn abort(&self, e: String) {
        match self {
            Self::Net(c) => {
                if let Some(c) = tp_net::comm(*c) {
                    c.abort(e);
                }
            }
            Self::Pair(s) => s.abort(e),
        }
    }
}
