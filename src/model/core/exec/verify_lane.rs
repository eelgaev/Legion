//! One compute buffer for a stage's kept verify graphs (#1467, `legion serve
//! --verify-shared-buffer`).
//!
//! A kept verify graph ([`super::verify_kept`]) had a compute buffer of its own, though only one of
//! them runs at a time. With DFlash and 16 users on two L40S the buffers filled their budget (572 MiB)
//! with fewer graphs than the users' depths and context lengths need, so graphs were dropped and built
//! again all the time (29 in a short run) and the GPUs waited. The prompt graphs already share two
//! buffers ([`super::ready_buffers`]) and the MTP head's one ([`super::mtp_graphs`]).
//!
//! Here the graphs overlap in one buffer, one for a lone sequence and one for several: a lone chat's
//! small graphs then outlive a busy phase, whose bigger graphs make their buffer grow. A verify graph's
//! inputs are filled before every run, and nothing reads its results once the next step is built, as
//! before when a new graph took over the oldest one's buffer. Each is planned afresh
//! ([`ComputeAllocator::with_fresh_plans`]), so it is laid out as in a new buffer of its own: the same
//! kernels, the same bits.
//!
//! A buffer that must grow frees the old one: its graphs go, and the new one gets some room
//! ([`room`]). Never while a graph runs: the graph built ahead of its first step
//! ([`super::verify_ahead`]) is left to that step then.
//!
//! One stage on one GPU, not while the expert cache is lent (its drops and spares count on buffers of
//! their own), not for a measurement.

use std::sync::{Arc, Mutex, PoisonError};

use super::{GroupShape, Kept, drop_lane};
use crate::ggml::{BufferType, ComputeAllocator, Context, GgmlError, Graph, SharedAllocator};

#[cfg(test)]
mod tests;

/// A stage's shared verify buffers: a lone sequence's, several sequences'.
#[derive(Default)]
pub(super) struct VerifyLanes([Option<SharedAllocator>; 2]);

/// The buffer (and share of the kept verify graphs) of `shape`: 0 for one sequence, 1 for several.
pub(super) fn class(shape: &[GroupShape]) -> usize {
    usize::from(shape.iter().map(|g| g.n_seqs).sum::<usize>() != 1)
}

/// The size a new buffer gets for a graph that needs `need` bytes: a quarter more, in whole 16 MiB, so
/// that the batch sizes and depths to come do not each make it grow.
pub(super) fn room(need: usize) -> usize {
    (need + need / 4).next_multiple_of(16 << 20)
}

fn size(a: &SharedAllocator) -> usize {
    a.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .buffer_size()
}

impl VerifyLanes {
    /// Whether kept graph `g` is in one of the buffers.
    pub(super) fn holds(&self, g: &crate::ggml::KeptGraph) -> bool {
        self.0.iter().flatten().any(|a| g.shares(a))
    }

    /// Bytes of the buffers.
    pub(super) fn bytes(&self) -> usize {
        self.0.iter().flatten().map(size).sum()
    }

    /// Lets the buffers go (freed once no graph is in them).
    pub(super) fn clear(&mut self) {
        self.0 = [None, None];
    }

    /// Drops buffer `class` and the graphs of `kept` in it.
    pub(super) fn drop_class(&mut self, class: usize, kept: &mut Vec<Kept>) {
        if let Some(a) = self.0[class].take() {
            drop_lane(kept, &a);
        }
    }

    /// Allocates `graph`, built in `ctx`, from buffer `class` on `buft`. One it does not fit in is
    /// replaced by a bigger one, and its graphs of `kept` dropped, where `may_grow`; else false, and
    /// `graph` is not allocated.
    pub(super) fn alloc(
        &mut self,
        ctx: &Context,
        graph: &Graph<'_>,
        buft: BufferType,
        class: usize,
        kept: &mut Vec<Kept>,
        may_grow: bool,
    ) -> Result<bool, GgmlError> {
        let need = crate::ggml::graph_buffer_size(buft, graph);
        if self.0[class].as_ref().is_none_or(|a| size(a) < need) {
            if !may_grow {
                return Ok(false);
            }
            // First, so that the new buffer finds the old one's memory.
            self.drop_class(class, kept);
            let a = ComputeAllocator::at_least(buft, room(need)).with_fresh_plans(true);
            self.0[class] = Some(Arc::new(Mutex::new(a)));
        }
        let a = self.0[class].clone().expect("made above");
        if ctx.alloc_graph_shared(graph, &a)? {
            drop_lane(kept, &a);
        }
        Ok(true)
    }
}
