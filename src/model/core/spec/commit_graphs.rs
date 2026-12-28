//! A stage's kept commit graphs and the one compute buffer those of KDA-kind layers share
//! (#1481).
//!
//! A commit graph is kept per set of runs, and with many sequences nearly every step has a set of
//! its own, so all [`COMMIT_KEPT_KDA`](super::COMMIT_KEPT_KDA) places fill within seconds. Each
//! graph had a compute buffer of its own, which nothing counted when the expert cache was sized:
//! small for GLM's four sequences, but a NemoChonk replay of 16 sequences computes its convs and
//! delta-rule inputs over up to 64 tokens.
//!
//! The graphs run one at a time on their stage's stream and nothing reads their intermediates
//! afterwards, so they overlap in one buffer. [`SpecPool::reserve_commits`](super::SpecPool::reserve_commits)
//! makes it at load, big enough for the largest run, before the KV pool and the expert cache are
//! sized by the memory that is left. Should a graph need more after all, the buffer grows, and
//! where the GPU has no memory for that it goes to unified memory (VRAM first, then host memory): a
//! commit comes after its step's tokens went out, so a step whose commit fails cannot run again.

use super::super::exec::backend_spill_type;
use super::Runs;
use crate::ggml::{
    Backend, BufferType, ComputeAllocator, Context, GgmlError, Graph, KeptGraph, SharedAllocator,
};
use std::sync::{Arc, Mutex, PoisonError};

#[cfg(test)]
mod tests;

/// Commit graphs kept per set of runs (`(slot, slots, keep)`), most recent last: a decode
/// batch commits the same few shapes over and over, so their graphs are built once.
#[derive(Default)]
pub struct CommitGraphs {
    pub(super) graphs: Vec<(Runs, KeptGraph)>,
    /// The buffer the graphs of [`Self::alloc_shared`] are in.
    shared: Option<SharedAllocator>,
}

impl CommitGraphs {
    /// Drops the graphs. The shared buffer stays: what is sized after it counts on it.
    pub fn clear(&mut self) {
        self.graphs.clear();
    }

    /// Bytes of the shared buffer.
    pub fn shared_bytes(&self) -> usize {
        self.shared.as_ref().map_or(0, |a| {
            a.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .buffer_size()
        })
    }

    /// Replaces the shared buffer (and drops the graphs) by one of `bytes` bytes on `buft`.
    pub(super) fn reserve(&mut self, buft: BufferType, bytes: usize) -> Result<(), GgmlError> {
        self.graphs.clear();
        self.shared = None;
        let a = ComputeAllocator::reserved(buft, bytes)?.with_fresh_plans(true);
        self.shared = Some(Arc::new(Mutex::new(a)));
        Ok(())
    }

    /// Allocates `graph`, built in `ctx`, from the shared buffer. One it does not fit in is
    /// replaced first, on `backend`'s memory or else in unified memory, once the commits running in
    /// it are done.
    pub(super) fn alloc_shared(
        &mut self,
        ctx: &Context,
        graph: &Graph<'_>,
        backend: &mut Backend,
    ) -> Result<(), GgmlError> {
        let buft = backend.buffer_type();
        let need = crate::ggml::graph_buffer_size(buft, graph);
        if self.shared.is_none() || self.shared_bytes() < need {
            backend.synchronize();
            match (self.reserve(buft, need), backend_spill_type(backend)) {
                (Err(GgmlError::Alloc { .. }), Some(spill)) => {
                    tracing::warn!(
                        device = %backend.name(),
                        need_mib = need.div_ceil(1 << 20),
                        "out of VRAM for a speculative commit's compute buffer: allocating it in \
                         unified memory (VRAM, then host memory)"
                    );
                    self.reserve(spill, need)?;
                }
                (r, _) => r?,
            }
            tracing::debug!(device = %backend.name(), bytes = need, "commit buffer grew");
        }
        let a = self.shared.clone().expect("made above");
        if ctx.alloc_graph_shared(graph, &a)? {
            // It moved: the graphs kept so far point into the old one.
            self.graphs.clear();
        }
        Ok(())
    }
}
