//! The kept step graphs' compute buffers within what the load left them (#430). With the
//! expert cache, the cache takes the VRAM the measured step buffers leave (two prompt steps
//! of a chunk, a full verify batch and a full decode batch, see `LmEngine::load`), and only a
//! fixed reserve stays free for ggml's pools, cuBLAS and CUDA graphs. Steps the scheduler
//! batches are bigger than one chunk, though: several sequences' prompts and a verify batch
//! fill up to `--max-batch-tokens`, and every kept mixed graph's buffer grows to the biggest
//! step it ran (an evicted graph's allocator is reused, buffer and all). Under many users the
//! kept buffers outgrew the budget, ate the reserve and the GPU ran out of memory. A stage
//! now drops its oldest kept mixed graphs once their buffers pass the budget.

use super::{Executor, KeptGraph, Stage};
use crate::model::core::GroupShape;

#[cfg(test)]
mod tests;

/// Which of the `mixed` buffers (oldest first) to drop so that they and `decode` bytes fit `budget`:
/// the oldest ones. The newest mixed graph stays when `keep_newest` (it was just built for
/// the step about to run), even alone over the budget. So does a graph in a buffer others share (0
/// bytes): dropping it frees nothing.
pub(super) fn evictions(
    mixed: &[usize],
    decode: usize,
    keep_newest: bool,
    budget: usize,
) -> Vec<usize> {
    let droppable = mixed.len() - usize::from(keep_newest && !mixed.is_empty());
    let mut total: usize = decode + mixed.iter().sum::<usize>();
    let mut drop = Vec::new();
    for (i, &bytes) in mixed[..droppable].iter().enumerate() {
        if total <= budget {
            break;
        }
        if bytes > 0 {
            total -= bytes;
            drop.push(i);
        }
    }
    drop
}

/// Bytes of the kept graphs' own compute buffers: what dropping each frees (none for one in a
/// buffer the stage's prompt graphs share, #836, which counts once beside them).
fn buffers<'a>(
    st: &'a Stage,
    list: &'a [(Vec<GroupShape>, KeptGraph)],
) -> impl Iterator<Item = usize> + 'a {
    list.iter().map(move |(_, k)| st.graph_bytes(k))
}

impl Executor {
    /// Per stage: the most its kept decode and mixed graphs' compute buffers take before the
    /// oldest mixed ones go (0: no limit, the default). Not while a long prompt borrows the
    /// expert cache (its VRAM is then the prompt's), nor on meta backends (one shared buffer
    /// per kind, sized by tensor parallelism's own fit).
    pub fn set_compute_budget(&mut self, per_stage: Vec<usize>) {
        self.compute_budget = per_stage;
    }

    /// The bytes stage `s`'s kept decode and mixed graphs hold in their compute buffers (a
    /// buffer several share once).
    pub fn kept_buffer_bytes(&self, s: usize) -> usize {
        self.stages[s].kept_bytes()
    }

    /// The bytes the MTP head's kept draft and take-in graphs hold in their compute buffers
    /// (each kind's shared buffer, grown to its biggest pass so far).
    pub fn mtp_buffer_bytes(&self) -> usize {
        self.mtp_decode.buffer_size()
            + self.mtp_mixed.buffer_size()
            + (self.par_mtp.iter())
                .map(super::par_mtp::ParMtpGraphs::buffer_size)
                .sum::<usize>()
    }

    /// After stage `s` built a graph (a mixed one when `mixed`): drops its oldest kept mixed
    /// graphs while the kept buffers pass the stage's budget ([`Self::set_compute_budget`]).
    pub(super) fn fit_compute_budget(&mut self, s: usize, mixed: bool) {
        let budget = self.compute_budget.get(s).copied().unwrap_or(0);
        if budget == 0 || self.cache_lent {
            return;
        }
        // And what the expert cache gave the steps since ([`StepsGrow`]).
        let grown =
            (self.steps_grow.as_ref()).map_or(0, |g| g.at(s, self.stages[s].kv.keys_upto(0)));
        let budget = budget + grown;
        let st = &mut self.stages[s];
        if st.backend.is_meta() {
            return;
        }
        let sizes: Vec<usize> = buffers(st, &st.mixed).collect();
        // The shared buffers in use stay whichever graphs go: with the decode graphs' part.
        let decode = buffers(st, &st.decode).sum::<usize>()
            + st.lanes_used_bytes()
            + st.verify_lanes.bytes();
        let drop = evictions(&sizes, decode, mixed, budget);
        if !drop.is_empty() {
            let freed: usize = drop.iter().map(|&i| sizes[i]).sum();
            for &i in drop.iter().rev() {
                st.mixed.remove(i);
            }
            tracing::debug!(
                stage = s,
                dropped = drop.len(),
                kept_mib = (decode + sizes.iter().sum::<usize>() - freed) >> 20,
                budget_mib = budget >> 20,
                "kept step graphs over the compute budget: oldest dropped"
            );
        }
    }
}
