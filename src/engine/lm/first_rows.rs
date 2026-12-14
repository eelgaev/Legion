//! A new prompt's first chunk: its table rows read from the request's arrival (#836).
//!
//! A model with a per-layer n-gram (or Engram) table read through a store reads a prompt
//! chunk's rows from the SSD. A chunk's next chunk is prefetched while it computes, but the
//! first chunk's rows were only read inside its own step, after the step's input preparation,
//! and the GPU waited for them at the table's first layer: on a DGX Spark (GB10) about 7 ms of
//! a 120-token prompt's TTFT and 70 to 110 ms of a 1,080-token one's when the rows come from a
//! slow disk. An idle engine now starts those reads as the request arrives, so they run while
//! it admits the prompt and prepares the step (and through the `--deterministic` gather
//! window). The rows are the same bytes, so outputs do not change.
//!
//! A busy engine starts them on arrival too (#1375), into the n-gram store's arrival
//! read-ahead (`LookupTable::prefetch_arrival`): the other sequences' steps meanwhile do not
//! wait for those reads, only the step that takes the prompt's first chunk does (where it
//! needs the rows, at the table's layer, when its fill leaves them to the compute), so the reads
//! run while the engine decodes or computes another prompt's steps instead of inside that
//! step's fill (130-190 ms of a new 2K-8K prompt on a DGX Spark with its table over NFS, the
//! GPU idle for it).

use super::Worker;

/// How many of a `prompt`-token prompt's first tokens to read ahead: its first step's chunk
/// at most (`chunk` tokens per step, `budget` tokens per step in all).
pub(super) fn ahead_len(prompt: usize, chunk: usize, budget: usize) -> usize {
    prompt.min(chunk.max(1)).min(budget.max(1))
}

impl Worker {
    /// Starts reading the table rows of `prompt`'s first chunk (a hint; nothing without a
    /// table read through a store). Called by an idle engine on a request's arrival.
    pub(super) fn prefetch_first(&self, prompt: &[u32]) {
        let first = self.first_chunk(prompt);
        if first.is_empty() {
            return;
        }
        self.exec.model().prefetch_ngram(&[], first);
        self.exec.model().prefetch_engram(&[], first);
    }

    /// [`Self::prefetch_first`] for a request reaching a busy engine: the n-gram rows of its
    /// first chunk into the store's arrival read-ahead, which the steps before the prompt's own
    /// do not wait for. (An Engram table's rows are left to the prompt's step.)
    pub(super) fn prefetch_first_busy(&self, prompt: &[u32]) {
        let first = self.first_chunk(prompt);
        if first.is_empty() {
            return;
        }
        self.exec.model().prefetch_ngram_arrival(first);
    }

    /// `prompt`'s first step's chunk: one grid cell under the big steps' default (#1375); its
    /// fill waits for these reads.
    fn first_chunk<'p>(&self, prompt: &'p [u32]) -> &'p [u32] {
        let chunk = super::grid::first_take(self.prefill_chunk, self.prompt_first_cell, false);
        &prompt[..ahead_len(prompt.len(), chunk, self.max_batch_tokens)]
    }
}

#[cfg(test)]
mod tests;
