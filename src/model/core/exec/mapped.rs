//! Which KV blocks have memory on every GPU a step runs on (#1528), and where the buffers are.
//!
//! A KV host tier gets its memory piece by piece ([`KvPool::back_host`]). With tensor parallelism
//! each rank counts its pieces from its own share of blocks in VRAM, and those shares differ: the
//! ranks' pieces end at different blocks. Rank 0 alone hands out the blocks, so what counts is
//! the least any rank has.

use super::{Executor, Group, KV_BLOCK, KvPool, ModelError};

#[cfg(test)]
mod tests;

/// This rank, and what rank 0 knows of the others' KV pools.
#[derive(Debug, Default)]
pub(super) struct Ranks {
    /// This executor's rank (0 without tensor parallelism).
    rank: usize,
    /// The fewest blocks with memory on any other rank, as they last answered
    /// ([`Executor::tp_kv_back`]). `None`: no other ranks, or none asked yet.
    pub(super) backed: Option<usize>,
}

impl Executor {
    /// This executor's rank, for its log lines.
    pub fn set_rank(&mut self, rank: usize) {
        self.kv_ranks.rank = rank;
    }

    /// Blocks from the first on that have memory in every pool ([`KvPool::backed_blocks`]), on
    /// every rank: the scheduler hands out none past them.
    pub fn kv_backed_blocks(&self) -> usize {
        let here = (self.stages.iter().map(|s| &s.kv).chain(&self.mtp_kv))
            .map(KvPool::backed_blocks)
            .min()
            .unwrap_or(0);
        self.kv_ranks.backed.map_or(here, |b| b.min(here))
    }

    /// The blocks that have memory once the first `blocks` do, here ([`KvPool::backed_upto`]).
    pub fn kv_backed_upto(&self, blocks: usize) -> usize {
        (self.stages.iter().map(|s| &s.kv).chain(&self.mtp_kv))
            .map(|kv| kv.backed_upto(blocks))
            .max()
            .unwrap_or(blocks)
    }

    /// Rank 0, once it leads or has made its pools anew: every rank gives memory to the blocks
    /// that have it here, and says how many it has. Nothing without other ranks.
    pub fn level_kv(&mut self) -> Result<(), String> {
        if self.tp.is_none() {
            return Ok(());
        }
        self.kv_ranks.backed = None;
        self.back_kv_host(self.kv_backed_blocks())
    }

    /// Before a step or draft pass is sent to any rank: every block of its sequences has memory on
    /// all of them. One that has none would be a GPU fault, which ends the process. Compares the
    /// block numbers only while a host tier has yet to grow.
    pub(super) fn blocks_mapped(&self, groups: &[Group<'_>]) -> Result<(), ModelError> {
        let backed = self.kv_backed_blocks();
        if backed >= self.kv_blocks() {
            return Ok(());
        }
        let blocks = groups.iter().flat_map(|g| &g.seqs).map(|s| s.blocks);
        match first_past(blocks, backed) {
            None => Ok(()),
            Some(b) => Err(self.not_mapped(b, backed, "the step was not run")),
        }
    }

    /// [`Self::blocks_mapped`] for a copy of KV blocks ([`Executor::copy_kv_blocks`]), which runs
    /// outside the steps: a chat moved to system memory is written to blocks past those in VRAM.
    pub(super) fn copies_mapped(&self, pairs: &[(u32, u32)]) -> Result<(), ModelError> {
        let backed = self.kv_backed_blocks();
        let blocks = pairs.iter().map(|&(from, to)| from.max(to));
        match blocks.max().filter(|&b| b as usize >= backed) {
            None => Ok(()),
            Some(b) => Err(self.not_mapped(b, backed, "nothing was copied")),
        }
    }

    fn not_mapped(&self, b: u32, backed: usize, so: &str) -> ModelError {
        ModelError::Node(format!(
            "KV block {b} has no memory on every GPU yet (the first {backed} of {} have): {so}",
            self.kv_blocks()
        ))
    }

    /// Logs where this rank's buffers are (debug level), so that the address of a GPU fault can be
    /// matched to one.
    pub fn log_addresses(&self, when: &str) {
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        for (si, s) in self.stages.iter().enumerate() {
            let mut all = s.kv.addresses();
            if si + 1 == self.stages.len() {
                all.extend(self.mtp_kv.iter().flat_map(KvPool::addresses));
            }
            for (_, k) in s.decode.iter().chain(&s.mixed).chain(&s.piped) {
                all.extend(k.buffers().into_iter().map(|(a, b)| ("compute", a, b)));
            }
            let device = s.backend.device().name();
            if let Some(x) = self.model.experts() {
                all.extend(x.addresses(s.layers.clone()));
            }
            tracing::debug!(
                rank = self.kv_ranks.rank,
                device,
                when,
                kv_tokens = self.kv_backed_blocks() * KV_BLOCK,
                "GPU addresses: {}",
                listed(all)
            );
        }
    }
}

/// The first block of `seqs` at or past `backed`.
fn first_past<'a>(seqs: impl Iterator<Item = &'a [u32]>, backed: usize) -> Option<u32> {
    let backed = u32::try_from(backed).unwrap_or(u32::MAX);
    for blocks in seqs {
        // The largest first: a loop without an early exit is a few hundred ns for 4,096 blocks.
        if blocks.iter().copied().max().is_some_and(|b| b >= backed) {
            return blocks.iter().copied().find(|&b| b >= backed);
        }
    }
    None
}

/// Address ranges `(what, start, end)` as text, by address; those of one kind that touch or
/// overlap as one.
fn listed(mut all: Vec<(&'static str, usize, usize)>) -> String {
    all.retain(|r| r.1 < r.2);
    all.sort_unstable_by_key(|r| (r.1, r.2));
    let mut out: Vec<(&str, usize, usize)> = Vec::new();
    for (what, a, b) in all {
        match out.last_mut() {
            Some(l) if l.0 == what && a <= l.2 => l.2 = l.2.max(b),
            _ => out.push((what, a, b)),
        }
    }
    let one = |(what, a, b): &(&str, usize, usize)| format!("{what} {a:#x}-{b:#x}");
    out.iter().map(one).collect::<Vec<_>>().join(", ")
}
