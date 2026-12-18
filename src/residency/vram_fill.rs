//! Every GPU's VRAM for the KV cache, after the steps ran (#1401).
//!
//! Under tensor parallelism with sequence slots that share VRAM (#1159), the load used to keep
//! fixed margins free past the steps' buffers it estimated (512 MiB and more past them, and
//! 512 MiB of safety on top): on Gemma 4 31B over two V100s ~2.1 GiB per GPU stayed free at
//! load and ~350-550 MiB at peak. Now the load runs the biggest steps once on fake inputs, so
//! everything they take is allocated for real (their compute buffers, ggml-cuda's pool,
//! cuBLAS's workspaces, the meta backend's per-device extras), reads each GPU's free memory and
//! gives the slots' shared VRAM all of it but `--keep-vram-free`, the buffers that did not run
//! (the MTP head's, the vision tower's) and [`FRAG_RESERVE`].
//!
//! A step that still needs more later does not abort: the shared chunks go back to the GPU
//! ([`plan_reclaim`]; free ones first, then slots' chunks moved to the host tier) and are taken
//! again once the GPU has room ([`plan_fill`] bounded by what was lent). Only where KV blocks
//! live changes, never what a step reads.
//!
//! Pure; the CUDA side is `cuda::tp_tier`.

#[cfg(test)]
mod tests;

/// VRAM each GPU keeps free past `--keep-vram-free` and the buffers not run at load: what the
/// driver reports free but does not hand out whole (granules, its own bookkeeping), and the
/// small scratch of passes not run at load (the MTP head's ggml-cuda pool).
pub const FRAG_RESERVE: usize = 64 << 20;

/// One GPU's fill: CUDA device, free bytes before, bytes lent to the slots, free bytes after.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuFill {
    pub device: usize,
    pub free_before: usize,
    pub added: usize,
    pub free_after: usize,
}

/// Chunks each tensor takes from `room` bytes: one per tensor a round, in order, each of
/// `chunk[i]` bytes and at most `most[i]` for tensor `i`, until none fits any more. The
/// tensors' VRAM stays alike (they differ by at most one chunk where room or `most` cut a
/// round short).
pub fn plan_fill(room: usize, chunk: &[usize], most: &[usize]) -> Vec<usize> {
    let n = chunk.len().min(most.len());
    let mut take = vec![0usize; n];
    let mut left = room;
    loop {
        let mut any = false;
        for i in 0..n {
            if take[i] < most[i] && chunk[i] > 0 && chunk[i] <= left {
                take[i] += 1;
                left -= chunk[i];
                any = true;
            }
        }
        if !any {
            return take;
        }
    }
}

/// Chunks each tensor gives back to free at least `need` bytes: one per tensor a round, in
/// order, the last rounds' first (mirror of [`plan_fill`]), at most `have[i]` of tensor `i`.
/// Frees less only when every chunk is given.
pub fn plan_reclaim(need: usize, chunk: &[usize], have: &[usize]) -> Vec<usize> {
    let n = chunk.len().min(have.len());
    let mut give = vec![0usize; n];
    let mut freed = 0usize;
    while freed < need {
        let mut any = false;
        for i in (0..n).rev() {
            if freed >= need {
                break;
            }
            if give[i] < have[i] && chunk[i] > 0 {
                give[i] += 1;
                freed += chunk[i];
                any = true;
            }
        }
        if !any {
            break;
        }
    }
    give
}

/// [`plan_reclaim`] of at least `need` bytes from a GPU's free chunks first (`pooled[i]` of
/// tensor `i`, given back as they are), then, for what they lack, from the chunks slots hold
/// (`held[i]`, moved to the host tier first): chunks per tensor from the pools and from the
/// slots.
pub fn plan_reclaim_pooled_first(
    need: usize,
    chunk: &[usize],
    pooled: &[usize],
    held: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let free = plan_reclaim(need, chunk, pooled);
    let got: usize = free.iter().zip(chunk).map(|(n, c)| n * c).sum();
    (free, plan_reclaim(need.saturating_sub(got), chunk, held))
}

/// What a GPU keeps free when the fill sizes the shared VRAM: `--keep-vram-free` (`reserve`),
/// the buffers not allocated by the run at load (`unrun`) and [`FRAG_RESERVE`].
pub fn keep(reserve: usize, unrun: usize) -> usize {
    reserve.saturating_add(unrun).saturating_add(FRAG_RESERVE)
}

/// Bytes a GPU with `free` bytes free hands the fill, keeping `keep` ([`keep`]).
pub fn room(free: usize, keep: usize) -> usize {
    free.saturating_sub(keep)
}

/// The least a give-back frees on a GPU: a long prompt's compute buffers grow a few MiB with
/// every step past the load's measure, and a give-back per step (a device synchronization and
/// rows copied each time) cost a 128K-token prompt ~6% on two V100s.
pub const RECLAIM_MIN: usize = 256 << 20;

/// What a GPU keeps free when the slots take back shared VRAM they gave back (a refill, at
/// idle): the fill's `keep`, plus the steps' room the load measured (`room`: what the fake
/// steps' dropped graphs freed, free `idle` bytes then) less what the steps hold now, and at
/// least one give-back's worth ([`RECLAIM_MIN`]). `free` is the GPU's free bytes now,
/// `given_back` the shared VRAM given back and not taken back yet.
///
/// The steps hold `idle + given_back - free` past the load's idle state. Until they hold their
/// measured room, the rest of it stays free; once they hold more, the room of the give-back
/// they needed stays free anyway: their next buffers and the CUDA graphs ggml instantiates
/// for new shapes (which no give-back can serve: a failed instantiation is caught, but runs
/// that step slower) take it. A refill to `keep` alone left 9-16 MiB free on two V100s after
/// four 61K prompts, and the next chat's CUDA graph could not be instantiated.
pub fn refill_keep(keep: usize, room: usize, idle: usize, free: usize, given_back: usize) -> usize {
    let held = idle.saturating_add(given_back).saturating_sub(free);
    keep.saturating_add(room.saturating_sub(held).max(RECLAIM_MIN))
}

/// The shared VRAM chunks the scheduler counts (#1159) that the host tier holds instead, or
/// will (#1401): per slot, its lent chunks on the host now (a give-back moved them there, or
/// the pool was short when they were backed), and the lent chunks no slot holds yet that the
/// pools cannot serve (`short`). Kept per slot so that a plan moving a slot's shared VRAM to
/// the host (whose host-held chunks are then counted as its host blocks) owes those no more.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Unlent {
    /// Per slot: its lent chunks on the host, the most of one tensor.
    pub held: Vec<usize>,
    /// The lent chunks a tensor's pool lacks (`lend - vram`), the most of one tensor.
    pub short: usize,
}

impl Unlent {
    /// What the host tier serves now: `max(held on the host, short)` (the pools hold the rest
    /// of the VRAM chunks).
    pub fn total(&self) -> usize {
        self.held.iter().sum::<usize>().max(self.short)
    }

    /// Each count times `n` (chunks to blocks).
    pub fn scaled(mut self, n: usize) -> Self {
        self.held.iter_mut().for_each(|h| *h *= n);
        self.short *= n;
        self
    }

    /// Takes in another tensor's: the most of either, per slot.
    pub fn merge(&mut self, other: &Unlent) {
        if self.held.len() < other.held.len() {
            self.held.resize(other.held.len(), 0);
        }
        for (h, &o) in self.held.iter_mut().zip(&other.held) {
            *h = (*h).max(o);
        }
        self.short = self.short.max(other.short);
    }
}

/// Of one cache tensor's `lend` shared VRAM chunks the scheduler counts (#1159), those the host
/// tier holds instead, or will ([`Unlent`]): the tensor has `vram` VRAM chunks (pool and
/// slots), and per slot the chunks the scheduler lent it (at most those it holds) and those of
/// them in VRAM.
pub fn unlent_chunks(lend: usize, vram: usize, slots: &[(usize, usize)]) -> Unlent {
    Unlent {
        held: (slots.iter())
            .map(|&(lent, in_vram)| lent.saturating_sub(in_vram))
            .collect(),
        short: lend.saturating_sub(vram),
    }
}

/// The CUDA devices a ggml buffer type's or device's name names, ascending: `CUDA1` -> `[1]`,
/// `Meta(CUDA2,CUDA3)` -> `[2, 3]` (not `CUDA_Host`). A give-back for a buffer stays on the GPUs
/// it is allocated on (under `--tp-replicas`, its own replica's).
pub fn cuda_indices(name: &str) -> Vec<usize> {
    let mut out: Vec<usize> = (name.split("CUDA").skip(1))
        .filter_map(|rest| {
            let end = rest
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(rest.len());
            rest[..end].parse().ok()
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// What the shared VRAM's chunks count as in the scheduler's blocks: the most chunks any tensor
/// took (`taken`), each `chunk_blocks` blocks. A tensor with fewer serves the rest from the
/// host tier, which counts them against its budget ([`unlent_chunks`]).
pub fn lent_blocks(taken: &[usize], chunk_blocks: usize) -> usize {
    taken.iter().copied().max().unwrap_or(0) * chunk_blocks
}
