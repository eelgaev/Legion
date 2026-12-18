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
/// took (`taken`), each `chunk_blocks` blocks. A tensor with one chunk fewer serves a slot's
/// last chunk from the host tier.
pub fn lent_blocks(taken: &[usize], chunk_blocks: usize) -> usize {
    taken.iter().copied().max().unwrap_or(0) * chunk_blocks
}
