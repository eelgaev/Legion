//! Compute buffers of new step graphs, with headroom where the graphs grow (#363).
//!
//! A long prompt's chunks each need a few more bytes than the one before: the step graph is
//! rebuilt for every new KV length, and its compute allocator (the oldest kept graph's) frees
//! and allocates its buffer again when the new graph needs more. On the GB10 that was 1,575 MiB
//! growing by ~0.04 MiB, every second 4,096-token chunk of Qwen3.8-Flash-Next: a `cudaFree` and
//! a `cudaMalloc` of ~70 ms with the GPU idle, ~2.6% of a long prompt's prefill. An integrated
//! GPU's prompt graphs get a little headroom ([`ComputeAllocator::headroom`]); the memory is
//! the host's and plentiful. Discrete GPUs keep their buffers exact (VRAM is the expert
//! cache's), except while the cache is lent ([`ComputeAllocator::padded`]). The headroom only
//! changes the buffer's size: the allocator plans each graph the same way.

use super::{GroupShape, LENT_SCRATCH};
use crate::ggml::pool_room::GROWTH_ROOM_MIN;
use crate::ggml::{BufferType, ComputeAllocator, DeviceKind};

/// Whether a new step graph's compute buffer gets headroom ([`ComputeAllocator::headroom`]):
/// a graph of prompt chunks or verify batches (not `decode`) on an integrated GPU.
pub(super) fn roomy(kind: DeviceKind, decode: bool) -> bool {
    !decode && kind == DeviceKind::IntegratedGpu
}

/// A new compute allocator for a step graph in `buft`: padded while the expert cache is `lent`
/// (as a staged pass, [`ComputeAllocator::pass`], under the bounded host tier: `pass`), with
/// headroom when `roomy`, with at least `floor` bytes when that is set
/// ([`super::Executor::set_prompt_floor`]), else exact.
pub(super) fn step_allocator(
    buft: BufferType,
    lent: bool,
    roomy: bool,
    pass: bool,
    floor: usize,
) -> ComputeAllocator {
    if lent && pass {
        ComputeAllocator::pass(buft)
    } else if lent {
        ComputeAllocator::padded(buft)
    } else if roomy {
        ComputeAllocator::headroom(buft)
    } else if floor > 0 {
        ComputeAllocator::at_least(buft, floor)
    } else {
        ComputeAllocator::new(buft)
    }
}

/// What a step graph leaves free beside its compute buffer while the expert cache is lent: what
/// ggml-cuda's pool grows by as it runs, from the most a graph before took (`ran`) to the most this
/// one takes (`pool`; [`crate::ggml::graph_pool_most`]), and never less than [`LENT_SCRATCH`]
/// (#1530: a step of 108,544 tokens of Qwen4-35B-A3B takes 0.9 GiB, its wide BF16 product's
/// activations converted from F32). Beside that growth stays what any step leaves free
/// ([`GROWTH_ROOM_MIN`]): a step cut to the growth alone ran with 1 MiB left. `after`: what the
/// MTP head allocates to take the step in while the step's buffer still stands (its 138 MiB
/// found those 64 MiB, and its passes ran in system memory).
pub(super) fn lent_free(pool: usize, ran: usize, after: usize) -> usize {
    (pool.saturating_sub(ran) + GROWTH_ROOM_MIN + after).max(LENT_SCRATCH)
}

/// Whether a step graph's buffer, just allocated while the expert cache is lent, must leave its
/// scratch free: when it `grew`. One that fits the buffer it was given allocated nothing, but a
/// `big` step (which can run again smaller) has to see to it there too: the padding of that buffer,
/// or the KV cache since, may have taken what its pool needs (#1533).
pub(super) fn leaves_scratch(grew: bool, big: bool) -> bool {
    grew || big
}

/// What the free memory a failed step buffer allocation reckons with may miss (each buffer's
/// allocation granule): within it, [`hopeless`] still lets the retries run.
const HOPELESS_SLACK: usize = 64 << 20;

/// Whether a step graph's compute buffer whose allocation failed asking `bytes` cannot fit
/// however many kept graphs are dropped (#37): `free` device bytes, `held` by the failed
/// attempt's allocator, `kept` by the stage's kept graphs, and `scratch` more the buffer must
/// leave free (`LENT_SCRATCH` while the cache is lent, when `bytes` does not count it yet).
/// Then each retry only allocates and frees again: a lent 32K-token prompt's 12.3 GiB buffer
/// that left less than the scratch took 0.23 s a try.
pub(super) fn hopeless(
    free: usize,
    held: usize,
    kept: usize,
    bytes: usize,
    scratch: usize,
) -> bool {
    free + held + kept + HOPELESS_SLACK < bytes + scratch
}

/// What a step graph does whose compute buffer still finds no room with nothing left to drop.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum NoRoom {
    /// Built again as this shape, which reads its host KV blocks in place.
    InPlace(Vec<GroupShape>),
    /// Its buffer goes to unified memory.
    Spill,
    /// The step fails.
    Fail,
}

/// The [`NoRoom`] of a step of `shape`. The copies of its host KV blocks ([`GroupShape::host_copy`],
/// #1531) go first, unless they already did (`in_place`) or the buffer is `spilled`: also for a
/// step that may not spill (`may_spill`), which without them may fit as it is.
pub(super) fn no_room(
    shape: &[GroupShape],
    in_place: bool,
    spilled: bool,
    may_spill: bool,
) -> NoRoom {
    if !in_place && !spilled && shape.iter().any(|g| g.host_copy > 0) {
        let mut plain = shape.to_vec();
        plain.iter_mut().for_each(|g| g.host_copy = 0);
        return NoRoom::InPlace(plain);
    }
    if may_spill {
        NoRoom::Spill
    } else {
        NoRoom::Fail
    }
}

#[cfg(test)]
mod tests;
