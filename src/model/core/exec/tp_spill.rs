//! Where a tensor-parallel step's compute buffer goes when it does not fit in VRAM (#1488): a
//! buffer of its own, VRAM as far as it is free and the rest pinned host memory, for that step
//! only. On one GPU or a layer split a step has that already (`residency::cuda::spill_type`);
//! a meta device's buffers are one per kind, shared by the kept graphs, and a step that did
//! not fit failed its requests. The step needs no more than an image deep in a chat with
//! nothing left of the chats' history in VRAM to give up. Slower, the same rows.
//!
//! Any other step comes here too when something else took the GPUs' memory (#1523): the slots'
//! shared VRAM that no chat holds goes to it first ([`spare`]), then it spills, and the engine
//! has the chats give up theirs before the next one ([`super::Executor::take_gpu_short`]).

use super::{Stage, step_tokens, tier_unlend};
use crate::engine::lm::LAZY_CHUNK_BLOCKS;
use crate::ggml::pool_room::{BACK_TO_VRAM_ROOM, goes_back, growth_room};
use crate::ggml::{Backend, BufferType, Device};
use crate::model::core::{GroupShape, ModelError};

#[cfg(test)]
mod tests;

/// See [`super::Executor::set_tp_spill`].
#[derive(Clone)]
pub struct TpSpill {
    /// The meta buffer type whose parts spill into host memory.
    pub buft: BufferType,
    /// The GPUs under the meta device.
    pub gpus: Vec<Device>,
    /// Steps of more tokens than this are checked before they take VRAM: steps that run an
    /// image whole. The fit counted every other step.
    pub above: usize,
    /// Every such step spills (`LEGION_DEBUG_SPILL_STEPS`).
    pub always: bool,
    /// When a kept step in such a buffer was last checked for a way back ([`Self::back`]).
    pub looked: Option<std::time::Instant>,
}

/// How often a kept step in a spilled buffer asks for the GPUs' free memory.
const LOOK_EVERY: std::time::Duration = std::time::Duration::from_millis(250);

impl TpSpill {
    /// Whether a step of `shape`, of more than [`Self::above`] tokens, that needs `need` bytes
    /// per GPU, where its kind's shared buffer holds `held`, goes to a buffer of its own that
    /// may spill.
    pub(super) fn takes(&self, shape: &[GroupShape], need: usize, held: usize) -> bool {
        let free = self.gpus.iter().map(|d| d.memory().0).min();
        self.always || !fits(need, held, free.unwrap_or(usize::MAX), step_tokens(shape))
    }

    /// Whether the kept step of `shape` in a spilled buffer of `bytes` is built in VRAM again:
    /// every GPU has room for it now ([`goes_back`]; what the buffer itself holds of the VRAM
    /// is not counted). Asked every [`LOOK_EVERY`] at most.
    pub(super) fn back(&mut self, shape: &[GroupShape], bytes: usize) -> bool {
        let now = std::time::Instant::now();
        if self.always || !due(self.looked, now) {
            return false;
        }
        self.looked = Some(now);
        let free = self.gpus.iter().map(|d| d.memory().0).min().unwrap_or(0);
        let back = goes_back(free, bytes, step_tokens(shape));
        if back {
            tracing::info!(
                mib = bytes >> 20,
                free_mib = free >> 20,
                "a spilled step compute buffer goes back to VRAM"
            );
        }
        back
    }
}

/// Whether a shared buffer of `held` bytes grown to `need` fits a GPU with `free` bytes free
/// and leaves ggml-cuda's pool its room for a step of `tokens` tokens: the pool ends the
/// process when it finds none. A buffer that does not grow asks for that room only.
pub(super) fn fits(need: usize, held: usize, free: usize, tokens: usize) -> bool {
    free.saturating_add(held) >= need.max(held).saturating_add(growth_room(tokens))
}

/// Free bytes per GPU at which a step's buffer of `need` bytes that spilled is built in VRAM
/// again ([`goes_back`]).
pub(super) fn wanted(need: usize, tokens: usize) -> usize {
    need.saturating_add(growth_room(tokens).max(BACK_TO_VRAM_ROOM))
}

/// The chunks of `chunk` bytes the slots give up for a buffer of `need` bytes for `tokens`
/// tokens where `free` bytes are free: none where that was not what it failed for.
pub(super) fn chunks_short(need: usize, tokens: usize, free: usize, chunk: usize) -> usize {
    if chunk == 0 {
        return 0;
    }
    let want = need.saturating_add(growth_room(tokens));
    want.saturating_sub(free).div_ceil(chunk)
}

/// After a step's shared buffer of `step.0` bytes per GPU, for `step.1` tokens, found no memory:
/// gives the GPUs what is short of it from the slots' shared VRAM that no slot holds, `lend`
/// blocks shared, `chunk` bytes per GPU a chunk of them. The blocks given.
pub(super) fn spare(
    backend: &Backend,
    lend: &mut usize,
    chunk: usize,
    (need, tokens): (usize, usize),
) -> usize {
    let free = backend.free_per_gpu().into_iter().min().unwrap_or(0);
    let chunks = chunks_short(need, tokens, free, chunk);
    if chunks == 0 {
        return 0;
    }
    let gone = tier_unlend(chunks) * LAZY_CHUNK_BLOCKS;
    *lend = lend.saturating_sub(gone);
    if gone > 0 {
        tracing::info!(
            tokens,
            need_mib = need >> 20,
            free_mib = free >> 20,
            given_blocks = gone,
            "out of VRAM for a step's compute buffer: the chats' shared GPU memory that none of \
             them holds goes to it"
        );
    }
    gone
}

/// The error of a step whose buffer of `need` bytes per GPU fits neither the GPUs nor host
/// memory: its requests fail, the server goes on.
pub(super) fn no_room(backend: &Backend, need: usize, tokens: usize) -> ModelError {
    let free = backend.free_per_gpu().into_iter().min().unwrap_or(0);
    ModelError::StepOutOfMemory {
        device: backend.name(),
        tokens,
        need_mib: need.div_ceil(1 << 20),
        free_mib: free >> 20,
    }
}

/// Whether a check last made at `last` is made again at `now`.
fn due(last: Option<std::time::Instant>, now: std::time::Instant) -> bool {
    last.is_none_or(|t| now.duration_since(t) >= LOOK_EVERY)
}

impl Stage {
    /// Bytes of the kept graphs' buffers of their own beside the shared ones: the spilled
    /// steps', VRAM and host memory together.
    pub(super) fn own_beside_shared(&self) -> usize {
        if self.shared.iter().all(Option::is_none) {
            return 0;
        }
        (self.decode.iter().chain(&self.mixed))
            .filter(|(_, g)| g.allocator_type().is_some())
            .map(|(_, g)| g.allocator_size())
            .sum()
    }

    /// The bytes and the step's tokens of every kept graph whose buffer is of type `spill`.
    pub(super) fn spilled_all(&self, spill: BufferType) -> impl Iterator<Item = (usize, usize)> {
        (self.decode.iter().chain(&self.mixed))
            .filter(move |(_, g)| g.allocator_type() == Some(spill))
            .map(|(x, g)| (g.allocator_size(), step_tokens(x)))
    }

    /// The bytes of the kept graph for `shape` where its buffer is of type `spill`.
    pub(super) fn spilled_bytes(&self, spill: BufferType, shape: &[GroupShape]) -> Option<usize> {
        let g = self.kept(shape)?;
        (g.allocator_type() == Some(spill)).then(|| g.allocator_size())
    }

    /// Drops the kept graphs whose buffer is of type `spill`, but one for `shape`: their VRAM
    /// is the next step's.
    pub(super) fn drop_spilled(&mut self, spill: BufferType, shape: &[GroupShape]) {
        for list in [&mut self.mixed, &mut self.decode] {
            list.retain(|(x, g)| x == shape || g.allocator_type() != Some(spill));
        }
    }
}
