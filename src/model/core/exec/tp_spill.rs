//! Where a tensor-parallel step's compute buffer goes when it does not fit in VRAM (#1488): a
//! buffer of its own, VRAM as far as it is free and the rest pinned host memory, for that step
//! only. On one GPU or a layer split a step has that already (`residency::cuda::spill_type`);
//! a meta device's buffers are one per kind, shared by the kept graphs, and a step that did
//! not fit failed its requests. The step needs no more than an image deep in a chat with
//! nothing left of the chats' history in VRAM to give up. Slower, the same rows.

use super::{Stage, step_tokens};
use crate::ggml::pool_room::{goes_back, growth_room};
use crate::ggml::{BufferType, Device};
use crate::model::core::GroupShape;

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
