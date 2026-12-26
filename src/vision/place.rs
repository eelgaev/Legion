//! Where a GPU image encode's scratch goes when VRAM is short (#1487).
//!
//! The load keeps room for the largest image's scratch, but nothing holds it: step buffers and
//! ggml-cuda's pool grow into it under load, and a picture then failed with an out-of-memory
//! error. The encoder does not take that memory back: under `--tp` ggml ends the process when a
//! step's buffer finds none. Instead the part that does not fit goes to pinned host memory, which
//! the same kernels read and write over the link: slower, the same bits. The attention's scores
//! and probabilities (at most 128 MiB for an image of usual size) carry most of the traffic, so
//! they stay in VRAM when only they fit.

use crate::ggml::pool_room::GROWTH_ROOM_MIN;

#[cfg(test)]
mod tests;

/// Where an encode's scratch is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// All of it in VRAM.
    Vram,
    /// The attention's scores and probabilities in VRAM, the rest in pinned host memory.
    Scores,
    /// All of it in pinned host memory.
    Host,
}

impl Place {
    /// The first place to try for a scratch of `total` bytes, `scores` of them the attention's
    /// scores and probabilities, on a GPU with `free` bytes free (`None`: not known, or the
    /// host's own memory; VRAM is tried). What goes to VRAM leaves the language model's steps the
    /// room a step buffer leaves them ([`GROWTH_ROOM_MIN`]).
    pub fn first(total: usize, scores: usize, free: Option<usize>) -> Self {
        let fits = |bytes: usize| free.is_none_or(|f| f >= bytes.saturating_add(GROWTH_ROOM_MIN));
        if fits(total) {
            Self::Vram
        } else if fits(scores) {
            Self::Scores
        } else {
            Self::Host
        }
    }

    /// The place to try after an allocation for this one found no VRAM.
    pub fn next(self) -> Option<Self> {
        match self {
            Self::Vram => Some(Self::Scores),
            Self::Scores => Some(Self::Host),
            Self::Host => None,
        }
    }

    /// VRAM it takes of a scratch of `total` bytes, `scores` of them the attention's.
    pub fn vram_bytes(self, total: usize, scores: usize) -> usize {
        match self {
            Self::Vram => total,
            Self::Scores => scores,
            Self::Host => 0,
        }
    }
}
