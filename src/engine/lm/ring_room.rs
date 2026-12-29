//! Where a rank saves its sliding-window rings for prefix caching, and how many copies its
//! memory holds (#1490). On a GPU that shares the host's memory (a GB10) the copies come out of
//! the memory everything else uses, after the KV pool took its share: they get what is free at
//! the end of the load past a reserve, down to none. Fewer copies than sequences only means less
//! reuse ([`crate::engine::ring_checkpoints`]): without its copy a warm sequence resumes where
//! its ring still holds the window, else its prompt is read again.

use crate::ggml::BufferType;
use crate::residency::lookup_table::MemInfo;

#[cfg(test)]
mod tests;

pub(super) struct RingRoom {
    /// Per stage, where its rings are saved ([`super::ring_save_bufts`]).
    pub bufts: Vec<BufferType>,
    /// On a GPU that shares the host's memory: what the copies leave free. `None` elsewhere:
    /// as many copies as asked for.
    pub reserve: Option<u64>,
}

impl RingRoom {
    /// Of `slots` copies of `bytes` each, those to make now.
    pub fn fit(&self, slots: usize, bytes: usize) -> usize {
        match self.reserve {
            Some(reserve) => copies_beside(slots, bytes, MemInfo::read().available, reserve),
            None => slots,
        }
    }
}

/// Of `slots` copies of `bytes` each, those that fit in `free` bytes beside `reserve`.
pub(super) fn copies_beside(slots: usize, bytes: usize, free: u64, reserve: u64) -> usize {
    let fit = free.saturating_sub(reserve) / bytes.max(1) as u64;
    slots.min(usize::try_from(fit).unwrap_or(usize::MAX))
}
