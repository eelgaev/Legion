//! Finished chats leave VRAM for the running ones (#1550): a tensor-parallel TurboQuant cache
//! with a host tier, whose attention reads a chat's blocks wherever they are. Over the link that
//! halves the speed of a long chat, so when a running chat takes blocks and VRAM has none free,
//! the finished chats' move to the tier, the least recently used first, and back before their
//! chat goes on. Where nothing can move, or a copy fails, blocks are read where they are.

use std::collections::HashMap;
use std::time::Instant;

use super::{BlockId, KV_BLOCK, Warm, Worker};

/// Blocks moved at least, where there are as many: not every chat's step moves a few.
const KV_MOVE_LEAST: usize = if cfg!(test) { 2 } else { 2048 / KV_BLOCK };

impl Worker {
    /// The blocks in VRAM that only finished chats hold, the least recently used chat's first.
    fn idle_blocks(&self) -> Vec<BlockId> {
        let fast = self.pool.fast_blocks();
        let mut warm: Vec<&Warm> = self.warm.iter().collect();
        warm.sort_unstable_by_key(|w| w.stamp);
        let warm = (warm.iter())
            .flat_map(|w| w.table.blocks().iter().copied())
            .filter(|&b| b.0 < fast && self.pool.ref_count(b) == 1);
        (self.radix.iter())
            .flat_map(|r| r.held_below(&self.pool, fast))
            .chain(warm)
            .collect()
    }

    /// Before a running chat takes `need` blocks: moves finished chats out of VRAM until as many
    /// are free there, as far as the tier has room.
    pub(super) fn kv_to_host(&mut self, need: usize) {
        let free = self.pool.free_fast_blocks() as usize;
        if !self.kv_moves || need <= free {
            return;
        }
        let mut from = self.idle_blocks();
        from.truncate((need - free).max(KV_MOVE_LEAST));
        self.kv_move(from, self.pool.slow_free(), None);
    }

    /// Before `prompt` is placed: the blocks of the chat it goes on from come back to VRAM.
    pub(super) fn kv_to_vram(&mut self, prompt: &[u32]) {
        if !self.kv_moves || self.pool.slow_in_use() == 0 {
            return;
        }
        // Locked, or taken out: making room does not move or drop it.
        let locked = self.radix.as_mut().map(|r| r.match_prefix(prompt));
        let mut warm = match self.warm_on {
            true => self.warm_match(prompt),
            false => None,
        }
        .map(|(i, m, _)| (self.warm.swap_remove(i), m.div_ceil(KV_BLOCK)));
        let fast = self.pool.fast_blocks();
        let blocks = match (&warm, &locked) {
            (Some((w, n)), _) => &w.table.blocks()[..(*n).min(w.table.blocks().len())],
            (None, Some(m)) => &m.blocks[..],
            (None, None) => &[],
        };
        // One that a running chat reads too stays.
        let mut far: Vec<BlockId> = (blocks.iter().copied())
            .filter(|&b| b.0 >= fast && self.pool.ref_count(b) == 1)
            .collect();
        // In rounds: with little free in the tier, what comes back makes the room there for the
        // next chats to leave VRAM.
        while !far.is_empty() {
            let least = KV_MOVE_LEAST.min(far.len());
            if (self.pool.free_fast_blocks() as usize) < far.len() && !self.idle_blocks().is_empty()
            {
                // A full cache: the longest unused chat goes, as it would without moves.
                while self.pool.slow_free().len() < least && self.kv_evict_tail_holder(fast) {}
                self.kv_to_host(far.len());
            }
            let free = self.pool.fast_free();
            // Not block by block: the rest is read where it is.
            if free.len() < least {
                break;
            }
            let rest = far.split_off(free.len().min(far.len()));
            if !self.kv_move(far, free, warm.as_mut().map(|w| &mut w.0)) {
                break;
            }
            far = rest;
        }
        self.warm.extend(warm.map(|w| w.0));
        if let (Some(radix), Some(m)) = (&mut self.radix, &locked) {
            radix.unlock(m);
        }
    }

    /// Copies the finished chats' blocks `from` to the free blocks `to`, as many as both are, and
    /// gives them to their holders, `own` among them. False: none moved.
    fn kv_move(&mut self, mut from: Vec<BlockId>, to: Vec<u32>, own: Option<&mut Warm>) -> bool {
        from.truncate(to.len());
        if from.is_empty() {
            return false;
        }
        let t = Instant::now();
        // Neighbours are one copy.
        from.sort_unstable_by_key(|b| b.0);
        let pairs: Vec<(u32, u32)> = from.iter().zip(to).map(|(a, b)| (a.0, b)).collect();
        let copied = self.exec.copy_kv_blocks(&pairs);
        #[cfg(test)]
        let copied = self
            .faults
            .kv_copy(copied, pairs.len(), self.pool.fast_blocks() > pairs[0].1);
        if !matches!(copied, Ok(true)) {
            self.kv_moves = false;
            tracing::warn!(
                error = copied.err().map(tracing::field::display),
                "cached chats no longer move between VRAM and system memory: each is read where \
                 it is"
            );
            return false;
        }
        let map: HashMap<BlockId, BlockId> = (pairs.iter())
            .map(|&(a, b)| (BlockId(a), BlockId(b)))
            .collect();
        if let Some(radix) = &mut self.radix {
            radix.rename(&map);
        }
        for w in self.warm.iter_mut().chain(own) {
            w.table.rename(&map);
        }
        let back = pairs[0].1 < self.pool.fast_blocks();
        for (a, b) in map {
            let taken = match back {
                true => self.pool.take_fast(b),
                false => self.pool.take_slow(b),
            };
            debug_assert!(taken, "a free block");
            self.pool.decref(a);
        }
        tracing::debug!(
            ms = t.elapsed().as_secs_f64() * 1e3,
            tokens = pairs.len() * KV_BLOCK,
            back,
            "KV cache: a finished chat moved between VRAM and system memory"
        );
        true
    }
}

#[cfg(test)]
mod tests;
