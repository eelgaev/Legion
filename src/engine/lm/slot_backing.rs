//! Lazily backed sequence slots (#1131): when the host cannot hold every slot's host tier
//! (`--max-seqs` sequences of the whole `--ctx-size` each), each slot's host blocks are backed
//! as its sequence grows ([`crate::model::core::Executor::back_kv_slot`]), in whole chunks, up
//! to what the host holds; idle slots give theirs back when another slot needs the room. The
//! pool's cap ([`crate::kv::BlockPool::set_slotted_cap`], [`super::lazy_slot_cap`]) keeps the
//! running and warm sequences' blocks within it, so the idle slots always cover a shortfall.
//!
//! Where the slots do not all fit in VRAM, they share it (#1159): `lend` VRAM blocks, in whole
//! chunks, go to the slots' first blocks as they grow; a slot short of them takes the warm
//! slots' (the least recently finished first), whose blocks move to the host tier. Only where
//! the blocks live changes.

use super::LAZY_CHUNK_BLOCKS;

/// The blocks backed per slot, against the host's room and the shared VRAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SlotBacking {
    /// Host blocks the slots may hold at once.
    budget: usize,
    /// Each slot's first blocks, in VRAM: always backed, never counted.
    hbm: usize,
    /// Blocks per slot.
    slot_blocks: usize,
    /// Per slot: its first blocks backed (at least `hbm`).
    backed: Vec<usize>,
    /// Host blocks backed over all slots.
    used: usize,
    /// VRAM blocks the slots share past their own `hbm`.
    lend: usize,
    /// Per slot: its shared VRAM blocks (its first backed blocks past `hbm`).
    lent: Vec<usize>,
    /// Per slot: of `lent`, the blocks a move to the host that failed part-way was to take. Some
    /// may be in host memory already, so they count there too until the slot is placed again.
    half: Vec<usize>,
}

/// What a slot's growth takes: idle slots to give back first, warm slots' shared VRAM moved to
/// the host (slot, shared VRAM blocks it keeps), then the slot backed to `to` blocks, `lent` of
/// them shared VRAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Backing {
    pub trim: Vec<u32>,
    pub demote: Vec<(u32, usize)>,
    pub to: usize,
    pub lent: usize,
}

impl SlotBacking {
    pub fn new(slots: usize, slot_blocks: usize, hbm: usize, budget: usize, lend: usize) -> Self {
        let hbm = hbm.min(slot_blocks);
        Self {
            budget,
            hbm,
            slot_blocks,
            backed: vec![hbm; slots],
            used: 0,
            lend: lend / LAZY_CHUNK_BLOCKS * LAZY_CHUNK_BLOCKS,
            lent: vec![0; slots],
            half: vec![0; slots],
        }
    }

    /// What slot `slot` holding `blocks` blocks needs backed, the idle slots (`idle`, most
    /// recently freed last) given back first where the room is short, the warm slots (`warm`,
    /// least recently finished first) giving their shared VRAM where it is short; `None` when
    /// it is backed and has all the shared VRAM it can.
    pub fn plan(
        &self,
        slot: u32,
        blocks: usize,
        idle: &[u32],
        warm: &[u32],
    ) -> Result<Option<Backing>, String> {
        let s = slot as usize;
        let have = self.backed[s];
        let to = blocks
            .next_multiple_of(LAZY_CHUNK_BLOCKS)
            .min(self.slot_blocks)
            .max(have);
        let mine = self.lent[s];
        let want = (to - self.hbm).min(self.lend).max(mine);
        let mut free = self.lend - self.lent.iter().sum::<usize>();
        let mut demote = Vec::new();
        for &w in warm {
            if mine + free >= want {
                break;
            }
            let held = self.lent[w as usize];
            if w != slot && held > 0 {
                let take = held.min(want - mine - free);
                demote.push((w, held - take));
                free += take;
            }
        }
        let lent = want.min(mine + free);
        if to == have && lent == mine && self.half[s] == 0 {
            return Ok(None);
        }
        // A warm slot's blocks moved out take as much host as the slot's moved in give back.
        let moved: usize = demote
            .iter()
            .map(|&(w, keep)| (self.lent[w as usize] - keep).saturating_sub(self.half[w as usize]))
            .sum();
        let mut used = (self.used + (to - have) + moved).saturating_sub(lent - mine + self.half[s]);
        let mut trim = Vec::new();
        // The least recently freed first: the others may soon be taken again.
        for &i in idle {
            if used <= self.budget {
                break;
            }
            let held = self.host(i as usize);
            if i != slot && held > 0 {
                used -= held;
                trim.push(i);
            }
        }
        if used > self.budget {
            return Err(format!(
                "the KV host tier backs {} blocks at most, short of slot {slot}'s {to}",
                self.budget
            ));
        }
        Ok(Some(Backing {
            trim,
            demote,
            to,
            lent,
        }))
    }

    /// What the slots give up for `less` blocks of the shared VRAM to leave it (#1488): (slot,
    /// shared VRAM blocks it keeps), moves that failed before first, the warm slots' (`warm`,
    /// least recently finished first) before the others', a chunk at a time from whichever has most. Fewer where the host
    /// tier has no room for them.
    pub fn shrink(&self, less: usize, warm: &[u32]) -> Vec<(u32, usize)> {
        let less = less.next_multiple_of(LAZY_CHUNK_BLOCKS).min(self.lend);
        let host = self.budget.saturating_sub(self.used) / LAZY_CHUNK_BLOCKS * LAZY_CHUNK_BLOCKS;
        let mut short = less.saturating_sub(self.spare());
        let mut keep = self.lent.clone();
        // Their host blocks count already.
        for (keep, half) in keep.iter_mut().zip(&self.half) {
            let take = (*half).min(short);
            *keep -= take;
            short -= take;
        }
        let mut short = short.min(host);
        for &w in warm {
            let take = keep[w as usize].min(short);
            keep[w as usize] -= take;
            short -= take;
        }
        while short > 0 {
            let Some(most) = keep.iter_mut().max().filter(|k| **k > 0) else {
                break;
            };
            let take = LAZY_CHUNK_BLOCKS.min(*most).min(short);
            *most -= take;
            short -= take;
        }
        (keep.iter().zip(&self.lent).enumerate())
            .filter(|(_, (keep, held))| keep < held)
            .map(|(s, (&keep, _))| (s as u32, keep))
            .collect()
    }

    /// Has the slots give up `less` blocks ([`Self::shrink`]): `place(slot, to, keep)` leaves
    /// slot `slot`, backed to `to` blocks, `keep` of shared VRAM. It stops at the first move that
    /// fails, that slot to be placed again ([`Self::half`]); what the slots before it gave up is
    /// spare ([`Self::spare`]), so a caller that takes it gives it back later as always.
    pub fn give_up(
        &mut self,
        less: usize,
        warm: &[u32],
        mut place: impl FnMut(u32, usize, usize) -> Result<(), String>,
    ) -> Result<(), String> {
        for (slot, keep) in self.shrink(less, warm) {
            let (to, _) = self.held(slot);
            if let Err(e) = place(slot, to, keep) {
                self.half_moved(slot, keep);
                return Err(e);
            }
            self.backed(slot, to, keep);
        }
        Ok(())
    }

    /// Shared VRAM blocks no slot holds.
    pub fn spare(&self) -> usize {
        self.lend - self.lent.iter().sum::<usize>()
    }

    /// `less` spare blocks of the shared VRAM are gone.
    pub fn shrunk(&mut self, less: usize) {
        self.lend -= less.min(self.spare());
    }

    /// `more` spare blocks came (back) to the shared VRAM.
    pub fn grown(&mut self, more: usize) {
        self.lend += more;
    }

    /// Slot `slot` was given back: only its VRAM blocks stay backed.
    pub fn trimmed(&mut self, slot: u32) {
        let s = slot as usize;
        self.used -= self.host(s);
        self.backed[s] = self.hbm;
        self.lent[s] = 0;
        self.half[s] = 0;
    }

    /// Slot `slot` is backed to `to` blocks, `lent` of them shared VRAM.
    pub fn backed(&mut self, slot: u32, to: usize, lent: usize) {
        let s = slot as usize;
        let to = to.max(self.backed[s]);
        let lent = lent.min(to - self.hbm);
        self.used = self.used - self.host(s) + (to - self.hbm - lent);
        self.backed[s] = to;
        self.lent[s] = lent;
        self.half[s] = 0;
    }

    /// Moving slot `slot`'s shared VRAM past `keep` blocks to the host failed part-way: all of
    /// it stays the slot's, to be placed again (no other slot or image counts on it).
    pub fn half_moved(&mut self, slot: u32, keep: usize) {
        let s = slot as usize;
        let half = self.lent[s].saturating_sub(keep).max(self.half[s]);
        self.used += half - self.half[s];
        self.half[s] = half;
    }

    /// A slot to place again after such a move.
    pub fn half(&self) -> Option<u32> {
        self.half.iter().position(|&h| h > 0).map(|s| s as u32)
    }

    /// Host blocks slot `s` counts for.
    fn host(&self, s: usize) -> usize {
        self.backed[s] - self.hbm - self.lent[s] + self.half[s]
    }

    /// Slot `slot`'s blocks: backed, and shared VRAM among them.
    pub fn held(&self, slot: u32) -> (usize, usize) {
        (self.backed[slot as usize], self.lent[slot as usize])
    }

    /// Whether the slots share VRAM.
    pub fn lends(&self) -> bool {
        self.lend > 0
    }

    /// Host blocks backed over all slots.
    #[cfg(test)]
    pub fn used(&self) -> usize {
        self.used
    }
}

#[cfg(test)]
mod tests;
