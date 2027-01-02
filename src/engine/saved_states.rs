//! Bookkeeping for saved recurrent states, the half of prefix caching that hybrid models need
//! besides the KV blocks of [`crate::kv::radix`].
//!
//! A DeltaNet layer's state after `n` tokens summarizes all of them, and it cannot be rebuilt
//! from cached K/V: a prompt can only resume after a cached prefix if the state at exactly that
//! prefix was saved. The engine saves it where the next prompts are likely to resume:
//! - where a new prompt branches off a cached one (so the next prompt sharing that prefix
//!   resumes there), and at the end of each prompt's last full block;
//! - every `--prefix-cache-interval` tokens of a prompt (opt-in, [`save_points`]): the second
//!   prompt on a new shared prefix (a system prompt) then resumes near where it branches, not
//!   at 0. These are *spaced* saves: at most half the slots hold spaced saves no prompt has
//!   resumed from yet, so a long prompt's points do not push out the other chats' states;
//! - when a sequence ends, after its reply ([`Saved::tail`]): the next turn of a chat resends
//!   the reply and resumes past it instead of computing it again. That state sits wherever the
//!   reply stopped, inside a KV block; the saved entry keeps that partly filled block (the
//!   radix tree holds full blocks only). A prompt that resumes from it writes into a copy of
//!   the block, so the entry serves the same message edited and sent again too (#1434); where
//!   the block cannot be copied it takes the block over, and the entry goes;
//! - where a long prompt's last steps end anyway ([`step_save_due`]): a prompt sent again
//!   with its end edited resumes there, not at the turn before it (#1434). Over several GPUs a
//!   long prompt is one step of micro-chunks: then between its last ones ([`inside_saves`]),
//!   each stage copying its own layers' state as it gets there. No step is cut for them, so the steps and their output stay as they were. They have [`STEP_SLOTS`] slots of
//!   their own and push out no chat's state;
//! - where the latest user message starts ([`message_save_due`], [`message_save_inside`]), if the
//!   prompt was read from far before it: an edit anywhere in a long message reads only that
//!   message again (#1434). In a chat the server answered itself, the turn before was saved
//!   already; this is for a history or a system prompt it reads in the same prompt as the
//!   message. At a step's or micro-chunk's end too, in slots of their own ([`MESSAGE_SLOTS`]).
//!
//! Slots are few (one state is tens of MB), so they are recycled least recently used first; but
//! a request saves two (its prompt's end and its reply's), and a reply's goes before any
//! chat's last one: its prompt's end still resumes that chat (#1451).
//!
//! With [`DropRule::Cost`] (the server's default, #1515) the one that goes is the one whose loss
//! costs the fewest tokens to read again ([`SavedStates::cost`]), so a handful of short chats do
//! not push out the last state of a long one. Age still counts: a state's cost is added to the bar as it stood
//! when the state was last used, and each drop raises the bar to what the dropped one came to.
//! A long chat nobody returns to is passed by the states in use and goes too. The idea is
//! from SGLang's `--radix-eviction-policy state_cost` (PR 50122, Apache-2.0). Tokens are
//! counted, never time, and only the engine's thread chooses: the other ranks and machines copy
//! states between the slots it names, so all of them drop the same one.
//!
//! [`SavedStates::store`] only books a slot; the engine copies the state in after the step, with
//! the step's other copies. Until [`SavedStates::settle`] the entry is pending: a step that
//! fails drops it ([`SavedStates::drop_pending`]), and who means to read the slot later (the
//! cold tier) checks with [`SavedStates::holds`] that it is still that entry's.

use std::collections::HashMap;

use crate::kv::BlockId;

/// `--prefix-cache-drop`: which saved state goes when their slots are full.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum DropRule {
    /// The oldest reply's whose prompt's end is saved too, else the least recently used.
    Age,
    /// The one whose loss costs the fewest tokens to read again; unused ones count for less with
    /// every drop.
    #[default]
    Cost,
}

/// Which saved-state slot holds the state after which token prefix.
#[derive(Debug)]
pub struct SavedStates {
    slots: Vec<Option<Saved>>,
    /// The first slot of those for [`Kind::Step`], after the chats'.
    steps_from: usize,
    /// The first slot of those for [`Kind::Message`] (the last ones).
    messages_from: usize,
    tick: u64,
    rule: DropRule,
    /// [`DropRule::Cost`]: what the dearest state dropped so far came to.
    bar: u64,
}

#[derive(Debug)]
struct Saved {
    prefix: Vec<u32>,
    last_used: u64,
    /// A spaced save no prompt has resumed from yet.
    spaced: bool,
    /// A state past a reply: the length of its prompt's own saved prefix ([`Kind::Reply`]).
    prompt_end: Option<usize>,
    /// A prompt resumed from it and saves its own: it goes before any other.
    spent: bool,
    /// Which [`SavedStates::store`] made it ([`Stored::id`]).
    id: u64,
    /// Its state is not copied into the slot yet.
    pending: bool,
    /// With a prefix that ends inside a KV block: that block, holding one pool reference
    /// (its full blocks are in the radix tree).
    tail: Option<BlockId>,
    /// [`SavedStates::bar`] when it was last used.
    bar: u64,
    /// Its prompt is still being read: its K/V goes into the radix tree when all of it is.
    reading: bool,
    /// Its full blocks were in the radix tree when last looked for ([`SavedStates::look`]).
    cached: bool,
}

impl Saved {
    /// Whether a prompt can resume from it, or will once the prompt that saved it is read.
    fn resumable(&self) -> bool {
        self.reading || self.cached
    }
}

/// A saved state [`SavedStates::find`] found.
#[derive(Debug, PartialEq, Eq)]
pub struct Found {
    pub slot: usize,
    /// Tokens it resumes (its prefix's length).
    pub len: usize,
    /// The partly filled KV block after its full blocks ([`Saved::tail`]): the prompt that
    /// resumes takes it over with [`SavedStates::take`].
    pub tail: Option<BlockId>,
}

/// What [`SavedStates::store`] saves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A branch point or a prompt's end.
    Anchor,
    /// A sequence's end, past its reply; its prompt's end was saved after `prompt_end` tokens.
    Reply { prompt_end: usize },
    /// A `--prefix-cache-interval` point.
    Spaced,
    /// The end of a prompt step ([`step_save_due`]), or of a micro-chunk ([`inside_saves`]).
    Step,
    /// The last step's or micro-chunk's end before the latest user message.
    Message,
}

/// Slots for [`Kind::Step`] beside `--prefix-cache-states`.
pub const STEP_SLOTS: usize = 2;

/// Slots for [`Kind::Message`] beside those, where the model asks for it
/// ([`crate::model::core::Arch::saves_messages`]): that many chats whose users edit in turn.
/// With one, each user's prompt pushed out the state the user before would have resumed from.
pub const MESSAGE_SLOTS: usize = 8;

/// Positions less than this past where the prompt resumed (0: read from its start) are not worth
/// a [`Kind::Step`] save: reading so little again is quick, and the small steps of an edited
/// end would push out the states farther back, which the next edit may need.
pub const STEP_SAVE_MIN: usize = 2048;

/// Whether the state is saved where a prompt step of `ran` tokens just ended, after `n_past` of
/// `prompt_len` tokens, the first `resumed` of them from the cache: at whole blocks, and near the prompt's end (its rest fits in
/// [`STEP_SLOTS`] more steps like this one), where an edited prompt leaves the cached one.
pub fn step_save_due(
    n_past: usize,
    prompt_len: usize,
    resumed: usize,
    ran: usize,
    block: usize,
) -> bool {
    (resumed + STEP_SAVE_MIN..prompt_len).contains(&n_past)
        && n_past.is_multiple_of(block)
        && prompt_len - n_past <= STEP_SLOTS * ran
}

/// Prompts shorter than this save nothing inside a step ([`inside_saves`]).
pub const INSIDE_SAVE_MIN: usize = 3072;

/// A state this close to the prompt's end is not worth a slot of [`inside_saves`]: an edit
/// mostly lands before it.
const INSIDE_SAVE_GAP: usize = 256;

/// Which of `starts`, the positions where the micro-chunks of a prompt's last step start
/// (ascending), to save the state at: the last [`STEP_SLOTS`] at whole blocks, not too close to
/// the prompt's end or to where it resumed (`resumed`).
pub fn inside_saves(
    starts: &[usize],
    prompt_len: usize,
    resumed: usize,
    block: usize,
) -> Vec<usize> {
    let mut points: Vec<usize> = (starts.iter().copied())
        .filter(|&p| p >= resumed + STEP_SAVE_MIN && p + INSIDE_SAVE_GAP <= prompt_len)
        .filter(|p| p.is_multiple_of(block))
        .collect();
    points.drain(..points.len().saturating_sub(STEP_SLOTS));
    points
}

/// Whether the state is saved where a prompt step of `ran` tokens just ended, after `n_past`
/// tokens, for the latest user message, which starts after `message` tokens: the last whole
/// block a step like this one ends at before the message, if far enough past `resumed`, where
/// the prompt resumed from the cache.
pub fn message_save_due(
    n_past: usize,
    message: usize,
    resumed: usize,
    ran: usize,
    block: usize,
) -> bool {
    (resumed + STEP_SAVE_MIN..=message).contains(&n_past)
        && n_past.is_multiple_of(block)
        && message - n_past < ran
}

/// [`message_save_due`] for a step that holds the message's start (`message`) inside it: the last
/// of `starts`, the positions where its micro-chunks start (ascending), before the message.
pub fn message_save_inside(
    starts: &[usize],
    message: usize,
    resumed: usize,
    block: usize,
) -> Option<usize> {
    (starts.iter().copied())
        .filter(|p| (resumed + STEP_SAVE_MIN..=message).contains(p) && p.is_multiple_of(block))
        .next_back()
}

/// Where to save the states wanted at `points` (`--prefix-cache-interval`'s, ascending) inside a
/// prompt step that saves them only where a micro-chunk starts (`starts`, ascending): each at the
/// nearest start at a whole block (the earlier of two as near), each start once. Fewer than
/// `points` where the micro-chunks are longer than the interval, none without such a start.
pub fn spaced_saves(points: &[usize], starts: &[usize], block: usize) -> Vec<usize> {
    let mut out: Vec<usize> = (points.iter())
        .filter_map(|&p| {
            (starts.iter().copied())
                .filter(|s| s.is_multiple_of(block))
                .min_by_key(|s| s.abs_diff(p))
        })
        .collect();
    out.dedup();
    out
}

/// Where [`SavedStates::store`] put a state.
#[derive(Debug, PartialEq, Eq)]
pub struct Stored {
    pub slot: usize,
    /// This entry's own, never given again: [`SavedStates::holds`].
    pub id: u64,
    /// The tail block of the entry it replaced, whose pool reference the caller gives back.
    pub dropped: Option<BlockId>,
}

impl SavedStates {
    pub fn new(slots: usize) -> Self {
        Self::with_steps(slots, 0, 0)
    }

    /// `slots` slots, `steps` more for [`Kind::Step`] saves and `messages` for
    /// [`Kind::Message`]'s.
    pub fn with_steps(slots: usize, steps: usize, messages: usize) -> Self {
        Self {
            slots: (0..slots + steps + messages).map(|_| None).collect(),
            steps_from: slots,
            messages_from: slots + steps,
            tick: 0,
            rule: DropRule::Age,
            bar: 0,
        }
    }

    /// Drops states by `rule` when the slots are full.
    pub fn dropping(mut self, rule: DropRule) -> Self {
        self.rule = rule;
        self
    }

    /// Whether the next [`Self::store`] of a chat's state weighs the others by their cost: then
    /// [`Self::look`] first.
    pub fn weighs(&self) -> bool {
        self.rule == DropRule::Cost && self.slots[..self.steps_from].iter().all(|s| s.is_some())
    }

    /// Notes which states still have their K/V: `cached` tells whether the radix tree holds a
    /// prefix's full blocks. Without them no prompt resumes there.
    pub fn look(&mut self, cached: impl Fn(&[u32]) -> bool) {
        for s in self.slots.iter_mut().flatten().filter(|s| !s.reading) {
            s.cached = cached(&s.prefix);
        }
    }

    /// The prompt `tokens` is read and in the radix tree, or ended before that: from now on its
    /// states are worth what the tree holds of them.
    pub fn read(&mut self, tokens: &[u32]) {
        for s in self.slots.iter_mut().flatten().filter(|s| s.reading) {
            s.reading = !tokens.starts_with(&s.prefix);
        }
    }

    /// Whether there are slots for [`Kind::Step`].
    pub fn saves_steps(&self) -> bool {
        self.steps_from < self.messages_from
    }

    /// Whether there are slots for [`Kind::Message`].
    pub fn saves_messages(&self) -> bool {
        self.messages_from < self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// The slot holding the longest saved prefix of `tokens` that leaves at least one of them
    /// to compute, whose full `block`-token blocks lie within the `matched` tokens the KV
    /// cache holds. Marks it used (a spaced save becomes an anchor).
    pub fn find(&mut self, tokens: &[u32], matched: usize, block: usize) -> Option<Found> {
        self.tick += 1;
        let (slot, len) = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                let s = s.as_ref()?;
                let n = s.prefix.len();
                (n < tokens.len() && n / block * block <= matched && tokens.starts_with(&s.prefix))
                    .then_some((i, n))
            })
            .max_by_key(|&(_, len)| len)?;
        let s = self.slots[slot].as_mut().unwrap();
        s.last_used = self.tick;
        s.bar = self.bar;
        s.spaced = false;
        Some(Found {
            slot,
            len,
            tail: s.tail,
        })
    }

    /// Removes `slot`'s entry after a prompt resumed from it with its tail block: the prompt
    /// writes on into that block. Returns the block, whose entry's reference the caller gives
    /// back.
    pub fn take(&mut self, slot: usize) -> Option<BlockId> {
        self.slots[slot].take().and_then(|s| s.tail)
    }

    /// `slot`'s entry stays after a prompt resumed from it with a copy of its tail block, for the
    /// same message edited and sent again. The first to go when a slot is needed: before, it
    /// was gone by now.
    pub fn spend(&mut self, slot: usize) {
        if let Some(s) = &mut self.slots[slot] {
            s.spent = true;
        }
    }

    /// The tail blocks the entries hold ([`Saved::tail`]): what [`Self::drop_tails`] gives back.
    pub fn tails(&self) -> impl Iterator<Item = BlockId> + '_ {
        self.slots.iter().flatten().filter_map(|s| s.tail)
    }

    /// Replaces each tail block that is a key of `to` by its value, as
    /// [`crate::kv::radix::RadixCache::rename`] does for the full blocks.
    pub fn rename_tails(&mut self, to: &HashMap<BlockId, BlockId>) {
        for t in self
            .slots
            .iter_mut()
            .flatten()
            .filter_map(|s| s.tail.as_mut())
        {
            *t = to.get(t).copied().unwrap_or(*t);
        }
    }

    /// Drops every entry holding a tail block but slot `keep`'s (the one a prompt resumes),
    /// returning the blocks (the caller gives their references back): the KV cache needs them.
    pub fn drop_tails(&mut self, keep: Option<usize>) -> Vec<BlockId> {
        let mut out = Vec::new();
        for (i, s) in self.slots.iter_mut().enumerate() {
            if keep == Some(i) {
                continue;
            }
            if let Some(t) = s.as_ref().and_then(|s| s.tail) {
                out.push(t);
                *s = None;
            }
        }
        out
    }

    /// Drops every entry whose tail block is `first` or later, returning the blocks (the
    /// caller gives their references back): a KV pool's blocks past `first` that no longer
    /// fit in host memory (#1196).
    pub fn drop_tails_from(&mut self, first: BlockId) -> Vec<BlockId> {
        let mut out = Vec::new();
        for s in &mut self.slots {
            if let Some(t) = s.as_ref().and_then(|s| s.tail).filter(|t| t.0 >= first.0) {
                out.push(t);
                *s = None;
            }
        }
        out
    }

    /// Whether `slot` still holds the entry that [`Self::store`] gave `id`: another one's state
    /// may be in it since, even in the same step.
    pub fn holds(&self, slot: usize, id: u64) -> bool {
        matches!(self.slots.get(slot), Some(Some(s)) if s.id == id)
    }

    /// The step's copies ran: every entry's state is in its slot.
    pub fn settle(&mut self) {
        for s in self.slots.iter_mut().flatten() {
            s.pending = false;
        }
    }

    /// Drops the entries whose states were never copied (the step failed), returning their tail
    /// blocks (the caller gives their references back): a prompt would resume from whatever
    /// the slot held before.
    pub fn drop_pending(&mut self) -> Vec<BlockId> {
        let mut out = Vec::new();
        for s in &mut self.slots {
            if s.as_ref().is_some_and(|s| s.pending) {
                out.extend(s.take().and_then(|s| s.tail));
            }
        }
        out
    }

    /// Drops the states after the prefixes of `tokens` longer than `keep` tokens, copied yet or
    /// not: a sequence whose cache may be bad (#1496). Returns their tail blocks (the caller
    /// gives their references back).
    pub fn forget(&mut self, tokens: &[u32], keep: usize) -> Vec<BlockId> {
        let mut out = Vec::new();
        for s in &mut self.slots {
            if (s.as_ref()).is_some_and(|s| s.prefix.len() > keep && tokens.starts_with(&s.prefix))
            {
                out.extend(s.take().and_then(|s| s.tail));
            }
        }
        out
    }

    /// The tokens `slot`'s entry holds the state after, if it holds one.
    pub fn prefix_len(&self, slot: usize) -> Option<usize> {
        self.slots.get(slot)?.as_ref().map(|s| s.prefix.len())
    }

    /// The longest saved prefix of `tokens`, whether or not its K/V is still cached: for the
    /// log of a prompt that resumed nothing.
    pub fn longest(&self, tokens: &[u32]) -> usize {
        (self.slots.iter().flatten())
            .filter(|s| tokens.starts_with(&s.prefix))
            .map(|s| s.prefix.len())
            .max()
            .unwrap_or(0)
    }

    pub fn contains(&self, prefix: &[u32]) -> bool {
        self.slots
            .iter()
            .flatten()
            .any(|s| s.prefix.as_slice() == prefix)
    }

    /// The least recently used reply's state whose chat keeps another one: its prompt's end.
    /// Not one of this step's: with several chats ending in it, each would take the last one's.
    fn spare_reply(&self) -> Option<usize> {
        (0..self.steps_from)
            .filter_map(|i| {
                let s = self.slots[i].as_ref().filter(|s| !s.pending)?;
                let end = s.prompt_end.filter(|&n| n > 0 && n < s.prefix.len())?;
                self.contains(&s.prefix[..end]).then_some((s.last_used, i))
            })
            .min()
            .map(|(_, i)| i)
    }

    /// How many tokens the loss of `slot`'s state costs to read again: those after the longest
    /// shorter state of the same chat a prompt can resume from, or all of them.
    ///
    /// Where the chat was saved further on too, its next turn resumes there, and only a prompt
    /// that leaves the chat between the two needs this one: then it costs no more than the
    /// tokens between them. Without this a growing chat kept its first, long-passed state and
    /// lost its latest. Not so for a state several chats go on from (a system prompt), nor for a
    /// prompt's end with its own reply after it: the next turn may leave the reply out (its
    /// reasoning), and then resumes at the prompt's end.
    fn cost(&self, slot: usize) -> usize {
        let Some(s) = &self.slots[slot] else {
            return 0;
        };
        let n = s.prefix.len();
        let others = |to: usize| {
            (self.slots[..to].iter().enumerate())
                .filter(move |&(i, _)| i != slot)
                .filter_map(|(_, o)| o.as_ref().filter(|o| o.resumable()))
        };
        let before = others(self.slots.len())
            .filter(|o| o.prefix.len() < n && s.prefix.starts_with(&o.prefix))
            .map(|o| o.prefix.len())
            .max()
            .unwrap_or(0);
        // The step ends' and messages' slots change hands too soon to count on here.
        let after = || {
            others(self.steps_from).filter(|o| {
                o.prefix.len() > n && o.prompt_end != Some(n) && o.prefix.starts_with(&s.prefix)
            })
        };
        let cost = n - before;
        match after().min_by_key(|o| o.prefix.len()) {
            Some(next) if after().all(|o| o.prefix.starts_with(&next.prefix)) => {
                cost.min(next.prefix.len() - n)
            }
            _ => cost,
        }
    }

    /// [`DropRule::Cost`]'s choice among the chats' states, and the bar after it: one without its
    /// K/V, else the lowest cost on top of the bar at its last use, the least recently used of
    /// equals. Not one of this step's, as in [`Self::spare_reply`].
    fn cheapest(&self) -> Option<(usize, u64)> {
        (0..self.steps_from)
            .filter_map(|i| {
                let s = self.slots[i].as_ref().filter(|s| !s.pending)?;
                let sum = match s.resumable() {
                    true => s.bar + self.cost(i) as u64,
                    false => 0,
                };
                Some((s.resumable(), sum, s.last_used, i))
            })
            .min()
            .map(|(_, sum, _, i)| (i, self.bar.max(sum)))
    }

    /// A slot to save the state after `prefix` in, now recorded as holding it (with `tail`,
    /// [`Saved::tail`]): a free one, else the least recently used reply's whose prompt's end is
    /// saved too, else the least recently used ([`DropRule::Cost`]: the cheapest to read again).
    /// A spaced save replaces the
    /// least recently used spaced save once those fill half the slots. `None` if that prefix
    /// is already saved or there are no slots (the caller keeps `tail`). A step's end and a
    /// message's start take one of their own slots, the least recently used; nothing else does.
    pub fn store(&mut self, prefix: &[u32], kind: Kind, tail: Option<BlockId>) -> Option<Stored> {
        if self.slots.is_empty() || self.contains(prefix) {
            return None;
        }
        self.tick += 1;
        let own = match kind {
            Kind::Step => self.steps_from..self.messages_from,
            Kind::Message => self.messages_from..self.slots.len(),
            _ => 0..self.steps_from,
        };
        if own.is_empty() {
            return None;
        }
        let spent = (own.clone())
            .filter_map(|i| {
                let s = self.slots[i].as_ref()?;
                s.spent.then_some((s.last_used, i))
            })
            .min()
            .map(|(_, i)| i);
        let lru = |only_spaced: bool| {
            (own.clone())
                .filter(|&i| !only_spaced || self.slots[i].as_ref().is_some_and(|s| s.spaced))
                .min_by_key(|&i| self.slots[i].as_ref().map_or(0, |s| s.last_used))
        };
        let spaced = self.slots.iter().flatten().filter(|s| s.spaced).count();
        let slot = match own.clone().find(|&i| self.slots[i].is_none()).or(spent) {
            Some(i) => i,
            None if matches!(kind, Kind::Step | Kind::Message) => lru(false).unwrap(),
            None if kind == Kind::Spaced && spaced >= (self.steps_from / 2).max(1) => {
                lru(true).unwrap()
            }
            None => match self.rule {
                DropRule::Age => self.spare_reply(),
                DropRule::Cost => self.cheapest().map(|(i, bar)| {
                    self.bar = bar;
                    i
                }),
            }
            .unwrap_or_else(|| lru(false).unwrap()),
        };
        let dropped = self.slots[slot].take().and_then(|s| s.tail);
        self.slots[slot] = Some(Saved {
            prefix: prefix.to_vec(),
            last_used: self.tick,
            spaced: kind == Kind::Spaced,
            prompt_end: match kind {
                Kind::Reply { prompt_end } => Some(prompt_end),
                _ => None,
            },
            spent: false,
            id: self.tick,
            pending: true,
            tail,
            bar: self.bar,
            // A reply's K/V goes into the radix tree before its state is saved.
            reading: !matches!(kind, Kind::Reply { .. }),
            cached: true,
        });
        Some(Stored {
            slot,
            id: self.tick,
            dropped,
        })
    }
}

/// Positions at which to save the state of a `prompt_len`-token prompt that resumes after
/// `resumed` tokens, given that the KV cache matched its first `matched` tokens: the branch
/// point `matched` (when the state there was not saved) and the end of the last full block,
/// both anchors, and with `interval` > 0 (rounded up to whole blocks) every multiple of it,
/// spaced. Ascending, each a positive multiple of `block` past `resumed`.
pub fn save_points(
    prompt_len: usize,
    matched: usize,
    resumed: usize,
    block: usize,
    interval: usize,
) -> Vec<(usize, Kind)> {
    let mut points: Vec<(usize, Kind)> = Vec::new();
    let end = prompt_len / block * block;
    for p in [matched / block * block, end] {
        if p > resumed && p <= prompt_len && !points.iter().any(|&(q, _)| q == p) {
            points.push((p, Kind::Anchor));
        }
    }
    if interval > 0 {
        let step = interval.div_ceil(block) * block;
        let mut p = (resumed / step + 1) * step;
        while p < end {
            if !points.iter().any(|&(q, _)| q == p) {
                points.push((p, Kind::Spaced));
            }
            p += step;
        }
    }
    points.sort_unstable_by_key(|&(p, _)| p);
    points
}

#[cfg(test)]
mod tests;
