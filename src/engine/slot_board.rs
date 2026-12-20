//! The dashboard's slots view (#1406): one cell per `--max-seqs` sequence slot, what holds it
//! (a prompt being read, a decoding sequence, a warm finished sequence kept for prefix caching,
//! or nothing) and its token counts.
//!
//! The engine thread writes it ([`SlotBoard::publish`]) when its sequences change (an
//! admission, a finish, an eviction: once per request, not per step) and, while a dashboard is
//! attached, every [`REFRESH`] for the token counts. Relaxed atomics only: no lock on the step
//! path. Readers ([`SlotBoard::read`]) may see one cell's fields from two publishes; the view is
//! for display.

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// How often a watched board's token counts are refreshed.
pub const REFRESH: Duration = Duration::from_millis(100);

/// What holds a slot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SlotState {
    #[default]
    Free,
    /// Reading its prompt.
    Prefill,
    /// Generating.
    Decode,
    /// Finished; its cache (KV, ring, slot) stays for the next prompt sharing its tokens.
    Warm,
}

impl SlotState {
    /// `free`, `prefill`, `decode`, `warm` (the snapshot's `state`).
    pub fn name(self) -> &'static str {
        match self {
            SlotState::Free => "free",
            SlotState::Prefill => "prefill",
            SlotState::Decode => "decode",
            SlotState::Warm => "warm",
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => SlotState::Prefill,
            2 => SlotState::Decode,
            3 => SlotState::Warm,
            _ => SlotState::Free,
        }
    }

    fn to_u8(self) -> u8 {
        match self {
            SlotState::Free => 0,
            SlotState::Prefill => 1,
            SlotState::Decode => 2,
            SlotState::Warm => 3,
        }
    }
}

/// One slot as the engine last published it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlotView {
    pub state: SlotState,
    /// The server's request number (`None`: free, or a request the server did not number).
    pub request: Option<u64>,
    /// Tokens whose K/V the slot holds.
    pub context: u32,
    /// The prompt's tokens (a warm slot's last prompt).
    pub prompt: u32,
    /// Tokens generated (a warm slot's last reply).
    pub generated: u32,
    /// Its ring of the sliding-window layers' caches, for models with rings.
    pub ring: Option<u32>,
    /// Its KV slot, for models whose KV cache has slots.
    pub kv_slot: Option<u32>,
    /// A warm slot: milliseconds since its sequence finished.
    pub idle_ms: Option<u64>,
}

/// One running or warm sequence, for [`SlotBoard::publish`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    /// Stable while the sequence lives, running then warm (not 0).
    pub key: u64,
    /// Its cell when the model places sequences (its KV slot or ring); `None`: any cell, the
    /// one it had before if it had one.
    pub fixed: Option<u32>,
    pub state: SlotState,
    /// 0: none.
    pub request: u64,
    pub context: u32,
    pub prompt: u32,
    pub generated: u32,
    pub ring: Option<u32>,
    pub kv_slot: Option<u32>,
    /// A warm sequence's finish.
    pub finished: Option<Instant>,
}

#[derive(Default)]
struct Cell {
    /// The [`Entry::key`] in it, 0 when free.
    key: AtomicU64,
    state: AtomicU8,
    request: AtomicU64,
    context: AtomicU32,
    prompt: AtomicU32,
    generated: AtomicU32,
    /// `u32::MAX`: none.
    ring: AtomicU32,
    kv_slot: AtomicU32,
    /// Milliseconds from the board's epoch to a warm sequence's finish, plus one (0: none).
    finished: AtomicU64,
}

pub struct SlotBoard {
    epoch: Instant,
    cells: Box<[Cell]>,
}

impl SlotBoard {
    /// A board of `slots` free cells (`--max-seqs`).
    pub fn new(slots: usize) -> Self {
        Self {
            epoch: Instant::now(),
            cells: (0..slots).map(|_| Cell::default()).collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Writes `entries` (every running and warm sequence) into the cells ([`assign`]); cells no
    /// entry takes are free. One writer (the engine thread).
    pub fn publish(&self, entries: &[Entry]) {
        let prev: Vec<u64> = self.cells.iter().map(|c| c.key.load(Relaxed)).collect();
        let at = assign(&prev, entries);
        let mut filled = vec![None; self.cells.len()];
        for (e, cell) in entries.iter().zip(at) {
            if let Some(i) = cell {
                filled[i] = Some(e);
            }
        }
        let opt = |v: Option<u32>| v.unwrap_or(u32::MAX);
        for (c, e) in self.cells.iter().zip(filled) {
            match e {
                Some(e) => {
                    c.key.store(e.key, Relaxed);
                    c.state.store(e.state.to_u8(), Relaxed);
                    c.request.store(e.request, Relaxed);
                    c.context.store(e.context, Relaxed);
                    c.prompt.store(e.prompt, Relaxed);
                    c.generated.store(e.generated, Relaxed);
                    c.ring.store(opt(e.ring), Relaxed);
                    c.kv_slot.store(opt(e.kv_slot), Relaxed);
                    let fin = e.finished.map_or(0, |t| {
                        t.saturating_duration_since(self.epoch).as_millis() as u64 + 1
                    });
                    c.finished.store(fin, Relaxed);
                }
                None => {
                    c.key.store(0, Relaxed);
                    c.state.store(SlotState::Free.to_u8(), Relaxed);
                    c.request.store(0, Relaxed);
                    c.context.store(0, Relaxed);
                    c.prompt.store(0, Relaxed);
                    c.generated.store(0, Relaxed);
                    c.ring.store(u32::MAX, Relaxed);
                    c.kv_slot.store(u32::MAX, Relaxed);
                    c.finished.store(0, Relaxed);
                }
            }
        }
    }

    /// Every cell at `now`, in slot order.
    pub fn read(&self, now: Instant) -> Vec<SlotView> {
        let since = now.saturating_duration_since(self.epoch).as_millis() as u64;
        let opt = |v: u32| (v != u32::MAX).then_some(v);
        self.cells
            .iter()
            .map(|c| {
                let state = SlotState::from_u8(c.state.load(Relaxed));
                if state == SlotState::Free {
                    return SlotView::default();
                }
                let request = c.request.load(Relaxed);
                let fin = c.finished.load(Relaxed);
                SlotView {
                    state,
                    request: (request != 0).then_some(request),
                    context: c.context.load(Relaxed),
                    prompt: c.prompt.load(Relaxed),
                    generated: c.generated.load(Relaxed),
                    ring: opt(c.ring.load(Relaxed)),
                    kv_slot: opt(c.kv_slot.load(Relaxed)),
                    idle_ms: (state == SlotState::Warm && fin > 0)
                        .then(|| since.saturating_sub(fin - 1)),
                }
            })
            .collect()
    }
}

/// The cell of each entry among `prev.len()` cells (`prev`: each cell's key now, 0 free):
/// placed entries at their own cell, the others where their key already is, then in the lowest
/// free cells. `None` for an entry that finds no cell (more entries than cells).
pub fn assign(prev: &[u64], entries: &[Entry]) -> Vec<Option<usize>> {
    let n = prev.len();
    let mut taken = vec![false; n];
    let mut out = vec![None; entries.len()];
    for (i, e) in entries.iter().enumerate() {
        if let Some(f) = e.fixed.map(|f| f as usize)
            && f < n
            && !taken[f]
        {
            taken[f] = true;
            out[i] = Some(f);
        }
    }
    for (i, e) in entries.iter().enumerate() {
        if out[i].is_some() || e.fixed.is_some() {
            continue;
        }
        if let Some(c) = (0..n).find(|&c| !taken[c] && prev[c] == e.key) {
            taken[c] = true;
            out[i] = Some(c);
        }
    }
    for o in out.iter_mut().filter(|o| o.is_none()) {
        if let Some(c) = (0..n).find(|&c| !taken[c]) {
            taken[c] = true;
            *o = Some(c);
        }
    }
    out
}

#[cfg(test)]
mod tests;
