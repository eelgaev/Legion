//! One KV pool size for both ranks of a GPU pair (#1475).
//!
//! Each rank sizes its pool from its own GPU's free memory, and the GPUs differ: a drafter model or a
//! vision tower sits on the first one only. The ranks' steps name the same blocks, so a block past
//! the smaller pool is never used, and where the pools' tails are lent to the expert cache the
//! ranks refuse pools of two sizes. So each rank tells its size before it makes its pool, waits for
//! the other's, and both take the smaller one.

use std::sync::{Arc, Condvar, Mutex};

#[cfg(test)]
mod tests;

/// A rank's pool as it would size it alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::engine::lm) struct Size {
    /// Blocks in device memory.
    pub device: usize,
    /// Blocks in a host tier behind them.
    pub host: usize,
}

impl Size {
    fn total(self) -> usize {
        self.device + self.host
    }

    /// With `total` blocks in all, if that is fewer: the host tier's go first.
    fn cut(self, total: usize) -> Self {
        let total = total.min(self.total());
        let device = self.device.min(total);
        Self {
            device,
            host: total - device,
        }
    }
}

/// What both ranks do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::engine::lm) struct Agreed {
    /// Blocks in all, on each rank.
    pub total: usize,
    /// Some rank's pool has a host tier. Then no rank lends its pool's tail: one with a tier
    /// cannot, and either both do or neither.
    pub tier: bool,
}

#[derive(Default)]
struct State {
    told: [Option<Size>; 2],
    /// The rank's load is over: it will say nothing more.
    gone: [bool; 2],
    agreed: Option<Agreed>,
}

/// Where the ranks tell each other their sizes.
#[derive(Clone, Default)]
pub(in crate::engine::lm) struct PoolSize(Arc<(Mutex<State>, Condvar)>);

impl PoolSize {
    /// Rank `rank` would make a pool of `mine`: what it makes instead, and what both agreed on.
    /// Waits until the other rank has told its size or its load is over; without the other, `mine`
    /// stands (rank 0 then fails at its hello). A load tried again (a vision tower moved to the
    /// CPU) keeps what was agreed before, which the other rank has made already.
    pub fn agree(&self, rank: usize, mine: Size) -> (Size, Agreed) {
        let (state, changed) = &*self.0;
        let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
        if s.agreed.is_none() {
            s.told[rank] = Some(mine);
            changed.notify_all();
            s = changed
                .wait_while(s, |s| {
                    s.agreed.is_none() && s.told[1 - rank].is_none() && !s.gone[1 - rank]
                })
                .unwrap_or_else(|e| e.into_inner());
        }
        let agreed = match (s.agreed, s.told[1 - rank]) {
            (Some(a), _) => a,
            (None, Some(other)) => *s.agreed.insert(Agreed {
                total: mine.total().min(other.total()),
                tier: mine.host > 0 || other.host > 0,
            }),
            (None, None) => Agreed {
                total: mine.total(),
                tier: mine.host > 0,
            },
        };
        (mine.cut(agreed.total), agreed)
    }

    /// Rank `rank`'s load is over once the answer is dropped, however it ended (a panic too): the
    /// other rank no longer waits for its size.
    pub fn loading(&self, rank: usize) -> Loading {
        Loading(self.clone(), rank)
    }
}

/// [`PoolSize::loading`].
pub(in crate::engine::lm) struct Loading(PoolSize, usize);

impl Drop for Loading {
    fn drop(&mut self) {
        let (state, changed) = &*self.0.0;
        state.lock().unwrap_or_else(|e| e.into_inner()).gone[self.1] = true;
        changed.notify_all();
    }
}
