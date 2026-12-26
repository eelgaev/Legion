//! VRAM for one more capture (#1467).
//!
//! A captured step keeps its kernels' arguments and commands in VRAM (Flash-Next, 2,800 kernels on an
//! L40S: 22-25 MiB), and nothing bounded what the captures hold together: their number is capped (the
//! store's sets, the spares, the kept graphs), their memory was not. With 16 users every new batch size
//! is a new graph, and where the load left little free they took all of it: CUDA refused the next
//! capture, or a kernel's first launch, which loads its code into VRAM (2 MiB), failed and the server
//! stopped.
//!
//! What a capture takes is measured as each one is made (the startup warmup makes the first ones). A new
//! one is made, and a new graph launched, only where that much is free twice: once for the capture, once
//! for what the kernels launched beside it take. Else captures go first, those no kept graph holds, then
//! those unlaunched longest; a graph whose capture went is captured again when it runs again. Where
//! nothing can go, the graph runs without a capture, and tries again after [`RETRY`]: the same kernels,
//! the same bits.

#[cfg(test)]
mod tests;

use std::time::{Duration, Instant};

/// How long a graph that found no room for its capture runs directly before it tries again: looking
/// for room costs too much for every step.
const RETRY: Duration = Duration::from_secs(1);

/// Whether a graph's capture was refused, by whom.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Refused {
    #[default]
    No,
    /// CUDA refused it: the graph runs directly until its words change.
    ByCuda,
    /// Too little VRAM was free ([`fits`]) at this time.
    NoRoom(Instant),
}

impl Refused {
    /// Whether the graph runs directly now.
    pub(super) fn now(self) -> bool {
        self.at(Instant::now())
    }

    /// [`Self::now`] at time `now`.
    fn at(self, now: Instant) -> bool {
        match self {
            Self::No => false,
            Self::ByCuda => true,
            Self::NoRoom(since) => now.saturating_duration_since(since) < RETRY,
        }
    }
}

/// More VRAM than a capture's kernel takes (Flash-Next on an L40S: about 8 KiB each).
const KERNEL_MOST: usize = 32 << 10;

/// What a capture of `nodes` CUDA graph nodes took, `free` bytes being free before it and `after` after:
/// 0 where more went than its kernels can take (another thread allocated meanwhile).
pub(crate) fn measured(free: usize, after: usize, nodes: usize) -> usize {
    let took = free.saturating_sub(after);
    if took > nodes.saturating_mul(KERNEL_MOST) {
        return 0;
    }
    took
}

/// Whether a device with `free` bytes free has room for one more capture, the biggest one so far having
/// taken `most` (0: none measured yet).
pub(crate) fn fits(free: usize, most: usize) -> bool {
    free >= most.saturating_mul(2)
}

/// Of captures unlaunched for `idle` (ns each), which to destroy so that [`fits`] holds, `most` bytes each:
/// those unlaunched longest first, none launched within `min` (ns).
pub(crate) fn pick(idle: &[u64], min: u64, free: usize, most: usize) -> Vec<usize> {
    if most == 0 || fits(free, most) {
        return Vec::new();
    }
    let n = (2 * most - free).div_ceil(most);
    let mut old: Vec<usize> = (0..idle.len()).filter(|&i| idle[i] >= min).collect();
    old.sort_by_key(|&i| std::cmp::Reverse(idle[i]));
    old.truncate(n);
    old
}
