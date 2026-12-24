//! The model files' page cache kept small while a model loads on a GPU that shares the host's
//! memory (#1456).
//!
//! [`super::release_load_cache`]'s drops before the weights and before the KV cache leave the
//! load itself, whose reads fill the memory with cache: with 71 GiB of weights on a DGX Spark it
//! ran down to 0.5-0.9 GiB free, with tens of thousands of allocation stalls. The weights then
//! sit in scattered pages, and the kernel compacted memory during requests, single steps of
//! 0.15-0.7 s. On two Sparks one of which serves the checkpoint to the other over the network,
//! the other's reads fill the cache of this one after its own load too.
//!
//! [`Watch`] drops the files' cache from a thread of its own whenever little memory is free,
//! from the first read until every rank has loaded. A dropped page that is still needed is read
//! again: the same bytes. A load that fits beside its cache never triggers it.
//!
//! Where it had to, what is free afterwards lies in small pieces between the weights, and the
//! kernel's proactive compaction (`vm.compaction_proactiveness`) went on during requests: seconds
//! of kcompactd, verify steps of 72 ms taking up to 315. [`gather_free`] has that done before the
//! first request.

#[cfg(test)]
mod tests;

use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::thread::JoinHandle;
use std::time::Duration;

/// Free memory below which the cache is dropped: some seconds of a load's reads.
const LOW_BYTES: u64 = 8 << 30;

/// How often the free memory is looked at.
const EVERY: Duration = Duration::from_millis(500);

/// Runs until dropped.
pub(super) struct Watch {
    stop: Option<Sender<()>>,
    thread: Option<JoinHandle<u32>>,
}

impl Watch {
    /// Calls `release` whenever `free` (bytes; `None`: unknown) is below [`LOW_BYTES`].
    pub(super) fn start(
        free: impl Fn() -> Option<u64> + Send + 'static,
        release: impl Fn() + Send + 'static,
    ) -> Self {
        Self::every(EVERY, free, release)
    }

    fn every(
        every: Duration,
        free: impl Fn() -> Option<u64> + Send + 'static,
        release: impl Fn() + Send + 'static,
    ) -> Self {
        let (stop, stopped) = channel();
        let thread = std::thread::Builder::new()
            .name("load-cache".into())
            .spawn(move || {
                let mut drops = 0u32;
                while stopped.recv_timeout(every) == Err(RecvTimeoutError::Timeout) {
                    if free().is_some_and(|f| f < LOW_BYTES) {
                        release();
                        drops += 1;
                    }
                }
                if drops > 0 {
                    tracing::info!(
                        drops,
                        "load: little memory free, the model files' page cache dropped meanwhile"
                    );
                }
                drops
            })
            .ok();
        Self {
            stop: Some(stop),
            thread,
        }
    }
}

impl Watch {
    /// Stops it: how often it dropped the cache.
    pub(super) fn finish(mut self) -> u32 {
        self.end()
    }

    fn end(&mut self) -> u32 {
        drop(self.stop.take());
        (self.thread.take())
            .and_then(|t| t.join().ok())
            .unwrap_or(0)
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.end();
    }
}

/// What [`gather_free`] leaves alone of the free memory, the machine's and the process's own.
const LEAVE_BYTES: u64 = 4 << 30;

/// What [`gather_free`] takes of `free` bytes, in whole 2 MiB pages; 0 where little is free.
/// `allowed`: what the process may still use under a memory limit of its own (a service's
/// `MemoryMax=`), if it has one; past that the kernel would kill the server.
fn gather_bytes(free: u64, allowed: Option<u64>) -> usize {
    let free = allowed.map_or(free, |a| free.min(a));
    let take = (free / 4 * 3).min(free.saturating_sub(LEAVE_BYTES));
    (take >> 21 << 21) as usize
}

/// How much [`gather_free`] takes at a time, and the time after which it takes no more: on a box
/// that had also served the other rank's reads, taking 20 GiB took 10 to 83 s. Best effort: a
/// step that has begun is waited for, however long the kernel takes over it.
const GATHER_STEP: usize = 256 << 20;
const GATHER_TIME: Duration = Duration::from_secs(10);

/// Fills `len` bytes by `fill(offset, bytes)`, [`GATHER_STEP`] at a time, until it fails, a step
/// would begin [`GATHER_TIME`] or later after the start (`elapsed`), or one would leave less than
/// [`LEAVE_BYTES`] of the `room` there is by then: the bytes filled. The room is asked for before
/// every step, as another server that loads under the same limit may take of it too.
fn fill_in_steps(
    len: usize,
    elapsed: impl Fn() -> Duration,
    room: impl Fn() -> u64,
    mut fill: impl FnMut(usize, usize) -> bool,
) -> usize {
    let mut filled = 0;
    while filled < len && elapsed() < GATHER_TIME {
        let step = GATHER_STEP.min(len - filled);
        if room() < LEAVE_BYTES + step as u64 || !fill(filled, step) {
            break;
        }
        filled += step;
    }
    filled
}

/// Takes most of the free memory in 2 MiB pages and gives it back at once: the kernel moves the
/// small pieces in use together for that now, and not while requests run. Needs no privileges;
/// where transparent huge pages are off, or the kernel is older than 5.14, nothing changes.
pub(super) fn gather_free() {
    let Some(free) = mem_free() else { return };
    let allowed = || crate::hw::mem_limit::bound().map(|b| b.headroom);
    let len = gather_bytes(free, allowed());
    if len == 0 {
        return;
    }
    let t = std::time::Instant::now();
    let mut filled = 0;
    // SAFETY: a fresh private anonymous mapping, which nothing else knows of, advised, filled
    // by the kernel piece by piece within its length, and unmapped here.
    unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        );
        if p == libc::MAP_FAILED {
            return;
        }
        if libc::madvise(p, len, libc::MADV_HUGEPAGE) == 0 {
            filled = fill_in_steps(
                len,
                || t.elapsed(),
                || mem_free().map_or(0, |free| allowed().map_or(free, |a| free.min(a))),
                |at, n| libc::madvise(p.byte_add(at), n, libc::MADV_POPULATE_WRITE) == 0,
            );
        }
        libc::munmap(p, len);
    }
    let gib = |n: usize| n as f64 / (1u64 << 30) as f64;
    tracing::info!(
        gib = gib(filled),
        of_gib = gib(len),
        seconds = t.elapsed().as_secs_f64(),
        "load: free memory gathered into large pages before the first request"
    );
}

/// The machine's free memory, page cache not counted (`MemFree`).
pub(super) fn mem_free() -> Option<u64> {
    parse_mem_free(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

fn parse_mem_free(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find_map(|l| l.strip_prefix("MemFree:"))?;
    let kib: u64 = line.split_whitespace().next()?.parse().ok()?;
    Some(kib << 10)
}
