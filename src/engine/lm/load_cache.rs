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
    thread: Option<JoinHandle<()>>,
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
            })
            .ok();
        Self {
            stop: Some(stop),
            thread,
        }
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        drop(self.stop.take());
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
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
