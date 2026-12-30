//! Allocations on a full GPU that ggml would end the process on (#1523).
//!
//! A meta device's buffer (`--tp`) is one buffer per GPU, and ggml asserts that each of them was
//! allocated: with a GPU full (another program's memory, or file cache where GPU memory is a
//! NUMA node) a step's compute buffer ended the server and every chat in it. Legion wraps the
//! calls (GNU ld `--wrap`, `build/cuda_wrap.rs`; the pinned ggml stays untouched): a part that
//! finds no memory gets a stand-in of address space only, and once ggml has put the parts
//! together the whole buffer is freed and the caller gets the null any other buffer type
//! returns. Every meta buffer comes this way: the steps' compute buffers, the KV cache, the
//! weights.
//!
//! ggml-cuda's memory pool (the ops' scratch) aborts too when it cannot grow. Out of GPU memory
//! its new part is pinned host memory, which the GPU reads over the link; the pool never
//! shrinks, so that part stays there until the server is started again.
//!
//! With enough memory the wrappers only pass the calls on.

// GNU ld's `--wrap`; meta devices of CPU devices are wrapped too, for the tests.
#[cfg(target_os = "linux")]
mod buffers;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub(crate) mod kernels;
pub(crate) mod names;
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// ggml-cuda's pool grew into host memory since [`take_pool_full`] was asked last.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
static POOL_FULL: AtomicBool = AtomicBool::new(false);

/// Whether ggml-cuda's pool grew into host memory since the last call.
pub(crate) fn take_pool_full() -> bool {
    POOL_FULL.load(Ordering::Relaxed) && POOL_FULL.swap(false, Ordering::Relaxed)
}

/// How often a GPU that stays full is said again.
const SAY_EVERY: std::time::Duration = std::time::Duration::from_secs(10);

/// Whether a step that found the GPU full says so now: at most every [`SAY_EVERY`].
pub(crate) fn says_now() -> bool {
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    due(&mut LAST.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Whether [`SAY_EVERY`] passed since `last`, which is now then.
pub(crate) fn due(last: &mut Option<std::time::Instant>) -> bool {
    if last.is_some_and(|t| t.elapsed() < SAY_EVERY) {
        return false;
    }
    *last = Some(std::time::Instant::now());
    true
}

/// `LEGION_DEBUG_TP_ALLOC_FAIL=<n>[:<count>]`: after the load ([`arm`]), the parts of meta
/// buffers number `n` to `n + count - 1` (from 1; `count` 1 if not given) find no memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fail {
    first: u64,
    count: u64,
}

impl Fail {
    pub fn parse(s: &str) -> Option<Self> {
        let (first, count) = s.split_once(':').unwrap_or((s, "1"));
        let first = first.trim().parse().ok().filter(|&n| n > 0)?;
        let count = count.trim().parse().ok().filter(|&n| n > 0)?;
        Some(Self { first, count })
    }

    /// Whether allocation `n` (from 1) fails.
    pub fn at(self, n: u64) -> bool {
        n >= self.first && n - self.first < self.count
    }
}

/// Allocations counted since [`arm`], plus one; 0: not armed.
static COUNTED: AtomicU64 = AtomicU64::new(0);

fn asked() -> Option<Fail> {
    static ASKED: std::sync::OnceLock<Option<Fail>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        let v = std::env::var("LEGION_DEBUG_TP_ALLOC_FAIL").ok()?;
        let f = Fail::parse(&v);
        match f {
            Some(f) => tracing::warn!(?f, "LEGION_DEBUG_TP_ALLOC_FAIL: allocations will fail"),
            None => tracing::warn!("LEGION_DEBUG_TP_ALLOC_FAIL is not <n>[:<count>]: ignored"),
        }
        f
    })
}

/// The load is over: the allocations of `LEGION_DEBUG_TP_ALLOC_FAIL` count from here.
pub(crate) fn arm() {
    if asked().is_some() {
        COUNTED.store(1, Ordering::Relaxed);
    }
}

/// Counts one allocation of a meta buffer's part; whether the debug switch has it fail.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn forced() -> bool {
    if COUNTED.load(Ordering::Relaxed) == 0 {
        return false;
    }
    let n = COUNTED.fetch_add(1, Ordering::Relaxed);
    asked().is_some_and(|f| f.at(n))
}
