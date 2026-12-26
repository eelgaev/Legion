//! For tests of two ranks: where each one is, and a limit on how long none gets on. Ranks that wait for
//! each other for good fail with the place each waits at (step, pair of GPUs, sum), a run that is only
//! slow says that it still got on.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::PairSum;

/// No rank got on for this long: they are stuck.
const STUCK: Duration = Duration::from_secs(60);
/// A run that gets on may take this long.
const SLOW: Duration = Duration::from_secs(900);

/// Where the ranks of a [`PairSum`] are.
#[derive(Default)]
pub(crate) struct Trace {
    /// Per rank: the steps and draft passes it has begun and ended.
    begun: [AtomicU64; 2],
    ended: [AtomicU64; 2],
    /// Per rank: what it runs.
    now: [Mutex<Option<&'static str>>; 2],
    /// Per rank: the message it waits for on this pair (0: none).
    pub(super) waits: [AtomicU64; 2],
}

/// Rank `.1` runs a step or pass until this is dropped.
pub(crate) struct At(Arc<PairSum>, usize);

impl At {
    pub fn new(sum: Arc<PairSum>, rank: usize, what: &'static str) -> Self {
        sum.trace.begun[rank].fetch_add(1, Ordering::Relaxed);
        *sum.trace.now[rank].lock().unwrap() = Some(what);
        Self(sum, rank)
    }
}

impl Drop for At {
    fn drop(&mut self) {
        let t = &self.0.trace;
        t.ended[self.1].fetch_add(1, Ordering::Relaxed);
        *t.now[self.1].lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// Every count that moves while a rank gets on.
fn counts(sum: &PairSum) -> Vec<u64> {
    let get = |a: &[AtomicU64; 2]| [0, 1].map(|r| a[r].load(Ordering::Acquire));
    let mut out = [get(&sum.trace.begun), get(&sum.trace.ended)].concat();
    for p in 0..sum.pairs() {
        out.extend(get(&sum.pair(p).sent));
        out.extend(get(&sum.pair(p).queued));
    }
    out
}

/// Where each rank is.
pub(crate) fn place(sum: &PairSum) -> String {
    let mut out = String::new();
    for rank in 0..2 {
        let what = *sum.trace.now[rank]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let n = sum.trace.begun[rank].load(Ordering::Acquire);
        out += &match what {
            Some(what) => format!("\n  rank {rank}: in run {n}, a {what}"),
            None => format!("\n  rank {rank}: between runs, after run {n}"),
        };
        for p in 0..sum.pairs() {
            let s = sum.pair(p);
            let queued = s.queued[rank].load(Ordering::Acquire);
            out += &match s.trace.waits[rank].load(Ordering::Acquire) {
                0 => format!("; stage {p}: {queued} sums begun, waits for none"),
                v => format!("; stage {p}: WAITS in sum {queued} for message {v}"),
            };
        }
    }
    out
}

/// Waits for `done`, or fails: no rank of `sum` got on for [`STUCK`], or all of it took [`SLOW`].
/// Without a sum (one rank) only the second.
pub(crate) fn wait(sum: Option<&PairSum>, done: impl Fn() -> bool) -> Result<(), String> {
    limited(sum, done, STUCK, SLOW)
}

pub(super) fn limited(
    sum: Option<&PairSum>,
    done: impl Fn() -> bool,
    stuck: Duration,
    slow: Duration,
) -> Result<(), String> {
    let start = Instant::now();
    let (mut last, mut since) = (sum.map(counts), start);
    while !done() {
        std::thread::sleep(Duration::from_millis(5));
        let now = sum.map(counts);
        if now != last {
            (last, since) = (now, Instant::now());
        }
        let at = sum.map(place).unwrap_or_default();
        let why = if sum.is_some() && since.elapsed() > stuck {
            format!("STUCK: neither rank got on for {stuck:?}{at}")
        } else if start.elapsed() > slow {
            format!(
                "SLOW: not done after {slow:?}, last moved {:?} ago{at}",
                since.elapsed()
            )
        } else {
            continue;
        };
        // Whoever waits for the other rank stops.
        if let Some(s) = sum {
            s.abort("the test gave up");
        }
        return Err(why);
    }
    Ok(())
}
