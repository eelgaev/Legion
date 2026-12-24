//! Requests the worker has not taken in yet, seen while a step runs (`--pipeline-auto`, #1467): a
//! channel's receiver cannot say whether something waits in it without taking it out. The
//! submitters count what they sent, after sending it, and the worker what it took. More sent than
//! taken: a request waits. A request taken before its sender counted it is no arrival (taken is
//! ahead then), and none is missed: its count comes after it can be taken.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvError, RecvTimeoutError, TryRecvError};
use std::time::Duration;

/// Requests sent to the worker and taken in by it, ever.
#[derive(Debug, Default)]
pub(super) struct Arrivals {
    sent: Arc<AtomicU64>,
    taken: AtomicU64,
}

impl Arrivals {
    /// After a request was sent.
    pub fn sent(&self) {
        self.sent.fetch_add(1, Ordering::AcqRel);
    }

    /// What tells a step begun now that a request waits: the count to watch, and the value it must
    /// pass. On the worker's thread, which takes nothing in while its step runs.
    pub fn watch(&self) -> (Arc<AtomicU64>, u64) {
        (self.sent.clone(), self.taken.load(Ordering::Acquire))
    }
}

/// What the engine loop takes requests from: a channel's receiver, or one that counts.
pub(super) trait Take<T> {
    fn recv(&self) -> Result<T, RecvError>;
    fn try_recv(&self) -> Result<T, TryRecvError>;
    fn recv_timeout(&self, d: Duration) -> Result<T, RecvTimeoutError>;
}

impl<T> Take<T> for Receiver<T> {
    fn recv(&self) -> Result<T, RecvError> {
        Receiver::recv(self)
    }
    fn try_recv(&self) -> Result<T, TryRecvError> {
        Receiver::try_recv(self)
    }
    fn recv_timeout(&self, d: Duration) -> Result<T, RecvTimeoutError> {
        Receiver::recv_timeout(self, d)
    }
}

/// A receiver whose every item taken counts in `arrivals`.
pub(super) struct Counted<T> {
    pub rx: Receiver<T>,
    pub arrivals: Arc<Arrivals>,
}

impl<T> Counted<T> {
    fn count<E>(&self, r: Result<T, E>) -> Result<T, E> {
        if r.is_ok() {
            self.arrivals.taken.fetch_add(1, Ordering::AcqRel);
        }
        r
    }
}

impl<T> Take<T> for Counted<T> {
    fn recv(&self) -> Result<T, RecvError> {
        self.count(self.rx.recv())
    }
    fn try_recv(&self) -> Result<T, TryRecvError> {
        self.count(self.rx.try_recv())
    }
    fn recv_timeout(&self, d: Duration) -> Result<T, RecvTimeoutError> {
        self.count(self.rx.recv_timeout(d))
    }
}

#[cfg(test)]
mod tests;
