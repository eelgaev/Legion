//! A control connection to a rank that runs on another thread of this process (tensor
//! parallelism over the two GPUs of a pair, `--tp-per-gpu`, #691): [`super::Link`]'s requests
//! and replies over channels, in order, without encoding them.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::{Reply, Request};

/// How long a waiting side polls before it blocks: the next request (or reply) of a decode
/// loop usually comes within this, and a blocked thread takes longer to wake.
const SPIN: Duration = Duration::from_micros(200);

/// Receives from `rx`, polling for up to [`SPIN`] before blocking. `None`: the other end is gone,
/// or nothing came before `until`.
fn recv<T>(rx: &mpsc::Receiver<T>, until: Option<Instant>) -> Option<T> {
    let t0 = Instant::now();
    loop {
        match rx.try_recv() {
            Ok(v) => return Some(v),
            Err(mpsc::TryRecvError::Disconnected) => return None,
            Err(mpsc::TryRecvError::Empty) if t0.elapsed() < SPIN => std::hint::spin_loop(),
            Err(mpsc::TryRecvError::Empty) => {
                return match until {
                    Some(t) => rx.recv_timeout(t.saturating_duration_since(t0)).ok(),
                    None => rx.recv().ok(),
                };
            }
        }
    }
}

/// The leading rank's end.
pub struct LocalLink {
    tx: Option<mpsc::Sender<Request>>,
    rx: mpsc::Receiver<Reply>,
    /// Replies not read yet.
    pending: usize,
}

/// The following rank's end: answer the requests with [`Self::serve`].
pub struct LocalServe {
    rx: mpsc::Receiver<Request>,
    tx: mpsc::Sender<Reply>,
}

/// A connected pair of ends.
pub fn local_link() -> (LocalLink, LocalServe) {
    let (req_tx, req_rx) = mpsc::channel();
    let (rep_tx, rep_rx) = mpsc::channel();
    (
        LocalLink {
            tx: Some(req_tx),
            rx: rep_rx,
            pending: 0,
        },
        LocalServe {
            rx: req_rx,
            tx: rep_tx,
        },
    )
}

impl LocalLink {
    /// Queues `req`; its reply is read by a later [`Self::wait`].
    pub fn send(&mut self, req: Request) -> Result<(), String> {
        let tx = self.tx.as_ref().ok_or("the rank's link is closed")?;
        tx.send(req).map_err(|_| "the rank stopped".to_string())?;
        self.pending += 1;
        Ok(())
    }

    /// Reads every reply still owed and returns the last one; an error reply (of any of them)
    /// is the error.
    pub fn wait(&mut self) -> Result<Reply, String> {
        self.drain(0, None)?
            .ok_or_else(|| "no request to wait for".into())
    }

    /// Reads the replies owed but the last `left` (the requests sent last, which the rank may
    /// still run): nothing when no more are owed. An error reply among them is the error.
    pub fn wait_older(&mut self, left: usize) -> Result<(), String> {
        self.drain(left, None).map(|_| ())
    }

    /// Reads the replies owed until `left` are, and returns the last one read. One that does not
    /// come before `until` is an error, and stays owed.
    fn drain(&mut self, left: usize, until: Option<Instant>) -> Result<Option<Reply>, String> {
        let mut last = None;
        let mut err = None;
        while self.pending > left {
            let r = recv(&self.rx, until).ok_or("the rank stopped, or does not answer")?;
            self.pending -= 1;
            match r {
                Reply::Error(e) => err = err.or(Some(e)),
                r => last = Some(r),
            }
        }
        match err {
            Some(e) => Err(e),
            None => Ok(last),
        }
    }

    /// Sends `req` and waits for its reply (and every one before).
    pub fn call(&mut self, req: Request) -> Result<Reply, String> {
        self.send(req)?;
        self.wait()
    }

    /// [`Self::call`] that waits at most `limit` for the replies. After an error [`Self::owed`]
    /// says whether the rank answered: 0, it did, with an error.
    pub fn call_within(&mut self, req: Request, limit: Duration) -> Result<Reply, String> {
        self.send(req)?;
        self.drain(0, Some(Instant::now() + limit))?
            .ok_or_else(|| "no request to wait for".into())
    }

    /// Replies still owed.
    pub fn owed(&self) -> usize {
        self.pending
    }
}

impl LocalServe {
    /// Answers the requests with `handle`, in order, until the leading end drops.
    pub fn serve(self, handle: &mut impl FnMut(Request) -> Reply) {
        while let Some(req) = recv(&self.rx, None) {
            if self.tx.send(handle(req)).is_err() {
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests;
