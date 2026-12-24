//! Where the host time inside one lap of a step's front goes ([`super::exec`]'s `step_front` log):
//! marks between the parts of an input fill, each with its microseconds, page faults and context
//! switches (this thread's, `getrusage`), so that a wait, a fault and plain work can be told apart
//! (#1467). Per thread, as each rank of a pair has its own; nothing but a thread-local read while the
//! log is off.

use std::cell::RefCell;
use std::time::Instant;

#[cfg(test)]
mod tests;

/// One part: what it took on this thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mark {
    pub(crate) name: &'static str,
    pub(crate) us: u32,
    /// CPU time of the part (user and system): far below `us` where the thread waited or was
    /// taken off its CPU.
    pub(crate) cpu_us: u32,
    pub(crate) minor_faults: u32,
    pub(crate) major_faults: u32,
    /// Context switches: the thread blocked, and the scheduler took its CPU.
    pub(crate) blocked: u32,
    pub(crate) preempted: u32,
}

#[derive(Clone, Copy)]
struct Usage {
    at: Instant,
    cpu_us: i64,
    minor: i64,
    major: i64,
    blocked: i64,
    preempted: i64,
}

impl Usage {
    fn now() -> Self {
        // SAFETY: a zeroed plain struct the call fills for this thread.
        let u = unsafe {
            let mut u: libc::rusage = std::mem::zeroed();
            libc::getrusage(libc::RUSAGE_THREAD, &mut u);
            u
        };
        let us = |t: libc::timeval| t.tv_sec as i64 * 1_000_000 + t.tv_usec as i64;
        Self {
            at: Instant::now(),
            cpu_us: us(u.ru_utime) + us(u.ru_stime),
            minor: u.ru_minflt as i64,
            major: u.ru_majflt as i64,
            blocked: u.ru_nvcsw as i64,
            preempted: u.ru_nivcsw as i64,
        }
    }
}

thread_local! {
    static ON: RefCell<Option<(Usage, Vec<Mark>)>> = const { RefCell::new(None) };
}

/// Starts marking on this thread.
pub(crate) fn start() {
    ON.with(|on| *on.borrow_mut() = Some((Usage::now(), Vec::with_capacity(16))));
}

/// Ends the part `name` here, where marking is on.
pub(crate) fn mark(name: &'static str) {
    ON.with(|on| {
        if let Some((last, marks)) = on.borrow_mut().as_mut() {
            let now = Usage::now();
            let n = |a: i64, b: i64| (a - b).clamp(0, u32::MAX as i64) as u32;
            marks.push(Mark {
                name,
                us: (now.at - last.at).as_micros().min(u32::MAX as u128) as u32,
                cpu_us: n(now.cpu_us, last.cpu_us),
                minor_faults: n(now.minor, last.minor),
                major_faults: n(now.major, last.major),
                blocked: n(now.blocked, last.blocked),
                preempted: n(now.preempted, last.preempted),
            });
            *last = now;
        }
    });
}

/// Ends marking: the parts since [`start`], if it ran.
pub(crate) fn take() -> Option<Vec<Mark>> {
    ON.with(|on| on.borrow_mut().take()).map(|(_, marks)| marks)
}
