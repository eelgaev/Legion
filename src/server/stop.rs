//! The end of a server whose engine stopped for good ([`Engine::stopped`]): `/health` says 503,
//! and a few seconds later the process ends with status 1.

use std::sync::Arc;
use std::time::Duration;

use crate::engine::Engine;

const EVERY: Duration = Duration::from_millis(250);
/// The running requests get their errors in this time, and `/health` its 503.
const GRACE: Duration = Duration::from_secs(5);
/// How long the process may take to free everything after that. A GPU that no longer answers
/// would hold it forever.
const FREE: Duration = Duration::from_secs(10);

/// Resolves [`GRACE`] after `engine` stopped, with the reason. The process ends within [`FREE`]
/// from then on, whatever its threads wait for.
pub(super) async fn stopped(engine: Arc<dyn Engine>) -> String {
    let why = loop {
        if let Some(why) = engine.stopped() {
            break why;
        }
        tokio::time::sleep(EVERY).await;
    };
    tracing::error!("the server ends in {GRACE:?} with status 1: {why}");
    std::thread::spawn(|| {
        std::thread::sleep(GRACE + FREE);
        // SAFETY: ends the process at once; no exit handler runs (CUDA's might wait for the GPU).
        unsafe { libc::_exit(1) }
    });
    tokio::time::sleep(GRACE).await;
    why
}

#[cfg(test)]
mod tests;
