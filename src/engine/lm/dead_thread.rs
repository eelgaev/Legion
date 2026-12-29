//! The end of an engine whose worker thread panicked (#1496): its open and queued requests get an
//! error, [`crate::engine::Engine::stopped`] says why (so `/health` answers 503 and the server
//! ends with status 1), and new requests are refused.

use std::any::Any;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};

use futures::Stream;
use tokio::sync::mpsc::UnboundedReceiver;

use crate::engine::TokenEvent;

/// Why the worker thread ended before its engine did.
pub(super) type Died = Arc<OnceLock<String>>;

/// Records the worker's `panic`.
pub(super) fn record(died: &Died, panic: &(dyn Any + Send)) {
    let said = (panic.downcast_ref::<&str>().copied())
        .or_else(|| panic.downcast_ref::<String>().map(|s| &s[..]))
        .unwrap_or("no message");
    tracing::error!("the model thread panicked, the server has to restart: {said}");
    let _ = died.set(format!("the model thread panicked: {said}"));
}

/// A request's events. One that the worker leaves without an end (it died) ends with an error.
pub(super) struct Reply {
    rx: UnboundedReceiver<TokenEvent>,
    ended: bool,
    died: Died,
}

impl Reply {
    pub(super) fn new(rx: UnboundedReceiver<TokenEvent>, died: Died) -> Self {
        Self {
            rx,
            ended: false,
            died,
        }
    }
}

impl Stream for Reply {
    type Item = TokenEvent;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<TokenEvent>> {
        let event = std::task::ready!(self.rx.poll_recv(cx));
        let ended = self.ended;
        match &event {
            Some(TokenEvent::Finished { .. } | TokenEvent::Error(_)) | None => self.ended = true,
            Some(_) => {}
        }
        Poll::Ready(event.or_else(|| {
            // The sequences go before the reason is known: then without it.
            let why = || match self.died.get() {
                Some(why) => format!("the request was not finished: {why}"),
                None => "the request was not finished: the model thread stopped".into(),
            };
            (!ended).then(|| TokenEvent::Error(why()))
        }))
    }
}

#[cfg(test)]
mod tests;
