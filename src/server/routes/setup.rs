//! `GET /v1/setup` (admin route, #1470): the machine, the software and the cleaned command behind a
//! benchmark ([`crate::server::setup`]).

use std::time::Duration;

use axum::Json;
use axum::extract::State;

use crate::server::AppState;
use crate::server::error::{ApiError, OpenAiError};
use crate::server::setup::Setup;

/// How long the other machines of a group get to describe themselves.
const OTHERS_WAIT: Duration = Duration::from_secs(5);

pub async fn setup(State(state): State<AppState>) -> Result<Json<Setup>, OpenAiError> {
    // The driver and sysfs take a moment: off the async threads.
    tokio::task::spawn_blocking(move || {
        let facts = state.setup.get()?;
        let others = state.stats.other_machines(OTHERS_WAIT);
        Some(Setup::collect(facts, &state.engine.stats(), &others))
    })
    .await
    .ok()
    .flatten()
    .map(Json)
    .ok_or_else(|| ApiError::invalid("this server does not know its own setup").into())
}
