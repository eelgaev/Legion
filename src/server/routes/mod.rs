pub mod chat;
pub mod completions;
pub mod control_vector;
pub mod count_tokens;
pub mod health;
pub mod messages;
pub mod metrics;
pub mod models;
pub mod props;
pub mod responses;
pub mod setup;
pub mod stats;
pub mod webui;

use axum::Router;
use axum::response::sse::Event;
use axum::routing::{get, post};
use serde::Serialize;

use super::AppState;

/// The admin routes (#1406): the live dashboard's data and logs. They take an `--admin-key`
/// (a chat `--api-key` gets 403), or without one answer loopback callers only
/// (`middleware/auth.rs`). A new operator route (stats, logs, controls) goes in this list.
pub const ADMIN_PATHS: [&str; 5] = [
    "/v1/stats",
    "/v1/stats/stream",
    "/v1/logs/stream",
    "/v1/setup",
    "/v1/control_vector",
];

/// True for an [`ADMIN_PATHS`] path.
pub fn is_admin_path(path: &str) -> bool {
    ADMIN_PATHS.contains(&path)
}

/// Every route, one line each. A new endpoint gets its own file in this directory.
pub fn router(state: &AppState) -> Router<AppState> {
    let router = Router::new()
        .route("/health", get(health::health))
        .route("/metrics", get(metrics::metrics))
        .route("/v1/models", get(models::list))
        // llama.cpp's alias; LLM proxies (simple-llm-proxy) discover models here.
        .route("/models", get(models::list))
        .route("/v1/models/{id}", get(models::get))
        // llama.cpp's server info and per-slot state (#1395).
        .route("/props", get(props::props))
        .route("/slots", get(props::slots))
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route("/v1/completions", post(completions::completions))
        .route("/v1/messages", post(messages::messages))
        .route(
            "/v1/messages/count_tokens",
            post(count_tokens::count_tokens),
        )
        .route("/v1/responses", post(responses::responses))
        // The live dashboard (`legion top`, #1198): admin routes (`ADMIN_PATHS`).
        .route("/v1/stats", get(stats::stats))
        .route("/v1/stats/stream", get(stats::stats_stream))
        .route("/v1/logs/stream", get(stats::logs_stream))
        // What `legion bench --submit` writes about this server (#1470): an admin route.
        .route("/v1/setup", get(setup::setup))
        // The control vector's default for requests that don't say (#1442): an admin route.
        .route(
            "/v1/control_vector",
            get(control_vector::get).post(control_vector::set),
        );
    // Optional route groups, mounted by config.
    if state.config.webui {
        router.merge(webui::router())
    } else {
        router
    }
}

pub(crate) fn json_event(value: &impl Serialize) -> Event {
    Event::default()
        .json_data(value)
        .expect("API types always serialize")
}
