use super::AppState;
use axum::{Json, extract::State, http::StatusCode};
use serde_json::{Value, json};

pub async fn health(State(state): State<AppState>) -> (StatusCode, Json<Value>) {
    let stopped = state.engine.stopped();
    let models = state
        .engine
        .models()
        .into_iter()
        .map(|m| m.id)
        .collect::<Vec<_>>();
    let mut body = json!({
        "status": if stopped.is_none() { "ok" } else { "stopped" },
        "version": env!("CARGO_PKG_VERSION"),
        "git": env!("LEGION_GIT_HASH"),
        "models": models,
        "conv_tier": state.engine.conv_stats(),
    });
    match stopped {
        None => (StatusCode::OK, Json(body)),
        Some(why) => {
            body["error"] = why.into();
            (StatusCode::SERVICE_UNAVAILABLE, Json(body))
        }
    }
}
