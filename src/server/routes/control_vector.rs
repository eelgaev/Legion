//! `GET` and `POST /v1/control_vector` (admin route, #1442): the control vector's default for
//! requests without a `control_vector` field ([`crate::server::steering`]).

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use serde::Serialize;
use serde_json::Value;

use crate::api::ControlVector;
use crate::engine::model_meta;
use crate::server::AppState;
use crate::server::error::{ApiError, OpenAiError};

#[derive(Debug, Serialize)]
pub struct Setting {
    /// What a request that doesn't say gets, as it would send it itself.
    pub control_vector: ControlVector,
    /// The loaded vector, as `/props` shows it.
    pub vector: model_meta::ControlVector,
}

/// The loaded vector, with the current default.
fn vector(state: &AppState) -> Result<model_meta::ControlVector, ApiError> {
    (state.models().into_iter().next())
        .and_then(|m| m.meta.control_vector.clone())
        .ok_or_else(|| {
            ApiError::invalid("the server has no control vector loaded (--control-vector)")
        })
}

pub async fn get(State(state): State<AppState>) -> Result<Json<Setting>, OpenAiError> {
    let mut vector = vector(&state)?;
    Ok(Json(Setting {
        control_vector: state.steering.snapshot(&mut vector),
        vector,
    }))
}

pub async fn set(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Setting>, OpenAiError> {
    let Json(body) = body?;
    let loaded = vector(&state)?;
    let ask = (body.get("control_vector"))
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .ok_or_else(|| {
            ApiError::invalid_param(
                "control_vector",
                "control_vector must be true, false or a number",
            )
        })?;
    state.steering.set(&loaded, ask)?;
    tracing::info!(
        control_vector = ?ask,
        "control vector: new default for requests without a control_vector field"
    );
    get(State(state)).await
}

#[cfg(test)]
mod tests;
