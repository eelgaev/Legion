//! llama.cpp's `GET /props` and `GET /slots` (#1395), for front ends that read the context, the
//! sampling defaults and a context meter from a llama.cpp server. Same API-key rule as
//! `/v1/models`. No directory paths: `model_path` is the checkpoint's name only.
//! `chat_template_caps` is llama.cpp's, from the template probe ([`crate::chat_template::caps`]).

use axum::Json;
use axum::extract::State;
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::server::AppState;
use crate::server::error::OpenAiError;

#[derive(Debug, Serialize)]
pub struct SlotEntry {
    pub id: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_ctx: Option<u32>,
    pub is_processing: bool,
    /// The prompt tokens of the running or last request in the slot.
    pub n_prompt_tokens: u32,
}

pub async fn props(State(state): State<AppState>) -> Result<Json<Value>, OpenAiError> {
    let model = state.engine.models().into_iter().next();
    let Some(model) = model else {
        return Ok(Json(json!({ "build_info": build_info() })));
    };
    let alias = state
        .config
        .served_model_names
        .first()
        .cloned()
        .unwrap_or_else(|| model.id.clone());
    let d = state.sampling_defaults(&model.id)?;
    // llama.cpp's names for the defaults the server applies.
    let params = json!({
        "temperature": d.temperature.value,
        "top_k": d.top_k.value,
        "top_p": d.top_p.value,
        "min_p": d.min_p.value,
        "presence_penalty": d.presence_penalty.value,
        "frequency_penalty": d.frequency_penalty.value,
        "repeat_penalty": d.repetition_penalty.value,
    });
    let mut settings = Map::new();
    if let Some(n) = model.context_length {
        settings.insert("n_ctx".into(), n.into());
    }
    settings.insert("params".into(), params);
    let mut out = Map::new();
    out.insert("default_generation_settings".into(), settings.into());
    if let Some(n) = model.max_seqs {
        out.insert("total_slots".into(), n.into());
    }
    out.insert("model_alias".into(), alias.into());
    if let Some(name) = &model.meta.file_name {
        out.insert("model_path".into(), name.clone().into());
    }
    out.insert(
        "modalities".into(),
        json!({ "vision": model.vision, "audio": false }),
    );
    if let Some(t) = &model.meta.chat_template {
        out.insert("chat_template".into(), t.clone().into());
    }
    // llama.cpp's template capabilities, probed at load (#1421); `{}` without a template.
    out.insert(
        "chat_template_caps".into(),
        match &model.meta.template_caps {
            Some(caps) => serde_json::to_value(caps).unwrap_or_else(|_| json!({})),
            None => json!({}),
        },
    );
    if let Some(v) = &model.meta.control_vector {
        out.insert("control_vector".into(), json!(v));
    }
    out.insert("build_info".into(), build_info().into());
    Ok(Json(out.into()))
}

pub async fn slots(State(state): State<AppState>) -> Json<Vec<SlotEntry>> {
    let model = state.engine.models().into_iter().next();
    let n_ctx = model.as_ref().and_then(|m| m.context_length);
    let total = model.and_then(|m| m.max_seqs).unwrap_or(0) as usize;
    Json(
        state
            .stats
            .slots(total)
            .into_iter()
            .enumerate()
            .map(|(id, s)| SlotEntry {
                id,
                n_ctx,
                is_processing: s.request.is_some(),
                n_prompt_tokens: s.n_prompt_tokens,
            })
            .collect(),
    )
}

/// The version and git commit, as `legion --version` names them.
fn build_info() -> String {
    format!("{}-{}", env!("CARGO_PKG_VERSION"), env!("LEGION_GIT_HASH"))
}
