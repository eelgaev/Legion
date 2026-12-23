//! `/v1/models` entries (#1395): OpenAI's four fields, vLLM / SGLang's ModelCard (`root`,
//! `parent`, `max_model_len`, vLLM's `permission`), llama.cpp's `context_length`,
//! `architecture` and `meta`. Unknown values are left out, never guessed. `capabilities` is
//! Anthropic's Models API tree (#1421).

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::engine::model_meta::{ControlVector, EffortLevel, Reasoning};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
    /// Anthropic's Models API `capabilities` ([`capabilities`]): `image_input`, `thinking`,
    /// `effort` and Legion's `control_vector`, `{"supported": bool}` at every leaf. OpenAI clients ignore unknown fields.
    #[serde(default)]
    pub capabilities: serde_json::Value,
    /// The per-sequence context (vLLM, SGLang, Atlas).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_model_len: Option<u32>,
    /// The same value, under llama.cpp router mode's (and OpenRouter's) name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u32>,
    /// vLLM / SGLang: the checkpoint's name (never a path) or the model id.
    #[serde(default)]
    pub root: String,
    /// vLLM / SGLang list LoRA adapters under their base model here; always `null`.
    #[serde(default)]
    pub parent: Option<String>,
    /// vLLM's (legacy OpenAI) permission list: one default entry.
    #[serde(default)]
    pub permission: Vec<ModelPermission>,
    /// What goes in and out (llama.cpp, Strata).
    #[serde(default)]
    pub architecture: Architecture,
    /// llama.cpp's single-model server fields.
    #[serde(default)]
    pub meta: ModelMeta,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Architecture {
    pub input_modalities: Vec<String>,
    pub output_modalities: Vec<String>,
}

/// llama.cpp's `meta` object. Each field is left out when unknown.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelMeta {
    /// The per-sequence context, as `max_model_len` (llama.cpp's slot `n_ctx`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_ctx: Option<u32>,
    /// The model's native context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_ctx_train: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_vocab: Option<u64>,
    /// llama.cpp's `llama_vocab_type` (1 SPM, 2 BPE, 3 WPM, 4 UGM, 5 RWKV).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_type: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_embd: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_params: Option<u64>,
    /// Bytes of weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    /// GGUF `general.file_type`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ftype: Option<u64>,
}

/// vLLM's `ModelPermission`, with its defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelPermission {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub allow_create_engine: bool,
    pub allow_sampling: bool,
    pub allow_logprobs: bool,
    pub allow_search_indices: bool,
    pub allow_view: bool,
    pub allow_fine_tuning: bool,
    pub organization: String,
    pub group: Option<String>,
    pub is_blocking: bool,
}

impl ModelPermission {
    pub fn default_for(id: &str, created: u64) -> Self {
        Self {
            id: format!("modelperm-{id}"),
            object: "model_permission".into(),
            created,
            allow_create_engine: false,
            allow_sampling: true,
            allow_logprobs: true,
            allow_search_indices: false,
            allow_view: true,
            allow_fine_tuning: false,
            organization: "*".into(),
            group: None,
            is_blocking: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelList {
    pub object: String,
    pub data: Vec<Model>,
}

impl Model {
    /// The same entry under another id (`--served-model-name`): the permission follows the id;
    /// `root` stays the checkpoint's.
    pub fn renamed(&self, id: &str) -> Self {
        Self {
            id: id.to_string(),
            permission: vec![ModelPermission::default_for(id, self.created)],
            ..self.clone()
        }
    }
}

impl From<crate::engine::ModelInfo> for Model {
    fn from(m: crate::engine::ModelInfo) -> Self {
        let input = if m.vision {
            vec!["text".into(), "image".into()]
        } else {
            vec!["text".into()]
        };
        Self {
            root: m.meta.file_name.clone().unwrap_or_else(|| m.id.clone()),
            parent: None,
            permission: vec![ModelPermission::default_for(&m.id, m.created)],
            max_model_len: m.context_length,
            context_length: m.context_length,
            architecture: Architecture {
                input_modalities: input,
                output_modalities: vec!["text".into()],
            },
            meta: ModelMeta {
                n_ctx: m.context_length,
                n_ctx_train: m.meta.n_ctx_train,
                n_vocab: m.meta.n_vocab,
                vocab_type: m.meta.vocab_type,
                n_embd: m.meta.n_embd,
                n_params: m.meta.n_params,
                size: m.meta.size,
                ftype: m.meta.ftype,
            },
            id: m.id,
            object: "model".into(),
            created: m.created,
            owned_by: m.owned_by,
            capabilities: capabilities(m.vision, &m.meta.reasoning, m.meta.control_vector.as_ref()),
        }
    }
}

/// Anthropic's `capabilities` tree for a model that takes images (`vision`) and reasons as
/// `r` says: `thinking.types.enabled` is a thinking budget, `adaptive` the model's own length;
/// `effort` has a leaf per level, `maps_to` on one that renders like another, the template's
/// own `none` / `minimal` and `off` after them, and the level a request without one runs at
/// as `default`. `enforced_by: "engine"` on an `off` the template does not have.
pub fn capabilities(
    vision: bool,
    r: &Reasoning,
    vector: Option<&ControlVector>,
) -> serde_json::Value {
    let supported = |b: bool| json!({ "supported": b });
    let mut effort = serde_json::Map::new();
    effort.insert("supported".into(), r.effort.into());
    let levels = if r.levels.is_empty() {
        ["low", "medium", "high", "xhigh", "max", "off"]
            .map(|name| EffortLevel {
                name: name.into(),
                supported: false,
                maps_to: None,
                by_engine: false,
            })
            .to_vec()
    } else {
        r.levels.clone()
    };
    for l in levels {
        let mut leaf = serde_json::Map::new();
        leaf.insert("supported".into(), l.supported.into());
        if let Some(to) = l.maps_to {
            leaf.insert("maps_to".into(), to.into());
        }
        if l.by_engine {
            leaf.insert("enforced_by".into(), "engine".into());
        }
        effort.insert(l.name, leaf.into());
    }
    if let Some(d) = &r.default {
        effort.insert("default".into(), d.clone().into());
    }
    json!({
        "image_input": supported(vision),
        "thinking": {
            "supported": r.thinking,
            "types": {
                "enabled": supported(r.thinking),
                "adaptive": supported(r.thinking),
            },
        },
        "effort": effort,
        // Legion's: what a request without `control_vector` gets is the `default`.
        "control_vector": match vector {
            // `fixed` only for a vector no request can turn off.
            Some(v) if v.fixed => json!({ "supported": true, "default": v.default, "fixed": true }),
            Some(v) => json!({ "supported": true, "default": v.default }),
            None => supported(false),
        },
    })
}

#[cfg(test)]
mod tests;
