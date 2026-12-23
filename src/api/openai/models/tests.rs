use std::sync::Arc;

use serde_json::json;

use super::*;
use crate::engine::ModelInfo;
use crate::engine::model_meta::{EffortLevel, ModelMeta as EngineMeta, Reasoning};

fn info(meta: EngineMeta, vision: bool) -> ModelInfo {
    ModelInfo {
        id: "Qwen4-35B-A3B".into(),
        owned_by: "legion".into(),
        created: 1_700_000_000,
        context_length: Some(65536),
        vision,
        max_seqs: Some(4),
        meta: Arc::new(meta),
        ..Default::default()
    }
}

fn full_meta() -> EngineMeta {
    EngineMeta {
        n_ctx_train: Some(262144),
        n_vocab: Some(248320),
        vocab_type: Some(2),
        n_embd: Some(2048),
        n_params: Some(35_000_000_000),
        size: Some(21_000_000_000),
        ftype: Some(15),
        file_name: Some("Qwen4-35B-A3B-Q4_K_M.gguf".into()),
        chat_template: Some("{{ messages }}".into()),
        template_caps: None,
        reasoning: qwen4_reasoning(),
        control_vector: None,
    }
}

/// Qwen4-35B-A3B's: its own low, high and xhigh, `off`, high by default.
fn qwen4_reasoning() -> Reasoning {
    let level = |name: &str, supported: bool| EffortLevel {
        name: name.into(),
        supported,
        maps_to: None,
        by_engine: false,
    };
    Reasoning {
        thinking: true,
        effort: true,
        levels: vec![
            level("low", true),
            level("medium", false),
            level("high", true),
            level("xhigh", true),
            level("max", false),
            level("off", true),
        ],
        default: Some("high".into()),
    }
}

#[test]
fn every_field_serialises() {
    let v = serde_json::to_value(Model::from(info(full_meta(), true))).unwrap();
    assert_eq!(
        v,
        json!({
            "id": "Qwen4-35B-A3B",
            "object": "model",
            "created": 1_700_000_000u64,
            "owned_by": "legion",
            "capabilities": {
                "image_input": {"supported": true},
                "thinking": {
                    "supported": true,
                    "types": {"enabled": {"supported": true}, "adaptive": {"supported": true}}
                },
                "effort": {
                    "supported": true,
                    "low": {"supported": true},
                    "medium": {"supported": false},
                    "high": {"supported": true},
                    "xhigh": {"supported": true},
                    "max": {"supported": false},
                    "off": {"supported": true},
                    "default": "high"
                },
                "control_vector": {"supported": false}
            },
            "max_model_len": 65536,
            "context_length": 65536,
            "root": "Qwen4-35B-A3B-Q4_K_M.gguf",
            "parent": null,
            "permission": [{
                "id": "modelperm-Qwen4-35B-A3B",
                "object": "model_permission",
                "created": 1_700_000_000u64,
                "allow_create_engine": false,
                "allow_sampling": true,
                "allow_logprobs": true,
                "allow_search_indices": false,
                "allow_view": true,
                "allow_fine_tuning": false,
                "organization": "*",
                "group": null,
                "is_blocking": false
            }],
            "architecture": {
                "input_modalities": ["text", "image"],
                "output_modalities": ["text"]
            },
            "meta": {
                "n_ctx": 65536,
                "n_ctx_train": 262144,
                "n_vocab": 248320,
                "vocab_type": 2,
                "n_embd": 2048,
                "n_params": 35_000_000_000u64,
                "size": 21_000_000_000u64,
                "ftype": 15
            }
        })
    );
}

#[test]
fn unknown_meta_is_left_out() {
    let mut m = info(EngineMeta::default(), false);
    m.context_length = None;
    let v = serde_json::to_value(Model::from(m)).unwrap();
    assert!(v.get("max_model_len").is_none());
    assert!(v.get("context_length").is_none());
    assert_eq!(v["meta"], json!({}));
    // No checkpoint name: the root is the model id.
    assert_eq!(v["root"], "Qwen4-35B-A3B");
    assert_eq!(v["parent"], serde_json::Value::Null);
    assert_eq!(v["architecture"]["input_modalities"], json!(["text"]));
    assert_eq!(
        v["capabilities"]["image_input"],
        json!({"supported": false})
    );
    assert_eq!(v["capabilities"]["thinking"]["supported"], false);
    assert_eq!(v["capabilities"]["effort"]["supported"], false);
    assert_eq!(
        v["capabilities"]["effort"]["max"],
        json!({"supported": false})
    );
}

#[test]
fn a_renamed_entry_keeps_the_root_and_renames_the_permission() {
    let m = Model::from(info(full_meta(), false)).renamed("alias");
    assert_eq!(m.id, "alias");
    assert_eq!(m.root, "Qwen4-35B-A3B-Q4_K_M.gguf");
    assert_eq!(m.permission[0].id, "modelperm-alias");
    assert_eq!(m.max_model_len, Some(65536));
}

#[test]
fn another_servers_entry_still_parses() {
    // Clients deserialise other servers' lists too: the new fields are optional.
    let m: Model = serde_json::from_value(json!({
        "id": "m", "object": "model", "created": 0, "owned_by": "x"
    }))
    .unwrap();
    assert_eq!(m.max_model_len, None);
    assert_eq!(m.meta, ModelMeta::default());
}

#[test]
fn a_control_vector_is_a_capability() {
    let vector = crate::engine::model_meta::ControlVector {
        fixed: false,
        file: "style.gguf".into(),
        mode: "project".into(),
        scale: 0.8,
        default: "off".into(),
        layers: [8, 31],
    };
    let info = |control_vector| crate::engine::ModelInfo {
        id: "m".into(),
        meta: std::sync::Arc::new(EngineMeta {
            control_vector,
            ..Default::default()
        }),
        ..Default::default()
    };
    let json = |m: crate::engine::ModelInfo| serde_json::to_value(Model::from(m)).unwrap();
    let shown = |m| json(m)["capabilities"]["control_vector"].clone();
    assert_eq!(shown(info(None)), json!({"supported": false}));
    // One in the weights: clients have nothing to switch.
    let fixed = crate::engine::model_meta::ControlVector {
        fixed: true,
        default: "on".into(),
        ..vector.clone()
    };
    assert_eq!(
        shown(info(Some(fixed.clone()))),
        json!({"supported": true, "default": "on", "fixed": true})
    );
    assert_eq!(json!(fixed)["fixed"], true);
    assert!(json!(vector).get("fixed").is_none());
    // The default a client gets without the field, and no name or file.
    let entry = json(info(Some(vector)));
    assert_eq!(
        entry["capabilities"]["control_vector"],
        json!({"supported": true, "default": "off"})
    );
    assert!(entry.get("control_vector").is_none());
    assert!(!entry.to_string().contains("style.gguf"));
}
