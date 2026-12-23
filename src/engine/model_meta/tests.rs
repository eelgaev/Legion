use std::path::Path;

use super::*;
use crate::ggml::types;
use crate::gguf::{GgufWriter, Value};

/// A tiny GGUF with the keys `/v1/models`' meta reads and two F32 tensors (8 + 4 elements).
fn write(path: &Path, keys: &[(&str, Value)]) {
    let mut w = GgufWriter::new();
    for (k, v) in keys {
        w.set(k, v).unwrap();
    }
    w.add_tensor("token_embd.weight", types::F32, &[4, 2], &[0u8; 32])
        .unwrap();
    w.add_tensor("output_norm.weight", types::F32, &[4], &[0u8; 16])
        .unwrap();
    w.write(path).unwrap();
}

#[test]
fn reads_every_field_from_a_gguf() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("Tiny-Q4_K_M.gguf");
    write(
        &path,
        &[
            ("general.architecture", Value::String("qwen3".into())),
            ("general.file_type", Value::U32(15)),
            ("qwen3.context_length", Value::U32(40960)),
            ("qwen3.embedding_length", Value::U32(4)),
            ("tokenizer.ggml.model", Value::String("gpt2".into())),
        ],
    );
    let g = GgufFile::open(&path).unwrap();
    let m = ModelMeta::from_gguf(&g, &path, Some(151936));
    assert_eq!(
        m,
        ModelMeta {
            n_ctx_train: Some(40960),
            n_vocab: Some(151936),
            vocab_type: Some(2),
            n_embd: Some(4),
            n_params: Some(12),
            size: Some(48),
            ftype: Some(15),
            file_name: Some("Tiny-Q4_K_M.gguf".into()),
            chat_template: None,
            template_caps: None,
            reasoning: Default::default(),
            control_vector: None,
        }
    );
}

#[test]
fn unknown_fields_stay_none() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bare.gguf");
    write(&path, &[]);
    let g = GgufFile::open(&path).unwrap();
    let m = ModelMeta::from_gguf(&g, &path, None);
    assert_eq!(m.n_ctx_train, None);
    assert_eq!(m.n_vocab, None);
    assert_eq!(m.vocab_type, None);
    assert_eq!(m.n_embd, None);
    assert_eq!(m.ftype, None);
    // The tensors are always there to count.
    assert_eq!(m.n_params, Some(12));
    assert_eq!(m.size, Some(48));
}

#[test]
fn a_zero_context_is_unknown() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("zero.gguf");
    write(
        &path,
        &[
            ("general.architecture", Value::String("llama".into())),
            ("llama.context_length", Value::U32(0)),
        ],
    );
    let g = GgufFile::open(&path).unwrap();
    assert_eq!(ModelMeta::from_gguf(&g, &path, Some(0)).n_ctx_train, None);
    assert_eq!(ModelMeta::from_gguf(&g, &path, Some(0)).n_vocab, None);
}

#[test]
fn vocab_types_match_llama_cpp() {
    assert_eq!(vocab_type("llama"), Some(1));
    assert_eq!(vocab_type("gpt2"), Some(2));
    assert_eq!(vocab_type("gemma4"), Some(2));
    assert_eq!(vocab_type("bert"), Some(3));
    assert_eq!(vocab_type("t5"), Some(4));
    assert_eq!(vocab_type("rwkv"), Some(5));
    assert_eq!(vocab_type("plamo2"), Some(6));
    assert_eq!(vocab_type("plamo3"), Some(8));
    assert_eq!(vocab_type("no_vocab"), Some(0));
    assert_eq!(vocab_type("something-new"), None);
}

#[test]
fn file_name_drops_the_directories() {
    assert_eq!(
        file_name(Path::new("models/org/Model-00001-of-00004.gguf")).as_deref(),
        Some("Model-00001-of-00004.gguf")
    );
    // A safetensors checkpoint directory: its own name, trailing slash or not.
    assert_eq!(
        file_name(Path::new("models/org/Model-NVFP4/")).as_deref(),
        Some("Model-NVFP4")
    );
    assert_eq!(file_name(Path::new("/")), None);
}
