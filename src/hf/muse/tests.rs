//! Meta's Muse Glimmer NVFP4 package on a tiny synthetic checkpoint: the GGUF names, the
//! metadata, the RoPE row order of the NVFP4 queries and keys, the norms' `+ 1` and the made-up
//! QK norms.

use std::path::Path;

use serde_json::{Value as Json, json};

use super::*;
use crate::ggml::types;
use crate::gguf::{GgufFile, Recipe};

const H: usize = 64;
const N_HEAD: usize = 2;
const N_KV: usize = 1;
const HD: usize = 32;
const FF: usize = 64;
const VOCAB: usize = 4;
const LAYERS: usize = 2;
const QK_SCALE: f32 = 3.87;

/// `(name, dtype, shape, bytes)`.
type T = (String, &'static str, Vec<usize>, Vec<u8>);

fn f32_bytes(v: f32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

fn bf16_fill(n: usize, v: f32) -> Vec<u8> {
    let b = crate::hf::nvfp4::f32_to_bf16(v).to_le_bytes();
    (0..n).flat_map(|_| b).collect()
}

/// A ModelOpt NVFP4 weight `[rows, k]` whose row `r` has every code byte and every block-scale
/// byte `r`, so a row's source can be read off the repacked tensor.
fn nvfp4(t: &mut Vec<T>, base: &str, rows: usize, k: usize, input_scale: bool) {
    let w = (0..rows).flat_map(|r| vec![r as u8; k / 2]).collect();
    let s = (0..rows).flat_map(|r| vec![r as u8; k / 16]).collect();
    t.push((format!("{base}.weight"), "U8", vec![rows, k / 2], w));
    t.push((
        format!("{base}.weight_scale"),
        "F8_E4M3",
        vec![rows, k / 16],
        s,
    ));
    t.push((
        format!("{base}.weight_scale_2"),
        "F32",
        vec![1],
        f32_bytes(0.5),
    ));
    if input_scale {
        t.push((format!("{base}.input_scale"), "F32", vec![], f32_bytes(2.0)));
    }
}

fn write_safetensors(path: &Path, tensors: &[T]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let at = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.clone(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [at, data.len()]}),
        );
    }
    let h = serde_json::to_vec(&Json::Object(header)).unwrap();
    let mut file = (h.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&h);
    file.extend_from_slice(&data);
    std::fs::write(path, file).unwrap();
}

/// A two-layer checkpoint laid out as Meta's NVFP4 package (`model.language_model.*`,
/// `lm_head`, every projection NVFP4, the MLP's with static input scales).
fn checkpoint(dir: &Path) {
    let lm = "model.language_model.";
    let mut t: Vec<T> = Vec::new();
    nvfp4(&mut t, &format!("{lm}embed_tokens"), VOCAB, H, false);
    nvfp4(&mut t, "lm_head", VOCAB, H, false);
    t.push((
        format!("{lm}norm.weight"),
        "BF16",
        vec![H],
        bf16_fill(H, 0.25),
    ));
    let mut layers = serde_json::Map::new();
    for il in 0..LAYERS {
        let p = |s: &str| format!("{lm}layers.{il}.{s}");
        for (name, rows, k) in [
            ("self_attn.q_proj", N_HEAD * HD, H),
            ("self_attn.k_proj", N_KV * HD, H),
            ("self_attn.v_proj", N_KV * HD, H),
            ("self_attn.gate_proj", N_HEAD * HD, H),
            ("self_attn.o_proj", H, N_HEAD * HD),
        ] {
            nvfp4(&mut t, &p(name), rows, k, false);
            layers.insert(
                p(name),
                json!({"quant_algo": "W4A16_NVFP4", "group_size": 16}),
            );
        }
        for (name, rows, k) in [
            ("mlp.gate_proj", FF, H),
            ("mlp.up_proj", FF, H),
            ("mlp.down_proj", H, FF),
        ] {
            nvfp4(&mut t, &p(name), rows, k, true);
            layers.insert(p(name), json!({"quant_algo": "NVFP4", "group_size": 16}));
        }
        for (_, h) in LAYER_NORMS {
            t.push((
                p(&format!("{h}.weight")),
                "BF16",
                vec![H],
                bf16_fill(H, 0.25),
            ));
        }
    }
    for m in ["model.language_model.embed_tokens", "lm_head"] {
        layers.insert(
            m.into(),
            json!({"quant_algo": "W4A16_NVFP4", "group_size": 16}),
        );
    }
    write_safetensors(&dir.join("model.safetensors"), &t);
    let config = json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "bos_token_id": 2, "eos_token_id": 3,
            "final_logit_softcapping": 20.0, "head_dim": HD, "hidden_size": H,
            "intermediate_size": FF, "layer_types": ["sliding_attention", "full_attention"],
            "max_position_embeddings": 1048576, "num_attention_heads": N_HEAD,
            "num_hidden_layers": LAYERS, "num_key_value_heads": N_KV,
            "output_multiplier": 0.25, "qk_scale_factor": QK_SCALE, "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 2048, "vocab_size": VOCAB
        },
        "quantization_config": {
            "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
            "quantized_layers": layers
        }
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let tok = json!({
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
        "added_tokens": [
            {"id": 2, "content": "<|begin_of_text|>", "special": true},
            {"id": 3, "content": "<|eot|>", "special": true}
        ],
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                     {"Sequence": {"id": "A", "type_id": 0}},
                     {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 1}},
                     {"Sequence": {"id": "B", "type_id": 1}}]
        }
    });
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    let tc = json!({"bos_token": "<|begin_of_text|>", "eos_token": "<|eot|>"});
    std::fs::write(dir.join("tokenizer_config.json"), tc.to_string()).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), "{{ messages }}").unwrap();
}

fn computed(g: &GgufFile, name: &str) -> Vec<u8> {
    match g.recipe(name) {
        Some(Recipe::Computed(f)) => f().unwrap(),
        other => panic!("`{name}`: {other:?}"),
    }
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn open(dir: &Path) -> GgufFile {
    crate::hf::open(dir, &crate::hf::OpenOptions::default()).unwrap()
}

#[test]
fn rope_rows_interleave_each_heads_halves() {
    let rows: Vec<u64> = rope_rows(2, 4)
        .into_iter()
        .map(|(r, n)| {
            assert_eq!(n, 1);
            r
        })
        .collect();
    assert_eq!(rows, [0, 2, 1, 3, 4, 6, 5, 7]);
}

#[test]
fn metadata_and_vocabulary_are_the_converters() {
    let dir = tempfile::tempdir().unwrap();
    checkpoint(dir.path());
    let g = open(dir.path());
    assert_eq!(g.get_str("general.architecture").unwrap(), "muse-glimmer");
    let u = |k: &str| g.get_u64(&format!("muse-glimmer.{k}")).unwrap();
    assert_eq!(u("block_count"), LAYERS as u64);
    assert_eq!(u("embedding_length"), H as u64);
    assert_eq!(u("feed_forward_length"), FF as u64);
    assert_eq!(u("attention.head_count"), N_HEAD as u64);
    assert_eq!(u("attention.head_count_kv"), N_KV as u64);
    assert_eq!(u("attention.key_length"), HD as u64);
    assert_eq!(u("attention.sliding_window"), 2048);
    assert_eq!(u("context_length"), 1048576);
    let f = |k: &str| {
        g.get(&format!("muse-glimmer.{k}"))
            .and_then(|v| v.as_f64())
            .unwrap() as f32
    };
    assert_eq!(f("logit_scale"), 0.25);
    assert_eq!(f("final_logit_softcapping"), 20.0);
    assert_eq!(f("rope.freq_base"), 500000.0);
    assert_eq!(f("attention.layer_norm_rms_epsilon"), 1e-5);
    let pattern = g
        .get("muse-glimmer.attention.sliding_window_pattern")
        .unwrap();
    let pattern: Vec<bool> = pattern
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_bool().unwrap())
        .collect();
    assert_eq!(pattern, [true, false]);
    assert_eq!(g.get_str("tokenizer.ggml.pre").unwrap(), "inkling2");
    assert_eq!(g.get_u64("tokenizer.ggml.bos_token_id"), Some(2));
    assert_eq!(g.get_u64("tokenizer.ggml.eot_token_id"), Some(3));
    assert_eq!(
        g.get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        g.get("tokenizer.ggml.add_sep_token")
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        g.get_str("tokenizer.chat_template").unwrap(),
        "{{ messages }}"
    );
}

#[test]
fn tensors_get_the_gguf_names_and_stay_nvfp4() {
    let dir = tempfile::tempdir().unwrap();
    checkpoint(dir.path());
    let g = open(dir.path());
    let mut want = vec![
        "token_embd.weight".to_string(),
        "token_embd.scale".into(),
        "output.weight".into(),
        "output.scale".into(),
        "output_norm.weight".into(),
    ];
    for il in 0..LAYERS {
        for (name, _) in PROJECTIONS {
            want.push(format!("blk.{il}.{name}.weight"));
            want.push(format!("blk.{il}.{name}.scale"));
            if name.starts_with("ffn_") {
                want.push(format!("blk.{il}.{name}.input_scale"));
            }
        }
        for (name, _) in LAYER_NORMS {
            want.push(format!("blk.{il}.{name}.weight"));
        }
        want.push(format!("blk.{il}.attn_q_norm.weight"));
        want.push(format!("blk.{il}.attn_k_norm.weight"));
    }
    let mut got: Vec<String> = g.tensors().into_iter().map(|t| t.name).collect();
    got.sort();
    want.sort();
    assert_eq!(got, want);
    let t = |n: &str| g.tensor(n).unwrap();
    for (name, shape) in [
        ("token_embd.weight", [H, VOCAB]),
        ("output.weight", [H, VOCAB]),
        ("blk.0.attn_q.weight", [H, N_HEAD * HD]),
        ("blk.0.attn_k.weight", [H, N_KV * HD]),
        ("blk.1.attn_output.weight", [N_HEAD * HD, H]),
        ("blk.1.ffn_down.weight", [FF, H]),
    ] {
        assert_eq!(t(name).ggml_type, types::NVFP4, "{name}");
        assert_eq!(t(name).shape, shape.map(|d| d as u64), "{name}");
    }
    // The checkpoint's per-tensor and static activation scales.
    assert_eq!(f32s(&computed(&g, "blk.0.attn_q.scale")), [0.5]);
    assert_eq!(f32s(&computed(&g, "token_embd.scale")), [0.5]);
    assert_eq!(f32s(&computed(&g, "blk.1.ffn_up.input_scale")), [2.0]);
    // W4A16 projections are listed as such; the MLP's may take 4-bit activations.
    let names = g.get("general.tensor_extra.name").unwrap();
    let names: Vec<String> = names
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert!(names.contains(&"blk.0.attn_q.weight".to_string()));
    assert!(names.contains(&"token_embd.weight".to_string()));
    assert!(!names.iter().any(|n| n.contains("ffn_")));
}

#[test]
fn queries_and_keys_take_the_interleaved_rope_order() {
    let dir = tempfile::tempdir().unwrap();
    checkpoint(dir.path());
    let g = open(dir.path());
    // One 64-value block a row: its four sub-block scales lead each 36-byte row, and source
    // row r has every scale byte r.
    for (name, heads) in [("attn_q", N_HEAD), ("attn_k", N_KV)] {
        let bytes = computed(&g, &format!("blk.1.{name}.weight"));
        let src: Vec<u8> = bytes.as_chunks::<36>().0.iter().map(|row| row[0]).collect();
        let want: Vec<u8> = rope_rows(heads as u64, HD as u64)
            .iter()
            .map(|&(r, _)| r as u8)
            .collect();
        assert_eq!(src, want, "{name}");
    }
    // The values keep their rows.
    let v = computed(&g, "blk.0.attn_v.weight");
    let rows: Vec<u8> = v.as_chunks::<36>().0.iter().map(|row| row[0]).collect();
    assert_eq!(rows, (0..(N_KV * HD) as u8).collect::<Vec<_>>());
}

#[test]
fn norms_get_one_added_and_qk_norms_are_made_up() {
    let dir = tempfile::tempdir().unwrap();
    checkpoint(dir.path());
    let g = open(dir.path());
    for (name, _) in LAYER_NORMS {
        let v = f32s(&computed(&g, &format!("blk.0.{name}.weight")));
        assert_eq!(v, vec![1.25; H], "{name}");
    }
    assert_eq!(f32s(&computed(&g, "output_norm.weight")), vec![0.25; H]);
    assert_eq!(
        f32s(&computed(&g, "blk.1.attn_q_norm.weight")),
        vec![QK_SCALE; HD]
    );
    assert_eq!(
        f32s(&computed(&g, "blk.1.attn_k_norm.weight")),
        vec![1.0; HD]
    );
}
