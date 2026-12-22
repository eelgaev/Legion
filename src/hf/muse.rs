//! Muse Glimmer checkpoints (`muse_glimmer`, `MuseGlimmerForConditionalGeneration`: Muse
//! Glimmer 30B and 1.5 30B) as the `muse-glimmer` GGUF llama.cpp's converter writes:
//! `MuseGlimmerModel` in `conversion/muse_glimmer.py` (llama.cpp, MIT), the text model only (the
//! vision tower goes to an mmproj GGUF). Meta's NVFP4 package (`Muse-Glimmer-1.5-30B-NVFP4`,
//! ModelOpt `MIXED_PRECISION`) loads as shipped: its NVFP4 weights stay NVFP4 ([`super::nvfp4`]),
//! the norms are the only BF16 tensors the text model has.
//!
//! What the converter does beyond renaming, and how it is reproduced here:
//! - the four layer norms (`*layernorm.weight`) get `+ 1`, the final norm does not (computed in
//!   f32, as the converter widens BF16 before transforming); every norm is F32;
//! - the query and key rows go from transformers' rotate-half order to ggml's interleaved
//!   (NORM) RoPE order within each head ([`rope_rows`]), for the NVFP4 rows and their block
//!   scales alike;
//! - the QK norms are made up: Muse's are weightless RMS norms followed by `qk_scale_factor` on
//!   the queries, so `attn_q_norm` is that factor and `attn_k_norm` ones (`head_dim` each);
//! - `output_multiplier` is `logit_scale`, `layer_types` the per-layer sliding-window pattern;
//! - the vocabulary is `_set_vocab_gpt2`'s ([`super::vocab::gpt2`], pre-tokenizer `inkling2`,
//!   the same split as Inkling-2's), with `<|eot|>` as the end of turn.
//!
//! Meta's package quantizes the token embeddings too (W4A16 NVFP4): `token_embd.weight` is then
//! NVFP4 with its per-tensor `token_embd.scale`, which the graph applies after the lookup
//! ([`crate::model::muse`]).

use serde_json::Value as Json;

use super::{Builder, ggml_shape, num_f, num_u};
use crate::gguf::Value;

/// The text part of `config.json`.
fn text_config(config: &Json) -> &Json {
    config.get("text_config").unwrap_or(config)
}

/// The source names of one layer's tensors and their GGUF names: `(gguf, source)` for the
/// projections, then the layer norms that get `+ 1`.
pub(super) const PROJECTIONS: [(&str, &str); 8] = [
    ("attn_q", "self_attn.q_proj"),
    ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"),
    ("attn_gate", "self_attn.gate_proj"),
    ("attn_output", "self_attn.o_proj"),
    ("ffn_gate", "mlp.gate_proj"),
    ("ffn_up", "mlp.up_proj"),
    ("ffn_down", "mlp.down_proj"),
];

pub(super) const LAYER_NORMS: [(&str, &str); 4] = [
    ("attn_norm", "input_layernorm"),
    ("post_attention_norm", "post_attention_layernorm"),
    ("ffn_norm", "pre_feedforward_layernorm"),
    ("post_ffw_norm", "post_feedforward_layernorm"),
];

/// The source rows of `n_head` heads of `head_dim` rows in the converter's
/// `_unpermute_for_rope` order, as `(first_row, 1)` ranges: destination row `h·d + 2i + j` is
/// source row `h·d + j·d/2 + i` (`i < d/2`, `j < 2`).
pub(super) fn rope_rows(n_head: u64, head_dim: u64) -> Vec<(u64, u64)> {
    let half = head_dim / 2;
    let mut rows = Vec::with_capacity((n_head * head_dim) as usize);
    for h in 0..n_head {
        for i in 0..half {
            for j in 0..2 {
                rows.push((h * head_dim + j * half + i, 1));
            }
        }
    }
    rows
}

pub(super) fn build(b: &mut Builder, config: &Json) -> Result<(), String> {
    let tc = text_config(config);
    let n_layer = num_u(tc, "num_hidden_layers")?;
    let n_embd = num_u(tc, "hidden_size")?;
    let n_head = num_u(tc, "num_attention_heads")?;
    let n_head_kv = num_u(tc, "num_key_value_heads")?;
    let head_dim = tc
        .get("head_dim")
        .and_then(Json::as_u64)
        .unwrap_or(n_embd / n_head.max(1));
    let layer_types: Vec<bool> = tc
        .get("layer_types")
        .and_then(Json::as_array)
        .ok_or("config.json: missing `layer_types`")?
        .iter()
        .map(|t| t.as_str() == Some("sliding_attention"))
        .collect();
    if layer_types.len() as u64 != n_layer {
        return Err(format!(
            "layer_types has {} entries, expected {n_layer}",
            layer_types.len()
        ));
    }
    let rope_theta = tc
        .pointer("/rope_parameters/rope_theta")
        .or_else(|| tc.get("rope_theta"))
        .and_then(Json::as_f64)
        .ok_or("config.json: missing `rope_parameters.rope_theta`")?;
    let qk_scale = num_f(tc, "qk_scale_factor")? as f32;

    let u = |v: u64| Value::U32(v as u32);
    let f = |v: f64| Value::F32(v as f32);
    let k = |s: &str| format!("muse-glimmer.{s}");
    b.set("general.architecture", Value::String("muse-glimmer".into()))?;
    b.set(&k("block_count"), u(n_layer))?;
    b.set(
        &k("context_length"),
        u(num_u(tc, "max_position_embeddings")?),
    )?;
    b.set(&k("embedding_length"), u(n_embd))?;
    b.set(
        &k("feed_forward_length"),
        u(num_u(tc, "intermediate_size")?),
    )?;
    b.set(&k("attention.head_count"), u(n_head))?;
    b.set(&k("attention.head_count_kv"), u(n_head_kv))?;
    b.set(&k("rope.freq_base"), f(rope_theta))?;
    b.set(
        &k("attention.layer_norm_rms_epsilon"),
        f(num_f(tc, "rms_norm_eps")?),
    )?;
    b.set(&k("attention.key_length"), u(head_dim))?;
    b.set(&k("attention.value_length"), u(head_dim))?;
    b.set(
        &k("final_logit_softcapping"),
        f(num_f(tc, "final_logit_softcapping")?),
    )?;
    b.set(&k("logit_scale"), f(num_f(tc, "output_multiplier")?))?;
    b.set(
        &k("attention.sliding_window"),
        u(num_u(tc, "sliding_window")?),
    )?;
    b.set(
        &k("attention.sliding_window_pattern"),
        Value::Array(layer_types.iter().map(|&s| Value::Bool(s)).collect()),
    )?;

    let dir = b.ckpt.dir().to_path_buf();
    super::vocab::gpt2(b, &dir, config, num_u(tc, "vocab_size")?, "inkling2")?;
    if let Some(id) = super::vocab::added_token_id(&dir, "<|eot|>")? {
        b.set("tokenizer.ggml.eot_token_id", u(id))?;
    }

    // Tensors.
    let prefix = if b.has("model.language_model.embed_tokens.weight") {
        "model.language_model."
    } else {
        "model."
    };
    let p = |t: &str| format!("{prefix}{t}");
    let f32_of = |b: &mut Builder, name: &str, src: &str, shift: f32| -> Result<(), String> {
        let (_, t) = b.source(src)?;
        b.computed_f32(name, src, ggml_shape(&t.shape), move |x| {
            x.into_iter().map(|v| v + shift).collect()
        })
    };
    b.direct("token_embd.weight", &p("embed_tokens.weight"), None)?;
    f32_of(b, "output_norm.weight", &p("norm.weight"), 0.0)?;
    let head = if b.has("lm_head.weight") {
        "lm_head.weight".to_string()
    } else {
        p("lm_head.weight")
    };
    b.direct("output.weight", &head, None)?;

    let q_rows = rope_rows(n_head, head_dim);
    let k_rows = rope_rows(n_head_kv, head_dim);
    for il in 0..n_layer {
        let s = |t: &str| format!("{prefix}layers.{il}.{t}");
        let d = |t: &str| format!("blk.{il}.{t}");
        for (g, h) in PROJECTIONS {
            let (name, src) = (d(&format!("{g}.weight")), s(&format!("{h}.weight")));
            match g {
                "attn_q" | "attn_k" => {
                    let rows = if g == "attn_q" { &q_rows } else { &k_rows };
                    let shape = vec![n_embd, rows.len() as u64];
                    b.gather_rows(&name, &src, rows, shape)?;
                }
                _ => b.direct(&name, &src, None)?,
            }
        }
        for (g, h) in LAYER_NORMS {
            f32_of(
                b,
                &d(&format!("{g}.weight")),
                &s(&format!("{h}.weight")),
                1.0,
            )?;
        }
        b.constant_f32(&d("attn_q_norm.weight"), vec![qk_scale; head_dim as usize])?;
        b.constant_f32(&d("attn_k_norm.weight"), vec![1.0; head_dim as usize])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
