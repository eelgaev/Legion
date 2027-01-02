//! A tiny `glm5-next` with random weights: a KDA layer, two DSA layers, hyper-connections and
//! dense FFNs only (the experts have tests of their own). No tokenizer.

use std::path::Path;

use crate::engine::sampling::Rng;
use crate::ggml::types;
use crate::gguf::{GgufError, GgufWriter, Value};

pub const N_LAYER: usize = 3;
pub const N_VOCAB: i64 = 48;
const E: i64 = 64;
const FF: i64 = 64;
const HC: i64 = 4;
const KDA_HEAD: i64 = 32;
const KDA_HEADS: i64 = 2;
const GATE_LORA: i64 = 16;
const N_HEAD: i64 = 4;
const Q_LORA: i64 = 32;
const KV_LORA: i64 = 64;
const HEAD: i64 = 32;
const IDX_HEADS: i64 = 2;
const IDX_DIM: i64 = 16;
/// Positions the indexer selects, in pools of [`KPOOL`]: a few dozen tokens reach past them.
pub const TOP_K: i64 = 16;
const KPOOL: i64 = 4;

/// Writes the tiny model to `path`.
pub fn write(path: impl AsRef<Path>, seed: u64) -> Result<(), GgufError> {
    let mut g = GgufWriter::new();
    g.set("general.architecture", &Value::String("glm5-next".into()))?;
    for (k, v) in [
        ("block_count", N_LAYER as i64),
        ("embedding_length", E),
        ("feed_forward_length", FF),
        ("leading_dense_block_count", N_LAYER as i64),
        ("context_length", 4096),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_gating_func", 2),
        ("ssm.conv_kernel", 4),
        ("kda.head_dim", KDA_HEAD),
        ("attention.head_count", N_HEAD),
        ("attention.q_lora_rank", Q_LORA),
        ("attention.kv_lora_rank", KV_LORA),
        ("attention.key_length_mla", HEAD),
        ("attention.indexer.head_count", IDX_HEADS),
        ("attention.indexer.key_length", IDX_DIM),
        ("attention.indexer.top_k", TOP_K),
        ("attention.indexer.kpool", KPOOL),
        ("hyper_connection.count", HC),
        ("hyper_connection.sinkhorn_iterations", 3),
    ] {
        g.set(&format!("glm5-next.{k}"), &Value::U32(v as u32))?;
    }
    for (k, v) in [
        ("kda.gate_lower_bound", -5.0),
        ("hyper_connection.epsilon", 1e-6),
        ("attention.layer_norm_rms_epsilon", 1e-5),
        ("swiglu_clamp_exp", 10.0),
        ("swiglu_clamp_shexp", 10.0),
    ] {
        g.set(&format!("glm5-next.{k}"), &Value::F32(v))?;
    }
    let heads = [0, 1, 1].map(Value::U32).to_vec();
    g.set("glm5-next.attention.head_count_kv", &Value::Array(heads))?;

    let mut rng = Rng::new(seed);
    // `mid` plus or minus up to `by`.
    let mut add = |name: String, shape: &[i64], mid: f32, by: f32| {
        let bytes: Vec<u8> = (0..shape.iter().product())
            .flat_map(|_: i64| (mid + by * (rng.next_f64() as f32 * 2.0 - 1.0)).to_ne_bytes())
            .collect();
        g.add_tensor(&name, types::F32, shape, &bytes).map(|_| ())
    };
    // A product's weights: outputs of about the inputs' size.
    let w = |n_in: i64| (3.0 / n_in as f32).sqrt();
    add("token_embd.weight".into(), &[E, N_VOCAB], 0.0, 1.0)?;
    add("output_norm.weight".into(), &[E], 1.0, 0.1)?;
    add("output.weight".into(), &[E, N_VOCAB], 0.0, w(E))?;
    for il in 0..N_LAYER {
        let l = |s: &str| format!("blk.{il}.{s}");
        for sub in ["attn", "ffn"] {
            let mix = (2 + HC) * HC;
            add(l(&format!("hc_{sub}_fn.weight")), &[E * HC, mix], 0.0, 0.1)?;
            add(l(&format!("hc_{sub}_scale.weight")), &[3], 0.5, 0.1)?;
            add(l(&format!("hc_{sub}_base.weight")), &[mix], 0.5, 0.5)?;
            add(l(&format!("{sub}_norm.weight")), &[E], 1.0, 0.1)?;
        }
        if il == 0 {
            let c = KDA_HEAD * KDA_HEADS;
            for x in ["q", "k", "v"] {
                add(l(&format!("attn_{x}.weight")), &[E, c], 0.0, w(E))?;
                add(l(&format!("ssm_conv1d_{x}.weight")), &[4, 1, c], 0.25, 0.5)?;
            }
            for x in ["f", "g"] {
                add(l(&format!("ssm_{x}_a.weight")), &[E, GATE_LORA], 0.0, w(E))?;
                let b = w(GATE_LORA);
                add(l(&format!("ssm_{x}_b.weight")), &[GATE_LORA, c], 0.0, b)?;
            }
            add(l("ssm_beta.weight"), &[E, KDA_HEADS], 0.0, w(E))?;
            add(l("ssm_dt.bias"), &[c], 0.0, 0.5)?;
            add(l("ssm_a"), &[KDA_HEADS], -1.0, 0.2)?;
            add(l("ssm_norm.weight"), &[KDA_HEAD], 1.0, 0.1)?;
            add(l("attn_output.weight"), &[c, E], 0.0, w(c))?;
        } else {
            add(l("attn_q_a.weight"), &[E, Q_LORA], 0.0, w(E))?;
            add(l("attn_q_a_norm.weight"), &[Q_LORA], 1.0, 0.1)?;
            let qb = [Q_LORA, HEAD * N_HEAD];
            add(l("attn_q_b.weight"), &qb, 0.0, w(Q_LORA))?;
            add(l("attn_kv_a_mqa.weight"), &[E, KV_LORA], 0.0, w(E))?;
            add(l("attn_kv_a_norm.weight"), &[KV_LORA], 1.0, 0.1)?;
            let kb = [HEAD, KV_LORA, N_HEAD];
            add(l("attn_k_b.weight"), &kb, 0.0, w(HEAD))?;
            let vb = [KV_LORA, HEAD, N_HEAD];
            add(l("attn_v_b.weight"), &vb, 0.0, w(KV_LORA))?;
            let o = HEAD * N_HEAD;
            add(l("attn_output.weight"), &[o, E], 0.0, w(o))?;
            add(l("indexer.attn_k.weight"), &[E, IDX_DIM], 0.0, w(E))?;
            add(l("indexer.k_norm.weight"), &[IDX_DIM], 1.0, 0.1)?;
            add(l("indexer.k_norm.bias"), &[IDX_DIM], 0.0, 0.1)?;
            let iq = [Q_LORA, IDX_HEADS * IDX_DIM];
            add(l("indexer.attn_q_b.weight"), &iq, 0.0, w(Q_LORA))?;
            add(l("indexer.proj.weight"), &[E, IDX_HEADS], 0.0, w(E))?;
            let gate = l("indexer_compressor_gate.weight");
            add(gate, &[E, IDX_DIM], 0.0, w(E))?;
            let ape = l("indexer_compressor_ape.weight");
            add(ape, &[IDX_DIM, KPOOL], 0.0, 0.5)?;
        }
        add(l("ffn_gate.weight"), &[E, FF], 0.0, w(E))?;
        add(l("ffn_up.weight"), &[E, FF], 0.0, w(E))?;
        add(l("ffn_down.weight"), &[FF, E], 0.0, w(FF))?;
    }
    g.write(path)
}
