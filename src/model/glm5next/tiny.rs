//! A tiny `glm5-next` with random weights: KDA and sparse MLA layers, a dense FFN, then routed
//! and shared experts, hyper-connections and an MTP block, for tests of its graph on the CPU.
//! F32 but for the BF16 experts. No tokenizer.

use std::path::Path;

use crate::engine::sampling::Rng;
use crate::ggml::types;
use crate::gguf::{GgufError, GgufWriter, Value};

const E: i64 = 32;
const HC: i64 = 4;
const N_VOCAB: i64 = 64;
/// Per layer, the MTP block last: sparse MLA, else KDA.
const MLA: [bool; 5] = [false, true, false, true, true];
const N_DENSE: usize = 1;
const N_HEAD: i64 = 4;
const HEAD: i64 = 16;
const Q_LORA: i64 = 24;
const KV_LORA: i64 = 32;
const KDA_HEAD: i64 = 8;
const N_KDA: i64 = 4;
const IDX_HEADS: i64 = 2;
const IDX_DIM: i64 = 16;
const KPOOL: i64 = 4;
const N_EXPERT: i64 = 6;
const N_FF: i64 = 64;
const N_FF_EXP: i64 = 32;

/// Writes the tiny model to `path`.
pub fn write(path: impl AsRef<Path>, seed: u64) -> Result<(), GgufError> {
    let mut rng = Rng::new(seed);
    let mut w = GgufWriter::new();
    w.set("general.architecture", &Value::String("glm5-next".into()))?;
    let n = MLA.len();
    let heads = MLA.map(|m| Value::U32(m.into())).to_vec();
    let zeros = Value::Array(vec![Value::F32(0.0); n]);
    let u = |v: i64| Value::U32(v as u32);
    for (k, v) in [
        ("block_count", u(n as i64)),
        ("nextn_predict_layers", u(1)),
        ("context_length", u(4096)),
        ("embedding_length", u(E)),
        ("feed_forward_length", u(N_FF)),
        ("leading_dense_block_count", u(N_DENSE as i64)),
        ("attention.head_count", u(N_HEAD)),
        ("attention.head_count_kv", Value::Array(heads)),
        ("attention.key_length_mla", u(HEAD)),
        ("attention.value_length_mla", u(HEAD)),
        ("attention.q_lora_rank", u(Q_LORA)),
        ("attention.kv_lora_rank", u(KV_LORA)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("attention.indexer.head_count", u(IDX_HEADS)),
        ("attention.indexer.key_length", u(IDX_DIM)),
        ("attention.indexer.top_k", u(2 * KPOOL)),
        ("attention.indexer.kpool", u(KPOOL)),
        ("kda.head_dim", u(KDA_HEAD)),
        ("kda.gate_lower_bound", Value::F32(-4.0)),
        ("ssm.conv_kernel", u(4)),
        ("hyper_connection.count", u(HC)),
        ("hyper_connection.sinkhorn_iterations", u(3)),
        ("hyper_connection.epsilon", Value::F32(1e-6)),
        ("expert_count", u(N_EXPERT)),
        ("expert_used_count", u(2)),
        ("expert_feed_forward_length", u(N_FF_EXP)),
        ("expert_shared_feed_forward_length", u(N_FF_EXP)),
        ("expert_gating_func", u(2)),
        ("expert_weights_norm", Value::Bool(true)),
        ("expert_weights_scale", Value::F32(1.0)),
        ("swiglu_clamp_exp", zeros.clone()),
        ("swiglu_clamp_shexp", zeros),
    ] {
        w.set(&format!("glm5-next.{k}"), &v)?;
    }
    let mut add = |name: String, shape: &[i64], scale: f32, bias: f32| {
        let n = shape.iter().product::<i64>();
        let v = (0..n).map(|_| bias + scale * (rng.next_f64() as f32 * 2.0 - 1.0));
        if name.contains("_exps.") {
            let bytes: Vec<u8> = v
                .flat_map(|x| ((x.to_bits() >> 16) as u16).to_ne_bytes())
                .collect();
            return w.add_tensor(&name, types::BF16, shape, &bytes).map(drop);
        }
        let bytes: Vec<u8> = v.flat_map(|x| x.to_ne_bytes()).collect();
        w.add_tensor(&name, types::F32, shape, &bytes).map(drop)
    };
    add("token_embd.weight".into(), &[E, N_VOCAB], 0.5, 0.0)?;
    add("output.weight".into(), &[E, N_VOCAB], 0.3, 0.0)?;
    add("output_norm.weight".into(), &[E], 0.1, 1.0)?;
    let kda = KDA_HEAD * N_KDA;
    for (il, &mla) in MLA.iter().enumerate() {
        let mut t =
            |s: &str, shape: &[i64], scale, bias| add(format!("blk.{il}.{s}"), shape, scale, bias);
        let mut m = |s: &str, shape: &[i64]| {
            t(
                &format!("{s}.weight"),
                shape,
                (3.0 / shape[0] as f32).sqrt(),
                0.0,
            )
        };
        if mla {
            m("attn_q_a", &[E, Q_LORA])?;
            m("attn_q_b", &[Q_LORA, N_HEAD * HEAD])?;
            m("attn_kv_a_mqa", &[E, KV_LORA])?;
            m("attn_k_b", &[HEAD, KV_LORA, N_HEAD])?;
            m("attn_v_b", &[KV_LORA, HEAD, N_HEAD])?;
            m("attn_output", &[N_HEAD * HEAD, E])?;
            m("indexer.attn_k", &[E, IDX_DIM])?;
            m("indexer.attn_q_b", &[Q_LORA, IDX_DIM * IDX_HEADS])?;
            m("indexer.proj", &[E, IDX_HEADS])?;
            m("indexer_compressor_gate", &[E, IDX_DIM])?;
            m("indexer_compressor_ape", &[IDX_DIM, KPOOL])?;
        } else {
            for s in ["attn_q", "attn_k", "attn_v"] {
                m(s, &[E, kda])?;
            }
            for s in ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"] {
                m(s, &[4, 1, kda])?;
            }
            for (a, b) in [("ssm_f_a", "ssm_f_b"), ("ssm_g_a", "ssm_g_b")] {
                m(a, &[E, KDA_HEAD])?;
                m(b, &[KDA_HEAD, kda])?;
            }
            m("ssm_beta", &[E, N_KDA])?;
            m("attn_output", &[kda, E])?;
        }
        if il < N_DENSE {
            m("ffn_gate", &[E, N_FF])?;
            m("ffn_up", &[E, N_FF])?;
            m("ffn_down", &[N_FF, E])?;
        } else {
            m("ffn_gate_inp", &[E, N_EXPERT])?;
            for (s, e) in [("exps", N_EXPERT), ("shexp", 1)] {
                let shape = |a, b| if e == 1 { vec![a, b] } else { vec![a, b, e] };
                m(&format!("ffn_gate_{s}"), &shape(E, N_FF_EXP))?;
                m(&format!("ffn_up_{s}"), &shape(E, N_FF_EXP))?;
                m(&format!("ffn_down_{s}"), &shape(N_FF_EXP, E))?;
            }
        }
        let mtp = il + 1 == n;
        if mtp {
            m("nextn.eh_proj", &[2 * E, E])?;
        } else {
            for s in ["attn", "ffn"] {
                m(&format!("hc_{s}_fn"), &[HC * E, (2 + HC) * HC])?;
            }
        }
        for s in ["attn", "ffn"] {
            t(&format!("{s}_norm.weight"), &[E], 0.1, 1.0)?;
            if !mtp {
                t(&format!("hc_{s}_scale.weight"), &[3], 0.1, 0.5)?;
                t(&format!("hc_{s}_base.weight"), &[(2 + HC) * HC], 0.3, 0.0)?;
            }
        }
        if mla {
            t("attn_q_a_norm.weight", &[Q_LORA], 0.1, 1.0)?;
            t("attn_kv_a_norm.weight", &[KV_LORA], 0.1, 1.0)?;
            t("indexer.k_norm.weight", &[IDX_DIM], 0.1, 1.0)?;
            t("indexer.k_norm.bias", &[IDX_DIM], 0.1, 0.0)?;
        } else {
            t("ssm_a", &[N_KDA], 0.3, -1.0)?;
            t("ssm_dt.bias", &[kda], 0.3, 0.0)?;
            t("ssm_norm.weight", &[KDA_HEAD], 0.1, 1.0)?;
        }
        if il >= N_DENSE {
            t("exp_probs_b.bias", &[N_EXPERT], 0.1, 0.0)?;
        }
        if mtp {
            for s in ["enorm", "hnorm", "shared_head_norm"] {
                t(&format!("nextn.{s}.weight"), &[E], 0.1, 1.0)?;
            }
        }
    }
    w.write(path)
}
