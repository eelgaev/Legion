//! A tiny `nemochonk` with random F32 weights: [`MIXERS`] and [`FFN`] give one layer of every
//! kind (DeltaProduct and attention mixers; dense, MoE and no FFN), three hyper-connection
//! streams, the latent MoE with a few experts; byte-level tokenizer. The indexer's budget is a
//! parameter of [`write`], so a test can make the gather path select.

use std::path::Path;

use crate::engine::sampling::Rng;
use crate::ggml::types;
use crate::gguf::{GgufError, GgufWriter, Value};
use crate::model::qwen35::tiny::{SPECIAL_TOKENS, byte_tokenizer};

use super::ARCH;

pub const E: i64 = 64;
pub const N_HEAD: i64 = 2;
pub const HEAD: i64 = 64;
/// DeltaProduct heads; keys of 128 and values of 64 dims, as the model's. A multiple of 4: the
/// recurrent slots spell the conv channels (`heads × 704`) as `heads × 128 + 2 · groups × 128`.
pub const GDP_HEADS: i64 = 4;
pub const D_KEY: i64 = 128;
pub const D_VALUE: i64 = 64;
pub const RANK: i64 = 3;
pub const D_CONV: i64 = 4;
pub const IDX_HEADS: i64 = 2;
pub const IDX_DIM: i64 = 32;
pub const N_EXPERT: i64 = 8;
pub const N_USED: i64 = 2;
pub const LATENT: i64 = 32;
pub const N_FF_EXP: i64 = 48;
pub const N_FF: i64 = 96;
pub const RMS_EPS: f32 = 1e-5;

/// Per layer: attention (true) or DeltaProduct.
pub const MIXERS: [bool; 6] = [false, false, true, false, true, false];
/// Per layer: 0 none, 1 dense, 2 MoE.
pub const FFN: [u8; 6] = [1, 0, 2, 2, 0, 2];

/// The vocabulary size of the byte tokenizer.
pub fn n_vocab() -> i64 {
    (256 + SPECIAL_TOKENS.len()) as i64
}

/// The tiny model's tensors for `seed`: name, shape (ggml order), F32 values.
pub fn tensors(seed: u64) -> Vec<(String, Vec<i64>, Vec<f32>)> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::new();
    let mut add = |name: String, shape: &[i64], scale: f32, bias: f32| {
        let n: i64 = shape.iter().product();
        let v: Vec<f32> = (0..n)
            .map(|_| bias + scale * (rng.next_f64() as f32 * 2.0 - 1.0))
            .collect();
        out.push((name, shape.to_vec(), v));
    };
    let w = |n_in: i64| (3.0 / n_in as f32).sqrt();
    let n_vocab = n_vocab();
    let hc = 3;
    add("token_embd.weight".into(), &[E, n_vocab], 0.5, 0.0);
    add("output_norm.weight".into(), &[E], 0.1, 1.0);
    add("output.weight".into(), &[E, n_vocab], w(E), 0.0);
    add("hc_head_read.weight".into(), &[hc], 0.2, 0.4);
    for il in 0..MIXERS.len() {
        let t = |s: &str| format!("blk.{il}.{s}");
        add(t("attn_norm.weight"), &[E], 0.1, 1.0);
        add(t("hc_attn_read.weight"), &[hc], 0.2, 0.4);
        add(t("hc_attn_write.weight"), &[hc], 0.2, 0.4);
        add(t("hc_attn_mix.weight"), &[hc, hc], 0.2, 0.3);
        if MIXERS[il] {
            add(t("attn_q.weight"), &[E, N_HEAD * HEAD], w(E), 0.0);
            add(t("attn_k.weight"), &[E, HEAD], w(E), 0.0);
            add(t("attn_v.weight"), &[E, HEAD], w(E), 0.0);
            add(
                t("attn_output.weight"),
                &[N_HEAD * HEAD, E],
                w(N_HEAD * HEAD),
                0.0,
            );
            add(t("indexer.q_norm.weight"), &[E], 0.1, 1.0);
            add(t("indexer.q_norm.bias"), &[E], 0.1, 0.0);
            add(t("indexer.k_norm.weight"), &[IDX_DIM], 0.1, 1.0);
            add(t("indexer.k_norm.bias"), &[IDX_DIM], 0.1, 0.0);
            add(
                t("indexer.attn_q_b.weight"),
                &[E, IDX_DIM * IDX_HEADS],
                w(E),
                0.0,
            );
            add(t("indexer.attn_k.weight"), &[E, IDX_DIM], w(E), 0.0);
            add(t("indexer.proj.weight"), &[E, IDX_HEADS], w(E), 0.0);
        } else {
            let (h, d, v, r) = (GDP_HEADS, D_KEY, D_VALUE, RANK);
            add(t("attn_q.weight"), &[E, h * d], w(E), 0.0);
            add(t("attn_k.weight"), &[E, h * d * r], w(E), 0.0);
            add(t("attn_v.weight"), &[E, h * v * r], w(E), 0.0);
            add(t("attn_gate.weight"), &[E, h * v], w(E), 0.0);
            add(t("attn_output.weight"), &[h * v, E], w(h * v), 0.0);
            add(
                t("ssm_conv1d.weight"),
                &[D_CONV, h * (d + r * (d + v))],
                0.4,
                0.0,
            );
            add(t("ssm_alpha.weight"), &[E, h], w(E), 0.0);
            add(t("ssm_beta.weight"), &[E, h * r], w(E), 0.0);
            // A negative: the decay's log.
            add(t("ssm_a.weight"), &[h], 0.3, -0.6);
            add(t("ssm_dt.bias"), &[h], 0.3, 0.0);
            add(t("ssm_norm.weight"), &[h * v], 0.1, 1.0);
        }
        if FFN[il] == 0 {
            continue;
        }
        add(t("ffn_norm.weight"), &[E], 0.1, 1.0);
        add(t("hc_ffn_read.weight"), &[hc], 0.2, 0.4);
        add(t("hc_ffn_write.weight"), &[hc], 0.2, 0.4);
        add(t("hc_ffn_mix.weight"), &[hc, hc], 0.2, 0.3);
        if FFN[il] == 1 {
            add(t("ffn_up.weight"), &[E, N_FF], w(E), 0.0);
            add(t("ffn_down.weight"), &[N_FF, E], w(N_FF), 0.0);
            continue;
        }
        add(t("hc_moe_read.weight"), &[hc], 0.2, 0.4);
        add(t("ffn_pre_exp_norm.weight"), &[E], 0.1, 1.0);
        add(t("ffn_gate_inp.weight"), &[E, N_EXPERT], w(E), 0.0);
        add(t("exp_probs_b.bias"), &[N_EXPERT], 0.1, 0.0);
        add(t("ffn_latent_down.weight"), &[E, LATENT], w(E), 0.0);
        add(t("ffn_latent_up.weight"), &[LATENT, E], w(LATENT), 0.0);
        add(t("ffn_routed_norm.weight"), &[LATENT], 0.1, 1.0);
        add(
            t("ffn_up_exps.weight"),
            &[LATENT, N_FF_EXP, N_EXPERT],
            w(LATENT),
            0.0,
        );
        add(
            t("ffn_down_exps.weight"),
            &[N_FF_EXP, LATENT, N_EXPERT],
            w(N_FF_EXP),
            0.0,
        );
        add(t("ffn_up_shexp.weight"), &[E, N_FF_EXP], w(E), 0.0);
        add(t("ffn_down_shexp.weight"), &[N_FF_EXP, E], w(N_FF_EXP), 0.0);
    }
    out
}

/// Writes the tiny model to `path`, its indexer picking `top_k` positions.
pub fn write(path: impl AsRef<Path>, seed: u64, top_k: u32) -> Result<(), GgufError> {
    let mut g = GgufWriter::new();
    g.set("general.architecture", &Value::String(ARCH.into()))?;
    g.set("general.name", &Value::String("tiny-nemochonk".into()))?;
    byte_tokenizer(&mut g)?;
    let u = Value::U32;
    let per_layer =
        |f: &dyn Fn(usize) -> u32| Value::Array((0..MIXERS.len()).map(|il| u(f(il))).collect());
    let mut key = |k: &str, v: Value| g.set(&format!("{ARCH}.{k}"), &v).map(|_| ());
    key("block_count", u(MIXERS.len() as u32))?;
    key("context_length", u(4096))?;
    key("embedding_length", u(E as u32))?;
    key(
        "feed_forward_length",
        per_layer(&|il| if FFN[il] == 1 { N_FF as u32 } else { 0 }),
    )?;
    key(
        "expert_feed_forward_length",
        per_layer(&|il| if FFN[il] == 2 { N_FF_EXP as u32 } else { 0 }),
    )?;
    key("attention.head_count", u(N_HEAD as u32))?;
    key(
        "attention.head_count_kv",
        per_layer(&|il| MIXERS[il] as u32),
    )?;
    key("attention.key_length", u(HEAD as u32))?;
    key("attention.value_length", u(HEAD as u32))?;
    key("rope.freq_base", Value::F32(10_000.0))?;
    key("attention.layer_norm_rms_epsilon", Value::F32(RMS_EPS))?;
    key("attention.layer_norm_epsilon", Value::F32(1e-6))?;
    key("expert_count", u(N_EXPERT as u32))?;
    key("expert_used_count", u(N_USED as u32))?;
    key("expert_shared_count", u(1))?;
    key("expert_weights_scale", Value::F32(2.5))?;
    key("expert_weights_norm", Value::Bool(true))?;
    key("expert_gating_func", u(2))?;
    key("moe_latent_size", u(LATENT as u32))?;
    key("attention.indexer.head_count", u(IDX_HEADS as u32))?;
    key("attention.indexer.key_length", u(IDX_DIM as u32))?;
    key("attention.indexer.top_k", u(top_k))?;
    key("ssm.conv_kernel", u(D_CONV as u32))?;
    key("ssm.group_count", u(GDP_HEADS as u32))?;
    key("ssm.state_size", u(D_KEY as u32))?;
    key("ssm.time_step_rank", u(GDP_HEADS as u32))?;
    key("ssm.inner_size", u((GDP_HEADS * D_VALUE) as u32))?;
    key("router_bias_space", Value::String("score".into()))?;
    key("hyper_connection.count", u(3))?;
    for (name, shape, v) in tensors(seed) {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
        g.add_tensor(&name, types::F32, &shape, &bytes)?;
    }
    g.write(path)
}
