//! A tiny `glm5-next` (GLM-5.3-Flash layout) with random weights: four layers over four residual
//! streams, KDA and sparse MLA in turn, the first with a dense FFN, the others with routed and
//! shared experts, and the byte-level tokenizer. Matrices are BF16, as the released checkpoints'.
//! Heads and FFN rows halve, so two ranks of tensor parallelism over machines can share it.

use std::path::Path;

use crate::engine::sampling::Rng;
use crate::ggml::{self, types};
use crate::gguf::{GgufError, GgufWriter, Value};
use crate::model::qwen35::tiny::{SPECIAL_TOKENS, byte_tokenizer};

const ARCH: &str = "glm5-next";
pub const N_LAYER: usize = 4;
pub const E: i64 = 64;
const HC: i64 = 4;
const N_HEAD: i64 = 4;
const HEAD_MLA: i64 = 16;
const Q_LORA: i64 = 32;
const KV_LORA: i64 = 16;
const KDA_HEAD: i64 = 16;
const N_KDA: i64 = 4;
const IDX_HEADS: i64 = 2;
const IDX_DIM: i64 = 16;
const KPOOL: i64 = 4;
const TOP_K: u32 = 8;
const N_FF: i64 = 128;
const N_EXPERT: i64 = 8;
const N_EXPERT_USED: u32 = 2;

/// Whether layer `il` is an MLA layer (else KDA).
fn mla(il: usize) -> bool {
    il % 2 == 1
}

struct Builder {
    g: GgufWriter,
    rng: Rng,
}

impl Builder {
    fn key(&mut self, k: &str, v: Value) -> Result<(), GgufError> {
        self.g.set(&format!("{ARCH}.{k}"), &v)?;
        Ok(())
    }

    fn values(&mut self, shape: &[i64], scale: f32, bias: f32) -> Vec<f32> {
        let n: i64 = shape.iter().product();
        (0..n)
            .map(|_| bias + scale * (self.rng.next_f64() as f32 * 2.0 - 1.0))
            .collect()
    }

    /// An F32 tensor of `bias + scale * U(-1, 1)`.
    fn plain(&mut self, name: &str, shape: &[i64], scale: f32, bias: f32) -> Result<(), GgufError> {
        let v = self.values(shape, scale, bias);
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
        self.g.add_tensor(name, types::F32, shape, &bytes)?;
        Ok(())
    }

    /// A BF16 matrix `[n_in, n_out, ..]` scaled for outputs of variance `gain²`.
    fn matrix(&mut self, name: &str, shape: &[i64], gain: f32) -> Result<(), GgufError> {
        let v = self.values(shape, gain * (3.0 / shape[0] as f32).sqrt(), 0.0);
        let bytes = ggml::quantize(types::BF16, &v, shape[0] as usize);
        self.g.add_tensor(name, types::BF16, shape, &bytes)?;
        Ok(())
    }

    fn norm(&mut self, name: &str, n: i64) -> Result<(), GgufError> {
        self.plain(name, &[n], 0.1, 1.0)
    }

    fn kda(&mut self, il: usize) -> Result<(), GgufError> {
        let t = |s: &str| format!("blk.{il}.{s}");
        let c = KDA_HEAD * N_KDA;
        for w in ["q", "k", "v"] {
            self.matrix(&t(&format!("attn_{w}.weight")), &[E, c], 1.0)?;
            let conv = t(&format!("ssm_conv1d_{w}.weight"));
            self.plain(&conv, &[4, 1, c], 0.5, 0.0)?;
        }
        for w in ["f", "g"] {
            self.matrix(&t(&format!("ssm_{w}_a.weight")), &[E, KDA_HEAD], 1.0)?;
            self.matrix(&t(&format!("ssm_{w}_b.weight")), &[KDA_HEAD, c], 1.0)?;
        }
        self.matrix(&t("ssm_beta.weight"), &[E, N_KDA], 1.0)?;
        self.plain(&t("ssm_a"), &[N_KDA], 0.5, 1.0)?;
        self.plain(&t("ssm_dt.bias"), &[c], 0.5, 0.0)?;
        self.norm(&t("ssm_norm.weight"), KDA_HEAD)?;
        self.matrix(&t("attn_output.weight"), &[c, E], 1.0)
    }

    fn sparse_mla(&mut self, il: usize) -> Result<(), GgufError> {
        let t = |s: &str| format!("blk.{il}.{s}");
        self.matrix(&t("attn_q_a.weight"), &[E, Q_LORA], 1.0)?;
        self.norm(&t("attn_q_a_norm.weight"), Q_LORA)?;
        self.matrix(&t("attn_q_b.weight"), &[Q_LORA, N_HEAD * HEAD_MLA], 1.0)?;
        self.matrix(&t("attn_kv_a_mqa.weight"), &[E, KV_LORA], 1.0)?;
        self.norm(&t("attn_kv_a_norm.weight"), KV_LORA)?;
        self.matrix(&t("attn_k_b.weight"), &[HEAD_MLA, KV_LORA, N_HEAD], 1.0)?;
        self.matrix(&t("attn_v_b.weight"), &[KV_LORA, HEAD_MLA, N_HEAD], 1.0)?;
        self.matrix(&t("attn_output.weight"), &[N_HEAD * HEAD_MLA, E], 1.0)?;
        self.matrix(&t("indexer.attn_k.weight"), &[E, IDX_DIM], 1.0)?;
        self.norm(&t("indexer.k_norm.weight"), IDX_DIM)?;
        self.plain(&t("indexer.k_norm.bias"), &[IDX_DIM], 0.1, 0.0)?;
        let q = [Q_LORA, IDX_HEADS * IDX_DIM];
        self.matrix(&t("indexer.attn_q_b.weight"), &q, 1.0)?;
        self.matrix(&t("indexer.proj.weight"), &[E, IDX_HEADS], 1.0)?;
        self.matrix(&t("indexer_compressor_gate.weight"), &[E, IDX_DIM], 1.0)?;
        let ape = t("indexer_compressor_ape.weight");
        self.plain(&ape, &[IDX_DIM, KPOOL], 0.1, 0.0)
    }

    fn ffn(&mut self, il: usize, suffix: &str, experts: &[i64]) -> Result<(), GgufError> {
        for (w, k, m) in [("gate", E, N_FF), ("up", E, N_FF), ("down", N_FF, E)] {
            let shape = [&[k, m], experts].concat();
            self.matrix(&format!("blk.{il}.ffn_{w}{suffix}.weight"), &shape, 1.0)?;
        }
        Ok(())
    }
}

/// Writes the model to `path`.
pub fn write(path: impl AsRef<Path>, seed: u64) -> Result<(), GgufError> {
    let mut b = Builder {
        g: GgufWriter::new(),
        rng: Rng::new(seed),
    };
    b.g.set("general.architecture", &Value::String(ARCH.into()))?;
    b.g.set("general.name", &Value::String("tiny-glm5-next".into()))?;
    byte_tokenizer(&mut b.g)?;
    let heads = (0..N_LAYER).map(|il| Value::I32(mla(il).into())).collect();
    b.key("attention.head_count_kv", Value::Array(heads))?;
    for (k, v) in [
        ("block_count", N_LAYER as u32),
        ("context_length", 4096),
        ("embedding_length", E as u32),
        ("feed_forward_length", N_FF as u32),
        ("leading_dense_block_count", 1),
        ("attention.head_count", N_HEAD as u32),
        ("attention.key_length_mla", HEAD_MLA as u32),
        ("attention.value_length_mla", HEAD_MLA as u32),
        ("attention.q_lora_rank", Q_LORA as u32),
        ("attention.kv_lora_rank", KV_LORA as u32),
        ("attention.indexer.head_count", IDX_HEADS as u32),
        ("attention.indexer.key_length", IDX_DIM as u32),
        ("attention.indexer.top_k", TOP_K),
        ("attention.indexer.kpool", KPOOL as u32),
        ("kda.head_dim", KDA_HEAD as u32),
        ("ssm.conv_kernel", 4),
        ("hyper_connection.count", HC as u32),
        ("hyper_connection.sinkhorn_iterations", 5),
        ("expert_gating_func", 2),
        ("expert_count", N_EXPERT as u32),
        ("expert_used_count", N_EXPERT_USED),
        ("expert_feed_forward_length", N_FF as u32),
        ("expert_shared_feed_forward_length", N_FF as u32),
    ] {
        b.key(k, Value::U32(v))?;
    }
    for (k, v) in [
        ("attention.layer_norm_rms_epsilon", 1e-5),
        ("kda.gate_lower_bound", -5.0),
        ("hyper_connection.epsilon", 1e-6),
        ("expert_weights_scale", 1.5),
        ("swiglu_clamp_exp", 10.0),
        ("swiglu_clamp_shexp", 10.0),
    ] {
        b.key(k, Value::F32(v))?;
    }
    b.key("expert_weights_norm", Value::Bool(true))?;

    let n_vocab = 256 + SPECIAL_TOKENS.len() as i64;
    b.matrix("token_embd.weight", &[E, n_vocab], 1.0)?;
    b.matrix("output.weight", &[E, n_vocab], 1.0)?;
    b.norm("output_norm.weight", E)?;
    let mixes = (2 + HC) * HC;
    for il in 0..N_LAYER {
        let t = |s: &str| format!("blk.{il}.{s}");
        for sub in ["attn", "ffn"] {
            b.norm(&t(&format!("{sub}_norm.weight")), E)?;
            let hc = |s: &str| t(&format!("hc_{sub}_{s}.weight"));
            b.matrix(&hc("fn"), &[HC * E, mixes], 0.5)?;
            b.plain(&hc("scale"), &[3], 0.1, 1.0)?;
            b.plain(&hc("base"), &[mixes], 0.5, 0.0)?;
        }
        if mla(il) {
            b.sparse_mla(il)?;
        } else {
            b.kda(il)?;
        }
        if il == 0 {
            b.ffn(il, "", &[])?;
            continue;
        }
        b.matrix(&t("ffn_gate_inp.weight"), &[E, N_EXPERT], 1.0)?;
        b.plain(&t("exp_probs_b.bias"), &[N_EXPERT], 0.1, 0.0)?;
        b.ffn(il, "_exps", &[N_EXPERT])?;
        b.ffn(il, "_shexp", &[])?;
    }
    b.g.write(path)
}
