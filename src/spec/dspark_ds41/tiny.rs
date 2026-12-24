//! A tiny DeepSeek-V4.1 DSpark drafter with random weights for the tiny `deepseek41` target
//! ([`crate::model::deepseek41::tiny`]): its width, heads and vocabulary, [`N_LAYER`] blocks
//! with MXFP4 experts, a [`WINDOW`]-position window and blocks of [`BLOCK`].

use std::path::Path;

use crate::engine::sampling::Rng;
use crate::ggml::types;
use crate::gguf::{GgufError, GgufWriter, Value};
use crate::model::deepseek41::tiny as target;

pub const N_LAYER: usize = 2;
pub const WINDOW: u32 = 8;
pub const BLOCK: u32 = 4;
/// The target layers read (their outputs), as the file names them plus one.
pub const TARGET_LAYERS: [u32; 3] = [3, 4, 5];
pub const RANK: i64 = 16;

/// The mask token: the vocabulary's last.
pub fn mask_token() -> u32 {
    target::n_vocab() as u32 - 1
}

pub fn write(path: impl AsRef<Path>, seed: u64) -> Result<(), GgufError> {
    write_groups(path, seed, target::O_GROUPS as u32)
}

/// [`write`] with `o_groups` output groups in the metadata (malformed-config tests).
pub fn write_groups(path: impl AsRef<Path>, seed: u64, o_groups: u32) -> Result<(), GgufError> {
    use target::{E, HC, HEAD, N_EXPERT, N_FF, N_HEAD, N_ROT, N_USED, O_GROUPS, O_LORA, Q_LORA};
    let mut g = GgufWriter::new();
    g.set("general.architecture", &Value::String("dflash".into()))?;
    let (u, f) = (Value::U32, Value::F32);
    let arr = |v: &[u32]| Value::Array(v.iter().map(|&x| Value::U32(x)).collect());
    let layers = N_LAYER as u32;
    let mut key = |k: &str, v: Value| g.set(&format!("dflash.{k}"), &v).map(|_| ());
    key("block_count", u(layers))?;
    key("embedding_length", u(E as u32))?;
    key("feed_forward_length", u(N_FF as u32))?;
    key("attention.head_count", u(N_HEAD as u32))?;
    key("attention.head_count_kv", u(1))?;
    key("attention.key_length", u(HEAD as u32))?;
    key("attention.value_length", u(HEAD as u32))?;
    key("rope.dimension_count", u(N_ROT as u32))?;
    key("rope.freq_base", f(10_000.0))?;
    key("attention.layer_norm_rms_epsilon", f(1e-6))?;
    key("attention.q_lora_rank", u(Q_LORA as u32))?;
    key("attention.sliding_window", u(WINDOW))?;
    key("expert_count", u(N_EXPERT as u32))?;
    key("expert_used_count", u(N_USED as u32))?;
    key("expert_feed_forward_length", u(N_FF as u32))?;
    key("expert_shared_count", u(1))?;
    key("expert_weights_scale", f(1.5))?;
    key("expert_weights_norm", Value::Bool(true))?;
    key("expert_gating_func", u(4))?;
    let clamp = Value::Array(vec![Value::F32(1.5); N_LAYER]);
    key("swiglu_clamp_exp", clamp.clone())?;
    key("swiglu_clamp_shexp", clamp)?;
    key("attention.output_group_count", u(o_groups))?;
    key("attention.output_lora_rank", u(O_LORA as u32))?;
    key("attention.compress_ratios", arr(&[0; N_LAYER]))?;
    key("hyper_connection.count", u(HC as u32))?;
    key("hyper_connection.sinkhorn_iterations", u(20))?;
    key("hyper_connection.epsilon", f(1e-6))?;
    key("hyper_connection.single_pass", Value::Bool(true))?;
    key("block_size", u(BLOCK))?;
    key("target_layers", arr(&TARGET_LAYERS))?;
    key("sample_from_anchor", Value::Bool(true))?;
    g.set("tokenizer.ggml.mask_token_id", &u(mask_token()))?;

    let rng = std::cell::RefCell::new(Rng::new(seed));
    let rand = |n: i64, scale: f32, bias: f32| -> Vec<f32> {
        let mut rng = rng.borrow_mut();
        (0..n)
            .map(|_| bias + scale * (rng.next_f64() as f32 * 2.0 - 1.0))
            .collect()
    };
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_ne_bytes()).collect() };
    let add = |g: &mut GgufWriter, name: &str, shape: &[i64], scale: f32, bias: f32| {
        let v = rand(shape.iter().product(), scale, bias);
        g.add_tensor(name, types::F32, shape, &bytes(&v))
            .map(|_| ())
    };
    let w = |n_in: i64| (3.0 / n_in as f32).sqrt();
    let nv = target::n_vocab();
    let n_in = E * TARGET_LAYERS.len() as i64;
    add(&mut g, "fc.weight", &[n_in, E], w(n_in), 0.0)?;
    add(&mut g, "enc.output_norm.weight", &[E], 0.1, 1.0)?;
    add(&mut g, "output_norm.weight", &[E], 0.1, 1.0)?;
    // A strong Markov head, so the chain decides some drafts.
    add(&mut g, "markov_w1.weight", &[RANK, nv], 1.0, 0.0)?;
    add(&mut g, "markov_w2.weight", &[RANK, nv], 2.0 * w(RANK), 0.0)?;
    for il in 0..N_LAYER {
        let t = |s: &str| format!("blk.{il}.{s}");
        add(&mut g, &t("attn_norm.weight"), &[E], 0.1, 1.0)?;
        add(&mut g, &t("ffn_norm.weight"), &[E], 0.1, 1.0)?;
        add(&mut g, &t("attn_q_a.weight"), &[E, Q_LORA], w(E), 0.0)?;
        add(&mut g, &t("attn_q_a_norm.weight"), &[Q_LORA], 0.1, 1.0)?;
        let qb = [Q_LORA, N_HEAD * HEAD];
        add(&mut g, &t("attn_q_b.weight"), &qb, w(Q_LORA), 0.0)?;
        add(&mut g, &t("attn_kv.weight"), &[E, HEAD], w(E), 0.0)?;
        add(&mut g, &t("attn_kv_a_norm.weight"), &[HEAD], 0.1, 1.0)?;
        add(&mut g, &t("attn_sinks.weight"), &[N_HEAD], 1.0, 0.0)?;
        let per_group = N_HEAD * HEAD / O_GROUPS;
        // Flat, as the real file stores it.
        let oa = [per_group, O_LORA * O_GROUPS];
        add(&mut g, &t("attn_output_a.weight"), &oa, w(per_group), 0.0)?;
        let ob = [O_LORA * O_GROUPS, E];
        add(
            &mut g,
            &t("attn_output_b.weight"),
            &ob,
            w(O_LORA * O_GROUPS),
            0.0,
        )?;
        for which in ["attn", "ffn"] {
            let n_mix = (2 + HC) * HC;
            add(
                &mut g,
                &t(&format!("hc_{which}_fn.weight")),
                &[E * HC, n_mix],
                0.05,
                0.0,
            )?;
            add(
                &mut g,
                &t(&format!("hc_{which}_base.weight")),
                &[n_mix],
                0.5,
                0.0,
            )?;
            add(
                &mut g,
                &t(&format!("hc_{which}_scale.weight")),
                &[3],
                0.2,
                1.0,
            )?;
        }
        add(&mut g, &t("ffn_gate_inp.weight"), &[E, N_EXPERT], w(E), 0.0)?;
        add(&mut g, &t("exp_probs_b.bias"), &[N_EXPERT], 0.1, 0.0)?;
        add(&mut g, &t("ffn_gate_shexp.weight"), &[E, N_FF], w(E), 0.0)?;
        add(&mut g, &t("ffn_up_shexp.weight"), &[E, N_FF], w(E), 0.0)?;
        add(
            &mut g,
            &t("ffn_down_shexp.weight"),
            &[N_FF, E],
            w(N_FF),
            0.0,
        )?;
        for (name, k, m) in [("gate", E, N_FF), ("up", E, N_FF), ("down", N_FF, E)] {
            let v = rand(k * m * N_EXPERT, w(k), 0.0);
            let q = crate::ggml::quantize(types::MXFP4, &v, k as usize);
            let name = t(&format!("ffn_{name}_exps.weight"));
            g.add_tensor(&name, types::MXFP4, &[k, m, N_EXPERT], &q)?;
        }
    }
    g.write(path)
}
