//! A CPU-only check of a NemoChonk GGUF before a GPU load (`legion gguf check`): every tensor the
//! graph reads, by name and shape, against the parsed hyperparameters, and the types of the
//! matrices. Reads the metadata only.

use std::collections::{BTreeMap, BTreeSet};

use crate::ggml::{ffi, types};
use crate::gguf::{GgufFile, TensorInfo};
use crate::model::core::{Hparams, ModelError};
use crate::model::deepseek41::check::Report;

use super::{ARCH, Ffn, Mixer, params};

/// Matrix types the dense matmuls take on the GPU.
const DENSE: [ffi::ggml_type; 10] = [
    types::F32,
    types::F16,
    types::BF16,
    types::Q8_0,
    types::Q4_0,
    types::Q5_1,
    types::Q4_K,
    types::Q5_K,
    types::Q6_K,
    types::Q3_K,
];

/// Integer types, which no expert stack can be.
const NOT_WEIGHTS: [ffi::ggml_type; 3] = [types::I8, types::I32, types::I64];

/// The tensors the main pass reads, `name -> (shape, a matrix of a matmul)`.
fn expected(hp: &Hparams) -> BTreeMap<String, (Vec<u64>, bool)> {
    let p = params(hp).expect("nemochonk hyperparameters");
    let hc = p.n_stream as u64;
    let mut want = BTreeMap::new();
    let mut add = |name: String, shape: &[i64], matrix: bool| {
        want.insert(name, (shape.iter().map(|&x| x as u64).collect(), matrix));
    };
    let ei = hp.n_embd;
    add("token_embd.weight".into(), &[ei, hp.n_vocab], true);
    add("output.weight".into(), &[ei, hp.n_vocab], true);
    add("output_norm.weight".into(), &[ei], false);
    add("hc_head_read.weight".into(), &[hc as i64], false);
    let g = p.gdp;
    let (h, d, v, r) = (g.heads, g.d_key, g.d_value, g.rank);
    let ix = p.indexer;
    for il in 0..hp.n_layer {
        let b = |n: &str| format!("blk.{il}.{n}");
        add(b("attn_norm.weight"), &[ei], false);
        add(b("hc_attn_read.weight"), &[hc as i64], false);
        add(b("hc_attn_write.weight"), &[hc as i64], false);
        add(b("hc_attn_mix.weight"), &[hc as i64, hc as i64], false);
        match p.mixers[il] {
            Mixer::Gdp => {
                add(b("attn_q.weight"), &[ei, h * d], true);
                add(b("attn_k.weight"), &[ei, h * d * r], true);
                add(b("attn_v.weight"), &[ei, h * v * r], true);
                add(b("attn_gate.weight"), &[ei, h * v], true);
                add(b("attn_output.weight"), &[h * v, ei], true);
                add(
                    b("ssm_conv1d.weight"),
                    &[g.d_conv, g.conv_channels()],
                    false,
                );
                add(b("ssm_alpha.weight"), &[ei, h], true);
                add(b("ssm_beta.weight"), &[ei, h * r], true);
                add(b("ssm_a.weight"), &[h], false);
                add(b("ssm_dt.bias"), &[h], false);
                add(b("ssm_norm.weight"), &[h * v], false);
            }
            Mixer::Attention => {
                let hd = hp.head_dim;
                add(b("attn_q.weight"), &[ei, hd * hp.n_head], true);
                add(b("attn_k.weight"), &[ei, hd], true);
                add(b("attn_v.weight"), &[ei, hd], true);
                add(b("attn_output.weight"), &[hd * hp.n_head, ei], true);
                add(b("indexer.q_norm.weight"), &[ei], false);
                add(b("indexer.q_norm.bias"), &[ei], false);
                add(b("indexer.k_norm.weight"), &[ix.head_dim], false);
                add(b("indexer.k_norm.bias"), &[ix.head_dim], false);
                add(
                    b("indexer.attn_q_b.weight"),
                    &[ei, ix.head_dim * ix.n_head],
                    true,
                );
                add(b("indexer.attn_k.weight"), &[ei, ix.head_dim], true);
                add(b("indexer.proj.weight"), &[ei, ix.n_head], true);
            }
        }
        if p.ffn[il] == Ffn::None {
            continue;
        }
        add(b("ffn_norm.weight"), &[ei], false);
        add(b("hc_ffn_read.weight"), &[hc as i64], false);
        add(b("hc_ffn_write.weight"), &[hc as i64], false);
        add(b("hc_ffn_mix.weight"), &[hc as i64, hc as i64], false);
        match p.ffn[il] {
            Ffn::Dense(f) => {
                add(b("ffn_up.weight"), &[ei, f], true);
                add(b("ffn_down.weight"), &[f, ei], true);
            }
            Ffn::Moe(f) => {
                let (l, x) = (p.latent, hp.n_expert);
                add(b("hc_moe_read.weight"), &[hc as i64], false);
                add(b("ffn_pre_exp_norm.weight"), &[ei], false);
                add(b("ffn_gate_inp.weight"), &[ei, x], true);
                add(b("exp_probs_b.bias"), &[x], false);
                add(b("ffn_latent_down.weight"), &[ei, l], true);
                add(b("ffn_latent_up.weight"), &[l, ei], true);
                add(b("ffn_routed_norm.weight"), &[l], false);
                add(b("ffn_up_exps.weight"), &[l, f, x], false);
                add(b("ffn_down_exps.weight"), &[f, l, x], false);
                add(b("ffn_up_shexp.weight"), &[ei, f], true);
                add(b("ffn_down_shexp.weight"), &[f, ei], true);
            }
            Ffn::None => {}
        }
    }
    want
}

/// Checks the NemoChonk GGUF `g` (opened with its other shards): what the main pass reads, by
/// name and shape; the dense matrices' types; the experts' types (any weight type, MXFP4 as
/// released; an integer stack is refused); the tensors nothing reads (the MTP head, when the file
/// has it).
pub fn check(g: &GgufFile) -> Result<Report, ModelError> {
    if g.architecture().as_deref() != Some(ARCH) {
        return Err(ModelError::Unsupported(format!(
            "`gguf check` of {ARCH}: the file is {}",
            g.architecture().unwrap_or_default()
        )));
    }
    let hp = Hparams::from_gguf(g)?;
    let mut r = Report::default();
    let all: BTreeMap<String, TensorInfo> = g
        .tensors()
        .into_iter()
        .map(|t| (t.name.clone(), t))
        .collect();
    for t in all.values() {
        *r.types.entry(t.type_name()).or_default() += 1;
    }
    let mut want = expected(&hp);
    // Without an output head the graph reads the embedding in its place.
    if !all.contains_key("output.weight") {
        want.remove("output.weight");
    }
    let mut read = BTreeSet::new();
    for (name, (shape, matrix)) in &want {
        let Some(t) = all.get(name) else {
            r.missing.push(name.clone());
            continue;
        };
        read.insert(name.clone());
        r.checked += 1;
        let mut have = t.shape.clone();
        while have.len() < shape.len() {
            have.push(1);
        }
        if &have[..shape.len()] != shape.as_slice() || have[shape.len()..].iter().any(|&x| x != 1) {
            r.shapes
                .push(format!("{name}: {:?}, expected {shape:?}", t.shape));
        }
        if *matrix && !DENSE.contains(&t.ggml_type) {
            r.cuda_types.push(format!("{name}: {}", t.type_name()));
        }
        if name.ends_with("_exps.weight") && NOT_WEIGHTS.contains(&t.ggml_type) {
            r.experts.push(format!("{name}: {}", t.type_name()));
        }
    }
    let n_layer = hp.n_layer;
    for name in all.keys() {
        if read.contains(name) {
            continue;
        }
        let mtp = name
            .strip_prefix("blk.")
            .and_then(|s| s.split('.').next())
            .and_then(|s| s.parse::<usize>().ok())
            .is_some_and(|il| il >= n_layer);
        r.unread.push(if mtp {
            format!("{name} (MTP head)")
        } else {
            name.clone()
        });
    }
    Ok(r)
}
