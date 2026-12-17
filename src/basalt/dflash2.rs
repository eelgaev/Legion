//! A pack's DFlash 2 drafter (`dflash2`, RadixArk's Qwen4-35B-A3B-Dflash2 as Basalt packs it:
//! the fc, attention and MLP projections `Q8_0`, the convolutions' kernel projections, the
//! norms and the candidate selector BF16) as the drafter GGUF llama.cpp's converter writes
//! (`dflash` architecture, [`crate::spec::dflash::weights::hf_name`]'s tensor names), every
//! tensor read in place. `meta.dflash2` carries the drafter's settings and its tensor list
//! (checkpoint names, shapes outermost first, offsets in the section).

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value as Json;

use super::Pack;
use crate::ggml::{ffi, row_size, types};
use crate::gguf::{Compute, GgufWriter, Recipe, TensorInfo, Value};

/// The drafter's metadata and tensors.
pub(super) struct Drafter {
    pub meta: GgufWriter,
    pub tensors: Vec<TensorInfo>,
    pub recipes: HashMap<String, Recipe>,
}

fn ty_of(name: &str, ty: &str) -> Result<ffi::ggml_type, String> {
    Ok(match ty {
        "Q8_0" => types::Q8_0,
        "BF16" => types::BF16,
        "F16" => types::F16,
        "F32" => types::F32,
        other => return Err(format!("meta.dflash2.{name}: type `{other}`")),
    })
}

pub(super) fn build(pack: &Arc<Pack>, meta: &Json) -> Result<Drafter, String> {
    let d = meta
        .get("dflash2")
        .ok_or("the pack has no DFlash 2 drafter")?;
    let sec = pack.need(d.get("section").and_then(Json::as_str).unwrap_or("dflash2"))?;
    let num = |k: &str| {
        d.get(k)
            .and_then(Json::as_u64)
            .ok_or_else(|| format!("meta.dflash2: no `{k}`"))
    };
    let float = |k: &str| d.get(k).and_then(Json::as_f64);
    let list = d
        .get("tensors")
        .and_then(Json::as_object)
        .ok_or("meta.dflash2: no tensors")?;

    let mut tensors = Vec::with_capacity(list.len());
    let mut by_name = HashMap::new();
    let mut recipes = HashMap::new();
    for (src, e) in list {
        let name = crate::spec::dflash::weights::hf_name(src)
            .ok_or_else(|| format!("meta.dflash2: unknown tensor `{src}`"))?;
        let ty = ty_of(src, e.get("type").and_then(Json::as_str).unwrap_or(""))?;
        let mut shape: Vec<u64> = e
            .get("shape")
            .and_then(Json::as_array)
            .and_then(|a| a.iter().rev().map(Json::as_u64).collect())
            .ok_or_else(|| format!("meta.dflash2.{src}: no shape"))?;
        let (off, bytes) = (
            e.get("offset").and_then(Json::as_u64),
            e.get("bytes").and_then(Json::as_u64),
        );
        let (Some(off), Some(bytes)) = (off, bytes) else {
            return Err(format!("meta.dflash2.{src}: no offset or bytes"));
        };
        if shape.is_empty() || shape.contains(&0) || !shape[0].is_multiple_of(ggml_block(ty)) {
            return Err(format!("meta.dflash2.{src}: shape {shape:?} for {ty:?}"));
        }
        let size = row_size(ty, shape[0] as usize) as u64 * shape[1..].iter().product::<u64>();
        if size != bytes || off.checked_add(bytes).is_none_or(|end| end > sec.bytes) {
            return Err(format!(
                "meta.dflash2.{src}: {bytes} bytes at {off} (the tensor has {size}, the \
                 section {})",
                sec.bytes
            ));
        }
        while shape.len() > 1 && shape.last() == Some(&1) {
            shape.pop();
        }
        if shape.len() > 4 {
            return Err(format!(
                "meta.dflash2.{src}: shape {shape:?} has more than ggml's 4 dimensions"
            ));
        }
        if by_name.insert(name.clone(), tensors.len()).is_some() {
            return Err(format!("meta.dflash2: `{name}` twice"));
        }
        // Norms and the convolutions' base kernels multiply F32 activations: widened to F32
        // (BF16 or F16), as the safetensors drafter path loads them.
        let half = ty == types::BF16 || ty == types::F16;
        if half && (shape.len() == 1 || name.ends_with("_conv_base")) {
            let (p, at, bf16) = (pack.clone(), sec.offset + off, ty == types::BF16);
            let compute: Compute =
                Arc::new(move || Ok(super::qwen4::widen(&p.read_at(at, bytes)?, bf16)));
            recipes.insert(name.clone(), Recipe::Computed(compute));
            tensors.push(TensorInfo {
                name,
                ggml_type: types::F32,
                shape,
                file_index: 0,
                offset: 0,
                size: 2 * size,
            });
            continue;
        }
        tensors.push(TensorInfo {
            name,
            ggml_type: ty,
            shape,
            file_index: 0,
            offset: sec.offset + off,
            size,
        });
    }
    // The convolutions' kernel size: a base kernel is ggml `[n_embd, kernel, 2]`.
    let kernel = tensors
        .iter()
        .find(|t| t.name.ends_with("_conv_base"))
        .and_then(|t| t.shape.get(1).copied())
        .ok_or("meta.dflash2: no convolution base kernel")?;
    let rank = tensors
        .iter()
        .find(|t| t.name == "selector_hidden.weight")
        .and_then(|t| t.shape.get(1).copied())
        .ok_or("meta.dflash2: no candidate selector")?;

    let mut w = GgufWriter::new();
    let mut set = |k: &str, v: Value| w.set(k, &v).map(|_| ()).map_err(|e| e.to_string());
    let u = |v: u64| Value::U32(v as u32);
    let n_layer = num("layers")?;
    set("general.architecture", Value::String("dflash".into()))?;
    set("dflash.block_count", u(n_layer))?;
    let n_embd = tensors
        .iter()
        .find(|t| t.name == "enc.output_norm.weight")
        .map(|t| t.shape[0])
        .ok_or("meta.dflash2: no hidden_norm")?;
    set("dflash.embedding_length", u(n_embd))?;
    set("dflash.attention.head_count", u(num("heads")?))?;
    set("dflash.attention.head_count_kv", u(num("kv_heads")?))?;
    set("dflash.attention.key_length", u(num("head_dim")?))?;
    set("dflash.attention.value_length", u(num("head_dim")?))?;
    set("dflash.feed_forward_length", u(num("ff")?))?;
    set(
        "dflash.attention.layer_norm_rms_epsilon",
        Value::F32(float("eps").unwrap_or(1e-6) as f32),
    )?;
    set(
        "dflash.rope.freq_base",
        Value::F32(float("rope_theta").unwrap_or(10_000.0) as f32),
    )?;
    set("dflash.block_size", u(num("block")?))?;
    // The GGUF stores the layers whose inputs are read (one past the checkpoint's ids).
    let targets: Vec<Value> = d
        .get("target_layers")
        .and_then(Json::as_array)
        .and_then(|a| a.iter().map(|l| l.as_u64().map(|l| u(l + 1))).collect())
        .ok_or("meta.dflash2: no target_layers")?;
    set("dflash.target_layers", Value::Array(targets))?;
    set("tokenizer.ggml.mask_token_id", u(num("mask_token_id")?))?;
    if let Some(window) = d.get("window").and_then(Json::as_u64).filter(|&v| v > 0) {
        set("dflash.attention.sliding_window", u(window))?;
        set(
            "dflash.attention.sliding_window_pattern",
            Value::Array(vec![Value::Bool(true); n_layer as usize]),
        )?;
    }
    let causal = d.get("causal").and_then(Json::as_bool).unwrap_or(false);
    set("dflash.attention.causal", Value::Bool(causal))?;
    set("dflash.conv_kernel_size", u(kernel))?;
    set("dflash.conv_group_size", u(num("conv_group")?))?;
    set("dflash.selector_rank", u(num("rank").unwrap_or(rank)))?;
    set("dflash.selector_top_k", u(num("top_k")?))?;
    Ok(Drafter {
        meta: w,
        tensors,
        recipes,
    })
}

/// Values per block of `ty` (a row must hold whole blocks).
fn ggml_block(ty: ffi::ggml_type) -> u64 {
    if ty == types::Q8_0 { 32 } else { 1 }
}
