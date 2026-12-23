//! DeepSeek-V4.1-Flash's Engram in llama.cpp's PLE layout, opened as the layout the
//! `deepseek41` loader reads.
//!
//! Newer llama.cpp converters (the unsloth DeepSeek-V4.1-Flash-1214 GGUFs) store the Engram
//! the way qwen4exp stores its n-gram table:
//! - one table `per_layer_token_embd.weight` (`[dim, rows]`) holding every Engram layer's
//!   rows back to back, its hash heads' row ranges given by `{arch}.ple.head_offsets` (from the
//!   table's first row, so the second layer's start past the first layer's rows);
//! - the hash parameters as metadata: `ple.layers`, `ple.ngram_size`, `ple.heads_per_ngram`,
//!   `embedding_length_per_layer_input` (the row width), `ple.layer_multipliers` (`ngram` per
//!   layer), `ple.head_vocab_sizes` (the primes), `engram.token_map` and
//!   `engram.pad_token_id`;
//! - per Engram layer `blk.{l}.engram_kv.weight` (the older files' `engram_wkv`) and
//!   `blk.{l}.engram_gate.weight`: the product of the older files' `engram_q` and `engram_k`,
//!   which the reference only ever uses multiplied (`engram.py`);
//! - the grouped output projection `attn_output_a` flat, `[n_embd, o_lora * groups]`.
//!
//! The model opens with the older names at the same bytes, nothing copied: each layer's table
//! is its plain byte range of the shared one (`blk.{l}.engram_embd.weight`, a row of a ggml
//! tensor is one contiguous run of bytes), its heads' offsets counted from that range's start;
//! `engram_kv` is `engram_wkv`, `engram_gate` is `engram_q`, `engram_k` is all ones and
//! `attn_output_a` is `[n_embd, o_lora, groups]`; the hash parameters are the small tensors
//! the older files ship (`engram_token_map`, `engram_primes`, `engram_offsets`,
//! `engram_multipliers`), made from the metadata at load.
//! The rest of the loader, the lookup table over the SSD ([`crate::model::deepseek41::engram`])
//! and `legion gguf check` see one layout.

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use super::synth::{Recipe, Synthetic};
use super::{GgufError, GgufFile, TensorInfo};
use crate::ggml::{self, types};

/// The architecture whose files may hold the layout.
const ARCH: &str = "deepseek41";

/// The shared table.
pub const TABLE: &str = "per_layer_token_embd.weight";

/// The integers of the metadata array `{ARCH}.{key}`.
fn ints(g: &GgufFile, key: &str) -> Result<Vec<u64>, String> {
    let full = format!("{ARCH}.{key}");
    let v = g.get(&full).ok_or_else(|| format!("`{full}` is missing"))?;
    let a = v
        .as_array()
        .ok_or_else(|| format!("`{full}` is not an array"))?;
    a.iter()
        .map(|x| {
            x.as_u64()
                .ok_or_else(|| format!("`{full}` holds {x:?}, not an integer"))
        })
        .collect()
}

fn int(g: &GgufFile, key: &str) -> Result<u64, String> {
    let full = format!("{ARCH}.{key}");
    g.get_u64(&full)
        .ok_or_else(|| format!("`{full}` is missing"))
}

/// A tensor made in memory at load.
fn constant(
    name: &str,
    ty: ggml::ffi::ggml_type,
    shape: Vec<u64>,
    bytes: Vec<u8>,
) -> (TensorInfo, Recipe) {
    let t = TensorInfo {
        name: name.to_string(),
        ggml_type: ty,
        shape,
        file_index: 0,
        offset: 0,
        size: bytes.len() as u64,
    };
    (t, Recipe::Computed(Arc::new(move || Ok(bytes.clone()))))
}

/// `t`'s shape, the grouped output projection's `[n_embd, o_lora * groups]` as the
/// `[n_embd, o_lora, groups]` the loader reads (the same rows in the same order).
fn grouped(t: &TensorInfo, groups: u64) -> Result<Vec<u64>, String> {
    if !t.name.ends_with(".attn_output_a.weight") || t.shape.len() != 2 {
        return Ok(t.shape.clone());
    }
    if groups == 0 || t.shape[1] % groups != 0 {
        return Err(format!(
            "`{}` of shape {:?} in {groups} output groups",
            t.name, t.shape
        ));
    }
    Ok(vec![t.shape[0], t.shape[1] / groups, groups])
}

/// The older layout's tensors in place of the PLE layout's (see the module docs): `tensors` less
/// the shared table and the renamed weights, plus the per-layer tables and the hash tensors with
/// their recipes.
fn convert(
    g: &GgufFile,
    tensors: &[TensorInfo],
) -> Result<(Vec<TensorInfo>, HashMap<String, Recipe>), String> {
    let layers = ints(g, "ple.layers")?;
    let ngram = int(g, "ple.ngram_size")? as usize;
    let heads = int(g, "ple.heads_per_ngram")? as usize;
    let dim = int(g, "embedding_length_per_layer_input")?;
    let mult = ints(g, "ple.layer_multipliers")?;
    let offsets = ints(g, "ple.head_offsets")?;
    let primes = ints(g, "ple.head_vocab_sizes")?;
    let map = ints(g, "engram.token_map")?;
    let pad = int(g, "engram.pad_token_id")?;
    // Every product of the metadata's counts checked: a malformed file (say heads_per_ngram
    // 2^63) must be an error here, not a wrapped length that passes the checks and panics later.
    let too_big = || format!("Engram metadata out of range: n-grams up to {ngram}, {heads} heads");
    let nl = layers.len();
    let cols = ngram
        .saturating_sub(1)
        .checked_mul(heads)
        .ok_or_else(too_big)?;
    if nl == 0 || cols == 0 || dim == 0 {
        return Err(format!(
            "an Engram of {nl} layers, {cols} heads of {dim} values"
        ));
    }
    let n_mult = nl.checked_mul(ngram).ok_or_else(too_big)?;
    let n_heads = nl.checked_mul(cols).ok_or_else(too_big)?;
    if mult.len() != n_mult || offsets.len() != n_heads || primes.len() != n_heads {
        return Err(format!(
            "{} multipliers, {} offsets and {} primes for {nl} layers of {cols} heads \
             (n-grams up to {ngram})",
            mult.len(),
            offsets.len(),
            primes.len()
        ));
    }
    if pad as usize >= map.len() || primes.iter().any(|&p| p < 2) {
        return Err(format!(
            "pad token {pad} of a {}-token map, primes from {}",
            map.len(),
            primes.iter().min().unwrap_or(&0)
        ));
    }
    let table = tensors
        .iter()
        .find(|t| t.name == TABLE)
        .ok_or_else(|| format!("`{TABLE}` is missing"))?;
    let row = ggml::row_size(
        table.ggml_type,
        usize::try_from(dim).map_err(|_| too_big())?,
    ) as u64;
    let n_rows = table.shape.get(1).copied().unwrap_or(0);
    if table.shape.len() != 2
        || table.shape[0] != dim
        || row.checked_mul(n_rows) != Some(table.size)
    {
        return Err(format!(
            "`{TABLE}` of shape {:?} ({} bytes), rows of {dim}",
            table.shape, table.size
        ));
    }

    let mut out: Vec<TensorInfo> = Vec::with_capacity(tensors.len() + 2 * nl + 4);
    let mut recipes = HashMap::new();
    // Each layer's table: the rows its heads cover, its offsets from their start.
    let mut local = Vec::with_capacity(n_heads);
    for (li, &l) in layers.iter().enumerate() {
        if li > 0 && l <= layers[li - 1] {
            return Err(format!("Engram layers {layers:?} out of order"));
        }
        let heads = li * cols..(li + 1) * cols;
        let base = offsets[heads.clone()].iter().copied().min().unwrap_or(0);
        let end = heads
            .clone()
            .map(|c| offsets[c].checked_add(primes[c]))
            .try_fold(0u64, |m, e| e.map(|e| m.max(e)))
            .ok_or_else(|| format!("Engram layer {l}'s head offsets out of range"))?;
        if end > n_rows {
            return Err(format!(
                "Engram layer {l}'s heads reach row {end} of the {n_rows}-row `{TABLE}`"
            ));
        }
        local.extend(heads.map(|c| offsets[c] - base));
        out.push(TensorInfo {
            name: format!("blk.{l}.engram_embd.weight"),
            shape: vec![dim, end - base],
            offset: table.offset + base * row,
            size: (end - base) * row,
            ..table.clone()
        });
    }
    // Only a flat `attn_output_a` needs it.
    let groups = int(g, "attention.output_group_count").unwrap_or(0);
    let renamed: HashMap<String, String> = layers
        .iter()
        .flat_map(|l| {
            [
                (
                    format!("blk.{l}.engram_kv.weight"),
                    format!("blk.{l}.engram_wkv.weight"),
                ),
                (
                    format!("blk.{l}.engram_gate.weight"),
                    format!("blk.{l}.engram_q.weight"),
                ),
            ]
        })
        .collect();
    for t in tensors {
        if t.name == TABLE {
            continue;
        }
        match renamed.get(&t.name) {
            Some(name) => out.push(TensorInfo {
                name: name.clone(),
                ..t.clone()
            }),
            None => out.push(TensorInfo {
                shape: grouped(t, groups)?,
                ..t.clone()
            }),
        }
    }
    // `engram_k`: ones, so that the gate is `engram_q · engram_k` as before.
    for &l in &layers {
        let gate = tensors
            .iter()
            .find(|t| t.name == format!("blk.{l}.engram_gate.weight"))
            .ok_or_else(|| format!("`blk.{l}.engram_gate.weight` is missing"))?;
        let n = gate
            .shape
            .iter()
            .try_fold(1u64, |a, &d| a.checked_mul(d))
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| n.checked_mul(4).is_some())
            .ok_or_else(|| format!("`blk.{l}.engram_gate.weight` of shape {:?}", gate.shape))?;
        let ones = std::iter::repeat_n(1f32.to_le_bytes(), n)
            .flatten()
            .collect();
        let (t, r) = constant(
            &format!("blk.{l}.engram_k.weight"),
            types::F32,
            gate.shape.clone(),
            ones,
        );
        recipes.insert(t.name.clone(), r);
        out.push(t);
    }
    let i64s =
        |v: &[u64]| -> Vec<u8> { v.iter().flat_map(|&x| (x as i64).to_le_bytes()).collect() };
    let map_bytes: Vec<u8> = map.iter().flat_map(|&x| (x as i32).to_le_bytes()).collect();
    for (t, r) in [
        constant(
            "engram_token_map.weight",
            types::I32,
            vec![map.len() as u64],
            map_bytes,
        ),
        constant(
            "engram_primes.weight",
            types::I64,
            vec![cols as u64, nl as u64],
            i64s(&primes),
        ),
        constant(
            "engram_offsets.weight",
            types::I64,
            vec![cols as u64, nl as u64],
            i64s(&local),
        ),
        constant(
            "engram_multipliers.weight",
            types::I64,
            vec![ngram as u64, nl as u64],
            i64s(&mult),
        ),
    ] {
        recipes.insert(t.name.clone(), r);
        out.push(t);
    }
    Ok((out, recipes))
}

/// `model` in the older Engram layout if it holds the PLE one (unchanged otherwise).
pub(super) fn apply(mut model: GgufFile) -> Result<GgufFile, GgufError> {
    let arch = model.architecture().unwrap_or_default();
    if arch != ARCH || model.is_synthetic() || model.get(&format!("{ARCH}.ple.layers")).is_none() {
        return Ok(model);
    }
    let tensors = model.tensors();
    if !tensors.iter().any(|t| t.name == TABLE) {
        // The table's shard is not there: the architecture names what it lacks.
        return Ok(model);
    }
    let (tensors, recipes) = convert(&model, &tensors).map_err(|reason| GgufError::Split {
        path: model.path().to_path_buf(),
        reason: format!("DeepSeek-V4.1 Engram (PLE layout): {reason}"),
    })?;
    let by_name: HashMap<String, usize> = tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), i))
        .collect();
    if by_name.len() != tensors.len() {
        return Err(GgufError::Split {
            path: model.path().to_path_buf(),
            reason: "DeepSeek-V4.1 Engram: the file holds both layouts' tensors".into(),
        });
    }
    let files = model.shard_paths().map(|p| p.to_path_buf()).collect();
    model.synth = Some(Box::new(Synthetic {
        files,
        tensors,
        by_name,
        recipes,
        sources: HashMap::new(),
        stacks: HashMap::new(),
        checkpoint: None,
    }));
    Ok(model)
}
