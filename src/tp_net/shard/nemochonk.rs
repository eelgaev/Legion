//! One rank's share of a NemoChonk (`nemochonk`) GGUF, or of its MTP head, for tensor
//! parallelism over a GPU pair (`--tp 2`, #1439): the layers' heads and the experts' rows of
//! this rank, with the metadata of the smaller model they make, so the graph
//! ([`crate::model::nemochonk`]) runs on them and sums the partial outputs.
//!
//! - **Gated DeltaProduct:** by heads. A head has one query, `rank` keys and `rank` values, laid
//!   out `[dims, heads, rank]`, so `attn_k`, `attn_v` and `ssm_beta` give one range of rows per
//!   Householder step; `ssm_conv1d` follows the joined q, k and v channels, `attn_output` the
//!   heads' columns. The recurrent and conv states follow from the heads.
//! - **Multi-query attention:** the query heads (`attn_q` rows, `attn_output` columns). There is
//!   one KV head, which every query head reads: `attn_k` and `attn_v` are mirrored, so every
//!   rank keeps the whole KV cache. The indexer is mirrored too (every rank picks the same
//!   positions).
//! - **Latent MoE:** every routed expert's rows (`ffn_up_exps` rows, `ffn_down_exps` columns).
//!   Every rank runs every routed expert at `1/n` of its width: the work is even whatever the
//!   routing, and a rank's expert cache holds its part of an expert, so the GPUs' caches hold
//!   nothing twice. Router and latent projections: mirrored.
//! - Everything else (the shared expert and the dense FFNs, which the graph shares out by
//!   tokens; streams, norms, embeddings, output head, the MTP head's `nextn.*`): mirrored.

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::path::PathBuf;

use super::even;
use super::qwen4::{self, Piece};
use crate::ggml::{self, ffi};
use crate::gguf::{GgufFile, GgufWriter, TensorInfo, Value};
use crate::model::core::Hparams;
use crate::model::nemochonk::{ARCH, Ffn, Gdp, Mixer, params};

/// The whole model's shapes the cut goes by.
struct Dims {
    n_head: u64,
    head_dim: u64,
    gdp: Gdp,
}

/// Heads `mine` (`(first, count)`) of each of `steps` runs of `total` heads, `unit` rows a
/// head, from row `at`: one range per run.
fn per_step(at: u64, total: u64, steps: u64, unit: u64, mine: (u64, u64)) -> Vec<(u64, u64)> {
    (0..steps)
        .map(|s| (at + (s * total + mine.0) * unit, mine.1 * unit))
        .collect()
}

/// How rank `rank` of `n` cuts tensor `t` (see the module docs), of a layer whose mixer is
/// attention (`attention`) or DeltaProduct.
fn piece(
    d: &Dims,
    t: &TensorInfo,
    attention: bool,
    n: usize,
    rank: usize,
) -> Result<Piece, String> {
    let Some((_, name)) = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
        return Ok(Piece::Mirrored);
    };
    let ne0 = t.shape.first().copied().unwrap_or(1);
    let ne1 = t.shape.get(1).copied().unwrap_or(1);
    let g = &d.gdp;
    let (h, dk) = (g.heads as u64, g.d_key as u64);
    let (dv, r) = (g.d_value as u64, g.rank as u64);
    let heads = even("DeltaProduct heads", h, n, rank)?;
    let q = even("query heads", d.n_head, n, rank)?;
    // One run of ranges over `want` rows (or columns) in all.
    let runs = |have: u64, want: u64, steps: u64, unit: u64| -> Result<Vec<(u64, u64)>, String> {
        if have != want {
            return Err(format!(
                "{}: shape {:?} is not what the metadata gives ({want})",
                t.name, t.shape
            ));
        }
        Ok(per_step(0, h, steps, unit, heads))
    };
    Ok(match (name, attention) {
        ("attn_q.weight", true) => {
            if ne1 != d.n_head * d.head_dim {
                return Err(format!("{}: {ne1} rows of queries", t.name));
            }
            Piece::Rows(vec![(q.0 * d.head_dim, q.1 * d.head_dim)])
        }
        ("attn_output.weight", true) => {
            if ne0 != d.n_head * d.head_dim {
                return Err(format!("{}: {ne0} columns of heads", t.name));
            }
            Piece::Cols(vec![(q.0 * d.head_dim, q.1 * d.head_dim)])
        }
        ("attn_q.weight", false) => Piece::Rows(runs(ne1, h * dk, 1, dk)?),
        ("attn_k.weight", false) => Piece::Rows(runs(ne1, h * r * dk, r, dk)?),
        ("attn_v.weight", false) => Piece::Rows(runs(ne1, h * r * dv, r, dv)?),
        ("attn_gate.weight", false) => Piece::Rows(runs(ne1, h * dv, 1, dv)?),
        ("attn_output.weight", false) => Piece::Cols(runs(ne0, h * dv, 1, dv)?),
        ("ssm_conv1d.weight", false) => {
            let mut rows = runs(ne1, h * (dk + r * (dk + dv)), 1, dk)?;
            rows.extend(per_step(h * dk, h, r, dk, heads));
            rows.extend(per_step(h * dk * (1 + r), h, r, dv, heads));
            Piece::Rows(rows)
        }
        ("ssm_alpha.weight", false) => Piece::Rows(runs(ne1, h, 1, 1)?),
        ("ssm_beta.weight", false) => Piece::Rows(runs(ne1, h * r, r, 1)?),
        ("ssm_a.weight" | "ssm_a" | "ssm_dt.bias", false) => Piece::Cols(runs(ne0, h, 1, 1)?),
        ("ssm_norm.weight", false) => Piece::Cols(runs(ne0, h * dv, 1, dv)?),
        ("ffn_up_exps.weight" | "ffn_down_exps.weight", _) => {
            let down = name.starts_with("ffn_down");
            let n_ff = if down { ne0 } else { ne1 };
            // SAFETY: a constant of the type.
            let block = unsafe { ffi::ggml_blck_size(t.ggml_type) } as u64;
            let part = even(&format!("{}: expert rows", t.name), n_ff, n, rank)?;
            if !part.1.is_multiple_of(block) {
                return Err(format!(
                    "{}: {n_ff} expert rows do not split among {n} ranks in whole blocks of \
                     {block} ({})",
                    t.name,
                    ggml::type_name(t.ggml_type)
                ));
            }
            if down {
                Piece::Cols(vec![part])
            } else {
                Piece::Rows(vec![part])
            }
        }
        // Weight scales or adapters of a checkpoint this rule does not know how to cut.
        _ if name.ends_with("_exps.scale") => {
            return Err(format!("{}: per-expert scales are not split yet", t.name));
        }
        _ => Piece::Mirrored,
    })
}

/// Rank `rank`'s share of `gguf`, a NemoChonk model or its MTP head, over `n` ranks (see the
/// module docs).
pub fn view(gguf: &GgufFile, rank: usize, n: usize) -> Result<GgufFile, String> {
    let hp = Hparams::from_gguf(gguf).map_err(|e| e.to_string())?;
    let p = params(&hp).ok_or("not a NemoChonk model")?;
    let d = Dims {
        n_head: hp.n_head as u64,
        head_dim: hp.head_dim as u64,
        gdp: p.gdp,
    };
    let mut meta = GgufWriter::new();
    for (k, v) in gguf.metadata() {
        meta.set(&k, &v).map_err(|e| format!("{k}: {e}"))?;
    }
    let mut set = |k: &str, v: Value| {
        meta.set(&format!("{ARCH}.{k}"), &v)
            .map(|_| ())
            .map_err(|e| format!("{k}: {e}"))
    };
    let u = |v: u64| Value::U32(v as u32);
    let heads = even("DeltaProduct heads", p.gdp.heads as u64, n, rank)?.1;
    set(
        "attention.head_count",
        u(even("query heads", d.n_head, n, rank)?.1),
    )?;
    set("ssm.group_count", u(heads))?;
    set("ssm.time_step_rank", u(heads))?;
    set("ssm.inner_size", u(heads * p.gdp.d_value as u64))?;
    let ff: Vec<Value> = p
        .ffn
        .iter()
        .map(|f| match f {
            Ffn::Moe(w) => u(*w as u64 / n as u64),
            _ => u(0),
        })
        .collect();
    set("expert_feed_forward_length", Value::Array(ff))?;

    let paths: Vec<PathBuf> = gguf.shard_paths().map(|p| p.to_path_buf()).collect();
    let mut out = Vec::new();
    let mut recipes = HashMap::new();
    for t in gguf.tensors() {
        let il = t
            .name
            .strip_prefix("blk.")
            .and_then(|r| r.split('.').next())
            .and_then(|s| s.parse::<usize>().ok());
        // The MTP head's block, past the mixers, is an attention layer.
        let attention =
            il.is_some_and(|il| p.mixers.get(il).is_none_or(|&m| m == Mixer::Attention));
        let cut = piece(&d, &t, attention, n, rank)?;
        out.push(qwen4::apply(gguf, &paths, &t, cut, &mut recipes)?);
    }
    let mut share = GgufFile::synthetic(meta, gguf.path().to_path_buf(), paths, out, recipes)
        .map_err(|e| e.to_string())?;
    share.set_checkpoint(gguf.checkpoint());
    Ok(share)
}
