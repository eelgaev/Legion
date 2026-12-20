//! One rank's share of a DeepSeek-V4.1-Flash (`deepseek41`) model for tensor parallelism over
//! machines (#1408): the layers' attention heads and a share of the routed experts, with the
//! metadata of the smaller model they make, so the deepseek41 graph runs on them and sums the
//! attention's and the FFN's partial outputs (`Model::tp_sum`, two all-reduces per layer).
//!
//! - **Attention by heads:** the query down-projection and its norm, the single latent
//!   (`attn_kv`, `attn_kv_a_norm`), the compressors and the indexer are mirrored, so every rank
//!   caches the same latents and index keys and selects the same positions. `attn_q_b` goes by
//!   heads (its rows), the sinks by heads, the grouped output's first projection
//!   (`attn_output_a`, one matrix per group of heads) by whole groups, and the second one
//!   (`attn_output_b`) by those groups' columns. `attention.head_count` and
//!   `attention.output_group_count` are this rank's; the groups must divide among the ranks.
//! - **Routed experts by expert** (`--tp-moe-ep`'s layout, #798): rank `r` of `n` holds experts
//!   `r·E/n ..` whole. The expert width (2304) does not split in whole 256-value blocks of the
//!   IQ2/IQ3/Q2_K formats the GGUFs use for the down projection, whole experts always do. The
//!   router and its bias are mirrored, every rank routes alike and runs the (token, expert)
//!   pairs of its own experts ([`crate::model::core::tp_ep`]).
//! - **The shared expert by its width where its down projection's blocks allow** (Q8_0: 2304 / 2
//!   is 36 blocks of 32): `ffn_gate_shexp` / `ffn_up_shexp` by rows, `ffn_down_shexp` by those
//!   columns. Where they don't (Q5_K, Q6_K: 1152 is not whole blocks of 256), the layer's shared
//!   expert is whole on one rank, layer `l` on rank `l % n`, so no rank carries them all
//!   ([`shared_cut`]). The graph adds it on the ranks that have it before the sum.
//! - Everything else (embeddings, hyper-connection mixers, norms, the Engram weights and its
//!   tables, the output head): mirrored.

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::path::PathBuf;

use super::qwen4::{Piece, apply, expert_range};
use crate::ggml::ffi;
use crate::gguf::{FileRange, GgufFile, GgufWriter, Recipe, TensorInfo, Value};

const ARCH: &str = "deepseek41";

/// Rank `rank`'s `(start, len)` of `total` items over `n` ranks: an even split.
fn even(what: &str, total: u64, n: usize, rank: usize) -> Result<(u64, u64), String> {
    let n = n as u64;
    if total == 0 || !total.is_multiple_of(n) {
        return Err(format!("{what}: {total} do not divide among {n} ranks"));
    }
    Ok((rank as u64 * total / n, total / n))
}

/// The model's shapes the cut goes by (all ranks').
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dims {
    pub n_head: u64,
    /// Latent width per head.
    pub head: u64,
    pub o_groups: u64,
    pub o_lora: u64,
    pub n_expert: u64,
}

impl Dims {
    /// From a deepseek41 GGUF's metadata.
    pub fn of(gguf: &GgufFile) -> Result<Self, String> {
        let u = |k: &str| {
            let key = format!("{ARCH}.{k}");
            gguf.get_u64(&key).ok_or_else(|| format!("{key}: missing"))
        };
        Ok(Self {
            n_head: u("attention.head_count")?,
            head: u("attention.key_length")?,
            o_groups: u("attention.output_group_count")?,
            o_lora: u("attention.output_lora_rank")?,
            n_expert: u("expert_count")?,
        })
    }
}

/// How a layer's shared expert divides among the ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shared {
    /// By its width: every rank `1/n` of it.
    Split,
    /// Whole on this rank.
    On(usize),
}

/// How layer `il`'s shared expert divides among `n` ranks, from its down projection `down`
/// (`[width, n_embd]`): by its width when each rank's columns are whole blocks of its type,
/// else whole on rank `il % n`.
pub fn shared_cut(down: &TensorInfo, il: usize, n: usize) -> Shared {
    let width = down.shape.first().copied().unwrap_or(0);
    // SAFETY: a plain lookup in ggml's type table.
    let block = unsafe { ffi::ggml_blck_size(down.ggml_type) } as u64;
    let per = width / n as u64;
    if width > 0 && width.is_multiple_of(n as u64) && block > 0 && per.is_multiple_of(block) {
        Shared::Split
    } else {
        Shared::On(il % n)
    }
}

/// How rank `rank` of `n` cuts tensor `t`; `None` for a tensor this rank leaves out (a shared
/// expert whole on another rank). `shared`: each layer's [`shared_cut`].
fn piece(
    d: &Dims,
    t: &TensorInfo,
    shared: &HashMap<usize, Shared>,
    n: usize,
    rank: usize,
) -> Result<Option<Piece>, String> {
    let Some((il, name)) = t
        .name
        .strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .and_then(|(il, name)| Some((il.parse::<usize>().ok()?, name)))
    else {
        return Ok(Some(Piece::Mirrored));
    };
    let want = |ok: bool, what: &str| -> Result<(), String> {
        if ok {
            Ok(())
        } else {
            Err(format!(
                "{}: shape {:?} is not the {what} the metadata gives",
                t.name, t.shape
            ))
        }
    };
    let ne0 = t.shape.first().copied().unwrap_or(1);
    let ne1 = t.shape.get(1).copied().unwrap_or(1);
    let last = t.shape.last().copied().unwrap_or(1);
    let (hs, hl) = even(&format!("layer {il} heads"), d.n_head, n, rank)?;
    let (gs, gl) = even(&format!("layer {il} output groups"), d.o_groups, n, rank)?;
    if !d.n_head.is_multiple_of(d.o_groups) {
        return Err(format!(
            "{} heads in {} output groups",
            d.n_head, d.o_groups
        ));
    }
    Ok(Some(match name {
        "attn_q_b.weight" => {
            want(
                t.shape.len() == 2 && ne1 == d.n_head * d.head,
                "query heads",
            )?;
            Piece::Rows(vec![(hs * d.head, hl * d.head)])
        }
        "attn_sinks.weight" => {
            want(t.shape.len() == 1 && ne0 == d.n_head, "per-head sinks")?;
            Piece::Cols(vec![(hs, hl)])
        }
        "attn_output_a.weight" => {
            want(
                t.shape.len() == 3 && last == d.o_groups && ne1 == d.o_lora,
                "grouped output projection",
            )?;
            Piece::Experts(vec![(gs, gl)])
        }
        "attn_output_b.weight" => {
            want(
                t.shape.len() == 2 && ne0 == d.o_groups * d.o_lora,
                "output projection of the groups",
            )?;
            Piece::Cols(vec![(gs * d.o_lora, gl * d.o_lora)])
        }
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" => {
            want(t.shape.len() == 3 && last == d.n_expert, "routed experts")?;
            Piece::Experts(vec![expert_range(d.n_expert, n, rank)?])
        }
        "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" | "ffn_down_shexp.weight" => {
            let cut = shared
                .get(&il)
                .copied()
                .ok_or_else(|| format!("{}: layer {il} has no ffn_down_shexp", t.name))?;
            match cut {
                Shared::On(r) if r != rank => return Ok(None),
                Shared::On(_) => Piece::Mirrored,
                Shared::Split if name == "ffn_down_shexp.weight" => {
                    let (s, l) = even(&t.name, ne0, n, rank)?;
                    Piece::Cols(vec![(s, l)])
                }
                Shared::Split => {
                    want(t.shape.len() == 2, "shared expert matrix")?;
                    let (s, l) = even(&t.name, ne1, n, rank)?;
                    Piece::Rows(vec![(s, l)])
                }
            }
        }
        _ => Piece::Mirrored,
    }))
}

/// Rank `rank`'s share of `gguf`, a deepseek41 model, over `n` ranks (see the module docs).
pub fn view(gguf: &GgufFile, rank: usize, n: usize) -> Result<GgufFile, String> {
    let arch = gguf.architecture().unwrap_or_default();
    if arch != ARCH {
        return Err(format!("architecture {arch:?}: not {ARCH}"));
    }
    let d = Dims::of(gguf)?;
    let (_, heads) = even("attention.head_count", d.n_head, n, rank)?;
    let (_, groups) = even("attention.output_group_count", d.o_groups, n, rank)?;
    let mut meta = GgufWriter::new();
    for (k, v) in gguf.metadata() {
        meta.set(&k, &v).map_err(|e| format!("{k}: {e}"))?;
    }
    for (k, v) in [
        ("attention.head_count", heads),
        ("attention.output_group_count", groups),
    ] {
        meta.set(&format!("{ARCH}.{k}"), &Value::U32(v as u32))
            .map_err(|e| format!("{k}: {e}"))?;
    }
    let paths: Vec<PathBuf> = gguf.shard_paths().map(|p| p.to_path_buf()).collect();
    let tensors = gguf.tensors();
    let shared: HashMap<usize, Shared> = tensors
        .iter()
        .filter_map(|t| {
            let il = t
                .name
                .strip_prefix("blk.")?
                .strip_suffix(".ffn_down_shexp.weight")?;
            let il = il.parse::<usize>().ok()?;
            Some((il, shared_cut(t, il, n)))
        })
        .collect();
    let mut out = Vec::new();
    let mut recipes = HashMap::new();
    for t in tensors {
        let Some(p) = piece(&d, &t, &shared, n, rank)? else {
            continue;
        };
        let s = match p {
            Piece::Experts(runs) => {
                if gguf.recipe(&t.name).is_some() {
                    return Err(format!(
                        "{}: a tensor made at load, cut along its outer axis",
                        t.name
                    ));
                }
                let last = t.shape.len() - 1;
                let per = t.size / t.shape[last];
                let mut s = t.clone();
                s.shape[last] = runs.iter().map(|r| r.1).sum();
                s.size = s.shape[last] * per;
                let parts = runs
                    .iter()
                    .map(|&(first, count)| FileRange {
                        file: t.file_index,
                        offset: t.offset + first * per,
                        len: count * per,
                    })
                    .collect();
                recipes.insert(t.name.clone(), Recipe::Gather(parts));
                s
            }
            p => apply(gguf, &paths, &t, p, &mut recipes)?,
        };
        out.push(s);
    }
    let mut cut = GgufFile::synthetic(meta, gguf.path().to_path_buf(), paths, out, recipes)
        .map_err(|e| e.to_string())?;
    cut.set_checkpoint(gguf.checkpoint());
    Ok(cut)
}
