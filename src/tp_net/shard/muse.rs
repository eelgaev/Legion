//! One rank's share of a Muse Glimmer (`muse-glimmer`) model for tensor parallelism (`--tp`
//! over one machine's GPUs, #1437, or over machines): the heads and FFN rows of this rank, with
//! the metadata of the smaller model they make, so the graph of [`crate::model::muse`] runs on
//! them unchanged and sums the attention's and the FFN's partial outputs (two all-reduces a
//! layer), each before its post norm.
//!
//! - **Queries, their output gate and the output projection:** by query heads, `attn_q` and
//!   `attn_gate` by rows, `attn_output` by the same columns.
//! - **Keys and values:** by kv heads, each with its query heads. With fewer kv heads than ranks
//!   (Muse Glimmer 30B has 2) the ranks whose query heads read one kv head each hold it, and
//!   its cache.
//! - **FFN (SwiGLU):** `ffn_gate`/`ffn_up` by rows, `ffn_down` by the same columns
//!   ([`super::ffn_rows`], in the down projection's quantization blocks).
//! - Everything else (embeddings, norms, the per-head QK norms, the output head): mirrored.

#[cfg(test)]
mod tests;

use super::{Cut, Heads, ffn_rows, share};
use crate::ggml::ffi;
use crate::gguf::{GgufFile, TensorInfo, Value};
use crate::model::core::Hparams;
use crate::model::muse::ARCH;

/// A rank's query heads and kv heads: the first and how many of each.
pub type HeadShare = ((u64, u64), (u64, u64));

/// Rank `rank`'s query heads (first and how many) and kv heads of `n_head` over `n_kv` kv heads
/// among `n` ranks: whole kv heads each, or a kv head shared by `n / n_kv` ranks.
pub fn heads_of(n_head: u64, n_kv: u64, n: usize, rank: usize) -> Result<HeadShare, String> {
    let (n, rank) = (n as u64, rank as u64);
    if n_head == 0 || n_kv == 0 || !n_head.is_multiple_of(n) || !n_head.is_multiple_of(n_kv) {
        return Err(format!(
            "{n_head} query heads over {n_kv} kv heads do not divide among {n} ranks"
        ));
    }
    let q = (rank * n_head / n, n_head / n);
    if n_kv.is_multiple_of(n) {
        Ok((q, (rank * n_kv / n, n_kv / n)))
    } else if n.is_multiple_of(n_kv) {
        Ok((q, (rank * n_kv / n, 1)))
    } else {
        Err(format!("{n_kv} kv heads do not divide among {n} ranks"))
    }
}

/// How rank `rank` of `n` cuts tensor `t` of a model with `heads`. `down`: each layer's FFN down
/// projection's type, whose blocks the FFN rows go in (the gate and up keep the same rows).
pub fn cut(
    heads: &Heads,
    t: &TensorInfo,
    down: &dyn Fn(usize) -> Option<ffi::ggml_type>,
    n: usize,
    rank: usize,
) -> Result<Cut, String> {
    let part = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.'));
    let Some((il, name)) = part else {
        return Ok(Cut::Mirrored);
    };
    let at = il.parse::<usize>().ok();
    let Some((at, &(d, n_kv))) = at.and_then(|i| Some((i, heads.layers.get(i)?))) else {
        return Err(format!("{}: no such layer", t.name));
    };
    if let "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" = name {
        let ty = down(at).ok_or_else(|| format!("{}: no down projection", t.name))?;
        // SAFETY: a pure lookup in ggml's type table.
        let block = unsafe { ffi::ggml_blck_size(ty) } as u64;
        let (start, len) = ffn_rows(heads.n_ff[at], block, n, rank)?;
        let (axis, cut) = match name {
            "ffn_down.weight" => (0, Cut::Cols { start, len }),
            _ => (1, Cut::Rows { start, len }),
        };
        if t.shape.len() != 2 || t.shape[axis] != heads.n_ff[at] {
            return Err(format!("{}: shape {:?}", t.name, t.shape));
        }
        return Ok(cut);
    }
    let (axis, want) = match name {
        "attn_q.weight" | "attn_gate.weight" => (1, heads.n_head * d),
        "attn_k.weight" | "attn_v.weight" => (1, n_kv * d),
        "attn_output.weight" => (0, heads.n_head * d),
        // Everything mirrored.
        _ => return super::cut(heads, t, n, rank),
    };
    if t.shape.len() != 2 || t.shape[axis] != want {
        return Err(format!(
            "{}: shape {:?} is not what this layer's heads give ({want})",
            t.name, t.shape
        ));
    }
    let (q, kv) = heads_of(heads.n_head, n_kv, n, rank).map_err(|e| format!("layer {il}: {e}"))?;
    let (first, len) = if name == "attn_k.weight" || name == "attn_v.weight" {
        kv
    } else {
        q
    };
    let (start, len) = (first * d, len * d);
    if axis == 1 {
        return Ok(Cut::Rows { start, len });
    }
    // SAFETY: a pure lookup in ggml's type table.
    let block = unsafe { ffi::ggml_blck_size(t.ggml_type) } as u64;
    if !start.is_multiple_of(block) || !len.is_multiple_of(block) {
        return Err(format!(
            "{}: columns {start}..{} are not whole blocks of {block}",
            t.name,
            start + len
        ));
    }
    Ok(Cut::Cols { start, len })
}

/// Rank `rank`'s share of `gguf` over `n` ranks (see the module docs).
pub fn view(gguf: &GgufFile, rank: usize, n: usize) -> Result<GgufFile, String> {
    let hp = Hparams::from_gguf(gguf).map_err(|e| e.to_string())?;
    if crate::model::muse::params(&hp).is_none() {
        return Err(format!("architecture {:?}: not {ARCH}", hp.arch.name()));
    }
    let n_ff = gguf
        .get_u64(&format!("{ARCH}.feed_forward_length"))
        .ok_or_else(|| format!("{ARCH}.feed_forward_length"))?;
    let (d, n_kv) = (hp.head_dim as u64, hp.n_head_kv as u64);
    let heads = Heads {
        layers: vec![(d, n_kv); hp.n_layer],
        n_head: hp.n_head as u64,
        n_ff: vec![n_ff; hp.n_layer],
    };
    let (q, kv) = heads_of(heads.n_head, n_kv, n, rank)?;
    ffn_rows(n_ff, 1, n, rank)?;
    let u = |v: u64| Value::U32(v as u32);
    let meta = [
        ("attention.head_count", u(q.1)),
        ("attention.head_count_kv", u(kv.1)),
        // Said, not derived from this rank's heads.
        ("attention.key_length", u(d)),
        ("attention.value_length", u(d)),
        ("rope.dimension_count", u(hp.n_rot as u64)),
    ];
    let down = |il: usize| {
        gguf.tensor(&format!("blk.{il}.ffn_down.weight"))
            .map(|t| t.ggml_type)
    };
    share(gguf, &heads, ARCH, &meta, &|t| {
        cut(&heads, t, &down, n, rank)
    })
}
