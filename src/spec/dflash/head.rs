//! The target's output head as a DFlash drafter borrows it, cut down for drafting:
//! `--spec-draft-vocab N` keeps its first `N` rows, `--spec-draft-vocab-list` the rows of a
//! token list (#1394), `--spec-draft-lm-head q4` a 4-bit copy of them.
//!
//! A draft only changes what the target verifies, never what it emits, so the head the drafter
//! scores its block with can be cheaper than the target's own. The Qwen vocabularies are
//! roughly ordered by frequency, so the first rows are a shortlist: a token outside it is never
//! drafted (MTP's `--spec-draft-vocab` relies on the same order). On a GB10 the head is the
//! biggest matrix of a DFlash 2 pass (248,320 rows): NInfer's DFlash 2 drafts from a
//! 131,072-row 4-bit shortlist head (neroued/ninfer).

use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::ggml::{BufferType, Context, types};
use crate::gguf::{FileRange, GgufFile, Recipe};
use crate::spec::DraftLmHead;
use crate::spec::q4_head::to_q4;

use super::model::floats;
use super::weights::Store;

/// The head's name in the drafter's store.
pub const HEAD: &str = "target.output.weight";
/// Its scale's (an NVFP4 head's per-tensor scale, an FP8 head's one or per row).
pub const SCALE: &str = "target.output.scale";
/// The whole head as stored, beside a list's rows, for each sequence's conversation rows
/// (`--spec-draft-vocab-conv`): a pass reads those rows of it.
pub const FULL: &str = "target.output.full";

/// The rows of the target's head a drafter keeps.
#[derive(Debug, Clone, Copy)]
pub enum Pick<'a> {
    /// The first this many (0: all).
    First(usize),
    /// These token ids' (ascending, each below the head's rows), in that order
    /// (`--spec-draft-vocab-list`).
    List(&'a [u32]),
}

/// Whether the output head of the target GGUF at `path` (its `output.weight`, or the token
/// embeddings of a model with tied embeddings) is 16- or 32-bit (the Qwen4 NVFP4 checkpoints'
/// BF16 head), so a 4-bit copy reads a quarter of it.
pub fn is_wide(path: &Path) -> Result<bool, String> {
    let gguf = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let info = gguf
        .tensor("output.weight")
        .or_else(|| gguf.tensor("token_embd.weight"))
        .ok_or("the target model has no output head")?;
    Ok([types::BF16, types::F16, types::F32].contains(&info.ggml_type))
}

/// The rows of the output head of the target GGUF at `path` (its `output.weight`, or the token
/// embeddings of a model with tied embeddings): more than its vocabulary where it is padded.
/// `None` if it has neither.
pub fn rows(path: &Path) -> Result<Option<usize>, String> {
    let gguf = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let head = (gguf.tensor("output.weight")).or_else(|| gguf.tensor("token_embd.weight"));
    Ok(head.and_then(|t| t.shape.get(1).map(|&m| m as usize)))
}

/// Loads the rows `pick` names of the output head of the target GGUF at `path` (its
/// `output.weight`, or the token embeddings of a model with tied embeddings) as [`HEAD`], with
/// its scale's matching values as [`SCALE`]; with [`DraftLmHead::Q4`] as a 4-bit copy that has
/// the scale folded in. With `full` the whole head as stored too, as [`FULL`], where a pass can
/// read single rows of it (a head without a scale, of a type other than FP8): returns whether
/// it did.
pub fn load(
    path: &Path,
    pick: Pick<'_>,
    kind: DraftLmHead,
    full: bool,
    buft: BufferType,
) -> Result<(Store, bool), String> {
    let gguf = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let src = if gguf.tensor("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let info = gguf
        .tensor(src)
        .ok_or("the target model has no output head")?;
    let (k, m) = match info.shape[..] {
        [k, m] => (k as usize, m as usize),
        _ => {
            return Err(format!(
                "the target's `{src}` has shape {:?}, expected 2-D",
                info.shape
            ));
        }
    };
    let ty = info.ggml_type;
    let row = crate::ggml::row_size(ty, k);
    let ids = match pick {
        Pick::List(ids) => {
            if ids.is_empty() || ids.last().is_some_and(|&i| i as usize >= m) {
                return Err(format!(
                    "a draft list of {} token ids for a head of {m} rows",
                    ids.len()
                ));
            }
            Some(ids)
        }
        Pick::First(_) => None,
    };
    let rows = match pick {
        Pick::First(0) => m,
        Pick::First(n) => n.min(m),
        Pick::List(ids) => ids.len(),
    };
    // Single rows of the whole head: ggml's get_rows, which takes no FP8 bytes and no scale.
    let has_scale = src == "output.weight" && gguf.tensor("output.scale").is_some();
    let full = full && !has_scale && ty != types::I8;
    // A list or the whole head beside it: the head's bytes up to its last row read.
    let end = match ids {
        _ if full => m,
        Some(ids) => *ids.last().expect("checked above") as usize + 1,
        None => rows,
    };
    let mut all = prefix(&gguf, src, row * end)?;
    // The kept rows: a second buffer only where the whole head stays too; otherwise the read
    // bytes themselves, a list's rows moved down in place (ascending ids: never past a row
    // still to move).
    let (w, all) = if full {
        (pick_rows(&all, ids, row, rows), Some(all))
    } else {
        keep_rows(&mut all, ids, row, rows);
        (all, None)
    };
    let scale = match gguf.tensor("output.scale") {
        Some(s) if src == "output.weight" => {
            if s.ggml_type != types::F32 {
                return Err(format!(
                    "the target's `output.scale` is {}, expected F32",
                    crate::ggml::type_name(s.ggml_type)
                ));
            }
            let n = s.shape.iter().product::<u64>() as usize;
            let keep = match n {
                1 => 1,
                _ if n == m => end,
                _ => {
                    return Err(format!(
                        "the target's `output.scale` has {n} values for a head of {m} rows"
                    ));
                }
            };
            let v = floats(types::F32, &prefix(&gguf, "output.scale", 4 * keep)?, keep);
            Some(match ids {
                Some(ids) if keep > 1 => ids.iter().map(|&i| v[i as usize]).collect(),
                _ if keep > 1 => v[..rows].to_vec(),
                _ => v,
            })
        }
        _ => None,
    };
    let (head_ty, w, scale) = match kind {
        DraftLmHead::Model | DraftLmHead::Auto => (ty, w, scale),
        DraftLmHead::Q4 => {
            let (q4, bytes) = to_q4(ty, &w, scale.as_deref(), k)?;
            (q4, bytes, None)
        }
    };
    let ctx = Context::new(3, 0);
    let head = ctx
        .new_tensor(head_ty, &[k as i64, rows as i64])
        .named(HEAD);
    let scale_t = scale
        .as_ref()
        .map(|s| ctx.new_tensor(types::F32, &[s.len() as i64]).named(SCALE));
    let full_t = full.then(|| ctx.new_tensor(ty, &[k as i64, m as i64]).named(FULL));
    ctx.alloc_tensors(buft).map_err(|e| e.to_string())?;
    head.set_bytes(&w);
    if let (Some(t), Some(s)) = (scale_t, &scale) {
        t.set_f32(s);
    }
    if let (Some(t), Some(all)) = (full_t, &all) {
        t.set_bytes(all);
    }
    Ok((Store::from_context(ctx), full))
}

/// A copy of the kept rows of `all` (row `row` bytes): `ids`' rows, or the first `rows`.
pub(super) fn pick_rows(all: &[u8], ids: Option<&[u32]>, row: usize, rows: usize) -> Vec<u8> {
    match ids {
        Some(ids) => {
            let mut w = Vec::with_capacity(row * ids.len());
            for &i in ids {
                w.extend_from_slice(&all[i as usize * row..(i as usize + 1) * row]);
            }
            w
        }
        None => all[..row * rows].to_vec(),
    }
}

/// [`pick_rows`] in `all` itself, no second buffer: `ids` (ascending) rows moved down to the
/// front, then the rest cut off.
pub(super) fn keep_rows(all: &mut Vec<u8>, ids: Option<&[u32]>, row: usize, rows: usize) {
    match ids {
        Some(ids) => {
            for (j, &i) in ids.iter().enumerate() {
                let i = i as usize;
                if i != j {
                    all.copy_within(i * row..(i + 1) * row, j * row);
                }
            }
            all.truncate(row * ids.len());
        }
        None => all.truncate(row * rows),
    }
}

/// The first `n` bytes of the tensor `name` of `gguf`.
fn prefix(gguf: &GgufFile, name: &str, n: usize) -> Result<Vec<u8>, String> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| format!("the target has no `{name}`"))?;
    // A model synthesized from a Hugging Face checkpoint makes some tensors (repacked NVFP4,
    // widened scales, gathered rows) instead of pointing at a file range.
    let parts = match gguf.recipe(name) {
        Some(Recipe::Computed(f)) => {
            let mut bytes = f().map_err(|e| format!("making `{name}`: {e}"))?;
            if bytes.len() < n {
                return Err(format!("`{name}`: {} bytes made, {n} needed", bytes.len()));
            }
            bytes.truncate(n);
            return Ok(bytes);
        }
        Some(Recipe::Gather(parts)) => parts.clone(),
        None => vec![FileRange {
            file: info.file_index,
            offset: info.offset,
            len: info.size,
        }],
    };
    let shards: Vec<_> = gguf.shard_paths().collect();
    let mut out = vec![0u8; n];
    let mut done = 0;
    for p in parts {
        if done == n {
            break;
        }
        let len = (p.len as usize).min(n - done);
        let file = std::fs::File::open(shards[p.file])
            .map_err(|e| format!("{}: {e}", shards[p.file].display()))?;
        file.read_exact_at(&mut out[done..done + len], p.offset)
            .map_err(|e| format!("reading `{name}`: {e}"))?;
        done += len;
    }
    if done < n {
        return Err(format!("`{name}` has {done} bytes, {n} needed"));
    }
    Ok(out)
}
