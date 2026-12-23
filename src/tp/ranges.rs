//! A rank's part of a tensor, as bytes: which ones, and a recipe that reads them.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use super::program::Check;
use super::proof::Run;
use crate::ggml;
use crate::gguf::{FileRange, GgufFile, Recipe, TensorInfo};

#[cfg(test)]
mod tests;

/// What a rank keeps of a tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cut {
    All,
    /// These entries of dimension `dim`, in this order.
    Along {
        dim: u8,
        runs: Vec<Run>,
    },
}

/// `count` bytes from byte `offset` of a tensor on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bytes {
    pub offset: u64,
    pub count: u64,
}

/// More ranges than this are cut from the whole tensor in memory, not read one by one.
const MANY: usize = 1 << 16;

/// The shape of what `cut` keeps of `t` and where that is in it, in order.
pub fn slices(t: &TensorInfo, cut: &Cut) -> Check<(Vec<u64>, Vec<Bytes>)> {
    let bad = |why: String| Err(format!("{}: {why}", t.name));
    let Cut::Along { dim, runs } = cut else {
        let all = Bytes {
            offset: 0,
            count: t.size,
        };
        return Ok((t.shape.clone(), vec![all]));
    };
    let d = *dim as usize;
    let Some(&size) = t.shape.get(d) else {
        return bad(format!("no dim {dim} in {:?}", t.shape));
    };
    let block = ggml::block_size(t.ggml_type) as u64;
    let mut take = 0u64;
    for r in runs {
        let end = r.at.checked_add(r.len).filter(|&e| r.len > 0 && e <= size);
        if end.is_none() {
            return bad(format!("{} entries from {} of {size}", r.len, r.at));
        }
        if d == 0 && !(r.at.is_multiple_of(block) && r.len.is_multiple_of(block)) {
            let (at, len) = (r.at, r.len);
            return bad(format!(
                "columns {at}+{len} are not whole blocks of {block}"
            ));
        }
        take = take.checked_add(r.len).ok_or("too many entries")?;
    }
    if take == 0 {
        return bad("nothing kept".into());
    }
    // The tensor without gaps: `outer` times `size` steps of `unit` bytes.
    let row = |n: u64| usize::try_from(n).map(|n| ggml::row_size(t.ggml_type, n) as u64);
    let per_block = row(block).map_err(|e| e.to_string())?;
    let inner = |to: usize| (t.shape[..to].iter()).try_fold(1u64, |n, &s| n.checked_mul(s));
    let (Some(all), Some(faster)) = (inner(t.shape.len()), inner(d)) else {
        return bad(format!("shape {:?}", t.shape));
    };
    let bytes = |entries: u64| (entries / block).checked_mul(per_block);
    if !t.shape[0].is_multiple_of(block) || bytes(all) != Some(t.size) {
        return bad(format!("{} bytes for shape {:?}", t.size, t.shape));
    }
    let outer = all / faster / size;
    let mut out: Vec<Bytes> = Vec::new();
    for o in 0..outer {
        for r in runs {
            let offset = bytes((o * size + r.at) * faster).ok_or("too many bytes")?;
            let count = bytes(r.len * faster).ok_or("too many bytes")?;
            match out.last_mut() {
                Some(l) if l.offset + l.count == offset => l.count += count,
                _ => out.push(Bytes { offset, count }),
            }
        }
    }
    let mut shape = t.shape.clone();
    shape[d] = take;
    Ok((shape, out))
}

/// `t` of `g` as `cut` keeps it: its new shape and size, with a recipe for its bytes in
/// `recipes`. What is a range of a file stays one; the rest is cut from the whole tensor in
/// memory.
pub fn materialize(
    g: &GgufFile,
    t: &TensorInfo,
    cut: &Cut,
    recipes: &mut HashMap<String, Recipe>,
) -> Check<TensorInfo> {
    let made = g.recipe(&t.name);
    if *cut == Cut::All {
        recipes.extend(made.map(|r| (t.name.clone(), r.clone())));
        return Ok(t.clone());
    }
    let (shape, bytes) = slices(t, cut)?;
    let size = bytes.iter().map(|b| b.count).sum();
    let from_files = match made {
        None => {
            let whole = FileRange {
                file: t.file_index,
                offset: t.offset,
                len: t.size,
            };
            Some(gather(&[whole], &bytes)?)
        }
        Some(Recipe::Gather(parts)) => Some(gather(parts, &bytes)?),
        Some(Recipe::Computed(_)) => None,
    };
    let recipe = match from_files {
        Some(ranges) if ranges.len() <= MANY => Recipe::Gather(ranges),
        _ => {
            let paths: Vec<PathBuf> = g.shard_paths().map(|p| p.to_path_buf()).collect();
            // Checks that the whole tensor has its size.
            let whole = crate::tp_net::shard::whole_bytes(g, &paths, t);
            Recipe::Computed(Arc::new(move || {
                let w = whole()?;
                let mut out = Vec::with_capacity(size as usize);
                for b in &bytes {
                    out.extend_from_slice(&w[b.offset as usize..(b.offset + b.count) as usize]);
                }
                Ok(out)
            }))
        }
    };
    recipes.insert(t.name.clone(), recipe);
    Ok(TensorInfo {
        shape,
        size,
        ..t.clone()
    })
}

/// The files' ranges of `bytes` of the tensor that is `parts` back to back.
fn gather(parts: &[FileRange], bytes: &[Bytes]) -> Check<Vec<FileRange>> {
    let mut starts = Vec::with_capacity(parts.len());
    let mut at = 0u64;
    for p in parts {
        starts.push(at);
        at = at.checked_add(p.len).ok_or("too many bytes")?;
    }
    let mut out = Vec::new();
    for b in bytes {
        let (mut from, end) = (b.offset, b.offset + b.count);
        if end > at {
            return Err(format!("bytes {from}..{end} of {at}"));
        }
        let mut i = starts.partition_point(|&s| s <= from) - 1;
        while from < end {
            let skip = from - starts[i];
            let len = (parts[i].len - skip).min(end - from);
            if len > 0 {
                out.push(FileRange {
                    file: parts[i].file,
                    offset: parts[i].offset + skip,
                    len,
                });
            }
            from += len;
            i += 1;
        }
    }
    Ok(out)
}
