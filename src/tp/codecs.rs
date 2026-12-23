//! Tensors that are cut because another one is: scales, and copies in another format. And
//! packed formats, whose blocks a rank makes from its own part of the checkpoint.

use std::collections::HashMap;
use std::path::PathBuf;

use super::program::{Check, Id};
use super::proof::Run;
use super::ranges::{Cut, materialize};
use crate::gguf::{GgufFile, Recipe, TensorInfo};
use crate::tp_net::shard::{glm5, qwen4};

#[cfg(test)]
mod tests;

/// What an entry of a companion tensor belongs to in its base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Companion {
    /// The whole tensor.
    Scalar,
    /// A row.
    Row,
    /// A matrix of a stack.
    Expert,
    /// A tile of `k` columns and `m` rows.
    Block { k: u64, m: u64 },
    /// The same entry (a copy in another type).
    Codes,
}

/// `child` goes with `base`; both are parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding {
    pub base: Id,
    pub child: Id,
    pub kind: Companion,
}

/// What a rank keeps of `aux`, which goes with `base` as `kind` says, where it keeps `cut` of
/// `base`. A row's scale is its whole row's, so it stays with every part of the row's columns.
pub fn companion(kind: Companion, base: &TensorInfo, aux: &TensorInfo, cut: &Cut) -> Check<Cut> {
    let dim = |t: &TensorInfo, d: usize| t.shape.get(d).copied().unwrap_or(1);
    let entries: u64 = aux.shape.iter().product();
    let fits = match kind {
        Companion::Scalar => entries == 1,
        Companion::Row => aux.shape.len() <= 1 && base.shape.len() == 2 && entries == dim(base, 1),
        Companion::Expert => entries == dim(base, 2) && aux.shape.last() == base.shape.get(2),
        Companion::Block { k, m } => {
            let tiles = |d, by: u64| by > 0 && dim(aux, d) * by == dim(base, d);
            tiles(0, k) && tiles(1, m) && dim(aux, 2) == dim(base, 2)
        }
        Companion::Codes => aux.shape == base.shape,
    };
    if !fits {
        return Err(format!(
            "{} {:?} is not {kind:?} of {} {:?}",
            aux.name, aux.shape, base.name, base.shape
        ));
    }
    let Cut::Along { dim: d, runs } = cut else {
        return Ok(Cut::All);
    };
    let along = |dim: usize| {
        Ok(Cut::Along {
            dim: dim as u8,
            runs: runs.clone(),
        })
    };
    match (kind, *d) {
        (Companion::Scalar, _) => Ok(Cut::All),
        (Companion::Row, 1) => along(0),
        (Companion::Expert, 2) => along(aux.shape.len() - 1),
        (Companion::Row | Companion::Expert, _) => Ok(Cut::All),
        (Companion::Codes, _) | (Companion::Block { .. }, 2) => Ok(cut.clone()),
        (Companion::Block { k, m }, d) => {
            let by = if d == 0 { k } else { m };
            let tiles = |r: &Run| {
                let whole = r.at.is_multiple_of(by) && r.len.is_multiple_of(by);
                whole.then_some(Run {
                    at: r.at / by,
                    len: r.len / by,
                })
            };
            let runs: Option<Vec<Run>> = runs.iter().map(tiles).collect();
            let runs = runs.ok_or_else(|| {
                format!(
                    "{}: a cut of {} inside its tiles of {by}",
                    aux.name, base.name
                )
            })?;
            Ok(Cut::Along { dim: d, runs })
        }
    }
}

/// `t` of `g` as `cut` keeps it, with its recipe in `recipes`. Experts a checkpoint ships one by
/// one are read and packed only as far as the rank keeps them; everything else is cut as
/// [`materialize`] does, a computed tensor from the whole one.
pub fn repack(
    g: &GgufFile,
    t: &TensorInfo,
    cut: &Cut,
    recipes: &mut HashMap<String, Recipe>,
) -> Check<TensorInfo> {
    let out = materialize(g, t, cut, recipes)?;
    let stack = g
        .nvfp4_stack(&t.name)
        .filter(|s| t.shape == [s.k as u64, s.rows as u64, s.experts.len() as u64] && t.size > 0);
    let (Some(stack), Cut::Along { dim, runs }) = (stack, cut) else {
        return Ok(out);
    };
    let paths: Vec<PathBuf> = g.shard_paths().map(|p| p.to_path_buf()).collect();
    let make = match (*dim, &runs[..]) {
        (0, [r]) => glm5::nvfp4_cols(stack, &paths, r.at as usize, r.len as usize),
        (1, [r]) => glm5::nvfp4_rows(stack, &paths, r.at as usize, r.len as usize),
        (2, runs) => {
            let ids: Vec<(u64, u64)> = runs.iter().map(|r| (r.at, r.len)).collect();
            qwen4::nvfp4_experts(stack, &paths, &ids, t.size / t.shape[2])
        }
        _ => return Ok(out),
    };
    recipes.insert(t.name.clone(), Recipe::Computed(make));
    Ok(out)
}
