//! Prompt steps that run a model's top layers only for the rows something reads (#1522).
//!
//! Gemma 4 E2B and E4B keep no cache for their last layers: those compute queries only and read
//! the K and V an earlier layer wrote ([`Arch::reader_layers`]). Nothing of a prompt token is kept
//! past the last layer that writes, so the layers above need only the rows whose output is read:
//! a prompt's last token, a scored tail, the decoding sequences beside it. A chunk no row of
//! which is read stops after that last write. llama.cpp does the same for a single sequence
//! (ggml-org/llama.cpp#31356).
//!
//! The layers above run as a pass of their own ([`Upper`]) over groups of the rows kept, as if
//! the step had started at the first of them: the same attention, over the same cache.

#[cfg(doc)]
use super::arch::Arch;
use super::{Group, GroupShape, Inputs, Logits};
use crate::ggml::Tensor;

#[cfg(test)]
mod tests;

/// The top layers' part of a step whose other layers run on more rows; on the step's first
/// [`GroupShape`], so a graph's key says it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Upper {
    /// The first layer of the part.
    pub(crate) from: usize,
    /// The groups of the rows it runs on, in the step's order. Empty: no row is read, and the
    /// layers from [`Self::from`] on are not in the graph.
    pub(crate) groups: Vec<GroupShape>,
    /// Per group of [`Self::groups`], the rows of the step it holds.
    cuts: Vec<Cut>,
    /// The step captures its last layer for a head that reads the kept rows only
    /// ([`Arch::mtp_shares_kv`]): the capture has [`Self::groups`]' rows.
    pub(crate) last_hidden: bool,
}

/// Sequences `seqs` of the step's group `group`, each without its first `skip` tokens.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Cut {
    group: usize,
    seqs: std::ops::Range<usize>,
    skip: usize,
}

/// An [`Upper`] part's input tensors.
pub(crate) struct UpperInputs<'a> {
    /// The step's rows the part runs on (I32).
    pub(crate) rows: Tensor<'a>,
    /// The part's own positions, cells, attention inputs and steering factors.
    pub(crate) inputs: Inputs<'a>,
}

impl Upper {
    /// The part of a step of `groups` (`shape`) from layer `from` on; `None` when it would run
    /// on every row anyway, or on a group it cannot cut.
    fn of(
        shape: &[GroupShape],
        groups: &[Group<'_>],
        from: usize,
        last_hidden: bool,
    ) -> Option<Self> {
        // An image whose tokens see each other, or whose window is read before the step's
        // writes, needs its group whole; so do the steps that share their work over GPUs.
        if (shape.iter()).any(|g| g.spans || g.early > 0 || g.par || g.pair || g.head_half != 0) {
            return None;
        }
        let (mut kept, mut cuts) = (Vec::new(), Vec::new());
        for (gi, (sh, g)) in shape.iter().zip(groups).enumerate() {
            // Decode and verify groups stay as they are, and rows counted from the front.
            let whole = sh.verify
                || sh.tree
                || sh.n_tok == 1
                || (g.seqs.iter()).any(|s| s.logits.leading() && s.logits.rows(sh.n_tok) > 0);
            if whole {
                let mut part = sh.clone();
                part.upper = None;
                // Its image tokens' rows went in at the embeddings.
                part.img = 0;
                kept.push(part);
                cuts.push(Cut {
                    group: gi,
                    seqs: 0..sh.n_seqs,
                    skip: 0,
                });
                continue;
            }
            // Runs of sequences with as many rows read.
            let mut first = 0;
            for run in sh.logits.chunk_by(|a, b| a == b) {
                let (seqs, k) = (first..first + run.len(), run[0]);
                first = seqs.end;
                if k == 0 {
                    continue;
                }
                let mut part = sh.clone();
                part.upper = None;
                part.slot = sh.slot + seqs.start;
                part.n_seqs = seqs.len();
                part.n_tok = k;
                part.logits = run.to_vec();
                part.last_only = k == 1;
                part.img = 0;
                part.fold_at = 0;
                part.captures = Vec::new();
                if !sh.kv_slots.is_empty() {
                    part.kv_slots = sh.kv_slots[seqs.clone()].to_vec();
                }
                kept.push(part);
                cuts.push(Cut {
                    group: gi,
                    seqs,
                    skip: sh.n_tok - k,
                });
            }
        }
        let n: usize = shape.iter().map(GroupShape::tokens).sum();
        let m: usize = kept.iter().map(GroupShape::tokens).sum();
        (m < n).then_some(Self {
            from,
            groups: kept,
            cuts,
            last_hidden,
        })
    }

    /// The rows it runs on.
    pub(crate) fn n(&self) -> usize {
        self.groups.iter().map(GroupShape::tokens).sum()
    }

    /// Of a step's `captured` layers, those its graph returns: a capture of the last layer is
    /// not made in a step no row of which is read.
    pub(crate) fn returns(&self, il: usize) -> bool {
        il < self.from || !self.groups.is_empty()
    }

    /// The step's groups `groups` as the part runs them ([`Self::groups`]' data).
    pub(crate) fn cut<'b>(&self, groups: &[Group<'b>]) -> Vec<Group<'b>> {
        (self.cuts.iter())
            .map(|c| {
                let g = &groups[c.group];
                let mut seqs = g.seqs[c.seqs.clone()].to_vec();
                for s in &mut seqs {
                    if c.skip > 0 {
                        s.tokens = &s.tokens[c.skip..];
                        s.n_past += c.skip;
                        s.logits = match s.tokens.len() {
                            1 => Logits::Last,
                            _ => Logits::All,
                        };
                    }
                }
                Group {
                    slot: g.slot + c.seqs.start,
                    seqs,
                    verify: g.verify,
                }
            })
            .collect()
    }

    /// The rows of a step of `shape` it runs on, in order.
    pub(crate) fn rows(&self, shape: &[GroupShape]) -> Vec<i32> {
        let starts: Vec<usize> = (shape.iter())
            .scan(0, |at, g| {
                let start = *at;
                *at += g.tokens();
                Some(start)
            })
            .collect();
        let mut rows = Vec::with_capacity(self.n());
        for c in &self.cuts {
            let n_tok = shape[c.group].n_tok;
            for s in c.seqs.clone() {
                let at = starts[c.group] + s * n_tok;
                rows.extend((at + c.skip..at + n_tok).map(|r| r as i32));
            }
        }
        rows
    }

    /// The captured rows `part` (`width` floats each, of [`Self::rows`]) at their places among
    /// all of the step's rows; the rows no one reads are zeros.
    pub(crate) fn spread(&self, shape: &[GroupShape], part: &[f32]) -> Vec<f32> {
        let n: usize = shape.iter().map(GroupShape::tokens).sum();
        let rows = self.rows(shape);
        let width = part.len() / rows.len().max(1);
        let mut all = vec![0f32; n * width];
        if width > 0 {
            for (row, &r) in part.chunks_exact(width).zip(&rows) {
                all[r as usize * width..][..width].copy_from_slice(row);
            }
        }
        all
    }
}

/// `shape`, of `groups`, with its top layers on the rows something reads, where that leaves
/// rows out: from the first layer of `arch` that only reads caches ([`Arch::reader_layers`]), or
/// from above the highest layer in `hidden` (a drafter takes every row of the layers it
/// captures). `last_row_head`: the capture of the last of the `n_layer` layers is for a head that
/// reads the rows whose logits are asked for only, so it does not count.
pub(crate) fn with_upper(
    mut shape: Vec<GroupShape>,
    groups: &[Group<'_>],
    reader_layers: Option<usize>,
    n_layer: usize,
    hidden: &[usize],
    last_row_head: bool,
) -> Vec<GroupShape> {
    let Some(first) = reader_layers else {
        return shape;
    };
    let last_hidden = last_row_head && hidden == [n_layer - 1];
    let from = if last_hidden {
        first
    } else {
        (hidden.iter()).fold(first, |from, &il| from.max(il + 1))
    };
    if from >= n_layer {
        return shape;
    }
    let upper = Upper::of(&shape, groups, from, last_hidden);
    if let Some(g) = shape.first_mut() {
        g.upper = upper.map(Box::new);
    }
    shape
}

/// The [`Upper`] part of a step of `shape`, if it has one.
pub(crate) fn upper(shape: &[GroupShape]) -> Option<&Upper> {
    shape.first()?.upper.as_deref()
}

/// Whether prompt steps leave rows out of the top layers unless told otherwise
/// ([`super::Executor::set_reader_rows`]): `LEGION_DEBUG_READER_ROWS=0` runs every layer on
/// every row, as before. Read once.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_of(std::env::var("LEGION_DEBUG_READER_ROWS").ok().as_deref()))
}

/// [`on`] for the variable's value `v`.
fn on_of(v: Option<&str>) -> bool {
    v.is_none_or(|s| s.trim() != "0")
}
