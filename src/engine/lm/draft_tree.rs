//! Draft trees in the worker's steps (`--spec-draft-tree`, #1494): where they run, which
//! sequences take one, and the kept path after a verify step ([`crate::spec::tree`]).

use super::*;
use crate::model::core::tree::TreeKeep;
use crate::spec::tree::{MAX_SEQS, Offer, TreeCounters};

/// The models draft trees were built and checked for.
const ARCHS: [&str; 2] = [crate::model::muse::ARCH, crate::model::gemma4::ARCH];

/// Why `--spec-draft-tree` cannot run here, if so. `one_gpu`: no split of any kind;
/// `paged_old_gpu`: paged attention on a GPU below compute capability 8.0; `kernels`:
/// the attention that will run has trees for every layer's heads
/// ([`crate::model::core::paged::tree_supported`]).
pub(super) fn unsupported(
    arch: &str,
    cfg: &LmConfig,
    drafting: &Drafting,
    one_gpu: bool,
    paged_old_gpu: bool,
    kernels: bool,
) -> Option<String> {
    let why = if !ARCHS.contains(&arch) {
        format!("it is built for Muse Glimmer and Gemma 4 models, not {arch}")
    } else if drafting.block_drafts().is_none() {
        "it needs a DFlash 2 drafter (--spec dflash with a --spec-draft of that kind), whose \
         candidates it reads"
            .into()
    } else if !one_gpu {
        "it runs on one GPU, not with --tp, a layer split or several machines".into()
    } else if !cfg.cache_types.is_f16() {
        "it needs the F16 KV cache (--cache-type-k and --cache-type-v)".into()
    } else if cfg.gemma4_compact_global_kv {
        "it needs whole keys in the KV cache, not --gemma4-compact-global-kv".into()
    } else if paged_old_gpu {
        "its attention kernel needs a GPU of compute capability 8.0 or newer".into()
    } else if !kernels {
        "its attention kernel does not have this model's head sizes (Gemma 4: 26B and 31B do)"
            .into()
    } else {
        return None;
    };
    Some(format!("--spec-draft-tree: {why}"))
}

/// Whether a tree keeps the node at the end of `path`: not `open`, the token that opens a strict
/// tool call (or ends the reasoning before a required one). A tree's nodes are picked from the drafter's scores, never drawn, so as with a
/// line's point masses ([`cut_at_opener`]) the row above picks the opener as often as the model
/// has it, and the step ends there ([`ends_step`]).
pub(super) fn before_opener(path: &[u32], open: Option<u32>) -> bool {
    open.is_none() || path.last().copied() != open
}

impl Seq<'_> {
    /// Cuts the sequence's draft tree, if it has one, to `cap` drafts in a row and to what a line
    /// may draft; drops it where a verify step's rows follow their index: below `min_tokens`.
    pub(super) fn cut_tree(&mut self, cap: usize) {
        let Some(mut tree) = self.draft.tree.take() else {
            return;
        };
        let a = &self.active;
        if cap == 0 || a.constrained() || a.generated < a.min_tokens {
            return;
        }
        let c = a.constraint.as_ref();
        let ends = [
            c.and_then(Constraint::trigger),
            c.and_then(Constraint::reasoning_end),
        ];
        tree.retain(cap, |path| {
            // The ones above passed: only the last token is new.
            let mut line = path.to_vec();
            a.cut_at_budget(&mut line);
            line.len() == path.len() && ends.iter().all(|&t| before_opener(path, t))
        });
        self.draft.tree = (!tree.is_empty()).then_some(tree);
    }

    /// The rows of the sequence's verify step where they are a tree's.
    pub(super) fn tree_rows(&self, n_tok: usize) -> Option<crate::model::core::tree::TreeRows> {
        let rows = self.draft.tree.as_ref()?.rows(n_tok);
        Some(rows.expect("a planned tree fits its rows"))
    }
}

impl Worker {
    /// Whether rounds of `batch` decoding sequences may verify trees.
    pub(super) fn trees_at(&self, batch: usize) -> bool {
        self.trees.is_some() && batch <= MAX_SEQS
    }

    /// Picks the rows of a round of `decoding` and gives every sequence its tree or its line of
    /// that many ([`crate::spec::tree::TreePolicy::plan`]). `None`: no sequence has a draft.
    pub(super) fn plan_trees(&mut self, decoding: &mut [Seq<'_>]) -> Option<usize> {
        let policy = self.trees.as_mut()?;
        let span = decoding.iter().map(|s| s.n_past).max()?;
        let pass = self.depth.as_ref().and_then(|d| d.pass_ms(decoding.len()));
        let offers: Vec<Offer<'_>> = (decoding.iter())
            .map(|s| Offer {
                tree: s.draft.tree.as_ref(),
                line: &s.draft.confidence[..s.draft.tokens.len().min(s.draft.confidence.len())],
            })
            .collect();
        let plan = policy.plan(&offers, span, pass.unwrap_or(0.0))?;
        draft_log(|| format!("T {plan:?} {}", policy.debug(span, decoding.len())));
        for (seq, &tree) in decoding.iter_mut().zip(&plan.trees) {
            let n = plan.rows - 1;
            let d = &mut seq.draft;
            match (d.tree.take(), tree) {
                (Some(mut t), true) => {
                    t.truncate(n);
                    d.tokens.clone_from(&t.tokens);
                    d.confidence.clear();
                    d.tree = Some(t);
                }
                _ => {
                    // The drafts it drops are never judged, as with `--spec-block-window`.
                    if n < d.tokens.len() {
                        seq.draft_cap = n;
                    }
                    d.tokens.truncate(n);
                    d.confidence.truncate(n);
                }
            }
        }
        Some(plan.rows)
    }

    /// Moves the keys of a verified tree's rows `path` that `seq` keeps (its positions
    /// `start..n_past`) together. Before its table is cut back: the rows may lie past its end.
    pub(super) fn keep_tree(
        &mut self,
        seq: &Seq<'_>,
        start: usize,
        path: &mut Vec<usize>,
    ) -> Result<(), String> {
        path.truncate(seq.n_past - start);
        let keep = TreeKeep {
            blocks: &seq.blocks,
            ring: seq.ring,
            n_past: start,
            path,
        };
        self.exec
            .keep_tree_paths(&[keep])
            .map_err(|e| e.to_string())
    }

    /// Counts a step's verified trees and lines, and learns from them.
    pub(super) fn learn_trees(
        &mut self,
        v: &Verified,
        judged: usize,
        n_tok: usize,
        counts: &mut TreeCounters,
    ) {
        let Some(policy) = &mut self.trees else {
            if let Some(r) = &mut self.repeat {
                r.learn_line(&v.drafts.confidence, judged, v.o.accepted);
            }
            return;
        };
        match &v.drafts.tree {
            Some(tree) => {
                counts.record(n_tok, v.o.appended.len());
                policy.learn_tree(tree, &v.path, &v.o);
            }
            None => policy.learn_line(&v.drafts.confidence, judged, v.o.accepted),
        }
    }
}

/// Rows `path` of `rows` (each layer's rows of one sequence's verify step), one after another.
pub(super) fn gather(rows: &[&[f32]], n_rows: usize, path: &[usize]) -> Vec<Vec<f32>> {
    (rows.iter())
        .map(|h| {
            let w = h.len() / n_rows;
            path.iter()
                .flat_map(|&r| &h[r * w..(r + 1) * w])
                .copied()
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests;
