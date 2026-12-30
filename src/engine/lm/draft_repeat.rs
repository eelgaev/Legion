//! Repeated text behind a drafter's block in the worker's steps (`--spec-draft-repeat`, #1501):
//! where it runs, the round it changes, and what became of the drafts it added
//! ([`crate::spec::repeat`]).

use super::*;
use crate::spec::repeat::{Added, Base, Block, RepeatCounters, follow};
use crate::spec::tree::DraftTree;

/// Why `--spec-draft-repeat` cannot run here, if so. `one_gpu`: no split of any kind. `k`: the
/// drafts of a block.
pub(super) fn unsupported(
    arch: &str,
    drafting: &Drafting,
    one_gpu: bool,
    rows: usize,
    k: usize,
) -> Option<String> {
    let why = if arch != crate::model::muse::ARCH {
        format!("it is built for Muse Glimmer models, not {arch}")
    } else if drafting.block_drafts().is_none() {
        "it needs a DFlash 2 drafter (--spec dflash with a --spec-draft of that kind), whose \
         block it goes on from"
            .into()
    } else if !one_gpu {
        "it runs on one GPU, not with --tp, a layer split or several machines".into()
    } else if rows <= 1 + k {
        format!(
            "{rows} rows leave no room behind a block of {k} drafts: at least {}",
            k + 2
        )
    } else {
        return None;
    };
    Some(format!("--spec-draft-repeat: {why}"))
}

/// The drafts of a whole block: `--spec-k`'s `k`, but no more than the drafter makes.
pub(super) fn whole(k: usize, drafting: &Drafting) -> usize {
    drafting.block_drafts().map_or(k, |n| n.min(k))
}

/// The most rows of a round: `--spec-draft-repeat`'s, within `--spec-max-rows`, which fixed
/// drafting ignores.
pub(super) fn most_rows(spec: &crate::spec::SpecConfig) -> usize {
    match spec.max_rows {
        all if all > 0 && !spec.fixed => spec.draft_repeat.min(all),
        _ => spec.draft_repeat,
    }
}

/// The accepted ones of the drafts added to a tree of `own` nodes at the row `from`, by the rows
/// `path` a walk took and its `accepted` drafts. The path leaves out a last token that ends the
/// reply.
fn added_right(path: &[usize], accepted: usize, own: usize, from: usize) -> usize {
    let walked = path.iter().filter(|&&row| row > own).count();
    let ended = accepted == path.len() && path.last().is_some_and(|&row| row > own || row == from);
    walked + usize::from(ended)
}

/// A lone sequence's whole block, as the drafter made it.
pub(super) struct Whole {
    line: Vec<u32>,
    chance: Vec<f32>,
    tree: Option<DraftTree>,
    draft_cap: usize,
}

impl Active<'_> {
    /// How much of `next`, tokens behind the drafts `block`, may be drafted: up to the token that
    /// opens a strict tool call, and to where the thinking budget replaces one.
    fn draftable(&self, block: &[u32], mut next: Vec<u32>) -> Vec<u32> {
        if let Some(open) = self.constraint.as_ref().and_then(Constraint::trigger)
            && let Some(at) = next.iter().position(|&t| t == open)
        {
            next.truncate(at);
        }
        let mut all = [block, &next].concat();
        self.cut_at_budget(&mut all);
        next.truncate(all.len().saturating_sub(block.len()));
        next
    }
}

impl Worker {
    /// The block of the only decoding sequence, before the round's rows are picked, where
    /// repeated text may follow it: all of its drafts are there and none was drawn.
    pub(super) fn whole_block(&self, decoding: &[Seq<'_>], batch: usize) -> Option<Whole> {
        self.repeat.as_ref()?;
        let ([seq], 1) = (decoding, batch) else {
            return None;
        };
        let (a, d) = (&seq.active, &seq.draft);
        let warming = self.warm_depths.as_ref().is_some_and(|w| w.now.is_some());
        let all = d.tokens.len() == whole(self.spec_config.k, &self.drafting)
            && d.confidence.len() == d.tokens.len()
            && d.probs.is_empty();
        if !all || warming || a.constrained() || a.generated < a.min_tokens {
            return None;
        }
        Some(Whole {
            line: d.tokens.clone(),
            chance: d.confidence.clone(),
            tree: d.tree.clone(),
            draft_cap: seq.draft_cap,
        })
    }

    /// Drafts on behind `block` from repeated text where that is worth more than the round
    /// planned (`rows` rows): its rows then. `None`: that round stays as it is.
    pub(super) fn draft_on(
        &mut self,
        seq: &mut Seq<'_>,
        block: Whole,
        rows: usize,
    ) -> Option<usize> {
        let repeat = self.repeat.as_mut()?;
        repeat.start(seq.id, &seq.history);
        let k = block.line.len();
        let cap = draft_cap(
            repeat.most() - 1,
            seq.active.max_tokens,
            seq.active.generated,
            self.max_ctx,
            seq.n_past,
        );
        let most = cap.saturating_sub(k);
        let line_next = follow(&mut seq.history, &block.line, most);
        let line_next = seq.active.draftable(&block.line, line_next);
        // The tree's likeliest path to the block's end: mostly the line itself.
        let path = block.tree.as_ref().and_then(|t| t.at_depth(k));
        let path = path.map(|(leaf, path)| {
            let next = if path == block.line {
                line_next.clone()
            } else {
                let next = follow(&mut seq.history, &path, most);
                seq.active.draftable(&path, next)
            };
            (leaf, next)
        });
        if line_next.is_empty() && path.as_ref().is_none_or(|(_, next)| next.is_empty()) {
            return None;
        }
        let base = match &seq.draft.tree {
            Some(t) => Base::Tree(t),
            None => Base::Line(seq.draft.tokens.len()),
        };
        let pass = self.depth.as_ref().and_then(|d| d.pass_ms(1));
        let choice = repeat.choose(
            Block {
                chance: &block.chance,
                line_next: &line_next,
                tree: (block.tree.as_ref().zip(path.as_ref()))
                    .map(|(t, (leaf, next))| (t, *leaf, &next[..])),
            },
            base,
            rows,
            self.trees.as_ref(),
            (seq.n_past, pass.unwrap_or(0.0)),
        );
        draft_log(|| format!("R {rows} {} {choice:?}", line_next.len()));
        let Some(c) = choice else {
            repeat.turned_down(seq.history.len(), &block.line, &line_next);
            return None;
        };
        let d = &mut seq.draft;
        let from = match (c.nodes, block.tree, path) {
            (Some(nodes), Some(mut tree), Some((leaf, next))) => {
                tree.truncate(nodes);
                tree.extend(leaf, &next[..c.extra]);
                d.tokens.clone_from(&tree.tokens);
                d.confidence.clear();
                d.tree = Some(tree);
                leaf
            }
            _ => {
                d.tokens = block.line;
                d.tokens.extend(&line_next[..c.extra]);
                d.confidence = block.chance;
                d.tree = None;
                seq.draft_cap = block.draft_cap;
                k
            }
        };
        repeat.now = Some(Added {
            extra: c.extra,
            from,
        });
        Some(c.rows)
    }

    /// Learns from the drafts a verified round `v` added, and takes them off its tree. Returns how
    /// many they were.
    pub(super) fn learn_repeat(&mut self, v: &mut Verified, counts: &mut RepeatCounters) -> usize {
        let Some(Added { extra, from }) = self.repeat.as_mut().and_then(|r| r.now.take()) else {
            return 0;
        };
        // The block's own drafts.
        let own = v.drafts.tokens.len() - extra;
        let (reached, right) = match &mut v.drafts.tree {
            Some(tree) => {
                tree.truncate(own);
                let right = added_right(&v.path, v.o.accepted, own, from);
                (v.path.contains(&from), right)
            }
            None => (v.o.accepted >= from, v.o.accepted.saturating_sub(own)),
        };
        // The target's own token stands where the next draft was.
        let missed = right < extra && v.o.appended.len() > v.o.accepted;
        if let Some(r) = &mut self.repeat {
            r.learn(reached, right, missed);
        }
        counts.rounds += 1;
        counts.drafted += extra as u64;
        counts.accepted += right as u64;
        extra
    }
}

#[cfg(test)]
mod tests;
