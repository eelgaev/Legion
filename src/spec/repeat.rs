//! Drafting on behind a block drafter's last draft from repeated text (`--spec-draft-repeat`,
//! #1501). DFlash 2 drafts a block of a fixed length. Where a reply copies text (an edit, a quote)
//! the target often keeps all of it, and the block's end is what limits the round. If the block
//! ends inside text that came earlier in the sequence, what followed there is drafted behind it.
//! The lookup is `--spec-mtp-ngram`'s ([`longest_match`]).
//!
//! What is added depends only on tokens fixed before the round's rows are judged: the sequence,
//! the drafter's greedy block, and how earlier rounds went. The added drafts are point masses
//! behind the block's own, so verification keeps the target's distribution as it does for these.
//!
//! One sequence decoding alone only: a verify step takes every sequence to its longest one's rows,
//! so with more of them each added row costs once per sequence.

use std::collections::HashMap;

use super::SeqId;
use super::depth::{Chances, HYSTERESIS, Mean, context_bucket};
use super::mtp_ngram::longest_match;
use super::tree::{DraftTree, TREE_MARGIN, TreePolicy};
use crate::model::core::tree::MAX_ROWS as TREE_ROWS;

/// The most rows of a round (`--spec-draft-repeat`).
pub const MAX_ROWS: usize = 64;
/// Tokens that must have come before, up to and with the block's last draft.
pub const MIN_MATCH: usize = 8;
/// Drafts added to a line: few widths, so that each one's step time is known and its graph kept.
const LINE_EXTRA: [usize; 5] = [8, 16, 24, 32, 48];
/// Rows of a full tree step given to the added drafts.
const TREE_EXTRA: [usize; 3] = [4, 8, 12];
/// A width counts as timed after this many steps (its first one builds the graph).
const TIMED: u32 = 2;
/// Added drafts a sequence starts from (right, judged), and what it keeps of them per round.
const PRIOR: (f64, f64) = (4.0, 5.0);
const DECAY: f64 = 0.98;
/// Drafts followed of a repeat that was turned down.
const FOLLOWED: usize = 8;

/// What a round without repeated text verifies.
#[derive(Debug, Clone, Copy)]
pub enum Base<'a> {
    /// So many drafts of the block's line.
    Line(usize),
    Tree(&'a DraftTree),
}

/// A block that ends in repeated text.
#[derive(Debug, Clone, Copy)]
pub struct Block<'a> {
    /// The line's stated chances, all of the block's.
    pub chance: &'a [f32],
    /// What may follow the line (empty: no match).
    pub line_next: &'a [u32],
    /// The block's tree, the row of its likeliest node at the block's end, and what may follow.
    pub tree: Option<(&'a DraftTree, usize, &'a [u32])>,
}

/// [`Repeat::choose`]'s round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    /// The step's rows, padding included.
    pub rows: usize,
    /// Drafts added.
    pub extra: usize,
    /// The tree's nodes kept before them; `None`: they follow the whole line.
    pub nodes: Option<usize>,
}

/// The drafts a round added.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Added {
    pub extra: usize,
    /// The row they follow.
    pub from: usize,
}

/// A repeat that was not drafted, to be compared with what the sequence appends.
#[derive(Debug, Clone)]
struct Shadow {
    /// The sequence's length when it was found.
    at: usize,
    block: Vec<u32>,
    next: Vec<u32>,
}

/// When repeated text is drafted behind a block, and how much of it: where that promises more
/// tokens for the measured step times. With `--spec-fixed` always, as much as there is.
#[derive(Debug)]
pub struct Repeat {
    most: usize,
    fixed: bool,
    /// How often a line's draft was right by its stated chance (without [`TreePolicy`]'s).
    first: Chances,
    /// The sequence last seen, and how its added drafts went once their block was right.
    seq: Option<SeqId>,
    right: f64,
    judged: f64,
    shadow: Option<Shadow>,
    /// One sequence's step times by rows, per context bucket.
    times: HashMap<usize, Vec<Mean>>,
    /// What the round being verified added.
    pub now: Option<Added>,
}

impl Repeat {
    /// Rounds of at most `most` rows.
    pub fn new(most: usize, fixed: bool) -> Self {
        Self {
            most: most.min(MAX_ROWS),
            fixed,
            first: Chances::default(),
            seq: None,
            right: PRIOR.0,
            judged: PRIOR.1,
            shadow: None,
            times: HashMap::new(),
            now: None,
        }
    }

    pub fn most(&self) -> usize {
        self.most
    }

    /// `seq` drafts next, `history` long: a new sequence starts from the prior, and a repeat
    /// that was turned down counts once the sequence is past it.
    pub fn start(&mut self, seq: SeqId, history: &[u32]) {
        if self.seq != Some(seq) {
            self.seq = Some(seq);
            (self.right, self.judged) = PRIOR;
            self.shadow = None;
        }
        let Some(s) = &self.shadow else {
            return;
        };
        let since = history.get(s.at..).unwrap_or(&[]);
        let n = since.len().min(s.block.len());
        if since[..n] != s.block[..n] {
            self.shadow = None;
        } else if since.len() >= s.block.len() + s.next.len() {
            let since = &since[n..];
            let right = (s.next.iter().zip(since))
                .take_while(|(a, b)| a == b)
                .count();
            let missed = right < s.next.len();
            self.shadow = None;
            self.record(right, missed);
        }
    }

    /// Follows `next` behind `block`, which was found but not drafted.
    pub fn turned_down(&mut self, at: usize, block: &[u32], next: &[u32]) {
        if self.shadow.is_none() && !next.is_empty() {
            self.shadow = Some(Shadow {
                at,
                block: block.to_vec(),
                next: next[..next.len().min(FOLLOWED)].to_vec(),
            });
        }
    }

    fn record(&mut self, right: usize, missed: bool) {
        self.right = DECAY * self.right + right as f64;
        self.judged = DECAY * self.judged + (right + usize::from(missed)) as f64;
    }

    /// Tokens `n` added drafts keep on average once their block was right.
    fn gain(&self, n: usize) -> f64 {
        let q = self.right / self.judged;
        (1..=n as i32).map(|j| q.powi(j)).sum()
    }

    /// The round to run instead of `base` (`rows` rows), if one is worth more. `span`: the
    /// context; `pass_ms`: the drafter's pass and take-in, which every round pays.
    pub fn choose(
        &self,
        block: Block<'_>,
        base: Base<'_>,
        rows: usize,
        trees: Option<&TreePolicy>,
        (span, pass_ms): (usize, f64),
    ) -> Option<Choice> {
        let line = 1 + block.chance.len();
        // The widths with room for the line and more; the last one is the limit itself.
        let room = self.most.saturating_sub(line);
        let widths = (LINE_EXTRA.iter().copied().filter(|&e| e < room)).chain([room]);
        let longer = |e: usize| Choice {
            rows: line + e,
            extra: e.min(block.line_next.len()),
            nodes: None,
        };
        let lines = widths.map(longer).filter(|c| c.extra > 0);
        if self.fixed {
            // As much as there is, in the narrowest step that holds it.
            return lines.reduce(|a, b| if b.extra > a.extra { b } else { a });
        }
        let bucket = context_bucket(span);
        let rate =
            |tokens: f64, rows: usize| Some(tokens / (self.step_ms(bucket, rows)? + pass_ms));

        let first = trees.map_or(&self.first, TreePolicy::first);
        let mut whole = 1.0;
        let sums: Vec<f64> = std::iter::once(1.0)
            .chain(block.chance.iter().map(|&c| {
                whole *= f64::from(first.rate(c));
                whole
            }))
            .scan(0.0, |sum, r| {
                *sum += r;
                Some(*sum)
            })
            .collect();
        let without = match base {
            Base::Line(n) => sums[n.min(sums.len() - 1)],
            Base::Tree(t) => 1.0 + trees?.reach(t).iter().sum::<f64>(),
        };
        let mut best = (None, rate(without, rows)? * HYSTERESIS);
        for c in lines {
            let r = rate(sums[sums.len() - 1] + whole * self.gain(c.extra), c.rows)?;
            if r > best.1 {
                best = (Some(c), r);
            }
        }
        if let (Some((tree, leaf, next)), Some(policy)) = (block.tree, trees) {
            let reach = policy.reach(tree);
            let rows = self.most.min(TREE_ROWS);
            for e in TREE_EXTRA {
                let extra = e.min(next.len());
                let nodes = (rows - 1).saturating_sub(extra).min(tree.len());
                if extra == 0 || leaf > nodes {
                    continue;
                }
                let tokens = 1.0 + reach[..nodes].iter().sum::<f64>();
                let tokens = tokens / TREE_MARGIN + reach[leaf - 1] * self.gain(extra);
                let r = rate(tokens, rows)?;
                if r > best.1 {
                    let nodes = Some(nodes);
                    best = (Some(Choice { rows, extra, nodes }), r);
                }
            }
        }
        best.0
    }

    /// Predicted time of a step of `rows` rows: between the timed widths of the nearest context
    /// that has any, held flat past them (worth a try, which times them).
    fn step_ms(&self, bucket: usize, rows: usize) -> Option<f64> {
        let timed = |t: &[Mean]| -> Vec<(usize, f64)> {
            (t.iter().enumerate())
                .filter(|(_, m)| m.n >= TIMED)
                .map(|(rows, m)| (rows, m.ms))
                .collect()
        };
        let known = (self.times.iter())
            .map(|(&b, t)| (b.abs_diff(bucket), b, timed(t)))
            .filter(|(.., t)| !t.is_empty())
            .min_by_key(|&(far, b, _)| (far, b))?
            .2;
        let after = known.partition_point(|&(r, _)| r < rows);
        Some(
            match (after.checked_sub(1).map(|i| known[i]), known.get(after)) {
                (_, Some(&(r, ms))) if r == rows => ms,
                (Some((a, x)), Some(&(b, y))) => x + (y - x) * (rows - a) as f64 / (b - a) as f64,
                (Some((_, ms)), None) | (None, Some(&(_, ms))) => ms,
                (None, None) => return None,
            },
        )
    }

    /// A step of the only decoding sequence, without prompt chunks, took `ms`.
    pub fn record_step(&mut self, span: usize, rows: usize, ms: f64) {
        if (2..=MAX_ROWS).contains(&rows) && ms.is_finite() {
            let t = self.times.entry(context_bucket(span)).or_default();
            t.resize(MAX_ROWS + 1, Mean::default());
            t[rows].add(ms);
        }
    }

    /// What became of a verified line: `accepted` of its first `judged` drafts.
    pub fn learn_line(&mut self, chance: &[f32], judged: usize, accepted: usize) {
        self.first.record_line(chance, judged, accepted);
    }

    /// What became of the drafts `added`: `reached` if their block was right up to them, of which
    /// `right` were. `missed`: the target took another token than the next one.
    pub fn learn(&mut self, reached: bool, right: usize, missed: bool) {
        if reached {
            self.record(right, missed);
        }
    }
}

/// What followed an earlier occurrence of the end of `history` and `block` together, at most
/// `most` tokens; empty without one of [`MIN_MATCH`] tokens. Text that runs in circles goes on in
/// them. `history` is left as it was.
pub fn follow(history: &mut Vec<u32>, block: &[u32], most: usize) -> Vec<u32> {
    let n = history.len();
    history.extend(block);
    let next = longest_match(history, MIN_MATCH).map_or_else(Vec::new, |m| {
        let since = &history[m.follow..];
        since.iter().copied().cycle().take(most).collect()
    });
    history.truncate(n);
    next
}

/// Blocks drafted on from repeated text since start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RepeatCounters {
    /// Rounds that did.
    pub rounds: u64,
    /// The drafts they added.
    pub drafted: u64,
    /// Of those, accepted.
    pub accepted: u64,
}

impl RepeatCounters {
    pub fn add(&mut self, other: &Self) {
        self.rounds += other.rounds;
        self.drafted += other.drafted;
        self.accepted += other.accepted;
    }
}

#[cfg(test)]
mod tests;
