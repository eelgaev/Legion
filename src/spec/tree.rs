//! Draft trees for a block drafter that keeps several candidates per position (DFlash 2,
//! `--spec-draft-tree`, #1494): where the drafter is unsure, the verify step takes its next best
//! tokens beside the first one instead of more tokens behind it. The idea of verifying DFlash 2's
//! own candidates as a tree is Sneo's (github.com/oscarsantanaarias/Sneo, MIT); the code is ours.
//!
//! A round: the drafter grows a tree from its scores, the likeliest node first ([`grow`]); the
//! engine picks how many of its rows to verify from what steps of that many rows took, and a
//! sequence whose plain line promises as much takes the line ([`TreePolicy::plan`]); the target
//! runs the rows ([`crate::model::core::tree`]); [`verify_tree`] walks down from the root along
//! the target's own tokens; the kept rows' keys move together.

use std::collections::{BinaryHeap, HashMap};

use super::accept::{Dist, Outcome, Target, draw};
use super::depth::{Chances, Mean, context_bucket};
use crate::model::core::tree::{MAX_ROWS, TreeRows};

/// The most decoding sequences that verify trees; more take lines, as deep as the depth policy
/// says.
pub const MAX_SEQS: usize = 8;

/// The rows a sequence verifies in a round (cut at `--spec-draft-tree`): few widths, so that
/// each one's step time is known and its graph kept.
const WIDTHS: [usize; 9] = [2, 4, 6, 8, 12, 16, 20, 24, 32];
/// What a tree must promise over the line at the same rows to be taken: its masked attention and
/// the keys' move cost a little (up to 1 ms a round on a GB10).
pub(super) const TREE_MARGIN: f64 = 1.03;
/// Every this many rounds a width next to the best one is run if it was not timed yet...
const PROBE_NEW: u32 = 4;
/// ... and every this many one that was, as step times drift.
const PROBE_AGAIN: u32 = 64;
/// A width counts as timed after this many steps (its first one builds the graph).
const TIMED: u32 = 2;

/// Drafted tokens as a tree. Node `i` is verify row `i + 1`; row 0 is the sequence's last token.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DraftTree {
    pub tokens: Vec<u32>,
    /// Per node, its parent's row (always before its own).
    pub parents: Vec<usize>,
    /// Per node, the drafter's chance for it once its parent is right.
    pub chance: Vec<f32>,
}

impl DraftTree {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    fn push(&mut self, token: u32, parent: usize, chance: f32) {
        self.tokens.push(token);
        self.parents.push(parent);
        self.chance.push(chance);
    }

    /// Keeps the first `n` nodes: still a tree, as parents come first.
    pub fn truncate(&mut self, n: usize) {
        self.tokens.truncate(n);
        self.parents.truncate(n);
        self.chance.truncate(n);
    }

    /// The first (likeliest) node `depth` deep: its row, and the tokens from the root to it.
    pub fn at_depth(&self, depth: usize) -> Option<(usize, Vec<u32>)> {
        // Per row, how deep it is.
        let mut deep = vec![0];
        for &p in &self.parents {
            deep.push(deep[p] + 1);
        }
        let leaf = (1..deep.len()).find(|&row| deep[row] == depth)?;
        let up = |&row: &usize| Some(self.parents[row - 1]).filter(|&p| p > 0);
        let mut path: Vec<u32> = std::iter::successors(Some(leaf), up)
            .map(|row| self.tokens[row - 1])
            .collect();
        path.reverse();
        Some((leaf, path))
    }

    /// Adds `tokens` in a row behind row `row`.
    pub fn extend(&mut self, mut row: usize, tokens: &[u32]) {
        for &t in tokens {
            self.push(t, row, 1.0);
            row = self.len();
        }
    }

    /// Keeps the nodes at most `depth` deep whose tokens from the root down pass `keep`, and
    /// drops the others with all below them.
    pub fn retain(&mut self, depth: usize, keep: impl Fn(&[u32]) -> bool) {
        let old = std::mem::take(self);
        // Per old row: its new row and its tokens from the root, if kept.
        let mut kept: Vec<Option<(usize, Vec<u32>)>> = vec![Some((0, Vec::new()))];
        for i in 0..old.len() {
            let new = kept[old.parents[i]].as_ref().and_then(|(row, path)| {
                let mut path = path.clone();
                path.push(old.tokens[i]);
                (path.len() <= depth && keep(&path)).then_some((*row, path))
            });
            kept.push(new.map(|(parent, path)| {
                self.push(old.tokens[i], parent, old.chance[i]);
                (self.len(), path)
            }));
        }
    }

    /// The verify step's rows of the tree, padded to `n_tok` with more children of the root.
    /// `None`: too many rows.
    pub fn rows(&self, n_tok: usize) -> Option<TreeRows> {
        let mut parents = self.parents.clone();
        parents.resize(n_tok.checked_sub(1)?.max(self.len()), 0);
        TreeRows::new(&parents)
    }

    /// The child of row `row` that is `token`.
    fn child(&self, row: usize, token: u32) -> Option<usize> {
        // Children come after their parent: row `row`'s are nodes `row..`.
        (row..self.len())
            .find(|&i| self.parents[i] == row && self.tokens[i] == token)
            .map(|i| i + 1)
    }
}

/// A node waiting to be taken into the tree: the likeliest first, on a tie the one found first.
struct Open {
    /// The chance that every token from the root to it is right.
    reach: f64,
    found: usize,
    token: u32,
    parent: usize,
    chance: f32,
    depth: usize,
}

impl PartialEq for Open {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Open {}
impl PartialOrd for Open {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Open {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.reach.total_cmp(&other.reach)).then(other.found.cmp(&self.found))
    }
}

/// Grows a tree of at most `nodes` nodes, at most `depth` deep, the likeliest node first.
/// `next(d, t)`: the candidates for the position `d` after the root's next (0: the first draft)
/// behind token `t`, each with its chance there. Nodes come in the order of their chances from
/// the root, so the first `n` are the best tree of `n` nodes.
///
/// Only the scores decide what is in the tree, never a draw: a tree picked by looking at drawn
/// tokens would shift the sampled distribution.
pub fn grow(
    root: u32,
    nodes: usize,
    depth: usize,
    mut next: impl FnMut(usize, u32) -> Vec<(u32, f32)>,
) -> DraftTree {
    let mut tree = DraftTree::default();
    let mut open = BinaryHeap::new();
    let mut found = 0;
    let (mut row, mut token, mut reach, mut at) = (0, root, 1.0f64, 0);
    while tree.len() < nodes {
        if at < depth {
            for (t, chance) in next(at, token) {
                open.push(Open {
                    reach: reach * f64::from(chance),
                    found,
                    token: t,
                    parent: row,
                    chance,
                    depth: at + 1,
                });
                found += 1;
            }
        }
        let Some(o) = open.pop() else {
            break;
        };
        tree.push(o.token, o.parent, o.chance);
        (row, token, reach, at) = (tree.len(), o.token, o.reach, o.depth);
    }
    tree
}

/// Verifies `tree` against `target`'s rows (row 0: after the sequence's last token; row `i + 1`:
/// after node `i`). At each row the target's own token is taken, its greedy pick or a draw from
/// its distribution; if a child holds it, that child is accepted and its row comes next. Also
/// returns the rows walked, the root's first; a poisoned row ends the walk, and no token was
/// taken there.
///
/// With candidates that were picked, not drawn, this is recursive rejection sampling: trying
/// child `c` keeps it with chance `p(c)` and else leaves `p` without `c`, for the next child, and
/// at last for the final token. Together that is one draw from `p`, whatever the children: every
/// token is distributed as plain sampling has it.
pub fn verify_tree(
    target: &mut impl Target,
    tree: &DraftTree,
    stop: impl Fn(u32) -> bool,
) -> (Outcome, Vec<usize>) {
    let mut out = Outcome::default();
    let mut path = vec![0];
    loop {
        let row = path[path.len() - 1];
        let Some(dist) = target.dist(row) else {
            out.poisoned = true;
            break;
        };
        let token = match dist {
            Dist::Greedy(t) => t,
            Dist::Probs(p) => draw(p.iter().copied(), target.uniform()),
        };
        target.push(token);
        out.appended.push(token);
        let Some(child) = tree.child(row, token) else {
            break;
        };
        out.accepted += 1;
        if stop(token) {
            break;
        }
        path.push(child);
    }
    (out, path)
}

/// What a sequence can verify this round.
#[derive(Debug, Clone, Copy)]
pub struct Offer<'a> {
    pub tree: Option<&'a DraftTree>,
    /// Its line's stated chances.
    pub line: &'a [f32],
}

/// [`TreePolicy::plan`]'s choice for a round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// Rows a sequence.
    pub rows: usize,
    /// Per sequence, whether it takes its tree (else its line).
    pub trees: Vec<bool>,
}

/// How many rows a round verifies and as what: the most expected tokens per millisecond, from
/// the drafter's chances as they turned out and the measured times of steps of each width.
#[derive(Debug)]
pub struct TreePolicy {
    max_rows: usize,
    /// `--spec-max-rows`: of all sequences of a round together; 0: no limit.
    round_rows: usize,
    /// How often a draft was right by its stated chance, once its parent was: the best child of
    /// its parent (a line's drafts too), and the others.
    first: Chances,
    other: Chances,
    /// Step times by width, per context bucket and number of sequences.
    times: HashMap<(usize, usize), Times>,
}

#[derive(Debug, Clone, Default)]
struct Times {
    /// By [`WIDTHS`].
    ms: [Mean; WIDTHS.len()],
    rounds: u32,
}

impl Times {
    fn timed(&self, w: usize) -> Option<f64> {
        (self.ms[w].n >= TIMED).then_some(self.ms[w].ms)
    }
}

impl TreePolicy {
    /// `--spec-draft-tree`'s rows.
    pub fn new(max_rows: usize) -> Self {
        Self {
            max_rows: max_rows.clamp(2, MAX_ROWS),
            round_rows: 0,
            first: Chances::default(),
            other: Chances::default(),
            times: HashMap::new(),
        }
    }

    /// With `--spec-max-rows` for a round's sequences together (0: no limit).
    pub fn within(self, round_rows: usize) -> Self {
        Self { round_rows, ..self }
    }

    /// The widths a round of `seqs` sequences chooses from.
    fn widths(&self, seqs: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let most = match self.round_rows {
            0 => self.max_rows,
            all => self.max_rows.min(all / seqs.max(1)).max(1),
        };
        let last = WIDTHS.partition_point(|&w| w < most);
        (0..=last.min(WIDTHS.len() - 1)).map(move |i| (i, WIDTHS[i].min(most)))
    }

    /// How often a line's draft was right by its stated chance.
    pub(super) fn first(&self) -> &Chances {
        &self.first
    }

    /// Per node of `tree`, the chance that it is accepted.
    pub(super) fn reach(&self, tree: &DraftTree) -> Vec<f64> {
        // By row: its chance, and what its children so far leave of it.
        let mut reach = vec![1.0f64];
        let mut left = vec![1.0f64];
        for i in 0..tree.len() {
            let p = tree.parents[i];
            let rates = if self.is_first(tree, i) {
                &self.first
            } else {
                &self.other
            };
            let r = f64::from(rates.rate(tree.chance[i])).min(left[p]);
            left[p] -= r;
            reach.push(reach[p] * r);
            left.push(1.0);
        }
        reach.split_off(1)
    }

    /// Whether node `i` is its parent's first (and best) child.
    fn is_first(&self, tree: &DraftTree, i: usize) -> bool {
        !tree.parents[..i].contains(&tree.parents[i])
    }

    /// The round's rows and who takes a tree. `span`: the longest context; `pass_ms`: the
    /// drafter's pass and take-in, which every round pays. `None`: nobody has a draft.
    pub fn plan(&mut self, offers: &[Offer<'_>], span: usize, pass_ms: f64) -> Option<Plan> {
        let most = (offers.iter())
            .map(|o| o.line.len().max(o.tree.map_or(0, DraftTree::len)))
            .max()
            .filter(|&n| n > 0)?;
        // Per sequence, the tokens a round of `1 + n` rows keeps: `[n]`, of its tree and line.
        let sums = |chances: Vec<f64>| -> Vec<f64> {
            let mut t = vec![1.0];
            t.extend(chances.iter().scan(1.0, |sum, c| {
                *sum += c;
                Some(*sum)
            }));
            t
        };
        let gains: Vec<(Vec<f64>, Vec<f64>)> = (offers.iter())
            .map(|o| {
                let line = (o.line.iter()).scan(1.0, |all, &c| {
                    *all *= f64::from(self.first.rate(c));
                    Some(*all)
                });
                (
                    sums(o.tree.map_or_else(Vec::new, |t| self.reach(t))),
                    sums(line.collect()),
                )
            })
            .collect();
        let at = |v: &[f64], w: usize| v[(w - 1).min(v.len() - 1)];
        let tokens = |w: usize| -> f64 {
            (gains.iter())
                .map(|(tree, line)| (at(tree, w) / TREE_MARGIN).max(at(line, w)))
                .sum()
        };
        // Not wider than the drafts go.
        let widths: Vec<(usize, usize)> = {
            let all: Vec<_> = self.widths(offers.len()).collect();
            let last = all.partition_point(|&(_, w)| w < most + 1);
            all[..=last.min(all.len() - 1)].to_vec()
        };
        let key = (context_bucket(span), offers.len());
        let mut best = 0;
        let mut best_rate = f64::NEG_INFINITY;
        for (j, &(i, w)) in widths.iter().enumerate() {
            let rate = tokens(w) / (self.step_ms(key, i) + pass_ms);
            // The wider one on a tie: before anything is timed, all of the tree.
            if rate >= best_rate {
                (best, best_rate) = (j, rate);
            }
        }
        let times = self.times.entry(key).or_default();
        times.rounds = times.rounds.wrapping_add(1);
        let round = times.rounds;
        let near = [
            best.checked_sub(1),
            (best + 1 < widths.len()).then_some(best + 1),
        ];
        let timed = |j: usize| times.timed(widths[j].0).is_some();
        if round.is_multiple_of(PROBE_NEW)
            && timed(best)
            && let Some(j) = near.into_iter().flatten().find(|&j| !timed(j))
        {
            best = j;
        } else if round.is_multiple_of(PROBE_AGAIN) {
            // Down and up in turn.
            let side = (round / PROBE_AGAIN) as usize % 2;
            best = near[side].unwrap_or(best);
        }
        let rows = widths[best].1;
        let trees: Vec<bool> = (gains.iter())
            .map(|(tree, line)| at(tree, rows) > at(line, rows) * TREE_MARGIN)
            .collect();
        // Lines alone need no rows past the longest one.
        let rows = if trees.contains(&true) {
            rows
        } else {
            let line = offers.iter().map(|o| o.line.len()).max().unwrap_or(0);
            rows.min(1 + line)
        };
        Some(Plan { rows, trees })
    }

    /// Predicted time of a step of width `w` (an index of [`WIDTHS`]).
    fn step_ms(&self, key: (usize, usize), w: usize) -> f64 {
        let own = self
            .times
            .get(&key)
            .filter(|t| (0..WIDTHS.len()).any(|i| t.timed(i).is_some()));
        // The nearest other context with this width timed: how its times grow with the rows.
        let like = (self.times.iter())
            .filter(|(k, t)| k.1 == key.1 && k.0 != key.0 && t.timed(w).is_some())
            .min_by_key(|(k, _)| (k.0.abs_diff(key.0), k.0))
            .map(|(_, t)| t);
        let Some(own) = own else {
            return like.and_then(|t| t.timed(w)).unwrap_or(1.0);
        };
        if let Some(ms) = own.timed(w) {
            return ms;
        }
        let below = (0..w).rev().find_map(|i| Some((i, own.timed(i)?)));
        let above = (w + 1..WIDTHS.len()).find_map(|i| Some((i, own.timed(i)?)));
        if let Some(like) = like {
            let scaled = |(i, ms): (usize, f64)| Some(ms * like.timed(w)? / like.timed(i)?);
            if let Some(ms) = below.and_then(scaled).or_else(|| above.and_then(scaled)) {
                return ms;
            }
        }
        match (below, above) {
            (Some((a, x)), Some((b, y))) => {
                let at = |i: usize| WIDTHS[i] as f64;
                x + (y - x) * (at(w) - at(a)) / (at(b) - at(a))
            }
            // Held flat past the timed ones: worth a try upwards, and probed downwards.
            (Some((_, ms)), None) | (None, Some((_, ms))) => ms,
            (None, None) => 1.0,
        }
    }

    /// A step without prompt chunks of `seqs` sequences with `rows` rows each took `ms`. Lines
    /// may end between two widths ([`Self::plan`]): their time is the wider one's, for which
    /// they were picked.
    pub fn record_step(&mut self, span: usize, seqs: usize, rows: usize, ms: f64) {
        let w = self.widths(seqs).find(|&(_, w)| w >= rows).map(|(i, _)| i);
        if let (Some(w), true) = (w, rows > 1 && ms.is_finite()) {
            let key = (context_bucket(span), seqs);
            self.times.entry(key).or_default().ms[w].add(ms);
        }
    }

    /// What became of a verified tree, whose walk took `path` ([`verify_tree`]).
    pub fn learn_tree(&mut self, tree: &DraftTree, path: &[usize], out: &Outcome) {
        // A poisoned last row took no token and teaches nothing.
        for (&row, &token) in path.iter().zip(&out.appended) {
            for i in (row..tree.len()).filter(|&i| tree.parents[i] == row) {
                let hit = tree.tokens[i] == token;
                if self.is_first(tree, i) {
                    self.first.record(tree.chance[i], hit);
                } else {
                    self.other.record(tree.chance[i], hit);
                }
            }
        }
    }

    /// What became of a verified line: `accepted` of its first `judged` drafts.
    pub fn learn_line(&mut self, chance: &[f32], judged: usize, accepted: usize) {
        self.first.record_line(chance, judged, accepted);
    }

    /// The timed widths and their steps (`LEGION_DEBUG_DRAFT_LOG`).
    pub fn debug(&self, span: usize, seqs: usize) -> String {
        let key = (context_bucket(span), seqs);
        (self.widths(seqs))
            .map(|(i, w)| format!("{w}:{:.2}", self.step_ms(key, i)))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Trees verified since start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TreeCounters {
    /// Sequence steps that verified a tree.
    pub rounds: u64,
    /// Their rows, the root and padding included.
    pub rows: u64,
    /// The tokens they kept.
    pub kept: u64,
}

impl TreeCounters {
    pub fn record(&mut self, rows: usize, kept: usize) {
        self.rounds += 1;
        self.rows += rows as u64;
        self.kept += kept as u64;
    }

    pub fn add(&mut self, other: &Self) {
        self.rounds += other.rounds;
        self.rows += other.rows;
        self.kept += other.kept;
    }
}

#[cfg(test)]
mod tests;
