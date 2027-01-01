//! The output head of a greedy decode or verify step split over the two ranks of tensor
//! parallelism (`legion serve --tp-head-split`, #1176).
//!
//! The LM head reads its whole weight once per step whatever the batch (on a 248K vocabulary
//! of 2,560 values a row, 1.27 GB of BF16), and under tensor parallelism only rank 0 ran it
//! while the other rank waited for the next step. Split, each rank multiplies its own share of
//! the vocabulary's rows ([`range`]) and finds each output row's best candidate among them
//! ([`crate::model::cluster_select::argmax_best`]); rank 1 answers the step with its
//! candidates and rank 0 keeps the better of the two per row ([`pick`]).
//!
//! The pick is the whole head's: every logit is the same dot product as before (a row of the
//! weight with the same input, rows do not mix), and the candidates compare as the device
//! argmax orders them, by value and then by `argmax_f32`'s tie rank
//! ([`crate::model::cluster_select::argmax_rank`]). That rank depends on a column modulo 1,024
//! and on its multiple, so rank 1's share starts at a multiple of 1,024 ([`ALIGN`]) and its
//! columns keep their order.
//!
//! Steps split whose rows all come back as device argmaxes or are sampled with no more than a
//! temperature, top-k, top-p and min-p ([`fits`]); what rank 0 draws those from is in
//! [`super::head_draws`] (#1540). Penalties, grammars and log probabilities need the logits of the
//! whole vocabulary on rank 0. A greedy pick below `min_tokens` splits too
//! (#1418): only the rank whose own candidate is a stop token it may not take reads that row's
//! share back and picks again among the rest ([`repick`]), so the join never sees the stop
//! token. (Not on models whose device argmax takes the first of ties, whose heads are their own.)

use super::{Group, Logits};
use crate::model::cluster_select::argmax_rank;

#[cfg(test)]
mod tests;

/// Rank 1's share starts at a multiple of this many vocabulary rows (see the module doc).
pub(crate) const ALIGN: usize = 1024;

/// Vocabulary rows a share is a multiple of, so that each share's matmul takes the kernels
/// the whole head takes.
const ROWS: usize = 128;

/// Whether a head of `n_vocab` rows splits: both shares whole tiles of [`ROWS`] rows and at
/// least [`ALIGN`] rows each.
pub(crate) fn vocab_fits(n_vocab: usize) -> bool {
    n_vocab.is_multiple_of(ROWS) && n_vocab >= 4 * ALIGN
}

/// [`vocab_fits`] for a head whose kernels take half tiles
/// ([`crate::model::core::Arch::head_splits_scaled`]).
pub(crate) fn vocab_fits_half_tile(n_vocab: usize) -> bool {
    n_vocab.is_multiple_of(ROWS / 2) && n_vocab >= 4 * ALIGN
}

/// The vocabulary rows of share `half` (1: rank 0's, 2: rank 1's) of a head of `n_vocab` rows
/// ([`vocab_fits`]): the first row and how many.
pub(crate) fn range(n_vocab: usize, half: u8) -> (usize, usize) {
    let first = (n_vocab / 2).next_multiple_of(ALIGN);
    match half {
        1 => (0, first),
        _ => (first, n_vocab - first),
    }
}

/// The output rows of a step of `groups` (its sequences' logits rows).
pub(crate) fn rows(groups: &[Group<'_>]) -> usize {
    (groups.iter().flat_map(|g| &g.seqs))
        .map(|s| s.logits.rows(s.tokens.len()))
        .sum()
}

/// Whether a step of `groups` may split its head: a decode or verify step (at most `max_tok`
/// tokens a sequence) with rows to return, all of them device argmaxes, sampled rows
/// ([`super::head_draws`]), or with `masked` greedy picks below `min_tokens` ([`repick`]).
pub(crate) fn fits(groups: &[Group<'_>], max_tok: usize, masked: bool) -> bool {
    let mut rows = 0;
    for s in groups.iter().flat_map(|g| &g.seqs) {
        match s.logits {
            Logits::None => {}
            Logits::Greedy => rows += 1,
            Logits::FirstGreedy(n) => rows += n.min(s.tokens.len()),
            Logits::Kept(..) => rows += 1,
            Logits::FirstKept(n, ..) => rows += n.min(s.tokens.len()),
            Logits::Pick if masked => rows += 1,
            Logits::FirstPick(n, _) if masked => rows += n.min(s.tokens.len()),
            _ => return false,
        }
        if s.tokens.len() > max_tok {
            return false;
        }
    }
    rows > 0
}

/// Per output row of `groups`, in order, whether its pick may not be a stop token (a greedy
/// sequence below `min_tokens`).
pub(crate) fn masked_rows(groups: &[Group<'_>]) -> Vec<bool> {
    (groups.iter().flat_map(|g| &g.seqs))
        .flat_map(|s| {
            let masked = match s.logits {
                Logits::Pick => 1,
                Logits::FirstPick(_, m) => m,
                _ => 0,
            };
            (0..s.logits.rows(s.tokens.len())).map(move |i| i < masked)
        })
        .collect()
}

/// The candidate of a share whose best column is a stop token the row may not pick: the best of
/// the others of `row` (the share's logits, its first column `off` of the vocabulary), in the
/// device argmax's order, as a column of the whole vocabulary (`u32::MAX`: none) and its value.
pub(crate) fn repick(mut row: Vec<f32>, off: u32, stop: &[u32]) -> (u32, f32) {
    for &s in stop {
        if let Some(l) = s.checked_sub(off).and_then(|c| row.get_mut(c as usize)) {
            *l = f32::NEG_INFINITY;
        }
    }
    match crate::model::cluster_select::argmax_row(&row) {
        c if c >= 0 => (c as u32 + off, row[c as usize]),
        _ => (u32::MAX, -f32::MAX),
    }
}

/// A row's argmax from the two shares' candidates, each a column of the whole vocabulary
/// (`u32::MAX`: the share has none) and its value: the larger value, on equal values the
/// earlier column in the device argmax's tie order; `u32::MAX` when neither share has one.
pub(crate) fn pick(a: (u32, f32), b: (u32, f32)) -> u32 {
    match (a.0, b.0) {
        (_, u32::MAX) => a.0,
        (u32::MAX, _) => b.0,
        _ => {
            let b_wins =
                b.1 > a.1 || (b.1 == a.1 && argmax_rank(b.0 as usize) < argmax_rank(a.0 as usize));
            if b_wins { b.0 } else { a.0 }
        }
    }
}

/// [`pick`] for a model whose device argmax takes the first of the largest values
/// ([`crate::model::core::Arch::argmax_first_of_ties`], GLM-5.3-Flash, #1382), `a` the
/// candidate of the share of lower columns (rank 0's): the larger value, `a` on equal values.
pub(crate) fn pick_first(a: (u32, f32), b: (u32, f32)) -> u32 {
    match (a.0, b.0) {
        (_, u32::MAX) => a.0,
        (u32::MAX, _) => b.0,
        _ if b.1 > a.1 => b.0,
        _ => a.0,
    }
}

/// [`pick`] ([`pick_first`] with `first_of_ties`) for every row of a step: `mine` this rank's
/// columns and values (rank 0's, the lower columns), `theirs` the other rank's. `None` when
/// the other rank's answer does not match the step's rows.
pub(crate) fn join(
    mine: (&[u32], &[f32]),
    theirs: (&[u32], &[f32]),
    first_of_ties: bool,
) -> Option<Vec<u32>> {
    let n = mine.0.len();
    if mine.1.len() != n || theirs.0.len() != n || theirs.1.len() != n {
        return None;
    }
    let pick = if first_of_ties { pick_first } else { pick };
    Some(
        (0..n)
            .map(|r| pick((mine.0[r], mine.1[r]), (theirs.0[r], theirs.1[r])))
            .collect(),
    )
}
