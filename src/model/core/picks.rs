//! Greedy picks below `min_tokens` without reading whole logits rows back (#1176).
//!
//! A greedy sequence below `min_tokens` must not pick a stop token, so its pick is the argmax of
//! its row with the stop tokens masked, first of ties ([`crate::engine::sampling::best_token`]).
//! The step's device argmax already is that pick whenever it is not a masked stop token and
//! nothing ties with it before it: it is the row's largest value, and the host takes the first
//! column holding that value. So such a row ([`Logits::Pick`], [`Logits::FirstPick`]) comes back
//!
//! - not at all when the model's device argmax is the first of ties anyway
//!   ([`crate::model::core::Arch::argmax_first_of_ties`]),
//! - up to its device argmax otherwise (the columns a tie could hide in; common tokens have low
//!   ids, so usually a few KB instead of the ~1 MB row of a 248K vocabulary),
//! - whole only when the device argmax is a masked stop token.
//!
//! Reading every row in full (a 1 MB copy and a host scan per row) is what llama-benchy's
//! `--exact-tg` runs paid on every step: about 1 MB per user per step that greedy decoding never
//! needs.

use std::ops::Range;

use super::Logits;
use crate::engine::sampling::NO_TOKEN;

/// What [`Need`] and [`pick`] need besides a row: the stop tokens a masked row may not pick and
/// whether the device argmax is the first of ties.
#[derive(Clone, Copy, Default)]
pub(crate) struct Picks<'s> {
    pub stop: &'s [u32],
    pub exact: bool,
    /// The step's argmaxes are a split head's candidates (`head_split`), not tokens: no row
    /// comes back for them.
    pub split: bool,
    /// The argmaxes are ggml's CPU ones, which name some column for a row without a pick too
    /// (`[NaN, -inf, NaN]`: 1), where CUDA's say -1. So every pick's row is looked at, which on
    /// the CPU is a copy in host memory.
    pub cpu: bool,
    /// Where the step's logits are, for the rows min-p samples ([`super::kept_rows`]); `None`
    /// brings those back whole.
    pub gpu: Option<&'s crate::ggml::Backend>,
}

impl Picks<'_> {
    /// Whether device argmax `t` may stand for a row without a pick: such a row is read back.
    fn doubts(&self, t: u32, n_vocab: usize) -> bool {
        self.cpu || t as usize >= n_vocab
    }
}

/// How much of a logits row a step reads back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Need {
    /// Nothing: an argmax-only row, or a pick the device argmax already is.
    Nothing,
    /// The whole row, for the engine to sample from.
    Row,
    /// The first `len` values, for [`pick`] (`masked`: the stop tokens may not be picked).
    Pick { len: usize, masked: bool },
    /// The whole row, to see whether it has a pick: the device argmax stays if it is one of the
    /// row's largest values, whichever of a tie it names.
    Check,
}

impl Need {
    /// What row `i` of a sequence's rows of kind `logits` needs, with device argmax `t`.
    ///
    /// A greedy row whose device argmax is not a token (-1, no value above `-FLT_MAX`: an
    /// all-NaN row, or one of only -inf and `-FLT_MAX`) comes back whole and takes the host's
    /// pick, what sampling the row would pick (#1266), or none (#1496). Rare; every other greedy
    /// row reads nothing back from a GPU. On the CPU every row is looked at ([`Picks::cpu`]).
    pub(crate) fn of(logits: Logits, i: usize, t: u32, n_vocab: usize, picks: Picks<'_>) -> Self {
        let masked = match logits {
            // A split head's masked rows pick again on their own rank ([`super::head_split`]),
            // and its sampled rows come back as lists ([`super::head_draws`]).
            _ if picks.split => return Need::Nothing,
            Logits::Pick => true,
            Logits::FirstPick(_, m) => i < m,
            Logits::Greedy | Logits::FirstGreedy(_) if !picks.doubts(t, n_vocab) => {
                return Need::Nothing;
            }
            Logits::Greedy | Logits::FirstGreedy(_) => return Need::Check,
            _ => return Need::Row,
        };
        let stopped = masked && picks.stop.contains(&t);
        if stopped || picks.doubts(t, n_vocab) {
            Need::Pick {
                len: n_vocab,
                masked,
            }
        } else if picks.exact {
            Need::Nothing
        } else {
            Need::Pick {
                len: t as usize + 1,
                masked,
            }
        }
    }

    /// The values read back for it.
    pub(crate) fn len(self, n_vocab: usize) -> usize {
        match self {
            Need::Nothing => 0,
            Need::Row | Need::Check => n_vocab,
            Need::Pick { len, .. } => len,
        }
    }
}

/// The host's greedy pick ([`crate::engine::sampling::best_token`] of the row with the stop tokens
/// set to -inf when `masked`, [`NO_TOKEN`] when it has none) from `row`, the row's first values ([`Need::Pick`]), for device
/// argmax `t`. `None` when `row` is too short to tell: then the whole row decides.
///
/// A whole row is masked and scanned as the engine would. A shorter one ends at `t` (not a
/// masked stop token): the pick is the first column up to `t` holding `row[t]`, the row's
/// largest value. The few cases where that may not hold (`row[t]` -inf, a NaN or a larger value
/// up to `t`) need the whole row.
pub(crate) fn pick(row: &[f32], t: u32, masked: bool, n_vocab: usize, stop: &[u32]) -> Option<u32> {
    let blocked = |c: usize| masked && stop.contains(&(c as u32));
    let t = t as usize;
    if row.len() < n_vocab {
        let v = *row.get(t)?;
        if row.len() != t + 1 || blocked(t) || v == f32::NEG_INFINITY {
            return None;
        }
        // Not `x > v`: a NaN is not at most `v` either.
        if !row.iter().all(|&x| x <= v) {
            return None;
        }
        return (0..=t)
            .find(|&c| row[c] == v && !blocked(c))
            .map(|c| c as u32);
    }
    let mut row = row.to_vec();
    if masked {
        for &s in stop {
            if let Some(l) = row.get_mut(s as usize) {
                *l = f32::NEG_INFINITY;
            }
        }
    }
    Some(crate::engine::sampling::best_token(&row).unwrap_or(NO_TOKEN))
}

/// Puts the part of a row read back for `need` (`values`, [`Need::len`] long) where a step's
/// output wants it: the row itself into `row`, or the row's pick into `t` (its device argmax
/// until then). `false` when the pick needs the whole row ([`pick`]).
pub(crate) fn took(
    need: Need,
    values: &[f32],
    t: &mut u32,
    row: &mut Vec<f32>,
    n_vocab: usize,
    picks: Picks<'_>,
) -> bool {
    match need {
        Need::Nothing => true,
        Need::Row => {
            *row = values.to_vec();
            true
        }
        Need::Check => {
            let best = crate::engine::sampling::best_token(values);
            let tied = best.is_some_and(|b| values.get(*t as usize) == Some(&values[b as usize]));
            if !tied {
                *t = best.unwrap_or(NO_TOKEN);
            }
            true
        }
        Need::Pick { masked, .. } => match pick(values, *t, masked, n_vocab, picks.stop) {
            Some(p) => {
                *t = p;
                true
            }
            None => false,
        },
    }
}

/// Most F32s [`spans`] reads past between two rows' parts to bring them back in one DMA (a read's
/// fixed cost on a DGX Spark is about what copying 256 KB costs).
pub(crate) const SPAN_GAP: usize = 64 << 10;

/// The reads that bring back `parts` (each a start and a length in F32s, in order, not
/// overlapping): runs of consecutive parts whose gaps are at most `gap` F32s and whose span is
/// at most `cap` F32s, as index ranges into `parts`. A part longer than `cap` is a read alone.
/// Whole rows next to each other come back in one read; a pick's few KB at the start of its row
/// do not drag in the ~1 MB rest of the row before the next one.
pub(crate) fn spans(parts: &[(usize, usize)], gap: usize, cap: usize) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < parts.len() {
        let (start, len) = parts[i];
        let mut end = start + len;
        let mut j = i + 1;
        while let Some(&(s, l)) = parts.get(j) {
            if s.saturating_sub(end) > gap || s + l - start > cap {
                break;
            }
            end = s + l;
            j += 1;
        }
        out.push(i..j);
        i = j;
    }
    out
}

#[cfg(test)]
mod tests;
