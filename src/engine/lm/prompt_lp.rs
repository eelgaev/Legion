//! Prompt log probabilities (`SamplingParams::prompt_logprobs`, #1392): teacher-forced scoring
//! of a prompt's last tokens. The prompt chunks that hold rows of the scored tail return those
//! rows ([`Logits::Tail`]) instead of none (or only the last); each row scores the prompt token
//! after it. The rows come out of the same prompt steps as without scoring (the same chunks,
//! tokens and kernels), so what they score is what serving computes. A step of 64 rows or more
//! hands them out as it computes them, a few at a time ([`StepScores`], #1468).

use std::sync::{Arc, OnceLock};

use crate::engine::{PromptLogprobs, PromptTokenLogprob};
use crate::model::core::{Logits, TailRead};

/// The rows a prompt chunk of `len` tokens ending at `end` of a `prompt_len`-token prompt
/// returns for `scored`: those of positions `p` whose next token (`p + 1`) is one of the last
/// `scored.last` prompt tokens, and the prompt's last position (the first output token's row).
/// They are always the chunk's last rows.
pub(super) fn rows(scored: PromptLogprobs, len: usize, end: usize, prompt_len: usize) -> usize {
    let first = prompt_len.saturating_sub(scored.last as usize).max(1) - 1;
    end.saturating_sub(first.max(end.saturating_sub(len)))
}

/// Of a chunk's [`rows`]: the position of the first and how many score prompt tokens (all but
/// the prompt's last position, whose row samples the first output token).
pub(super) fn scored_rows(
    scored: PromptLogprobs,
    len: usize,
    end: usize,
    prompt_len: usize,
) -> (usize, usize) {
    let n = rows(scored, len, end, prompt_len);
    (end - n, n - usize::from(n > 0 && end == prompt_len))
}

/// What a prompt chunk of `len` tokens ending at `end` returns: `last` (the sequence's kind of
/// row for its first output token) when it ends the prompt, nothing before that; with prompt
/// log probabilities its rows of the scored tail ([`rows`]).
pub(super) fn chunk_logits(
    last: Logits,
    scored: Option<PromptLogprobs>,
    len: usize,
    end: usize,
    prompt_len: usize,
) -> Logits {
    match scored.map_or(0, |s| rows(s, len, end, prompt_len)) {
        0 if end == prompt_len => last,
        0 => Logits::None,
        n => Logits::Tail(n),
    }
}

/// Prompt token `token` at position `pos` scored by the logits `row` of the position before
/// it, with the `top` most likely tokens (most likely first, the lower id first on ties).
/// The log-softmax is taken in F64.
pub(super) fn score(row: &[f32], pos: usize, token: u32, top: u32) -> PromptTokenLogprob {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = row
        .iter()
        .map(|&v| (v as f64 - max).exp())
        .sum::<f64>()
        .ln()
        + max;
    let lp = |v: f32| (v as f64 - lse) as f32;
    let logprob = row
        .get(token as usize)
        .map_or(f32::NEG_INFINITY, |&v| lp(v));
    let k = (top as usize).min(row.len());
    let mut ids: Vec<u32> = (0..row.len() as u32).collect();
    let order = |a: &u32, b: &u32| (row[*b as usize].total_cmp(&row[*a as usize])).then(a.cmp(b));
    if k > 0 && k < ids.len() {
        ids.select_nth_unstable_by(k - 1, order);
    }
    ids.truncate(k);
    ids.sort_unstable_by(order);
    PromptTokenLogprob {
        pos: pos as u32,
        token,
        logprob,
        top: ids.into_iter().map(|i| (i, lp(row[i as usize]))).collect(),
    }
}

/// The scores of a step's prompt rows, taken as the executor computes their logits a few rows at
/// a time ([`crate::model::core::TailUse`], #1468), so no more than those few are ever held.
#[derive(Default)]
pub(super) struct StepScores {
    /// Per logits row of the step: the prompt token it scores (its position, id, and the
    /// alternatives asked for), `None` for a row to sample from.
    rows: Vec<Option<(usize, u32, u32)>>,
    got: Vec<OnceLock<PromptTokenLogprob>>,
}

impl StepScores {
    /// The step's next `n` logits rows score nothing.
    pub(super) fn skip(&mut self, n: usize) {
        self.rows.extend(std::iter::repeat_n(None, n));
    }

    /// The step's next rows are `prompt`'s chunk of `len` tokens ending at `end`, scored for
    /// `scored` ([`rows`]).
    pub(super) fn chunk(&mut self, scored: PromptLogprobs, len: usize, end: usize, prompt: &[u32]) {
        let (first, n) = scored_rows(scored, len, end, prompt.len());
        let row = |p: usize| Some((p + 1, prompt[p + 1], scored.top));
        self.rows.extend((first..first + n).map(row));
        self.skip(rows(scored, len, end, prompt.len()) - n);
    }

    /// Whether any row is scored.
    pub(super) fn any(&self) -> bool {
        self.rows.iter().any(Option::is_some)
    }

    /// What the executor calls with each row of a long tail: scores it, or keeps the row that
    /// samples the first output token.
    pub(super) fn reader(mut self) -> (Arc<Self>, TailRead) {
        self.got = self.rows.iter().map(|_| OnceLock::new()).collect();
        let this = Arc::new(self);
        let s = Arc::clone(&this);
        let read = move |at: usize, row: &[f32]| match s.rows.get(at) {
            Some(&Some((pos, token, top))) => {
                let _ = s.got[at].set(score(row, pos, token, top));
                false
            }
            _ => true,
        };
        (this, Arc::new(read))
    }

    /// The scores of the rows from `at` on, `None` where a row's logits came back whole or not
    /// at all.
    pub(super) fn from(&self, at: usize) -> impl Iterator<Item = Option<PromptTokenLogprob>> {
        self.got.iter().skip(at).map(|g| g.get().cloned())
    }
}

#[cfg(test)]
mod tests;
