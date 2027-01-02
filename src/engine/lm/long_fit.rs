//! A long prompt's steps on one GPU, no bigger than fits its free VRAM (#1530).
//!
//! With the expert cache lent, a prompt alone is read in steps of up to `--long-alone-tokens`,
//! one graph each on one GPU. That size is the user's or the default (262,144), not the card's:
//! Qwen4-35B-A3B's step of 134,976 tokens takes 40 GiB. Its buffer went to unified memory with
//! all but 512 MiB of an L40S, and ggml-cuda's memory pool, which needs 1.1 GiB beside a step of
//! that size, aborted the process. So before a big step its graph is planned (not allocated), and
//! a step that needs more than is free is cut to what fits ([`fit_step`]). Should one still not
//! get its buffer, it fails before any of it ran and runs again in half ([`BigSteps`]).

use super::auto_recover;
use crate::model::core::grid_y::MAX_GRID_Y;
use crate::model::core::{KV_BLOCK, StepPart};

/// Steps of at most this many tokens are neither cut nor failed: one that does not fit goes to
/// unified memory, as every step did before.
pub(super) const MIN_FIT: usize = super::MIN_LENT_MICRO;

/// The most tokens of a step that is cut, 65,472: the whole KV blocks at which the fused norm and
/// gate kernels still run. Above them ggml's single ops take about a second longer per 100,000
/// tokens on an L40S, more than fewer steps save. A step that fits keeps its size.
const MOST_CUT: usize = MAX_GRID_Y as usize / KV_BLOCK * KV_BLOCK;

/// How often [`fit_step`] plans a graph before it halves instead.
const PLANS: usize = 4;

/// The most tokens up to `want`, in whole KV blocks and at least [`MIN_FIT`], of which `plan` says
/// that they fit: it gives the bytes a step of so many tokens needs and those it can have.
/// `want` itself when it fits, or when a step cannot be planned; else at most [`MOST_CUT`].
pub(super) fn fit_step(
    want: usize,
    mut plan: impl FnMut(usize) -> Option<(usize, usize)>,
) -> usize {
    let mut tokens = want;
    let mut last: Option<(usize, usize)> = None;
    for tries in 0.. {
        if tokens <= MIN_FIT {
            return MIN_FIT.min(want);
        }
        let Some((need, room)) = plan(tokens) else {
            return want;
        };
        if need <= room {
            return tokens;
        }
        // In proportion fits where the need is mostly an amount per token. Beside a big constant
        // part it does not: then by the line through the last two plans.
        let share = (tokens as u128 * room as u128 / need as u128) as usize;
        let line = last
            .and_then(|(t, n)| Some((t.checked_sub(tokens)?, n.checked_sub(need)?)))
            .filter(|&(_, grows)| grows > 0)
            .map(|(more, grows)| {
                let over = (need - room) as u128 * more as u128;
                tokens.saturating_sub(over.div_ceil(grows as u128) as usize)
            });
        last = Some((tokens, need));
        let next = if tries < PLANS {
            share.min(line.unwrap_or(share))
        } else {
            tokens / 2
        };
        // Always smaller, by a block at least.
        tokens = next.min(tokens - 1).min(MOST_CUT) / KV_BLOCK * KV_BLOCK;
    }
    unreachable!("the steps only get smaller")
}

/// The groups of a step of `tokens` tokens: that of the `writing` sequences (their rows with the
/// drafts to verify, after the longest one's tokens), then as much as is left of each of `prompts`
/// (tokens read, tokens to read), in their order. Each group stays within its own sequence's
/// context.
pub(super) fn parts(
    tokens: usize,
    writing: Option<StepPart>,
    prompts: &[(usize, usize)],
) -> Vec<StepPart> {
    let mut parts: Vec<_> = writing.into_iter().collect();
    let mut left = tokens.saturating_sub(writing.map_or(0, |w| w.n_seqs * w.n_tok));
    for &(n_past, to_read) in prompts {
        let n_tok = to_read.min(left);
        if n_tok > 0 {
            parts.push(StepPart {
                n_seqs: 1,
                n_tok,
                n_past,
                verify: false,
            });
            left -= n_tok;
        }
    }
    parts
}

/// The most tokens a sequence of a step's `parts` has after it.
pub(super) fn reach(parts: &[StepPart]) -> usize {
    parts.iter().map(|p| p.n_past + p.n_tok).max().unwrap_or(0)
}

/// The big steps of the prompts reading over a lent expert cache on one GPU.
#[derive(Debug, Default)]
pub(super) struct BigSteps {
    /// The step planned last: its tokens, its [`reach`] and the bytes it needs.
    planned: Option<(usize, usize, usize)>,
    /// The most tokens a step takes after one did not get its buffer (0: no cap), until the cache
    /// is restored.
    cap: usize,
    /// The step now planned is one of these: it fails rather than spill, and runs again smaller.
    pub(super) on: bool,
}

impl BigSteps {
    /// Whether a step of `tokens` tokens surely fits `room` bytes: by the last plan it needs at
    /// most half of them. Then it is not planned again, so that prompts of a few thousand tokens
    /// do not pay for it. A step grows with the chat too, so the plan does not speak for one of
    /// more than a quarter more `reach` (#1528).
    pub(super) fn surely_fits(&self, tokens: usize, reach: usize, room: usize) -> bool {
        self.planned.is_some_and(|(t, r, need)| {
            let need = need as u128 * tokens.max(t) as u128 / t.max(1) as u128;
            reach <= r + r / 4 && 2 * need <= room as u128
        })
    }

    /// A step of `tokens` tokens and of `reach` was planned to need `need` bytes.
    pub(super) fn note_plan(&mut self, tokens: usize, reach: usize, need: usize) {
        self.planned = Some((tokens, reach, need));
    }

    pub(super) fn cap(&self) -> usize {
        self.cap
    }

    /// The rows the next step may have, the writing sequences' among them, when `fit` of the
    /// `want`ed ones fit: all it may take otherwise (`max_batch`, within the cap) if they all do.
    pub(super) fn rows(&self, max_batch: usize, want: usize, fit: usize) -> usize {
        if fit < want {
            fit
        } else {
            auto_recover::capped(max_batch, self.cap)
        }
    }

    /// After a step whose largest prompt chunk of `tokens` tokens did not get its buffer: the new
    /// cap, half of it. `None` where nothing smaller is left to try.
    pub(super) fn shrink(&mut self, tokens: usize) -> Option<usize> {
        let next = auto_recover::smaller_step(tokens)?;
        if self.cap != 0 && next >= self.cap {
            return None;
        }
        self.cap = next;
        Some(next)
    }

    /// The expert cache is restored: the next long prompt starts without a cap.
    pub(super) fn restored(&mut self) {
        self.cap = 0;
    }
}

#[cfg(test)]
mod tests;
