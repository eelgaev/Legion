//! `--long-prompt-pause` (#1486): how many prompt tokens a step takes over the borrowed expert
//! cache ([`super::LongPrompts`]) while other sequences write, sized so they wait about that
//! long for it.
//!
//! Such a step copies the experts of every layer into VRAM however few tokens it reads, and
//! the copies overlap the compute: up to some size a step takes the time of the copies, past it
//! about as much longer as it reads more. On an L40S (PCIe 4.0 x16) with Qwen4-35B-A3B NVFP4
//! that is 0.78 s up to about 7,000 tokens, then 0.11 s per 1,000. One step of up to
//! `--long-batch-tokens` held the writing sequences for the whole prompt (35K tokens: 4.7 s);
//! steps near the bend read it almost as fast.
//!
//! The size follows the measured steps ([`LentPause::record`]), so nothing about the link, the
//! GPU or the model has to be known. Where the copies alone take longer than the pause (two
//! L40S with Qwen3.8-Flash-Next: 1.4 s), smaller steps shorten little and only read more slowly:
//! there a step reads as much as takes the copies' time again.
//!
//! A step over the pause may be long for its copies or for its compute, which can also have got
//! slower since the best pace was measured. A smaller step tells ([`LentPause::over`]).

use crate::model::core::KV_BLOCK;

/// `--long-prompt-pause` when none is given, in milliseconds. 0 over a layer split: each step
/// fills and drains the pipeline there, and two L40S read a 35K prompt in 8.8 s instead of 4.5
/// (longest pause 1.7 s instead of 4.5).
pub(super) fn default_ms(stages: usize) -> u32 {
    if stages > 1 { 0 } else { 1000 }
}

/// Prompt tokens before anything is measured.
const START: usize = 8192;
/// The fewest and the most it comes to.
const MIN: usize = 1024;
const MAX: usize = 1 << 20;
/// A step mostly copies when a bigger one read this many times as fast.
const COPIES: f64 = 1.5;
/// The share of the pause a step is sized for (steps of one size differ by a few percent).
const SHARE: f64 = 0.9;
/// Steps over the pause for which "the copies take the time" holds until it is tried again.
const TRUST: u32 = 32;

/// The size of the steps other sequences wait for (see the module docs).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct LentPause {
    target_ms: f64,
    tokens: usize,
    /// The best pace of a step over the borrowed cache, in tokens per millisecond.
    best: f64,
    /// The quickest step that did not lend the cache: its milliseconds and its pace.
    quickest: (f64, f64),
    /// A step over the pause, in tokens and milliseconds, that a smaller one is compared with.
    longer: Option<(usize, f64)>,
    /// Steps over the pause left that keep their size for the copies.
    copies: u32,
}

impl LentPause {
    /// `None` for a pause of 0 (steps of up to `--long-batch-tokens`), and with
    /// `--deterministic` (`steady`), whose steps must not follow the clock.
    pub fn new(ms: u32, steady: bool) -> Option<Self> {
        (ms > 0 && !steady).then(|| Self {
            target_ms: f64::from(ms),
            tokens: START,
            best: 0.0,
            quickest: (f64::INFINITY, f64::INFINITY),
            longer: None,
            copies: 0,
        })
    }

    /// The prompt tokens of the next step, with `left` still to read: equal parts, as a short
    /// last step would copy every expert for a few tokens.
    pub fn take(&self, left: usize) -> usize {
        let steps = left.div_ceil(self.tokens).max(1);
        left.div_ceil(steps).next_multiple_of(KV_BLOCK)
    }

    /// A step over the borrowed cache read `tokens` prompt tokens in `ms`, planning and the
    /// lend included (`lends`: this step's), while others wrote (`waited`) or alone.
    pub fn record(&mut self, tokens: usize, ms: f64, waited: bool, lends: bool) {
        if tokens == 0 || ms <= 0.0 {
            return;
        }
        let pace = tokens as f64 / ms;
        self.best = self.best.max(pace);
        if !lends && ms < self.quickest.0 {
            self.quickest = (ms, pace);
        }
        if !waited {
            return;
        }
        // Where the copies alone take longer than the pause: as much compute as copies.
        let (quickest, its_pace) = self.quickest;
        let goal = if quickest > self.target_ms && its_pace * COPIES < self.best {
            2.0 * quickest
        } else {
            self.target_ms
        };
        // A step takes at most in proportion to its tokens more than a smaller one, so this
        // many stay within the goal for sure.
        let fits = (pace * goal * SHARE) as usize;
        let size = if ms <= goal {
            (self.longer, self.copies) = (None, 0);
            self.tokens.max(fits)
        } else {
            self.over(tokens, ms, fits)
        };
        self.tokens = size.clamp(MIN, MAX) / KV_BLOCK * KV_BLOCK;
    }

    /// The size after a step of `tokens` that took `ms`, longer than it should, where `fits`
    /// tokens would not.
    fn over(&mut self, tokens: usize, ms: f64, fits: usize) -> usize {
        // If all of its time were copies, so few tokens would read at half the best pace.
        let least = (self.best * ms / 2.0) as usize;
        if fits >= least {
            return self.tokens.min(fits);
        }
        if self.copies > 0 {
            self.copies -= 1;
            return least;
        }
        // Whether it is the copies: then a smaller step takes about as long. Compute takes in
        // proportion to the tokens; the line between the two is the root of their ratio.
        if let Some((more, its_ms)) = self.longer
            && tokens < more
            && ms > its_ms * (tokens as f64 / more as f64).sqrt()
        {
            (self.longer, self.copies) = (None, TRUST);
            return least;
        }
        self.longer = Some((tokens, ms));
        self.tokens.min(fits)
    }
}

#[cfg(test)]
mod tests;
