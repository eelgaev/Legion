//! `--auto-recover-memory <IDLE>` (#1397): an engine idle for `IDLE` (nothing running, queued
//! or waiting) gives the compute working memory its steps keep back to the GPU
//! ([`crate::model::core::Executor::release_compute`]): the kept step graphs' compute buffers,
//! which after a long prompt hold a GiB or more that other programs on the GPU (a video
//! encoder, a game) could use. The KV cache, weights and saved states stay. The next request's
//! steps take it back as they build their graphs.
//!
//! If another program took that memory meanwhile, a prompt step whose compute buffer no
//! longer fits runs again in smaller steps (halved down to [`MIN_STEP`] tokens) instead of
//! failing; only a step of [`MIN_STEP`] tokens that does not fit even in unified memory fails,
//! with an error saying so. The cap lasts until the engine is idle again.

use std::time::Duration;

use crate::model::core::KV_BLOCK;

/// The smallest prompt step (tokens) a step that ran out of GPU memory is cut down to.
pub(crate) const MIN_STEP: usize = 256;

/// The start of [`crate::model::core::ModelError::StepOutOfMemory`]'s message: a step's compute
/// buffer did not fit.
const STEP_OOM: &str = "out of GPU memory on ";

/// What it says further on, unlike [`crate::ggml::GgmlError::PoolFull`], which starts the same.
const STEP_BUFFER: &str = "MiB compute buffer";

/// The engine's `--auto-recover-memory` state.
#[derive(Debug)]
pub(crate) struct AutoRecover {
    /// How long the engine idles before it releases.
    pub idle: Duration,
    /// A prompt step that runs out of GPU memory runs again in smaller steps (one stage, no
    /// pipelined groups: such a step fails before any of it ran).
    pub smaller_steps: bool,
    /// The compute buffers are released and no step ran since: the bytes released.
    released: Option<usize>,
    /// The most tokens a prompt step takes after one ran out of memory (0: no cap).
    cap: usize,
}

impl AutoRecover {
    pub(crate) fn new(idle: Duration, smaller_steps: bool) -> Self {
        Self {
            idle,
            smaller_steps,
            released: None,
            cap: 0,
        }
    }

    /// How much longer an engine idle for `idle_for` waits before releasing; `None` once it
    /// released (nothing more to give back until a step runs).
    pub(crate) fn wait_left(&self, idle_for: Duration) -> Option<Duration> {
        self.released
            .is_none()
            .then(|| self.idle.saturating_sub(idle_for))
    }

    /// The compute buffers (`bytes`) were released.
    pub(crate) fn note_released(&mut self, bytes: usize) {
        self.released = Some(bytes);
    }

    /// After a step ran: the bytes the release before it gave back, if it was the first step
    /// since one (it took the memory back).
    pub(crate) fn take_released(&mut self) -> Option<usize> {
        self.released.take()
    }

    /// The engine is idle: prompt steps go back to their full size.
    pub(crate) fn idle_reset(&mut self) {
        self.cap = 0;
    }

    /// The prompt step cap (0: none).
    pub(crate) fn cap(&self) -> usize {
        self.cap
    }

    /// After a step whose largest prompt chunk of `tokens` tokens ran out of GPU memory: the
    /// new cap, half of it in whole KV blocks, at least [`MIN_STEP`]. `None` when the step was
    /// no bigger than [`MIN_STEP`] already, or the cap did not cut it (an image read whole,
    /// `Media::uncut`): nothing smaller to try, the same step would run again.
    pub(crate) fn shrink(&mut self, tokens: usize) -> Option<usize> {
        let next = smaller_step(tokens)?;
        if self.cap != 0 && next >= self.cap {
            return None;
        }
        self.cap = next;
        Some(next)
    }
}

/// Half of `tokens` in whole KV blocks, at least [`MIN_STEP`]; `None` for a step of at most
/// [`MIN_STEP`] tokens.
pub(crate) fn smaller_step(tokens: usize) -> Option<usize> {
    if tokens <= MIN_STEP {
        return None;
    }
    Some((tokens / 2 / KV_BLOCK * KV_BLOCK).max(MIN_STEP))
}

/// The prompt step a failed step may run again smaller ([`AutoRecover::shrink`]): its largest
/// prompt chunk `tokens` when the target's own forward pass failed (`target_failed`; it then ran
/// none of the step), else 0. An error after the target ran (a draft model's step in
/// `finish_step` under `--spec draft`) comes once the target advanced its sequences and
/// sampled, so running the step again would leave them stuck: it fails the requests.
pub(crate) fn retry_step(tokens: usize, target_failed: bool) -> usize {
    if target_failed { tokens } else { 0 }
}

/// `tokens` within the prompt step cap `cap` (0: no cap).
pub(crate) fn capped(tokens: usize, cap: usize) -> usize {
    if cap == 0 { tokens } else { tokens.min(cap) }
}

/// Whether a step's error is a compute buffer that did not fit
/// ([`crate::model::core::ModelError::StepOutOfMemory`]). Not a full pool: by then the step's
/// inputs are filled, and with them a Qwen4 sequence's token history has moved on, so the same
/// tokens would not run again as if for the first time.
pub(crate) fn is_step_oom(error: &str) -> bool {
    error.starts_with(STEP_OOM) && error.contains(STEP_BUFFER)
}

/// The error of a prompt step of `tokens` tokens that did not fit and cannot be made smaller
/// ([`AutoRecover::shrink`]; `error`: the step's own).
pub(crate) fn smallest_step_error(error: &str, tokens: usize) -> String {
    let step = if tokens <= MIN_STEP {
        format!("the smallest prompt step ({MIN_STEP} tokens)")
    } else {
        format!("a prompt step of {tokens} tokens that cannot be split (an image read whole)")
    };
    format!(
        "--auto-recover-memory: {step} does not fit in GPU memory: another program holds the \
         memory the steps need; free some and send the request again ({error})"
    )
}

/// Why `--auto-recover-memory` cannot run with tensor parallelism over ranks (`tp_ranks`:
/// `--tp-per-gpu`, `--tp-rank`) or a model split over nodes (`node`: `--node-rank`): the
/// other ranks run their steps with executors of their own, which a release on this one
/// would not reach. `None` when it can.
pub(crate) fn refuse_ranks(tp_ranks: bool, node: bool) -> Option<String> {
    let what = match (tp_ranks, node) {
        (true, _) => "tensor parallelism over ranks (--tp-per-gpu, --tp-rank)",
        (false, true) => "a model split over nodes (--node-rank)",
        (false, false) => return None,
    };
    Some(format!(
        "--auto-recover-memory does not work with {what}: the other ranks keep their compute \
         buffers, only this rank's would go back to the GPU; leave it out"
    ))
}

#[cfg(test)]
mod tests;
