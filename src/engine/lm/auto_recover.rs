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
    /// no bigger than [`MIN_STEP`] already (nothing smaller to try).
    pub(crate) fn shrink(&mut self, tokens: usize) -> Option<usize> {
        let next = smaller_step(tokens)?;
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

/// `tokens` within the prompt step cap `cap` (0: no cap).
pub(crate) fn capped(tokens: usize, cap: usize) -> usize {
    if cap == 0 { tokens } else { tokens.min(cap) }
}

/// Whether a step's error is a compute buffer that did not fit
/// ([`crate::model::core::ModelError::StepOutOfMemory`]).
pub(crate) fn is_step_oom(error: &str) -> bool {
    error.starts_with(STEP_OOM)
}

/// The error of a prompt step that did not fit even at [`MIN_STEP`] tokens (`error`: the
/// step's own).
pub(crate) fn smallest_step_error(error: &str) -> String {
    format!(
        "--auto-recover-memory: the smallest prompt step ({MIN_STEP} tokens) does not fit in GPU \
         memory: another program holds the memory the steps need; free some and send the \
         request again ({error})"
    )
}

#[cfg(test)]
mod tests;
