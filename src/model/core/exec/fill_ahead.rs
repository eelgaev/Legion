//! A long prompt's next chunk's n-gram rows gathered while the current chunk computes (#1375).
//!
//! qwen4exp's per-layer n-gram embedding input is a step's table rows, dequantized on the host
//! ([`Model::fill_ple`](crate::model::core::Model)). On a DGX Spark (GB10, Qwen4-35B-A3B NVFP4,
//! `--ngram-ram all`) a 16,384-token prompt step's fill took ~40-47 ms (~19 ms at 8,192),
//! almost all of it that gather, with the GPU idle between the steps: ~1.4% of a 123K prompt's
//! time to first token, at 4K steps as at 16K.
//!
//! The rows depend only on the chunk's tokens and the slot's token history, which this step's
//! fill already advanced. The engine names the next chunk's tokens
//! ([`Executor::set_prompt_next_tokens`]), and a one-stage step of one prompt chunk gathers
//! their rows between its launch and its wait, as a pipelined prompt's rounds do for their
//! next micro-chunk ([`Model::gather_ple_ahead`](crate::model::core::Model)). The next fill
//! writes the held values only for an identical row list, and they are the gather of exactly
//! those rows, so the input's bytes are the same either way; any other step just gathers its
//! own. Only host memory is touched while the GPU computes: the rows go into pinned memory
//! where the device has it, so the fill's copy of them (128 MiB per 16,384-token chunk) runs
//! at DMA speed instead of ~24 ms from pageable memory.
//!
//! Not with an n-gram store that reads the SSD (its rows go late to the step's compute, see
//! `Model::set_ple_late`), not for models without the embedding. On by default;
//! `legion serve --no-prompt-fill-ahead` turns it off.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::{Executor, Group, Logits, SeqInput};

#[cfg(test)]
mod tests;

static ON: AtomicBool = AtomicBool::new(true);

/// Whether one-stage prompt steps gather the next chunk's n-gram rows while they compute (on
/// by default; `legion serve --no-prompt-fill-ahead` turns it off).
pub fn set_enabled(on: bool) {
    ON.store(on, Relaxed);
}

/// See [`set_enabled`].
pub fn enabled() -> bool {
    ON.load(Relaxed)
}

/// The tokens of the prompt chunk the engine runs after this step, in its slot
/// ([`Executor::set_prompt_next_tokens`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptNextTokens {
    pub slot: usize,
    pub tokens: Vec<u32>,
}

/// Whether a step gathers the next chunk's rows ahead: a round of the only stage (`n_stages`)
/// running a step of one micro-chunk (`n_micro`), with the switch and the executor's
/// gather-ahead on (`on`), a model that gathers its rows on the host from memory (`gathers`)
/// and tokens named (`named`).
pub(super) fn applies(
    on: bool,
    n_stages: usize,
    n_micro: usize,
    gathers: bool,
    named: bool,
) -> bool {
    on && n_stages == 1 && n_micro == 1 && gathers && named
}

/// The one-group prompt step of `next`, as far as its n-gram rows go: its slot, its tokens,
/// not a verify group (the rows read nothing else).
pub(super) fn next_group(next: &PromptNextTokens) -> Group<'_> {
    Group {
        slot: next.slot,
        seqs: vec![SeqInput {
            tokens: &next.tokens,
            n_past: 0,
            blocks: &[],
            ring: 0,
            logits: Logits::None,
            media: None,
        }],
        verify: false,
    }
}

impl Executor {
    /// The tokens of the prompt chunk the next step's successor runs, in its slot, if the
    /// engine knows them: the next step gathers their n-gram rows while it computes
    /// (`fill_ahead`). Only the next [`Self::step`] reads it.
    pub fn set_prompt_next_tokens(&mut self, next: Option<PromptNextTokens>) {
        self.prompt_next_tokens = next;
    }

    /// Whether this step, a round of the only stage on one micro-chunk (`n_micro`), gathers
    /// `next`'s rows ahead ([`applies`]).
    pub(super) fn fills_ahead(&self, n_micro: usize, next: Option<&PromptNextTokens>) -> bool {
        applies(
            enabled() && self.ple_ahead,
            self.stages.len(),
            n_micro,
            self.parts(0).ple && self.model.gathers_ple_ahead(),
            next.is_some_and(|n| !n.tokens.is_empty()),
        )
    }

    /// Gathers the n-gram rows of `next` for the next fill, from the slot history stage 0's
    /// fill of this step left, into pinned host memory where the stage's device has it (the
    /// fill's copy to the device then runs at DMA speed: 128 MiB of rows per 16,384-token
    /// chunk of Qwen4-35B-A3B took ~24 ms from pageable memory on a GB10).
    pub(super) fn gather_prompt_next(&self, next: &PromptNextTokens) {
        let st = &self.stages[0];
        let buft = if st.backend.is_meta() {
            None
        } else {
            st.backend.device().host_buffer_type()
        };
        self.model
            .gather_ple_ahead_pinned(&[next_group(next)], &st.rec, buft);
    }
}
