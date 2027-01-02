//! Requests whose logits no token can be picked from (#1496): a row of NaNs (or only
//! infinities), from the model or from what it was fed. It ends its own request with an error; the
//! others go on, and nothing of it stays in the prefix caches, or sending the request again
//! would read the bad K/V.
//!
//! Which rows: what the picks see anyway, with no pass over the logits of its own. A row
//! sampled on the host ([`crate::engine::sampling::Sampler::sample`]) is poisoned by any NaN. A
//! row picked on the device comes back as an argmax only, which passes NaNs over: it is
//! poisoned when no value is left. Over several ranks or stages rank 0 samples, and the others
//! follow the commits and releases it sends, so the decision is one.

use super::{Active, Seq, Worker, conv_tier, stream};

impl Active<'_> {
    /// Ends it on a poisoned row after `n_past` tokens.
    pub(super) fn poison(&mut self, outbox: &mut stream::Outbox, n_past: usize) {
        self.poisoned = true;
        self.fail(
            outbox,
            format!(
                "the model gave no valid probabilities (NaN) after {n_past} tokens of this \
                 request, which ends here; nothing of it was cached, so it can be sent again"
            ),
        );
    }
}

impl Worker {
    /// Lets a poisoned sequence go: logged, its own cache given back, and what the prefix caches
    /// hold of it (or resumed it from) dropped, but for prefixes other prompts go on from in the
    /// RAM cache. The cold tier's own branches do not count: a block there is written once, by
    /// the first prompt that has it, so another prompt that goes on from it may have computed its
    /// own copy, and a bad one kept would poison every retry, over restarts too. Dropped, the
    /// next prompt with that start computes it and writes it again.
    pub(super) fn drop_poisoned(&mut self, seq: &mut Seq<'_>) {
        tracing::error!(
            request = seq.request,
            position = seq.n_past,
            prompt_tokens = seq.active.prompt_tokens,
            cached_tokens = seq.active.cached,
            images = seq.media.is_some(),
            "no token can be picked from the model's logits (NaN): the request ends with an error"
        );
        // Its reply too where the cache tells it (a preempted sequence's was cached).
        let key = if seq.media.is_none() && seq.history.len() > seq.prompt.len() {
            seq.steering.keyed(&seq.history).to_vec()
        } else {
            seq.cache_key().to_vec()
        };
        let keep = match &mut self.radix {
            Some(radix) => radix.forget(&mut self.pool, &key),
            None => 0,
        };
        for b in self.saved.forget(&key, keep) {
            self.pool.decref(b);
        }
        if self.conv_live()
            && let Some(tier) = &self.conv
        {
            let salt = conv_tier::det_salt(self.conv_det, seq.cache_key().len());
            let mut chains = conv_tier::block_chains_salted(&salt, &key, super::KV_BLOCK);
            tier.forget(chains.split_off((keep / super::KV_BLOCK).min(chains.len())));
        }
        self.release_as(seq, false);
    }
}

/// What the tests break in the worker's steps.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct Faults {
    /// (prompt tokens, tokens): the row after that many tokens of a sequence with that prompt
    /// comes back as NaNs, and its argmax as the CPU gives it: 0 beside a row read back whole,
    /// none where the step looked at the row itself.
    pub nan_after: std::sync::Mutex<Option<(usize, usize)>>,
    /// The next step's end waits until the other end is dropped (before the other faults are read).
    pub hold: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    /// The next copy of a finished chat's blocks fails.
    pub kv_copy_fails: std::sync::atomic::AtomicBool,
    /// Blocks of finished chats moved out of VRAM, and back.
    pub kv_moved: [std::sync::atomic::AtomicUsize; 2],
    /// The next step's end panics.
    pub panic: std::sync::atomic::AtomicBool,
}

#[cfg(test)]
impl Faults {
    /// A copy of finished chats' blocks, `back` to VRAM: counted, or failed as a test asked.
    pub(super) fn kv_copy<E>(
        &self,
        copied: Result<bool, E>,
        blocks: usize,
        back: bool,
    ) -> Result<bool, E> {
        use std::sync::atomic::Ordering::Relaxed;
        if self.kv_copy_fails.swap(false, Relaxed) {
            return Ok(false);
        }
        self.kv_moved[usize::from(back)].fetch_add(blocks, Relaxed);
        copied
    }

    /// [`Worker::finish_step`]'s output with what is to break.
    pub(super) fn apply(
        &self,
        mut out: crate::model::core::StepOutput,
        decoding: &[Seq<'_>],
        prefilling: &[Seq<'_>],
        chunks: &[(usize, usize)],
        n_tok: usize,
    ) -> crate::model::core::StepOutput {
        let hold = self.hold.lock().unwrap().take();
        if let Some(hold) = hold {
            let _ = hold.recv();
        }
        if self.panic.swap(false, std::sync::atomic::Ordering::AcqRel) {
            panic!("broken by the test");
        }
        let after = *self.nan_after.lock().unwrap();
        // The tokens before each of the step's rows (prompts without scores: one row at the end).
        let rows = (decoding.iter())
            .flat_map(|s| (1..=n_tok).map(|j| (s.prompt.len(), s.n_past + j)))
            .chain((chunks.iter()).filter_map(|&(i, len)| {
                let end = prefilling[i].n_past + len;
                (end == prefilling[i].prompt.len()).then_some((end, end))
            }));
        for (r, n) in rows.enumerate() {
            if after == Some(n) {
                out.argmax[r] = if out.rows[r].is_empty() { u32::MAX } else { 0 };
                out.rows[r].fill(f32::NAN);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests;
