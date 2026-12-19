//! A pipelined prompt's next n-gram rows, gathered while the stages compute (#439).
//!
//! The per-layer n-gram embedding's input is a step's table rows, dequantized on the host
//! ([`Model::fill_ple`](crate::model::core::Model)): ~8 ms for a 4,096-token micro-chunk of
//! Qwen3.8-Flash-Next on an AC922. Its stage fills that input once its own graph of the round is
//! done (the inputs may share memory with the graph), and on a long prompt that stage (the
//! first) is the round's slowest one, so the gather sat between its graphs with every GPU
//! waiting. The rows depend only on the micro-chunk's tokens and the slot's token history, so
//! the executor gathers them as soon as the round is launched; the fill then only writes them.
//!
//! What a fill writes is the gather of exactly the rows it hashes: held values are used only
//! for an identical row list, so the input's bytes are the same either way.
//!
//! One GPU (#1402): a lone prompt's step gathers the next step's rows the same way while it
//! computes (the engine names the next chunk's tokens, [`Executor::set_prompt_next_ids`]); a
//! 16,384-token step of Qwen4-35B-A3B on a DGX Spark spent ~38 ms on the gather and its copy
//! between two graphs. A big gather's values also go into one reused buffer
//! ([`PleAhead::buffer`]) instead of a fresh 128 MiB allocation per step, whose pages faulted
//! in on every step (32,769 minor faults).
//!
//! [`Executor::set_prompt_next_ids`]: crate::model::core::Executor::set_prompt_next_ids

#[cfg(test)]
mod tests;

/// Values gathered ahead of a fill, for the rows they were gathered for.
#[derive(Default)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct PleAhead {
    held: Option<(Vec<i32>, Vec<f32>)>,
    /// Fills that took held values.
    hits: u64,
    /// A big gather's buffer, kept for the next one ([`Self::buffer`]).
    spare: Vec<f32>,
}

/// Gathers of at least this many values (a 1,024-token step's at 16 rows of 64) keep their
/// buffer for the next one; a smaller one (decoding: the prompt is done) drops it.
pub(crate) const SPARE_MIN: usize = 1 << 20;

impl PleAhead {
    /// Holds `values`, the gather of `rows`, for the next fill (replacing any held ones).
    pub(crate) fn put(&mut self, rows: Vec<i32>, values: Vec<f32>) {
        self.held = Some((rows, values));
    }

    /// The held values if they are the gather of exactly `rows`. Whatever was held is
    /// dropped either way: a fill is the one place the values go.
    pub(crate) fn take(&mut self, rows: &[i32]) -> Option<Vec<f32>> {
        let (held, values) = self.held.take()?;
        if held != rows {
            return None;
        }
        self.hits += 1;
        Some(values)
    }

    /// A buffer of `n` values for a gather to overwrite all of: the kept one for a big
    /// gather (its stale values in place: no page faults and no zeroing up to its length), a
    /// new zeroed allocation otherwise (fresh pages, not written twice), and a kept one is
    /// dropped for a small gather.
    pub(crate) fn buffer(&mut self, n: usize) -> Vec<f32> {
        let mut v = if n >= SPARE_MIN {
            std::mem::take(&mut self.spare)
        } else {
            self.spare = Vec::new();
            Vec::new()
        };
        if v.capacity() < n {
            return vec![0.0; n];
        }
        if v.len() < n {
            v.resize(n, 0.0);
        } else {
            v.truncate(n);
        }
        v
    }

    /// Takes back a gather's buffer once its values are written, if it is a big one
    /// ([`Self::buffer`]).
    pub(crate) fn give_back(&mut self, v: Vec<f32>) {
        if v.len() >= SPARE_MIN {
            self.spare = v;
        }
    }

    /// Fills that took held values so far.
    #[cfg(test)]
    pub(crate) fn hits(&self) -> u64 {
        self.hits
    }
}
