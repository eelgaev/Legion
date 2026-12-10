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

use crate::ggml::{BufferType, Context, types};

#[cfg(test)]
mod tests;

/// Values gathered ahead of a fill, for the rows they were gathered for.
#[derive(Default)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct PleAhead {
    held: Option<(Vec<i32>, Held)>,
    /// Pinned host memory the one-stage prompt steps gather into (#1375), grown as needed:
    /// the fill's copy to the device then runs at DMA speed (a 16,384-token chunk of
    /// Qwen4-35B-A3B is 128 MiB of rows, ~24 ms from pageable memory on a GB10).
    pin: Option<Context>,
    /// Fills that took held values.
    hits: u64,
}

/// Where held values are.
enum Held {
    Values(Vec<f32>),
    /// The first this many floats of [`PleAhead::pin`].
    Pinned(usize),
}

impl PleAhead {
    /// Holds `values`, the gather of `rows`, for the next fill (replacing any held ones).
    pub(crate) fn put(&mut self, rows: Vec<i32>, values: Vec<f32>) {
        self.held = Some((rows, Held::Values(values)));
    }

    /// Pinned host memory for `n` floats in buffer type `buft` (kept and grown, a quarter more
    /// for the next prompt's bigger chunks), for [`Self::put_pinned`]; `None` if it does not
    /// allocate. Drops whatever is held: the memory may move.
    pub(crate) fn pinned(&mut self, buft: BufferType, n: usize) -> Option<&mut [f32]> {
        self.held = None;
        let have = self
            .pin
            .as_ref()
            .and_then(|c| c.tensor("ple_pin"))
            .map_or(0, |t| t.nbytes());
        if have < n * 4 {
            self.pin = None;
            let ctx = Context::new(1, 0);
            ctx.new_tensor(types::F32, &[(n + n / 4).max(1) as i64])
                .named("ple_pin");
            ctx.alloc_tensors(buft).ok()?;
            self.pin = Some(ctx);
        }
        let t = self.pin.as_ref()?.tensor("ple_pin")?;
        // SAFETY: the tensor is allocated host memory of at least `n` floats, owned by
        // `self.pin`, which nothing else references while the borrow of `self` lives; any
        // bytes are valid f32s.
        Some(unsafe { std::slice::from_raw_parts_mut((*t.raw()).data.cast::<f32>(), n) })
    }

    /// Holds the first `n` floats of the pinned memory ([`Self::pinned`]), the gather of
    /// `rows`, for the next fill.
    pub(crate) fn put_pinned(&mut self, rows: Vec<i32>, n: usize) {
        self.held = Some((rows, Held::Pinned(n)));
    }

    /// Calls `write` with the held values if they are the gather of exactly `rows`, and
    /// returns whether it did. Whatever was held is dropped either way: a fill is the one place
    /// the values go.
    pub(crate) fn take_with(&mut self, rows: &[i32], write: impl FnOnce(&[f32])) -> bool {
        let Some((held, values)) = self.held.take() else {
            return false;
        };
        if held != rows {
            return false;
        }
        match values {
            Held::Values(v) => write(&v),
            Held::Pinned(n) => {
                let Some(t) = self.pin.as_ref().and_then(|c| c.tensor("ple_pin")) else {
                    return false;
                };
                // SAFETY: `put_pinned` held the first `n` floats of this live pinned tensor
                // (`pinned` dropped the hold whenever the memory could move).
                write(unsafe { std::slice::from_raw_parts((*t.raw()).data.cast::<f32>(), n) });
            }
        }
        self.hits += 1;
        true
    }

    /// The held values if they are the gather of exactly `rows` (see [`Self::take_with`]).
    #[cfg(test)]
    pub(crate) fn take(&mut self, rows: &[i32]) -> Option<Vec<f32>> {
        let mut out = None;
        self.take_with(rows, |v| out = Some(v.to_vec()));
        out
    }

    /// Fills that took held values so far.
    #[cfg(test)]
    pub(crate) fn hits(&self) -> u64 {
        self.hits
    }
}
