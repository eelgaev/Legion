//! A kept graph refused before it runs when ggml-cuda's memory pool cannot hold its scratch
//! (#1400).
//!
//! ggml-cuda takes an op's scratch (a matrix product's operands converted to half precision,
//! say) from a per-device pool of each backend that grows on demand and never shrinks. When
//! the device has no memory left for it to grow, ggml aborts the process. With gather
//! attention over a long context the scores converted for the product with V grow with the
//! context: Gemma 4 31B on two V100s with a q8_0 cache took the server down on a 32K-token
//! prompt, its compute buffers having filled the GPUs. Before a kept graph runs on a discrete
//! GPU, what it takes from the pool at least ([`super::KeptGraph::pool_floor`]) is checked
//! against what the backend's pool already holds and the free device memory; a graph that
//! cannot fit fails with [`super::GgmlError::PoolFull`] (its step's requests get the error)
//! instead.
//!
//! The check refuses no graph that could run: the bound counts only scratch ggml-cuda surely
//! takes (it is at most the real need), and the pool holds at least the most a graph that ran
//! before took. A graph within what ran before is not checked again, so steady decode steps
//! never query the device. Gemma 4 31B, q8_0 cache, two V100s, a 32K-token prompt: chunk after
//! chunk the bound grew by 16 MiB on the last GPU, with 73 then 13 MiB free; the chunk that
//! would have aborted is refused.

#[cfg(test)]
mod tests;

/// The pool's mapping granule: ggml-cuda's virtual-memory pool maps physical memory in
/// granule steps (2 MiB on these GPUs), so after a graph took `held` bytes the pool holds at
/// least `held` rounded up to it.
pub(crate) const GRANULE: usize = 2 << 20;

/// Whether a graph taking `need` bytes of pool scratch at least can run on a device with
/// `free` bytes free, whose pool already held `held` for a graph before (the mapped part
/// rounded up to [`GRANULE`]: room the pool reuses without growing).
pub(crate) fn fits(need: usize, held: usize, free: usize) -> bool {
    short(need, held, free) == 0
}

/// How many bytes `free` lacks for a graph taking `need` bytes of pool scratch ([`fits`]):
/// 0 when it fits.
pub(crate) fn short(need: usize, held: usize, free: usize) -> usize {
    need.saturating_sub(held.next_multiple_of(GRANULE).saturating_add(free))
}
