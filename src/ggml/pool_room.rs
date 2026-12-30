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
    need <= held.next_multiple_of(GRANULE).saturating_add(free)
}

/// The bytes the pool that held `held` for a graph before grows by for one that takes `need`:
/// one part, wholly in host memory where the device has no room for it (#1523).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn growth(need: usize, held: usize) -> usize {
    (need.next_multiple_of(GRANULE)).saturating_sub(held.next_multiple_of(GRANULE))
}

/// The least VRAM a step graph's new compute buffer leaves free for ggml-cuda's pool to grow
/// in (#1194): [`GROWTH_ROOM_PER_TOKEN`] per token of the step, at least [`GROWTH_ROOM_MIN`],
/// at most [`GROWTH_ROOM_MAX`]. The pool grows as a new graph runs and aborts the process when
/// the device has nothing left, so a buffer that leaves less is handled as one that did not
/// fit (other kept graphs dropped, then the buffer spills into host memory) before the graph
/// runs. On two V100s with Qwen3.8-Flash-Next a 1,024-token step's 406 MiB buffer left 7 MiB
/// and the pool's growth aborted; the pool grew 8-58 MiB in 3-12K-token steps, and steady
/// serving keeps ~150 MiB free at its peaks, so the room does not fire there.
pub(crate) fn growth_room(tokens: usize) -> usize {
    tokens
        .saturating_mul(GROWTH_ROOM_PER_TOKEN)
        .clamp(GROWTH_ROOM_MIN, GROWTH_ROOM_MAX)
}

/// [`growth_room`] per token of a step.
pub(crate) const GROWTH_ROOM_PER_TOKEN: usize = 64 << 10;
/// [`growth_room`] of any step: a decode step's too.
pub(crate) const GROWTH_ROOM_MIN: usize = 64 << 20;
/// [`growth_room`] at most: what a step leaves free while the expert cache is lent.
pub(crate) const GROWTH_ROOM_MAX: usize = 512 << 20;

/// Whether a graph whose compute buffer left `free` bytes free on its device leaves ggml-cuda's
/// pool [`growth_room`] for a step of `tokens` tokens.
pub(crate) fn leaves_room(free: usize, tokens: usize) -> bool {
    free >= growth_room(tokens)
}

/// VRAM a spilled step buffer leaves free beside itself at least when it moves back into VRAM
/// ([`goes_back`]).
pub(crate) const BACK_TO_VRAM_ROOM: usize = 256 << 20;

/// Whether a step compute buffer of `bytes` that spilled into host memory, for a step of
/// `tokens` tokens, goes back to VRAM on a device with `free` bytes free: built there, it would
/// leave [`BACK_TO_VRAM_ROOM`] beside itself and the room [`leaves_room`] asks of the step, so
/// the replacement is not refused and spilled again (a step past 4,096 tokens asks for more
/// than [`BACK_TO_VRAM_ROOM`]).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn goes_back(free: usize, bytes: usize, tokens: usize) -> bool {
    free.checked_sub(bytes)
        .is_some_and(|left| left >= BACK_TO_VRAM_ROOM && leaves_room(left, tokens))
}
