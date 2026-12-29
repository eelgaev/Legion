//! Prompt graphs' compute buffers allocated at load (#836).
//!
//! An integrated GPU's first long prompt after a start ran its first chunks at up to twice
//! the time of later ones: each new chunk shape takes over the oldest kept prompt graph's
//! compute allocator, and while the kept graphs were still the warm-up's small ones every
//! takeover grew the buffer. Each growth frees the buffer (`cudaFree`, which waits for the
//! device: ~1 s with a chunk in flight) and allocates a bigger one (~70-85 ms, more under
//! memory pressure). Later prompts found the buffers grown and never paid it.
//!
//! At load, each such stage measures its prompt step at the end of the context (the largest
//! one) and allocates that many bytes now for each graph it keeps, written once so their
//! memory is in place. A graph that would have started a new allocator takes one of these
//! instead ([`Executor::build_kept`](super::Executor)): the same allocator, planning its
//! first graph afresh as a new one does, in a bigger buffer. The plans (so the bits) are the
//! same; only the buffers' sizes differ, as with the headroom ([`super::headroom`]). The
//! memory is what a long prompt would have grown the kept graphs to anyway, held from load.
//! `legion serve --no-prompt-buffer-reserve` turns it off.
//!
//! A discrete GPU only with `legion serve --prompt-buffer-reserve` (#1375, [`forced`]): a
//! 32K prompt in steps of 8,192 has four step shapes for three kept graphs, so every such prompt
//! took over a smaller buffer once and grew it, 60 ms of idle GPU on an L40S. There the stage
//! keeps [`PROMPT_BUFFERS`] prompt graphs, each in a buffer reserved at load.
//!
//! With every step graph planned afresh (`--deterministic`), the kept prompt graphs share
//! these buffers (#836): a one-stage executor reserves [`PROMPT_BUFFERS`] (two) for its three
//! kept prompt graphs, and every prompt graph is allocated from one of them
//! ([`crate::ggml::Context::alloc_graph_shared`]), not from a buffer of its own. Two graphs in
//! one buffer overlap there, which is safe as a kept graph's inputs are filled before every
//! run anyway (ggml's planner already lays a graph's later nodes over its own inputs, see
//! [`crate::ggml::input_audit`]). The one rule is that nothing plans or grows a buffer the
//! running graph is in: a new graph goes into the other one than the most recent prompt
//! graph's, and the graph built while a chunk computes ([`super::prompt_ahead`]) into the
//! other one than the running graph's, so a buffer that must grow for it frees memory no
//! running graph reads. A graph planned afresh is laid out the same in any buffer, so the
//! kernels and sums are the ones a graph in a buffer of its own gets. One buffer fewer: at
//! 4,096-token steps at the end of a 262,144-token context, ~2.7 GiB more memory free on a
//! GB10. Not by default: there a new graph reuses the plan of the one whose allocator it takes
//! over when it fits (ggml's rule, [`crate::ggml::set_fresh_plans`]), and which plans a buffer
//! holds follows which graphs it served, so shared buffers could lay graphs out otherwise
//! (and ggml-cuda fuses some ops only where their memory does not overlap). Each kept graph
//! then keeps a buffer of its own, as before.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use crate::ggml::{BufferType, ComputeAllocator, DeviceKind, GgmlError, SharedAllocator};

#[cfg(test)]
mod tests;

static ON: AtomicBool = AtomicBool::new(true);

/// Whether discrete GPUs reserve the buffers too ([`forced`]).
static FORCED: AtomicBool = AtomicBool::new(false);

/// Whether the load allocates the kept prompt graphs' compute buffers (on by default;
/// `legion serve --no-prompt-buffer-reserve` turns it off).
pub fn set_enabled(on: bool) {
    ON.store(on, Relaxed);
    FORCED.store(on, Relaxed);
}

/// Whether a discrete GPU reserves buffers too (`legion serve --prompt-buffer-reserve`: the
/// switch set on, not left at its default).
pub(super) fn forced() -> bool {
    FORCED.load(Relaxed)
}

/// See [`set_enabled`].
pub fn enabled() -> bool {
    ON.load(Relaxed)
}

/// Memory a reserve leaves free on the device, at least: a buffer that would leave less is
/// not allocated (graphs then grow their buffers as before).
pub(super) const KEEP_FREE: usize = 2 << 30;

/// As [`KEEP_FREE`] on a discrete GPU ([`forced`]), for what Legion itself still allocates there:
/// what other programs need is `--keep-vram-free`, on top ([`fits_discrete`]).
pub(super) const KEEP_FREE_DISCRETE: usize = 512 << 20;

/// The compute buffers a one-stage executor's kept prompt graphs share at most (see the
/// module doc): one for the running graph and one for the graph built beside it.
pub const PROMPT_BUFFERS: usize = 2;

/// Whether an executor's kept prompt graphs share the reserved buffers: one stage (`one`)
/// whose step graphs are all planned afresh (`fresh`, [`crate::ggml::fresh_plans`]). Without
/// fresh plans each keeps its own (see the module doc).
pub fn sharing(one: bool, fresh: bool) -> bool {
    one && fresh
}

/// How many buffers a stage reserves: one per kept mixed graph (`kept`), at most
/// [`PROMPT_BUFFERS`] where the graphs share them (`sharing`, [`sharing`]), on an integrated
/// GPU (where new prompt graphs get headroom, [`super::headroom::roomy`]), none on a meta
/// backend (its kept graphs share one buffer), while the expert cache is `lent`, or when off.
pub(super) fn wanted(
    on: bool,
    kind: DeviceKind,
    meta: bool,
    lent: bool,
    kept: usize,
    sharing: bool,
) -> usize {
    if on && kind == DeviceKind::IntegratedGpu && !meta && !lent {
        if sharing {
            kept.min(PROMPT_BUFFERS)
        } else {
            kept
        }
    } else {
        0
    }
}

/// Whether a stage's reserved buffers (`reserved` of them) are shared by its kept prompt
/// graphs: where they may be (`sharing`, [`sharing`]) and two or more were reserved, else each
/// graph keeps its own as before (one buffer leaves no other for the graph built beside the
/// running one).
pub(super) fn shared(sharing: bool, reserved: usize) -> bool {
    sharing && reserved >= PROMPT_BUFFERS
}

/// The compute buffers `kept` prompt graphs take on a GPU sharing the host's memory: one each,
/// or with `sharing` (the reserve on, one stage on an integrated GPU, fresh plans) at most
/// [`PROMPT_BUFFERS`]. What the KV fit charges for them.
pub fn prompt_buffers(kept: usize, sharing: bool) -> usize {
    if sharing && kept >= PROMPT_BUFFERS {
        PROMPT_BUFFERS
    } else {
        kept
    }
}

/// The prompt graphs a load keeps once its buffers are reserved: the `kept` the KV fit chose,
/// or, where the fit charged shared buffers (`charged_shared`) but they were not formed
/// (`formed` false: too little memory for two, or none reserved), no more than the buffers it
/// charged ([`prompt_buffers`]), each then a graph's own. So the graphs never hold more
/// buffers than the fit left room for. The same once a stage leaves its shared buffers after
/// one failed to grow (`leave_lanes` in the executor).
pub fn kept_as_reserved(kept: usize, charged_shared: bool, formed: bool) -> usize {
    if charged_shared && !formed {
        prompt_buffers(kept, true)
    } else {
        kept
    }
}

/// The bytes of each of a stage's `n` reserved buffers: what the full step at the end of the
/// context took (`measured`), or the `room` the KV fit left for each kept graph where that is
/// more and all `n` fit in `free` device memory. The full step is not always the one that needs
/// most: with `--max-batch-tokens 8704` on Qwen3.8-Flash-Next it took 3,121 MiB, but steps of
/// 8,128 and 8,064 tokens at a 32K prompt's start took 3,421 and 3,394, and each of the three
/// buffers grew once on the way, 140 to 160 ms with the GPU idle (#1456).
pub(super) fn size(measured: usize, room: usize, n: usize, free: usize) -> usize {
    // Each is allocated with a little headroom on top (`ComputeAllocator::headroom`).
    let all = (room + room / 16).saturating_mul(n);
    if measured > 0 && room > measured && fits(free, all) {
        room
    } else {
        measured
    }
}

/// What a load reserved on a stage: `n` buffers made for `bytes` bytes, each `size` big.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Reserved {
    pub n: usize,
    bytes: usize,
    size: usize,
}

impl Reserved {
    /// Of the buffers just reserved for `bytes` bytes each.
    pub fn of(ready: &[ComputeAllocator], bytes: usize) -> Self {
        Self {
            n: ready.len(),
            bytes,
            size: ready.iter().map(|a| a.buffer_size()).max().unwrap_or(0),
        }
    }

    /// Whether `lane` is bigger than it was reserved.
    pub fn grew(&self, lane: &SharedAllocator) -> bool {
        lane.lock().unwrap_or_else(|e| e.into_inner()).buffer_size() > self.size
    }

    /// One more such buffer.
    pub fn buffer(&self, buft: BufferType) -> Result<ComputeAllocator, GgmlError> {
        ComputeAllocator::headroom(buft).touched(self.bytes)
    }

    /// One more, for prompt graphs to share.
    pub fn lane(&self, buft: BufferType) -> Result<SharedAllocator, GgmlError> {
        let a = self.buffer(buft)?.with_fresh_plans(true);
        Ok(std::sync::Arc::new(std::sync::Mutex::new(a)))
    }
}

/// Whether one more buffer of `bytes` fits in `free` device memory, leaving [`KEEP_FREE`].
pub(super) fn fits(free: usize, bytes: usize) -> bool {
    bytes > 0 && free.saturating_sub(KEEP_FREE) >= bytes
}

/// [`fits`] on a discrete GPU ([`forced`]): the buffer with its headroom (a sixteenth,
/// [`crate::ggml::ComputeAllocator::headroom`]) leaves [`KEEP_FREE_DISCRETE`] beside the
/// `keep_vram_free` bytes set aside for other programs (`--keep-vram-free`).
pub(super) fn fits_discrete(free: usize, bytes: usize, keep_vram_free: usize) -> bool {
    let floor = KEEP_FREE_DISCRETE.saturating_add(keep_vram_free);
    bytes > 0 && free.saturating_sub(floor) >= bytes.saturating_add(bytes / 16)
}

/// The prompt graphs a discrete GPU's stage keeps when only `reserved` of its
/// [`PROMPT_BUFFERS`] fit beside `keep_vram_free` bytes for other programs: that many, at least
/// one, as each further graph would grow a buffer of its own into those bytes at the first long
/// prompt. `None`: no change (all fit, or nothing is set aside).
pub(super) fn kept_beside(reserved: usize, keep_vram_free: usize) -> Option<usize> {
    (keep_vram_free > 0 && reserved < PROMPT_BUFFERS).then_some(reserved.max(1))
}
