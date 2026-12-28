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
//! in on every step (32,769 minor faults). On a GPU that buffer is page-locked ([`PleBuf`]): the
//! copy of pageable rows into VRAM ran at 8 GB/s on an L40S (4.2 ms per 4,096-token step, the GPU
//! waiting), page-locked ones go at the link's speed (#1375).
//!
//! [`Executor::set_prompt_next_ids`]: crate::model::core::Executor::set_prompt_next_ids

#[cfg(test)]
mod tests;

/// A gather's values: a plain vector, or page-locked host memory a GPU copies from at its link's
/// speed. The values are the same either way.
pub(crate) enum PleBuf {
    Plain(Vec<f32>),
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    Locked(Locked, usize),
}

/// Page-locked memory of at least the given count of floats, all initialized; freed on drop.
pub(crate) struct Locked {
    ptr: *mut f32,
    cap: usize,
}

// SAFETY: plain host memory with one owner.
unsafe impl Send for Locked {}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn cudaMallocHost(p: *mut *mut std::ffi::c_void, size: usize) -> std::ffi::c_int;
    fn cudaFreeHost(p: *mut std::ffi::c_void) -> std::ffi::c_int;
}

impl Locked {
    /// `cap` zeroed floats of page-locked memory, `None` where CUDA gives none.
    #[cfg(feature = "cuda")]
    fn new(cap: usize) -> Option<Self> {
        let mut p = std::ptr::null_mut();
        // SAFETY: a fresh allocation of `cap` floats, zeroed before anything reads it.
        unsafe {
            if cudaMallocHost(&mut p, cap * size_of::<f32>()) != 0 || p.is_null() {
                return None;
            }
            std::ptr::write_bytes(p.cast::<f32>(), 0, cap);
        }
        Some(Self { ptr: p.cast(), cap })
    }

    #[cfg(not(feature = "cuda"))]
    fn new(_cap: usize) -> Option<Self> {
        None
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        // SAFETY: our own allocation; the copies out of it are synchronous.
        #[cfg(feature = "cuda")]
        unsafe {
            cudaFreeHost(self.ptr.cast());
        }
    }
}

impl std::ops::Deref for PleBuf {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            Self::Plain(v) => v,
            // SAFETY: `n <= cap` initialized floats, owned by `self`.
            Self::Locked(m, n) => unsafe { std::slice::from_raw_parts(m.ptr, *n) },
        }
    }
}

impl std::ops::DerefMut for PleBuf {
    fn deref_mut(&mut self) -> &mut [f32] {
        match self {
            Self::Plain(v) => v,
            // SAFETY: as `deref`, borrowed mutably.
            Self::Locked(m, n) => unsafe { std::slice::from_raw_parts_mut(m.ptr, *n) },
        }
    }
}

impl PleBuf {
    /// The gather's bytes, of a gather of FP8 codes ([`super::ple_codes`]).
    pub(crate) fn codes(&self) -> &[u8] {
        // SAFETY: initialized floats read as their bytes.
        unsafe { std::slice::from_raw_parts(self.as_ptr().cast(), std::mem::size_of_val(&**self)) }
    }
}

/// `v` as the bytes a gather of codes writes.
pub(super) fn as_codes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: any bytes are valid floats, and the borrow is exclusive.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Values gathered ahead of a fill, for the rows they were gathered for.
#[derive(Default)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct PleAhead {
    held: Option<(Vec<i32>, PleBuf)>,
    /// Fills that took held values.
    hits: u64,
    /// A big gather's buffer, kept for the next one ([`Self::buffer`]).
    spare: Vec<f32>,
    /// Big gathers go to page-locked memory (a GPU's stage reads them, [`Self::lock_pages`]).
    lock: bool,
    /// The page-locked one, kept for good once made: locking pages again for every prompt would
    /// cost more than its copies save.
    locked: Option<Locked>,
}

/// Gathers of at least this many values (the codes of a 256-token step at 16 rows of 128) keep their
/// buffer for the next one; a smaller one (decoding: the prompt is done) drops it.
pub(crate) const SPARE_MIN: usize = 1 << 17;

impl PleAhead {
    /// Holds `values`, the gather of `rows`, for the next fill (replacing any held ones).
    pub(crate) fn put(&mut self, rows: Vec<i32>, values: PleBuf) {
        self.held = Some((rows, values));
    }

    /// The held values if they are the gather of exactly `rows`. Whatever was held is
    /// dropped either way: a fill is the one place the values go.
    pub(crate) fn take(&mut self, rows: &[i32]) -> Option<PleBuf> {
        let (held, values) = self.held.take()?;
        if held != rows {
            self.give_back(values);
            return None;
        }
        self.hits += 1;
        Some(values)
    }

    /// A buffer of `n` values for a gather to overwrite all of: the kept one for a big
    /// gather (its stale values in place: no page faults and no zeroing up to its length), a
    /// new zeroed allocation otherwise (fresh pages, not written twice), and a kept one is
    /// dropped for a small gather.
    pub(crate) fn buffer(&mut self, n: usize) -> PleBuf {
        if self.lock && n >= SPARE_MIN {
            if self.locked.as_ref().is_none_or(|m| m.cap < n) {
                self.locked = None;
                self.locked = Locked::new(n);
            }
            if let Some(m) = self.locked.take() {
                return PleBuf::Locked(m, n);
            }
        }
        let mut v = if n >= SPARE_MIN {
            std::mem::take(&mut self.spare)
        } else {
            self.spare = Vec::new();
            Vec::new()
        };
        if v.capacity() < n {
            return PleBuf::Plain(vec![0.0; n]);
        }
        if v.len() < n {
            v.resize(n, 0.0);
        } else {
            v.truncate(n);
        }
        PleBuf::Plain(v)
    }

    /// Whether big gathers go to page-locked memory from now on.
    pub(crate) fn lock_pages(&mut self, on: bool) {
        self.lock = on;
    }

    /// Takes back a gather's buffer once its values are written, if it is a big one
    /// ([`Self::buffer`]).
    pub(crate) fn give_back(&mut self, v: PleBuf) {
        match v {
            PleBuf::Plain(v) if v.len() >= SPARE_MIN => self.spare = v,
            PleBuf::Plain(_) => {}
            PleBuf::Locked(m, _) => self.locked = Some(m),
        }
    }

    /// Fills that took held values so far.
    #[cfg(test)]
    pub(crate) fn hits(&self) -> u64 {
        self.hits
    }
}
