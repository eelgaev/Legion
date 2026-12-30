//! An image's scratch memory (#1487): VRAM, or pinned host memory for what does not fit
//! ([`Place`]). The kernels take the same addresses either way (host memory from
//! `cudaMallocHost` has one address on the host and every GPU), so the rows are the same bits.

use std::ops::Range;
use std::os::raw::{c_int, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{
    D2H, H2D, Pinned, cudaDeviceGetAttribute, cudaFreeAsync, cudaGetLastError, cudaMallocAsync,
    cudaMemGetInfo, cudaMemcpyAsync, cudaMemsetAsync, cudaStreamSynchronize, ok,
};
use crate::vision::VisionError;
use crate::vision::place::Place;

/// `cudaErrorMemoryAllocation`.
const OUT_OF_MEMORY: c_int = 2;
/// `cudaDevAttrIntegrated`.
const INTEGRATED: c_int = 18;

/// Where an encoder's scratch comes from: its stream's VRAM, and the pinned host memory it keeps
/// once an image needed it.
pub(super) struct Rooms {
    device: c_int,
    stream: *mut c_void,
    /// A GPU sharing the host's memory: its free bytes do not count what the OS can give back.
    pub(super) integrated: bool,
    host: Pinned,
    /// VRAM the language model's step buffers may still take ([`Place::first`]'s `steps`).
    pub(super) steps: Arc<AtomicUsize>,
    /// VRAM a whole tower leaves beside that ([`crate::vision::hold::Reach::first`]'s `beside`).
    pub(super) beside: Arc<AtomicUsize>,
    /// Tests: the first place to try.
    #[cfg(test)]
    pub(super) force: Option<Place>,
    /// Tests: the way to weights kept in host memory.
    #[cfg(test)]
    pub(super) force_reach: Option<crate::vision::hold::Reach>,
}

/// One image's scratch, by byte offset.
pub(super) struct Room {
    base: *mut c_void,
    /// The attention's scores and probabilities, and their offsets when they are apart.
    scores: *mut c_void,
    apart: Range<usize>,
    /// The VRAM to free (null: none).
    vram: *mut c_void,
    /// Whether everything but the scores is in host memory.
    on_host: bool,
    stream: *mut c_void,
}

impl Rooms {
    pub(super) fn new(device: c_int, stream: *mut c_void) -> Result<Self, VisionError> {
        let mut integrated = 0;
        // SAFETY: a plain device query.
        unsafe {
            ok(
                cudaDeviceGetAttribute(&mut integrated, INTEGRATED, device),
                "cudaDeviceGetAttribute",
            )?
        };
        Ok(Self {
            device,
            stream,
            integrated: integrated != 0,
            host: Pinned(std::ptr::null_mut(), 0),
            steps: Arc::default(),
            beside: Arc::default(),
            #[cfg(test)]
            force: None,
            #[cfg(test)]
            force_reach: None,
        })
    }

    /// [`Self::free`] where it says what may be taken (not on a GPU sharing the host's memory).
    pub(super) fn known_free(&self) -> Option<usize> {
        self.free().filter(|_| !self.integrated)
    }

    /// Whether a scratch of `total` bytes goes to VRAM whole now, `scores` of them the attention's
    /// scores and probabilities ([`Place::first`]).
    pub(super) fn fits(&self, total: usize, scores: usize) -> bool {
        #[cfg(test)]
        if let Some(p) = self.force {
            return p == Place::Vram;
        }
        Place::first(total, scores, self.known_free(), self.steps_now()) == Place::Vram
    }

    /// VRAM the language model's step buffers may still take, now.
    pub(super) fn steps_now(&self) -> usize {
        self.steps.load(Ordering::Relaxed)
    }

    pub(super) fn beside_now(&self) -> usize {
        self.beside.load(Ordering::Relaxed)
    }

    /// Free VRAM on the current device, as the driver reports it.
    fn free(&self) -> Option<usize> {
        let (mut free, mut total) = (0, 0);
        // SAFETY: two out-parameters.
        (unsafe { cudaMemGetInfo(&mut free, &mut total) } == 0).then_some(free)
    }

    /// The scratch of an image: `total` bytes, the attention's scores and probabilities at
    /// `scores`. `largest`: the largest image's, which the host memory is made for at once
    /// (growing it later would wait for the whole device). The encoder's device is current and
    /// its stream idle; [`Room::release`] frees it.
    pub(super) fn take(
        &mut self,
        total: usize,
        scores: Range<usize>,
        largest: usize,
    ) -> Result<Room, VisionError> {
        let free = self.free();
        let known = free.filter(|_| !self.integrated);
        let steps = self.steps.load(Ordering::Relaxed);
        let mut place = Place::first(total, scores.len(), known, steps);
        #[cfg(test)]
        if let Some(p) = self.force {
            place = p;
        }
        let mut vram = std::ptr::null_mut();
        loop {
            let bytes = place.vram_bytes(total, scores.len());
            if bytes == 0 {
                break;
            }
            // SAFETY: the encoder's device and stream; freed on the stream by `release`.
            let e = unsafe { cudaMallocAsync(&mut vram, bytes, self.stream) };
            if e == 0 {
                break;
            }
            // The failed call's error stays until read.
            // SAFETY: a plain runtime call.
            unsafe { cudaGetLastError() };
            vram = std::ptr::null_mut();
            match place.next() {
                // Other work took memory since the first look: the margin again.
                Some(next) if e == OUT_OF_MEMORY => {
                    let known = self.free().filter(|_| !self.integrated);
                    let steps = self.steps.load(Ordering::Relaxed);
                    place = match Place::first(total, scores.len(), known, steps) {
                        Place::Host => Place::Host,
                        _ => next,
                    };
                }
                _ => ok(e, &format!("cudaMallocAsync of {bytes} bytes"))?,
            }
        }
        if place == Place::Vram {
            return Ok(Room {
                base: vram,
                scores: vram,
                apart: 0..0,
                vram,
                on_host: false,
                stream: self.stream,
            });
        }
        let free_mib = free.map(|f| f >> 20);
        let pinned = total.max(largest);
        let base = match self.host.reserve(pinned) {
            Ok(p) => p,
            Err(e) => {
                if !vram.is_null() {
                    // SAFETY: allocated above, used by nothing. The driver has the memory back
                    // once the stream is drained.
                    unsafe {
                        cudaFreeAsync(vram, self.stream);
                        cudaStreamSynchronize(self.stream);
                    }
                }
                // The client's text says no more than that there was no memory.
                tracing::error!(
                    device = self.device,
                    scratch = total,
                    free,
                    pinned,
                    "vision: no memory for the image's scratch: {e}"
                );
                return Err(VisionError::Compute(
                    "no memory for the image's scratch".into(),
                ));
            }
        };
        tracing::warn!(
            device = self.device,
            scratch_mib = total >> 20,
            free_mib,
            steps_mib = steps >> 20,
            vram_mib = place.vram_bytes(total, scores.len()) >> 20,
            "vision: VRAM is short, the image's scratch is in pinned host memory (slower, the \
             same result)"
        );
        Ok(Room {
            base,
            scores: vram,
            apart: if vram.is_null() { 0..0 } else { scores },
            vram,
            on_host: true,
            stream: self.stream,
        })
    }
}

impl Room {
    /// The address of offset `o`.
    pub(super) fn at(&self, o: usize) -> *mut c_void {
        let (base, o) = if self.apart.contains(&o) {
            (self.scores, o - self.apart.start)
        } else {
            (self.base, o)
        };
        // SAFETY: offsets within the allocation.
        unsafe { base.cast::<u8>().add(o).cast() }
    }

    /// Copies `n` bytes of pinned host memory at `src` to offset `o`, before the first kernel.
    ///
    /// # Safety
    /// `src` holds `n` bytes until the stream is drained, the scratch `n` from `o`.
    pub(super) unsafe fn put(
        &self,
        o: usize,
        src: *const c_void,
        n: usize,
    ) -> Result<(), VisionError> {
        if self.on_host {
            // SAFETY: the caller's; no kernel of this encode is queued yet.
            unsafe { std::ptr::copy_nonoverlapping(src.cast::<u8>(), self.at(o).cast(), n) };
            return Ok(());
        }
        // SAFETY: the caller's.
        let e = unsafe { cudaMemcpyAsync(self.at(o), src, n, H2D, self.stream) };
        ok(e, "cudaMemcpyAsync")
    }

    /// Zeroes `n` bytes at offset `o`, before the first kernel.
    ///
    /// # Safety
    /// The scratch holds `n` bytes from `o`.
    pub(super) unsafe fn zero(&self, o: usize, n: usize) -> Result<(), VisionError> {
        if self.on_host {
            // SAFETY: the caller's; no kernel of this encode is queued yet.
            unsafe { std::ptr::write_bytes(self.at(o).cast::<u8>(), 0, n) };
            return Ok(());
        }
        // SAFETY: the caller's.
        let e = unsafe { cudaMemsetAsync(self.at(o), 0, n, self.stream) };
        ok(e, "cudaMemsetAsync")
    }

    /// Copies `n` bytes at offset `o` to the pinned host memory at `dst`, after the kernels
    /// queued so far; there once the stream is drained.
    ///
    /// # Safety
    /// `dst` takes `n` bytes until the stream is drained, the scratch holds `n` from `o`.
    pub(super) unsafe fn fetch(
        &self,
        dst: *mut c_void,
        o: usize,
        n: usize,
    ) -> Result<(), VisionError> {
        // SAFETY: the caller's; host memory is read once the stream's kernels are done.
        unsafe {
            if self.on_host {
                ok(cudaStreamSynchronize(self.stream), "cudaStreamSynchronize")?;
                std::ptr::copy_nonoverlapping(self.at(o).cast::<u8>(), dst.cast(), n);
                return Ok(());
            }
            ok(
                cudaMemcpyAsync(dst, self.at(o), n, D2H, self.stream),
                "cudaMemcpyAsync",
            )
        }
    }

    /// Frees the VRAM in stream order and drains the stream, whose status it returns: the
    /// pinned buffers are free to use again, and the driver gives the VRAM back (the default
    /// pool keeps none past a synchronize).
    pub(super) fn release(self) -> c_int {
        // SAFETY: the allocation of `Rooms::take`, on its stream, after its last use.
        unsafe {
            if !self.vram.is_null() {
                cudaFreeAsync(self.vram, self.stream);
            }
            cudaStreamSynchronize(self.stream)
        }
    }
}
