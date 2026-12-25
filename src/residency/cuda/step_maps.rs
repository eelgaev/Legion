//! The mapped step buffers alive now, and the copies that touch one (#648): cut and routed by
//! [`crate::residency::step_copy`]. [`super::copy_now`] and [`super::copy_async`] come here only
//! when an end of their copy lies in such a buffer; every other copy is one `cudaMemcpy`.
//!
//! What one `cudaMemcpy` did with a buffer half in VRAM, half in host memory (2x V100 of an
//! AC922, driver 550, CUDA 12.4): right with a GPU current that the range is mapped for;
//! `invalid argument` with another one current, also for a copy within one GPU; a crash
//! (signal 11) between two GPUs without peer access.

use super::*;
use crate::residency::step_copy::{End, Mapped, pieces};
use std::sync::RwLock;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(test)]
mod tests;

static MAPS: RwLock<Vec<Mapped>> = RwLock::new(Vec::new());
/// `MAPS`' length: a copy with no such buffer alive takes no lock.
static ALIVE: AtomicUsize = AtomicUsize::new(0);

pub(super) fn add(m: Mapped) {
    let mut maps = MAPS.write().unwrap_or_else(|e| e.into_inner());
    maps.push(m);
    ALIVE.store(maps.len(), Ordering::Release);
}

pub(super) fn remove(base: usize) {
    let mut maps = MAPS.write().unwrap_or_else(|e| e.into_inner());
    maps.retain(|m| m.base != base);
    ALIVE.store(maps.len(), Ordering::Release);
}

/// The mapped step buffers `dst` and `src` lie in; `None` when neither does.
fn ends(dst: usize, src: usize) -> Option<[Option<Mapped>; 2]> {
    if ALIVE.load(Ordering::Acquire) == 0 {
        return None;
    }
    let maps = MAPS.read().unwrap_or_else(|e| e.into_inner());
    let of = |at: usize| maps.iter().find(|m| m.holds(at)).copied();
    let found = [of(dst), of(src)];
    found.iter().any(Option::is_some).then_some(found)
}

/// The GPU whose memory `at` is (`Some(None)`: host memory the driver knows); `None` for an
/// address the driver does not know.
fn gpu_of(at: usize) -> Option<Option<usize>> {
    let (mut kind, mut device): (c_uint, c_int) = (0, -1);
    // SAFETY: one out-parameter each of the driver's attribute query.
    unsafe {
        let p = at as CUdeviceptr;
        let kind_at = &mut kind as *mut c_uint as *mut c_void;
        if cuPointerGetAttribute(kind_at, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, p) != 0 {
            return None;
        }
        // CU_MEMORYTYPE_HOST
        if kind == 1 {
            return Some(None);
        }
        let device_at = &mut device as *mut c_int as *mut c_void;
        let e = cuPointerGetAttribute(device_at, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, p);
        (e == 0 && device >= 0).then_some(Some(device as usize))
    }
}

/// Pinned bytes a bounced piece goes through at a time.
const BOUNCE: usize = 16 << 20;

/// A pinned buffer of [`BOUNCE`] bytes every GPU can copy from and to, kept for the next copy
/// after this one (a few at most: one per stage thread copying at once).
struct Pinned(usize);

static IDLE: Mutex<Vec<usize>> = Mutex::new(Vec::new());

impl Pinned {
    fn take() -> Result<Self, String> {
        if let Some(p) = IDLE.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return Ok(Self(p));
        }
        let mut p = null_mut();
        // SAFETY: a plain allocation (cudaHostAllocPortable) writing its out-parameter.
        rt(
            unsafe { cudaHostAlloc(&mut p, BOUNCE, 1) },
            "cudaHostAlloc(step buffer copies)",
        )?;
        Ok(Self(p as usize))
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        IDLE.lock().unwrap_or_else(|e| e.into_inner()).push(self.0);
    }
}

/// One synchronous copy with `gpu` current.
unsafe fn copy_on(gpu: usize, dst: usize, src: usize, bytes: usize) -> Result<(), String> {
    // SAFETY: the caller's ranges; the legacy stream of `gpu`.
    unsafe {
        rt(cudaSetDevice(gpu as c_int), "cudaSetDevice")?;
        let (d, s) = (dst as *mut c_void, src as *const c_void);
        rt(cudaMemcpy(d, s, bytes, CUDA_MEMCPY_DEFAULT), "cudaMemcpy")?;
        rt(cudaStreamSynchronize(null_mut()), "cudaStreamSynchronize")
    }
}

/// How a copy that touches a mapped step buffer runs.
struct Plan {
    dst: End,
    src: End,
    pieces: Vec<crate::residency::step_copy::Piece>,
}

/// The plan of a copy, `None` when neither end is in a mapped step buffer. An end no range
/// holds any more, or a copy past a range's end, is an error.
fn plan(dst: usize, src: usize, bytes: usize) -> Result<Option<Plan>, String> {
    let Some([to, from]) = ends(dst, src) else {
        return Ok(None);
    };
    let end = |at: usize, map: Option<Mapped>| {
        let gpu = match map {
            Some(m) => Some(m.device),
            None => gpu_of(at).ok_or("a step buffer copy with an address no buffer holds")?,
        };
        Ok::<_, String>(End { at, gpu, map })
    };
    let (dst, src) = (end(dst, to)?, end(src, from)?);
    let pieces = pieces(dst, src, bytes).ok_or("a copy past the end of a step buffer")?;
    Ok(Some(Plan { dst, src, pieces }))
}

/// [`super::copy_now`] of a copy that touches a mapped step buffer; `Ok(false)`: it does not.
/// The current device is put back.
///
/// # Safety
/// As [`super::copy_now`].
pub(super) unsafe fn copy_now(dst: usize, src: usize, bytes: usize) -> Result<bool, String> {
    let Some(p) = plan(dst, src, bytes)? else {
        return Ok(false);
    };
    // A mapped range has no context of its own: a GPU that reaches it must be current.
    let owner = (p.src.gpu.or(p.dst.gpu)).ok_or("a step buffer copy without a GPU")?;
    let _back = OnDevice::new(owner);
    let mut via = None;
    for piece in &p.pieces {
        let (to, from) = (dst + piece.off, src + piece.off);
        let (true, Some(into)) = (piece.bounce, p.dst.gpu) else {
            // SAFETY: a part of the caller's ranges.
            unsafe { copy_on(owner, to, from, piece.bytes)? };
            continue;
        };
        if via.is_none() {
            via = Some(Pinned::take()?);
        }
        let pin = via.as_ref().map_or(0, |v| v.0);
        for at in (0..piece.bytes).step_by(BOUNCE) {
            let n = BOUNCE.min(piece.bytes - at);
            // SAFETY: a part of the caller's ranges, and the pinned buffer taken above.
            unsafe {
                copy_on(owner, pin, from + at, n)?;
                // `_back` puts nothing back when the caller already had `owner` current.
                let _owner = OnDevice::new(into);
                copy_on(into, to + at, pin, n)?;
            }
        }
    }
    Ok(true)
}

/// [`super::copy_async`] of a copy that touches a mapped step buffer: its pieces queued in
/// order; `Ok(false)`: it does not touch one. Only on one GPU: the async hand-off crosses GPUs
/// between ordinary buffers (its output buffer and the mailbox), so a piece that would have to
/// wait for pinned memory is an error here.
///
/// # Safety
/// As [`super::copy_async`], with the stream's device current.
pub(super) unsafe fn copy_async(
    dst: usize,
    src: usize,
    bytes: usize,
    stream: *mut c_void,
) -> Result<bool, String> {
    let Some(p) = plan(dst, src, bytes)? else {
        return Ok(false);
    };
    if p.pieces.iter().any(|p| p.bounce) {
        return Err("a queued copy between GPUs out of a step buffer in host memory".into());
    }
    for piece in &p.pieces {
        // SAFETY: a part of the caller's ranges, on its stream.
        unsafe {
            let (d, s) = (
                (dst + piece.off) as *mut c_void,
                (src + piece.off) as *const c_void,
            );
            let queued = rt(
                cudaMemcpyAsync(d, s, piece.bytes, CUDA_MEMCPY_DEFAULT, stream),
                "cudaMemcpyAsync",
            );
            if queued.is_err() {
                // The caller takes an error for nothing queued: the pieces before this one end
                // first.
                cudaStreamSynchronize(stream);
                queued?;
            }
        }
    }
    Ok(true)
}
