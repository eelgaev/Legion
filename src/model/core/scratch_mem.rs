//! Legion's own step scratch buffers (#1194): the quantized inputs, tile counters and partial
//! sums its kernels keep per device and stream, allocated on first use and kept (captured graphs
//! replay their addresses). They show up on the first steps of a new kind (4 or 16 users, a
//! verify batch), after the expert cache has taken the VRAM the load left. A `cudaMalloc` that
//! found no VRAM there failed the step (and the requests in it) on two V100s with a smaller
//! `--expert-cache-reserve-mib`. Such a buffer now goes to pinned host memory mapped for the
//! GPU instead (unified memory on an AC922, zero-copy over the link elsewhere): slower for the
//! kernels that use it, the same bytes, so the same outputs.

#[cfg(feature = "cuda")]
use std::os::raw::{c_int, c_uint, c_void};
use std::sync::Mutex;

#[cfg(test)]
mod tests;

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn cudaMalloc(p: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaHostAlloc(p: *mut *mut c_void, bytes: usize, flags: c_uint) -> c_int;
    fn cudaFree(p: *mut c_void) -> c_int;
    fn cudaFreeHost(p: *mut c_void) -> c_int;
    fn cudaGetLastError() -> c_int;
}

/// The buffers [`alloc`] put in host memory (their addresses), for [`free`].
static IN_HOST: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Notes that the buffer at `p` is in pinned host memory ([`alloc`]).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn remember_host(p: usize) {
    IN_HOST.lock().unwrap_or_else(|e| e.into_inner()).push(p);
}

/// Whether the buffer at `p` was in pinned host memory ([`remember_host`]), forgetting it: which
/// of `cudaFreeHost` and `cudaFree` [`free`] calls.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn take_host(p: usize) -> bool {
    let mut list = IN_HOST.lock().unwrap_or_else(|e| e.into_inner());
    match list.iter().position(|&q| q == p) {
        Some(i) => {
            list.swap_remove(i);
            true
        }
        None => false,
    }
}

/// Where a scratch buffer of `bytes` goes after `cudaMalloc` returned `status`: VRAM
/// (`Some(false)`), pinned host memory (`Some(true)`, only when the GPU was out of memory), or
/// nowhere (`None`, another error).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn placement(status: i32) -> Option<bool> {
    match status {
        0 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

/// `bytes` of scratch for the current device: VRAM, or pinned host memory mapped for every GPU
/// when VRAM is short ([`placement`]). `what` names the buffer in the error and the warning.
///
/// # Safety
/// A plain allocation on the current device (a relaxed graph capture allows it); the caller
/// frees it with [`free`] only.
#[cfg(feature = "cuda")]
pub(crate) unsafe fn alloc(bytes: usize, what: &str) -> Result<*mut c_void, String> {
    // cudaHostAllocPortable | cudaHostAllocMapped: every GPU reaches it at the same address.
    const PORTABLE_MAPPED: c_uint = 1 | 2;
    let mut p = std::ptr::null_mut();
    // SAFETY: plain runtime calls writing their out-parameter.
    unsafe {
        let status = cudaMalloc(&mut p, bytes);
        match placement(status) {
            Some(false) => return Ok(p),
            None => {
                cudaGetLastError();
                return Err(format!(
                    "{what}: cudaMalloc of {bytes} bytes: CUDA error {status}"
                ));
            }
            Some(true) => {}
        }
        // The failed call's error stays sticky until read.
        cudaGetLastError();
        let status = cudaHostAlloc(&mut p, bytes, PORTABLE_MAPPED);
        if status != 0 {
            cudaGetLastError();
            return Err(format!(
                "{what}: no VRAM for {bytes} bytes and cudaHostAlloc failed: CUDA error {status}"
            ));
        }
    }
    tracing::warn!(
        what = %what,
        kib = bytes.div_ceil(1024),
        "step scratch: VRAM is short, the buffer is in pinned host memory"
    );
    remember_host(p as usize);
    Ok(p)
}

/// Frees a buffer from [`alloc`]; the CUDA status.
///
/// # Safety
/// `p` came from [`alloc`] and nothing queued still uses it.
#[cfg(feature = "cuda")]
pub(crate) unsafe fn free(p: *mut c_void) -> c_int {
    let host = take_host(p as usize);
    // SAFETY: the caller's.
    unsafe { if host { cudaFreeHost(p) } else { cudaFree(p) } }
}
