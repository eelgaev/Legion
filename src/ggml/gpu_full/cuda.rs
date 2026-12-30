//! The wrapper of ggml-cuda's memory pool growing (see the parent module): GNU ld `--wrap` sends
//! its `cuMemCreate` here and `__real_cuMemCreate` to the driver's.

use std::ffi::{c_int, c_ulonglong, c_void};

unsafe extern "C" {
    fn __real_cuMemCreate(
        handle: *mut c_ulonglong,
        size: usize,
        prop: *const c_void,
        flags: c_ulonglong,
    ) -> c_int;
}

/// `CUDA_ERROR_OUT_OF_MEMORY`.
const OUT_OF_MEMORY: c_int = 2;

/// ggml-cuda's memory pool growing: on a full GPU by pinned host memory
/// ([`crate::residency::cuda::pool_host_part`]).
///
/// # Safety
/// As `cuMemCreate`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __wrap_cuMemCreate(
    handle: *mut c_ulonglong,
    size: usize,
    prop: *const c_void,
    flags: c_ulonglong,
) -> c_int {
    // SAFETY: the caller's arguments, passed on.
    unsafe {
        let r = __real_cuMemCreate(handle, size, prop, flags);
        if r == OUT_OF_MEMORY && crate::residency::cuda::pool_host_part(handle, size, prop) {
            super::POOL_FULL.store(true, std::sync::atomic::Ordering::Relaxed);
            return 0;
        }
        r
    }
}
