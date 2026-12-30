//! The CUDA runtime loads a kernel's code at its first launch, in GPU memory it takes 4 MiB at a
//! time: on a full GPU that launch fails, and ggml ends the process (#1523: the first step with
//! a row count no step had before, on a server started a minute ago). A `--tp` load therefore
//! loads ggml's kernels the model's steps choose between ([`super::names::wanted`]) with the
//! model: for Gemma 4 31B 351 of the binary's 11,300, 16 MiB per GPU (all of them: 232 MiB).
//! Legion's own kernels, whose use does not show in their names, still load at first use.
//!
//! GNU ld `--wrap` (`build/cuda_wrap.rs`) sends the kernels' registration, which runs before
//! `main`, through here for the list.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::Mutex;

unsafe extern "C" {
    fn __real___cudaRegisterFunction(
        fat: *mut *mut c_void,
        host: *const c_char,
        device: *mut c_char,
        name: *const c_char,
        limit: c_int,
        tid: *mut c_void,
        bid: *mut c_void,
        c_dim: *mut c_void,
        g_dim: *mut c_void,
        w_size: *mut c_int,
    );
    fn cudaFuncGetAttributes(attr: *mut c_void, func: *const c_void) -> c_int;
    fn cudaGetLastError() -> c_int;
}

/// Each kernel's host stub (what the runtime calls take) and mangled name, both static data of
/// the binary.
static KERNELS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// The registration nvcc's code calls for each kernel.
///
/// # Safety
/// As `__cudaRegisterFunction`: `name` is a string that lives as long as the process.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __wrap___cudaRegisterFunction(
    fat: *mut *mut c_void,
    host: *const c_char,
    device: *mut c_char,
    name: *const c_char,
    limit: c_int,
    tid: *mut c_void,
    bid: *mut c_void,
    c_dim: *mut c_void,
    g_dim: *mut c_void,
    w_size: *mut c_int,
) {
    (KERNELS.lock().unwrap_or_else(|e| e.into_inner())).push((host as usize, name as usize));
    // SAFETY: the caller's arguments, passed on.
    unsafe {
        __real___cudaRegisterFunction(
            fat, host, device, name, limit, tid, bid, c_dim, g_dim, w_size,
        )
    }
}

/// Loads the code of the kernels whose mangled names `wanted` takes on CUDA devices `gpus`.
pub(crate) fn load(gpus: &[usize], wanted: impl Fn(&str) -> bool) {
    let all = KERNELS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let hosts: Vec<usize> = (all.iter())
        .filter(|(_, name)| {
            // SAFETY: a registered kernel's name (above).
            let name = unsafe { CStr::from_ptr(*name as *const c_char) };
            name.to_str().is_ok_and(&wanted)
        })
        .map(|(host, _)| *host)
        .collect();
    for &gpu in gpus {
        // Makes the GPU current on this thread too.
        let free = || crate::residency::cuda::raw_free(gpu).unwrap_or(0);
        let before = free();
        let failed = (hosts.iter())
            .filter(|&&host| {
                // Larger than `cudaFuncAttributes`, and aligned as it.
                let mut attr = [0u64; 64];
                // SAFETY: a registered kernel's stub, and room for what is asked of it.
                unsafe { cudaFuncGetAttributes(attr.as_mut_ptr().cast(), host as *const _) != 0 }
            })
            .count();
        if failed > 0 {
            // SAFETY: clears the errors just counted: the first launch of those tries again.
            unsafe { cudaGetLastError() };
        }
        tracing::info!(
            gpu,
            kernels = hosts.len(),
            failed,
            mib = before.saturating_sub(free()) >> 20,
            "ggml's kernels for this model loaded ahead: a full GPU cannot load them later"
        );
    }
}
