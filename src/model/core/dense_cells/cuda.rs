//! [`super::OP`] on CUDA: ggml-cuda's `cublasGemmEx` call once per grid cell, on a cuBLAS handle
//! per (device, stream) set up as ggml-cuda's `cublas_handle()` sets up its own.

use std::collections::HashMap;
use std::os::raw::{c_int, c_void};
use std::sync::Mutex;

use crate::ggml::{external_params, ffi};

unsafe extern "C" {
    fn cudaGetDevice(device: *mut c_int) -> c_int;
    fn cudaDeviceGetAttribute(value: *mut c_int, attr: c_int, device: c_int) -> c_int;
    fn cudaMalloc(p: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaGetLastError() -> c_int;
    fn cublasCreate_v2(handle: *mut *mut c_void) -> c_int;
    fn cublasSetMathMode(handle: *mut c_void, mode: c_int) -> c_int;
    fn cublasSetStream_v2(handle: *mut c_void, stream: *mut c_void) -> c_int;
    fn cublasSetWorkspace_v2(handle: *mut c_void, ws: *mut c_void, bytes: usize) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn cublasGemmEx(
        handle: *mut c_void,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        a_type: c_int,
        lda: c_int,
        b: *const c_void,
        b_type: c_int,
        ldb: c_int,
        beta: *const c_void,
        c: *mut c_void,
        c_type: c_int,
        ldc: c_int,
        compute: c_int,
        algo: c_int,
    ) -> c_int;
}

const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const CUDA_R_32F: c_int = 0;
const CUDA_R_16BF: c_int = 14;
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;
const CUBLAS_TF32_TENSOR_OP_MATH: c_int = 3;
/// `cudaDevAttrComputeCapabilityMajor`.
const DEV_ATTR_CC_MAJOR: c_int = 75;

/// cuBLAS handles per (device, stream), kept for the process (as ggml-cuda keeps its own).
static HANDLES: Mutex<Option<HashMap<(c_int, usize), usize>>> = Mutex::new(None);

fn check(e: c_int, what: &str) -> Result<(), String> {
    if e == 0 {
        Ok(())
    } else {
        // SAFETY: clears the sticky error state of a failed runtime call.
        unsafe { cudaGetLastError() };
        Err(format!("dense_cells: {what}: error {e}"))
    }
}

/// The current device's handle on `stream`, made on first use as ggml-cuda makes its own:
/// TF32 math mode, the stream, a workspace of 32 MiB from compute capability 9.0 (4 MiB
/// below), in that order. The workspace size is part of what cuBLAS picks its kernel from.
fn handle(stream: *mut c_void) -> Result<*mut c_void, String> {
    let mut dev = 0;
    // SAFETY: a plain query of the current device.
    check(unsafe { cudaGetDevice(&mut dev) }, "device")?;
    let mut map = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(&h) = map.get(&(dev, stream as usize)) {
        return Ok(h as *mut c_void);
    }
    let mut major = 0;
    // SAFETY: as above.
    check(
        unsafe { cudaDeviceGetAttribute(&mut major, DEV_ATTR_CC_MAJOR, dev) },
        "compute capability",
    )?;
    let ws_bytes: usize = if major >= 9 { 32 << 20 } else { 4 << 20 };
    // SAFETY: a new handle on the current device and its workspace, kept for the process.
    unsafe {
        let mut h = std::ptr::null_mut();
        check(cublasCreate_v2(&mut h), "cublasCreate")?;
        check(
            cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH),
            "cublasSetMathMode",
        )?;
        check(cublasSetStream_v2(h, stream), "cublasSetStream")?;
        let mut ws = std::ptr::null_mut();
        check(cudaMalloc(&mut ws, ws_bytes), "cuBLAS workspace")?;
        check(cublasSetWorkspace_v2(h, ws, ws_bytes), "cublasSetWorkspace")?;
        map.insert((dev, stream as usize), h as usize);
        Ok(h)
    }
}

/// Enqueues [`super::mul_mat`]'s node on `stream`: per cell `(t, c)` of the step's tokens,
/// `dst[:, t..t + c] = w^T @ xb[:, t..t + c]` as ggml-cuda's call over `c` tokens.
///
/// # Safety
/// `dst` is a node made by [`super::mul_mat`] whose tensors are device memory of the current
/// device.
pub(super) unsafe fn launch(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: the caller's: src[0] the BF16 activations, src[1] the BF16 weight.
    let (x, w) = unsafe { (&*dst.src[0], &*dst.src[1]) };
    let (k, m, n) = (w.ne[0], w.ne[1], x.ne[1]);
    let cell = external_params(dst)[0].max(1) as usize;
    let (lda, ldb) = (w.nb[1] / 2, x.nb[1] / 2);
    let h = handle(stream)?;
    let (alpha, beta) = (1f32, 0f32);
    for (t, c) in super::cuts(n as usize, cell) {
        // SAFETY: the cell's columns lie within `x` and `dst` (`t + c <= n`); the handle is
        // on `stream`.
        let e = unsafe {
            cublasGemmEx(
                h,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                m as c_int,
                c as c_int,
                k as c_int,
                (&alpha as *const f32).cast(),
                w.data,
                CUDA_R_16BF,
                lda as c_int,
                (x.data as *const u8).add(t * x.nb[1]).cast(),
                CUDA_R_16BF,
                ldb as c_int,
                (&beta as *const f32).cast(),
                (dst.data as *mut u8).add(t * dst.nb[1]).cast(),
                CUDA_R_32F,
                (dst.nb[1] / 4) as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        check(e, "cublasGemmEx")?;
    }
    Ok(())
}
