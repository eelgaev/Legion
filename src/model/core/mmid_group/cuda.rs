//! The op's host side on CUDA: the ids read once, the plan, the launches of
//! `src/cuda/mmid_group.cu`'s kernels and ggml's cuBLAS call for the experts of 64+ pairs.

use std::collections::HashMap;
use std::os::raw::{c_int, c_void};
use std::sync::{Arc, Mutex};

use super::{Operands, TYPES, plan};
use crate::ggml::types;

/// `legion_mmid_group` of `src/cuda/mmid_group.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    w: *const u8,
    w_nb1: i64,
    w_nb2: i64,
    x: *const u8,
    x_nb1: i64,
    x_nb2: i64,
    n_x: i32,
    dst: *mut u8,
    dst_nb1: i64,
    dst_nb2: i64,
    k: i32,
    rows: i32,
    n_used: i32,
    n_tok: i32,
    qv: *mut u8,
    qm: *mut u8,
    qm_d: *mut u8,
    pairs: *const i32,
    items: *const i32,
    n_items: i32,
    sk_grid: i32,
    b16: *mut u8,
    c32: *mut f32,
    n_big: i32,
    big0: i32,
    a16: *mut u8,
    expert: i32,
}

#[repr(C)]
pub(in crate::model::core) struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

/// Kernels of the table: quantize, gather_f16, scatter, then per type of [`TYPES`] mmvq (4
/// warps), mmvq (2 warps), mmq, dequant and an unused slot.
const KERNELS: usize = 3 + 3 * 5;
const K_QUANTIZE: usize = 0;
const K_GATHER: usize = 1;
const K_SCATTER: usize = 2;

const CUBLAS_WORKSPACE: usize = 4 << 20;

/// Weight rows an `mmvq` CTA computes (`MV_RPB` of `src/cuda/mmid_group.cu`).
const MV_RPB: usize = 4;

unsafe extern "C" {
    static legion_mmid_group_kernels: [*const c_void; KERNELS];
    fn cudaLaunchKernel(
        func: *const c_void,
        grid: Dim3,
        block: Dim3,
        args: *mut *mut c_void,
        shared: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn cudaGetDevice(device: *mut c_int) -> c_int;
    fn cudaDeviceGetAttribute(value: *mut c_int, attr: c_int, device: c_int) -> c_int;
    fn cudaMallocHost(p: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaFreeHost(p: *mut c_void) -> c_int;
    fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn cudaStreamSynchronize(stream: *mut c_void) -> c_int;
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

pub(in crate::model::core) const MEMCPY_H2D: c_int = 1;
pub(in crate::model::core) const MEMCPY_D2H: c_int = 2;
const ATTR_SM_COUNT: c_int = 16;
const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const CUDA_R_32F: c_int = 0;
const CUDA_R_16F: c_int = 2;
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;
const CUBLAS_TF32_TENSOR_OP_MATH: c_int = 3;

/// One (device, stream)'s buffers, kept: device scratch, pinned host memory for the ids and the
/// plan, and a cuBLAS handle set up as ggml-cuda sets up its own (`cublas_handle()`).
pub(in crate::model::core) struct State {
    dev: *mut u8,
    dev_cap: usize,
    host: *mut u8,
    host_cap: usize,
    cublas: *mut c_void,
    nsm: usize,
}

// SAFETY: the pointers are CUDA allocations used under the state's mutex.
unsafe impl Send for State {}

type States = HashMap<(c_int, usize), Arc<Mutex<State>>>;
static STATES: Mutex<Option<States>> = Mutex::new(None);

pub(in crate::model::core) fn check(e: c_int, what: &str) -> Result<(), String> {
    if e == 0 {
        Ok(())
    } else {
        // SAFETY: clears the sticky error state of a failed runtime call.
        unsafe { cudaGetLastError() };
        Err(format!("mmid_group: {what}: error {e}"))
    }
}

pub(in crate::model::core) fn state(
    dev: c_int,
    stream: *mut c_void,
) -> Result<Arc<Mutex<State>>, String> {
    let mut map = STATES.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(s) = map.get(&(dev, stream as usize)) {
        return Ok(s.clone());
    }
    let mut nsm = 0;
    // SAFETY: a plain query of the current device.
    check(
        unsafe { cudaDeviceGetAttribute(&mut nsm, ATTR_SM_COUNT, dev) },
        "SM count",
    )?;
    let s = Arc::new(Mutex::new(State {
        dev: std::ptr::null_mut(),
        dev_cap: 0,
        host: std::ptr::null_mut(),
        host_cap: 0,
        cublas: std::ptr::null_mut(),
        nsm: nsm.max(1) as usize,
    }));
    map.insert((dev, stream as usize), s.clone());
    Ok(s)
}

/// The calling thread's current device.
pub(in crate::model::core) fn current_device() -> Result<c_int, String> {
    let mut dev = 0;
    // SAFETY: a plain query.
    check(unsafe { cudaGetDevice(&mut dev) }, "current device")?;
    Ok(dev)
}

/// Waits for `stream`.
pub(in crate::model::core) fn sync(stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a live stream.
    check(unsafe { cudaStreamSynchronize(stream) }, "sync")
}

/// Queues a copy on `stream`.
///
/// # Safety
/// Both ranges live and otherwise unused until the copy is done; `kind` names their sides.
pub(in crate::model::core) unsafe fn copy_async(
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
    kind: c_int,
    stream: *mut c_void,
) -> Result<(), String> {
    // SAFETY: the caller's.
    check(
        unsafe { cudaMemcpyAsync(dst, src, bytes, kind, stream) },
        "copy",
    )
}

/// Launches a kernel by its host stub.
///
/// # Safety
/// `args` are what the kernel takes, their pointers memory of the stream's device.
pub(in crate::model::core) unsafe fn launch_kernel(
    kernel: *const c_void,
    grid: Dim3,
    block: Dim3,
    args: &mut [*mut c_void],
    stream: *mut c_void,
) -> Result<(), String> {
    // SAFETY: the caller's.
    check(
        unsafe { cudaLaunchKernel(kernel, grid, block, args.as_mut_ptr(), 0, stream) },
        "launch",
    )
}

/// `c = a · b` as ggml's cuBLAS path runs a dequantized matmul: `(m, n, k)`, `a` F16 rows
/// `[m][k]`, `b` F16 `[n][k]`, `c` F32 `[n][m]`.
///
/// # Safety
/// Buffers of those sizes on the device of `handle`'s stream.
pub(in crate::model::core) unsafe fn gemm_f16(
    handle: *mut c_void,
    (m, n, k): (usize, usize, usize),
    a: *const u8,
    b: *const u8,
    c: *mut f32,
) -> Result<(), String> {
    let (alpha, beta) = (1.0f32, 0.0f32);
    // SAFETY: the caller's.
    let e = unsafe {
        cublasGemmEx(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            m as c_int,
            n as c_int,
            k as c_int,
            (&alpha as *const f32).cast(),
            a.cast(),
            CUDA_R_16F,
            k as c_int,
            b.cast(),
            CUDA_R_16F,
            k as c_int,
            (&beta as *const f32).cast(),
            c.cast(),
            CUDA_R_32F,
            m as c_int,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    };
    check(e, "cublasGemmEx")
}

impl State {
    /// Whether the pinned buffer holds `bytes` already ([`Self::host`] would not replace it).
    pub(in crate::model::core) fn holds(&self, bytes: usize) -> bool {
        bytes <= self.host_cap
    }

    /// At least `bytes` of device scratch. The stream is idle (the caller synced it).
    fn device(&mut self, bytes: usize) -> Result<*mut u8, String> {
        if bytes > self.dev_cap {
            let cap = bytes.next_multiple_of(4 << 20);
            // SAFETY: the old buffer is unused (the stream synced); a fresh allocation.
            unsafe {
                if !self.dev.is_null() {
                    check(
                        crate::model::core::scratch_mem::free(self.dev.cast()),
                        "free",
                    )?;
                    self.dev = std::ptr::null_mut();
                    self.dev_cap = 0;
                }
                // VRAM, or host memory when VRAM is short (#1194).
                let p = crate::model::core::scratch_mem::alloc(cap, "mmid_group")?;
                self.dev = p.cast();
            }
            self.dev_cap = cap;
        }
        Ok(self.dev)
    }

    /// At least `bytes` of pinned host memory. The stream is idle when this grows it: the ids'
    /// copy is the first thing an op enqueues, after the last op's sync.
    pub(in crate::model::core) fn host(&mut self, bytes: usize) -> Result<*mut u8, String> {
        if bytes > self.host_cap {
            let cap = bytes.next_multiple_of(1 << 20);
            // SAFETY: as `device`.
            unsafe {
                if !self.host.is_null() {
                    check(cudaFreeHost(self.host.cast()), "free host")?;
                    self.host = std::ptr::null_mut();
                    self.host_cap = 0;
                }
                let mut p = std::ptr::null_mut();
                check(cudaMallocHost(&mut p, cap), "pinned host buffer")?;
                self.host = p.cast();
            }
            self.host_cap = cap;
        }
        Ok(self.host)
    }

    /// ggml-cuda's cuBLAS handle setup: TF32 math mode, the stream, a 4 MiB workspace (a
    /// compute capability below 9.0), in that order.
    pub(in crate::model::core) fn cublas(
        &mut self,
        stream: *mut c_void,
    ) -> Result<*mut c_void, String> {
        if self.cublas.is_null() {
            // SAFETY: a new handle on the current device and its workspace.
            unsafe {
                let mut h = std::ptr::null_mut();
                check(cublasCreate_v2(&mut h), "cublasCreate")?;
                check(
                    cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH),
                    "cublasSetMathMode",
                )?;
                check(cublasSetStream_v2(h, stream), "cublasSetStream")?;
                let ws = crate::model::core::scratch_mem::alloc(
                    CUBLAS_WORKSPACE,
                    "mmid_group cuBLAS workspace",
                )?;
                check(
                    cublasSetWorkspace_v2(h, ws, CUBLAS_WORKSPACE),
                    "cublasSetWorkspace",
                )?;
                self.cublas = h;
            }
        }
        Ok(self.cublas)
    }
}

fn launch(
    kernel: usize,
    grid: Dim3,
    block: Dim3,
    args: &mut [*mut c_void],
    stream: *mut c_void,
) -> Result<(), String> {
    if grid.x == 0 || grid.y == 0 {
        return Ok(());
    }
    // SAFETY: a kernel of the table with the arguments it takes (`legion_mmid_group` by value,
    // and an int for `quantize`); its pointers are device memory of the stream's device.
    let e = unsafe {
        cudaLaunchKernel(
            legion_mmid_group_kernels[kernel],
            grid,
            block,
            args.as_mut_ptr(),
            0,
            stream,
        )
    };
    check(e, "launch")
}

/// Byte offsets of the device scratch: (qv, qm, qm_d, plan, b16, c32, a16, total).
fn layout(
    k: usize,
    rows: usize,
    r: usize,
    plan_ints: usize,
    n_big: usize,
    big: bool,
) -> [usize; 8] {
    let a = |x: usize| x.next_multiple_of(256);
    let qv = 0;
    let qm = a(qv + r * (k / 32) * 36);
    let qm_d = a(qm + r * k);
    let pl = a(qm_d + r * (k / 32) * 4);
    let b16 = a(pl + plan_ints * 4);
    let c32 = a(b16 + n_big * k * 2);
    let a16 = a(c32 + n_big * rows * 4);
    let total = a(a16 + if big { rows * k * 2 } else { 0 });
    [qv, qm, qm_d, pl, b16, c32, a16, total]
}

/// # Safety
/// `o` is a node made by [`super::mul_mat_id`] whose tensors are device memory of the current
/// device (the stream's).
pub(super) unsafe fn run(o: &Operands, stream: *mut c_void) -> Result<(), String> {
    let Some(ti) = TYPES.iter().position(|&t| t == o.ty) else {
        return Err("mmid_group: weight type".into());
    };
    if !o.ids_nb1.is_multiple_of(4) {
        return Err("mmid_group: ids rows not int aligned".into());
    }
    // `mmq` reads Q4_K / Q5_K blocks 16 bytes at a time (rows and experts are whole 16-byte
    // multiples, [`super::fits_shape`]).
    if !(o.w as usize).is_multiple_of(16) {
        return Err("mmid_group: expert stack not 16-byte aligned".into());
    }
    let mut dev = 0;
    // SAFETY: a plain query.
    check(unsafe { cudaGetDevice(&mut dev) }, "current device")?;
    let st = state(dev, stream)?;
    let mut st = st.lock().unwrap_or_else(|e| e.into_inner());

    // The ids, read once (ggml's loop reads them and syncs twice per matmul).
    let stride = o.ids_nb1 / 4;
    let ids_ints = (o.n_tok - 1) * stride + o.n_used;
    let host = st.host(ids_ints * 4)?;
    // SAFETY: the ids tensor's bytes into the pinned buffer, then the stream drained.
    unsafe {
        check(
            cudaMemcpyAsync(host.cast(), o.ids.cast(), ids_ints * 4, MEMCPY_D2H, stream),
            "ids copy",
        )?;
        check(cudaStreamSynchronize(stream), "ids sync")?;
    }
    // SAFETY: the copy above landed (synced).
    let ids = unsafe { std::slice::from_raw_parts(host as *const i32, ids_ints) };
    let Some(pl) = plan(o.ty, ids, stride, o.n_used, o.n_tok, o.n_expert) else {
        return Err("mmid_group: expert id out of range".into());
    };

    // The plan's ints: pairs, then the (expert, first, count) items of each kernel.
    let mut ints: Vec<i32> = pl.pairs.clone();
    let mut items_at = [0usize; 3];
    for (i, list) in [&pl.mv4, &pl.mv2, &pl.mmq].into_iter().enumerate() {
        items_at[i] = ints.len();
        ints.extend(list.iter().flatten());
    }
    let n_big = pl.pairs.len() - pl.big0;
    let r = o.n_x * o.n_tok;
    let [qv, qm, qm_d, plo, b16, c32, a16, total] =
        layout(o.k, o.rows, r, ints.len(), n_big, !pl.big.is_empty());
    let base = st.device(total)?;
    let host = st.host(ints.len() * 4)?;
    // SAFETY: the plan into the pinned buffer (the stream is idle, so no earlier copy reads it),
    // then its copy to the device ordered before the kernels.
    unsafe {
        std::ptr::copy_nonoverlapping(ints.as_ptr(), host as *mut i32, ints.len());
        check(
            cudaMemcpyAsync(
                base.add(plo).cast(),
                host.cast(),
                ints.len() * 4,
                MEMCPY_H2D,
                stream,
            ),
            "plan copy",
        )?;
    }
    let dplan = |off: usize| -> *const i32 {
        // SAFETY: within the plan's region.
        unsafe { (base.add(plo) as *const i32).add(off) }
    };
    // SAFETY: offsets within the device scratch.
    let at = |off: usize| unsafe { base.add(off) };
    let mut p = Params {
        w: o.w,
        w_nb1: o.w_nb[1] as i64,
        w_nb2: o.w_nb[2] as i64,
        x: o.x,
        x_nb1: o.x_nb[1] as i64,
        x_nb2: o.x_nb[2] as i64,
        n_x: o.n_x as i32,
        dst: o.dst,
        dst_nb1: o.dst_nb[1] as i64,
        dst_nb2: o.dst_nb[2] as i64,
        k: o.k as i32,
        rows: o.rows as i32,
        n_used: o.n_used as i32,
        n_tok: o.n_tok as i32,
        qv: at(qv),
        qm: at(qm),
        qm_d: at(qm_d),
        pairs: dplan(0),
        items: dplan(0),
        n_items: 0,
        sk_grid: super::stream_k_grid(o.rows, st.nsm) as i32,
        b16: at(b16),
        c32: at(c32).cast(),
        n_big: n_big as i32,
        big0: pl.big0 as i32,
        a16: at(a16),
        expert: 0,
    };
    let pp = |p: &mut Params| (p as *mut Params).cast::<c_void>();
    let dim = |x: usize, y: usize| Dim3 {
        x: x as u32,
        y: y as u32,
        z: 1,
    };

    // Both quantizations of every activation row (ggml quantizes per expert slice; a row's
    // blocks do not depend on the slice).
    let mut ds4: c_int = c_int::from(o.ty != types::Q6_K);
    launch(
        K_QUANTIZE,
        dim(o.k / 128, r),
        dim(128, 1),
        &mut [pp(&mut p), (&mut ds4 as *mut c_int).cast()],
        stream,
    )?;
    let kbase = 3 + 5 * ti;
    for (i, list) in [&pl.mv4, &pl.mv2].into_iter().enumerate() {
        p.items = dplan(items_at[i]);
        p.n_items = list.len() as i32;
        let warps = if i == 0 { 4 } else { 2 };
        launch(
            kbase + i,
            dim(o.rows.div_ceil(MV_RPB), list.len()),
            dim(32, warps),
            &mut [pp(&mut p)],
            stream,
        )?;
    }
    p.items = dplan(items_at[2]);
    p.n_items = pl.mmq.len() as i32;
    launch(
        kbase + 2,
        dim(o.rows / 128, pl.mmq.len()),
        dim(128, 1),
        &mut [pp(&mut p)],
        stream,
    )?;

    if !pl.big.is_empty() {
        // ggml_cuda_mul_mat_cublas on a V100 (`ggml_cuda_mul_mat_cublas_impl<F16>`, prefer_f32_output):
        // the expert's weights and the pairs' rows as F16, cublasGemmEx with F32 output and
        // compute, CUBLAS_GEMM_DEFAULT_TENSOR_OP.
        launch(
            K_GATHER,
            dim(o.k.div_ceil(256), n_big),
            dim(256, 1),
            &mut [pp(&mut p)],
            stream,
        )?;
        let h = st.cublas(stream)?;
        let (alpha, beta) = (1.0f32, 0.0f32);
        for &[e, first, c] in &pl.big {
            p.expert = e;
            let threads = if o.ty == types::Q4_K { 32 } else { 64 };
            launch(
                kbase + 3,
                dim(o.rows * o.k / 256, 1),
                dim(threads, 1),
                &mut [pp(&mut p)],
                stream,
            )?;
            let off = first as usize - pl.big0;
            // SAFETY: device buffers of the scratch sized for these products; the handle's
            // stream is the op's.
            let e = unsafe {
                cublasGemmEx(
                    h,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    o.rows as c_int,
                    c,
                    o.k as c_int,
                    (&alpha as *const f32).cast(),
                    at(a16).cast(),
                    CUDA_R_16F,
                    o.k as c_int,
                    at(b16 + off * o.k * 2).cast(),
                    CUDA_R_16F,
                    o.k as c_int,
                    (&beta as *const f32).cast(),
                    at(c32 + off * o.rows * 4).cast(),
                    CUDA_R_32F,
                    o.rows as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            };
            check(e, "cublasGemmEx")?;
        }
        launch(
            K_SCATTER,
            dim(o.rows.div_ceil(256), n_big),
            dim(256, 1),
            &mut [pp(&mut p)],
            stream,
        )?;
    }
    Ok(())
}
