//! Q4_0 matmuls of 8-64 columns on Volta tensor cores (#1362): multi-user decode and MTP verify
//! steps of a Gemma 4 QAT GGUF (every matmul weight Q4_0) on a V100.
//!
//! ggml-cuda runs `mul_mat(w, x)` of a Q4_0 `w` on a V100 as MMVQ up to 8 columns and as MMQ
//! (dp4a on Q8_1 activations) above. Both read the weights at well under the V100's bandwidth
//! once a step carries several sequences, so a step of 16 rows costs far more than one row's.
//! Here two external ops ([`crate::ggml::ExternalOp`], kernels in `src/cuda/q40_wmma.cu`) run
//! it on the tensor cores instead: `q40_wmma_x` rounds `x` to F16 columns, `q40_wmma` streams the
//! weight once, dequantizes each Q4_0 block to F16 (`(q - 8) * d`, rounded once) and runs
//! m16n16k16 wmma steps, each 32-value block's products summed by the tensor cores from zero and
//! added to F32 sums in block order (Volta's HMMA truncates long accumulations). Different sums
//! than ggml's (F16 activations instead of Q8_1), so the outputs move: opt-in only. A column's
//! outputs do not depend on the other columns of the step.
//!
//! `legion q40-wmma-bench` times the op against ggml's `mul_mat` and reports how far its
//! outputs are from ggml's and from an F64 reference ([`bench`]). The CPU implementation is a
//! plain F32 reference on the same F16 roundings, for tests of the wiring.

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

pub mod bench;
#[cfg(test)]
mod tests;

static TO_F16: ExternalOp = ExternalOp {
    name: "q40_wmma_x",
    cpu: cpu_to_f16,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_to_f16),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static MM: ExternalOp = ExternalOp {
    name: "q40_wmma",
    cpu: cpu_mm,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_mm),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static JOIN: ExternalOp = ExternalOp {
    name: "q40_wmma_join",
    cpu: cpu_join,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_join),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Fewest columns the op takes.
pub const MIN_COLS: i64 = 1;

/// Most columns the op takes (four 16-column tiles).
pub const MAX_COLS: i64 = 64;

/// Weight rows a CTA (the kernel's `ROWS`): rows must be a multiple.
pub const ROW_TILE: i64 = 128;

/// Values a group of 4 Q4_0 blocks (the kernel's `GROUP`): `k` must be a multiple.
pub const K_GROUP: i64 = 128;

/// Fewest columns `legion serve --q40-wmma` runs on the op: up to 8 ggml runs MMVQ, which the
/// op does not beat (`legion q40-wmma-bench`).
pub const MIN_ON_COLS: i64 = 9;

static ON: AtomicBool = AtomicBool::new(false);

/// The K splits of graphs built from now on, 0 for the default choice ([`splits`]): for the
/// bench.
static FORCED_SPLITS: AtomicI64 = AtomicI64::new(0);

/// Most K splits.
pub const MAX_SPLITS: i64 = 8;

/// CTAs a matmul's grid should reach (two per SM on a V100's 80, four waves: each warp has
/// only two groups in flight, so short splits on many CTAs read faster).
const TARGET_CTAS: i64 = 640;

/// Forces the K splits (1 to [`MAX_SPLITS`]; `None` the default choice). False for another value.
#[doc(hidden)]
pub fn force_splits(s: Option<i64>) -> bool {
    match s {
        None => {
            FORCED_SPLITS.store(0, Ordering::Relaxed);
            true
        }
        Some(s) if (1..=MAX_SPLITS).contains(&s) => {
            FORCED_SPLITS.store(s, Ordering::Relaxed);
            true
        }
        Some(_) => false,
    }
}

/// The K splits for a `[k, rows]` weight: the forced ones, else enough that the grid reaches
/// [`TARGET_CTAS`] CTAs, each split keeping at least 4 groups. Depends on the
/// shape only, so a column's outputs do not depend on the step's other columns.
pub fn splits(k: i64, rows: i64) -> i64 {
    match FORCED_SPLITS.load(Ordering::Relaxed) {
        0 => {
            let ctas = (rows / ROW_TILE).max(1);
            let by_grid = (TARGET_CTAS + ctas - 1) / ctas;
            let by_k = (k / K_GROUP / 4).max(1);
            by_grid.min(by_k).clamp(1, MAX_SPLITS)
        }
        s => s.min(k / K_GROUP).max(1),
    }
}

/// Sets whether graphs built from now on run the matmuls the op takes on it (`legion serve
/// --q40-wmma`; off by default, ggml's kernels).
pub fn set_q40_wmma(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Whether graphs built now run `w @ x` on the op: switched on, a CUDA build, [`fits`], at
/// least [`MIN_ON_COLS`] columns, a weight in the memory of a compute capability 7.0 GPU (not
/// host memory, not split over a meta device).
pub fn takes(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    ON.load(Ordering::Relaxed)
        && cfg!(feature = "cuda")
        && fits(w, x)
        && x.ne()[1] >= MIN_ON_COLS
        && !w.is_host()
        && !w.is_meta()
        && w.cuda_device()
            .and_then(crate::hw::per_device::compute_capability)
            == Some(70)
}

/// The 16-column tiles of `n` columns: 1, 2 or 4 (the kernel table's templates).
pub fn col_tiles(n: i64) -> i64 {
    match n {
        ..=16 => 1,
        17..=32 => 2,
        _ => 4,
    }
}

/// Whether the op computes `w @ x`: `w` a Q4_0 matrix (`[k, rows]`, rows `nb[1]` bytes apart, a
/// multiple of 8), `k` a multiple of [`K_GROUP`], `rows` of [`ROW_TILE`], `x` a contiguous F32
/// `[k, n]` with `n` of [`MIN_COLS`] to [`MAX_COLS`].
pub fn fits(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    let [k, rows, w2, w3] = w.ne();
    let [xk, n, x2, x3] = x.ne();
    w.ty() == types::Q4_0
        && x.ty() == types::F32
        && x.is_contiguous()
        && w2 == 1
        && w3 == 1
        && x2 == 1
        && x3 == 1
        && xk == k
        && k > 0
        && k <= i32::MAX as i64
        && k % K_GROUP == 0
        && rows > 0
        && rows <= i32::MAX as i64
        && rows % ROW_TILE == 0
        && w.nb()[0] == crate::ggml::row_size(types::Q4_0, 32)
        && w.nb()[1] >= crate::ggml::row_size(types::Q4_0, k as usize)
        && w.nb()[1] % 8 == 0
        && (MIN_COLS..=MAX_COLS).contains(&n)
}

/// `w @ x` (F32 `[rows, n]`) for `w` and `x` that [`fits`] takes: `x` rounded to F16 columns
/// (zero up to the column tiles), then the tensor-core matmul.
pub fn mul_mat<'a>(ctx: &'a Context, w: Tensor<'a>, x: Tensor<'a>) -> Tensor<'a> {
    assert!(fits(w, x), "q40_wmma: w {:?}, x {:?}", w.ne(), x.ne());
    let [k, n, _, _] = x.ne();
    let rows = w.ne()[1];
    let xh = ctx.external(&TO_F16, types::F16, [k, 16 * col_tiles(n), 1, 1], &[x]);
    let s = splits(k, rows);
    let parts = ctx.external_with(&MM, types::F32, [rows, n, s, 1], &[w, xh], &[s as i32]);
    if s == 1 {
        return parts;
    }
    ctx.external(&JOIN, types::F32, [rows, n, 1, 1], &[parts])
}

/// `v` rounded to F16 and back.
fn f16(v: f32) -> f32 {
    // SAFETY: plain conversions.
    unsafe { ffi::ggml_fp16_to_fp32(ffi::ggml_fp32_to_fp16(v)) }
}

/// One Q4_0 row of `k` values as the kernel dequantizes it: `(q - 8) * d` rounded to F16.
pub(crate) fn dequant_row_f16(src: &[u8], k: usize) -> Vec<f32> {
    let mut out = vec![0f32; k];
    for (b, blk) in src.chunks_exact(18).take(k / 32).enumerate() {
        // SAFETY: a plain conversion.
        let d = unsafe { ffi::ggml_fp16_to_fp32(u16::from_le_bytes([blk[0], blk[1]])) };
        for j in 0..16 {
            let q = blk[2 + j];
            // (q - 8) * d is exact in F32 (4 by 11 bits); one rounding to F16, as `__hmul2`.
            out[b * 32 + j] = f16((f32::from(q & 15) - 8.0) * d);
            out[b * 32 + 16 + j] = f16((f32::from(q >> 4) - 8.0) * d);
        }
    }
    out
}

unsafe fn cpu_to_f16(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    // SAFETY: a node made by `mul_mat`: a contiguous host `x`, `dst` F16 `[k, 16 tiles]`.
    unsafe {
        if ith != 0 {
            return;
        }
        let x = &*dst.src[0];
        let (k, n) = (x.ne[0] as usize, x.ne[1] as usize);
        let cols = dst.ne[1] as usize;
        let xs = std::slice::from_raw_parts(x.data as *const f32, k * n);
        let out = std::slice::from_raw_parts_mut(dst.data as *mut u16, k * cols);
        for j in 0..cols {
            for i in 0..k {
                let v = if j < n { xs[j * k + i] } else { 0.0 };
                out[j * k + i] = ffi::ggml_fp32_to_fp16(v);
            }
        }
    }
}

unsafe fn cpu_mm(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat`, host tensors: the weight, the F16 columns of `x`.
    unsafe {
        let (w, xh) = (&*dst.src[0], &*dst.src[1]);
        let (k, rows) = (w.ne[0] as usize, w.ne[1] as usize);
        let n = dst.ne[1] as usize;
        // Every sum in split 0, the other splits zero (the join adds them).
        if ith == 0 {
            let all = (dst.ne[0] * dst.ne[1] * dst.ne[2]) as usize;
            std::slice::from_raw_parts_mut(dst.data as *mut f32, all)[rows * n..].fill(0.0);
        }
        let xs: Vec<f32> = std::slice::from_raw_parts(xh.data as *const u16, k * n)
            .iter()
            .map(|&h| ffi::ggml_fp16_to_fp32(h))
            .collect();
        let row_bytes = crate::ggml::row_size(w.type_, k);
        let out = dst.data as *mut f32;
        for r in (ith..rows).step_by(nth) {
            let src = std::slice::from_raw_parts((w.data as *const u8).add(r * w.nb[1]), row_bytes);
            let wr = dequant_row_f16(src, k);
            for j in 0..n {
                let s: f32 = wr
                    .chunks(32)
                    .zip(xs[j * k..(j + 1) * k].chunks(32))
                    .map(|(a, b)| a.iter().zip(b).map(|(p, q)| p * q).sum::<f32>())
                    .sum();
                *out.add(j * rows + r) = s;
            }
        }
    }
}

unsafe fn cpu_join(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat`: host partials `[rows, n, splits]`, contiguous.
    unsafe {
        let p = &*dst.src[0];
        let (rows, n, s) = (p.ne[0] as usize, p.ne[1] as usize, p.ne[2] as usize);
        let src = std::slice::from_raw_parts(p.data as *const f32, rows * n * s);
        let out = dst.data as *mut f32;
        for i in (ith..rows * n).step_by(nth) {
            let mut v = src[i];
            for y in 1..s {
                v += src[y * rows * n + i];
            }
            *out.add(i) = v;
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;

    /// `Params` of `src/cuda/q40_wmma.cu`.
    #[repr(C)]
    struct Params {
        w: *const c_void,
        w_ld: i64,
        rows: i32,
        k: i32,
        x: *const f32,
        x_ld: i64,
        xh: *mut c_void,
        dst: *mut f32,
        dst_ld: i64,
        n: i32,
        splits: i32,
        split_ld: i64,
    }

    /// `dim3`.
    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    unsafe extern "C" {
        /// The F16 conversion, the matmul with 1, 2, 4 column tiles, the splits' join.
        static legion_q40_wmma_kernels: [*const c_void; 5];
        fn cudaLaunchKernel(
            func: *const c_void,
            grid: Dim3,
            block: Dim3,
            args: *mut *mut c_void,
            shared: usize,
            stream: *mut c_void,
        ) -> i32;
        /// The matmuls' dynamic shared memory bytes, for 1, 2, 4 column tiles.
        static legion_q40_wmma_smem: [i32; 3];
        fn cudaFuncSetAttribute(func: *const c_void, attr: i32, value: i32) -> i32;
    }

    /// `cudaFuncAttributeMaxDynamicSharedMemorySize`.
    const MAX_DYNAMIC_SMEM: i32 = 8;

    fn launch(
        kernel: usize,
        grid: Dim3,
        block: Dim3,
        p: &mut Params,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let mut args = [(p as *mut Params).cast::<c_void>()];
        let mut shared = 0;
        if (1..=3).contains(&kernel) {
            // The matmul: more dynamic shared memory than the default 48 KiB with 4 tiles.
            // SAFETY: a kernel of the table and its own size.
            unsafe {
                shared = legion_q40_wmma_smem[kernel - 1];
                match cudaFuncSetAttribute(
                    legion_q40_wmma_kernels[kernel],
                    MAX_DYNAMIC_SMEM,
                    shared,
                ) {
                    0 => {}
                    e => return Err(format!("q40_wmma: shared memory attribute: CUDA error {e}")),
                }
            }
        }
        // SAFETY: a kernel of the table taking `Params` by value, from the launch's copy of
        // `p`; its pointers are device memory of the stream's device (the node's).
        match unsafe {
            cudaLaunchKernel(
                legion_q40_wmma_kernels[kernel],
                grid,
                block,
                args.as_mut_ptr(),
                shared as usize,
                stream,
            )
        } {
            0 => Ok(()),
            e => Err(format!("q40_wmma: CUDA error {e}")),
        }
    }

    pub(super) unsafe fn to_f16(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `mul_mat`: `x` contiguous in the stream's device memory.
        unsafe {
            let x = &*dst.src[0];
            let (k, n) = (x.ne[0], x.ne[1]);
            let mut p = Params {
                w: std::ptr::null(),
                w_ld: 0,
                rows: 0,
                k: k as i32,
                x: x.data as *const f32,
                x_ld: (x.nb[1] / 4) as i64,
                xh: dst.data,
                dst: std::ptr::null_mut(),
                dst_ld: 0,
                n: n as i32,
                splits: 1,
                split_ld: 0,
            };
            let grid = Dim3 {
                x: (k as u64).div_ceil(256) as u32,
                y: dst.ne[1] as u32,
                z: 1,
            };
            launch(0, grid, Dim3 { x: 256, y: 1, z: 1 }, &mut p, stream)
        }
    }

    pub(super) unsafe fn mm(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `mul_mat`, device tensors of the stream's device.
        unsafe {
            let (w, xh) = (&*dst.src[0], &*dst.src[1]);
            let (k, rows, n) = (w.ne[0], w.ne[1], dst.ne[1]);
            let tiles = col_tiles(n);
            if xh.ne[1] < 16 * tiles || xh.ne[0] != k {
                return Err("q40_wmma: F16 columns short".into());
            }
            let kernel = match tiles {
                1 => 1,
                2 => 2,
                _ => 3,
            };
            let mut p = Params {
                w: w.data as *const c_void,
                w_ld: w.nb[1] as i64,
                rows: rows as i32,
                k: k as i32,
                x: std::ptr::null(),
                x_ld: 0,
                xh: xh.data,
                dst: dst.data as *mut f32,
                dst_ld: (dst.nb[1] / 4) as i64,
                n: n as i32,
                splits: dst.ne[2] as i32,
                split_ld: (dst.nb[2] / 4) as i64,
            };
            let grid = Dim3 {
                x: (rows / ROW_TILE) as u32,
                y: dst.ne[2] as u32,
                z: 1,
            };
            launch(kernel, grid, Dim3 { x: 256, y: 1, z: 1 }, &mut p, stream)
        }
    }

    pub(super) unsafe fn join(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `mul_mat`: contiguous device partials, `dst` `[rows, n]`.
        unsafe {
            let parts = &*dst.src[0];
            let (rows, n) = (parts.ne[0], parts.ne[1]);
            let mut p = Params {
                w: std::ptr::null(),
                w_ld: 0,
                rows: rows as i32,
                k: 0,
                x: std::ptr::null(),
                x_ld: 0,
                xh: dst.data,
                dst: parts.data as *mut f32,
                dst_ld: (parts.nb[1] / 4) as i64,
                n: n as i32,
                splits: parts.ne[2] as i32,
                split_ld: (parts.nb[2] / 4) as i64,
            };
            let grid = Dim3 {
                x: ((rows * n) as u64).div_ceil(256) as u32,
                y: 1,
                z: 1,
            };
            launch(4, grid, Dim3 { x: 256, y: 1, z: 1 }, &mut p, stream)
        }
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_to_f16(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: as `cuda::to_f16`.
    unsafe { cuda::to_f16(dst, stream) }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_join(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: as `cuda::join`.
    unsafe { cuda::join(dst, stream) }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_mm(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: as `cuda::mm`.
    unsafe { cuda::mm(dst, stream) }
}
