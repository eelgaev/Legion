//! Quantized dense matmuls of 4-16 columns on a V100's tensor cores (#1210 phase B, opt-in
//! `legion serve --q-small-m-hmma`): MTP verify steps and small decode batches of a GGUF
//! checkpoint's Q4_K and Q5_K projections.
//!
//! ggml's MMVQ (dp4a on Q8_1 activations) is integer-bound on a V100: each extra column costs
//! almost a column's worth of integer work, so a 4-8 column verify step costs 1.6-2.6x a
//! one-column step. Here two external ops (kernels in `src/cuda/q_small_m_hmma.cu`) run the
//! matmul on the tensor cores instead: `q_small_m_hmma_prep` turns each column into FP16 (times
//! a power of two that keeps its largest value in [2^13, 2^14), exact) in the order the weight's
//! nibbles come out of a 32-bit word, and `q_small_m_hmma` decodes each weight once into FP16
//! A fragments in registers (ggml's dequantized value, rounded to FP16) and runs HMMA m8n8k4 over
//! up to 16 columns (two 8-column tiles). Each 32-value sub-block's 8 HMMAs chain from a zero
//! fragment and are then added into an FP32 total outside the tensor core (the V100 truncates
//! when it accumulates, so it never sums more than 32 products), and the order of every sum is
//! fixed by the weight's shape alone: a column's output bits do not depend on how many columns
//! the step has.
//!
//! The outputs are not ggml's (FP16 activations instead of Q8_1, other sums), so greedy text can
//! differ from the default: opt-in. `legion q-small-m-bench --hmma` times it against ggml and
//! the bitwise small-M op and measures its error against an F64 reference and against ggml.
//!
//! Ideas from 1Cat-vLLM (Apache-2.0): `csrc/sm70_turbomind/ops/qpn_pair_sm70.cuh`,
//! `gguf_native_pair_readers_sm70.cuh`, `docs/design/gguf_native_sm70.md`, and NInfer's
//! `volta_gm_qpn` (Apache-2.0). No code is taken from them.

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

#[cfg(test)]
mod tests;

static PREP: ExternalOp = ExternalOp {
    name: "q_small_m_hmma_prep",
    cpu: cpu_prep,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_prep),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static MV: ExternalOp = ExternalOp {
    name: "q_small_m_hmma",
    cpu: cpu_mv,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_mv),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// The weight types the op takes, in the kernel table's order (`src/cuda/q_small_m_hmma.cu`).
pub const TYPES: [ffi::ggml_type; 2] = [types::Q4_K, types::Q5_K];

/// Fewest columns `legion serve` runs on the op: below, ggml's MMVQ is faster on a V100 (the op
/// costs ~1.4x MMVQ's one-column time at 1-2 columns); the bench also times those.
pub const MIN_COLS: i64 = 4;

/// Fewest columns the op takes for weights of fewer than [`WIDE_ROWS`] rows: at 4-5 columns
/// MMVQ is still as fast there (5-6K-row projections).
pub const MIN_COLS_NARROW: i64 = 6;

/// Rows from which the op takes [`MIN_COLS`] columns (the FFN gate/up projections).
pub const WIDE_ROWS: i64 = 8192;

/// Most columns the op takes: two 8-column tiles.
pub const MAX_COLS: i64 = 16;

/// The variants, in the kernel table's order: warps that split a 32-row group's blocks (each
/// warp of a CTA its own group, two or four warps a group). Another split, other sums: the
/// choice depends on the weight's shape alone ([`variant`]).
pub const VARIANTS: [i32; 3] = [1, 2, 4];

/// Values per weight block.
const QK: i64 = 256;

static ON: AtomicBool = AtomicBool::new(false);

/// The variant (index of [`VARIANTS`]) of graphs built from now on, -1 for the default choice
/// ([`variant`]).
static FORCED: AtomicI32 = AtomicI32::new(-1);

/// Sets whether graphs built from now on run the matmuls the op takes on it (`legion serve
/// --q-small-m-hmma`; off by default).
pub fn set_hmma(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Forces the variant (an index of [`VARIANTS`]; `None` the default choice). False for another
/// value.
#[doc(hidden)]
pub fn force_variant(v: Option<usize>) -> bool {
    match v {
        None => {
            FORCED.store(-1, Ordering::Relaxed);
            true
        }
        Some(v) if v < VARIANTS.len() => {
            FORCED.store(v as i32, Ordering::Relaxed);
            true
        }
        Some(_) => false,
    }
}

/// The variant (index of [`VARIANTS`]) for a weight of `rows` rows: the forced one, else from
/// the shape alone, so a column's bits never depend on the step's width: the fastest in
/// `legion q-small-m-bench --hmma` on a V100 (two warps a 32-row group from 8,192 rows, four
/// below).
pub fn variant(rows: i64) -> usize {
    match FORCED.load(Ordering::Relaxed) {
        v if v >= 0 => v as usize,
        _ if rows >= WIDE_ROWS => 1,
        _ => 2,
    }
}

fn type_index(ty: ffi::ggml_type) -> Option<usize> {
    TYPES.iter().position(|&t| t == ty)
}

/// Whether the op computes `w @ x`: `w` a `[k, rows]` matrix of a type of [`TYPES`], rows
/// `nb[1]` bytes apart (a multiple of 16, all rows within 4 GiB), `x` a contiguous F32 `[k, n]` with `n` of 1 to
/// [`MAX_COLS`], `k` a multiple of 256.
pub fn fits(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    let [k, rows, w2, w3] = w.ne();
    let [xk, n, x2, x3] = x.ne();
    let ty = w.ty();
    type_index(ty).is_some()
        && x.ty() == types::F32
        && x.is_contiguous()
        && w2 == 1
        && w3 == 1
        && x2 == 1
        && x3 == 1
        && xk == k
        && k > 0
        && k <= i32::MAX as i64
        && k % QK == 0
        && rows > 0
        && rows <= i32::MAX as i64
        && w.nb()[0] == crate::ggml::row_size(ty, QK as usize)
        && w.nb()[1] >= crate::ggml::row_size(ty, k as usize)
        && w.nb()[1].is_multiple_of(16)
        // The kernel's 32-bit byte offsets.
        && (rows as u64) * (w.nb()[1] as u64) <= u64::from(u32::MAX)
        && (1..=MAX_COLS).contains(&n)
}

/// Whether graphs built now run `w @ x` on the op: switched on, a CUDA build, [`fits`] with
/// [`min_cols`] columns or more, a weight in the memory of a compute capability 7.0 GPU (not
/// host memory, not split).
pub fn takes(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    ON.load(Ordering::Relaxed)
        && cfg!(feature = "cuda")
        && fits(w, x)
        && x.ne()[1] >= min_cols(w.ne()[1])
        && !w.is_host()
        && !w.is_meta()
        && w.cuda_device()
            .and_then(crate::hw::per_device::compute_capability)
            == Some(70)
}

/// The fewest columns `legion serve` runs on the op for a weight of `rows` rows (where it was
/// faster than ggml on a V100 in `legion q-small-m-bench --hmma`).
pub fn min_cols(rows: i64) -> i64 {
    if rows >= WIDE_ROWS {
        MIN_COLS
    } else {
        MIN_COLS_NARROW
    }
}

/// Bytes of the prep's output for `n` columns of `k` values: the halves, then a scale each.
fn prep_bytes(k: i64, n: i64) -> usize {
    (k * n) as usize * 2 + n as usize * 4
}

/// `w @ x` (F32 `[rows, n]`) for `w` and `x` that [`fits`] takes.
pub fn mul_mat<'a>(ctx: &'a Context, w: Tensor<'a>, x: Tensor<'a>) -> Tensor<'a> {
    assert!(fits(w, x), "q_small_m_hmma: w {:?}, x {:?}", w.ne(), x.ne());
    let [k, n, _, _] = x.ne();
    let floats = prep_bytes(k, n).div_ceil(4) as i64;
    let xh = ctx.external(&PREP, types::F32, [floats, 1, 1, 1], &[x]);
    // The variant, fixed in the node at build time.
    let v = variant(w.ne()[1]) as i32;
    ctx.external_with(&MV, types::F32, [w.ne()[1], n, 1, 1], &[w, xh], &[v])
}

/// The K position of the prep's output `p`: within each 64-value chunk, word `u`'s 8 values are
/// `4u + (0, 2, 1, 3)` of the chunk's first 32, then the same of its second 32.
pub(crate) fn src_k(p: usize) -> usize {
    let (c, w) = (p >> 6, p & 63);
    let (u, h, i) = (w >> 3, (w >> 2) & 1, w & 3);
    (c << 6) + (h << 5) + (u << 2) + ((i & 1) << 1) + (i >> 1)
}

/// The power of two the prep scales a column by (its largest magnitude to [2^13, 2^14)), as
/// the exponent.
pub(crate) fn scale_shift(amax: f32) -> i32 {
    if amax > 0.0 && amax <= 3.0e38 {
        // amax = f 2^e with f in [0.5, 1) (frexp), from the bits.
        let bits = amax.to_bits();
        let field = ((bits >> 23) & 0xff) as i32;
        let e = if field == 0 {
            // Subnormal: m 2^-149 with m in [2^b, 2^(b + 1)).
            (31 - (bits & 0x7f_ffff).leading_zeros() as i32) - 148
        } else {
            field - 126
        };
        (14 - e).clamp(-100, 100)
    } else {
        0
    }
}

/// The prep's output for `n` columns of `k` values (`xs` column after column) on the CPU.
pub(crate) fn prep_ref(xs: &[f32], k: usize, n: usize, out: &mut [u8]) {
    for j in 0..n {
        let col = &xs[j * k..(j + 1) * k];
        let amax = col.iter().fold(0f32, |a, v| a.max(v.abs()));
        let sh = scale_shift(amax);
        let s = 2f32.powi(sh);
        for p in 0..k {
            // SAFETY: a plain conversion.
            let h = unsafe { ffi::ggml_fp32_to_fp16(col[src_k(p)] * s) };
            out[(j * k + p) * 2..][..2].copy_from_slice(&h.to_le_bytes());
        }
        let inv = 2f32.powi(-sh);
        out[n * k * 2 + j * 4..][..4].copy_from_slice(&inv.to_le_bytes());
    }
}

unsafe fn cpu_prep(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    // SAFETY: a node made by `mul_mat`: a contiguous host `x`, room for the halves behind `dst`.
    unsafe {
        if ith != 0 {
            return;
        }
        let x = &*dst.src[0];
        let (k, n) = (x.ne[0] as usize, x.ne[1] as usize);
        let xs = std::slice::from_raw_parts(x.data as *const f32, k * n);
        let out =
            std::slice::from_raw_parts_mut(dst.data as *mut u8, prep_bytes(k as i64, n as i64));
        prep_ref(xs, k, n, out);
    }
}

unsafe fn cpu_mv(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat`, host tensors: the weight, the prep's output.
    unsafe {
        let (w, xh) = (&*dst.src[0], &*dst.src[1]);
        let (k, rows) = (w.ne[0] as usize, w.ne[1] as usize);
        let n = dst.ne[1] as usize;
        let xb = std::slice::from_raw_parts(xh.data as *const u8, prep_bytes(k as i64, n as i64));
        let row_bytes = crate::ggml::row_size(w.type_, k);
        let out = dst.data as *mut f32;
        // x in K order, as the halves hold it, times 1 / s.
        let mut xs = vec![0f32; n * k];
        for j in 0..n {
            let inv = f32::from_le_bytes(xb[n * k * 2 + j * 4..][..4].try_into().unwrap());
            for p in 0..k {
                let h = u16::from_le_bytes([xb[(j * k + p) * 2], xb[(j * k + p) * 2 + 1]]);
                xs[j * k + src_k(p)] = ffi::ggml_fp16_to_fp32(h) * inv;
            }
        }
        for r in (ith..rows).step_by(nth) {
            let src = std::slice::from_raw_parts((w.data as *const u8).add(r * w.nb[1]), row_bytes);
            let wr = crate::ggml::dequantize(w.type_, src, k);
            for j in 0..n {
                let s: f32 = wr
                    .iter()
                    .zip(&xs[j * k..(j + 1) * k])
                    .map(|(a, b)| a * b)
                    .sum();
                *out.add(j * rows + r) = s;
            }
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;

    /// `legion_q_small_m_hmma` of `src/cuda/q_small_m_hmma.cu`.
    #[repr(C)]
    pub(super) struct Params {
        pub w: *const c_void,
        pub w_ld: i64,
        pub rows: i32,
        pub k: i32,
        pub x: *const f32,
        pub x_ld: i64,
        pub xq: *mut c_void,
        pub dst: *mut f32,
        pub dst_ld: i64,
        pub n: i32,
    }

    /// `dim3`.
    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    /// Warps of a matvec CTA (the kernel's `NW`).
    const NW: i64 = 4;

    /// Kernels of the table: the prep, then the matvecs.
    const KERNELS: usize = 1 + TYPES.len() * 2 * VARIANTS.len();

    unsafe extern "C" {
        /// The kernels as the CUDA runtime knows them (their host stubs): the prep, then the
        /// matvec of each type of [`TYPES`], column tiles 1-2 and variant of [`VARIANTS`], at
        /// `1 + (type * 2 + tiles - 1) * 4 + variant`.
        static legion_q_small_m_hmma_kernels: [*const c_void; KERNELS];
        fn cudaLaunchKernel(
            func: *const c_void,
            grid: Dim3,
            block: Dim3,
            args: *mut *mut c_void,
            shared: usize,
            stream: *mut c_void,
        ) -> i32;
    }

    fn launch(
        kernel: usize,
        grid: Dim3,
        block: Dim3,
        p: &mut Params,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let mut args = [(p as *mut Params).cast::<c_void>()];
        // SAFETY: a kernel of the table taking `legion_q_small_m_hmma` by value, from the
        // launch's copy of `p`; its pointers are device memory of the stream's device.
        match unsafe {
            cudaLaunchKernel(
                legion_q_small_m_hmma_kernels[kernel],
                grid,
                block,
                args.as_mut_ptr(),
                0,
                stream,
            )
        } {
            0 => Ok(()),
            e => Err(format!("q_small_m_hmma: CUDA error {e}")),
        }
    }

    pub(super) unsafe fn prep(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `mul_mat`: `x` contiguous in the stream's device memory, room
        // for the halves behind `dst`.
        unsafe {
            let x = &*dst.src[0];
            let (k, n) = (x.ne[0], x.ne[1]);
            if ffi::ggml_nbytes(dst) < prep_bytes(k, n) {
                return Err("q_small_m_hmma: prep short".into());
            }
            let mut p = Params {
                w: std::ptr::null(),
                w_ld: 0,
                rows: 0,
                k: k as i32,
                x: x.data as *const f32,
                x_ld: (x.nb[1] / 4) as i64,
                xq: dst.data,
                dst: std::ptr::null_mut(),
                dst_ld: 0,
                n: n as i32,
            };
            let grid = Dim3 {
                x: n as u32,
                y: 1,
                z: 1,
            };
            let block = Dim3 { x: 256, y: 1, z: 1 };
            launch(0, grid, block, &mut p, stream)
        }
    }

    pub(super) unsafe fn mv(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `mul_mat`, device tensors of the stream's device.
        unsafe {
            let (w, xh) = (&*dst.src[0], &*dst.src[1]);
            let (k, rows, n) = (w.ne[0], w.ne[1], dst.ne[1]);
            if ffi::ggml_nbytes(xh) < prep_bytes(k, n) {
                return Err("q_small_m_hmma: prep short".into());
            }
            if !(w.data as usize).is_multiple_of(16) || !w.nb[1].is_multiple_of(16) {
                return Err("q_small_m_hmma: weight rows not 16-byte aligned".into());
            }
            let v = crate::ggml::external_params(dst)[0];
            let Some(t) = type_index(w.type_) else {
                return Err("q_small_m_hmma: weight type".into());
            };
            if !(0..VARIANTS.len() as i32).contains(&v) || !(1..=MAX_COLS).contains(&n) {
                return Err(format!(
                    "q_small_m_hmma: no kernel for {n} columns, variant {v}"
                ));
            }
            let tiles = if n > 8 { 2 } else { 1 };
            let kernel = 1 + (t * 2 + tiles - 1) * VARIANTS.len() + v as usize;
            let ks = i64::from(VARIANTS[v as usize]);
            let mut p = Params {
                w: w.data as *const c_void,
                w_ld: w.nb[1] as i64,
                rows: rows as i32,
                k: k as i32,
                x: std::ptr::null(),
                x_ld: 0,
                xq: xh.data,
                dst: dst.data as *mut f32,
                dst_ld: rows,
                n: n as i32,
            };
            // 32 rows a group, NW / KS groups a CTA.
            let per_cta = 32 * (NW / ks);
            let grid = Dim3 {
                x: ((rows + per_cta - 1) / per_cta) as u32,
                y: 1,
                z: 1,
            };
            let block = Dim3 {
                x: NW as u32 * 32,
                y: 1,
                z: 1,
            };
            launch(kernel, grid, block, &mut p, stream)
        }
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_prep(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: as `cuda::prep`.
    unsafe { cuda::prep(dst, stream) }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_mv(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: as `cuda::mv`.
    unsafe { cuda::mv(dst, stream) }
}
