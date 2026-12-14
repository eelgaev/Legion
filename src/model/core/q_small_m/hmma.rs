//! Quantized dense matmuls of 4-16 columns on a V100's tensor cores (#1210 phase B, opt-in
//! `legion serve --q-small-m-hmma`): MTP verify steps and small decode batches of a GGUF
//! checkpoint's Q4_K and Q5_K projections.
//!
//! ggml's MMVQ (dp4a on Q8_1 activations) is integer-bound on a V100: each extra column costs
//! almost a column's worth of integer work, so a 4-8 column verify step costs 1.6-2.6x a
//! one-column step. Here two external ops (kernels in `src/cuda/q_small_m_hmma.cu`) run the
//! matmul on the tensor cores instead: `q_small_m_hmma_prep` turns each 256-value block of each
//! column into FP16 (times a power of two that keeps the block's largest value in [2^13, 2^14),
//! exact) in the order the weight's nibbles come out of a 32-bit word, the step's columns
//! interleaved by 16-byte word so a warp's activation load is one cache line, and
//! `q_small_m_hmma` decodes each weight once into FP16 A fragments in registers (ggml's
//! dequantized value, rounded to FP16) and runs HMMA m8n8k4 over up to 16 columns (two 8-column
//! tiles). Each 32-value sub-block's 8 HMMAs chain from a zero fragment and are then added,
//! times the block's 1 / scale, into an FP32 total outside the tensor core (the V100 truncates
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
/// costs ~1.2-1.3x MMVQ's one-column time at 1-2 columns); the bench also times those.
pub const MIN_COLS: i64 = 4;

/// Fewest columns the op takes for weights of fewer than [`WIDE_VALUES`] values: at 4-5
/// columns MMVQ is still as fast there (5120 x 6144 projections).
pub const MIN_COLS_NARROW: i64 = 6;

/// Weight size (rows x k) from which the op takes [`MIN_COLS`] columns (the FFN projections).
pub const WIDE_VALUES: i64 = 8192 * 5120;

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

/// The variant (index of [`VARIANTS`]) for a weight of `k` values a row: the forced one, else
/// from the shape alone, so a column's bits never depend on the step's width: the fastest in
/// `legion q-small-m-bench --hmma` on a V100 (two warps a 32-row group at up to 5,120 values a
/// row, four from 6,144).
pub fn variant(k: i64) -> usize {
    match FORCED.load(Ordering::Relaxed) {
        v if v >= 0 => v as usize,
        _ if k >= 6144 => 2,
        _ => 1,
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
        && x.ne()[1] >= min_cols(w.ne()[0], w.ne()[1])
        && !w.is_host()
        && !w.is_meta()
        && w.cuda_device()
            .and_then(crate::hw::per_device::compute_capability)
            == Some(70)
}

/// The fewest columns `legion serve` runs on the op for a weight of `rows` rows of `k` values
/// (where it was faster than ggml on a V100 in `legion q-small-m-bench --hmma`).
pub fn min_cols(k: i64, rows: i64) -> i64 {
    if rows * k >= WIDE_VALUES {
        MIN_COLS
    } else {
        MIN_COLS_NARROW
    }
}

/// Columns of the prep's output for `n` columns: `n` padded with zero columns to the matvec's
/// 8-column tiles (8 or 16).
pub(crate) fn pad_cols(n: i64) -> i64 {
    if n > 8 { 16 } else { 8 }
}

/// Bytes of the prep's halves and scales for `n` columns of `k` values: the halves of
/// [`pad_cols`] columns, then a scale for each of their 256-value blocks.
fn x_bytes(k: i64, n: i64) -> usize {
    let np = pad_cols(n) as usize;
    k as usize * np * 2 + (k / QK) as usize * np * 4
}

/// The byte offset of the prep's scale of block `b` of column `j` (`np` columns).
pub(crate) fn scale_offset(k: usize, np: usize, b: usize, j: usize) -> usize {
    k * np * 2 + (b * np + j) * 4
}

/// The half of the prep's output that holds position `p` (the weight's K order, [`src_k`]) of
/// column `j` when the output has `np` columns: the columns interleaved by 8-half word (word
/// `p / 8` of column `j` at word `p / 8 * np + j`), so a step's columns of one word are adjacent.
pub(crate) fn x_index(j: usize, p: usize, np: usize) -> usize {
    ((p >> 3) * np + j) * 8 + (p & 7)
}

/// `w @ x` (F32 `[rows, n]`) for `w` and `x` that [`fits`] takes.
pub fn mul_mat<'a>(ctx: &'a Context, w: Tensor<'a>, x: Tensor<'a>) -> Tensor<'a> {
    assert!(fits(w, x), "q_small_m_hmma: w {:?}, x {:?}", w.ne(), x.ne());
    let [k, n, _, _] = x.ne();
    let floats = x_bytes(k, n).div_ceil(4) as i64;
    let xh = ctx.external(&PREP, types::F32, [floats, 1, 1, 1], &[x]);
    // The variant, fixed in the node at build time.
    let v = variant(k) as i32;
    ctx.external_with(&MV, types::F32, [w.ne()[1], n, 1, 1], &[w, xh], &[v])
}

/// The K position of the prep's output `p`: within each 64-value chunk, word `u`'s 8 values are
/// `4u + (0, 2, 1, 3)` of the chunk's first 32, then the same of its second 32.
pub(crate) fn src_k(p: usize) -> usize {
    let (c, w) = (p >> 6, p & 63);
    let (u, h, i) = (w >> 3, (w >> 2) & 1, w & 3);
    (c << 6) + (h << 5) + (u << 2) + ((i & 1) << 1) + (i >> 1)
}

/// The power of two the prep scales a block of a column by (its largest magnitude to
/// [2^13, 2^14)), as the exponent.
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

/// The prep's halves and scales ([`x_bytes`]) for `n` columns of `k` values (`xs` column after
/// column) on the CPU: the padded columns zeros, scale 0.
pub(crate) fn prep_ref(xs: &[f32], k: usize, n: usize, out: &mut [u8]) {
    let np = pad_cols(n as i64) as usize;
    out[..x_bytes(k as i64, n as i64)].fill(0);
    for j in 0..n {
        for b in 0..k / QK as usize {
            let blk = &xs[j * k + b * 256..][..256];
            let amax = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
            let sh = scale_shift(amax);
            let s = 2f32.powi(sh);
            for p in b * 256..(b + 1) * 256 {
                // SAFETY: a plain conversion.
                let h = unsafe { ffi::ggml_fp32_to_fp16(xs[j * k + src_k(p)] * s) };
                out[x_index(j, p, np) * 2..][..2].copy_from_slice(&h.to_le_bytes());
            }
            let inv = 2f32.powi(-sh);
            out[scale_offset(k, np, b, j)..][..4].copy_from_slice(&inv.to_le_bytes());
        }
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
        let out = std::slice::from_raw_parts_mut(dst.data as *mut u8, x_bytes(k as i64, n as i64));
        prep_ref(xs, k, n, out);
    }
}

unsafe fn cpu_mv(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat`, host tensors: the weight, the prep's output.
    unsafe {
        let (w, xh) = (&*dst.src[0], &*dst.src[1]);
        let (k, rows) = (w.ne[0] as usize, w.ne[1] as usize);
        let n = dst.ne[1] as usize;
        let xb = std::slice::from_raw_parts(xh.data as *const u8, x_bytes(k as i64, n as i64));
        let row_bytes = crate::ggml::row_size(w.type_, k);
        let out = dst.data as *mut f32;
        // x in K order, as the halves hold it, times 1 / s.
        let np = pad_cols(n as i64) as usize;
        let mut xs = vec![0f32; n * k];
        for j in 0..n {
            for p in 0..k {
                let o = scale_offset(k, np, p / 256, j);
                let inv = f32::from_le_bytes(xb[o..][..4].try_into().unwrap());
                let i = x_index(j, p, np) * 2;
                let h = u16::from_le_bytes([xb[i], xb[i + 1]]);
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

    /// Warps of a prep CTA (the kernel's `PREP_WARPS`).
    const PREP_WARPS: i64 = 4;

    unsafe extern "C" {
        /// The kernels as the CUDA runtime knows them (their host stubs): the prep, then the
        /// matvec of each type of [`TYPES`], column tiles 1-2 and variant of [`VARIANTS`], at
        /// `1 + (type * 2 + tiles - 1) * VARIANTS.len() + variant`.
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
        // for the halves and scales behind `dst`.
        unsafe {
            let x = &*dst.src[0];
            let (k, n) = (x.ne[0], x.ne[1]);
            if ffi::ggml_nbytes(dst) < x_bytes(k, n) {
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
            // A warp for each 256-value block of each padded column (the ones past `n` write
            // zeros).
            let warps = pad_cols(n) * (k / QK);
            let grid = Dim3 {
                x: ((warps + PREP_WARPS - 1) / PREP_WARPS) as u32,
                y: 1,
                z: 1,
            };
            let block = Dim3 {
                x: PREP_WARPS as u32 * 32,
                y: 1,
                z: 1,
            };
            launch(0, grid, block, &mut p, stream)
        }
    }

    pub(super) unsafe fn mv(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `mul_mat`, device tensors of the stream's device.
        unsafe {
            let (w, xh) = (&*dst.src[0], &*dst.src[1]);
            let (k, rows, n) = (w.ne[0], w.ne[1], dst.ne[1]);
            if ffi::ggml_nbytes(xh) < x_bytes(k, n) {
                return Err("q_small_m_hmma: prep short".into());
            }
            let v = crate::ggml::external_params(dst)[0];
            if !(w.data as usize).is_multiple_of(16) || !w.nb[1].is_multiple_of(16) {
                return Err("q_small_m_hmma: weight rows not 16-byte aligned".into());
            }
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
            let per_cta = 32 * (NW / i64::from(VARIANTS[v as usize]));
            let ctas = (rows + per_cta - 1) / per_cta;
            let grid = Dim3 {
                x: ctas as u32,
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
