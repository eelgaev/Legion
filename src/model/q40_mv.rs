//! Q4_0 matvecs of 1-8 columns (decode and small verify steps) on a Q4_0 weight in the prompt
//! op's repacked layout ([`repack_ref`]), with the bits ggml-cuda's MMVQ gives on the weight as
//! loaded (#1161). The first reader of a repacked weight besides the prompt op: with one for
//! every path, the repacked bytes can be a weight's only device copy.
//!
//! The layout: 32-row units (rows `32 u .. 32 u + 31`), each the `k / 128` stages of 4 K blocks
//! in order, a stage [`CHUNK`] bytes: 512 words of quants (block `bl`'s word `q` of unit row
//! `8 j + g` at word `((bl 8 + g) 4 + q) 4 + j`), then 128 F16 scales (that row's block `bl` at
//! half `(bl 8 + g) 4 + j`). The same bytes as the rows, so the same size.
//!
//! Two external ops ([`crate::ggml::ExternalOp`], kernels in `src/cuda/q40_mv.cu`):
//! `q40_mv_quantize` (ggml's quantize_q8_1, value for value) and `q40_mv`, whose threads are
//! ggml's MMVQ threads for 4 rows of a unit at once (ggml's warps per CTA for the column count
//! and K, [`ggml_warps`]): each adds ggml's `vec_dot_q4_0_q8_1` of the same blocks in the same
//! order, then the warps' sums are added and reduced as ggml's are. The CPU implementation is a
//! plain F32 reference on the repacked bytes, for tests of the layout and the wiring.

#[cfg(feature = "cuda")]
use std::os::raw::c_void;

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

#[cfg(test)]
pub(crate) mod tests;

static QUANTIZE: ExternalOp = ExternalOp {
    name: "q40_mv_quantize",
    cpu: cpu_quantize,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::quantize),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static MV: ExternalOp = ExternalOp {
    name: "q40_mv",
    cpu: cpu_mv,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::mv),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Rows of a unit of the repacked layout.
pub const UNIT: usize = 32;

/// Bytes of a unit's stage (4 blocks of 32 rows).
pub const CHUNK: usize = 2304;

/// Values of a stage.
pub const STAGE: usize = 128;

/// Most columns the op takes: ggml's `MMVQ_MAX_BATCH_SIZE`.
pub const MAX_COLS: i64 = 8;

/// Bytes of a Q4_0 block: the F16 scale, 16 bytes of nibbles.
const BLOCK_BYTES: usize = 18;

/// Values of a Q4_0 (and a Q8_1) block.
const QK: usize = 32;

/// Bytes of a Q8_1 block: the half2 (d, sum), 32 int8.
const Q8_1_BYTES: usize = 36;

/// ggml-cuda's warps a MMVQ CTA for a Q4_0 weight of `k` values a row and `n` columns on a GB10
/// (`calc_nwarps` with `MMVQ_PARAMETERS_GB10`): 4 for 1-4 columns and 2 for 5-8, doubled to 8
/// for one column where that halves the K loop's trips with at most an eighth of the wider
/// loop idle (`should_halve_iters`), not where K is under 64 blocks (`should_use_small_k`).
pub fn ggml_warps(k: i64, n: i64) -> i32 {
    let generic = if n <= 4 { 4 } else { 2 };
    if n != 1 {
        return generic;
    }
    let blocks = k / QK as i64;
    // Q4_0: 16 blocks a warp's iteration.
    let per_iter = 4 * 16;
    if blocks < per_iter {
        return generic;
    }
    let iters = (blocks + per_iter - 1) / per_iter;
    let wide = (blocks + 2 * per_iter - 1) / (2 * per_iter);
    if (2 * wide - iters) * 8 <= 2 * wide {
        2 * generic
    } else {
        generic
    }
}

/// Whether the op computes `w @ x` for a repacked `w`: a Q4_0 matrix (`[k, rows]`, rows a
/// multiple of [`UNIT`], `k` of [`STAGE`], contiguous) and a contiguous F32 `x` of `[k, n]`,
/// `n` 1 to [`MAX_COLS`].
pub fn fits(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    let [k, rows, w2, w3] = w.ne();
    let [xk, n, x2, x3] = x.ne();
    w.ty() == types::Q4_0
        && x.ty() == types::F32
        && x.is_contiguous()
        && w.is_contiguous()
        && w2 == 1
        && w3 == 1
        && x2 == 1
        && x3 == 1
        && xk == k
        && fits_shape(k, rows)
        && (1..=MAX_COLS).contains(&n)
}

/// [`fits`]'s condition on the weight's `k` and rows.
pub fn fits_shape(k: i64, rows: i64) -> bool {
    k > 0
        && k <= i32::MAX as i64
        && (k as usize).is_multiple_of(STAGE)
        && rows > 0
        && rows <= i32::MAX as i64
        && (rows as usize).is_multiple_of(UNIT)
}

/// Bytes of `n` columns of `k` values as Q8_1 blocks.
fn q8_1_bytes(k: i64, n: i64) -> usize {
    (k as usize / QK) * Q8_1_BYTES * n as usize
}

/// Variants of the matvec ([`mul_mat_repacked_as`]), CTAs of 256 threads, each sending the
/// weights 2 of its steps ahead towards L2 (ggml's prefetch distance): 2 steps of weight loads
/// in flight a thread (0), or 1, as ggml (1).
pub const VARIANTS: i32 = 2;

/// The variant [`mul_mat_repacked`] runs for `k` values a row and `n` columns: 1 step in
/// flight (1) where a thread has at most one step (the K blocks at most ggml's blocks per
/// iteration, 16 a warp: the k = 1024 MTP shapes), else 2 (0). On a GB10 the 2-step kernel is
/// 1.03-1.05x ggml's MMVQ over the Gemma 4 31B shapes at 1-8 columns, and the 1-step kernel
/// 0.91-1.03x against its 0.75-0.97x at k = 1024 and 3+ columns.
pub fn variant_for(k: i64, n: i64) -> i32 {
    if k / QK as i64 <= 16 * i64::from(ggml_warps(k, n)) {
        1
    } else {
        0
    }
}

/// `w @ x` (F32 `[rows, n]`) for a repacked `w` and an `x` that [`fits`] takes, as a pair of
/// programmatic dependent launches in the variant for the shape ([`variant_for`]).
pub fn mul_mat_repacked<'a>(ctx: &'a Context, w: Tensor<'a>, x: Tensor<'a>) -> Tensor<'a> {
    let [k, n, _, _] = x.ne();
    mul_mat_repacked_as(ctx, w, x, variant_for(k, n), true)
}

/// `w @ x` (F32 `[rows, n]`) for a repacked `w` and an `x` that [`fits`] takes: `x` quantized
/// as ggml's `quantize_q8_1`, then the matvec with ggml's warps ([`ggml_warps`]) as variant
/// `variant` ([`VARIANTS`]); `pdl`: both kernels as programmatic dependent launches (the matvec
/// starts its first weights towards L2 before it waits for the quantization).
pub fn mul_mat_repacked_as<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    variant: i32,
    pdl: bool,
) -> Tensor<'a> {
    assert!(fits(w, x), "q40_mv: w {:?}, x {:?}", w.ne(), x.ne());
    assert!(
        (0..VARIANTS).contains(&variant),
        "q40_mv: variant {variant}"
    );
    let [k, n, _, _] = x.ne();
    let floats = q8_1_bytes(k, n).div_ceil(4) as i64;
    let xq = ctx.external_with(
        &QUANTIZE,
        types::F32,
        [floats, 1, 1, 1],
        &[x],
        &[i32::from(pdl)],
    );
    let nw = ggml_warps(k, n);
    ctx.external_with(
        &MV,
        types::F32,
        [w.ne()[1], n, 1, 1],
        &[w, xq],
        &[nw, variant, i32::from(pdl)],
    )
}

/// The byte offset in the repacked layout of row `r`'s block `b` (its scale, then its 16 quant
/// bytes at [`quant_offset`]) for a weight of `k` values a row.
pub fn scale_offset(k: usize, r: usize, b: usize) -> usize {
    let (u, ur) = (r / UNIT, r % UNIT);
    let (j, g) = (ur / 8, ur % 8);
    let (st, bl) = (b / 4, b % 4);
    (u * (k / STAGE) + st) * CHUNK + 2048 + 2 * ((bl * 8 + g) * 4 + j)
}

/// The byte offset in the repacked layout of row `r`'s block `b`'s quant word `q` (0-3, its
/// bytes `4 q .. 4 q + 3`).
pub fn quant_offset(k: usize, r: usize, b: usize, q: usize) -> usize {
    let (u, ur) = (r / UNIT, r % UNIT);
    let (j, g) = (ur / 8, ur % 8);
    let (st, bl) = (b / 4, b % 4);
    (u * (k / STAGE) + st) * CHUNK + 4 * (((bl * 8 + g) * 4 + q) * 4 + j)
}

/// A Q4_0 matrix of `rows` rows of `k` values (`src`, rows contiguous) in the repacked layout:
/// the same size.
pub fn repack_ref(src: &[u8], k: usize, rows: usize) -> Vec<u8> {
    let nb = k / QK;
    let mut out = vec![0u8; rows * nb * BLOCK_BYTES];
    for r in 0..rows {
        for b in 0..nb {
            let blk = &src[(r * nb + b) * BLOCK_BYTES..][..BLOCK_BYTES];
            let s = scale_offset(k, r, b);
            out[s..s + 2].copy_from_slice(&blk[..2]);
            for q in 0..4 {
                let o = quant_offset(k, r, b, q);
                out[o..o + 4].copy_from_slice(&blk[2 + 4 * q..6 + 4 * q]);
            }
        }
    }
    out
}

unsafe fn cpu_quantize(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    // SAFETY: a node made by `mul_mat_repacked`: a contiguous host `x`, room for its blocks
    // behind `dst`.
    unsafe {
        if ith != 0 {
            return;
        }
        let x = &*dst.src[0];
        let (k, n) = (x.ne[0] as usize, x.ne[1] as usize);
        let xs = std::slice::from_raw_parts(x.data as *const f32, k * n);
        let out =
            std::slice::from_raw_parts_mut(dst.data as *mut u8, q8_1_bytes(k as i64, n as i64));
        crate::model::core::q_small_m::quantize_ref(xs, k, n, out);
    }
}

unsafe fn cpu_mv(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat_repacked`, host tensors: the repacked weight, the blocks
    // of `x`.
    unsafe {
        let (w, xq) = (&*dst.src[0], &*dst.src[1]);
        let (k, rows) = (w.ne[0] as usize, w.ne[1] as usize);
        let n = dst.ne[1] as usize;
        let nb = k / QK;
        let xb = std::slice::from_raw_parts(xq.data as *const u8, q8_1_bytes(k as i64, n as i64));
        let wb = std::slice::from_raw_parts(w.data as *const u8, rows * nb * BLOCK_BYTES);
        let out = dst.data as *mut f32;
        // x as the blocks hold it: q * f16(d).
        let xs: Vec<f32> = (0..n * nb)
            .flat_map(|b| {
                let blk = &xb[b * Q8_1_BYTES..][..Q8_1_BYTES];
                let d = ffi::ggml_fp16_to_fp32(u16::from_le_bytes([blk[0], blk[1]]));
                (0..QK).map(move |i| blk[4 + i] as i8 as f32 * d)
            })
            .collect();
        for r in (ith..rows).step_by(nth) {
            let mut wr = vec![0f32; k];
            for b in 0..nb {
                let s = scale_offset(k, r, b);
                let d = ffi::ggml_fp16_to_fp32(u16::from_le_bytes([wb[s], wb[s + 1]]));
                for q in 0..4 {
                    let o = quant_offset(k, r, b, q);
                    for (e, &byte) in wb[o..o + 4].iter().enumerate() {
                        let i = 4 * q + e;
                        wr[b * QK + i] = ((byte & 0xF) as f32 - 8.0) * d;
                        wr[b * QK + i + 16] = ((byte >> 4) as f32 - 8.0) * d;
                    }
                }
            }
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

    /// `legion_q40_mv` of `src/cuda/q40_mv.cu`.
    #[repr(C)]
    struct Params {
        w: *const c_void,
        rows: i32,
        k: i32,
        x: *const f32,
        x_ld: i64,
        xq: *mut c_void,
        dst: *mut f32,
        dst_ld: i64,
        n: i32,
        pdl: i32,
    }

    /// `dim3`.
    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    /// `cudaLaunchAttribute`: the id, padding to 8 bytes, a 64-byte value union.
    #[repr(C, align(8))]
    struct LaunchAttribute {
        id: i32,
        pad: [u8; 4],
        val: [u32; 16],
    }

    /// `cudaLaunchConfig_t`.
    #[repr(C)]
    struct LaunchConfig {
        grid: Dim3,
        block: Dim3,
        dynamic_smem: usize,
        stream: *mut c_void,
        attrs: *mut LaunchAttribute,
        num_attrs: u32,
    }

    /// `cudaLaunchAttributeProgrammaticStreamSerialization`.
    const ATTR_PROGRAMMATIC_STREAM_SERIALIZATION: i32 = 6;

    /// Kernels of the table: the quantization, then the matvec's.
    const KERNELS: usize = 1 + 8 * 3 * VARIANTS as usize;

    unsafe extern "C" {
        /// The kernels as the CUDA runtime knows them (their host stubs): the quantization, then
        /// variant `v` of the matvec for `N` columns and `NW` warps at
        /// `1 + ((N - 1) * 3 + log2(NW) - 1) * VARIANTS + v`.
        static legion_q40_mv_kernels: [*const c_void; KERNELS];
        /// Each matvec's values of g a CTA (its CTA: that many groups of `NW` warps).
        static legion_q40_mv_groups: [i32; KERNELS];
        fn cudaLaunchKernelExC(
            config: *const LaunchConfig,
            func: *const c_void,
            args: *mut *mut c_void,
        ) -> i32;
    }

    fn launch(
        kernel: usize,
        grid: Dim3,
        threads: u32,
        p: &mut Params,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let mut args = [(p as *mut Params).cast::<c_void>()];
        let mut attr = LaunchAttribute {
            id: ATTR_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0; 4],
            val: [0; 16],
        };
        attr.val[0] = 1;
        let config = LaunchConfig {
            grid,
            block: Dim3 {
                x: threads,
                y: 1,
                z: 1,
            },
            dynamic_smem: 0,
            stream,
            attrs: &mut attr,
            num_attrs: u32::from(p.pdl != 0),
        };
        // SAFETY: a kernel of the table taking `legion_q40_mv` by value, from the launch's copy
        // of `p`; its pointers are device memory of the stream's device (the node's).
        match unsafe {
            cudaLaunchKernelExC(&config, legion_q40_mv_kernels[kernel], args.as_mut_ptr())
        } {
            0 => Ok(()),
            e => Err(format!("q40_mv: CUDA error {e}")),
        }
    }

    pub(super) unsafe fn quantize(
        dst: &ffi::ggml_tensor,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // SAFETY: a node made by `mul_mat_repacked`: `x` contiguous in the stream's device
        // memory, room for its blocks behind `dst`.
        unsafe {
            let x = &*dst.src[0];
            let (k, n) = (x.ne[0], x.ne[1]);
            if ffi::ggml_nbytes(dst) < q8_1_bytes(k, n) {
                return Err("q40_mv: blocks short".into());
            }
            let mut p = Params {
                w: std::ptr::null(),
                rows: 0,
                k: k as i32,
                x: x.data as *const f32,
                x_ld: (x.nb[1] / 4) as i64,
                xq: dst.data,
                dst: std::ptr::null_mut(),
                dst_ld: 0,
                n: n as i32,
                pdl: crate::ggml::external_params(dst)[0],
            };
            let grid = Dim3 {
                x: (k as u64).div_ceil(256) as u32,
                y: n as u32,
                z: 1,
            };
            launch(0, grid, 256, &mut p, stream)
        }
    }

    pub(super) unsafe fn mv(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `mul_mat_repacked`, device tensors of the stream's device.
        unsafe {
            let (w, xq) = (&*dst.src[0], &*dst.src[1]);
            let (k, rows, n) = (w.ne[0], w.ne[1], dst.ne[1]);
            if ffi::ggml_nbytes(xq) < q8_1_bytes(k, n) {
                return Err("q40_mv: blocks short".into());
            }
            let params = crate::ggml::external_params(dst);
            let (nw, variant, pdl) = (params[0], params[1], params[2]);
            let lnw = match nw {
                2 => 1,
                4 => 2,
                8 => 3,
                _ => return Err(format!("q40_mv: {nw} warps")),
            };
            if !(1..=MAX_COLS).contains(&n) {
                return Err(format!("q40_mv: {n} columns"));
            }
            if !(0..VARIANTS).contains(&variant) {
                return Err(format!("q40_mv: variant {variant}"));
            }
            let kernel =
                1 + ((n as usize - 1) * 3 + lnw - 1) * VARIANTS as usize + variant as usize;
            let groups = legion_q40_mv_groups[kernel];
            if !matches!(groups, 1 | 2 | 4 | 8) {
                return Err(format!("q40_mv: kernel {kernel}: {groups} groups"));
            }
            let mut p = Params {
                w: w.data as *const c_void,
                rows: rows as i32,
                k: k as i32,
                x: std::ptr::null(),
                x_ld: 0,
                xq: xq.data,
                dst: dst.data as *mut f32,
                dst_ld: rows,
                n: n as i32,
                pdl,
            };
            // A unit's 8 values of g over CTAs of `groups` of them.
            let grid = Dim3 {
                x: (rows as u64 / UNIT as u64 * (8 / groups) as u64) as u32,
                y: 1,
                z: 1,
            };
            let threads = (groups * nw * 32) as u32;
            launch(kernel, grid, threads, &mut p, stream)
        }
    }
}
