//! Q4_0 matmuls of [`MIN_TOKENS`] to [`MAX_TOKENS`] columns (verify steps, small prompt steps)
//! on a Q4_0 weight in the prompt op's repacked layout ([`super::q40_mv::repack_ref`]), with the
//! bits ggml-cuda's MMQ gives on the weight as loaded (#1161): the reader between the repacked
//! matvec ([`super::q40_mv`], 1-8 columns) and the prompt op, so the repacked bytes can be a
//! weight's only device copy. For such a weight it also runs the prompt steps the prompt op
//! does not take (where ggml's grid splits tiles, [`super::q40_mm::ggml_tiles`]).
//!
//! On a GB10 ggml-cuda runs these matmuls as MMQ: `quantize_mmq_q8_1` (DS4 layout for Q4_0),
//! `mul_mat_q` on its stream-k grid (Ampere's Q4_0 config: 128-row tiles, 8 K blocks an
//! iteration, the tile width from the columns) and, where its grid splits tiles over CTAs,
//! the stream-k fixup. The op (`src/cuda/q40_mmq.cu`) runs the same three launches on the same
//! grid ([`super::q8_mmq::plan`]: Q4_0 and Q8_0 share the tile widths and the K iteration),
//! with ggml's own MMA, input tile and write back; only the weight's slices come from the
//! repacked bytes, written to shared memory exactly as ggml's Q4_0 tile loader writes them from
//! the rows. Every CTA sums the K blocks ggml's CTA of the same index does into the same
//! values, and the fixup adds the pieces in ggml's order: ggml's bits.
//!
//! The node is ggml's `mul_mat`'s shape (`[rows, n]` F32, the input and the weight its
//! sources). Its scratch (the quantized input, the split tiles' partial sums) is a buffer per
//! device and stream outside the graphs, as ggml's pool is. The CPU implementation is a plain
//! F32 reference on the repacked bytes, for tests of the layout and the wiring.

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

use super::q8_mmq::{Plan, plan};

#[cfg(test)]
mod tests;

static Q40_MMQ: ExternalOp = ExternalOp {
    name: "q40_mmq",
    cpu: cpu_q40_mmq,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::q40_mmq),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Fewest columns the op takes: ggml-cuda runs up to 8 on MMVQ.
pub const MIN_TOKENS: i64 = 9;

/// Most columns of the verify and small prompt steps (from 512 the prompt op takes over where
/// ggml's grid runs a CTA a tile; the op takes larger steps too, for weights repacked in place).
pub const MAX_TOKENS: i64 = 511;

/// Rows per MMQ tile (`I` of ggml's Q4_0 config).
pub const TILE_ROWS: i64 = 128;

/// Values per K iteration of a tile (ggml's `MMQ_ITER_K`): `k` a multiple of it.
pub const ITER_K: i64 = 256;

/// Most SMs a plan is for (ggml's grid is one CTA per SM where it splits tiles).
pub const MAX_CTAS: i64 = 256;

/// Most bytes of quantized input (Gemma 4 31B's FFN down at 511 columns: 12.4 MB, at 4096
/// columns 99 MB): the scratch grows to a node's need, from 16 MiB.
pub const MAX_QUANT_BYTES: usize = 256 << 20;

/// The quantized input's scratch at first use.
const MIN_QUANT_BYTES: usize = 16 << 20;

/// Values of a Q4_0 block.
const QK: i64 = 32;

/// ggml's `MATRIX_ROW_PADDING`: the quantized input's rows padded to it.
const ROW_PADDING: i64 = 512;

/// Bytes of a `block_q8_1_mmq` (128 values).
const Q8_1_MMQ_BYTES: usize = 144;

/// Values of a `block_q8_1_mmq`.
const Q8_1_MMQ_VALUES: i64 = 128;

/// Threads of a matmul CTA.
const MMQ_THREADS: u32 = 256;

/// `k` padded as ggml pads the quantized input's rows.
fn k_padded(k: i64) -> i64 {
    (k + ROW_PADDING - 1) / ROW_PADDING * ROW_PADDING
}

/// Bytes of the quantized input of `n` columns of `k` values for tiles `j` wide, with ggml's
/// padding for a tile's reads past the last column.
pub fn quant_bytes(k: i64, n: i64, j: i64) -> usize {
    let chunk = MMQ_THREADS as usize * 4;
    (k_padded(k) / Q8_1_MMQ_VALUES * n) as usize * Q8_1_MMQ_BYTES
        + (j as usize * Q8_1_MMQ_BYTES).div_ceil(chunk) * chunk
}

/// Bytes of the partial sums for `ctas` CTAs of tiles `j` wide (ggml's `tmp_fixup`).
pub fn part_bytes(ctas: i64, j: i64) -> usize {
    (ctas * j * TILE_ROWS) as usize * 4
}

/// The matmul kernel's dynamic shared memory (`mmq_get_nbytes_shared`: the column ids, the
/// weight tile in the MMA layout of a Q8_0 tile, the input tile padded to the CTA's loads).
pub fn smem(p: &Plan) -> usize {
    const TILE_X: usize = (TILE_ROWS as usize) * 76 * 4;
    let j = p.j as usize;
    let chunk = MMQ_THREADS as usize * 4;
    j * 4 + TILE_X + (j * Q8_1_MMQ_BYTES).div_ceil(chunk) * chunk
}

/// The table index (`legion_q40_mmq_kernels`) of plan `p`'s matmul: `J / 8` where tiles are
/// split, 16 more for a CTA a tile.
pub fn kernel(p: &Plan) -> usize {
    (p.j / 8) as usize + if p.split() { 0 } else { 16 }
}

/// The table index of the fixup launch for plan `p`'s tile width.
pub fn fixup_kernel(p: &Plan) -> usize {
    32 + (p.j / 8) as usize
}

/// Whether the op computes `w @ x` planned for `sms` SMs: a repacked Q4_0 `w` (`[k, rows]`,
/// contiguous, [`fits_shape`]) and an F32 `x` of `[k, n]` with contiguous values, `n` from
/// [`MIN_TOKENS`] (`rows * n` below 2^31), within the scratch.
pub fn fits(w: Tensor<'_>, x: Tensor<'_>, sms: i64) -> bool {
    let [k, rows, w2, w3] = w.ne();
    let [xk, n, x2, x3] = x.ne();
    let shapes = w.ty() == types::Q4_0
        && x.ty() == types::F32
        && w.is_contiguous()
        && x.nb()[0] == 4
        && x.nb()[1] % 4 == 0
        && w2 == 1
        && w3 == 1
        && x2 == 1
        && x3 == 1
        && xk == k
        && fits_shape(k, rows, sms)
        && n >= MIN_TOKENS
        && n < 1 << 24
        && rows * n < 1 << 31;
    if !shapes {
        return false;
    }
    let p = plan(rows, k, n, sms);
    p.tiles() * p.bpt < 1 << 30 && quant_bytes(k, n, p.j) <= MAX_QUANT_BYTES
}

/// [`fits`]'s condition on the weight's `k` and rows and the SMs: `rows` a multiple of
/// [`TILE_ROWS`], `k` of [`ITER_K`], at most [`MAX_CTAS`] SMs.
pub fn fits_shape(k: i64, rows: i64, sms: i64) -> bool {
    k > 0
        && k % ITER_K == 0
        && k < 1 << 30
        && rows > 0
        && rows % TILE_ROWS == 0
        && rows < 1 << 24
        && (1..=MAX_CTAS).contains(&sms)
}

/// `w @ x` (F32 `[rows, n]`) for a repacked `w` and an `x` that [`fits`] takes, on ggml's grid
/// for `sms` SMs: ggml's MMQ bits on the weight as loaded where ggml plans for `sms` SMs.
pub fn mul_mat_repacked<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    sms: i64,
) -> Tensor<'a> {
    assert!(
        fits(w, x, sms),
        "q40_mmq: w {:?}, x {:?}, {sms} SMs",
        w.ne(),
        x.ne()
    );
    ctx.external_with(
        &Q40_MMQ,
        types::F32,
        [w.ne()[1], x.ne()[1], 1, 1],
        &[x, w],
        &[sms as i32],
    )
}

/// The node's [`Plan`].
///
/// # Safety
/// `dst` is a node made by [`mul_mat_repacked`].
unsafe fn node_plan(dst: &ffi::ggml_tensor) -> Plan {
    // SAFETY: a node made by `mul_mat_repacked`: src[0] the input, src[1] the weight.
    unsafe {
        let (x, w) = (&*dst.src[0], &*dst.src[1]);
        let sms = crate::ggml::external_params(dst)[0] as i64;
        plan(w.ne[1], x.ne[0], x.ne[1], sms)
    }
}

/// A column of `x` quantized as `quantize_mmq_q8_1` does for a Q4_0 weight (DS4): per block of
/// 32, the quants and the scale as the F16 of the block's (d, sum) pair holds it.
pub fn quantize_col(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q = Vec::with_capacity(x.len());
    let mut d = Vec::with_capacity(x.len() / QK as usize);
    for v in x.chunks(QK as usize) {
        let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
        let d_inv = 127.0 / amax;
        // NaN (an all-zero block) converts to 0, as on the GPU.
        q.extend(v.iter().map(|x| (x * d_inv).round() as i8));
        // SAFETY: plain conversions.
        d.push(unsafe { ffi::ggml_fp16_to_fp32(ffi::ggml_fp32_to_fp16(1.0 / d_inv)) });
    }
    (q, d)
}

unsafe fn cpu_q40_mmq(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    use super::q40_mv::{quant_offset, scale_offset};
    // SAFETY: a node made by `mul_mat_repacked`, host tensors: the input, the repacked weight.
    unsafe {
        let (x, w) = (&*dst.src[0], &*dst.src[1]);
        let (k, n, rows) = (x.ne[0] as usize, x.ne[1] as usize, w.ne[1] as usize);
        let nb = k / QK as usize;
        let wb = std::slice::from_raw_parts(w.data as *const u8, rows * nb * 18);
        let cols: Vec<(Vec<i8>, Vec<f32>)> = (0..n)
            .map(|c| {
                let col = (x.data as *const u8).add(c * x.nb[1]) as *const f32;
                quantize_col(std::slice::from_raw_parts(col, k))
            })
            .collect();
        let out = dst.data as *mut f32;
        for r in (ith..rows).step_by(nth) {
            for (c, (q, d)) in cols.iter().enumerate() {
                let mut s = 0f32;
                for b in 0..nb {
                    let so = scale_offset(k, r, b);
                    let dw = ffi::ggml_fp16_to_fp32(u16::from_le_bytes([wb[so], wb[so + 1]]));
                    let mut c32 = 0i32;
                    for qw in 0..4 {
                        let o = quant_offset(k, r, b, qw);
                        for (e, &byte) in wb[o..o + 4].iter().enumerate() {
                            let i = b * QK as usize + 4 * qw + e;
                            c32 += ((byte & 0xF) as i32 - 8) * q[i] as i32;
                            c32 += ((byte >> 4) as i32 - 8) * q[i + 16] as i32;
                        }
                    }
                    s += c32 as f32 * dw * d[b];
                }
                *out.add(c * rows + r) = s;
            }
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::collections::HashMap;
    use std::os::raw::{c_int, c_void};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicI8, Ordering};

    use super::*;
    use crate::model::q8_mmq::fastdiv;

    /// `legion_q40_mmq` of `src/cuda/q40_mmq.cu`.
    #[repr(C)]
    struct Params {
        w: *const c_void,
        x: *const f32,
        yq: *mut c_void,
        part: *mut f32,
        dst: *mut f32,
        x_ld: i64,
        unit_bytes: i64,
        k: i32,
        k_pad: i32,
        n: i32,
        rows: i32,
        ntiles: i32,
        /// [`fastdiv`] of the K blocks per tile and of the column tiles: `mp`, `l` each.
        div: [u32; 4],
    }

    /// `dim3`.
    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    /// Kernels in `legion_q40_mmq_kernels`: the quantization, the matmuls by tile width (split,
    /// a CTA a tile), the fixup launches by tile width.
    const KERNELS: usize = 49;

    unsafe extern "C" {
        static legion_q40_mmq_kernels: [*const c_void; KERNELS];
        fn cudaLaunchKernel(
            func: *const c_void,
            grid: Dim3,
            block: Dim3,
            args: *mut *mut c_void,
            shared: usize,
            stream: *mut c_void,
        ) -> c_int;
        fn cudaGetDevice(device: *mut c_int) -> c_int;
        fn cudaFuncSetAttribute(func: *const c_void, attr: c_int, value: c_int) -> c_int;
        fn cudaMalloc(p: *mut *mut c_void, bytes: usize) -> c_int;
        fn cudaGetLastError() -> c_int;
    }

    const FUNC_ATTR_MAX_DYNAMIC_SHARED: c_int = 8;

    /// Devices the shared-memory cache covers.
    const DEVICES: usize = 64;

    /// Each device's shared-memory opt-in of each kernel: 0 not yet, 1 done, -1 refused.
    static SMEM: [[AtomicI8; KERNELS]; DEVICES] =
        [const { [const { AtomicI8::new(0) }; KERNELS] }; DEVICES];

    /// One stream's scratch: the quantized input, the partial sums.
    #[derive(Clone, Copy)]
    struct Scratch {
        yq: usize,
        yq_bytes: usize,
        part: usize,
        part_bytes: usize,
    }

    /// The scratch of each (device, stream), allocated on first use (at least
    /// [`MIN_QUANT_BYTES`] of quantized input, partial sums for the SMs' CTAs of the widest
    /// tile), made anew where a node needs more, and kept: graphs captured with these pointers
    /// replay them. Ops on one stream run one after the other, so they share it as ggml's MMQ
    /// shares its pool.
    static SCRATCH: Mutex<Option<HashMap<(c_int, usize), Scratch>>> = Mutex::new(None);

    fn scratch(dev: c_int, stream: *mut c_void, sms: i64, quant: usize) -> Result<Scratch, String> {
        let mut map = SCRATCH.lock().unwrap();
        let map = map.get_or_insert_with(HashMap::new);
        let had = map.get(&(dev, stream as usize)).copied();
        if let Some(s) = had
            && s.part_bytes >= part_bytes(sms, 128)
            && s.yq_bytes >= quant
        {
            return Ok(s);
        }
        let part_bytes = part_bytes(sms.max(48), 128);
        let yq_bytes = quant
            .max(MIN_QUANT_BYTES)
            .max(had.map_or(0, |s| s.yq_bytes));
        let sizes = [yq_bytes, part_bytes];
        let mut ptrs = [0usize; 2];
        for (p, &bytes) in ptrs.iter_mut().zip(&sizes) {
            let mut q = std::ptr::null_mut();
            // SAFETY: a plain allocation on the current device (a relaxed capture allows it).
            if unsafe { cudaMalloc(&mut q, bytes) } != 0 {
                // SAFETY: clears the error the failed call left.
                unsafe { cudaGetLastError() };
                return Err(format!("q40_mmq: cudaMalloc of {bytes} bytes"));
            }
            *p = q as usize;
        }
        // A smaller scratch of an earlier node stays allocated (graphs may hold it).
        let s = Scratch {
            yq: ptrs[0],
            yq_bytes,
            part: ptrs[1],
            part_bytes,
        };
        map.insert((dev, stream as usize), s);
        Ok(s)
    }

    fn opt_in(dev: c_int, kernel: usize, bytes: usize) -> Result<(), String> {
        let slot = &SMEM[dev as usize][kernel];
        let mut state = slot.load(Ordering::Relaxed);
        if state == 0 {
            // SAFETY: a kernel of the table and its shared memory size.
            state = unsafe {
                if cudaFuncSetAttribute(
                    legion_q40_mmq_kernels[kernel],
                    FUNC_ATTR_MAX_DYNAMIC_SHARED,
                    bytes as c_int,
                ) == 0
                {
                    1
                } else {
                    cudaGetLastError();
                    -1
                }
            };
            slot.store(state, Ordering::Relaxed);
        }
        if state < 0 {
            return Err(format!("q40_mmq: {bytes} bytes of shared memory"));
        }
        Ok(())
    }

    fn launch(
        kernel: usize,
        grid: Dim3,
        block: Dim3,
        shared: usize,
        p: &mut Params,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // SAFETY: reads an entry of the kernel table.
        let f = unsafe { legion_q40_mmq_kernels[kernel] };
        if f.is_null() {
            return Err(format!("q40_mmq: no kernel {kernel}"));
        }
        let mut argv = [(p as *mut Params).cast::<c_void>()];
        // SAFETY: a kernel of the table taking `legion_q40_mmq` by value, from the launch's
        // copy of `p`; its pointers are device memory of the stream's device.
        match unsafe { cudaLaunchKernel(f, grid, block, argv.as_mut_ptr(), shared, stream) } {
            0 => Ok(()),
            e => Err(format!("q40_mmq: CUDA error {e}")),
        }
    }

    pub(super) unsafe fn q40_mmq(
        dst: &ffi::ggml_tensor,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // SAFETY: a node made by `mul_mat_repacked` (its shapes passed `fits`), device tensors
        // of the stream's device, the current one.
        unsafe {
            let (x, w) = (&*dst.src[0], &*dst.src[1]);
            let p = node_plan(dst);
            let sms = crate::ggml::external_params(dst)[0] as i64;
            let mut dev: c_int = 0;
            if cudaGetDevice(&mut dev) != 0 || !(0..DEVICES as c_int).contains(&dev) {
                return Err("q40_mmq: no current device".into());
            }
            let s = scratch(dev, stream, sms, quant_bytes(x.ne[0], x.ne[1], p.j))?;
            if p.split() && part_bytes(p.ctas, p.j) > s.part_bytes {
                return Err("q40_mmq: more CTAs than the scratch holds".into());
            }
            let (k, n) = (x.ne[0], x.ne[1]);
            let ((bpt_mp, bpt_l), (ntx_mp, ntx_l)) = (fastdiv(p.bpt as u32), fastdiv(p.ntx as u32));
            let mut a = Params {
                w: w.data as *const c_void,
                x: x.data as *const f32,
                yq: s.yq as *mut c_void,
                part: s.part as *mut f32,
                dst: dst.data as *mut f32,
                x_ld: (x.nb[1] / 4) as i64,
                unit_bytes: k / 128 * 2304,
                k: k as i32,
                k_pad: k_padded(k) as i32,
                n: n as i32,
                rows: w.ne[1] as i32,
                ntiles: p.tiles() as i32,
                div: [bpt_mp, bpt_l, ntx_mp, ntx_l],
            };
            let quant_grid = Dim3 {
                x: n as u32,
                y: (k_padded(k) / ROW_PADDING) as u32,
                z: 1,
            };
            let quant_block = Dim3 { x: 128, y: 1, z: 1 };
            launch(0, quant_grid, quant_block, 0, &mut a, stream)?;
            let (kern, shared) = (kernel(&p), smem(&p));
            opt_in(dev, kern, shared)?;
            let grid = Dim3 {
                x: p.ctas as u32,
                y: 1,
                z: 1,
            };
            let block = Dim3 {
                x: 32,
                y: MMQ_THREADS / 32,
                z: 1,
            };
            launch(kern, grid, block, shared, &mut a, stream)?;
            if p.split() {
                let fgrid = Dim3 {
                    x: p.ctas as u32,
                    y: (TILE_ROWS / 32) as u32,
                    z: 1,
                };
                let fblock = Dim3 { x: 32, y: 4, z: 1 };
                launch(fixup_kernel(&p), fgrid, fblock, 0, &mut a, stream)?;
            }
            Ok(())
        }
    }
}
