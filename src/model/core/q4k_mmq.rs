//! Q4_K matmuls of [`MIN_COLS`] to [`MAX_COLS`] F32 columns on a GB10 with ggml-cuda's MMQ bits
//! (#1460): the verify steps of a drafter and a DFlash draft block on a Q4_K GGUF, as an external
//! op ([`crate::ggml::ExternalOp`], `src/cuda/q4k_mmq.cu`).
//!
//! ggml-cuda runs up to 8 columns on its vector kernel and more on MMQ: a quantization of the
//! input, a tile loop that loads a slice of the weight, waits, multiplies it and waits before it
//! loads the next, and a fixup launch for the tiles split over several CTAs. At 9-16 columns the
//! time is all weight reads, and with no read on its way during the math a verify step of 9 rows
//! costs a quarter more than one of 8.
//!
//! The op streams the weights by `cp.async` through a ring a few stages deep, 16 rows a warp,
//! after an L2 prefetch in longer runs (llama.cpp's few-row MMQ does that on a DGX Spark). A warp
//! computes its rows over all of K, in the pieces ggml's grid cuts a row tile into
//! ([`Plan::pieces`]) and from the last piece to the first, which is the order ggml's fixup adds
//! them: ggml's bits without partial sums in memory or a fixup launch. Consecutive op nodes on
//! the same input quantize it once ([`quant_run`]).
//!
//! Taken on compute capability 12.x (whose ggml MMQ config for Q4_K the plan copies) for a Q4_K
//! weight in one GPU's memory with rows of whole blocks ([`fits`]); on by default, `legion serve
//! --q4k-mmq-ggml` keeps ggml's MMQ (the same output). The CPU implementation is a reference for
//! the tests: the same sums in the same order, not necessarily the GPU's bits (the GPU's
//! reciprocals are fast-math ones).

use std::sync::atomic::{AtomicBool, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

pub mod check;
#[cfg(test)]
mod tests;

static Q4K_MMQ: ExternalOp = ExternalOp {
    name: "q4k_mmq",
    cpu: cpu_q4k_mmq,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::q4k_mmq),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Fewest columns the op takes: ggml-cuda runs up to 8 on MMVQ (other bits).
pub const MIN_COLS: i64 = 9;

/// Most columns the op takes.
pub const MAX_COLS: i64 = 128;

/// Fewest rows [`faster`] takes: a warp per 16 rows leaves most SMs idle on fewer (Muse Glimmer's
/// 256-row K and V; 1,000 rows take 1.6 times ggml's time).
pub const MIN_ROWS: i64 = 4096;

/// Rows of more values than this are long: [`faster`] asks more of them.
const LONG_K: i64 = 8192;

/// Whether the op beats ggml's MMQ on `n` columns and a weight of `rows` rows of `k` values
/// (`legion q4k-mmq-check` on a GB10): any of at least [`MIN_ROWS`] rows, but long rows only from
/// 5,120 rows and up to 16 columns (14,336 x 4,096 takes 1.1-1.3 times ggml's time, 10,240 x
/// 5,120 at 24 columns 1.09 times).
pub fn faster(k: i64, rows: i64, n: i64) -> bool {
    rows >= MIN_ROWS && (k <= LONG_K || (rows >= 5120 && n <= 16))
}

/// Rows per MMQ tile (`I` of ggml's Q4_K config).
const TILE_ROWS: i64 = 128;

/// Values per Q4_K block.
const QK: usize = 256;

/// Bytes per Q4_K block: the F16 scale and min scale, 12 bytes of 6-bit scales and mins, the
/// nibbles.
const BLOCK_BYTES: usize = 144;

/// Columns of a group (the MMA's).
const GROUP: i64 = 8;

/// Bytes of a block's quantized activations of a column group: 128 int4 of fragments, 16 of scales.
const GROUP_BYTES: usize = (4 * 32 + 4 * 4) * 16;

/// Most bytes of quantized input the scratch holds.
pub const MAX_QUANT_BYTES: usize = 3 << 20;

/// Whether the op runs where it applies ([`set_q4k_mmq`]).
static ON: AtomicBool = AtomicBool::new(true);

/// Sets whether graphs built from now on run the op where it applies ([`takes`]; `true`, the
/// default); `false` (`legion serve --q4k-mmq-ggml`) keeps ggml's MMQ.
pub fn set_q4k_mmq(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// How a node runs: the bits are the same either way. In the node's parameters, so that a captured
/// graph never replays another variant's launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    /// CTAs per SM.
    pub warps: usize,
    /// Weight rows a CTA computes at a time, one of [`ROWS`]: 16 on one warp (up to
    /// [`NARROW_COLS`] columns), or 32 for each of its row warps, which share one ring
    /// (from [`WIDE_COLS`] columns, 128 rows up to 64, two or three stages).
    pub rows: usize,
    /// Stages of a warp's `cp.async` ring, one of [`STAGES`].
    pub stages: usize,
    /// Units (256 values) of each of a warp's rows prefetched into L2 at a time, 0 none, -1 a
    /// block's whole rows when it starts, -2 also the next block's halfway through one.
    pub ahead: i32,
}

/// The row counts built.
pub const ROWS: [usize; 3] = [16, 64, 128];

/// Most columns of the 16-row warps.
pub const NARROW_COLS: i64 = 32;

/// Fewest columns of the CTAs of 32 rows and more.
pub const WIDE_COLS: i64 = 17;

impl Variant {
    /// Whether the variant is built for `n` columns.
    pub fn runs(self, n: i64) -> bool {
        self.warps > 0
            && STAGES.contains(&self.stages)
            && ROWS.contains(&self.rows)
            && match self.rows {
                16 => n <= NARROW_COLS,
                64 => n >= WIDE_COLS && self.stages <= 3,
                _ => (WIDE_COLS..=64).contains(&n) && self.stages <= 3,
            }
    }
}

/// The ring depths built.
pub const STAGES: std::ops::RangeInclusive<usize> = 2..=4;

/// The variant [`mul_mat`] takes for a weight of `rows` rows of `k` values on a GPU with `sms` SMs:
/// the fastest ones of `legion q4k-mmq-check` on a GB10 for Muse Glimmer's weights at 16 columns.
/// Weights of up to 12 blocks of 16 rows an SM run in one wave (a second one for a few blocks
/// costs a third of the time), with rows of up to 4,096 values prefetched whole. Larger ones walk:
/// few warps keep the prefetched rows of long weights in the L2 (the head, the 19,968-value FFN
/// down weight), 20 do better at up to 32 blocks an SM (gate, up).
pub fn variant(k: i64, rows: i64, n: i64, sms: i64) -> Variant {
    if n > NARROW_COLS {
        return Variant {
            warps: 4,
            rows: 64,
            stages: 2,
            ahead: 4,
        };
    }
    let blocks = (rows + 15) / 16;
    let (warps, ahead) = if k > LONG_K {
        (5, 8)
    } else if blocks <= 12 * sms {
        (12, if k <= 4096 { -1 } else { 4 })
    } else if blocks <= 32 * sms {
        (20, 4)
    } else {
        (5, 4)
    };
    Variant {
        warps,
        rows: 16,
        stages: 2,
        ahead,
    }
}

/// ggml-cuda's MMQ grid for a Q4_K weight times up to 128 columns (`launch_mul_mat_q`): every
/// width from 9 to 128 columns fits one column tile, so the tiles are the row tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Row tiles.
    pub tiles: i64,
    /// Blocks per row.
    pub nb: i64,
    /// CTAs: one per tile when the tiles fill their waves to 90%, else the GPU's SMs.
    pub ctas: i64,
}

impl Plan {
    /// The block ranges tile `t` is summed in, as ggml's CTAs hold them, in K order.
    pub fn pieces(&self, t: i64) -> Vec<(i64, i64)> {
        let (t0, t1) = (t * self.nb, (t + 1) * self.nb);
        let start = |b: i64| b * self.tiles * self.nb / self.ctas;
        (0..self.ctas)
            .filter_map(|b| {
                let (s, e) = (start(b).max(t0), start(b + 1).min(t1));
                (s < e).then_some((s - t0, e - t0))
            })
            .collect()
    }
}

/// [`Plan`] of a weight of `rows` rows of `k` values on a GPU with `sms` SMs.
pub fn plan(rows: i64, k: i64, sms: i64) -> Plan {
    let tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    let waves = (tiles + sms - 1) / sms;
    let ctas = if 100 * tiles / (sms * waves) >= 90 {
        tiles
    } else {
        sms
    };
    Plan {
        tiles,
        nb: k / QK as i64,
        ctas,
    }
}

/// Column warps of a CTA and column groups of a warp for `n` columns: up to 8 groups on one, more
/// on two.
fn split(n: i64) -> (i64, i64) {
    let groups = (n + GROUP - 1) / GROUP;
    let warps = if groups > 8 { 2 } else { 1 };
    (warps, (groups + warps - 1) / warps)
}

/// Bytes of the quantized input of `n` columns of `k` values.
pub fn quant_bytes(k: i64, n: i64) -> usize {
    let (warps, groups) = split(n);
    (k as usize / QK) * (warps * groups) as usize * GROUP_BYTES
}

/// Whether `w @ x` takes the op: switched on, a 12.x GPU, inside stage graphs (between ggml's
/// CUDA graphs each op would split one), a weight in one GPU's memory, [`fits`],
/// [`faster`].
pub fn takes(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    ON.load(Ordering::Relaxed)
        && cfg!(feature = "cuda")
        && fits(w, x)
        && faster(w.ne()[0], w.ne()[1], x.ne()[1])
        && crate::ggml::stage_graph::enabled()
        && !w.is_host()
        && !w.is_meta()
        && gpu_sms(w) > 0
}

/// `w`'s GPU's SMs where the op runs on it (compute capability 12.x), else 0.
fn gpu_sms(w: Tensor<'_>) -> i64 {
    match crate::model::q8_mmq::gpu_for(w) {
        (sms, false) => sms as i64,
        _ => 0,
    }
}

/// Whether the op computes `w @ x`: a Q4_K matrix `[k, rows]` with 16-byte aligned rows and an
/// F32 `x` `[k, n]` of [`MIN_COLS`] to [`MAX_COLS`] columns, 16-byte aligned too.
pub fn fits(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    let [k, rows, w2, w3] = w.ne();
    let [xk, n, x2, x3] = x.ne();
    let (wnb, xnb) = (w.nb(), x.nb());
    w.ty() == types::Q4_K
        && x.ty() == types::F32
        && (w2, w3, x2, x3) == (1, 1, 1, 1)
        && k > 0
        && k % QK as i64 == 0
        && xk == k
        && (1..1 << 24).contains(&rows)
        && (MIN_COLS..=MAX_COLS).contains(&n)
        && wnb[0] == BLOCK_BYTES
        && wnb[1].is_multiple_of(16)
        && wnb[1] >= k as usize / QK * BLOCK_BYTES
        && xnb[0] == 4
        && xnb[1].is_multiple_of(16)
        && (rows + TILE_ROWS) / TILE_ROWS * (k / QK as i64) < 1 << 30
        && quant_bytes(k, n) <= MAX_QUANT_BYTES
}

/// `w @ x` (F32 `[rows, n]`, ggml's `mul_mat`'s shape and bits) for operands [`takes`] takes.
pub fn mul_mat<'a>(ctx: &'a Context, w: Tensor<'a>, x: Tensor<'a>) -> Tensor<'a> {
    let sms = gpu_sms(w);
    let v = variant(w.ne()[0], w.ne()[1], x.ne()[1], sms);
    mul_mat_as(ctx, w, x, sms, v)
}

/// [`mul_mat`] on ggml's grid for a GPU with `sms` SMs, run as `v` (tests, the check).
pub fn mul_mat_as<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    sms: i64,
    v: Variant,
) -> Tensor<'a> {
    assert!(
        fits(w, x) && sms > 0 && v.runs(x.ne()[1]),
        "q4k_mmq: w {:?}, x {:?}, {v:?}",
        w.ne(),
        x.ne()
    );
    ctx.external_with(
        &Q4K_MMQ,
        types::F32,
        [w.ne()[1], x.ne()[1], 1, 1],
        &[x, w],
        &[
            sms as i32,
            v.warps as i32,
            v.stages as i32,
            v.ahead,
            v.rows as i32,
        ],
    )
}

/// Whether the op's node `nodes[at]` quantizes its input: not where the op's node before it in
/// `nodes` (the graph's order, in which they run on one stream, directly or captured) read the
/// same input, whose blocks are then still in the stream's scratch.
///
/// # Safety
/// Every pointer of `nodes` is a valid tensor; `nodes[at]` is a node of the op.
pub unsafe fn quant_run(nodes: &[*mut ffi::ggml_tensor], at: usize) -> bool {
    // SAFETY: the caller's.
    unsafe {
        let x = (*nodes[at]).src[0];
        !nodes[..at]
            .iter()
            .rev()
            .find(|&&n| is_ours(n))
            .is_some_and(|&n| (*n).src[0] == x)
    }
}

/// Whether `node` is one of the op's.
///
/// # Safety
/// `node` is a valid tensor.
unsafe fn is_ours(node: *const ffi::ggml_tensor) -> bool {
    // SAFETY: the caller's.
    unsafe { crate::ggml::op_of(node).is_some_and(|o| std::ptr::eq(o, &Q4K_MMQ)) }
}

/// An F32 rounded to F16 and back.
fn f16(v: f32) -> f32 {
    // SAFETY: plain conversions.
    unsafe { ffi::ggml_fp16_to_fp32(ffi::ggml_fp32_to_fp16(v)) }
}

/// A 32-value block quantized as `quantize_mmq_q8_1` does for a Q4_K weight: the values, the
/// scale and the sum of the inputs as F16.
fn quantize_block(x: &[f32]) -> ([i32; 32], f32, f32) {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    // The GPU's order of the sum: 4 values a thread, then the xor shuffles of 4, 2, 1.
    let mut s: [f32; 8] = std::array::from_fn(|i| x[4 * i..4 * i + 4].iter().sum());
    for o in [4, 2, 1] {
        s = std::array::from_fn(|i| s[i] + s[i ^ o]);
    }
    let d_inv = 127.0 / amax;
    // NaN (an all-zero block) converts to 0, as on the GPU.
    let q = std::array::from_fn(|i| (x[i] * d_inv).round() as i32);
    (q, f16(1.0 / d_inv), f16(s[0]))
}

/// The sub-block `s` of a Q4_K block: its values and its `(scale, -min)` as F16.
fn sub_block(b: &[u8], s: usize) -> ([i32; 32], f32, f32) {
    let half = |i: usize| {
        // SAFETY: a plain conversion.
        unsafe { ffi::ggml_fp16_to_fp32(u16::from_le_bytes([b[i], b[i + 1]])) }
    };
    let sc = &b[4..16];
    let six = |lo: usize| {
        if s < 4 {
            sc[lo + s] & 0x3F
        } else {
            let nib = sc[8 + s - 4] >> if lo == 0 { 0 } else { 4 };
            (nib & 0x0F) | ((sc[lo + s - 4] & 0xC0) >> 2)
        }
    };
    let q = std::array::from_fn(|i| {
        let v = b[16 + 32 * (s / 2) + i];
        (if s.is_multiple_of(2) { v & 0xF } else { v >> 4 }) as i32
    });
    (
        q,
        f16(half(0) * six(0) as f32),
        f16(-half(2) * six(4) as f32),
    )
}

unsafe fn cpu_q4k_mmq(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat`, host tensors.
    unsafe {
        let (x, w) = (&*dst.src[0], &*dst.src[1]);
        let (k, n, rows) = (x.ne[0] as usize, x.ne[1] as usize, w.ne[1] as usize);
        let sms = crate::ggml::external_params(dst)[0] as i64;
        let p = plan(rows as i64, k as i64, sms);
        let cols: Vec<Vec<([i32; 32], f32, f32)>> = (0..n)
            .map(|c| {
                let col = (x.data as *const u8).add(c * x.nb[1]) as *const f32;
                std::slice::from_raw_parts(col, k)
                    .chunks(32)
                    .map(quantize_block)
                    .collect()
            })
            .collect();
        let out = dst.data as *mut f32;
        for r in (ith..rows).step_by(nth) {
            let row = std::slice::from_raw_parts(
                (w.data as *const u8).add(r * w.nb[1]),
                k / QK * BLOCK_BYTES,
            );
            let subs: Vec<_> = row
                .chunks(BLOCK_BYTES)
                .flat_map(|b| (0..8).map(move |s| sub_block(b, s)))
                .collect();
            let pieces = p.pieces(r as i64 / TILE_ROWS);
            for (c, col) in cols.iter().enumerate() {
                let sum = |&(a, b): &(i64, i64)| {
                    (a as usize * 8..b as usize * 8).fold(0f32, |acc, i| {
                        let ((qa, da, ma), (qb, db, sb)) = (&subs[i], &col[i]);
                        let dot: i32 = qa.iter().zip(qb).map(|(a, b)| a * b).sum();
                        ma.mul_add(*sb, (da * db).mul_add(dot as f32, acc))
                    })
                };
                let (last, rest) = pieces.split_last().expect("a tile has pieces");
                let mut v = sum(last);
                if !rest.is_empty() {
                    v += rest.iter().rev().fold(0f32, |s, p| s + sum(p));
                }
                *out.add(c * rows + r) = v;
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

    /// `legion_q4k_mmq` of `src/cuda/q4k_mmq.cu`.
    #[repr(C)]
    struct Params {
        w: *const c_void,
        x: *const f32,
        y: *mut c_void,
        dst: *mut f32,
        w_ld: i64,
        x_ld: i64,
        nb: i32,
        n: i32,
        rows: i32,
        tiles: i32,
        ctas: i32,
        ahead: i32,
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
        id: c_int,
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
    const ATTR_PROGRAMMATIC_STREAM_SERIALIZATION: c_int = 6;

    /// Kernels of the table: the quantization, 3 column group counts per ring depth of the 16-row
    /// warps, then 10 widths per row count of the larger CTAs.
    const KERNELS: usize = 42;

    unsafe extern "C" {
        static legion_q4k_mmq_kernels: [*const c_void; KERNELS];
        fn cudaLaunchKernelExC(
            config: *const LaunchConfig,
            func: *const c_void,
            args: *mut *mut c_void,
        ) -> c_int;
        fn cudaGetDevice(device: *mut c_int) -> c_int;
        fn cudaFuncSetAttribute(func: *const c_void, attr: c_int, value: c_int) -> c_int;
        fn cudaGetLastError() -> c_int;
    }

    const FUNC_ATTR_MAX_DYNAMIC_SHARED: c_int = 8;

    /// Devices the shared-memory cache covers.
    const DEVICES: usize = 64;

    /// Each device's shared-memory opt-in of each kernel: 0 not yet, 1 done, -1 refused.
    static SMEM: [[AtomicI8; KERNELS]; DEVICES] =
        [const { [const { AtomicI8::new(0) }; KERNELS] }; DEVICES];

    fn opt_in(dev: c_int, kernel: usize, bytes: usize) -> Result<(), String> {
        let slot = &SMEM[dev as usize][kernel];
        let mut state = slot.load(Ordering::Relaxed);
        if state == 0 {
            // SAFETY: a kernel of the table and its shared memory size.
            state = unsafe {
                if cudaFuncSetAttribute(
                    legion_q4k_mmq_kernels[kernel],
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
            return Err(format!("q4k_mmq: {bytes} bytes of shared memory"));
        }
        Ok(())
    }

    /// The quantized input of each (device, stream), allocated on first use at the most any node
    /// takes and kept: graphs captured with the pointer replay it.
    static SCRATCH: Mutex<Option<HashMap<(c_int, usize), usize>>> = Mutex::new(None);

    fn scratch(dev: c_int, stream: *mut c_void) -> Result<*mut c_void, String> {
        let mut map = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        if let Some(&p) = map.get(&(dev, stream as usize)) {
            return Ok(p as *mut c_void);
        }
        // SAFETY: a plain allocation on the current device (a relaxed capture allows it): VRAM,
        // or host memory when VRAM is short (#1194).
        let p = unsafe { crate::model::core::scratch_mem::alloc(MAX_QUANT_BYTES, "q4k_mmq") }?;
        map.insert((dev, stream as usize), p as usize);
        Ok(p as *mut c_void)
    }

    fn launch(
        kernel: usize,
        grid: [i64; 2],
        threads: u32,
        shared: usize,
        p: &mut Params,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let mut argv = [(p as *mut Params).cast::<c_void>()];
        let grid = Dim3 {
            x: grid[0] as u32,
            y: grid[1] as u32,
            z: 1,
        };
        let block = Dim3 {
            x: threads,
            y: 1,
            z: 1,
        };
        let mut attr = LaunchAttribute {
            id: ATTR_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0; 4],
            val: [0; 16],
        };
        attr.val[0] = 1;
        let config = LaunchConfig {
            grid,
            block,
            dynamic_smem: shared,
            stream,
            attrs: &mut attr,
            num_attrs: 1,
        };
        // SAFETY: a kernel of the table taking `legion_q4k_mmq` by value, from the launch's copy
        // of `p`; its pointers are device memory of the stream's device. Both kernels wait for
        // the kernel ahead before they touch memory a kernel writes.
        match unsafe {
            cudaLaunchKernelExC(&config, legion_q4k_mmq_kernels[kernel], argv.as_mut_ptr())
        } {
            0 => Ok(()),
            e => Err(format!("q4k_mmq: CUDA error {e}")),
        }
    }

    /// [`quant_run`] for `dst` in the graph being computed; a node outside one quantizes.
    ///
    /// # Safety
    /// `dst` is a node of the op.
    unsafe fn quantizes(dst: &ffi::ggml_tensor) -> bool {
        let g = crate::ggml::current_cuda_graph();
        if g.is_null() {
            return true;
        }
        // SAFETY: the graph's node array holds `n` valid tensor pointers.
        unsafe {
            let n = ffi::ggml_graph_n_nodes(g) as usize;
            let nodes = std::slice::from_raw_parts(ffi::ggml_graph_nodes(g), n);
            nodes
                .iter()
                .position(|&t| std::ptr::eq(t, dst))
                .is_none_or(|at| quant_run(nodes, at))
        }
    }

    pub(super) unsafe fn q4k_mmq(
        dst: &ffi::ggml_tensor,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // SAFETY: a node made by `mul_mat` (its shapes passed `fits`), device tensors of the
        // stream's device, the current one.
        unsafe {
            let (x, w) = (&*dst.src[0], &*dst.src[1]);
            let mut dev: c_int = 0;
            if cudaGetDevice(&mut dev) != 0 || !(0..DEVICES as c_int).contains(&dev) {
                return Err("q4k_mmq: no current device".into());
            }
            if !(w.data as usize).is_multiple_of(16) || !(x.data as usize).is_multiple_of(16) {
                return Err("q4k_mmq: operands not 16-byte aligned".into());
            }
            let (k, n, rows) = (x.ne[0], x.ne[1], w.ne[1]);
            let params = crate::ggml::external_params(dst);
            let p = plan(rows, k, params[0] as i64);
            let mut a = Params {
                w: w.data as *const c_void,
                x: x.data as *const f32,
                y: scratch(dev, stream)?,
                dst: dst.data as *mut f32,
                w_ld: w.nb[1] as i64,
                x_ld: (x.nb[1] / 4) as i64,
                nb: p.nb as i32,
                n: n as i32,
                rows: rows as i32,
                tiles: p.tiles as i32,
                ctas: p.ctas as i32,
                ahead: params[3],
            };
            let (col_warps, groups) = split(n);
            if quantizes(dst) {
                let grid = [col_warps * groups * GROUP, (k + 511) / 512];
                launch(0, grid, 128, 0, &mut a, stream)?;
            }
            let (ctas, stages, row) = (params[1] as i64, params[2] as usize, params[4] as i64);
            let (kernel, threads, smem) = if row == 16 {
                (
                    1 + 3 * (stages - STAGES.start()) + groups as usize - 2,
                    32,
                    stages * 16 * BLOCK_BYTES,
                )
            } else {
                let width = match (col_warps, row) {
                    (1, 64) => groups - 3,
                    (1, _) => groups + 3,
                    _ => groups + 7,
                };
                let threads = row * col_warps;
                // A stage: 5 int4 a row, 72 a column group. After the ring a float per output,
                // for the pieces of a split tile.
                let stage = (row * 5 + col_warps * groups * 72) * 16;
                (
                    10 + 16 * (stages - 2) + width as usize,
                    threads,
                    stages * stage as usize + (threads * 8 * groups * 4) as usize,
                )
            };
            opt_in(dev, kernel, smem)?;
            let grid = [((rows + row - 1) / row).min(params[0] as i64 * ctas), 1];
            launch(kernel, grid, threads as u32, smem, &mut a, stream)
        }
    }
}
