//! NemoChonk's routed experts in small steps on CUDA (decode and MTP verify steps of up to
//! [`MAX_TOKENS`] tokens): `down · act(up · x)` for every (token, expert) pair as two external
//! ops ([`crate::ggml::ExternalOp`], kernels in `src/cuda/nc_experts.cu`) instead of ggml's
//! seven nodes (two `mul_mat_id`s, each quantizing its input, and the soft-clamped squared
//! ReLU's softcap, relu and sqr).
//!
//! - `nc_expert_up`: per (pair, 32 up rows), the expert's rows read once into shared memory with
//!   all their loads in flight, the token's activations quantized to Q8_1, the dot products,
//!   `relu(tanh(x / c) · c)²` and the 32 results quantized to one Q8_1 block, the down op's input.
//! - `nc_expert_down`: per (pair, 8 down rows), the same tile read and the dot products against
//!   those blocks.
//!
//! The same bits as ggml's chain: activations quantized as ggml's `quantize_q8_1` does, ggml's
//! MXFP4 x Q8_1 dot products, added in the order of ggml's `mul_mat_vec_q` (one token) or
//! `mul_mat_vec_q_moe` (2 to 8 tokens), which ggml-cuda runs for these `mul_mat_id`s on a V100,
//! and the activation as ggml's softcap / relu / sqr kernels compute it (both built with
//! `--use_fast_math`). Bigger steps keep ggml's nodes (its MMQ adds in another order).
//!
//! The experts may be a tiered tensor ([`crate::residency::experts`]: VRAM cache slots, then
//! host experts the GPU reads in place) with remapped ids. On by default where it fits (CUDA,
//! MXFP4 stacks of the shapes the kernels take); `legion serve --nc-experts-ggml` keeps ggml's
//! nodes. The CPU implementation is a plain reference (dequantized weights, its own block
//! format between the two ops), for tests of the wiring.

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

#[cfg(test)]
mod tests;

static UP: ExternalOp = ExternalOp {
    name: "nc_expert_up",
    cpu: cpu_up,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_up),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static DOWN: ExternalOp = ExternalOp {
    name: "nc_expert_down",
    cpu: cpu_down,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_down),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Most tokens of a step the ops take: ggml-cuda's MMVQ bound for `mul_mat_id` on a V100
/// (`MMVQ_MAX_BATCH_SIZE`), whose sums they reproduce.
pub const MAX_TOKENS: i64 = 8;

/// Values per Q8_1 block, and up rows per up CTA.
const QK: i64 = 32;
/// Bytes of a Q8_1 block (`block_q8_1`: two halves, 32 int8).
const Q8_1_BYTES: i64 = 36;
/// Bytes of an MXFP4 block of 32 values.
const MXFP4_BYTES: i64 = 17;
/// Down rows per CTA.
const DOWN_ROWS: i64 = 8;
/// Shared memory a CTA may take without opting in (48 KiB).
const SMEM_MAX: i64 = 48 << 10;

/// Shared memory of an up CTA: `k / 32` Q8_1 blocks of x (to 16 bytes), then 32 rows of `nb1`.
fn up_shared(k: i64, nb1: i64) -> i64 {
    (k / QK * Q8_1_BYTES + 15) / 16 * 16 + QK * nb1
}

static CUDA: AtomicBool = AtomicBool::new(false);
static OFF: AtomicBool = AtomicBool::new(false);

/// Whether graphs built from now on run on CUDA (the engine sets it at load): the ops are only
/// a reference on the CPU, whose graphs keep ggml's nodes.
pub fn set_cuda(on: bool) {
    CUDA.store(on, Ordering::Relaxed);
}

/// `legion serve --nc-experts-ggml`: graphs built from now on keep ggml's nodes (`true`).
pub fn set_ggml(on: bool) {
    OFF.store(on, Ordering::Relaxed);
}

fn on() -> bool {
    on_cuda() && !OFF.load(Ordering::Relaxed)
}

/// Whether graphs built from now on run on CUDA ([`set_cuda`]).
pub(super) fn on_cuda() -> bool {
    CUDA.load(Ordering::Relaxed)
}

/// Whether the ops take `up` and `down` (`[k, rows, n_expert]` each) for `x` (F32 `[k_up, 1,
/// n]`) and `ids` (I32 `[used, n]`), whatever the switches: MXFP4 stacks of chained shapes, rows
/// that make whole 16-byte tiles, tiles within [`SMEM_MAX`], at most [`MAX_TOKENS`] tokens.
pub fn shapes_fit(up: Tensor<'_>, down: Tensor<'_>, x: Tensor<'_>, ids: Tensor<'_>) -> bool {
    let (un, dn, xn, idn) = (up.ne(), down.ne(), x.ne(), ids.ne());
    let stack = |w: Tensor<'_>, rows_per_cta: i64| {
        let nb1 = w.nb()[1] as i64;
        w.ty() == types::MXFP4
            && w.ne()[0] % QK == 0
            && nb1 == w.ne()[0] / QK * MXFP4_BYTES
            && w.nb()[2] as i64 == nb1 * w.ne()[1]
            && w.nb()[2] % 16 == 0
            && (rows_per_cta * nb1) % 16 == 0
            && w.ne()[1] % rows_per_cta == 0
    };
    let up_smem = up_shared(un[0], up.nb()[1] as i64);
    let down_smem = DOWN_ROWS * down.nb()[1] as i64;
    stack(up, QK)
        && stack(down, DOWN_ROWS)
        && dn[0] == un[1]
        && dn[2] == un[2]
        && up_smem <= SMEM_MAX
        && down_smem <= SMEM_MAX
        && x.ty() == types::F32
        && x.nb()[0] == 4
        && xn[0] == un[0]
        && xn[1] == 1
        && xn[2] == idn[1]
        && xn[3] == 1
        && ids.ty() == types::I32
        && ids.nb()[0] == 4
        && (1..=MAX_TOKENS).contains(&idn[1])
}

/// Whether graphs built from now on run these experts through the ops ([`shapes_fit`], on
/// CUDA, without `--nc-experts-ggml`).
pub fn takes(up: Tensor<'_>, down: Tensor<'_>, x: Tensor<'_>, ids: Tensor<'_>) -> bool {
    on() && shapes_fit(up, down, x, ids)
}

/// `down · act(up · x)` per (token, expert) pair, F32 `[down rows, used, n]`, with the soft
/// clamp `cap` (`relu(cap · tanh(v / cap))²`; none for `cap <= 0`). Call where [`takes`]; ids
/// that are a view (the router's top-k) are copied contiguous first.
pub fn routed<'a>(
    ctx: &'a Context,
    up: Tensor<'a>,
    down: Tensor<'a>,
    x: Tensor<'a>,
    ids: Tensor<'a>,
    cap: f32,
) -> Tensor<'a> {
    let [used, n, ..] = ids.ne();
    let ids = if ids.is_contiguous() {
        ids
    } else {
        ctx.cont(ids)
    };
    let rows = up.ne()[1];
    // As the graph's `scale(x, 1 / c)` computes its factor.
    let scale = if cap > 0.0 { 1.0 / cap } else { 1.0 };
    let actq = ctx.external_with(
        &UP,
        types::I8,
        [rows / QK * Q8_1_BYTES, used * n, 1, 1],
        &[up, x, ids],
        &[cap.to_bits() as i32, scale.to_bits() as i32],
    );
    ctx.external(
        &DOWN,
        types::F32,
        [down.ne()[1], used, n, 1],
        &[down, actq, ids],
    )
}

/// Expert `id`'s row `r` of stack `w` as F32 (host memory).
///
/// # Safety
/// `w` is a host tensor and `id`, `r` are in bounds.
unsafe fn row_f32(w: &ffi::ggml_tensor, id: usize, r: usize) -> Vec<f32> {
    let k = w.ne[0] as usize;
    // SAFETY: the row's bytes, in bounds by the caller.
    let bytes = unsafe {
        std::slice::from_raw_parts(
            (w.data as *const u8).add(id * w.nb[2] + r * w.nb[1]),
            w.nb[1],
        )
    };
    crate::ggml::dequantize(w.type_, bytes, k)
}

/// The CPU block format between the ops: the scale as F32 (where `block_q8_1` keeps two halves),
/// then 32 int8.
fn cpu_quantize(v: &[f32], out: &mut [u8]) {
    let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    let d = amax / 127.0;
    out[..4].copy_from_slice(&d.to_ne_bytes());
    for (i, x) in v.iter().enumerate() {
        let q = if amax == 0.0 {
            0
        } else {
            (x / d).round() as i8
        };
        out[4 + i] = q as u8;
    }
}

unsafe fn cpu_up(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `routed`, host tensors.
    unsafe {
        let (w, x, ids) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let params = crate::ggml::external_params(dst);
        let cap = f32::from_bits(params[0] as u32);
        let scale = f32::from_bits(params[1] as u32);
        let (k, rows) = (w.ne[0] as usize, w.ne[1] as usize);
        let used = ids.ne[0] as usize;
        let pairs = used * ids.ne[1] as usize;
        for pair in (ith..pairs).step_by(nth) {
            let t = pair / used;
            let id = *(ids.data as *const i32).add(pair) as usize;
            let xs =
                std::slice::from_raw_parts((x.data as *const u8).add(t * x.nb[2]) as *const f32, k);
            let act: Vec<f32> = (0..rows)
                .map(|r| {
                    let v: f32 = row_f32(w, id, r).iter().zip(xs).map(|(a, b)| a * b).sum();
                    let v = if cap > 0.0 {
                        (scale * v).tanh() * cap
                    } else {
                        v
                    };
                    let v = v.max(0.0);
                    v * v
                })
                .collect();
            let out = std::slice::from_raw_parts_mut(
                (dst.data as *mut u8).add(pair * dst.nb[1]),
                dst.ne[0] as usize,
            );
            for (b, chunk) in act.chunks(QK as usize).enumerate() {
                let at = b * Q8_1_BYTES as usize;
                cpu_quantize(chunk, &mut out[at..at + Q8_1_BYTES as usize]);
            }
        }
    }
}

unsafe fn cpu_down(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `routed`, host tensors.
    unsafe {
        let (w, actq, ids) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let (k, rows) = (w.ne[0] as usize, w.ne[1] as usize);
        let used = ids.ne[0] as usize;
        let pairs = used * ids.ne[1] as usize;
        for pair in (ith..pairs).step_by(nth) {
            let id = *(ids.data as *const i32).add(pair) as usize;
            let blocks = std::slice::from_raw_parts(
                (actq.data as *const u8).add(pair * actq.nb[1]),
                actq.ne[0] as usize,
            );
            let act: Vec<f32> = blocks
                .chunks(Q8_1_BYTES as usize)
                .flat_map(|b| {
                    let d = f32::from_ne_bytes(b[..4].try_into().unwrap());
                    b[4..].iter().map(move |&q| q as i8 as f32 * d)
                })
                .collect();
            debug_assert_eq!(act.len(), k);
            let out = (dst.data as *mut f32).add(pair * rows);
            for r in 0..rows {
                *out.add(r) = row_f32(w, id, r).iter().zip(&act).map(|(a, b)| a * b).sum();
            }
        }
    }
}

/// `legion_nc_up` (`src/cuda/nc_experts.cu`).
#[cfg(feature = "cuda")]
#[repr(C)]
struct Up {
    w: *const u8,
    x: *const f32,
    ids: *const i32,
    actq: *mut u8,
    nb1: i64,
    nb2: i64,
    x_ld: i64,
    k: i32,
    rows: i32,
    used: i32,
    n: i32,
    scale: f32,
    cap: f32,
}

/// `legion_nc_down` (`src/cuda/nc_experts.cu`).
#[cfg(feature = "cuda")]
#[repr(C)]
struct Down {
    w: *const u8,
    actq: *const u8,
    ids: *const i32,
    dst: *mut f32,
    nb1: i64,
    nb2: i64,
    k: i32,
    rows: i32,
    used: i32,
    n: i32,
}

/// `dim3`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Dim3 {
    x: u32,
    y: u32,
    z: u32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    static legion_nc_up_one: *const c_void;
    static legion_nc_up_few: *const c_void;
    static legion_nc_down_one: *const c_void;
    static legion_nc_down_few: *const c_void;
    fn cudaLaunchKernel(
        func: *const c_void,
        grid: Dim3,
        block: Dim3,
        args: *mut *mut c_void,
        shared: usize,
        stream: *mut c_void,
    ) -> i32;
}

/// Threads per CTA.
#[cfg(feature = "cuda")]
const THREADS: u32 = 128;

#[cfg(feature = "cuda")]
unsafe fn launch(
    name: &str,
    func: *const c_void,
    grid: (i64, i64),
    shared: i64,
    arg: *mut c_void,
    stream: *mut c_void,
) -> Result<(), String> {
    let grid = Dim3 {
        x: grid.0 as u32,
        y: grid.1 as u32,
        z: 1,
    };
    let block = Dim3 {
        x: THREADS,
        y: 1,
        z: 1,
    };
    let mut args = [arg];
    // SAFETY: the caller's kernel and its parameter block.
    match unsafe {
        cudaLaunchKernel(
            func,
            grid,
            block,
            args.as_mut_ptr(),
            shared as usize,
            stream,
        )
    } {
        0 => Ok(()),
        e => Err(format!("{name}: CUDA error {e}")),
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_up(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `routed`; device tensors (or host memory the GPU reads in place).
    unsafe {
        let (w, x, ids) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let params = crate::ggml::external_params(dst);
        let (k, rows) = (w.ne[0], w.ne[1]);
        let (used, n) = (ids.ne[0], ids.ne[1]);
        let mut p = Up {
            w: w.data as *const u8,
            x: x.data as *const f32,
            ids: ids.data as *const i32,
            actq: dst.data as *mut u8,
            nb1: w.nb[1] as i64,
            nb2: w.nb[2] as i64,
            x_ld: x.nb[2] as i64 / 4,
            k: k as i32,
            rows: rows as i32,
            used: used as i32,
            n: n as i32,
            scale: f32::from_bits(params[1] as u32),
            cap: f32::from_bits(params[0] as u32),
        };
        let shared = up_shared(k, w.nb[1] as i64);
        let func = if n == 1 {
            legion_nc_up_one
        } else {
            legion_nc_up_few
        };
        launch(
            UP.name,
            func,
            (rows / QK, used * n),
            shared,
            (&raw mut p).cast(),
            stream,
        )
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_down(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `routed`; device tensors (or host memory the GPU reads in place).
    unsafe {
        let (w, actq, ids) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let (k, rows) = (w.ne[0], w.ne[1]);
        let (used, n) = (ids.ne[0], ids.ne[1]);
        let mut p = Down {
            w: w.data as *const u8,
            actq: actq.data as *const u8,
            ids: ids.data as *const i32,
            dst: dst.data as *mut f32,
            nb1: w.nb[1] as i64,
            nb2: w.nb[2] as i64,
            k: k as i32,
            rows: rows as i32,
            used: used as i32,
            n: n as i32,
        };
        let func = if n == 1 {
            legion_nc_down_one
        } else {
            legion_nc_down_few
        };
        launch(
            DOWN.name,
            func,
            (rows / DOWN_ROWS, used * n),
            DOWN_ROWS * w.nb[1] as i64,
            (&raw mut p).cast(),
            stream,
        )
    }
}
