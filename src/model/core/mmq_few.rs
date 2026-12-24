//! Few-row MMQ for routed experts (#1414): `mul_mat_id` of MXFP4, Q8_0 and Q4_K expert stacks for
//! steps of a few tokens (multi-sequence decode, up to [`MAX_TOKENS`]) on int8 tensor cores, as an
//! external op running `src/cuda/mmq_few.cu` in place of ggml-cuda's MMVQ / MMQ.
//!
//! A port of llama.cpp's few-row MMQ (`ggml/src/ggml-cuda/mmq-few.cu`, MIT; ggml-org/llama.cpp#31533
//! and #32065 by anujj, MXFP4 in #34768 by Ryn Wang), which Legion's vendored ggml predates: the
//! activations quantized to Q8_1 straight into the MMA's fragment layout, grouped per expert in
//! groups of up to 8 tokens, and each (expert, group) multiplied with `m16n8k32` int8 MMAs over raw
//! weight rows that each warp streams through its own `cp.async` ring. ggml's MMQ instead runs
//! tiles of at least as many columns as the step has tokens per expert, and on Blackwell quantizes
//! the activations of MXFP4 matmuls to FP4. See the kernel file for the layout and the order of
//! the sums.
//!
//! Opt-in (`legion serve --expert-mmq-few`, [`set_mmq_few`]) on compute capability 8.0+ GPUs
//! ([`set_gpu`]; a V100 has no int8 MMA, it stays on ggml): the outputs are not ggml's bits, so the
//! greedy text of the steps it takes changes. The fewest tokens it takes: on a GB10 4 for MXFP4
//! (`legion mmq-few-bench` on NemoChonk's experts: 2-7% faster than ggml's MMVQ at 4 tokens, 9-19%
//! at 8, even at 2; llama.cpp's own table starts at 8 there) and 2 for Q8_0 / Q4_K (llama.cpp's);
//! on other sm_80+ GPUs 9 (after MMVQ, as llama.cpp). The CPU implementation is a plain f32 reference, for tests of the
//! wiring; `legion mmq-few-bench` checks and times the op against ggml on the GPU.
//!
//! The node has `mul_mat_id`'s shape and sources (weights, activations, ids) and nothing else:
//! the plan and the quantized activations go to a scratch buffer of the GPU outside the graphs
//! ([`SCRATCH_BYTES`] per device and stream), as [`super::mmq_ids`] does (#814).

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

pub mod bench;
#[cfg(test)]
mod tests;

static MMQ_FEW: ExternalOp = ExternalOp {
    name: "mmq_few",
    cpu: cpu_mmq_few,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_mmq_few),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static MMQ_FEW_DENSE: ExternalOp = ExternalOp {
    name: "mmq_few_dense",
    cpu: cpu_mmq_few_dense,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_mmq_few_dense),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Most tokens of a step the op takes (llama.cpp's three column groups of 8).
pub const MAX_TOKENS: i64 = 24;

/// Bytes of a scratch buffer (one per device and stream): the plan and the quantized
/// activations of the widest step the op takes ([`scratch_layout`]; 8.9 MB for NemoChonk's down
/// projection at 24 tokens). Bigger steps stay on ggml.
pub(crate) const SCRATCH_BYTES: usize = 16 << 20;

/// Shared memory of the quantize kernel's plan, at most (the default 48 KB a CTA).
const PLAN_SMEM_MAX: usize = 48 << 10;

/// Activation fragments per 256 values and pair, in 16-byte words (the kernel's `Q8_1_INT4`).
const Q8_1_INT4: usize = 4 * 32 + 4 * 4;
/// Columns of a pair and its ints: expert, count, entries.
const NCOLS: usize = 8;
const PAIR_INTS: usize = 2 + NCOLS;

static ON: AtomicBool = AtomicBool::new(false);
static DENSE_ON: AtomicBool = AtomicBool::new(false);
static GPU: AtomicU8 = AtomicU8::new(GPU_NONE);

/// [`GPU`]: no GPU the op runs on (no int8 MMA, or not known) ...
const GPU_NONE: u8 = 0;
/// ... a compute capability 12.x GPU (GB10, RTX 50), tuned as llama.cpp's DGX Spark table ...
const GPU_GB10: u8 = 1;
/// ... another sm_80+ GPU.
const GPU_MMA: u8 = 2;

/// Whether graphs built from now on take the op where it fits (`legion serve --expert-mmq-few`) or
/// ggml's matmuls (the default).
pub fn set_mmq_few(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Whether graphs built from now on take the op for plain Q8_0 matmuls of a few columns
/// ([`dense_usable`], `legion serve --dense-mmq-few`) or ggml's MMVQ / MMQ (the default).
pub fn set_dense_mmq_few(on: bool) {
    DENSE_ON.store(on, Ordering::Relaxed);
}

/// The engine's GPU (`cc`: compute capability).
pub fn set_gpu(cc: Option<(i32, i32)>) {
    GPU.store(class_for(cc), Ordering::Relaxed);
}

fn class_for(cc: Option<(i32, i32)>) -> u8 {
    match cc {
        Some((12, _)) => GPU_GB10,
        Some((m, _)) if m >= 8 => GPU_MMA,
        _ => GPU_NONE,
    }
}

/// The class of device `dev` (the weight's), asked per device (#1201); the engine's where `dev` is
/// unknown.
fn class_on(dev: Option<usize>) -> u8 {
    crate::hw::per_device::pick_by(
        dev,
        GPU.load(Ordering::Relaxed),
        class_for,
        crate::hw::per_device::cc,
    )
}

/// The fewest tokens the op takes for weights of type `ty` on a GPU of class `class` (llama.cpp's
/// `ggml_cuda_mmq_few_min_ncols` for MUL_MAT_ID, but MXFP4 on a GB10 from 4), 0: none.
fn min_tokens(ty: ffi::ggml_type, class: u8) -> i64 {
    match class {
        GPU_GB10 if ty == types::MXFP4 => 4,
        GPU_GB10 => 2,
        GPU_MMA => 9,
        _ => 0,
    }
}

/// Whether the op takes `mul_mat_id(w, x, ids)`: switched on, the experts on an sm_80+ GPU, a step
/// of at least the type's fewest tokens ([`min_tokens`]) and [`fits_shape`].
pub fn usable(w: Tensor<'_>, x: Tensor<'_>, ids: Tensor<'_>) -> bool {
    if !ON.load(Ordering::Relaxed) || !cfg!(feature = "cuda") || !fits_shape(w, x, ids) {
        return false;
    }
    let min = min_tokens(w.ty(), class_on(w.cuda_device()));
    min > 0 && x.ne()[2] >= min
}

/// Whether the op can compute `mul_mat_id(w, x, ids)`: an MXFP4, Q8_0 or Q4_K expert stack in one
/// device's memory (rows of a multiple of 256 values, 4-byte aligned rows and 16-byte aligned
/// experts), F32 activations shared by the slots (`[k, 1, n]`) or one per slot (`[k, n_used, n]`)
/// with 16-byte aligned rows, I32 ids `[n_used, n]`, 1 <= n <= [`MAX_TOKENS`], a scratch of at most
/// [`SCRATCH_BYTES`] and a plan in the quantize kernel's shared memory.
pub fn fits_shape(w: Tensor<'_>, x: Tensor<'_>, ids: Tensor<'_>) -> bool {
    let [k, rows, n_expert, w3] = w.ne();
    let [xk, n_x, n, x3] = x.ne();
    let [n_used, n_ids, i2, i3] = ids.ne();
    let wnb = w.nb();
    let xnb = x.nb();
    let ty = w.ty();
    if ty != types::MXFP4 && ty != types::Q8_0 && ty != types::Q4_K {
        return false;
    }
    k > 0
        && k % 256 == 0
        && xk == k
        && rows > 0
        && w3 == 1
        && x3 == 1
        && n_used > 0
        && (n_x == 1 || n_x == n_used)
        && n_ids == n
        && i2 == 1
        && i3 == 1
        && (1..=MAX_TOKENS).contains(&n)
        && (1..=4096).contains(&n_expert)
        && x.ty() == types::F32
        && ids.ty() == types::I32
        && xnb[0] == 4
        && xnb[1].is_multiple_of(16)
        && xnb[2].is_multiple_of(16)
        && wnb[1] == crate::ggml::row_size(ty, k as usize)
        && wnb[1].is_multiple_of(4)
        && wnb[2].is_multiple_of(16)
        && !w.is_host()
        && !w.is_meta()
        && scratch_layout(k as usize, n_used as usize, n as usize, n_expert as usize).1
            <= SCRATCH_BYTES
        && plan_smem(n_used as usize, n as usize, n_expert as usize) <= PLAN_SMEM_MAX
}

/// Bytes of the quantize kernel's plan: an expert per entry, a count and a first pair per expert.
fn plan_smem(n_used: usize, n: usize, n_expert: usize) -> usize {
    (n_used * n + 2 * n_expert + 1) * 4
}

/// The most pairs (an expert and up to [`NCOLS`] of its entries) a step of `n * n_used` entries
/// over `n_expert` experts can have: one per used expert plus one per further 8 entries.
pub(crate) fn npairs_max(n_used: usize, n: usize, n_expert: usize) -> usize {
    let entries = n_used * n;
    let used = n_expert.min(entries);
    used + (entries - used) / NCOLS
}

/// The scratch layout for a step: the offset of the quantized activations (after the pairs), the
/// total bytes and the pair count.
pub(crate) fn scratch_layout(
    k: usize,
    n_used: usize,
    n: usize,
    n_expert: usize,
) -> (usize, usize, usize) {
    let pairs = npairs_max(n_used, n, n_expert);
    let y_off = (pairs * PAIR_INTS * 4).next_multiple_of(256);
    (y_off, y_off + pairs * (k / 256) * Q8_1_INT4 * 16, pairs)
}

/// `mul_mat_id(w, x, ids)` (F32 `[rows, n_used, n]`) on the op; the caller checked [`usable`] (or
/// [`fits_shape`], to run it at any step size).
pub fn mul_mat_id<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    ids: Tensor<'a>,
) -> Tensor<'a> {
    let rows = w.ne()[1];
    let n = x.ne()[2];
    let n_used = ids.ne()[0];
    ctx.external_with(
        &MMQ_FEW,
        types::F32,
        [rows, n_used, n, 1],
        &[w, x, ids],
        &[0; ACT_PARAMS],
    )
}

/// The fewest columns the plain-matmul op takes on a GPU of class `class`: llama.cpp's
/// `ggml_cuda_mmq_few_min_ncols` for a Q8_0 MUL_MAT (2 on a GB10, 5 elsewhere), 0: none.
fn dense_min_tokens(class: u8) -> i64 {
    match class {
        GPU_GB10 => 2,
        GPU_MMA => 5,
        _ => 0,
    }
}

/// Whether the op takes the plain matmul `w @ x`: switched on (`--dense-mmq-few`), the weight on
/// an sm_80+ GPU, at least [`dense_min_tokens`] columns and [`fits_dense`].
pub fn dense_usable(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    DENSE_ON.load(Ordering::Relaxed)
        && cfg!(feature = "cuda")
        && dense_takes(class_on(w.cuda_device()), w, x)
}

/// [`dense_usable`] for a weight on a GPU of class `class`, the op switched on.
fn dense_takes(class: u8, w: Tensor<'_>, x: Tensor<'_>) -> bool {
    let min = dense_min_tokens(class);
    min > 0 && x.ne()[1] >= min && fits_dense(w, x)
}

/// Whether the op can compute the plain matmul `w @ x`: one Q8_0 weight `[k, rows]` in one
/// device's memory with contiguous rows of at least 8 units of 256 values (llama.cpp's bound: the
/// four warps split K), F32 `x` `[k, n]` with 16-byte aligned columns, 1 <= n <= [`MAX_TOKENS`].
pub fn fits_dense(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    let [k, rows, w2, w3] = w.ne();
    let [xk, n, x2, x3] = x.ne();
    let xnb = x.nb();
    w.ty() == types::Q8_0
        && k >= 8 * 256
        && k % 256 == 0
        && xk == k
        && rows > 0
        && w2 == 1
        && w3 == 1
        && x2 == 1
        && x3 == 1
        && (1..=MAX_TOKENS).contains(&n)
        && x.ty() == types::F32
        && xnb[0] == 4
        && xnb[1].is_multiple_of(16)
        && w.nb()[1] == crate::ggml::row_size(w.ty(), k as usize)
        && !w.is_host()
        && !w.is_meta()
        && dense_scratch_bytes(k as usize, n as usize) <= SCRATCH_BYTES
}

/// Bytes of the plain matmul's quantized activations: its column groups of 8, per unit.
fn dense_scratch_bytes(k: usize, n: usize) -> usize {
    n.div_ceil(NCOLS) * (k / 256) * Q8_1_INT4 * 16
}

/// `w @ x` (F32 `[rows, n]`) on the op; the caller checked [`dense_usable`] (or [`fits_dense`]).
pub fn mul_mat<'a>(ctx: &'a Context, w: Tensor<'a>, x: Tensor<'a>) -> Tensor<'a> {
    ctx.external_with(
        &MMQ_FEW_DENSE,
        types::F32,
        [w.ne()[1], x.ne()[1], 1, 1],
        &[w, x],
        &[0; ACT_PARAMS],
    )
}

/// The node params of both ops: whether the outputs go through the clamped squared ReLU, its
/// `1 / c` and `c` as F32 bits ([`fuse_relu_clamp_sqr`]).
const ACT_PARAMS: usize = 3;

/// Folds `relu(c · tanh(x / c))²` (`inv` = `1 / c`; `c <= 0`: `relu(x)²`) into the node `x` when
/// it is one of the op's (made by [`mul_mat_id`] or [`mul_mat`], not yet folded): its epilogue
/// computes what ggml's scale, tanh, scale, relu and sqr nodes would, the same bits
/// (`src/cuda/relu_clamp.cuh`). The caller makes sure nothing else reads the matmul's output.
/// Returns whether it did.
pub fn fuse_relu_clamp_sqr(x: Tensor<'_>, inv: f32, c: f32) -> bool {
    // SAFETY: a live node; only an external op node of this module is changed, within its params.
    unsafe {
        let ours = crate::ggml::op_of(x.raw())
            .is_some_and(|op| std::ptr::eq(op, &MMQ_FEW) || std::ptr::eq(op, &MMQ_FEW_DENSE));
        if !ours || crate::ggml::external_params(&*x.raw())[0] != 0 {
            return false;
        }
        crate::ggml::set_external_param(x.raw(), 0, 1);
        crate::ggml::set_external_param(x.raw(), 1, inv.to_bits() as i32);
        crate::ggml::set_external_param(x.raw(), 2, c.to_bits() as i32);
    }
    true
}

/// The activation params of a node of the ops: `Some((inv, c))` when folded.
fn act_of(dst: &ffi::ggml_tensor) -> Option<(f32, f32)> {
    let p = crate::ggml::external_params(dst);
    (p[0] != 0).then(|| (f32::from_bits(p[1] as u32), f32::from_bits(p[2] as u32)))
}

/// [`fuse_relu_clamp_sqr`]'s function on the CPU, the separate ops' order.
fn relu_clamp_sqr(x: f32, inv: f32, c: f32) -> f32 {
    let x = if c > 0.0 { c * (inv * x).tanh() } else { x };
    let r = x.max(0.0);
    r * r
}

struct Operands {
    ty: ffi::ggml_type,
    w: *const u8,
    w_nb: [usize; 4],
    x: *const u8,
    x_nb: [usize; 4],
    n_x: usize,
    ids: *const u8,
    ids_nb1: usize,
    dst: *mut u8,
    dst_nb: [usize; 4],
    k: usize,
    rows: usize,
    n_used: usize,
    n_tok: usize,
    n_expert: usize,
}

impl Operands {
    /// # Safety
    /// `dst` is a node made by [`mul_mat_id`].
    unsafe fn of(dst: &ffi::ggml_tensor) -> Self {
        unsafe {
            let (w, x, ids) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
            Self {
                ty: w.type_,
                w: w.data as *const u8,
                w_nb: w.nb,
                x: x.data as *const u8,
                x_nb: x.nb,
                n_x: x.ne[1] as usize,
                ids: ids.data as *const u8,
                ids_nb1: ids.nb[1],
                dst: dst.data as *mut u8,
                dst_nb: dst.nb,
                k: w.ne[0] as usize,
                rows: w.ne[1] as usize,
                n_used: ids.ne[0] as usize,
                n_tok: ids.ne[1] as usize,
                n_expert: w.ne[2] as usize,
            }
        }
    }
}

/// # Safety
/// `dst` is a node made by [`mul_mat_id`], all tensors in host memory.
unsafe fn cpu_mmq_few(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat_id`, all tensors in host memory.
    let o = unsafe { Operands::of(dst) };
    let act = act_of(dst);
    let row_bytes = crate::ggml::row_size(o.ty, o.k);
    for pair in (ith..o.n_used * o.n_tok).step_by(nth) {
        let (t, j) = (pair / o.n_used, pair % o.n_used);
        // SAFETY: in-bounds reads of ids, x and the expert's rows; writes to dst's row.
        unsafe {
            let e = *(o.ids.add(t * o.ids_nb1 + j * 4) as *const i32);
            let out = o.dst.add(t * o.dst_nb[2] + j * o.dst_nb[1]) as *mut f32;
            let Some(e) = usize::try_from(e).ok().filter(|&e| e < o.n_expert) else {
                // A skipped slot: zeros, as the kernel writes.
                for r in 0..o.rows {
                    *out.add(r) = 0.0;
                }
                continue;
            };
            let xj = if o.n_x == 1 { 0 } else { j };
            let x = std::slice::from_raw_parts(
                o.x.add(t * o.x_nb[2] + xj * o.x_nb[1]) as *const f32,
                o.k,
            );
            for r in 0..o.rows {
                let row =
                    std::slice::from_raw_parts(o.w.add(e * o.w_nb[2] + r * o.w_nb[1]), row_bytes);
                let w = crate::ggml::dequantize(o.ty, row, o.k);
                let v: f32 = w.iter().zip(x).map(|(a, b)| a * b).sum();
                *out.add(r) = act.map_or(v, |(inv, c)| relu_clamp_sqr(v, inv, c));
            }
        }
    }
}

/// # Safety
/// `dst` is a node made by [`mul_mat`], all tensors in host memory.
unsafe fn cpu_mmq_few_dense(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat`, all tensors in host memory.
    unsafe {
        let (w, x) = (&*dst.src[0], &*dst.src[1]);
        let act = act_of(dst);
        let (k, rows, n) = (w.ne[0] as usize, w.ne[1] as usize, x.ne[1] as usize);
        let row_bytes = crate::ggml::row_size(w.type_, k);
        for t in (ith..n).step_by(nth) {
            let xt =
                std::slice::from_raw_parts((x.data as *const u8).add(t * x.nb[1]) as *const f32, k);
            let out = (dst.data as *mut u8).add(t * dst.nb[1]) as *mut f32;
            for r in 0..rows {
                let row =
                    std::slice::from_raw_parts((w.data as *const u8).add(r * w.nb[1]), row_bytes);
                let wr = crate::ggml::dequantize(w.type_, row, k);
                let v: f32 = wr.iter().zip(xt).map(|(a, b)| a * b).sum();
                *out.add(r) = act.map_or(v, |(inv, c)| relu_clamp_sqr(v, inv, c));
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy)]
struct LaunchParams {
    w: *const u8,
    w_nb1: i64,
    w_nb2: i64,
    x: *const u8,
    x_nb1: i64,
    x_nb2: i64,
    n_x: i32,
    ids: *const u8,
    ids_nb1: i64,
    dst: *mut u8,
    dst_nb1: i64,
    dst_nb2: i64,
    k: i32,
    rows: i32,
    n_used: i32,
    n_tok: i32,
    n_expert: i32,
    scratch: *mut u8,
    y_off: i64,
    npairs_max: i32,
    act: i32,
    act_inv: f32,
    act_c: f32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_mmq_few_launch(ty: i32, p: *const LaunchParams, stream: *mut c_void) -> i32;
    fn legion_mmq_few_dense_launch(ty: i32, p: *const LaunchParams, stream: *mut c_void) -> i32;
    fn cudaGetDevice(device: *mut std::os::raw::c_int) -> std::os::raw::c_int;
    fn cudaGetLastError() -> std::os::raw::c_int;
}

/// The scratch buffer of each (device, stream), allocated on first use and kept: captured graphs
/// replay its address. The op's nodes on one stream run one after the other, so they share it.
#[cfg(feature = "cuda")]
static SCRATCH: std::sync::Mutex<Option<std::collections::HashMap<(i32, usize), usize>>> =
    std::sync::Mutex::new(None);

/// The scratch buffer of the current device (the stream's) for `stream`.
#[cfg(feature = "cuda")]
fn scratch(stream: *mut c_void) -> Result<*mut u8, String> {
    let mut dev = 0;
    // SAFETY: plain queries and an allocation on the current device (the stream's).
    unsafe {
        if cudaGetDevice(&mut dev) != 0 {
            cudaGetLastError();
            return Err("mmq_few: no current device".into());
        }
        let mut map = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(std::collections::HashMap::new);
        if let Some(&p) = map.get(&(dev, stream as usize)) {
            return Ok(p as *mut u8);
        }
        // VRAM, or host memory when VRAM is short (#1194).
        let p = crate::model::core::scratch_mem::alloc(SCRATCH_BYTES, "mmq_few")?;
        map.insert((dev, stream as usize), p as usize);
        Ok(p as *mut u8)
    }
}

/// # Safety
/// `dst` is a node made by [`mul_mat_id`], its tensors in device memory; `stream` is the
/// compute stream.
#[cfg(feature = "cuda")]
unsafe fn cuda_mmq_few(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `mul_mat_id`.
    let o = unsafe { Operands::of(dst) };
    let act = act_of(dst);
    let (y_off, bytes, pairs) = scratch_layout(o.k, o.n_used, o.n_tok, o.n_expert);
    if bytes > SCRATCH_BYTES {
        return Err(format!(
            "mmq_few launch refused: {bytes} bytes of scratch (at most {SCRATCH_BYTES})"
        ));
    }
    let s = scratch(stream)?;
    let a16 = |p: *const u8| (p as usize).is_multiple_of(16);
    if !a16(o.w) || !a16(o.x) || !a16(s) {
        return Err(format!(
            "mmq_few launch refused: weights, activations or scratch not 16-byte aligned \
             (w {:p}, x {:p}, scratch {:p})",
            o.w, o.x, s
        ));
    }
    let p = LaunchParams {
        w: o.w,
        w_nb1: o.w_nb[1] as i64,
        w_nb2: o.w_nb[2] as i64,
        x: o.x,
        x_nb1: o.x_nb[1] as i64,
        x_nb2: o.x_nb[2] as i64,
        n_x: o.n_x as i32,
        ids: o.ids,
        ids_nb1: o.ids_nb1 as i64,
        dst: o.dst,
        dst_nb1: o.dst_nb[1] as i64,
        dst_nb2: o.dst_nb[2] as i64,
        k: o.k as i32,
        rows: o.rows as i32,
        n_used: o.n_used as i32,
        n_tok: o.n_tok as i32,
        n_expert: o.n_expert as i32,
        scratch: s,
        y_off: y_off as i64,
        npairs_max: pairs as i32,
        act: act.is_some() as i32,
        act_inv: act.map_or(0.0, |a| a.0),
        act_c: act.map_or(0.0, |a| a.1),
    };
    // SAFETY: operands checked by `fits_shape` when the node was built and above.
    match unsafe { legion_mmq_few_launch(o.ty as i32, &p, stream) } {
        0 => Ok(()),
        e => Err(format!(
            "CUDA error {e} (mmq_few {} k {} rows {}, {} x {} pairs)",
            crate::ggml::type_name(o.ty),
            o.k,
            o.rows,
            o.n_used,
            o.n_tok
        )),
    }
}

/// # Safety
/// `dst` is a node made by [`mul_mat`], its tensors in device memory; `stream` is the compute
/// stream.
#[cfg(feature = "cuda")]
unsafe fn cuda_mmq_few_dense(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `mul_mat`.
    let (w, x) = unsafe { (&*dst.src[0], &*dst.src[1]) };
    let act = act_of(dst);
    let (k, rows, n) = (w.ne[0] as usize, w.ne[1] as usize, x.ne[1] as usize);
    let bytes = dense_scratch_bytes(k, n);
    if bytes > SCRATCH_BYTES {
        return Err(format!(
            "mmq_few_dense launch refused: {bytes} bytes of scratch (at most {SCRATCH_BYTES})"
        ));
    }
    let s = scratch(stream)?;
    let a16 = |p: *const u8| (p as usize).is_multiple_of(16);
    if !a16(w.data as *const u8) || !a16(x.data as *const u8) || !a16(s) {
        return Err(format!(
            "mmq_few_dense launch refused: weights, activations or scratch not 16-byte aligned \
             (w {:p}, x {:p}, scratch {:p})",
            w.data, x.data, s
        ));
    }
    let p = LaunchParams {
        w: w.data as *const u8,
        w_nb1: w.nb[1] as i64,
        w_nb2: 0,
        x: x.data as *const u8,
        x_nb1: 0,
        x_nb2: x.nb[1] as i64,
        n_x: 1,
        ids: std::ptr::null(),
        ids_nb1: 0,
        dst: dst.data as *mut u8,
        dst_nb1: 0,
        dst_nb2: dst.nb[1] as i64,
        k: k as i32,
        rows: rows as i32,
        n_used: 1,
        n_tok: n as i32,
        n_expert: 1,
        scratch: s,
        y_off: 0,
        npairs_max: 1,
        act: act.is_some() as i32,
        act_inv: act.map_or(0.0, |a| a.0),
        act_c: act.map_or(0.0, |a| a.1),
    };
    // SAFETY: operands checked by `fits_dense` when the node was built and above.
    match unsafe { legion_mmq_few_dense_launch(w.type_ as i32, &p, stream) } {
        0 => Ok(()),
        e => Err(format!(
            "CUDA error {e} (mmq_few_dense {} k {k} rows {rows}, {n} columns)",
            crate::ggml::type_name(w.type_)
        )),
    }
}
