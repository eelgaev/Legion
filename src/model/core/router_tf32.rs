//! A MoE router's prompt-step logits with cuBLAS's bits in one launch (#1402): `w @ x` for an F32
//! router whose values are all exact in BF16 ([`super::router_bf16`]), in the steps ggml-cuda
//! sends to cuBLAS (more than 16 tokens), in cuBLAS's order: chains of TF32 `mma.sync.m16n8k8`
//! products over `k` slices in order, the slices' sums added in order (kernel and reasoning in
//! `src/cuda/router_tf32.cu`).
//!
//! ggml-cuda runs those matmuls as cublasSgemm with TF32 tensor-op math, and on a
//! `--prompt-step-grid` once per grid cell ([`super::router_cells`], #1375), then joins the
//! cells' logits with concats. On a DGX Spark (GB10) at 4,096 tokens, Qwen4-35B-A3B's 256 x 2,048
//! router takes cuBLAS's CUTLASS kernel of 256 x 128 tiles with a 6-way serial split-K (~0.22-0.27
//! ms a cell): ~90 ms of a 32K prompt with ~13 ms of concats. Where the chain has cuBLAS's bits
//! ([`BITWISE`], measured on a GB10 with `legion router-tf32-bench --check`), every whole cell of
//! a step runs in one launch of tiles that fill the GPU, the step's last part (another call size,
//! whose cuBLAS kernel can sum in another order) stays on cuBLAS and its logits are copied in
//! after them: the same logits, no concats.
//!
//! On by default where it gives cuBLAS's bits (a GB10 and the listed shapes and call sizes) and
//! the linked cuBLAS still has them: the load runs the op and cuBLAS once on the model's first
//! router at one listed call size ([`check_cublas`]) and keeps cuBLAS for the run if a single
//! logit differs (a cuBLAS that picks another kernel). `legion serve --no-router-tf32` keeps
//! ggml's matmuls. `--legion-router` (other bits) wins
//! over it. The CPU implementation is a reference: TF32 products of the widened BF16 weights
//! and the rounded activations summed in F32 in order (slices aside).

use std::sync::atomic::{AtomicI32, AtomicU8, Ordering};

use crate::ggml::{ComputeAllocator, Context, ExternalOp, Tensor, ffi, types};

pub mod bench;
#[cfg(test)]
mod tests;

static ROUTER_TF32: ExternalOp = ExternalOp {
    name: "router_tf32",
    cpu: cpu_router,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_router),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// The compute capability (10 * major + minor) [`BITWISE`] was measured on: a GB10.
pub const BITWISE_CC: i32 = 121;

/// The router shapes `(k, m)` (`w` is `[k, m]`: `m` experts of `k` values), the cuBLAS call
/// sizes `lo..=hi` (tokens) and the `k` slice length (0: one chain over `k`) with which the
/// chain computes the bits of ggml-cuda's cuBLAS on a GB10 ([`BITWISE_CC`]), the activations
/// rounded as [`ROUND`] says. Measured with `legion router-tf32-bench --check` (random weights
/// exact in BF16, three kinds of inputs, every logit's bits compared; the 4,096-token call
/// matches only with slices of 352, a 6-way split-K of `k` = 2,048, the 12,288-token one only as
/// one chain). cuBLAS picks its kernel by shape, so a cuBLAS that picks others needs that check
/// again.
pub const BITWISE: &[(i64, i64, i64, i64, i32)] = &[
    // Qwen4-35B-A3B: one 4,096-token grid cell (the default grid on a GB10).
    (2048, 256, 4096, 4096, 352),
    // Qwen4-35B-A3B: steps of 12,288 tokens without a grid.
    (2048, 256, 12288, 12288, 0),
];

/// How the kernel rounds the activations to TF32: 0 the raw F32 bits (the tensor core drops the
/// low 13), 1 CUTLASS's `round_half_ulp_truncate` (+0x1000), 2 to nearest even. cuBLAS's (on
/// a GB10, [`BITWISE`]) is 2.
pub const ROUND: i32 = 2;

/// [`MODE`]: [`BITWISE`]'s shapes and call sizes.
const MODE_BITWISE: u8 = 0;
/// [`MODE`]: every router that fits (tools and tests).
const MODE_ALL: u8 = 1;
/// [`MODE`]: none.
const MODE_OFF: u8 = 2;

static MODE: AtomicU8 = AtomicU8::new(MODE_BITWISE);

/// [`CHECK`]: the live check against cuBLAS ([`check_cublas`]) has not run.
const CHECK_NONE: u8 = 0;
/// [`CHECK`]: every logit of the check had cuBLAS's bits.
const CHECK_PASSED: u8 = 1;
/// [`CHECK`]: some differed, or the check could not run: cuBLAS for the run.
const CHECK_FAILED: u8 = 2;

/// The live check's outcome; [`MODE_BITWISE`] takes routers only after it passed.
static CHECK: AtomicU8 = AtomicU8::new(CHECK_NONE);

/// The rounding graphs built from now on take ([`ROUND`] unless a tool set another).
static ROUNDING: AtomicI32 = AtomicI32::new(ROUND);

/// Tools: the `k` slices graphs built from now on sum as chains of their own, added in order (0:
/// one chain), to find cuBLAS's order.
static KSLICE: AtomicI32 = AtomicI32::new(0);

/// Whether graphs built from now on run the F32 MoE routers' prompt-step matmuls on the chain
/// where it gives cuBLAS's bits ([`BITWISE`]; on by default); `legion serve --no-router-tf32`
/// keeps ggml's cuBLAS matmuls (for comparisons).
pub fn set_router_tf32(on: bool) {
    MODE.store(if on { MODE_BITWISE } else { MODE_OFF }, Ordering::Relaxed);
}

/// Whether the op is switched on ([`set_router_tf32`]).
pub fn on() -> bool {
    MODE.load(Ordering::Relaxed) != MODE_OFF
}

/// Takes every router that fits at any call size from now on (`true`), or only [`BITWISE`]'s
/// again; for `legion router-tf32-bench` and tests, which compare the bits themselves.
#[doc(hidden)]
pub fn force(all: bool) {
    MODE.store(if all { MODE_ALL } else { MODE_BITWISE }, Ordering::Relaxed);
}

/// The activations' rounding of graphs built from now on (see [`ROUND`]); for
/// `legion router-tf32-bench --check`, which finds cuBLAS's.
#[doc(hidden)]
pub fn set_rounding(round: i32) {
    ROUNDING.store(round, Ordering::Relaxed);
}

/// Tools: the `k` slices of graphs built from now on in [`force`]'s mode ([`KSLICE`]; a
/// multiple of 8, 0: none).
#[doc(hidden)]
pub fn set_kslice(len: i32) {
    KSLICE.store(len, Ordering::Relaxed);
}

/// The `k` slice length (0: one chain) with which the chain has cuBLAS's bits for the `[k, m]`
/// router in a cuBLAS call of `n` tokens on a GB10 ([`BITWISE`]); `None`: none.
pub fn bitwise(k: i64, m: i64, n: i64) -> Option<i32> {
    BITWISE
        .iter()
        .find(|&&(bk, bm, lo, hi, _)| bk == k && bm == m && (lo..=hi).contains(&n))
        .map(|&(.., kslice)| kslice)
}

/// The leading tokens of a step of `n` tokens that the chain computes for the `[k, m]` router
/// on a grid of `cell` tokens (0: none), and its `k` slices: the step's cuBLAS calls
/// ([`super::router_cells::cuts`]) from the first while each one has cuBLAS's bits in the first
/// one's order ([`bitwise`]; with `all` every call, slices `kslice`). The rest (the step's last
/// part) stays on cuBLAS. 0 tokens: none.
pub fn chain_tokens(k: i64, m: i64, n: usize, cell: usize, all: Option<i32>) -> (usize, i32) {
    let order = |c: usize| all.or_else(|| bitwise(k, m, c as i64));
    let cuts = super::router_cells::cuts(n, cell);
    let Some(first) = cuts.first().and_then(|&(_, c)| order(c)) else {
        return (0, 0);
    };
    let tokens = cuts
        .into_iter()
        .take_while(|&(_, c)| order(c) == Some(first))
        .map(|(_, c)| c)
        .sum();
    (tokens, first)
}

/// Whether the op takes `w` as its weight: a 2-D BF16 matrix (`[k, m]`, rows contiguous and
/// 16-byte aligned, `k` a multiple of 32).
pub fn fits_weight(w: Tensor<'_>) -> bool {
    let [k, _, w2, w3] = w.ne();
    let wnb = w.nb();
    w.ty() == types::BF16
        && w2 == 1
        && w3 == 1
        && k >= 32
        && k % 32 == 0
        && wnb[0] == 2
        && wnb[1] % 16 == 0
}

/// Whether the op computes `w @ x`: [`fits_weight`] and an F32 `x` (`[k, n]`, values
/// contiguous, columns 16-byte aligned), 2-D.
pub fn fits(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    let [xk, n, x2, x3] = x.ne();
    let xnb = x.nb();
    fits_weight(w)
        && x.ty() == types::F32
        && x2 == 1
        && x3 == 1
        && xk == w.ne()[0]
        && n >= 1
        && xnb[0] == 4
        && xnb[1] % 16 == 0
}

/// Whether the current GPU runs the op: compute capability 8.0 or newer (false without CUDA).
pub fn device_supported() -> bool {
    #[cfg(feature = "cuda")]
    {
        unsafe extern "C" {
            fn legion_router_tf32_supported() -> i32;
        }
        // SAFETY: queries the current device.
        unsafe { legion_router_tf32_supported() != 0 }
    }
    #[cfg(not(feature = "cuda"))]
    false
}

/// Whether the op takes a router in `mode` ([`MODE`]) with the live check at `check`
/// ([`CHECK`]) on a GPU of compute capability `cc` (asked only by default): every router for
/// the tools ([`force`]), by default a GB10 ([`BITWISE_CC`]) once the check passed.
pub(crate) fn mode_takes(mode: u8, check: u8, cc: impl FnOnce() -> Option<i32>) -> bool {
    match mode {
        MODE_ALL => true,
        MODE_BITWISE => check == CHECK_PASSED && cc() == Some(BITWISE_CC),
        _ => false,
    }
}

/// Whether the router's BF16 copy `w` can take the op: switched on, a CUDA build, the copy in
/// one GPU's memory, [`fits_weight`], a GPU that runs it, and by default a GB10
/// ([`BITWISE_CC`]) whose cuBLAS passed the live check ([`check_cublas`]).
pub fn takes_weight(w: Tensor<'_>) -> bool {
    takes_weight_at(w, CHECK.load(Ordering::Relaxed))
}

/// [`takes_weight`] with the live check at `check`.
fn takes_weight_at(w: Tensor<'_>, check: u8) -> bool {
    let mode = MODE.load(Ordering::Relaxed);
    mode != MODE_OFF
        && cfg!(feature = "cuda")
        && !w.is_host()
        && !w.is_meta()
        && fits_weight(w)
        && device_supported()
        && mode_takes(mode, check, || {
            w.cuda_device()
                .and_then(crate::hw::per_device::compute_capability)
        })
}

/// The call size (tokens) and `k` slices at which the live check runs the `[k, m]` router: the
/// grid cell (`cell` tokens, 0: none) where [`BITWISE`] lists it, else the shape's first listed
/// call size; `None`: the shape is not listed.
pub(crate) fn check_call(k: i64, m: i64, cell: usize) -> Option<(i64, i32)> {
    let cell = cell as i64;
    if let Some(kslice) = (cell > 0).then(|| bitwise(k, m, cell)).flatten() {
        return Some((cell, kslice));
    }
    BITWISE
        .iter()
        .find(|&&(bk, bm, ..)| bk == k && bm == m)
        .map(|&(_, _, lo, _, kslice)| (lo, kslice))
}

/// The logits of `op` whose bits differ from cuBLAS's `reference` (all of them when the counts
/// differ): the live check passes at 0.
pub(crate) fn differing(reference: &[f32], op: &[f32]) -> usize {
    if reference.len() != op.len() {
        return reference.len().max(op.len());
    }
    reference
        .iter()
        .zip(op)
        .filter(|(r, o)| r.to_bits() != o.to_bits())
        .count()
}

/// The live check's outcome ([`CHECK`]) from its result: passed only if it ran and no logit
/// differed.
pub(crate) fn check_outcome<E>(differ: &Result<usize, E>) -> u8 {
    match differ {
        Ok(0) => CHECK_PASSED,
        _ => CHECK_FAILED,
    }
}

/// The call size and `k` slices at which [`check_cublas`] would check the router's BF16 copy
/// `w`: the op in its default mode, not checked yet, `w` taken once it passes and a listed
/// shape ([`check_call`] on the grid); `None`: no check for `w`.
pub fn wants_check(w: Tensor<'_>) -> Option<(i64, i32)> {
    if MODE.load(Ordering::Relaxed) != MODE_BITWISE
        || CHECK.load(Ordering::Relaxed) != CHECK_NONE
        || !takes_weight_at(w, CHECK_PASSED)
    {
        return None;
    }
    check_call(w.ne()[0], w.ne()[1], super::router_cells::cell())
}

/// Distinct tokens in the live check's activations ([`check_input`]), repeated over the call.
const CHECK_TOKENS: usize = 256;

/// Hidden-state-like activations of the live check, `n` tokens of `k` values: deterministic
/// values in [-1, 1) with a few large ones per token, [`CHECK_TOKENS`] distinct tokens repeated
/// (a cheap 32 MB at 4,096 tokens; every tile and `k` slice still sums in its order).
fn check_input(k: usize, n: usize) -> Vec<f32> {
    let mut x: u64 = 0x2545_F491_4F6C_DD1D;
    let base: Vec<f32> = (0..k * CHECK_TOKENS.min(n))
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let v = (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
            if i % 509 == 7 { v * 300.0 } else { v }
        })
        .collect();
    base.iter().copied().cycle().take(k * n).collect()
}

/// The one-time live check of the linked cuBLAS (#1402): [`BITWISE`] was measured against one
/// cuBLAS, and another can pick another kernel. Runs the op on the router's BF16 copy `w` and
/// `mm` (the F32 router's matmul, cuBLAS) on the same activations at one listed call size
/// ([`wants_check`]; Qwen4-35B-A3B: 4,096 tokens, ~32 MB) in `ctx` on `w`'s GPU (its backend
/// among `gpus`, named `CUDA<n>`, else a new one), and compares every logit's bits. The op stays on only if none differs; otherwise (or if the check cannot
/// run) one line says so and the routers keep cuBLAS for the run. Does nothing where
/// [`wants_check`] is `None`. Returns whether the op is on by default after it.
pub fn check_cublas<'a, E: std::fmt::Display>(
    ctx: &'a Context,
    gpus: &mut [crate::ggml::Backend],
    w: Tensor<'a>,
    mm: impl FnOnce(Tensor<'a>) -> Result<Tensor<'a>, E>,
) -> bool {
    let Some((n, kslice)) = wants_check(w) else {
        return CHECK.load(Ordering::Relaxed) == CHECK_PASSED;
    };
    let [k, m] = [w.ne()[0], w.ne()[1]];
    let start = std::time::Instant::now();
    let differ = (|| -> Result<usize, String> {
        let dev = w
            .cuda_device()
            .ok_or("the router copy is on no CUDA device")?;
        let name = format!("CUDA{dev}");
        let mut own = None;
        let gpu = match gpus.iter_mut().find(|b| b.name() == name) {
            Some(b) => b,
            None => {
                own.insert(crate::ggml::backend_by_name(&name).map_err(|e| format!("{name}: {e}"))?)
            }
        };
        let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
        let reference = mm(x).map_err(|e| e.to_string())?;
        let params = [ROUNDING.load(Ordering::Relaxed), kslice];
        let op = ctx.external_with(&ROUTER_TF32, types::F32, [m, n, 1, 1], &[w, x], &params);
        let outs = [reference, op].map(|t| t.as_output());
        let mut graph = ctx.new_graph(64);
        for t in outs {
            graph.expand(t);
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .map_err(|e| e.to_string())?;
        x.set_f32(&check_input(k as usize, n as usize));
        gpu.compute(&graph).map_err(|e| e.to_string())?;
        Ok(differing(&outs[0].to_f32(), &outs[1].to_f32()))
    })();
    let outcome = check_outcome(&differ);
    CHECK.store(outcome, Ordering::Relaxed);
    let ms = start.elapsed().as_secs_f64() * 1e3;
    match differ {
        Ok(0) => tracing::info!(
            "router_tf32: cuBLAS's bits in all {} logits of a {n}-token check ({ms:.0} ms): on",
            m * n
        ),
        Ok(d) => tracing::warn!(
            "router_tf32: {d} of {} logits differ from this cuBLAS's in a {n}-token check: the \
             routers keep cuBLAS's matmuls",
            m * n
        ),
        Err(e) => tracing::warn!(
            "router_tf32: the {n}-token check against cuBLAS failed ({e}): the routers keep \
             cuBLAS's matmuls"
        ),
    }
    outcome == CHECK_PASSED
}

/// The router logits (F32 `[m, n]`) of a step's activations `x` (`[k, n]`) with the bits of
/// ggml-cuda's cuBLAS matmuls of the F32 router, where the op takes the router's BF16 copy `w`
/// ([`takes_weight`], [`fits`]) and some of the step's calls ([`chain_tokens`] on the grid,
/// [`super::router_cells::cell`]): those tokens on the chain, the rest through `mm` (the F32
/// router's matmul) per grid cell as before, copied in after them. `None`: the op takes none
/// (the caller keeps its matmuls).
pub fn mul_mat<'a, E>(
    ctx: &'a Context,
    w: Tensor<'a>,
    x: Tensor<'a>,
    mm: impl Fn(Tensor<'a>) -> Result<Tensor<'a>, E>,
) -> Result<Option<Tensor<'a>>, E> {
    if !takes_weight(w) || !fits(w, x) {
        return Ok(None);
    }
    let [k, m] = [w.ne()[0], w.ne()[1]];
    let n = x.ne()[1];
    let all = (MODE.load(Ordering::Relaxed) == MODE_ALL).then(|| KSLICE.load(Ordering::Relaxed));
    let (chain, kslice) = chain_tokens(k, m, n as usize, super::router_cells::cell(), all);
    let chain = chain as i64;
    if chain == 0 {
        return Ok(None);
    }
    let params = [ROUNDING.load(Ordering::Relaxed), kslice];
    let out = if chain < n {
        let nb1 = x.nb()[1];
        let rest = ctx.view_2d(x, [k, n - chain], nb1, chain as usize * nb1);
        let tail = super::router_cells::mul_mat(ctx, rest, mm)?;
        ctx.external_with(
            &ROUTER_TF32,
            types::F32,
            [m, n, 1, 1],
            &[w, x, tail],
            &params,
        )
    } else {
        ctx.external_with(&ROUTER_TF32, types::F32, [m, n, 1, 1], &[w, x], &params)
    };
    Ok(Some(out))
}

/// `v` as the kernel's activations ([`ROUND`]'s modes) take it: a TF32 value.
pub(crate) fn tf32(v: f32, round: i32) -> f32 {
    let b = v.to_bits();
    let r = if !v.is_finite() {
        b
    } else {
        match round {
            1 => b.wrapping_add(0x1000),
            2 => b.wrapping_add(0x0fff + ((b >> 13) & 1)),
            _ => b,
        }
    };
    f32::from_bits(r & 0xffff_e000)
}

/// The matmul on the CPU: TF32 products of the widened BF16 weights and the rounded activations,
/// summed in F32 in `k` order per slice, the slices' sums added in order; the tail's logits
/// copied after the chain's tokens.
unsafe fn cpu_router(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: the node of `mul_mat` (sources: w, x, the tail), host tensors laid out as `fits`
    // checks.
    unsafe {
        let (w, x) = (&*dst.src[0], &*dst.src[1]);
        let [round, kslice, ..] = crate::ggml::external_params(dst);
        let slice = if kslice > 0 {
            kslice as usize
        } else {
            usize::MAX
        };
        let (k, m, n) = (w.ne[0] as usize, w.ne[1] as usize, dst.ne[1] as usize);
        let tail = dst.src[2];
        let chain = if tail.is_null() {
            n
        } else {
            n - (*tail).ne[1] as usize
        };
        for t in (ith..n).step_by(nth) {
            let l = std::slice::from_raw_parts_mut((dst.data as *mut f32).add(t * m), m);
            if t >= chain {
                let src = std::slice::from_raw_parts(
                    ((*tail).data as *const u8).add((t - chain) * (*tail).nb[1]) as *const f32,
                    m,
                );
                l.copy_from_slice(src);
                continue;
            }
            let xt =
                std::slice::from_raw_parts((x.data as *const u8).add(t * x.nb[1]) as *const f32, k);
            for (e, v) in l.iter_mut().enumerate() {
                let row = std::slice::from_raw_parts(
                    (w.data as *const u8).add(e * w.nb[1]) as *const u16,
                    k,
                );
                let chain = |(w, x): (&[u16], &[f32])| {
                    w.iter().zip(x).fold(0f32, |s, (&wv, &xv)| {
                        s + f32::from_bits(u32::from(wv) << 16) * tf32(xv, round)
                    })
                };
                let mut parts = row.chunks(slice).zip(xt.chunks(slice)).map(chain);
                let first = parts.next().unwrap_or(0.0);
                *v = parts.fold(first, |s, p| s + p);
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[repr(C)]
struct RouterTf32 {
    w: *const u16,
    w_ld: i64,
    x: *const f32,
    x_ld: i64,
    out: *mut f32,
    tail: *const f32,
    k_embd: i32,
    n_expert: i32,
    n_tok: i32,
    n_tail: i32,
    round: i32,
    kslice: i32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_router_tf32_launch(p: *const RouterTf32, stream: *mut std::os::raw::c_void) -> i32;
    fn legion_router_tf32_force_shape(shape: i32);
}

/// Tools and tests: the tile shape the launches take from now on (0: chosen by the step,
/// 1: 128 x 128 of 8 warps, 2: 64 x 64, 3: 128 x 128 of 4 warps, 4: 256 x 64); the speed
/// changes, the bits do not.
#[doc(hidden)]
pub fn force_shape(shape: i32) {
    #[cfg(feature = "cuda")]
    // SAFETY: sets a flag the launches read.
    unsafe {
        legion_router_tf32_force_shape(shape)
    }
    #[cfg(not(feature = "cuda"))]
    let _ = shape;
}

#[cfg(feature = "cuda")]
unsafe fn cuda_router(
    dst: &ffi::ggml_tensor,
    stream: *mut std::os::raw::c_void,
) -> Result<(), String> {
    // SAFETY: the node of `mul_mat` (sources: w, x, the tail), device tensors of the stream's
    // device.
    unsafe {
        let (w, x) = (&*dst.src[0], &*dst.src[1]);
        let tail = dst.src[2];
        let n_tail = if tail.is_null() { 0 } else { (*tail).ne[1] };
        if !tail.is_null() && (*tail).nb[1] != dst.nb[1] {
            return Err("router_tf32: the tail's logits are not contiguous".into());
        }
        let p = RouterTf32 {
            w: w.data as *const u16,
            w_ld: (w.nb[1] / 2) as i64,
            x: x.data as *const f32,
            x_ld: (x.nb[1] / 4) as i64,
            out: dst.data as *mut f32,
            tail: if tail.is_null() {
                std::ptr::null()
            } else {
                (*tail).data as *const f32
            },
            k_embd: w.ne[0] as i32,
            n_expert: w.ne[1] as i32,
            n_tok: (dst.ne[1] - n_tail) as i32,
            n_tail: n_tail as i32,
            round: crate::ggml::external_params(dst)[0],
            kslice: crate::ggml::external_params(dst)[1],
        };
        match legion_router_tf32_launch(&p, stream) {
            0 => Ok(()),
            e => Err(format!("router_tf32: error {e}")),
        }
    }
}
