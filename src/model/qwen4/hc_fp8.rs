//! `--hc-fp8` (#1375): qwen4exp's hyper-connection mixer after its norm, at steps of 1 to
//! [`MAX_TOKENS`] tokens, from FP8 E4M3 copies of its low-rank down and up matrices
//! ([`crate::hf::dense_fp8::takes_mixer`], one F32 scale per row) instead of the BF16 matrices
//! of the NVFP4 checkpoints. One external op ([`crate::ggml::ExternalOp`], kernels in
//! `src/cuda/hc_fp8.cu`) of two kernels:
//!
//! - the down matvec of the normed streams `xn` (`[hc · e, n]` F32) by the down copy, each
//!   row's scale and the gate's scale and SiLU in its epilogue (`lo = silu(s_r · (w_r · xn) /
//!   hc)`), into the node's tail;
//! - the up matvec of `lo` by the up copy for the `hc` rows of each value (`c · e + i`), each
//!   row's scale, and the gated mix of the streams `scale · Σ_c xn[c · e + i] · sigmoid(g_c)`
//!   (ggml's gated `hc_pre`), the gates in registers.
//!
//! Where it runs, the BF16 path reads 2 x 4 MiB a mixer on Qwen4-35B-A3B (8192 x 256 each) in
//! the down matvec, its scale-and-SiLU launch, the up matmul and the mix; the op reads half the
//! weight bytes in two launches. Activations stay F32 (the weights decoded to F32 exactly, F32
//! sums): the only rounding added is the copies' (as `--dense-fp8`'s projections). Opt-in,
//! output-moving: only the steps of graphs that read the dense copies take it (decode and
//! verify; with `--dense-fp8-prompt` prompt steps of up to [`MAX_TOKENS`] tokens too), or
//! without `--dense-fp8` every step of up to [`MAX_TOKENS`] tokens. The CPU
//! implementation is the reference (plain F32 sums).
//!
//! `--hc-fp8-mma` (#1467, [`set_mma`]): steps from a given size to [`MMA_TOKENS`] tokens
//! (`--hc-fp8-mma-max`, #1456: up to [`MMA_MAX_TOKENS`]) run both matrices on the tensor cores
//! instead (compute capability 8.0+), so steps of more than [`MAX_TOKENS`] tokens read the FP8
//! copies too. The normed streams and the low-rank gate are rounded to BF16 there, and
//! the sums round in another order: opt-in, output-moving. Steps of more than
//! [`TILE16_MAX_TOKENS`] tokens take kernels of larger tiles, after vLLM's (Apache-2.0).

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicI64, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

pub mod bench;

static HC_FP8_MIX: ExternalOp = ExternalOp {
    name: "hc_fp8_mix",
    cpu: cpu_mix,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_mix),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Most tokens of a step the op takes (the small-step mixer's, [`super::hc::MAX_TOKENS`]).
pub const MAX_TOKENS: i64 = 8;

/// Most tokens of a step the 16-row tensor-core kernels take (`MMA_MAX_TOK` of `src/cuda/hc_fp8.cu`).
const TILE16_MAX_TOKENS: i64 = 32;

/// Most tokens of a step the tensor-core kernels take: past [`TILE16_MAX_TOKENS`] the wide ones
/// (`WIDE_MAX_TOK` there).
pub const MMA_MAX_TOKENS: i64 = 128;

/// Slices of the columns the wide down kernel's sums come in (`WIDE_SPLIT` there).
const WIDE_SPLIT: i64 = 16;

/// The kernels of a node ([`mix_on`]), as `legion_hc_fp8.mma` has them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
enum Kernels {
    /// F32 activations and sums, up to [`MAX_TOKENS`] tokens.
    F32 = 0,
    /// The tensor cores, 16 rows a block, up to [`TILE16_MAX_TOKENS`] tokens.
    Tile16 = 1,
    /// The tensor cores, 128 or 160 rows by 32 or 64 tokens a block, up to [`MMA_MAX_TOKENS`].
    Wide = 2,
}

/// Most tokens of a step that takes them unless [`set_mma_max`] says otherwise.
pub const MMA_TOKENS: i64 = 16;

/// Columns a down CTA of the tensor-core kernels takes (`DM_K` there): the streams' width is a
/// multiple of it, and each such piece's sums are kept in the node's tail until they are added.
const MMA_K: i64 = 1024;

/// Widest rank the tensor-core kernels take (`UM_MAX_RANK` there), a multiple of 64.
const MMA_MAX_RANK: i64 = 512;

/// Fewest tokens of a step that takes the tensor-core kernels in graphs built from now on; 0: none
/// ([`set_mma`]).
static MMA_FROM: AtomicI64 = AtomicI64::new(0);

/// Most tokens of a step that takes them in graphs built from now on ([`set_mma_max`]).
static MMA_TO: AtomicI64 = AtomicI64::new(MMA_TOKENS);

/// Runs the mixers of steps of `from` tokens or more, up to [`set_mma_max`]'s, on the tensor cores in
/// graphs built from now on (`legion serve --hc-fp8-mma`, #1467); 0, the default: none.
pub fn set_mma(from: i64) {
    MMA_FROM.store(from, Ordering::Relaxed);
}

/// The most tokens of a step [`set_mma`] takes in graphs built from now on (`legion serve
/// --hc-fp8-mma-max`, #1456), at most [`MMA_MAX_TOKENS`]; [`MMA_TOKENS`] by default. Four users'
/// verify steps have 24-32 rows and sixteen users' up to 112, whose mixers ggml otherwise runs from the
/// BF16 matrices.
pub fn set_mma_max(to: i64) {
    MMA_TO.store(to.min(MMA_MAX_TOKENS), Ordering::Relaxed);
}

/// Fewest tokens of a step that keeps BF16 streams between these mixers, in
/// graphs built from now on; 0: none ([`set_streams16`]).
static STREAMS16_FROM: AtomicI64 = AtomicI64::new(0);

/// Keeps the hyper-connection streams in BF16 between the mixers of steps of `from` tokens or more
/// that run on the tensor-core kernels, in graphs built from now on (`legion serve --hc-bf16-steps`,
/// #1456); 0, the default: none. Moves the output: every new stream value is rounded to BF16.
pub fn set_streams16(from: i64) {
    STREAMS16_FROM.store(from, Ordering::Relaxed);
}

/// Whether [`set_streams16`] asks for BF16 streams in a step of `n` tokens.
pub(super) fn streams16(n: i64) -> bool {
    in_range(STREAMS16_FROM.load(Ordering::Relaxed), MMA_MAX_TOKENS, n)
}

/// Whether a step of `n` tokens is one of those `from` (0: none) to `to` allow.
fn in_range(from: i64, to: i64, n: i64) -> bool {
    from > 0 && (from..=to).contains(&n)
}

/// The tensor-core kernels for streams of `k` values, a gate of rank `rank` and `n` tokens, if any take
/// them.
fn mma_shape(k: i64, rank: i64, n: i64) -> Option<Kernels> {
    let both = k > 0 && k % MMA_K == 0 && rank >= 64 && rank % 64 == 0 && rank <= MMA_MAX_RANK;
    match n {
        _ if !both => None,
        1..=TILE16_MAX_TOKENS => Some(Kernels::Tile16),
        _ if wide_shape(k, rank, n) => Some(Kernels::Wide),
        _ => None,
    }
}

/// Whether the wide kernels take them (from one token on, for `legion hc-fp8-bench`; steps take them
/// where [`mma_shape`] says).
fn wide_shape(k: i64, rank: i64, n: i64) -> bool {
    (1..=MMA_MAX_TOKENS).contains(&n)
        && k > 0
        && k % MMA_K == 0
        && k / HC % 32 == 0
        && rank > 0
        && rank % 64 == 0
        && (rank % 160 == 0 || rank % 128 == 0)
        && rank <= MMA_MAX_RANK
}

/// Whether the current device runs the tensor-core kernels.
fn mma_supported() -> bool {
    #[cfg(feature = "cuda")]
    {
        unsafe extern "C" {
            fn legion_hc_fp8_mma_supported() -> i32;
        }
        // SAFETY: queries the current device.
        unsafe { legion_hc_fp8_mma_supported() != 0 }
    }
    #[cfg(not(feature = "cuda"))]
    false
}

/// F32 values the node holds after the mix: the gate, and for the tensor-core kernels the down
/// kernel's pieces (whole tiles of 8 tokens; the wide ones' of 32, or past 64 tokens of 64).
fn tail_values(k: i64, rank: i64, n: i64, kernels: Kernels) -> i64 {
    let whole = |tile: i64| (n + tile - 1) / tile * tile;
    let pieces = match kernels {
        Kernels::F32 => 0,
        Kernels::Tile16 => k / MMA_K * whole(8) * rank,
        Kernels::Wide => WIDE_SPLIT * rank * whole(if n <= 64 { 32 } else { 64 }),
    };
    rank * n + pieces
}

/// Streams the kernels are built for.
pub const HC: i64 = 4;

/// Most values of the low-rank gate (the up kernel's chunks a lane holds, `UP_IT` in
/// `src/cuda/hc_fp8.cu`, of 8 values each a lane).
pub const MAX_RANK: i64 = 1024;

/// Whether `t` is a contiguous 2-D FP8 copy (I8 `[k, rows]`) in the memory of one GPU (`host`:
/// or host memory, for tests).
fn codes(t: Tensor<'_>, k: i64, rows: i64, host: bool) -> bool {
    t.ty() == types::I8
        && (host || !t.is_host())
        && !t.is_meta()
        && t.is_contiguous()
        && t.ne() == [k, rows, 1, 1]
}

/// Whether `t` is the F32 row scales of a copy of `rows` rows, contiguous, on the GPU (`host`:
/// or in host memory).
fn scales(t: Tensor<'_>, rows: i64, host: bool) -> bool {
    t.ty() == types::F32
        && (host || !t.is_host())
        && !t.is_meta()
        && t.is_contiguous()
        && t.elements() as i64 == rows
}

/// Whether [`mix`] takes the mixer with the down copy `down` (codes `[hc · e, rank]` and row
/// scales), the up copy `up` (codes `[rank, hc · e]` and row scales) and the normed streams
/// `xn` (1 to [`MAX_TOKENS`] packed F32 columns of `hc · e` values, or as many as the tensor-core
/// kernels take where they are on): CUDA, [`HC`] streams, rows of whole 16-byte chunks, a rank of
/// whole 8-value chunks up to [`MAX_RANK`].
pub fn fits(
    down: (Tensor<'_>, Tensor<'_>),
    up: (Tensor<'_>, Tensor<'_>),
    xn: Tensor<'_>,
    hc: i64,
) -> bool {
    cfg!(feature = "cuda") && shape_fits(down, up, xn, hc, false)
}

/// [`fits`] whatever the build: the shapes and types the kernels take, in GPU memory (`host`:
/// or host memory, for tests).
fn shape_fits(
    down: (Tensor<'_>, Tensor<'_>),
    up: (Tensor<'_>, Tensor<'_>),
    xn: Tensor<'_>,
    hc: i64,
    host: bool,
) -> bool {
    let [k, n, x2, x3] = xn.ne();
    let rank = down.0.ne()[1];
    hc == HC
        && k > 0
        && k % (16 * hc) == 0
        && k <= i32::MAX as i64
        && rank > 0
        && rank % 8 == 0
        && rank <= MAX_RANK
        && ((1..=MAX_TOKENS).contains(&n) || takes_mma(k, rank, n).is_some())
        && x2 == 1
        && x3 == 1
        && xn.ty() == types::F32
        && xn.nb()[0] == 4
        && (n == 1 || xn.nb()[1] == k as usize * 4)
        && (host || !xn.is_host())
        && codes(down.0, k, rank, host)
        && scales(down.1, rank, host)
        && codes(up.0, rank, k, host)
        && scales(up.1, k, host)
}

/// The tensor-core kernels [`mix`] runs on, if it does ([`set_mma`]).
fn takes_mma(k: i64, rank: i64, n: i64) -> Option<Kernels> {
    let (from, to) = (
        MMA_FROM.load(Ordering::Relaxed),
        MMA_TO.load(Ordering::Relaxed),
    );
    mma_shape(k, rank, n).filter(|_| in_range(from, to, n) && mma_supported())
}

/// The mixed block input `scale · Σ_c xn_c · sigmoid(up · silu(down · xn / hc))` (`[e, n]` F32)
/// of the normed streams `xn` (`[hc · e, n]`) with the mixer's FP8 copies `down` and `up`
/// (codes, row scales). Needs [`fits`]. The node holds the low-rank gate after the mix.
pub fn mix<'a>(
    ctx: &'a Context,
    down: (Tensor<'a>, Tensor<'a>),
    up: (Tensor<'a>, Tensor<'a>),
    xn: Tensor<'a>,
    hc: i64,
    scale: f32,
) -> Tensor<'a> {
    let [k, n, _, _] = xn.ne();
    let kernels = takes_mma(k, down.0.ne()[1], n).unwrap_or(Kernels::F32);
    mix_on(ctx, down, up, xn, hc, scale, kernels)
}

/// [`mix`] on `kernels`.
fn mix_on<'a>(
    ctx: &'a Context,
    down: (Tensor<'a>, Tensor<'a>),
    up: (Tensor<'a>, Tensor<'a>),
    xn: Tensor<'a>,
    hc: i64,
    scale: f32,
    kernels: Kernels,
) -> Tensor<'a> {
    let [k, n, _, _] = xn.ne();
    let (e, rank) = (k / hc, down.0.ne()[1]);
    let node = ctx.external_with(
        &HC_FP8_MIX,
        types::F32,
        [e * n + tail_values(k, rank, n, kernels), 1, 1, 1],
        &[down.0, down.1, up.0, up.1, xn],
        &[
            hc as i32,
            scale.to_bits() as i32,
            e as i32,
            n as i32,
            kernels as i32,
        ],
    );
    ctx.view_2d(node, [e, n], e as usize * 4, 0)
}

/// Whether [`mix_rebuilt`] takes a mixer's step of `n` tokens with these copies, for streams of `k`
/// values: the wide kernels' steps ([`set_mma_max`] past [`TILE16_MAX_TOKENS`]), and with BF16 streams
/// (`streams16`) every step of the tensor-core kernels.
pub(super) fn rebuilt_fits(
    down: (Tensor<'_>, Tensor<'_>),
    up: (Tensor<'_>, Tensor<'_>),
    k: i64,
    n: i64,
    hc: i64,
    streams16: bool,
) -> bool {
    let rank = down.0.ne()[1];
    cfg!(feature = "cuda")
        && hc == HC
        && takes_mma(k, rank, n).is_some_and(|m| streams16 || m == Kernels::Wide)
        && codes(down.0, k, rank, false)
        && scales(down.1, rank, false)
        && codes(up.0, rank, k, false)
        && scales(up.1, k, false)
}

/// [`mix`] on the tensor-core kernels, of a norm that writes `xn` as BF16 (`xnb`, `[hc · e, n]`) and each
/// stream's scale (`scales`, F32 `[hc, n]`) but no F32 `xn`
/// ([`super::hc_norm::hc_post_norm_rebuilt_xnb`]): the down kernel reads `xnb`, what it rounds `xn` to
/// itself, and the mix rebuilds `xn = (res · scales) · gamma` from the new streams `res`
/// (`[e, hc, n]`; F32 on the wide kernels, BF16 on either) as the norm computes it. The same bits
/// (#1456).
#[allow(clippy::too_many_arguments)]
pub(super) fn mix_rebuilt<'a>(
    ctx: &'a Context,
    down: (Tensor<'a>, Tensor<'a>),
    up: (Tensor<'a>, Tensor<'a>),
    xnb: Tensor<'a>,
    res: Tensor<'a>,
    scales: Tensor<'a>,
    gamma: Tensor<'a>,
    scale: f32,
) -> Tensor<'a> {
    let [k, n, _, _] = xnb.ne();
    let kernels = mma_shape(k, down.0.ne()[1], n).expect("hc_fp8: a tensor-core step");
    mix_rebuilt_on(ctx, down, up, xnb, res, scales, gamma, scale, kernels)
}

/// [`mix_rebuilt`] on `kernels`.
#[allow(clippy::too_many_arguments)]
fn mix_rebuilt_on<'a>(
    ctx: &'a Context,
    down: (Tensor<'a>, Tensor<'a>),
    up: (Tensor<'a>, Tensor<'a>),
    xnb: Tensor<'a>,
    res: Tensor<'a>,
    scales: Tensor<'a>,
    gamma: Tensor<'a>,
    scale: f32,
    kernels: Kernels,
) -> Tensor<'a> {
    let [k, n, _, _] = xnb.ne();
    let (e, rank) = (k / HC, down.0.ne()[1]);
    assert_eq!(xnb.ty(), types::BF16, "hc_fp8: BF16 xn");
    assert_eq!(res.ne(), [e, HC, n, 1], "hc_fp8: streams");
    assert_eq!(scales.ne(), [HC, n, 1, 1], "hc_fp8: scales");
    assert_eq!(gamma.elements(), k as usize, "hc_fp8: gamma");
    let res16 = res.ty() == types::BF16;
    assert!(
        res16 || (res.ty() == types::F32 && kernels == Kernels::Wide),
        "hc_fp8: streams' type"
    );
    for t in [scales, gamma] {
        assert_eq!(t.ty(), types::F32, "hc_fp8: F32 operands");
    }
    for t in [xnb, res, scales, gamma] {
        assert!(t.is_contiguous(), "hc_fp8: contiguous operands");
    }
    let node = ctx.external_with(
        &HC_FP8_MIX,
        types::F32,
        [e * n + tail_values(k, rank, n, kernels), 1, 1, 1],
        &[down.0, down.1, up.0, up.1, xnb, res, scales, gamma],
        &[
            HC as i32,
            scale.to_bits() as i32,
            e as i32,
            n as i32,
            kernels as i32,
        ],
    );
    ctx.view_2d(node, [e, n], e as usize * 4, 0)
}

fn param(dst: &ffi::ggml_tensor, i: usize) -> i32 {
    crate::ggml::external_params(dst)[i]
}

/// ggml's `silu(scale(x, s))` (as [`super::hc_chain`]'s reference).
pub(crate) fn lo_act(x: f32, s: f32) -> f32 {
    let v = s * x;
    v / (1.0 + (-v).exp())
}

/// Row `r` of the FP8 codes `w` (`k` values), decoded, times its scale `s`.
///
/// # Safety
/// `w` is a host I8 tensor with a row `r` of `k` bytes, `s` a host F32 tensor with `r + 1`
/// values or more.
unsafe fn fp8_row(w: &ffi::ggml_tensor, s: &ffi::ggml_tensor, r: usize, k: usize) -> Vec<f32> {
    unsafe {
        let row = std::slice::from_raw_parts((w.data as *const u8).add(r * w.nb[1]), k);
        let sc = *(s.data as *const f32).add(r);
        row.iter()
            .map(|&b| crate::model::fp8::e4m3_to_f32(b) * sc)
            .collect()
    }
}

unsafe fn cpu_mix(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    // The gate is needed whole before the mix: one thread does both (a reference).
    if ith != 0 {
        return;
    }
    // SAFETY: a node made by `mix`: host tensors of the shapes `fits` checked.
    unsafe {
        let (dw, ds, uw, us, xn) = (
            &*dst.src[0],
            &*dst.src[1],
            &*dst.src[2],
            &*dst.src[3],
            &*dst.src[4],
        );
        let hc = param(dst, 0) as usize;
        let scale = f32::from_bits(param(dst, 1) as u32);
        let (e, n) = (param(dst, 2) as usize, param(dst, 3) as usize);
        let (k, rank) = (e * hc, dw.ne[1] as usize);
        let out = dst.data as *mut f32;
        // `mix_rebuilt`: `xn` from the streams, and the down matmul's as the norm rounded it.
        let rebuilt: Option<(Vec<f32>, Vec<f32>)> = (!dst.src[5].is_null()).then(|| {
            let f =
                |i: usize, len| std::slice::from_raw_parts((*dst.src[i]).data as *const f32, len);
            let wide = |i: usize, len| {
                std::slice::from_raw_parts((*dst.src[i]).data as *const u16, len)
                    .iter()
                    .map(|&b| f32::from_bits(u32::from(b) << 16))
                    .collect::<Vec<f32>>()
            };
            let (sc, gamma) = (f(6, hc * n), f(7, k));
            let res = if (*dst.src[5]).type_ == types::BF16 {
                wide(5, k * n)
            } else {
                f(5, k * n).to_vec()
            };
            (
                (0..k * n)
                    .map(|i| (res[i] * sc[i / k * hc + i % k / e]) * gamma[i % k])
                    .collect(),
                wide(4, k * n),
            )
        });
        let col = |t: usize, down: bool| match &rebuilt {
            Some((mix, d)) => &(if down { d } else { mix })[t * k..(t + 1) * k],
            None => std::slice::from_raw_parts(
                (xn.data as *const u8).add(t * xn.nb[1]) as *const f32,
                k,
            ),
        };
        let mut lo = vec![0f32; rank * n];
        for r in 0..rank {
            let w = fp8_row(dw, ds, r, k);
            for t in 0..n {
                let v: f32 = w.iter().zip(col(t, true)).map(|(a, b)| a * b).sum();
                lo[t * rank + r] = lo_act(v, 1.0 / hc as f32);
            }
        }
        for i in 0..e {
            let rows: Vec<Vec<f32>> = (0..hc).map(|c| fp8_row(uw, us, c * e + i, rank)).collect();
            for t in 0..n {
                let l = &lo[t * rank..(t + 1) * rank];
                let x = col(t, false);
                let mut sum = 0f32;
                for (c, row) in rows.iter().enumerate() {
                    let g: f32 = row.iter().zip(l).map(|(a, b)| a * b).sum();
                    sum += x[c * e + i] * (1.0 / (1.0 + (-g).exp()));
                }
                *out.add(t * e + i) = scale * sum;
            }
        }
        for (j, v) in lo.iter().enumerate() {
            *out.add(e * n + j) = *v;
        }
    }
}

/// `legion_hc_fp8` of `src/cuda/hc_fp8.cu`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Params {
    down: *const u8,
    down_s: *const f32,
    up: *const u8,
    up_s: *const f32,
    xn: *const f32,
    lo: *mut f32,
    dst: *mut f32,
    part: *mut f32,
    k: i32,
    rank: i32,
    e: i32,
    n: i32,
    mma: i32,
    lo_scale: f32,
    scale: f32,
    xnb: *const u16,
    res: *const c_void,
    scales: *const f32,
    gamma: *const f32,
    res16: i32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_hc_fp8_mix_launch(p: *const Params, stream: *mut c_void) -> i32;
}

#[cfg(feature = "cuda")]
unsafe fn cuda_mix(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `mix` (its shapes passed `fits`), device tensors of the stream's
    // device.
    unsafe {
        let (dw, ds, uw, us, xn) = (
            &*dst.src[0],
            &*dst.src[1],
            &*dst.src[2],
            &*dst.src[3],
            &*dst.src[4],
        );
        let hc = param(dst, 0);
        let (e, n) = (param(dst, 2), param(dst, 3));
        // `mix_rebuilt`'s operands, null in `mix`'s node.
        let rebuilt = !dst.src[5].is_null();
        let src = |i: usize| {
            if rebuilt {
                (*dst.src[i]).data as *const f32
            } else {
                std::ptr::null()
            }
        };
        let gate = (dst.data as *mut f32).add((e * n) as usize);
        let p = Params {
            down: dw.data as *const u8,
            down_s: ds.data as *const f32,
            up: uw.data as *const u8,
            up_s: us.data as *const f32,
            xn: xn.data as *const f32,
            lo: gate,
            dst: dst.data as *mut f32,
            part: gate.add(dw.ne[1] as usize * n as usize),
            k: e * hc,
            rank: dw.ne[1] as i32,
            e,
            n,
            mma: param(dst, 4),
            lo_scale: 1.0 / hc as f32,
            scale: f32::from_bits(param(dst, 1) as u32),
            xnb: if rebuilt {
                xn.data as *const u16
            } else {
                std::ptr::null()
            },
            res: src(5) as *const c_void,
            scales: src(6),
            gamma: src(7),
            res16: i32::from(rebuilt && (*dst.src[5]).type_ == types::BF16),
        };
        match legion_hc_fp8_mix_launch(&p, stream) {
            0 => Ok(()),
            err => Err(format!("hc_fp8_mix: error {err}")),
        }
    }
}

#[cfg(test)]
mod tests;
