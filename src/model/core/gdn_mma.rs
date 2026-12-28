//! `legion serve --gdn-mma` (#781, #790): a gated DeltaNet prompt group that ggml-cuda would run
//! on its per-token kernel only because of its head counts goes to a chunked tensor-core kernel
//! instead, as an external op ([`crate::ggml::ExternalOp`]).
//!
//! ggml-cuda picks its chunked kernel (`gated-delta-net-mma.cu`) on sm_86, sm_89, sm_120 and the
//! GB10 for 16 key heads and 16, 32, 48 or 64 value heads only; the kernel reads key head
//! `h % n_k` for any count. Qwen3.8-Flash-Next has 16 key and 48 value heads, so one GPU runs the
//! chunked kernel; a tensor parallel rank holds 8 key and 24 value heads (#733) and fell back to
//! the per-token kernel: on two DGX Sparks a rank's recurrence took 954 ms per 8 prompt graphs,
//! one Spark's whole layer 767 ms (#758's op profile). Its rounding is the chunked kernel's, not
//! the per-token kernel's: a tensor parallel run's bits move, so the flag is opt-in. Groups
//! ggml-cuda already gives its chunked kernel keep ggml's op.
//!
//! The kernel is Legion's own port of ggml's (`src/cuda/gdn_mma.cu`, MIT; with Legion's flags its
//! SASS is that of ggml's source, checked on sm_86 and sm_121a), kernels only. This module holds the rest: the
//! shape gate ([`shapes_fit`]), ggml's schedule rule ([`Schedule`]: whole heads, or value slices
//! when whole heads leave half the SMs idle), the device facts it needs (compute capability and
//! SM count, read once per device) and the launch (`cudaLaunchKernel` with the grid, block and
//! shared memory chosen here).
//!
//! #1183: whole heads run `gdn_split<128, 16, 1, 1, 2>` ([`Schedule::WideTwo`]), ggml's
//! whole-head kernel with the same arithmetic in the same order (its bits) on 16 warps, each
//! owning one 8-column block of the state in registers (the MMA operands come from there), with
//! the next chunk's inputs copied into shared memory while the current one computes and warp
//! barriers only for the per-column steps. On compute capability 12.x
//! (the GB10, RTX 50) the groups ggml-cuda gives its own chunked kernel (one GPU's 16 key and 48
//! value heads of Qwen3.8-Flash-Next) come here by default for it ([`set_gdn_staged`]; `legion
//! serve --gdn-prompt-ggml` keeps ggml's op).

#[cfg(any(feature = "cuda", test))]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, AtomicI8, Ordering};

use super::gdn_scan;
use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

static GDN_MMA: ExternalOp = ExternalOp {
    name: "gdn_mma",
    // The CPU graphs keep ggml's op; this is the per-token reference (tests).
    cpu: gdn_scan::cpu_gdn_scan,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_gdn_mma),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// The head size the kernel takes (keys and values).
const HEAD: i64 = 128;

/// The fewest tokens of a group it takes (ggml's chunked kernel's floor): decode and MTP verify
/// groups keep ggml's op.
pub(super) const MIN_TOKENS: i64 = 64;

/// Tokens a CTA advances by (the kernel's `C`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const CHUNK: i64 = 16;

/// How [`gdn_mma`] spreads a group over the GPU: ggml's `select_gdn_mma_path` for NVIDIA GPUs.
/// The discriminants index `legion_gdn_mma_kernels` (`src/cuda/gdn_mma.cu`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) enum Schedule {
    /// Four CTAs a head, 32 value columns each, at one CTA an SM (`gdn_single<16, 32, 1>`).
    Slices = 0,
    /// As [`Schedule::Slices`], with launch bounds for two CTAs an SM (`gdn_single<16, 32, 2>`).
    SlicesTwo = 1,
    /// One CTA a head (`gdn_single<16, 128>`).
    Heads = 2,
    /// As [`Schedule::Heads`], the inputs staged through shared memory (`gdn_staged<16>`, the
    /// same bits; #1183 round 8).
    Staged = 3,
    /// Two CTAs a head, 64 value columns each, two CTAs an SM (`gdn_split<64, 8, 1, 2>`): the
    /// staged kernel's bits, each CTA recomputing the chunk's Gram, P and inverse.
    Pair = 4,
    /// One CTA of 16 warps a head (`gdn_split<128, 16, 1, 1>`), the same bits.
    Wide = 5,
    /// One CTA of 8 warps a head (`gdn_split<128, 8, 2, 1>`, the staged kernel's layout with
    /// warp barriers for the per-column steps), the same bits.
    Lean = 6,
    /// [`Schedule::Wide`] with two input buffers, the next chunk's whole inputs copied while
    /// the current one computes (`gdn_split<128, 16, 1, 1, 2>`), the same bits: what
    /// [`Schedule::Heads`] runs when [`set_gdn_staged`] is on, on a [`STAGED_GPU`], and the
    /// inputs are 16-byte aligned (a GB10 layer of 4K prompt tokens: 1.45 ms staged, 1.33 ms).
    WideTwo = 7,
}

/// Kernels in `legion_gdn_mma_kernels`.
#[cfg(feature = "cuda")]
const KERNELS: usize = 15;

/// The table's [`Schedule::WideTwo`] with the gated output norm (`gdn_split<128, 16, 1, 1, 2,
/// true>`, the same shared memory; [`gdn_mma_gn`]).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const GN_KERNEL: usize = 8;

/// [`GN_KERNEL`] writing the norm's rows as FP8 codes (`gdn_split<128, 16, 1, 1, 2, true,
/// true>`; [`codes_on`]).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const CODES_KERNEL: usize = 9;

/// [`CODES_KERNEL`]'s dynamic shared memory: [`Schedule::WideTwo`]'s, then each warp's BF16 row
/// of three chunks (16 x 128 x 3) and a chunk's amax slots (16 x [`CODES_HEADS`] words), as
/// `gdn_mma.cu`'s `codes_shared` (static_asserted there).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const CODES_SMEM: usize = 85376 + 2 * 3 * 16 * 128 + 4 * 16 * CODES_HEADS as usize;

/// [`GN_KERNEL`] with a chunk's z rows copied one chunk ahead and the Gram under the
/// projections (`gdn_ahead<false>`, the same bits; [`set_gdn_ahead`]).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const AHEAD_GN_KERNEL: usize = 10;

/// [`CODES_KERNEL`] likewise (`gdn_ahead<true>`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const AHEAD_CODES_KERNEL: usize = 11;

/// [`AHEAD_GN_KERNEL`]'s dynamic shared memory, as `gdn_mma.cu`'s `ahead_shared` (static_asserted
/// there): q and k (BF16 halves, 16 x 128), p and the inverse (16 x 16), delta and solved (16 x
/// 128), the Gram's lower triangle, prefix and beta (F32), then one F32 buffer of q, k, g and beta
/// and two of v and z.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const AHEAD_SMEM: usize =
    4 * 4 * 16 * 128 + 2 * 4 * 16 * 16 + 4 * (16 * 16 + 2 * 16) + 4 * (6 * 16 * 128 + 2 * 16);

/// [`AHEAD_CODES_KERNEL`]'s: [`AHEAD_SMEM`] and [`CODES_SMEM`]'s ring and slots.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const AHEAD_CODES_SMEM: usize = AHEAD_SMEM + CODES_SMEM - 85376;

/// [`AHEAD_GN_KERNEL`] with the layer's conv folded in (`gdn_ahead<false, true>`, #1392 part 4;
/// [`gdn_mma_gn_conv`]).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const AHEAD_CONV_KERNEL: usize = 12;

/// The taps of the conv [`AHEAD_CONV_KERNEL`] takes.
const CONV_TAPS: i64 = 4;

/// [`AHEAD_CONV_KERNEL`]'s dynamic shared memory, as `gdn_mma.cu`'s `ahead_conv_shared`
/// (static_asserted there): [`AHEAD_SMEM`]'s matrices and small arrays, one buffer of a chunk's
/// raw q, k and v rows with the 3 inputs before it (19 x 128 each), g and beta, the conv's v
/// values, two z buffers (16 x 128 each) and the taps (3 x 4 x 128), F32.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const AHEAD_CONV_SMEM: usize = 4 * 4 * 16 * 128
    + 2 * 4 * 16 * 16
    + 4 * (16 * 16 + 2 * 16)
    + 4 * (3 * 19 * 128 + 2 * 16 + 3 * 16 * 128 + 3 * 4 * 128);

/// [`AHEAD_CONV_KERNEL`] split into producers and consumers over one co-resident grid
/// (`gdn_pipe`, #1392; [`set_gdn_pipe`]): the same bits.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const PIPE_KERNEL: usize = 13;

/// [`PIPE_KERNEL`] with two consumers a value head, 64 of its columns each (`gdn_pipe<2>`, #1375):
/// the same bits and shared memory, for a GPU with the SMs for them beside the producers.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const PIPE_SPLIT_KERNEL: usize = 14;

/// Whether [`PIPE_SPLIT_KERNEL`] runs where the GPU has the SMs (off only in tests, to compare).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
static PIPE_SPLIT: AtomicBool = AtomicBool::new(true);

/// CTAs of a [`PIPE_KERNEL`] or (true) [`PIPE_SPLIT_KERNEL`] launch for `h` value and `h_k` key
/// heads on `sms` SMs. At most 4 producers a key head: a producer's next item is then fewer
/// chunks ahead than the ring's slots (the kernel's waits cannot close a cycle). Two consumers a
/// head only beside all those producers, which feed them twice as fast.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn pipe_ctas(h: i64, h_k: i64, sms: i64) -> (i64, bool) {
    let np = 4 * h_k;
    if PIPE_SPLIT.load(Ordering::Relaxed) && 2 * h + np <= sms {
        (2 * h + np, true)
    } else {
        (h + (sms - h).min(4 * h_k), false)
    }
}

/// [`PIPE_KERNEL`]'s dynamic shared memory, the larger of `gdn_mma.cu`'s `pipe_prod_shared` (a
/// producer: q and k as BF16 halves, 4 value heads' P, inverse, Gram, prefix and beta, the raw
/// rows of q, k and 4 v heads, 19 x 128 each, their gates and conv taps) and `pipe_cons_shared`
/// (static_asserted there).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const PIPE_SMEM: usize = 100352;

/// [`PIPE_KERNEL`]'s warps a CTA: 16 compute warps and a loader warp (a consumer) or a
/// publisher warp (a producer).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const PIPE_WARPS: u32 = 17;

/// Warps of a [`PIPE_SPLIT_KERNEL`] CTA (`HALF_THREADS / 32`: a consumer's 8 compute, 2 loader and
/// 8 norm warps).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const PIPE_SPLIT_WARPS: u32 = 18;

/// Chunk slots in [`PIPE_KERNEL`]'s ring (`PIPE_RING`): how far its producers may run ahead.
const PIPE_RING: usize = 8;

/// Bytes of a ring slot's part for a key head (`pipe_qk`: q and k, BF16 halves, 16 x 128) and
/// for a value head (`pipe_head`: P and the inverse as BF16 halves, prefix, beta, and the
/// conv's v values, 16 x 128 F32).
const PIPE_QK: usize = 16384;
const PIPE_HEAD: usize = 10368;

/// Most value heads a key head [`PIPE_KERNEL`] takes (`PIPE_R`).
const PIPE_R: i64 = 4;

/// Fewest producer CTAs (SMs past the value heads) [`PIPE_KERNEL`] runs with; fewer and the
/// prepare side would hold the consumers back, so [`AHEAD_CONV_KERNEL`] runs instead.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const PIPE_MIN_PRODUCERS: i64 = 8;

/// [`PIPE_KERNEL`]'s scratch for `h` value and `h_k` key heads: the ring's bytes, then the
/// flags' (zeroed before each launch).
pub(super) fn pipe_bytes(h: i64, h_k: i64) -> (usize, usize) {
    let slot = h_k as usize * PIPE_QK + h as usize * PIPE_HEAD;
    (
        PIPE_RING * slot,
        // The ready flags, two consumers' progress a head, and the row sums they post each other
        // (`pipe_half`: 8 warps, 4 chunks, 4 words of 8 bytes).
        4 * (PIPE_RING * h_k as usize + (2 + 2 * 8 * 4 * 4 * 2) * h as usize),
    )
}

/// Whether [`gdn_mma_gn_conv`] nodes made from now on carry [`PIPE_KERNEL`]'s scratch and run
/// it where the GPU has the SMs (on by default, `legion serve --no-gdn-pipe` turns it off).
static PIPE: AtomicBool = AtomicBool::new(true);

/// Sets whether the folded conv's delta rule runs split into producers (the conv, norms, gates,
/// Gram, inverse and P of the chunks, on the SMs the heads leave idle) and consumers (the state's
/// recurrence), `gdn_pipe` (#1392: the same bits; `legion serve --no-gdn-pipe` turns it off for
/// comparisons). For graphs built from now on.
pub fn set_gdn_pipe(on: bool) {
    PIPE.store(on, Ordering::Relaxed);
}

/// Whether a folded conv's node of `h` value and `h_k` key heads takes [`PIPE_KERNEL`]'s
/// scratch: switched on, whole value heads a key head, at most [`PIPE_R`] of them.
pub(super) fn pipe_fits(h: i64, h_k: i64) -> bool {
    PIPE.load(Ordering::Relaxed) && h_k > 0 && h % h_k == 0 && h / h_k <= PIPE_R
}

/// Most value heads [`CODES_KERNEL`] takes (`CODES_HEADS` in `gdn_mma.cu`): one GPU's heads of
/// Qwen3.8-Flash-Next.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const CODES_HEADS: i64 = 48;

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl Schedule {
    /// ggml's rule for `heads` value heads of `seqs` sequences on `sms` SMs: value slices when
    /// whole heads leave at least half the SMs idle, at one CTA an SM (a bigger register budget)
    /// when even the slices fit one wave.
    pub(super) fn pick(heads: i64, seqs: i64, sms: i64) -> Self {
        let blocks = heads * seqs;
        if blocks * 2 <= sms {
            if blocks * 4 <= sms {
                Schedule::Slices
            } else {
                Schedule::SlicesTwo
            }
        } else {
            Schedule::Heads
        }
    }

    /// The value columns a CTA owns (the kernel's `V`).
    pub(super) fn cols(self) -> i64 {
        match self {
            Schedule::Slices | Schedule::SlicesTwo => 32,
            Schedule::Pair => 64,
            Schedule::Heads
            | Schedule::Staged
            | Schedule::Wide
            | Schedule::Lean
            | Schedule::WideTwo => HEAD,
        }
    }

    /// Warps of a CTA (`dim3(32, warps)`).
    pub(super) fn warps(self) -> u32 {
        if matches!(self, Schedule::Wide | Schedule::WideTwo) {
            16
        } else {
            8
        }
    }

    /// Whether the kernel copies its inputs with cp.async (16-byte aligned q, k and v rows,
    /// [`Args::staged_aligned`]).
    pub(super) fn staged(self) -> bool {
        matches!(
            self,
            Schedule::Staged | Schedule::Pair | Schedule::Wide | Schedule::Lean | Schedule::WideTwo
        )
    }

    /// CTAs for `heads` value heads of `seqs` sequences.
    pub(super) fn grid(self, heads: i64, seqs: i64) -> i64 {
        heads * seqs * (HEAD / self.cols())
    }

    /// Dynamic shared memory of a CTA: `sizeof(shared<C, V>)` in `gdn_mma.cu` (its
    /// static_asserts check these numbers), BF16 high and low halves of q and k (C x 128), p and
    /// the inverse (C x C), delta (C x V) and the state (128 x V); C x C + 2 C floats; rounded up
    /// to 128 bytes. [`Schedule::Staged`] (`staged_shared<16>`): q, k, delta and the solved
    /// rows (C x 128), p and the inverse, the same floats, and two buffers of a chunk's F32 q, k
    /// and v rows, g and beta. The split kernels (`split_shared<V>`): q and k (C x 128), p and
    /// the inverse, delta and the solved rows (C x V), the same floats, and one buffer of a
    /// chunk's F32 q and k rows, g, beta and v rows (C x V).
    pub(super) fn smem(self) -> usize {
        let (c, v, d) = (CHUNK as usize, self.cols() as usize, HEAD as usize);
        let bytes = match self {
            Schedule::Staged => {
                2 * 2 * (4 * c * d + 2 * c * c) + 4 * (c * c + 2 * c) + 2 * 4 * (3 * c * d + 2 * c)
            }
            Schedule::Pair | Schedule::Wide | Schedule::Lean | Schedule::WideTwo => {
                let stages = if self == Schedule::WideTwo { 2 } else { 1 };
                2 * 2 * (2 * c * d + 2 * c * c + 2 * c * v)
                    + 4 * (c * c + 2 * c)
                    + stages * 4 * (2 * c * d + 2 * c + c * v)
            }
            Schedule::Slices | Schedule::SlicesTwo | Schedule::Heads => {
                let bf16s = 2 * c * d + 2 * c * c + c * v + d * v;
                2 * 2 * bf16s + 4 * (c * c + 2 * c)
            }
        };
        bytes.div_ceil(128) * 128
    }
}

/// Whether graphs built from now on use [`gdn_mma`] ([`set_gdn_mma`]).
static ON: AtomicBool = AtomicBool::new(false);

/// Whether the engine's GPU has the kernel's tensor cores (compute capability 8.0 or later),
/// set when the engine loads ([`set_gpu`]): the answer for a group whose state names no device
/// ([`gpu_for`]).
static GPU: AtomicBool = AtomicBool::new(false);

/// Sets whether graphs built from now on use [`gdn_mma`] where it fits (off by default; `legion
/// serve --gdn-mma`).
pub fn set_gdn_mma(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// The engine's GPU's compute capability (`cc`, major and minor): the kernel needs 8.0 or later,
/// and the groups ggml-cuda keeps come here on 12.0 and 12.1 only ([`STAGED_GPU`]). These are the
/// answers for a group whose state names no device ([`gpu_for`], [`staged_for`]).
pub fn set_gpu(cc: Option<(i32, i32)>) {
    GPU.store(gpu_takes(cc.map(|c| c.0)), Ordering::Relaxed);
    STAGED_GPU.store(staged_gpu(cc), Ordering::Relaxed);
}

/// Whether a GPU of compute capability major `cc_major` has the kernel's tensor cores.
pub(super) fn gpu_takes(cc_major: Option<i32>) -> bool {
    cc_major.is_some_and(|m| m >= 8)
}

/// Whether the GPU of device `dev` (the state's) runs the kernel, asked per device (#1201: a box
/// may hold GPUs of different architectures); the engine's answer where `dev` is unknown.
fn gpu_for(dev: Option<usize>) -> bool {
    gpu_for_by(dev, GPU.load(Ordering::Relaxed), crate::hw::per_device::cc)
}

/// [`gpu_for`] with the engine's answer `engine` and the compute capabilities `cc_of` gives.
pub(super) fn gpu_for_by(
    dev: Option<usize>,
    engine: bool,
    cc_of: impl FnOnce(usize) -> Option<(i32, i32)>,
) -> bool {
    crate::hw::per_device::pick_by(dev, engine, |cc| gpu_takes(cc.map(|c| c.0)), cc_of)
}

/// Compute capability 12.0 (RTX 50) and 12.1 (the GB10): the consumer Blackwell GPUs ggml-cuda
/// gives its chunked kernel to (`GGML_CUDA_CC_BLACKWELL`, `GGML_CUDA_CC_DGX_SPARK`); an RTX 40 /
/// L40S too under `--ada-prompt-kernels` (#1467).
fn staged_gpu(cc: Option<(i32, i32)>) -> bool {
    matches!(cc, Some((12, 0 | 1))) || crate::hw::per_device::ada_prompt(cc)
}

/// Whether device `dev` (the state's, or the launch's) is one [`STAGED`] takes ggml-cuda's
/// groups on ([`staged_gpu`]), asked per device like [`gpu_for`]; the engine's answer
/// ([`STAGED_GPU`]) where `dev` is unknown.
fn staged_for(dev: Option<usize>) -> bool {
    staged_for_by(
        dev,
        STAGED_GPU.load(Ordering::Relaxed),
        crate::hw::per_device::cc,
    )
}

/// [`staged_for`] with the engine's answer `engine` and the compute capabilities `cc_of` gives.
pub(super) fn staged_for_by(
    dev: Option<usize>,
    engine: bool,
    cc_of: impl FnOnce(usize) -> Option<(i32, i32)>,
) -> bool {
    crate::hw::per_device::pick_by(dev, engine, staged_gpu, cc_of)
}

/// Whether whole heads run [`Schedule::WideTwo`] and the groups ggml-cuda runs on its own chunked kernel
/// come to [`gdn_mma`] for it (on by default; `legion serve --gdn-prompt-ggml` turns it off).
static STAGED: AtomicBool = AtomicBool::new(true);

/// Whether the engine's GPU is one [`STAGED`] takes ggml-cuda's groups on ([`staged_gpu`]):
/// ggml-cuda runs its chunked kernel for them there, and the staged kernels were measured on the GB10
/// (#1183).
static STAGED_GPU: AtomicBool = AtomicBool::new(false);

/// Sets whether whole heads run [`Schedule::WideTwo`] (the same bits as ggml's whole-head
/// kernel) and,
/// on compute capability 12.x, whether the prompt groups ggml-cuda gives its own chunked kernel
/// run it here instead (on by default; `legion serve --gdn-prompt-ggml` turns it off).
pub fn set_gdn_staged(on: bool) {
    STAGED.store(on, Ordering::Relaxed);
}

/// Whether the gated-norm kernels ([`GN_KERNEL`], [`CODES_KERNEL`]) run as `gdn_ahead`
/// ([`AHEAD_GN_KERNEL`], [`AHEAD_CODES_KERNEL`]; on by default, `legion serve --no-gdn-ahead`
/// turns it off).
static AHEAD: AtomicBool = AtomicBool::new(true);

/// Sets whether the gated-norm prompt kernels copy a chunk's z rows one chunk ahead and run the
/// Gram under the projections (#1183: the same arithmetic in the same order, so the same bits;
/// on by default, `legion serve --no-gdn-ahead` turns it off).
pub fn set_gdn_ahead(on: bool) {
    AHEAD.store(on, Ordering::Relaxed);
}

/// A kernel forced for every launch (`legion gdn-bench --prompt`): a [`Schedule`] discriminant,
/// or -1 for the schedule rule.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
static FORCE: AtomicI8 = AtomicI8::new(-1);

/// Forces kernel `s` for every launch from now on, or the schedule rule again with `None`
/// (`legion gdn-bench --prompt`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) fn force_schedule(s: Option<Schedule>) {
    FORCE.store(s.map_or(-1, |s| s as i8), Ordering::Relaxed);
}

/// Whether ggml-cuda gives a group of `n_k` key and `n_v` value heads its chunked kernel itself.
fn ggml_takes(n_k: i64, n_v: i64) -> bool {
    n_k == 16 && [16, 32, 48, 64].contains(&n_v)
}

/// Whether ggml-cuda runs a group of `n_k` key and `n_v` value heads token after token and
/// [`gdn_mma`] leaves it there (`--gdn-mma` off): the groups [`gdn_scan`] takes on compute
/// capability 12.x (#1133: a tensor parallel rank's share).
pub(super) fn ggml_per_token(n_k: i64, n_v: i64) -> bool {
    !ggml_takes(n_k, n_v) && !ON.load(Ordering::Relaxed)
}

/// Whether [`gdn_mma`] takes a group of `n_k` key and `n_v` value heads: the ones ggml-cuda keeps
/// on its per-token kernel with `--gdn-mma`; ggml-cuda's own with [`set_gdn_staged`] on a
/// compute capability 12.x GPU (device `dev`'s, [`staged_for`]).
fn takes(n_k: i64, n_v: i64, dev: Option<usize>) -> bool {
    if ggml_takes(n_k, n_v) {
        STAGED.load(Ordering::Relaxed) && staged_for(dev)
    } else {
        ON.load(Ordering::Relaxed)
    }
}

/// Whether a prompt group of these shapes fits the op: heads of [`HEAD`], value heads a multiple
/// of the key heads, at least [`MIN_TOKENS`] tokens (ggml-cuda's floor for its chunked kernel,
/// so a group under it keeps ggml's per-token op either way), a grid of at most `i32::MAX` CTAs
/// in any schedule (ggml's bound), and the layouts the kernel reads (q and k alike with
/// contiguous rows, v rows contiguous, g, beta and the state contiguous). Which head counts the
/// op takes is [`fits`]'s choice.
pub(super) fn shapes_fit(
    q: Tensor<'_>,
    k: Tensor<'_>,
    v: Tensor<'_>,
    g: Tensor<'_>,
    beta: Tensor<'_>,
    state: Tensor<'_>,
) -> bool {
    let ([head_k, n_k, nt, nsq], [head_v, n_v, ntv, ns]) = (q.ne(), v.ne());
    [q, k, v, g, beta, state]
        .iter()
        .all(|t| t.ty() == types::F32)
        && head_k == HEAD
        && head_v == HEAD
        && nt == ntv
        && nt >= MIN_TOKENS
        && n_k > 0
        && n_v > 0
        && n_v % n_k == 0
        && nsq > 0
        && ns > 0
        && ns % nsq == 0
        && ns <= i32::MAX as i64 / (n_v * 4)
        && k.ne() == q.ne()
        && k.nb() == q.nb()
        && [q, v].iter().all(|t| t.nb()[0] == 4)
        && g.ne() == [1, n_v, nt, ns]
        && beta.ne() == g.ne()
        && [g, beta, state].iter().all(|t| t.is_contiguous())
        && state.ne() == [HEAD, HEAD, n_v, ns]
}

/// Whether [`gdn_mma`] takes this prompt group: switched on for its head counts ([`takes`]), a
/// CUDA build, the state in the memory of one GPU with the kernel's tensor cores ([`gpu_for`];
/// the CPU graph is the reference and keeps ggml's op), and [`shapes_fit`].
pub(super) fn fits(
    q: Tensor<'_>,
    k: Tensor<'_>,
    v: Tensor<'_>,
    g: Tensor<'_>,
    beta: Tensor<'_>,
    state: Tensor<'_>,
) -> bool {
    takes(q.ne()[1], v.ne()[1], state.cuda_device())
        && cfg!(feature = "cuda")
        && !state.is_host_view()
        && !state.is_meta()
        && shapes_fit(q, k, v, g, beta, state)
        && gpu_for(state.cuda_device())
}

/// ggml's `gated_delta_net(q, k, v, g, beta, state, 1)` on its chunked kernel: the same shape
/// out (`[128 * H, n_tokens * n_seqs + 128 * n_seqs]`: the tokens' outputs, then the final
/// states), so the caller's views of the result do not change.
pub(super) fn gdn_mma<'a>(
    ctx: &'a Context,
    q: Tensor<'a>,
    k: Tensor<'a>,
    v: Tensor<'a>,
    g: Tensor<'a>,
    beta: Tensor<'a>,
    state: Tensor<'a>,
) -> Tensor<'a> {
    assert!(shapes_fit(q, k, v, g, beta, state), "gdn_mma: shapes");
    let [s_v, h, nt, ns] = v.ne();
    ctx.external(
        &GDN_MMA,
        types::F32,
        [s_v * h, nt * ns + s_v * ns, 1, 1],
        &[q, k, v, g, beta, state],
    )
}

/// The kernel's argument, `legion_gdn_mma_args` in `src/cuda/gdn_mma.cu` (ggml's
/// `ggml_cuda_gdn_mma_args` without `eligible`, then the gated output norm's; 232 bytes,
/// checked on both sides): q/k element (i, head, t, seq) at `i + head * sq[0] + t * sq[1] +
/// (seq / rq3) * sq[2]` floats, key head `h % h_k` for value head `h`; v at `i + h * sv[0] + t *
/// sv[1] + seq * sv[2]`; g and beta (h, t, seq) at `h * sb[0] + t * sb[1] + seq * sb[2]`;
/// `state` and `state_out` `[128, 128, h, n_seqs]` contiguous; `dst` the tokens' outputs, `[128
/// * h, n_tokens * n_seqs]`. The norm (one sequence, [`GN_KERNEL`] only): token t's z row at `z
/// + t * z_ld`, `norm_w` `head_v` floats, BF16 rows `[128 * h, n_tokens]` to `gout`; with
/// [`CODES_KERNEL`] instead the rows' FP8 codes and scales to `codes` and `scales`, `slots`
/// (`[h, n_tokens]` words, zeroed) the CTAs' amaxes ([`codes_layout`]); with `f32_out`
/// nonzero the norm's F32 values to `dst` instead of `gout` ([`norm_f32_on`]).
#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[repr(C)]
pub(super) struct Args {
    q: *const f32,
    k: *const f32,
    v: *const f32,
    g: *const f32,
    beta: *const f32,
    state: *const f32,
    dst: *mut f32,
    state_out: *mut f32,
    h: i64,
    h_k: i64,
    n_tokens: i64,
    n_seqs: i64,
    rq3: i64,
    sq: [i64; 3],
    sv: [i64; 3],
    sb: [i64; 3],
    scale: f32,
    z: *const f32,
    z_ld: i64,
    norm_w: *const f32,
    gout: *mut c_void,
    eps: f32,
    silu: i32,
    head_v: i32,
    f32_out: i32,
    codes: *mut u8,
    scales: *mut f32,
    slots: *mut u32,
    conv_w: *const f32,
    conv_state: *const f32,
    conv_hist: *mut f32,
    conv_kc: i32,
    conv_vc: i32,
    conv_eps: f32,
    conv_scale: f32,
    pipe: *mut c_void,
}

#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl Args {
    /// Whether the staged kernels ([`Schedule::staged`]) can copy the q, k and v rows in 16-byte pieces: the pointers 16-byte
    /// aligned and the strides whole multiples of 4 floats.
    fn staged_aligned(&self) -> bool {
        [self.q, self.k, self.v]
            .iter()
            .all(|p| (*p as usize).is_multiple_of(16))
            && self.sq.iter().chain(&self.sv).all(|s| s % 4 == 0)
    }

    /// Whether [`GN_KERNEL`] can copy the z rows in 16-byte pieces (one sequence).
    fn gn_aligned(&self) -> bool {
        self.n_seqs == 1 && (self.z as usize).is_multiple_of(16) && self.z_ld % 4 == 0
    }
}

#[cfg(feature = "cuda")]
mod launch {
    use std::os::raw::{c_int, c_void};
    use std::sync::atomic::{AtomicI8, AtomicI32, Ordering};

    use super::{
        AHEAD, AHEAD_CODES_KERNEL, AHEAD_CODES_SMEM, AHEAD_CONV_KERNEL, AHEAD_CONV_SMEM,
        AHEAD_GN_KERNEL, AHEAD_SMEM, Args, CODES_HEADS, CODES_KERNEL, CODES_SMEM, FORCE, GN_KERNEL,
        KERNELS, PIPE_KERNEL, PIPE_MIN_PRODUCERS, PIPE_SMEM, PIPE_SPLIT_KERNEL, PIPE_SPLIT_WARPS,
        PIPE_WARPS, Ran, STAGED, Schedule, pipe_ctas, staged_for,
    };

    /// `dim3`.
    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    unsafe extern "C" {
        /// The kernels as the CUDA runtime knows them (their host stubs), indexed by
        /// [`Schedule`].
        static legion_gdn_mma_kernels: [*const c_void; KERNELS];
        fn cudaLaunchKernel(
            func: *const c_void,
            grid: Dim3,
            block: Dim3,
            args: *mut *mut c_void,
            shared: usize,
            stream: *mut c_void,
        ) -> c_int;
        fn cudaGetDevice(device: *mut c_int) -> c_int;
        fn cudaDeviceGetAttribute(value: *mut c_int, attr: c_int, device: c_int) -> c_int;
        fn cudaFuncSetAttribute(func: *const c_void, attr: c_int, value: c_int) -> c_int;
        fn cudaGetLastError() -> c_int;
        fn cudaLaunchKernelExC(
            config: *const LaunchConfig,
            func: *const c_void,
            args: *mut *mut c_void,
        ) -> c_int;
        fn cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            blocks: *mut c_int,
            func: *const c_void,
            block_size: c_int,
            smem: usize,
        ) -> c_int;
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

    // The runtime's layouts (CUDA 12+): a 72-byte attribute, a 56-byte config.
    const _: () = assert!(std::mem::size_of::<LaunchAttribute>() == 72);
    const _: () = assert!(std::mem::size_of::<LaunchConfig>() == 56);

    /// `cudaLaunchAttributeCooperative`.
    const LAUNCH_ATTR_COOPERATIVE: c_int = 2;
    /// `cudaDevAttrCooperativeLaunch`.
    const DEV_ATTR_COOPERATIVE: c_int = 95;

    /// Each device's co-resident [`PIPE_KERNEL`] CTAs (its blocks an SM at [`PIPE_SMEM`] times
    /// its SMs): 0 not yet read, -1 none (no cooperative launch, or the queries failed).
    static PIPE_RESIDENT: [AtomicI32; DEVICES] = [const { AtomicI32::new(0) }; DEVICES];

    /// [`PIPE_RESIDENT`] of device `dev` (opted in already), read once.
    fn pipe_resident(dev: usize, sms: i64) -> i64 {
        let slot = &PIPE_RESIDENT[dev];
        let mut n = slot.load(Ordering::Relaxed);
        if n == 0 {
            let (mut coop, mut per_sm) = (0, 0);
            // SAFETY: plain queries of a kernel of the table and the current device.
            n = unsafe {
                if cudaDeviceGetAttribute(&mut coop, DEV_ATTR_COOPERATIVE, dev as c_int) == 0
                    && coop != 0
                    && cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                        &mut per_sm,
                        legion_gdn_mma_kernels[PIPE_KERNEL],
                        32 * PIPE_WARPS as c_int,
                        PIPE_SMEM,
                    ) == 0
                    && per_sm > 0
                {
                    (per_sm as i64 * sms).min(i32::MAX as i64) as i32
                } else {
                    cudaGetLastError();
                    -1
                }
            };
            slot.store(n, Ordering::Relaxed);
        }
        n as i64
    }

    const DEV_ATTR_SMS: c_int = 16;
    const DEV_ATTR_CC_MAJOR: c_int = 75;
    const FUNC_ATTR_MAX_DYNAMIC_SHARED: c_int = 8;
    /// `cudaFuncAttributePreferredSharedMemoryCarveout` and `cudaSharedmemCarveoutMaxShared`.
    const FUNC_ATTR_CARVEOUT: c_int = 9;
    const CARVEOUT_MAX_SHARED: c_int = 100;

    /// Devices the caches below cover.
    const DEVICES: usize = 64;

    /// SMs of each device; 0 not yet read, -1 a device the kernels cannot run on (compute
    /// capability under 8.0, or the queries failed).
    static SMS: [AtomicI32; DEVICES] = [const { AtomicI32::new(0) }; DEVICES];

    /// Each device's shared-memory opt-in of each kernel: 0 not yet, 1 done, -1 refused (more
    /// than the device's opt-in limit).
    static SMEM: [[AtomicI8; KERNELS]; DEVICES] =
        [const { [const { AtomicI8::new(0) }; KERNELS] }; DEVICES];

    /// The current device and its SMs, read once per device (ggml's `ggml_cuda_info().devices[
    /// device].nsm` and `ampere_mma_available(cc)`).
    fn device() -> Result<(usize, i64), String> {
        let mut dev: c_int = 0;
        // SAFETY: plain queries of the current device.
        unsafe {
            if cudaGetDevice(&mut dev) != 0 || !(0..DEVICES as c_int).contains(&dev) {
                return Err("gdn_mma: no current device".into());
            }
            let slot = &SMS[dev as usize];
            let mut sms = slot.load(Ordering::Relaxed);
            if sms == 0 {
                let (mut n, mut major) = (0, 0);
                sms = if cudaDeviceGetAttribute(&mut n, DEV_ATTR_SMS, dev) == 0
                    && cudaDeviceGetAttribute(&mut major, DEV_ATTR_CC_MAJOR, dev) == 0
                    && major >= 8
                    && n > 0
                {
                    n
                } else {
                    cudaGetLastError();
                    -1
                };
                slot.store(sms, Ordering::Relaxed);
            }
            if sms < 0 {
                return Err("gdn_mma: the GPU cannot run the kernel".into());
            }
            Ok((dev as usize, sms as i64))
        }
    }

    /// Kernel `k`'s dynamic shared memory: schedule `s`'s, [`CODES_SMEM`] or gdn_ahead's.
    fn smem(s: Schedule, k: usize) -> usize {
        match k {
            CODES_KERNEL => CODES_SMEM,
            AHEAD_GN_KERNEL => AHEAD_SMEM,
            AHEAD_CODES_KERNEL => AHEAD_CODES_SMEM,
            AHEAD_CONV_KERNEL => AHEAD_CONV_SMEM,
            PIPE_KERNEL | PIPE_SPLIT_KERNEL => PIPE_SMEM,
            _ => s.smem(),
        }
    }

    /// Gives kernel `k` of the table (schedule `s`'s, a gated-norm or a codes kernel) its
    /// dynamic shared memory on device `dev`, once (ggml's `init`); the two-CTAs-an-SM kernel
    /// also asks for the whole shared-memory carveout.
    fn opt_in(dev: usize, s: Schedule, k: usize) -> bool {
        let slot = &SMEM[dev][k];
        let mut state = slot.load(Ordering::Relaxed);
        if state == 0 {
            // SAFETY: a kernel of the table and its shared memory size.
            state = unsafe {
                let func = legion_gdn_mma_kernels[k];
                if cudaFuncSetAttribute(func, FUNC_ATTR_MAX_DYNAMIC_SHARED, smem(s, k) as c_int)
                    == 0
                    && (s != Schedule::Pair
                        || cudaFuncSetAttribute(func, FUNC_ATTR_CARVEOUT, CARVEOUT_MAX_SHARED) == 0)
                {
                    1
                } else {
                    cudaGetLastError();
                    -1
                }
            };
            slot.store(state, Ordering::Relaxed);
        }
        state > 0
    }

    /// The schedule forced by [`super::force_schedule`], if any.
    fn forced() -> Option<Schedule> {
        match FORCE.load(Ordering::Relaxed) {
            0 => Some(Schedule::Slices),
            1 => Some(Schedule::SlicesTwo),
            2 => Some(Schedule::Heads),
            3 => Some(Schedule::Staged),
            4 => Some(Schedule::Pair),
            5 => Some(Schedule::Wide),
            6 => Some(Schedule::Lean),
            7 => Some(Schedule::WideTwo),
            _ => None,
        }
    }

    /// Whether the current device would run [`PIPE_KERNEL`] for `h` value and `h_k` key heads
    /// ([`run`]'s gate, given the node's scratch and aligned taps): at least
    /// [`PIPE_MIN_PRODUCERS`] SMs past the heads, its shared memory opted in and the grid
    /// co-resident under a cooperative launch. The GPU tests skip pipe-only cases elsewhere.
    #[cfg(test)]
    pub(super) fn pipe_runs(h: i64, h_k: i64) -> bool {
        let Ok((dev, sms)) = device() else {
            return false;
        };
        let (ctas, split) = pipe_ctas(h, h_k, sms);
        h + PIPE_MIN_PRODUCERS <= sms
            && opt_in(dev, Schedule::WideTwo, PIPE_KERNEL)
            && opt_in(dev, Schedule::WideTwo, pipe_kernel(split))
            && ctas <= pipe_resident(dev, sms)
    }

    /// Launches `a` on `stream` with ggml's schedule for the current device; whole heads on
    /// [`Schedule::WideTwo`] where [`STAGED`] is on, on a device [`staged_for`] picks, and
    /// [`Args::staged_aligned`]. With `gn` (a gated output norm in `a`), [`GN_KERNEL`] where
    /// that schedule is picked and [`Args::gn_aligned`], and with `codes` too (`a`'s codes,
    /// scales and zeroed slots) [`CODES_KERNEL`] where its grid is co-resident: at most
    /// [`CODES_HEADS`] heads, one CTA an SM; their gdn_ahead forms where [`AHEAD`] is on.
    /// With `conv` (`a`'s q, k and v the conv's raw input, [`super::gdn_mma_gn_conv`]) always
    /// [`AHEAD_CONV_KERNEL`] on whole heads (nothing else reads those rows), or with `a.pipe`
    /// (its scratch, flags zeroed) [`PIPE_KERNEL`] over all SMs where they leave at least
    /// [`PIPE_MIN_PRODUCERS`] producers. Returns which ran.
    pub(super) fn run(
        a: &mut Args,
        stream: *mut c_void,
        gn: bool,
        codes: bool,
        conv: bool,
    ) -> Result<Ran, String> {
        let (dev, sms) = device()?;
        if conv {
            let s = Schedule::WideTwo;
            let k = AHEAD_CONV_KERNEL;
            if !(gn && !codes && a.staged_aligned() && a.gn_aligned()) {
                return Err(
                    "gdn_mma: the folded conv needs aligned rows and the norm's rows".into(),
                );
            }
            // The CTAs spin on
            // each other's flags, so the launch is cooperative (all of them resident at once, or
            // no launch) and only where the device admits that many co-resident CTAs.
            let (ctas, split) = pipe_ctas(a.h, a.h_k, sms);
            if !a.pipe.is_null()
                && a.h + PIPE_MIN_PRODUCERS <= sms
                && (a.conv_w as usize).is_multiple_of(16)
                && opt_in(dev, s, PIPE_KERNEL)
                && opt_in(dev, s, pipe_kernel(split))
                && ctas <= pipe_resident(dev, sms)
            {
                return launch_pipe(a, stream, ctas, pipe_kernel(split)).map(|()| Ran::Norm);
            }
            if !opt_in(dev, s, k) {
                return Err(format!(
                    "gdn_mma: the GPU cannot give {} bytes of shared memory",
                    smem(s, k)
                ));
            }
            return launch(a, stream, s, k).map(|()| Ran::Norm);
        }
        let s = match forced() {
            Some(s) => s,
            None => match Schedule::pick(a.h, a.n_seqs, sms) {
                Schedule::Heads
                    if STAGED.load(Ordering::Relaxed)
                        && staged_for(Some(dev))
                        && a.staged_aligned() =>
                {
                    Schedule::WideTwo
                }
                s => s,
            },
        };
        if s.staged() && !a.staged_aligned() {
            return Err(format!(
                "gdn_mma: {s:?} needs 16-byte aligned q, k and v rows"
            ));
        }
        let gn = gn && s == Schedule::WideTwo && a.gn_aligned();
        let ahead = AHEAD.load(Ordering::Relaxed);
        let codes_kernel = if ahead {
            AHEAD_CODES_KERNEL
        } else {
            CODES_KERNEL
        };
        let codes = gn
            && codes
            && a.h <= CODES_HEADS.min(sms)
            && !a.codes.is_null()
            && opt_in(dev, s, codes_kernel);
        let k = match (gn, codes) {
            (_, true) => codes_kernel,
            (true, false) if ahead => AHEAD_GN_KERNEL,
            (true, false) => GN_KERNEL,
            (false, false) => s as usize,
        };
        if !opt_in(dev, s, k) {
            return Err(format!(
                "gdn_mma: the GPU cannot give {} bytes of shared memory",
                smem(s, k)
            ));
        }
        launch(a, stream, s, k)?;
        Ok(match (gn, codes) {
            (_, true) => Ran::Codes,
            (true, false) => Ran::Norm,
            (false, false) => Ran::Plain,
        })
    }

    /// The kernel of [`pipe_ctas`]'s choice.
    fn pipe_kernel(split: bool) -> usize {
        if split {
            PIPE_SPLIT_KERNEL
        } else {
            PIPE_KERNEL
        }
    }

    /// Launches pipe kernel `k` on `a` (opted in already) with `ctas` CTAs (at most
    /// [`pipe_resident`]) as a cooperative kernel, so they are all resident at once (the
    /// runtime refuses the launch otherwise; it never starts a part of the grid): the first
    /// `a.h` (or twice that) the consumers, the rest producers.
    fn launch_pipe(a: &mut Args, stream: *mut c_void, ctas: i64, k: usize) -> Result<(), String> {
        let mut coop = LaunchAttribute {
            id: LAUNCH_ATTR_COOPERATIVE,
            pad: [0; 4],
            val: [0; 16],
        };
        coop.val[0] = 1;
        let config = LaunchConfig {
            grid: Dim3 {
                x: ctas as u32,
                y: 1,
                z: 1,
            },
            block: Dim3 {
                x: 32,
                y: if k == PIPE_SPLIT_KERNEL {
                    PIPE_SPLIT_WARPS
                } else {
                    PIPE_WARPS
                },
                z: 1,
            },
            dynamic_smem: PIPE_SMEM,
            stream,
            attrs: &mut coop,
            num_attrs: 1,
        };
        #[cfg(test)]
        super::LAST_KERNEL.store(k as i8, Ordering::Relaxed);
        let mut argv = [(a as *mut Args).cast::<c_void>()];
        // SAFETY: as `launch`'s; the scratch is the node's own rows; the config and its
        // attribute outlive the call.
        match unsafe { cudaLaunchKernelExC(&config, legion_gdn_mma_kernels[k], argv.as_mut_ptr()) }
        {
            0 => Ok(()),
            e => Err(format!("gdn_mma: CUDA error {e}")),
        }
    }

    /// Launches kernel `k` of the table on `a` with schedule `s`'s grid, block and the kernel's
    /// shared memory (opted in already).
    fn launch(a: &mut Args, stream: *mut c_void, s: Schedule, k: usize) -> Result<(), String> {
        let grid = Dim3 {
            x: s.grid(a.h, a.n_seqs) as u32,
            y: 1,
            z: 1,
        };
        let block = Dim3 {
            x: 32,
            y: s.warps(),
            z: 1,
        };
        #[cfg(test)]
        super::LAST_KERNEL.store(k as i8, Ordering::Relaxed);
        let mut argv = [(a as *mut Args).cast::<c_void>()];
        // SAFETY: the kernel reads `a` from the launch's copy of it; the pointers in it are
        // device memory of the stream's device (the caller's node).
        match unsafe {
            cudaLaunchKernel(
                legion_gdn_mma_kernels[k],
                grid,
                block,
                argv.as_mut_ptr(),
                smem(s, k),
                stream,
            )
        } {
            0 => Ok(()),
            e => Err(format!("gdn_mma: CUDA error {e}")),
        }
    }
}

/// What [`launch::run`] ran: the delta rule alone (the tokens' F32 outputs), with the gated
/// output norm (its BF16 rows), or with the norm's FP8 codes.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ran {
    Plain,
    Norm,
    Codes,
}

/// What the last [`codes_on`] node's launch ran, a [`Ran`] discriminant (-1: none yet): the
/// tests' check of which path a case took.
#[cfg(all(test, feature = "cuda"))]
static CODES_RAN: AtomicI8 = AtomicI8::new(-1);

/// The table index of the last kernel [`launch::run`] launched (-1: none yet): the gdn_ahead
/// tests' check of which kernel a case ran.
#[cfg(all(test, feature = "cuda"))]
static LAST_KERNEL: AtomicI8 = AtomicI8::new(-1);

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn cudaMemsetAsync(p: *mut c_void, v: i32, n: usize, stream: *mut c_void) -> i32;
}

#[cfg(feature = "cuda")]
unsafe fn cuda_gdn_mma(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `gdn_mma` (its shapes passed `shapes_fit`), device tensors of the
    // stream's device.
    unsafe {
        if !dst.src[CONV_SRC].is_null() {
            return cuda_gdn_mma_conv(dst, stream);
        }
        let [q, k, v, g, beta, s0] = [0, 1, 2, 3, 4, 5].map(|i| &*dst.src[i]);
        let (s_v, h, nt, ns) = (v.ne[0], v.ne[1], v.ne[2], v.ne[3]);
        let out = dst.data as *mut f32;
        // A node of `gdn_mma_gn` whose norm `norm_on` (or `codes_on`, `norm_f32_on`) switched
        // on: z and the norm's weight.
        let params = crate::ggml::external_params(dst);
        let mode = if dst.src[6].is_null() { 0 } else { params[0] };
        let gn =
            matches!(mode, NORM_ROWS | NORM_CODES | NORM_F32).then(|| (&*dst.src[6], &*dst.src[7]));
        let f32_out = mode == NORM_F32;
        let (silu, eps) = (params[1] != 0, f32::from_bits(params[2] as u32));
        let gout = out.add((s_v * h * nt * ns + s_v * s_v * h * ns) as usize);
        // `codes_on`: the packed activations and the slots in the tokens' F32 rows, which the
        // norm leaves unwritten (`codes_layout`).
        let (total, slots_at, slots_len) = codes_layout(h, nt);
        let codes = (mode == NORM_CODES).then(|| {
            let base = out as *mut u8;
            (
                base,
                base.add((HEAD * h * nt) as usize) as *mut f32,
                base.add(slots_at) as *mut u32,
            )
        });
        debug_assert!(total <= slots_at && slots_at + slots_len <= (4 * HEAD * h * nt) as usize);
        if let Some((_, _, slots)) = codes {
            let e = cudaMemsetAsync(slots.cast(), 0, slots_len, stream);
            if e != 0 {
                return Err(format!("gdn_mma: cudaMemsetAsync failed ({e})"));
            }
        }
        let mut a = Args {
            q: q.data as *const f32,
            k: k.data as *const f32,
            v: v.data as *const f32,
            g: g.data as *const f32,
            beta: beta.data as *const f32,
            state: s0.data as *const f32,
            dst: out,
            state_out: out.add((s_v * h * nt * ns) as usize),
            h,
            h_k: q.ne[1],
            n_tokens: nt,
            n_seqs: ns,
            rq3: ns / q.ne[3],
            sq: gdn_scan::strides(q),
            sv: gdn_scan::strides(v),
            sb: gdn_scan::strides(beta),
            // ggml: 1.0f / sqrtf((float) S_v)
            scale: 1.0 / (s_v as f32).sqrt(),
            z: gn.map_or(std::ptr::null(), |(z, _)| z.data as *const f32),
            z_ld: gn.map_or(0, |(z, _)| (z.nb[1] / 4) as i64),
            norm_w: gn.map_or(std::ptr::null(), |(_, w)| w.data as *const f32),
            gout: if gn.is_some() {
                gout.cast()
            } else {
                std::ptr::null_mut()
            },
            eps,
            silu: i32::from(silu),
            head_v: s_v as i32,
            f32_out: i32::from(f32_out),
            codes: codes.map_or(std::ptr::null_mut(), |c| c.0),
            scales: codes.map_or(std::ptr::null_mut(), |c| c.1),
            slots: codes.map_or(std::ptr::null_mut(), |c| c.2),
            conv_w: std::ptr::null(),
            conv_state: std::ptr::null(),
            conv_hist: std::ptr::null_mut(),
            conv_kc: 0,
            conv_vc: 0,
            conv_eps: 0.0,
            conv_scale: 0.0,
            pipe: std::ptr::null_mut(),
        };
        let ran = launch::run(&mut a, stream, gn.is_some(), codes.is_some(), false)?;
        #[cfg(test)]
        if codes.is_some() {
            CODES_RAN.store(ran as i8, Ordering::Relaxed);
        }
        if let Some((z, w)) = gn
            && ran == Ran::Plain
        {
            // The norm from the tokens' F32 outputs, as `fused::gated_norm_bf16`; with
            // `norm_f32_on` its F32 values over those outputs in place (each thread reads its
            // value before it writes it).
            super::fused::gated_norm_rows(
                (out, s_v * h),
                (z.data as *const f32, (z.nb[1] / 4) as i64),
                w.data as *const f32,
                if f32_out { out.cast() } else { gout.cast() },
                (s_v as i32, h as i32, nt as i32),
                silu,
                eps,
                !f32_out,
                stream,
            )?;
        }
        match codes {
            // The codes from the BF16 rows, as `fp8_act::plain_bf16` (over the F32 rows, read
            // by then).
            Some((c, s, _)) if ran != Ran::Codes => {
                let k = s_v * h;
                match crate::model::fp8_act::plain_bf16_raw(gout as *const u16, k, c, s, nt, stream)
                {
                    0 => Ok(()),
                    e => Err(format!("gdn_mma: fp8_act plain_bf16 failed ({e})")),
                }
            }
            _ => Ok(()),
        }
    }
}

/// A [`gdn_mma_gn_conv`] node's launch: [`AHEAD_CONV_KERNEL`] over the conv's raw input, the
/// norm's BF16 rows ([`norm_on`]), its F32 values ([`norm_f32_on`]) or, with the norm off, the
/// tokens' F32 outputs; codes are not taken ([`codes_on`] leaves such a node alone).
///
/// # Safety
/// `dst` is a node made by [`gdn_mma_gn_conv`], device tensors of the stream's device.
#[cfg(feature = "cuda")]
unsafe fn cuda_gdn_mma_conv(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: the caller's.
    unsafe {
        let [x, conv_w, v, g, beta, s0, z, norm_w, conv_state] =
            [0, 1, 2, 3, 4, 5, 6, 7, CONV_SRC].map(|i| &*dst.src[i]);
        let (s_v, h, nt) = (v.ne[0], v.ne[1], v.ne[2]);
        let out = dst.data as *mut f32;
        let params = crate::ggml::external_params(dst);
        let (mode, n_k) = (params[0], params[4] as i64);
        if mode == NORM_CODES {
            return Err("gdn_mma: a folded conv's node takes no codes".into());
        }
        let (silu, eps) = (params[1] != 0, f32::from_bits(params[2] as u32));
        let (rows, half) = (nt + s_v, (nt + 1) / 2);
        let width = (s_v * h) as usize;
        let x_ld = (x.nb[1] / 4) as i64;
        // `gdn_mma_gn_conv`'s scratch rows for the pipe kernel (parameter 6), after the
        // history's: the ring at the first 256-byte boundary, then the flags, zeroed.
        let pipe = if params[PIPE_PARAM] != 0 {
            let hist = ((CONV_TAPS - 1) * x.ne[0]) as usize;
            let at =
                out.add((rows + half) as usize * width + hist.div_ceil(width) * width) as *mut u8;
            let at = at.add(at.align_offset(256));
            let (ring, flags) = pipe_bytes(h, n_k);
            let e = cudaMemsetAsync(at.add(ring).cast(), 0, flags, stream);
            if e != 0 {
                return Err(format!("gdn_mma: cudaMemsetAsync failed ({e})"));
            }
            at.cast::<c_void>()
        } else {
            std::ptr::null_mut()
        };
        let mut a = Args {
            q: x.data as *const f32,
            k: (x.data as *const f32).add((HEAD * n_k) as usize),
            v: v.data as *const f32,
            g: g.data as *const f32,
            beta: beta.data as *const f32,
            state: s0.data as *const f32,
            dst: out,
            state_out: out.add(nt as usize * width),
            h,
            h_k: n_k,
            n_tokens: nt,
            n_seqs: 1,
            rq3: 1,
            sq: [HEAD, x_ld, x_ld * nt],
            sv: gdn_scan::strides(v),
            sb: gdn_scan::strides(beta),
            // ggml: 1.0f / sqrtf((float) S_v)
            scale: 1.0 / (s_v as f32).sqrt(),
            z: z.data as *const f32,
            z_ld: (z.nb[1] / 4) as i64,
            norm_w: norm_w.data as *const f32,
            gout: out.add(rows as usize * width).cast(),
            eps,
            silu: i32::from(silu),
            head_v: s_v as i32,
            f32_out: match mode {
                NORM_F32 => 1,
                NORM_ROWS => 0,
                _ => 2,
            },
            codes: std::ptr::null_mut(),
            scales: std::ptr::null_mut(),
            slots: std::ptr::null_mut(),
            conv_w: conv_w.data as *const f32,
            conv_state: conv_state.data as *const f32,
            conv_hist: out.add((rows + half) as usize * width),
            conv_kc: (HEAD * n_k) as i32,
            conv_vc: (2 * HEAD * n_k) as i32,
            conv_eps: f32::from_bits(params[5] as u32),
            // delta_prep's scale: 1 / sqrt(head_k).
            conv_scale: 1.0 / (HEAD as f32).sqrt(),
            pipe,
        };
        launch::run(&mut a, stream, true, false, true).map(|_| ())
    }
}

/// The source slot of a [`gdn_mma_gn_conv`] node's conv state (null in other nodes).
const CONV_SRC: usize = 8;

/// The parameter of a [`gdn_mma_gn_conv`] node that says it carries [`PIPE_KERNEL`]'s scratch.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const PIPE_PARAM: usize = 6;

/// Rows of `width` floats a [`gdn_mma_gn_conv`] node of `h` value and `h_k` key heads adds for
/// [`PIPE_KERNEL`]'s scratch: the ring and flags of [`pipe_bytes`] and 256 bytes to align them.
fn pipe_rows(h: i64, h_k: i64, width: i64) -> i64 {
    let (ring, flags) = pipe_bytes(h, h_k);
    (ring + flags + 256).div_ceil(4 * width as usize) as i64
}

/// Whether graphs built from now on fold a gated DeltaNet layer's conv into the delta
/// rule ([`gdn_mma_gn_conv`]; on by default, `legion serve --no-gdn-conv-fold` turns it off).
static CONV_FOLD: AtomicBool = AtomicBool::new(true);

/// Sets whether graphs built from now on fold the conv into the delta rule where
/// [`conv_fits`] (#1392 part 4: the same bits as the conv's own kernel, then the delta rule;
/// `legion serve --no-gdn-conv-fold` turns it off for comparisons).
pub fn set_gdn_conv_fold(on: bool) {
    CONV_FOLD.store(on, Ordering::Relaxed);
}

/// Whether [`gdn_mma_gn_conv`] takes a prompt group whose conv input is `x` (F32 `[2 * 128 *
/// n_k + 128 * n_v, nt, 1]`, rows contiguous) with kernel `conv_w` (F32 `[4, C]`) and state
/// `conv_state` (F32 `[3, C, 1]`): switched on ([`set_gdn_conv_fold`]), `gdn_ahead` on and no
/// schedule forced, the group's q, k and v views of `x` (`qkv`) as [`gn_fits`] takes them on a
/// device [`staged_for`] picks (compute capability 12.x, where it was measured), with 16-byte
/// aligned rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn conv_fits(
    x: Tensor<'_>,
    conv_w: Tensor<'_>,
    conv_state: Tensor<'_>,
    qkv: [Tensor<'_>; 5],
    state: Tensor<'_>,
    z: Tensor<'_>,
    norm_w: Tensor<'_>,
) -> bool {
    let [c, nt, ns, _] = x.ne();
    let [q, _, v, ..] = qkv;
    let n_k = q.ne()[1];
    CONV_FOLD.load(Ordering::Relaxed)
        && AHEAD.load(Ordering::Relaxed)
        && FORCE.load(Ordering::Relaxed) < 0
        && gn_fits(qkv, state, z, norm_w)
        && staged_for(state.cuda_device())
        && ns == 1
        && c == 2 * HEAD * n_k + HEAD * v.ne()[1]
        && x.ty() == types::F32
        && x.nb()[0] == 4
        && x.nb()[1] % 16 == 0
        // SAFETY: a valid tensor: its offset into the allocation it views (16-byte aligned).
        && unsafe { (*x.raw()).view_offs } % 16 == 0
        && q.nb()[2] == x.nb()[1]
        && conv_w.ty() == types::F32
        && conv_w.is_contiguous()
        && conv_w.ne()[..2] == [CONV_TAPS, c]
        && conv_state.ty() == types::F32
        && conv_state.ne()[..3] == [CONV_TAPS - 1, c, 1]
        && conv_state.nb()[0] == 4
        && conv_state.nb()[1] == (CONV_TAPS - 1) as usize * 4
        && [conv_w, conv_state]
            .iter()
            .all(|t| !t.is_host() && !t.is_meta())
        && nt >= CONV_TAPS
}

/// [`gdn_mma_gn`] over the conv's raw input `x` (the qkv projection's rows, F32 `[C, nt, 1]`):
/// the delta rule's kernel runs the layer's causal conv (kernel `conv_w`, history
/// `conv_state`), its SiLU and the q and k heads' l2 norm (`conv_eps`) itself, the bits of
/// `fused::conv_silu_norm` then [`gdn_mma_gn`] (#1392 part 4: the conv's own pass, which wrote
/// and read every row once more, is gone). `qkv` are the views of `x` the unfolded op would
/// take of the conv's output (q, k, v) and the gates g and beta. Returns the node (its rows
/// as [`gdn_mma_gn`]'s; its norm off until [`norm_on`] or [`norm_f32_on`], when it writes the
/// tokens' F32 outputs), the BF16 rows and the conv's next history (`[3, C, 1]`, for the
/// caller to copy into the state). Only where [`conv_fits`].
#[allow(clippy::too_many_arguments)]
pub(super) fn gdn_mma_gn_conv<'a>(
    ctx: &'a Context,
    x: Tensor<'a>,
    conv_w: Tensor<'a>,
    conv_state: Tensor<'a>,
    qkv: [Tensor<'a>; 5],
    state: Tensor<'a>,
    z: Tensor<'a>,
    norm_w: Tensor<'a>,
    (eps, silu, conv_eps): (f32, bool, f32),
) -> (Tensor<'a>, Tensor<'a>, Tensor<'a>) {
    assert!(
        conv_fits(x, conv_w, conv_state, qkv, state, z, norm_w),
        "gdn_mma_gn_conv: shapes"
    );
    let [q, _, v, g, beta] = qkv;
    let [s_v, h, nt, _] = v.ne();
    let c = x.ne()[0];
    let width = s_v * h;
    // F32 rows: the tokens', the states', the BF16 rows two to a row, the history, then (where
    // `pipe_fits`) the pipe kernel's scratch.
    let (rows, half) = (nt + s_v, (nt + 1) / 2);
    let hist = (CONV_TAPS - 1) * c;
    let n_k = q.ne()[1];
    let pipe = pipe_fits(h, n_k);
    let scratch = if pipe { pipe_rows(h, n_k, width) } else { 0 };
    let out = ctx.external_with(
        &GDN_MMA,
        types::F32,
        [
            width,
            rows + half + (hist + width - 1) / width + scratch,
            1,
            1,
        ],
        &[x, conv_w, v, g, beta, state, z, norm_w, conv_state],
        &[
            0,
            i32::from(silu),
            eps.to_bits() as i32,
            1,
            n_k as i32,
            conv_eps.to_bits() as i32,
            i32::from(pipe),
        ],
    );
    let es = out.element_size();
    let tail = ctx.view_2d(
        out,
        [width, half],
        out.nb()[1],
        rows as usize * width as usize * es,
    );
    let bf = ctx.reinterpret(tail, types::BF16, [width, 2 * half, 1, 1]);
    let history = ctx.view_3d(
        out,
        [CONV_TAPS - 1, c, 1],
        [(CONV_TAPS - 1) as usize * es, hist as usize * es],
        (rows + half) as usize * width as usize * es,
    );
    (out, ctx.view_2d(bf, [width, nt], bf.nb()[1], 0), history)
}

/// Whether `node` is a [`gdn_mma_gn_conv`] node.
pub(super) fn is_conv(node: Tensor<'_>) -> bool {
    // SAFETY: a valid tensor of the caller's context.
    unsafe {
        crate::ggml::op_of(node.raw()).is_some_and(|op| std::ptr::eq(op, &GDN_MMA))
            && !(*node.raw()).src[CONV_SRC].is_null()
    }
}

/// Whether prompt steps fuse the gated output norm into [`gdn_mma`] ([`gdn_mma_gn`]):
/// on by default (#1176 round 44); `LEGION_DEBUG_GDN_GATED_NORM=0` runs the norm's own kernel
/// after [`gdn_mma`] (A/B runs).
pub(super) fn gn_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGION_DEBUG_GDN_GATED_NORM").is_none_or(|v| v != "0"))
}

/// Whether [`gdn_mma_gn`] takes this prompt group: [`fits`], one sequence, and z (the gate,
/// F32 `[128 * h, n_tokens]`) with rows of whole 16-byte pieces.
pub(super) fn gn_fits(
    [q, k, v, g, beta]: [Tensor<'_>; 5],
    state: Tensor<'_>,
    z: Tensor<'_>,
    norm_w: Tensor<'_>,
) -> bool {
    let [s_v, h, nt, ns] = v.ne();
    fits(q, k, v, g, beta, state)
        && ns == 1
        && z.ty() == types::F32
        && z.ne()[..2] == [s_v * h, nt]
        && z.nb()[0] == 4
        && z.nb()[1] % 16 == 0
        && norm_w.ty() == types::F32
        && norm_w.is_contiguous()
        && norm_w.elements() == s_v as usize
        && !norm_w.is_host()
        && !norm_w.is_meta()
}

/// [`gdn_mma`] (the same outputs and states at the same offsets) that can also write the
/// layer's gated output norm, `fused::gated_norm_bf16(tokens, norm_w, z, 128, eps, silu)`'s
/// BF16 rows: in the same kernel ([`GN_KERNEL`], the norm's bits from the outputs in shared
/// memory) where it runs, else the norm's own kernel after it. The norm is off until
/// [`norm_on`] (the reader that takes the rows decides); the second tensor is its rows,
/// `[128 * h, n_tokens]` BF16. With the norm on the fused kernel does not write the tokens'
/// F32 outputs: nothing may read them.
#[allow(clippy::too_many_arguments)]
pub(super) fn gdn_mma_gn<'a>(
    ctx: &'a Context,
    [q, k, v, g, beta]: [Tensor<'a>; 5],
    state: Tensor<'a>,
    z: Tensor<'a>,
    norm_w: Tensor<'a>,
    eps: f32,
    silu: bool,
) -> (Tensor<'a>, Tensor<'a>) {
    assert!(
        gn_fits([q, k, v, g, beta], state, z, norm_w),
        "gdn_mma_gn: shapes"
    );
    let [s_v, h, nt, _] = v.ne();
    // F32 rows: the tokens', the states', then the BF16 rows two to a row.
    let (rows, half) = (nt + s_v, (nt + 1) / 2);
    let out = ctx.external_with(
        &GDN_MMA,
        types::F32,
        [s_v * h, rows + half, 1, 1],
        &[q, k, v, g, beta, state, z, norm_w],
        &[0, i32::from(silu), eps.to_bits() as i32],
    );
    let es = out.element_size();
    let tail = ctx.view_2d(
        out,
        [s_v * h, half],
        out.nb()[1],
        rows as usize * (s_v * h) as usize * es,
    );
    let bf = ctx.reinterpret(tail, types::BF16, [s_v * h, 2 * half, 1, 1]);
    (out, ctx.view_2d(bf, [s_v * h, nt], bf.nb()[1], 0))
}

/// Parameter 0 of a [`gdn_mma_gn`] node: the norm off (0), its BF16 rows ([`norm_on`]), its
/// FP8 codes ([`codes_on`]), or its F32 values in the tokens' rows ([`norm_f32_on`]).
const NORM_ROWS: i32 = 1;
const NORM_CODES: i32 = 2;
const NORM_F32: i32 = 3;

/// Switches the norm of a [`gdn_mma_gn`] node on: a reader takes its BF16 rows.
pub(super) fn norm_on(node: Tensor<'_>) {
    // SAFETY: an external op node of `gdn_mma_gn`; parameter 0 is its norm switch.
    unsafe { crate::ggml::set_external_param(node.raw(), 0, NORM_ROWS) };
}

/// Switches the norm of a [`gdn_mma_gn`] node on as F32 values (#1392, a Basalt pack's int8
/// `ssm_out`): the tokens' F32 rows (the node's first `[128 * h, n_tokens]` floats, where the
/// delta rule's outputs would be) then hold the norm's values, `y * g` of
/// `fused::gated_norm`, the bits of ggml's `mul(rms_norm(o), w)` times `sigmoid(z)` (or SiLU)
/// that `i8_mm::gate_quantize` computes. Nothing may read the delta rule's outputs then; the
/// BF16 rows are not written.
pub(super) fn norm_f32_on(node: Tensor<'_>) {
    // SAFETY: an external op node of `gdn_mma_gn`; parameter 0 is its norm switch.
    unsafe { crate::ggml::set_external_param(node.raw(), 0, NORM_F32) };
}

/// `--dense-fp8-prompt` (#1183): switches the norm of a [`gdn_mma_gn`] node on as the packed
/// FP8 activations of the projection that reads it (`fp8_act::plain_bf16` of its BF16 rows,
/// bit for bit) and returns them, I8 `[fp8::dynamic_layout(128 * h, n_tokens).1]`: the codes
/// and scales from [`CODES_KERNEL`] where it runs, else from `fp8_act`'s kernel after the
/// norm. They sit in the tokens' F32 rows ([`codes_layout`]); the BF16 rows are then not
/// written (nothing may read them, nor the F32 rows).
pub(super) fn codes_on<'a>(ctx: &'a Context, node: Tensor<'a>) -> Tensor<'a> {
    // SAFETY: an external op node of `gdn_mma_gn`; parameter 0 is its norm switch.
    unsafe { crate::ggml::set_external_param(node.raw(), 0, NORM_CODES) };
    // SAFETY: the node's v (source 2), `[128, h, n_tokens, 1]`.
    let [_, h, nt, _] = unsafe { (*(*node.raw()).src[2]).ne };
    let (total, _, _) = codes_layout(h, nt);
    let head = ctx.view_1d(node, (total / 4) as i64, 0);
    ctx.reinterpret(head, types::I8, [total as i64, 1, 1, 1])
}

/// Where a [`codes_on`] node of `h` heads and `nt` tokens keeps its outputs in the tokens' F32
/// rows (`4 * 128 * h * nt` bytes): the packed activations (`total` bytes: the codes, then the
/// scales) at 0, then the kernel's amax slots (`[h, nt]` words) at the next 256-byte boundary.
/// Returns (total, the slots' offset, the slots' bytes).
pub(super) fn codes_layout(h: i64, nt: i64) -> (usize, usize, usize) {
    let (_, total) = crate::model::fp8::dynamic_layout(HEAD * h, nt);
    (total, total.next_multiple_of(256), 4 * (h * nt) as usize)
}

/// Whether `node` is a [`gdn_mma_gn`] node switched to codes ([`codes_on`]): `node_fuse`'s
/// count of producers that write an FP8 GEMM's codes themselves.
///
/// # Safety
/// `node` must point to a valid tensor.
pub(crate) unsafe fn is_codes(node: *const ffi::ggml_tensor) -> bool {
    // SAFETY: the caller's.
    unsafe {
        crate::ggml::op_of(node).is_some_and(|op| std::ptr::eq(op, &GDN_MMA))
            && crate::ggml::external_params(&*node)[0] == NORM_CODES
    }
}

#[cfg(test)]
mod tests;
