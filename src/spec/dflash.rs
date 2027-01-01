//! DFlash: a block-diffusion drafter (Chen, Liang and Liu, "DFlash: Block Diffusion for Flash
//! Speculative Decoding", <https://arxiv.org/abs/2602.06036>). `--spec dflash --spec-draft
//! <checkpoint>`.
//!
//! # How it drafts
//!
//! A small decoder (a few Qwen3-style layers) is conditioned on the target's hidden states from
//! several of the target's layers (named in the drafter's config) and proposes a whole block of
//! tokens in **one** forward pass, instead of one token per pass:
//!
//! 1. The target's hidden states at the fused layers are concatenated per position, projected
//!    by `fc` and RMS-normed (`hidden_norm`). Each drafter layer projects them to K and V and
//!    keeps them in a per-sequence cache ([`cache`]), at the position's RoPE angle.
//! 2. To draft, the noise block `[last token, <mask>, <mask>, ...]` runs through the layers at
//!    the positions after the context. Its attention is not causal: every block position
//!    attends to the cached context and to the whole block, so all masks are denoised at once.
//! 3. The token embeddings and the output head are the target's (loaded from the target GGUF;
//!    a drafter that ships its own, with a reduced vocabulary and a `d2t` map to target ids, is
//!    supported too). The output at block position `i >= 1` is the distribution of draft `i`.
//!    The target's head can be cut down for drafting: its first rows only, or a 4-bit copy
//!    ([`head`], `--spec-draft-vocab`, `--spec-draft-lm-head`). An FP8 head kept raw runs on
//!    Legion's FP8 matmul ([`crate::model::fp8`]).
//!
//! The engine hands the drafter every target step's hidden states ([`ModelDrafter::step`]):
//! prefill chunks fill the cache; after a verify step only the accepted positions arrive, and
//! rows the drafter had seen for positions the target then rejected are dropped from its cache
//! (rollback: the call's `start` is below what the cache holds). The cache is a ring of
//! `window` positions per sequence ([`DflashOptions::window`]), so a very long sequence keeps
//! only its newest context for drafting.
//!
//! # Exactness
//!
//! The drafts are proposals; the core verifies them with the exact acceptance rule
//! ([`crate::spec::accept`]), so the output is the target's own whatever the drafter does.
//! With [`DflashOptions::temperature`] 0 (the default) a draft is the position's most likely
//! token, a point mass (greedy requests accept most of those that match the target's pick, and
//! point masses are exact for sampling requests too). With a temperature above 0 each draft is
//! sampled from its position's softmax and the full distribution is returned in
//! [`Draft::probs`] for exact rejection sampling; the positions are independent (nothing in the
//! block depends on the tokens sampled before it), so each `q_i` is the distribution `d_i` was
//! drawn from.
//!
//! # Checkpoints
//!
//! - GGUF (llama.cpp's `dflash` architecture, from `convert_hf_to_gguf.py`): any quantization
//!   ggml reads.
//! - Hugging Face directory (`config.json` of a `DFlashDraftModel` + safetensors): F32, F16 or
//!   BF16.
//!
//! DFlash 2 (`DFlash2DraftModel`: dynamic convolutions around every attention and MLP, and a
//! candidate selector that chooses the block's drafts in order, [`v2`]) is recognized by its
//! config (`conv_kernel_size`, ...; in a GGUF `dflash.conv_kernel_size`, ...) and run by the
//! same `--spec dflash`. It always runs the whole block. The LiLiCorr and DeepSeek-V4 variants
//! of the `dflash` GGUF architecture are refused with an error.
//! A DSpark drafter (Markov head, [`crate::spec::dspark`]) is the same network and the same
//! architecture name; it is run by `--spec dspark`, and `--spec dflash` says so.
//!
//! # Known result
//!
//! On the AC922 with Nemotron as the target, DFlash's acceptance was 15-30% and decode got
//! slower, not faster: a block pass costs more than it wins at that acceptance. This module
//! only implements the drafter correctly; whether and when to use it is for load-adaptive
//! control (#48).
//!
//! Adapted from llama.cpp's `src/models/dflash.cpp` and `common/speculative.cpp` (MIT) for the
//! network, the block layout and the tensor names.

mod cache;
pub(crate) mod config;
mod fused;
mod head;
mod model;
mod sums;
pub mod tiny;
mod tp_head;
mod v2;
pub(crate) mod weights;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_device;
#[cfg(test)]
mod tests_dspark;
#[cfg(test)]
mod tests_head;
#[cfg(test)]
mod tests_inkling;
#[cfg(test)]
mod tests_v2;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::engine::sampling::Rng;
use crate::ggml::{
    Backend, ComputeAllocator, Context, DeviceKind, Event, devices, gpu_device, types,
};
use crate::model::core::DrafterReads;
use crate::spec::{
    DeviceHidden, Draft, DraftRequest, ModelDrafter, ModelDrafterFactory, SeqId, TargetInfo,
};

pub use config::{Config, ConfigError, Dflash2, Flavor, Taps};
use model::{BlockSeq, Feats, INGEST_CHUNK, Model, Rows};
pub use sums::DraftSums;
use weights::{Source, load_from_gguf};

/// The take-in's features: `feats` on the host, or rows `idx` of the step's rows on the device.
fn feats_of<'f>(src: Src<'f>, feats: &'f [f32], idx: &'f [i32]) -> Feats<'f> {
    match src {
        Src::Host => Feats::Host(feats),
        Src::Device(d) => Feats::Device {
            layers: d.layers,
            rows: idx,
        },
    }
}

/// Where a step's captured rows are: in the requests' [`DraftRequest::hidden`], or left on the
/// device ([`ModelDrafter::step_device`], #1181).
#[derive(Clone, Copy)]
enum Src<'s> {
    Host,
    Device(&'s DeviceHidden<'s>),
}

/// Settings of a [`DflashDrafter`] beyond the checkpoint.
#[derive(Debug, Clone)]
pub struct DflashOptions {
    /// Positions of context a sequence keeps for drafting (a ring: the newest).
    pub window: usize,
    /// 0: drafts are the most likely tokens (point masses). Above: drafts are sampled at this
    /// temperature and their distributions returned.
    pub temperature: f32,
    /// DFlash 2, greedy drafts: also hand out the block's candidates as a tree of at most this
    /// many verify rows ([`crate::spec::tree`], `--spec-draft-tree`; 0: no), in rounds of up to
    /// [`crate::spec::tree::MAX_SEQS`] sequences.
    pub tree: usize,
    /// Seed of the draws when sampling ([`draft_rng`]).
    pub seed: u64,
    /// DSpark with a confidence head: a draft block is cut before the first position whose
    /// estimated acceptance is below this (0: never cut).
    pub min_confidence: f32,
    /// The weights it drafts with: as stored, or Q8_0 copies of the matrices
    /// (`--spec-draft-weights`).
    pub weights: crate::spec::DraftWeights,
    /// DFlash with the target's output head: score drafts over its first this many rows only
    /// (`--spec-draft-vocab`; 0: all). The Qwen vocabulary is roughly frequency ordered, so
    /// the first rows are the shortlist.
    pub draft_vocab: usize,
    /// DFlash with the target's output head: score drafts over these token ids' rows only
    /// (ascending; `--spec-draft-vocab-list`, #1394), in place of [`Self::draft_vocab`]'s
    /// first rows. Basalt's DFlash 2 drafts over its pack's draft vocabulary the same way
    /// (github.com/jesdga95/basalt, MIT, jesdga95). `Err`: why the list could not be read,
    /// fatal only for a drafter that borrows the head (others ignore the list).
    pub draft_list: Option<Result<Vec<u32>, String>>,
    /// With [`Self::draft_list`], greedy drafts: each sequence's pass also scores the last this
    /// many distinct tokens of its conversation the list lacks (`--spec-draft-vocab-conv`; 0:
    /// none), read from the whole head: Basalt's context rows.
    pub draft_conv: usize,
    /// DFlash with the target's output head: those rows as stored or as a 4-bit copy
    /// (`--spec-draft-lm-head`).
    pub lm_head: crate::spec::DraftLmHead,
    /// `lm_head` `auto` means `q4` where the borrowed head is 16- or 32-bit ([`head::is_wide`]):
    /// set by the engine on one integrated GPU (#1373), where the head is the biggest read of a
    /// draft pass; else `auto` means `model`.
    pub auto_q4_head: bool,
    /// The copy of the target's token embeddings stays in pinned host memory, where a pass reads
    /// its tokens' rows (1.27 GB of VRAM on Flash-Next, #1467). Only for a target with an output
    /// head of its own: a tied one reads every row of it.
    pub embd_host: bool,
    /// DFlash 2: the batched draft pass attends every sequence in one flash attention per
    /// layer, over caches that share one pool (`--spec-draft-batched-attn`).
    pub batched_attn: bool,
    /// A round in which no sequence drafts holds its decoding sequences' take-ins back, and the
    /// round that drafts next (or the [`HOLD_ROWS`]th held row) takes them in first
    /// ([`DflashDrafter::hold`], #1373). The engine sets it for a qwen4exp target and (without a
    /// fixed depth) a Muse Glimmer one (#1377) unless `--spec-draft-hold-take-ins off`, and for
    /// other targets with `--spec-draft-hold-take-ins on`.
    pub hold_take_ins: bool,
    /// DFlash (not DFlash 2, whose rounds always do), greedy, no Markov head, one machine: the
    /// sequences of a round take in their rows in one graph and draft in one pass per block
    /// length ([`DflashDrafter::one_pass`], `--spec-draft-one-pass`, #1377), instead of a
    /// take-in and a pass each. The engine sets it for a Muse Glimmer target without a fixed
    /// depth.
    pub one_pass: bool,
    /// DFlash 2: a pass over this many drafting sequences or more runs the block's rows up to the
    /// round's deepest draft only ([`DflashDrafter::block_rows`], `--spec-draft-short-block`);
    /// `None`: every pass runs the whole block.
    pub short_block_from: Option<usize>,
    /// Tensor parallelism over machines: this rank's share of the drafter's FFN
    /// (`--tp-draft-split`); `None`: all of it.
    pub tp: Option<TpShare>,
    /// Allocate a cache for each of the engine's sequences at load, before the engine sizes
    /// its KV pools and expert cache from the free VRAM, so they never find it taken: set by
    /// the engine on a discrete GPU. Otherwise they are allocated on first use.
    pub reserve_caches: bool,
}

/// A DFlash drafter's FFN split over the ranks of tensor parallelism: over machines
/// (`--tp-draft-split`, #619), or over the GPUs of a pair (`--tp 2` with one rank per GPU,
/// #1437, where every drafter is split). Each rank holds its share of every layer's intermediate rows
/// (gate and up rows, down columns) and the rest whole; a draft pass adds the ranks' FFN
/// outputs with one all-reduce per layer, so every rank's residual stream, and with it the
/// drafter's caches, stays the same. Every rank runs every take-in and draft pass; rank 0
/// alone computes the head and picks the drafts.
#[derive(Debug, Clone)]
pub struct TpShare {
    /// The ranks' all-reduce.
    pub sums: DraftSums,
    /// This rank's GPU among the machine's: the one its share of the target is on, where its
    /// passes read the step's rows and meet the other ranks'.
    pub gpu: usize,
    pub rank: usize,
    pub n_ranks: usize,
}

impl TpShare {
    /// This rank's intermediate rows of `n_ff`, or why they do not split: every share whole
    /// Q8_0 blocks (32 values) of the down projection's rows.
    pub fn rows(&self, n_ff: usize) -> Result<std::ops::Range<usize>, String> {
        if self.rank >= self.n_ranks || !n_ff.is_multiple_of(32 * self.n_ranks) {
            return Err(format!(
                "--tp-draft-split: the drafter's {n_ff} intermediate rows do not split into {} \
                 shares of whole 32-value blocks",
                self.n_ranks
            ));
        }
        let share = n_ff / self.n_ranks;
        Ok(self.rank * share..(self.rank + 1) * share)
    }

    /// Whether this rank computes the head and picks the drafts (rank 0).
    pub fn leads(&self) -> bool {
        self.rank == 0
    }
}

/// The drafter's own random numbers for `seed`: mixed with a constant, so that a request with the
/// same seed doesn't draw the same ones. Rejection sampling is only exact when the drafts and the
/// target's draws are independent (#1495).
fn draft_rng(seed: u64) -> Rng {
    Rng::new(Rng::new(seed ^ 0x6466_6c61_7368_5f32).next_u64())
}

impl Default for DflashOptions {
    fn default() -> Self {
        Self {
            window: 4096,
            temperature: 0.0,
            tree: 0,
            seed: 0,
            min_confidence: 0.0,
            weights: Default::default(),
            draft_vocab: 0,
            draft_list: None,
            draft_conv: 0,
            lm_head: Default::default(),
            auto_q4_head: false,
            batched_attn: false,
            hold_take_ins: false,
            one_pass: false,
            short_block_from: None,
            tp: None,
            reserve_caches: false,
            embd_host: false,
        }
    }
}

/// `--spec dflash`: makes the engine's drafter from `--spec-draft`.
pub fn factory(opts: DflashOptions) -> ModelDrafterFactory {
    Arc::new(move |info: &TargetInfo| {
        DflashDrafter::load(info, opts.clone()).map(|d| Box::new(d) as Box<dyn ModelDrafter>)
    })
}

pub struct DflashDrafter {
    model: Model,
    backend: Backend,
    alloc: Option<ComputeAllocator>,
    /// DFlash 2's batched draft pass's allocator: built while the take-in graph, from
    /// `alloc`, still runs (#1181).
    draft_alloc: Option<ComputeAllocator>,
    opts: DflashOptions,
    rng: Rng,
    n_embd: usize,
    n_target_vocab: usize,
    caches: HashMap<SeqId, cache::SeqCache>,
    /// Caches of finished sequences, to reuse.
    spare: Vec<cache::SeqCache>,
    /// `--spec-draft-batched-attn`: the slots the sequences' caches live in, made on first use.
    /// Declared after `caches`: their tensors are views of it.
    pool: Option<cache::CachePool>,
    /// The most sequences the engine runs at once: the pool's slots.
    max_seqs: usize,
    /// The pool could not be allocated: every sequence has a cache of its own.
    pool_failed: bool,
    /// The CUDA device its backend runs on (`None`: the CPU): a step's rows left in that
    /// device's memory are gathered by its take-in graph ([`ModelDrafter::step_device`]).
    device: Option<usize>,
    /// The host features a take-in fills ([`Self::features`]), kept from one take-in to the
    /// next and grown to the most it needed (#1133). A prompt's piece of [`INGEST_CHUNK`] rows
    /// of every fused layer is tens of MB (512 × 5 × 5,376 floats, 55 MB), more than glibc
    /// keeps on its heap: a fresh vector was mapped, faulted in and unmapped every prompt.
    feats: Vec<f32>,
    /// A take-in of several pieces queues each piece but the last without waiting for it, on
    /// `alloc` and `draft_alloc` in turn ([`ingest_pipe`], #1133).
    pipe: bool,
    /// A take-in of host rows copies them into its graph's input straight from the captured
    /// layers, without gathering them in `feats` ([`ingest_rows`], #1133).
    direct: bool,
    /// Recorded after a queued take-in piece on `alloc` (0) or `draft_alloc` (1), made on first
    /// use; none on the CPU.
    piece_done: Vec<Event>,
    /// Per sequence, the take-ins held back ([`Self::hold`]).
    held: HashMap<SeqId, Held>,
    /// `--spec-draft-vocab-conv`: each sequence's conversation tokens the draft list lacks.
    conv: Option<crate::spec::draft_vocab::ConvVocab>,
}

/// The `--spec-draft-vocab-list` rows a drafter drafts over ([`DflashOptions::draft_list`]):
/// only one that borrows the target's head (`borrowed_head`) uses a list, so only there is a
/// list that could not be read fatal; any other drafter ignores it, as before lists applied
/// to DFlash.
pub(crate) fn usable_list(
    list: Option<&Result<Vec<u32>, String>>,
    borrowed_head: bool,
) -> Result<Option<&[u32]>, String> {
    match list {
        Some(Ok(ids)) if borrowed_head => Ok(Some(ids.as_slice())),
        Some(Err(e)) if borrowed_head => Err(e.clone()),
        _ => Ok(None),
    }
}

/// A held sequence's rows reaching this many takes in every held row of the round
/// ([`DflashDrafter::hold`]): one take-in graph per this many plain decode steps.
pub const HOLD_ROWS: usize = 64;

/// A sequence's take-ins held back ([`DflashDrafter::hold`]): its rows from position `start`
/// on, per fused layer (in [`ModelDrafter::hidden_layers`]' order) `n_embd` floats a row.
struct Held {
    start: usize,
    layers: Vec<Vec<f32>>,
}

impl Held {
    fn rows(&self, n_embd: usize) -> usize {
        self.layers.first().map_or(0, |l| l.len() / n_embd.max(1))
    }
}

/// Most idle caches kept for the next sequences.
const SPARE_CACHES: usize = 4;

/// MiB of an allocator's buffer (0 for none).
fn mib(a: &Option<ComputeAllocator>) -> usize {
    a.as_ref().map_or(0, |a| a.buffer_size() >> 20)
}

/// Where a take-in's host time went ([`DflashDrafter::ingest`], logged at debug level).
#[derive(Default)]
struct TakeInTimes {
    pieces: usize,
    /// Gathering host rows into the features buffer.
    gather: Duration,
    /// Writing the pieces' features inputs (host to device).
    upload: Duration,
    /// Waiting for a piece queued before to free its allocator.
    wait: Duration,
}

/// A take-in's host features go to the buffer the drafter keeps ([`DflashDrafter::feats`]);
/// `LEGION_DEBUG_DFLASH_KEEP_FEATS=0`: a fresh vector every take-in, as before (A/B runs only;
/// the same values either way).
fn keep_feats() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGION_DEBUG_DFLASH_KEEP_FEATS").is_none_or(|v| v != "0"))
}

/// A take-in of several pieces queues each piece but the last without waiting for it, the
/// pieces taking two allocators in turn, so that a piece's input is written while the piece
/// before runs (#1133); `LEGION_DEBUG_DFLASH_INGEST_PIPE=0`: waits for every piece, one
/// allocator, as before (A/B runs only; the same graphs in the same order on the same stream,
/// so the same bits either way).
fn ingest_pipe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGION_DEBUG_DFLASH_INGEST_PIPE").is_none_or(|v| v != "0"))
}

/// A take-in of host rows copies each captured layer's rows into its graph's input, one
/// strided copy each (#1133); `LEGION_DEBUG_DFLASH_INGEST_ROWS=0`: gathers them on the host
/// first and uploads the gathered rows, as before (A/B runs only; the same floats either way).
fn ingest_rows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGION_DEBUG_DFLASH_INGEST_ROWS").is_none_or(|v| v != "0"))
}

/// Empties `buf` with room for `n` values. One too small is replaced, not grown: growing would
/// copy the old allocation, whose values are not needed. It never shrinks.
fn empty_with_room(buf: &mut Vec<f32>, n: usize) {
    buf.clear();
    if buf.capacity() < n {
        // The old one goes first: the two are never held together.
        *buf = Vec::new();
        *buf = Vec::with_capacity(n);
    }
}

impl DflashDrafter {
    /// Loads the checkpoint at `target.draft` onto the target's device, and the token embeddings
    /// and output head from the target's GGUF if the checkpoint has none.
    pub fn load(target: &TargetInfo, opts: DflashOptions) -> Result<Self, String> {
        Self::load_as(target, opts, Flavor::Dflash)
    }

    /// Loads a DFlash, or a DSpark drafter (the same network with a Markov head, sometimes a
    /// confidence head and attention sinks; see [`crate::spec::dspark`]).
    pub(crate) fn load_as(
        target: &TargetInfo,
        opts: DflashOptions,
        flavor: Flavor,
    ) -> Result<Self, String> {
        let name = match flavor {
            Flavor::Dflash => "dflash",
            Flavor::Dspark => "dspark",
        };
        let path = target
            .draft
            .as_deref()
            .ok_or_else(|| format!("--spec {name} needs --spec-draft <drafter checkpoint>"))?;
        let source = Source::open(path)?;
        let mut cfg = source
            .config(flavor)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if target.reads.ids_are_inputs {
            cfg.read_inputs(target.n_layer, matches!(source, Source::Gguf(_)))
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        // `--tp-draft-split`: this rank's intermediate rows of every layer's FFN.
        let ffn = match &opts.tp {
            Some(_) if flavor != Flavor::Dflash => {
                return Err("--tp-draft-split: a DFlash drafter only".into());
            }
            Some(t) => {
                let rows = t.rows(cfg.n_ff)?;
                let cut = weights::FfnCut {
                    n_ff: cfg.n_ff,
                    rows,
                };
                cfg.n_ff = cut.rows.len();
                Some(cut)
            }
            None => None,
        };
        let names = source.tensor_names();
        if flavor == Flavor::Dflash
            && let Some(n) = names
                .iter()
                .find(|n| n.starts_with("markov_") || n.starts_with("conf_proj"))
        {
            return Err(format!(
                "{}: tensor `{n}` belongs to a DSpark drafter, use --spec dspark",
                path.display()
            ));
        }
        // Layer variants of the architecture (Gemma-style norms, hyper-connections, and the
        // convolutions and selector of a config that is not DFlash 2) that the network here does
        // not compute: refuse, never mis-draft.
        const OTHER_NETWORKS: [&str; 7] = [
            "post_attention_norm",
            "post_ffw_norm",
            "layer_output_scale",
            "rope_freqs",
            "lilicorr",
            "hc_",
            "attn_kv",
        ];
        const DFLASH2: [&str; 2] = ["_conv_", "selector_"];
        let other = |n: &str| {
            OTHER_NETWORKS.iter().any(|v| n.contains(v))
                || (cfg.v2.is_none() && DFLASH2.iter().any(|v| n.contains(v)))
        };
        if let Some(n) = names.iter().find(|n| other(n)) {
            return Err(format!(
                "{}: tensor `{n}` belongs to a drafter network that is not implemented \
                 (only the DFlash and DFlash 2 layers are)",
                path.display()
            ));
        }
        if let Some(&l) = cfg.target_layers.iter().find(|&&l| l >= target.n_layer) {
            return Err(format!(
                "the drafter reads target layer {l}, the target has {} layers",
                target.n_layer
            ));
        }
        let mut backend = if target.gpu {
            (opts.tp.as_ref())
                .map_or_else(gpu_device, |t| {
                    // A machine whose GPU is integrated has one.
                    (devices()
                        .into_iter()
                        .filter(|d| d.kind() == DeviceKind::Gpu))
                    .nth(t.gpu)
                    .or_else(gpu_device)
                })
                .ok_or("no CUDA device (is legion built with --features cuda?)")?
                .init()
                .map_err(|e| e.to_string())?
        } else {
            Backend::cpu().map_err(|e| e.to_string())?
        };
        backend.set_threads(target.threads.clamp(1, 8));
        backend.set_use_ref(target.use_ref);
        let buft = backend.buffer_type();
        let embd_buft = (opts.embd_host.then(|| backend.device().host_buffer_type()))
            .flatten()
            .unwrap_or(buft);
        if opts.weights == crate::spec::DraftWeights::Q4 && matches!(source, Source::Gguf(_)) {
            tracing::warn!(
                "--spec-draft-weights q4 applies to Hugging Face checkpoints: the GGUF drafter \
                 is read as stored"
            );
        }
        let mut store = source.load_share(buft, opts.weights, ffn.as_ref())?;
        let own = |n: &str| names.iter().any(|t| t == n);
        // `--spec-draft-vocab` / `--spec-draft-lm-head` cut down the target's head a DFlash
        // borrows; a drafter's own head (often a reduced vocabulary with `d2t`) and DSpark's
        // Markov head, which is as wide as the head, stay as they are.
        let borrowed_head = flavor == Flavor::Dflash && !own("output.weight");
        let lm_head = match opts.lm_head {
            crate::spec::DraftLmHead::Auto
                if opts.auto_q4_head && borrowed_head && head::is_wide(&target.model)? =>
            {
                tracing::info!(
                    "the drafter scores its drafts with a 4-bit copy of the target's 16-bit \
                     output head on this integrated GPU (--spec-draft-lm-head model: as stored)"
                );
                crate::spec::DraftLmHead::Q4
            }
            h => h,
        };
        let list = usable_list(opts.draft_list.as_ref(), borrowed_head)?;
        // A target's head padded past its vocabulary: the padding is never drafted.
        let stored_rows = if borrowed_head {
            head::rows(&target.model)?.unwrap_or(target.n_vocab)
        } else {
            target.n_vocab
        };
        let padded = stored_rows > target.n_vocab;
        let first_rows = match opts.draft_vocab {
            0 if padded => target.n_vocab,
            n if padded => n.min(target.n_vocab),
            n => n,
        };
        let cut_head =
            opts.draft_vocab > 0 || list.is_some() || lm_head == crate::spec::DraftLmHead::Q4;
        if (cut_head || opts.draft_list.is_some()) && !borrowed_head {
            tracing::warn!(
                "--spec-draft-vocab, --spec-draft-vocab-list and --spec-draft-lm-head apply to a \
                 DFlash drafter that uses the target's output head: ignored"
            );
        }
        // `--spec-draft-vocab-conv`: greedy drafts over a list only (a sampled draft's
        // distribution is over the list's rows).
        let want_conv = list.is_some() && opts.draft_conv > 0 && opts.temperature == 0.0;
        if opts.draft_conv > 0 && list.is_some() && !want_conv {
            tracing::warn!(
                "--spec-draft-vocab-conv applies to greedy drafts (--spec-draft-temperature 0): \
                 ignored"
            );
        }
        let mut conv = 0;
        let cut_head = cut_head || padded;
        if cut_head && borrowed_head {
            if !own("token_embd.weight") {
                store.extend(load_from_gguf(
                    &target.model,
                    &[
                        ("token_embd.weight", "target.token_embd.weight"),
                        // An NVFP4 table's per-tensor scale.
                        ("token_embd.scale", "target.token_embd.scale"),
                    ],
                    embd_buft,
                )?);
            }
            let pick = match list {
                Some(ids) => head::Pick::List(ids),
                None => head::Pick::First(first_rows),
            };
            let (h, full) = head::load(&target.model, pick, lm_head, want_conv, buft)?;
            store.extend(h);
            if want_conv && !full {
                tracing::warn!(
                    "--spec-draft-vocab-conv reads single rows of the target's head, which this \
                     head's type or scale does not allow: ignored"
                );
            }
            if full {
                conv = opts.draft_conv;
            }
        } else if !own("token_embd.weight") || !own("output.weight") {
            let embeddings = [
                ("token_embd.weight", "target.token_embd.weight"),
                ("token_embd.scale", "target.token_embd.scale"),
            ];
            let head = [
                ("output.weight", "target.output.weight"),
                // An NVFP4 head's per-tensor scale.
                ("output.scale", "target.output.scale"),
            ];
            if opts.embd_host {
                store.extend(load_from_gguf(&target.model, &embeddings, embd_buft)?);
                store.extend(load_from_gguf(&target.model, &head, buft)?);
            } else {
                let both = [embeddings, head].concat();
                store.extend(load_from_gguf(&target.model, &both, buft)?);
            }
        }
        // A target that norms its token embeddings: so does a drafter that borrows them (a GGUF
        // has the norm's weight itself).
        if let Some((name, _)) = target.reads.embd_norm
            && !own("token_embd.weight")
            && !own("token_embd_norm.weight")
        {
            let norm = [(name, "target.token_embd_norm.weight")];
            let norm = load_from_gguf(&target.model, &norm, buft)?;
            if norm.get("target.token_embd_norm.weight").is_none() {
                return Err(format!("the target model has no `{name}`"));
            }
            store.extend(norm);
        }
        // DFlash 2's selector codebooks stay on the host.
        let codebooks = match &cfg.v2 {
            Some(_) => {
                let book = |n: &str| {
                    source
                        .host_tensor(n)?
                        .ok_or_else(|| format!("the DFlash 2 drafter has no `{n}`"))
                };
                let books = (
                    book("selector_predecessor.weight"),
                    book("selector_successor.weight"),
                );
                match books {
                    (Ok(p), Ok(s)) => Some((p, s)),
                    (Err(e), _) | (_, Err(e)) => return Err(format!("{}: {e}", path.display())),
                }
            }
            None => None,
        };
        // No sequence is longer than the engine's context: its cache needs no more positions.
        let mut window = opts.window.min(target.ctx_size).max(cfg.block_size);
        // Every layer sliding: positions older than the window are never attended (a block on
        // top for the block's later positions, one more for rows a rollback overwrote).
        if let Some((w, pattern)) = &cfg.sliding_window
            && pattern.iter().all(|&s| s)
        {
            window = window.min(w + 2 * cfg.block_size);
        }
        let mut model = Model::new(
            cfg,
            store,
            target.n_embd,
            target.n_vocab,
            stored_rows,
            window,
            flavor,
            codebooks,
            cut_head && borrowed_head,
        )
        .map_err(|e| format!("{}: {e}", path.display()))?;
        if let Some((_, eps)) = target.reads.embd_norm {
            model.set_embd_norm_eps(eps);
        }
        // A list's rows are its token ids, not the first rows.
        if let Some(ids) = list {
            model.set_head_ids(ids.to_vec());
        }
        let conv = (conv > 0 && opts.tp.is_none()).then(|| {
            model.set_conv(conv);
            crate::spec::draft_vocab::ConvVocab::new(conv, list.unwrap_or(&[]), target.n_vocab)
        });
        model.set_tp(opts.tp.clone());
        // The head split over the ranks too where it can (#666): greedy drafts only.
        if model.set_tp_head(opts.temperature == 0.0 && tp_head::enabled()) {
            tracing::info!("--tp-draft-split: the drafter's head split over the two ranks");
        }
        if opts.min_confidence > 0.0 && !model.has_confidence() {
            return Err(format!(
                "{}: the drafter has no confidence head to apply a minimum confidence of {}",
                path.display(),
                opts.min_confidence
            ));
        }
        tracing::info!(
            drafter = %path.display(),
            layers = model.cfg.n_layer,
            block_size = model.cfg.block_size,
            target_layers = ?model.cfg.target_layers,
            window,
            head_rows = model.n_vocab,
            listed = model.head_ids().is_some(),
            conversation_rows = model.conv(),
            markov = model.has_markov(),
            confidence = model.has_confidence(),
            "{name} drafter loaded"
        );
        // ggml-cuda names its devices `CUDA<n>`.
        let device = target
            .gpu
            .then(|| backend.device().name())
            .and_then(|n| n.strip_prefix("CUDA")?.parse().ok());
        let mut d = Self {
            n_embd: target.n_embd,
            n_target_vocab: target.n_vocab,
            rng: draft_rng(opts.seed),
            model,
            device,
            backend,
            alloc: None,
            draft_alloc: None,
            opts,
            caches: HashMap::new(),
            spare: Vec::new(),
            pool: None,
            max_seqs: target.max_seqs.max(1),
            pool_failed: false,
            feats: Vec::new(),
            pipe: ingest_pipe(),
            direct: ingest_rows(),
            piece_done: Vec::new(),
            held: HashMap::new(),
            conv,
        };
        if d.opts.reserve_caches {
            d.reserve_caches()?;
        }
        Ok(d)
    }

    /// [`DflashOptions::reserve_caches`]: the pool (`--spec-draft-batched-attn`) or a spare
    /// cache for each of the engine's sequences, now.
    fn reserve_caches(&mut self) -> Result<(), String> {
        if self.opts.batched_attn && self.model.selector().is_some() {
            if let Some(c) = self.pooled_cache()? {
                // The pool is made; this slot goes back.
                let slot = c.slot().expect("a pooled cache");
                drop(c);
                self.pool.as_mut().expect("made").give(slot);
            }
            return Ok(());
        }
        let cfg = &self.model.cfg;
        for _ in 0..self.max_seqs {
            let c = cache::SeqCache::new(
                cfg,
                self.backend.buffer_type(),
                cfg.block_size,
                self.model.window,
            )
            .map_err(|e| format!("cannot allocate the drafter's caches: {e}"))?;
            self.spare.push(c);
        }
        tracing::info!(
            caches = self.max_seqs,
            "drafter caches allocated for every sequence before the KV pools are sized"
        );
        Ok(())
    }

    /// `--spec-draft-vocab-conv`: request `r`'s conversation rows for its next pass, after
    /// taking in its tokens so far (empty without them).
    fn conv_rows(&mut self, r: &DraftRequest<'_>) -> Vec<u32> {
        match &mut self.conv {
            Some(c) => c.update_from(r.seq, r.tokens, r.start).to_vec(),
            None => Vec::new(),
        }
    }

    pub fn config(&self) -> &Config {
        &self.model.cfg
    }

    /// Whether the checkpoint has a confidence head (DSpark).
    pub fn has_confidence(&self) -> bool {
        self.model.has_confidence()
    }

    /// The most tokens one pass drafts.
    pub fn max_drafts(&self) -> usize {
        self.model.cfg.block_size - self.model.first_row
    }

    /// The rows of each block of a DFlash 2 pass over `seqs` drafting sequences, the deepest of
    /// which asks for `max` drafts.
    fn block_rows(&self, seqs: usize, max: usize) -> usize {
        let block = self.model.cfg.block_size;
        if self.opts.short_block_from.is_some_and(|n| seqs >= n) {
            (max + self.model.first_row).min(block)
        } else {
            block
        }
    }

    fn cache_for(&mut self, seq: SeqId) -> Result<&mut cache::SeqCache, String> {
        if !self.caches.contains_key(&seq) {
            if let Some(c) = self.pooled_cache()? {
                self.caches.insert(seq, c);
                return Ok(self.caches.get_mut(&seq).expect("inserted"));
            }
            let c = match self.spare.pop() {
                Some(mut c) => {
                    c.clear();
                    c
                }
                None => cache::SeqCache::new(
                    &self.model.cfg,
                    self.backend.buffer_type(),
                    self.model.cfg.block_size,
                    self.model.window,
                )
                .map_err(|e| format!("cannot allocate the drafter's cache: {e}"))?,
            };
            self.caches.insert(seq, c);
        }
        Ok(self.caches.get_mut(&seq).expect("inserted"))
    }

    /// `--spec-draft-batched-attn`: a fresh cache in a free slot of the pool (made on first
    /// use, a slot for each of the engine's sequences); `None` without the flag, for a drafter
    /// without DFlash 2's batched pass, when the pool could not be allocated or with every slot
    /// taken (that sequence then has a cache of its own and attends alone).
    fn pooled_cache(&mut self) -> Result<Option<cache::SeqCache>, String> {
        if !self.opts.batched_attn || self.model.selector().is_none() || self.pool_failed {
            return Ok(None);
        }
        let cfg = &self.model.cfg;
        if self.pool.is_none() {
            let pool = match cache::CachePool::new(
                cfg,
                self.backend.buffer_type(),
                cfg.block_size,
                self.model.window,
                self.max_seqs,
            ) {
                Ok(pool) => pool,
                Err(e) => {
                    tracing::warn!(
                        "cannot allocate the drafter's cache pool ({e}): drafting attends per \
                         sequence"
                    );
                    self.pool_failed = true;
                    return Ok(None);
                }
            };
            tracing::info!(
                slots = pool.slots(),
                cells = pool.cells(),
                "drafter cache pool for batched attention"
            );
            self.pool = Some(pool);
        }
        let pool = self.pool.as_mut().expect("made above");
        let Some(slot) = pool.take() else {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!(
                    slots = pool.slots(),
                    "the drafter's cache pool is full: more sequences draft with a cache of \
                     their own and attend alone (warned once)"
                );
            }
            return Ok(None);
        };
        match cache::SeqCache::in_pool(cfg, pool, slot, cfg.block_size, self.model.window) {
            Ok(c) => Ok(Some(c)),
            Err(e) => {
                pool.give(slot);
                Err(format!("cannot place the drafter's cache in its pool: {e}"))
            }
        }
    }

    /// Whether request `i` (`r`) hands over the hidden states of its `ran` rows of every fused
    /// layer: in `r.hidden`, or on this drafter's device.
    fn check_hidden(&self, r: &DraftRequest<'_>, i: usize, src: Src<'_>) -> Result<(), String> {
        let n_layers = self.model.cfg.target_layers.len();
        let ok = match src {
            Src::Host => {
                r.hidden.len() == n_layers
                    && r.hidden.iter().all(|h| h.len() == r.ran * self.n_embd)
            }
            Src::Device(d) => {
                d.layers.len() == n_layers
                    && d.first.get(i).is_some_and(|_| {
                        let end = (0..r.ran).map(|j| d.row(i, j) + 1).max().unwrap_or(0);
                        d.layers.iter().all(|l| {
                            l.width == self.n_embd && end <= l.rows && l.device == self.device
                        })
                    })
            }
        };
        if !ok {
            return Err(format!(
                "sequence {}: expected {n_layers} hidden-state layers of {} rows of {}",
                r.seq, r.ran, self.n_embd
            ));
        }
        Ok(())
    }

    /// Appends rows `rows` of request `i`'s (`r`) fused hidden states: on the host to `feats`
    /// (`n_layers × n_embd` a row), on the device their indices in the step's rows to `idx`.
    fn features(
        &self,
        r: &DraftRequest<'_>,
        i: usize,
        src: Src<'_>,
        rows: std::ops::Range<usize>,
        feats: &mut Vec<f32>,
        idx: &mut Vec<i32>,
    ) {
        match src {
            Src::Host => {
                for row in rows {
                    for h in &r.hidden {
                        feats.extend_from_slice(&h[row * self.n_embd..(row + 1) * self.n_embd]);
                    }
                }
            }
            Src::Device(d) => idx.extend(rows.map(|row| d.row(i, row) as i32)),
        }
    }

    /// Takes in the target step's rows of request `i` (`r`), one sequence.
    ///
    /// In pieces of [`INGEST_CHUNK`] rows. Host rows go into each piece's input straight from
    /// the captured layers with [`Self::direct`], else gathered in `feats` first. With
    /// [`Self::pipe`] each piece but the last is queued without waiting, on `alloc` and
    /// `draft_alloc` in turn: a piece's graph is built and its inputs written while the piece
    /// before runs, once the piece two before (on the same allocator) is done (#1133). The same
    /// graphs with the same inputs in the same order on the backend's stream as waiting for
    /// each piece, so the cache gets the same bits; the last piece waits, so the take-in is
    /// done on return either way, and neither allocator is in use.
    fn ingest(&mut self, r: &DraftRequest<'_>, i: usize, src: Src<'_>) -> Result<(), String> {
        self.check_hidden(r, i, src)?;
        let t0 = Instant::now();
        let mut cache = self.caches.remove(&r.seq).expect("made by cache_for");
        cache.rollback(r.start);
        let first = ingest_from(r.tokens.len(), r.start, r.ran, cache.window());
        let mut at = first;
        let direct = self.direct && matches!(src, Src::Host);
        let piece = INGEST_CHUNK.min(r.ran.saturating_sub(at)) * self.feats_width();
        let mut feats = match src {
            Src::Host if !direct && keep_feats() => self.kept_feats(piece),
            _ => Vec::new(),
        };
        let mut idx = Vec::new();
        let mut result = Ok(());
        // Whether a piece queued without waiting for it holds allocator 0 (`alloc`) or 1.
        let mut queued = [false; 2];
        let mut t = TakeInTimes::default();
        while at < r.ran {
            let n = INGEST_CHUNK.min(r.ran - at);
            let last = at + n >= r.ran;
            if !direct {
                feats.clear();
                idx.clear();
                let tg = Instant::now();
                self.features(r, i, src, at..at + n, &mut feats, &mut idx);
                t.gather += tg.elapsed();
            }
            let slot = if self.pipe { t.pieces % 2 } else { 0 };
            if queued[slot] {
                let tw = Instant::now();
                self.wait_piece(slot);
                t.wait += tw.elapsed();
                queued[slot] = false;
            }
            let positions: Vec<usize> = (r.start + at..r.start + at + n).collect();
            let block = !self.pipe || last;
            let feats_in = if direct {
                Feats::Rows {
                    layers: &r.hidden,
                    width: self.n_embd,
                    from: at,
                }
            } else {
                feats_of(src, &feats, &idx)
            };
            let alloc = if slot == 0 {
                &mut self.alloc
            } else {
                &mut self.draft_alloc
            };
            let up = self.model.ingest_many(
                &mut self.backend,
                alloc,
                &mut [&mut cache],
                None,
                feats_in,
                &[&positions],
                block,
            );
            match up {
                Ok(up) => t.upload += up,
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
            if !block {
                self.piece_queued(slot);
                queued[slot] = true;
            }
            t.pieces += 1;
            at += n;
        }
        if self.pipe && result.is_err() {
            // Nothing left running after a failed piece (the last piece waits otherwise).
            self.backend.synchronize();
        }
        let rows = r.ran - first.min(r.ran);
        if rows >= INGEST_CHUNK {
            tracing::debug!(
                seq = r.seq,
                rows,
                pieces = t.pieces,
                pipe = self.pipe,
                direct,
                ms = t0.elapsed().as_secs_f64() * 1e3,
                gather_ms = t.gather.as_secs_f64() * 1e3,
                upload_ms = t.upload.as_secs_f64() * 1e3,
                wait_ms = t.wait.as_secs_f64() * 1e3,
                // The two allocators' buffers (the second also DFlash 2's draft pass's).
                alloc_mib = mib(&self.alloc),
                draft_alloc_mib = mib(&self.draft_alloc),
                "dflash take-in"
            );
        }
        self.caches.insert(r.seq, cache);
        self.keep_feats_buf(src, feats);
        result
    }

    /// Marks the end of the take-in piece just queued on allocator `slot` ([`Self::ingest`]).
    fn piece_queued(&mut self, slot: usize) {
        if self.piece_done.is_empty() {
            // Both or none.
            if let (Some(a), Some(b)) = (self.backend.new_event(), self.backend.new_event()) {
                self.piece_done = vec![a, b];
            }
        }
        if let Some(e) = self.piece_done.get(slot) {
            self.backend.record(e);
        }
    }

    /// Waits for the take-in piece queued on allocator `slot`, not for those queued after it
    /// (all of them where the backend has no events).
    fn wait_piece(&mut self, slot: usize) {
        match self.piece_done.get(slot) {
            Some(e) => e.synchronize(),
            None => self.backend.synchronize(),
        }
    }

    /// Floats of one row of [`Self::features`] on the host: every fused layer's.
    fn feats_width(&self) -> usize {
        self.n_embd * self.model.cfg.target_layers.len()
    }

    /// The kept features buffer ([`Self::feats`]), empty, with room for `n` floats.
    fn kept_feats(&mut self, n: usize) -> Vec<f32> {
        let mut f = std::mem::take(&mut self.feats);
        empty_with_room(&mut f, n);
        f
    }

    /// Keeps a take-in's host features buffer for the next one (the larger, when it holds one).
    fn keep_feats_buf(&mut self, src: Src<'_>, f: Vec<f32>) {
        if matches!(src, Src::Host) && keep_feats() && f.capacity() >= self.feats.capacity() {
            self.feats = f;
        }
    }

    /// Takes in the target step's rows of every sequence of `batch`: in one graph when they fit
    /// one (a decode step's few rows each), else one by one.
    fn ingest_all(&mut self, batch: &[DraftRequest<'_>], src: Src<'_>) -> Result<(), String> {
        let take: Vec<usize> = (0..batch.len()).filter(|&i| batch[i].ran > 0).collect();
        let rows: usize = take.iter().map(|&i| batch[i].ran).sum();
        let window = self.model.window;
        // One sequence goes this way only when `ingest` would take in all its rows in one
        // piece (a decode step's): then the graph is `ingest`'s, started without waiting.
        let alone = match take.as_slice() {
            [] => true,
            &[i] => {
                let r = &batch[i];
                ingest_from(r.tokens.len(), r.start, r.ran, window) != 0
            }
            _ => false,
        };
        let long = take.iter().any(|&i| batch[i].ran > window);
        // `one_pass` (#1377): more rows than a graph takes go in graphs of several sequences
        // each (16 users' 64 held rows: 2 graphs, not 16), each but the last waited for (the
        // next one takes its allocator).
        if !alone && !long && rows > INGEST_CHUNK && self.one_pass() {
            let groups = pack_rows(take.iter().map(|&i| (i, batch[i].ran)), INGEST_CHUNK);
            let n = groups.len();
            for (g, group) in groups.into_iter().enumerate() {
                match group.as_slice() {
                    &[i] => self.ingest(&batch[i], i, src)?,
                    _ => self.ingest_group(batch, &group, src, g + 1 < n)?,
                }
            }
            return Ok(());
        }
        if alone || rows > INGEST_CHUNK || long {
            return take
                .into_iter()
                .try_for_each(|i| self.ingest(&batch[i], i, src));
        }
        self.ingest_group(batch, &take, src, false)
    }

    /// Takes in every row of the requests `take` of `batch` (together at most
    /// [`INGEST_CHUNK`], each at most a window) in one graph, which runs on without being
    /// waited for unless `wait`.
    fn ingest_group(
        &mut self,
        batch: &[DraftRequest<'_>],
        take: &[usize],
        src: Src<'_>,
        wait: bool,
    ) -> Result<(), String> {
        let rows: usize = take.iter().map(|&i| batch[i].ran).sum();
        let mut feats = match src {
            Src::Host if keep_feats() => self.kept_feats(rows * self.feats_width()),
            Src::Host => Vec::with_capacity(rows * self.feats_width()),
            Src::Device(_) => Vec::new(),
        };
        let mut idx = Vec::with_capacity(rows);
        for &i in take {
            let r = &batch[i];
            self.check_hidden(r, i, src)?;
            self.features(r, i, src, 0..r.ran, &mut feats, &mut idx);
        }
        let mut caches: Vec<cache::SeqCache> = take
            .iter()
            .map(|&i| {
                let r = &batch[i];
                let mut c = self.caches.remove(&r.seq).expect("made by cache_for");
                c.rollback(r.start);
                c
            })
            .collect();
        let positions: Vec<Vec<usize>> = take
            .iter()
            .map(|&i| (batch[i].start..batch[i].start + batch[i].ran).collect())
            .collect();
        let positions: Vec<&[usize]> = positions.iter().map(Vec::as_slice).collect();
        let mut refs: Vec<&mut cache::SeqCache> = caches.iter_mut().collect();
        // The draft pass that follows (`step`) is built while this runs.
        let result = self
            .model
            .ingest_many(
                &mut self.backend,
                &mut self.alloc,
                &mut refs,
                self.pool.as_ref(),
                feats_of(src, &feats, &idx),
                &positions,
                wait,
            )
            .map(|_| ());
        for (&i, c) in take.iter().zip(caches) {
            self.caches.insert(batch[i].seq, c);
        }
        self.keep_feats_buf(src, feats);
        result
    }

    /// [`ModelDrafter::step`] with the step's rows where `src` says.
    fn step_from(&mut self, batch: &mut [DraftRequest<'_>], src: Src<'_>) -> Result<(), String> {
        // DFlash 2 runs the same block length for every sequence: several sequences share one
        // take-in graph and one draft pass, which read the drafter's weights once. One sequence
        // goes the same way, so that its draft pass is built while its take-in runs.
        let asking = batch
            .iter()
            .filter(|r| r.max > 0 && !r.tokens.is_empty())
            .count();
        // `--spec-draft-vocab-conv`: a take-in-only request may roll its sequence back too
        // (drafting ones do it in `conv_rows`).
        if let Some(c) = &mut self.conv {
            for r in batch.iter().filter(|r| r.max == 0) {
                c.rewind(r.seq, r.tokens, r.start);
            }
        }
        if asking == 0 && self.holds(src) {
            for r in batch.iter() {
                self.cache_for(r.seq)?;
            }
            return self.hold_round(batch);
        }
        // Rows held before go in first, ahead of the round's own.
        if !self.held.is_empty() {
            for r in batch.iter() {
                self.cache_for(r.seq)?;
            }
            let all: Vec<usize> = (0..batch.len()).collect();
            let result = self.take_in_held(batch, &all);
            if result.is_err() {
                self.backend.synchronize();
            }
            result?;
        }
        // DFlash with `one_pass` (#1377) goes the same way, one pass per block length, when two
        // or more sequences draft; one drafts as without it (that way, one user decoded 3%
        // slower on a GB10).
        let one_pass = self.one_pass() && asking > 1;
        if (self.model.selector().is_some() || one_pass) && asking > 0 {
            for r in batch.iter() {
                self.cache_for(r.seq)?;
            }
            let result = self
                .ingest_all(batch, src)
                .and_then(|()| self.draft_all(batch));
            // The take-in graph may still run when a step fails before the draft pass.
            self.backend.synchronize();
            return result;
        }
        for (i, r) in batch.iter_mut().enumerate() {
            self.cache_for(r.seq)?;
            if r.ran > 0 {
                self.ingest(r, i, src)?;
            }
            if r.max > 0 {
                self.draft(r)?;
            }
        }
        // A lone take-in reads the step's rows on the device: done before they may change.
        if matches!(src, Src::Device(_)) {
            self.backend.synchronize();
        }
        Ok(())
    }

    /// Whether a round in which no sequence drafts holds its take-ins back ([`Self::hold`]):
    /// with the step's rows on the host.
    fn holds(&self, src: Src<'_>) -> bool {
        self.holds_take_ins() && matches!(src, Src::Host)
    }

    /// DFlash's rounds as DFlash 2's ([`DflashOptions::one_pass`]): one take-in graph for the
    /// round's decode rows, one draft pass per block length ([`Self::draft_all`]). Greedy
    /// drafts without a Markov head (picked from the pass's argmaxes), on one machine.
    fn one_pass(&self) -> bool {
        self.opts.one_pass
            && self.model.selector().is_none()
            && !self.model.has_markov()
            && self.opts.temperature == 0.0
            && self.opts.tp.is_none()
    }

    /// A round in which no sequence drafts ([`Self::holds`]): a request of a decode step's few
    /// rows (at most a block) is held back ([`Self::hold`]), any other (a prompt chunk) taken
    /// in now, after its held rows. Once a sequence holds [`HOLD_ROWS`] rows, the held rows of
    /// every sequence of the round go in, in one graph where they fit one.
    fn hold_round(&mut self, batch: &[DraftRequest<'_>]) -> Result<(), String> {
        let few = self.model.cfg.block_size;
        let mut full = false;
        let mut now = Vec::new();
        for (i, r) in batch.iter().enumerate() {
            if r.ran == 0 {
                continue;
            }
            if r.ran <= few {
                full |= self.hold(r)? >= HOLD_ROWS;
            } else {
                now.push(i);
            }
        }
        let flush: Vec<usize> = if full {
            (0..batch.len()).collect()
        } else {
            now.clone()
        };
        self.take_in_held(batch, &flush)?;
        now.into_iter()
            .try_for_each(|i| self.ingest(&batch[i], i, Src::Host))
    }

    /// Holds request `r`'s rows (host) back instead of taking them in (#1373): plain decode
    /// steps' take-ins wait for the next round that drafts, which takes them in first
    /// ([`Self::take_in_held`]), or for [`HOLD_ROWS`] of them. Every position's take-in depends
    /// only on its own row (the fused layers' features and their keys and values), so the
    /// cache gets the same positions as taking each step in at once. A drafter that sits idle
    /// while the depth policy drafts nothing (many users) costs nothing per step. Returns the
    /// rows the sequence holds now.
    fn hold(&mut self, r: &DraftRequest<'_>) -> Result<usize, String> {
        self.check_hidden(r, 0, Src::Host)?;
        let n_embd = self.n_embd;
        // Rows held before: kept up to `r.start` (rows past it were rolled back), or taken in
        // first if positions are missing between them and `r`'s.
        let gap = match self.held.get_mut(&r.seq) {
            Some(h) if r.start > h.start + h.rows(n_embd) => true,
            Some(h) if r.start >= h.start => {
                let keep = (r.start - h.start) * n_embd;
                h.layers.iter_mut().for_each(|l| l.truncate(keep));
                false
            }
            Some(_) => {
                self.held.remove(&r.seq);
                false
            }
            None => false,
        };
        if gap {
            self.take_in_held(std::slice::from_ref(r), &[0])?;
        }
        let h = self.held.entry(r.seq).or_insert_with(|| Held {
            start: r.start,
            layers: vec![Vec::new(); r.hidden.len()],
        });
        if h.rows(n_embd) == 0 {
            h.start = r.start;
        }
        for (l, rows) in h.layers.iter_mut().zip(&r.hidden) {
            l.extend_from_slice(rows);
        }
        Ok(h.rows(n_embd))
    }

    /// Takes in the rows held for the requests `pick` of `batch` ([`Self::hold`]), before any
    /// of theirs: in one graph where they fit one ([`Self::ingest_all`]). Waits for it, so that
    /// the next take-in may reuse its allocator.
    fn take_in_held(&mut self, batch: &[DraftRequest<'_>], pick: &[usize]) -> Result<(), String> {
        let n_embd = self.n_embd;
        let mut held: Vec<(usize, Held)> = Vec::new();
        for &i in pick {
            if let Some(h) = self.held.remove(&batch[i].seq)
                && h.rows(n_embd) > 0
            {
                held.push((i, h));
            }
        }
        if held.is_empty() {
            return Ok(());
        }
        let mut outs: Vec<Draft> = held.iter().map(|_| Draft::default()).collect();
        let reqs: Vec<DraftRequest<'_>> = (held.iter().zip(outs.iter_mut()))
            .map(|((i, h), out)| DraftRequest {
                seq: batch[*i].seq,
                tokens: batch[*i].tokens,
                start: h.start,
                ran: h.rows(n_embd),
                hidden: h.layers.iter().map(Vec::as_slice).collect(),
                max: 0,
                out,
            })
            .collect();
        let t0 = Instant::now();
        let result = self.ingest_all(&reqs, Src::Host);
        self.backend.synchronize();
        tracing::debug!(
            seqs = reqs.len(),
            rows = reqs.iter().map(|r| r.ran).sum::<usize>(),
            ms = t0.elapsed().as_secs_f64() * 1e3,
            "dflash held take-ins"
        );
        result
    }

    /// DFlash 2: the drafts of every sequence of `batch` that asks for some, from one pass over
    /// all their blocks (#521). DFlash ([`Self::one_pass`]): one pass per block length (a
    /// sequence's `max` drafts after the first row, at most the block), each sequence's drafts
    /// the argmaxes of its rows, as [`Self::draft`] picks them (#1377).
    fn draft_all(&mut self, batch: &mut [DraftRequest<'_>]) -> Result<(), String> {
        let asking: Vec<usize> = (0..batch.len())
            .filter(|&i| batch[i].max > 0 && !batch[i].tokens.is_empty())
            .collect();
        if asking.is_empty() {
            return Ok(());
        }
        // `--spec-draft-vocab-conv`: each asking sequence's conversation rows (in `asking`'s
        // order).
        let convs: Vec<Vec<u32>> = asking.iter().map(|&i| self.conv_rows(&batch[i])).collect();
        let conv_of = |i: usize| -> &[u32] {
            let at = asking.iter().position(|&a| a == i).expect("asking");
            &convs[at]
        };
        if self.model.selector().is_none() {
            let (first, block) = (self.model.first_row, self.model.cfg.block_size);
            let len = |r: &DraftRequest<'_>| (r.max + first).min(block);
            let mut lens: Vec<usize> = asking.iter().map(|&i| len(&batch[i])).collect();
            lens.sort_unstable();
            lens.dedup();
            for n in lens.into_iter().filter(|&n| n > first) {
                let group: Vec<usize> = (asking.iter().copied())
                    .filter(|&i| len(&batch[i]) == n)
                    .collect();
                let seqs: Vec<BlockSeq<'_>> = (group.iter())
                    .map(|&i| BlockSeq {
                        cache: self.caches.get(&batch[i].seq).expect("made by cache_for"),
                        last: *batch[i].tokens.last().expect("checked above"),
                        anchor_pos: batch[i].tokens.len() - 1,
                        conv: conv_of(i),
                    })
                    .collect();
                let rows = self.model.draft_many(
                    &mut self.backend,
                    &mut self.draft_alloc,
                    &seqs,
                    None,
                    n,
                    false,
                    false,
                )?;
                for (&i, rows) in group.iter().zip(rows) {
                    let conv = conv_of(i);
                    let r = &mut batch[i];
                    r.out.tokens = (rows.argmax.iter())
                        .map(|&t| self.model.token_of(t, conv))
                        .collect();
                    r.out.probs.clear();
                }
            }
            return Ok(());
        }
        let seqs: Vec<BlockSeq<'_>> = asking
            .iter()
            .map(|&i| BlockSeq {
                cache: self.caches.get(&batch[i].seq).expect("made by cache_for"),
                last: *batch[i].tokens.last().expect("checked above"),
                anchor_pos: batch[i].tokens.len() - 1,
                conv: conv_of(i),
            })
            .collect();
        let deepest = asking.iter().map(|&i| batch[i].max).max().unwrap_or(0);
        let n = self.block_rows(asking.len(), deepest);
        let rows = self.model.draft_many(
            &mut self.backend,
            &mut self.draft_alloc,
            &seqs,
            self.pool.as_ref(),
            n,
            false,
            self.opts.min_confidence > 0.0,
        )?;
        let trees = asking.len() <= crate::spec::tree::MAX_SEQS;
        for ((&i, rows), conv) in asking.iter().zip(rows).zip(&convs) {
            let last = *batch[i].tokens.last().expect("checked above");
            self.pick_block(&mut batch[i], last, rows, conv, trees);
        }
        Ok(())
    }

    /// DFlash 2: `r`'s drafts, the selector's walk over a block pass's candidates (`last` is
    /// the token before the block). `trees`: a tree too, if this drafter grows them.
    fn pick_block(
        &mut self,
        r: &mut DraftRequest<'_>,
        last: u32,
        rows: Rows,
        conv: &[u32],
        trees: bool,
    ) {
        let (Some(selector), Some((mut candidates, mut unary, proj))) =
            (self.model.selector(), rows.selector)
        else {
            return;
        };
        // The candidates are rows of the head: a list's (and the conversation's after them)
        // map to their token ids.
        if self.model.head_ids().is_some() {
            candidates
                .iter_mut()
                .for_each(|t| *t = self.model.token_of(*t, conv));
        }
        // The device's logits are the head's output; the checkpoint's logit scale and soft cap
        // apply here (a soft cap after the correction in the selector: `Selector::capped`).
        let cfg = &self.model.cfg;
        let softcap = if cfg.softcap_after {
            0.0
        } else {
            cfg.logit_softcap
        };
        let scale = cfg.logit_scale;
        unary
            .iter_mut()
            .for_each(|x| *x = logit_transform(*x, scale, softcap));
        let walk = selector.walk(
            last,
            &candidates,
            &unary,
            &proj,
            self.opts.temperature,
            &mut self.rng,
        );
        let keep = r.max.min(walk.tokens.len());
        if self.opts.tree > 1 && trees {
            let block = v2::Block {
                candidates: &candidates,
                unary: &unary,
                proj: &proj,
            };
            r.out.tree = Some(selector.grow(last, block, self.opts.tree - 1, keep));
        }
        r.out.tokens = walk.tokens[..keep].to_vec();
        r.out.confidence = walk.confidence[..keep].to_vec();
        r.out.probs = walk.probs.map_or_else(Vec::new, |rows| {
            rows[..keep]
                .iter()
                .map(|row| {
                    let mut full = vec![0f32; self.n_target_vocab];
                    row.iter().for_each(|&(t, p)| full[t as usize] = p);
                    full
                })
                .collect()
        });
    }

    /// Drafts for one sequence, from the block pass over what its cache holds.
    ///
    /// DFlash: every block position after the first is a draft, chosen on its own. DSpark: the
    /// Markov head makes position `i`'s logits depend on the token chosen at `i - 1` (the last
    /// token for the first), so the positions are chosen in order, each from the block pass's
    /// logits plus the head's bias, and the confidence head can cut the block short.
    fn draft(&mut self, r: &mut DraftRequest<'_>) -> Result<(), String> {
        let first = self.model.first_row;
        let v2 = self.model.selector().is_some();
        // DFlash 2 runs the whole block, as it was trained (the convolutions and the
        // non-causal attention see every position), and keeps the first `max` drafts, unless
        // `--spec-draft-short-block` runs only those.
        let n = if v2 {
            self.block_rows(1, r.max)
        } else {
            (r.max + first).min(self.model.cfg.block_size)
        };
        let Some(&last) = r.tokens.last() else {
            return Ok(());
        };
        if n < first + 1 {
            return Ok(());
        }
        let sampling = self.opts.temperature > 0.0;
        let markov = self.model.has_markov();
        let conv = self.conv_rows(r);
        let cache = self.caches.get(&r.seq).expect("made by cache_for");
        let rows = self.model.draft(
            &mut self.backend,
            &mut self.alloc,
            BlockSeq {
                cache,
                last,
                anchor_pos: r.tokens.len() - 1,
                conv: &conv,
            },
            n,
            (sampling || markov) && !v2,
            self.opts.min_confidence > 0.0,
        )?;
        // A rank above 0 of `--tp-draft-split` ran its share of the pass: rank 0 picks.
        if self.opts.tp.as_ref().is_some_and(|t| !t.leads()) {
            return Ok(());
        }
        if v2 {
            // DFlash 2: the block's candidates, chosen in order.
            self.pick_block(r, last, rows, &conv, true);
            return Ok(());
        }
        let to_target = |i: u32| self.model.token_of(i, &conv);
        if !sampling && !markov {
            r.out.tokens = rows.argmax.iter().map(|&i| to_target(i)).collect();
            r.out.probs.clear();
            return Ok(());
        }
        let v = self.model.n_vocab;
        let n_embd = self.model.cfg.n_embd;
        let (scale, softcap) = (self.model.cfg.logit_scale, self.model.cfg.logit_softcap);
        let mut logits = rows.logits.expect("asked for");
        let mut out = Draft::default();
        let mut prev = last;
        for (i, row) in logits.chunks_exact_mut(v).enumerate() {
            if markov {
                let (bias, w1_row) =
                    self.model
                        .markov_step(&mut self.backend, &mut self.alloc, prev)?;
                row.iter_mut().zip(&bias).for_each(|(l, b)| *l += b);
                if self.opts.min_confidence > 0.0 {
                    let h = &rows.hidden.as_ref().expect("asked for")[i * n_embd..(i + 1) * n_embd];
                    if self.model.confidence(h, &w1_row) < self.opts.min_confidence {
                        break;
                    }
                }
            }
            let pick = if sampling {
                let q = softmax_row(row, self.opts.temperature, scale, softcap);
                let pick = sample(&q, self.rng.next_f64());
                let mut full = vec![0f32; self.n_target_vocab];
                match self.model.d2t.as_deref().or(self.model.head_ids()) {
                    Some(m) => q
                        .iter()
                        .enumerate()
                        .for_each(|(j, &p)| full[m[j] as usize] = p),
                    // The head's rows are the target's first (all, or a shortlist).
                    None => full[..q.len()].copy_from_slice(&q),
                }
                out.probs.push(full);
                pick
            } else {
                argmax(row)
            };
            prev = to_target(pick as u32);
            out.tokens.push(prev);
        }
        *r.out = out;
        Ok(())
    }

    /// `--tp-draft-split`: the all-reduces the communicator issued before a round. `None`
    /// without the split.
    fn round_start(&self) -> Option<u32> {
        let t = self.opts.tp.as_ref()?;
        t.sums.all_reduces(t.rank)
    }

    /// `--tp-draft-split`: a round of `batch` that failed on this rank still runs the FFN sums
    /// it left ([`round_sums`]: the same on every rank), with zeros for its partials, so that
    /// the other ranks' round ends at once and every rank's communicator stays in step (a sum
    /// left out would hold the others until the timeout and fail the communicator for good).
    /// The others' drafts of the round are lost; this rank returns its error. Sums of a failed
    /// device (the communicator's error) are not retried. If the zeros cannot go either, the
    /// communicator fails and cuts its connections ([`crate::tp_net::Comm::abort`]): the
    /// others' sums fail at once rather than at the timeout. A round whose sums failed (the
    /// communicator's error, here or on another rank) fails.
    fn round_end(
        &mut self,
        batch: &[DraftRequest<'_>],
        before: Option<u32>,
        r: Result<(), String>,
    ) -> Result<(), String> {
        let Some(t) = self.opts.tp.clone() else {
            return r;
        };
        if r.is_ok()
            && let Some(e) = t.sums.error()
        {
            return Err(format!(
                "--tp-draft-split: the draft round's sums failed: {e}"
            ));
        }
        let (Err(e), Some(before)) = (&r, before) else {
            return r;
        };
        let Some(ran) = t
            .sums
            .all_reduces(t.rank)
            .filter(|_| t.sums.error().is_none())
        else {
            return r;
        };
        let c = &self.model.cfg;
        let v2 = self.model.selector().is_some();
        let deepest = (batch.iter().filter(|r| !r.tokens.is_empty()))
            .map(|r| r.max)
            .max();
        let asking = (batch.iter())
            .filter(|r| r.max > 0 && !r.tokens.is_empty())
            .count();
        let shape = RoundShape {
            v2,
            n_layer: c.n_layer,
            n_embd: c.n_embd,
            block: if v2 {
                self.block_rows(asking, deepest.unwrap_or(0))
            } else {
                c.block_size
            },
            first: self.model.first_row,
            head: self.model.tp_head_split(),
        };
        let sums = round_sums(shape, batch.iter().map(|r| (r.max, !r.tokens.is_empty())));
        let left = sums_left(&sums, ran.wrapping_sub(before));
        match send_zero_sums(&mut self.backend, &t, left) {
            Ok(()) => {
                tracing::warn!(
                    error = %e,
                    sums = left.len(),
                    "--tp-draft-split: a draft round failed here, its other sums went as zeros"
                );
                r
            }
            // The others wait for sums this rank cannot send: the communicator fails and cuts
            // its connections, as a rank that died, so that theirs fail now (not at the
            // timeout) and the session ends as it does when a rank goes.
            Err(z) => {
                let e = format!("{e}; its other --tp-draft-split sums failed too: {z}");
                tracing::error!(error = %e, "--tp-draft-split: a draft round failed here");
                t.sums.abort(e.clone());
                Err(e)
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: [`send_zero_sums`] on this thread fails as if it could not make its graph.
    pub(crate) static FAIL_ZERO_SUMS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What a draft round's FFN sums depend on besides its requests ([`round_sums`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct RoundShape {
    /// DFlash 2: one pass over every asking sequence's block.
    pub v2: bool,
    pub n_layer: usize,
    pub n_embd: usize,
    pub block: usize,
    /// The block's first row that gives a draft ([`model::first_row`]).
    pub first: usize,
    /// DFlash 2's head split over the ranks ([`tp_head`]), if set.
    pub head: Option<tp_head::Split>,
}

/// `--tp-draft-split`: the values of each sum (one a layer of every draft pass, in order, then
/// the pass's head exchange where its head splits, [`tp_head`]) a round runs for requests
/// `(max, has tokens)`, as [`DflashDrafter::step_from`] runs them: DFlash 2 one pass over the
/// blocks of every request asking for drafts, DFlash one pass per such request of `max` rows
/// after the first (at most the block). Take-ins sum nothing.
pub(crate) fn round_sums(s: RoundShape, reqs: impl Iterator<Item = (usize, bool)>) -> Vec<usize> {
    let asking: Vec<usize> = reqs
        .filter(|&(max, tokens)| max > 0 && tokens)
        .map(|(max, _)| max)
        .collect();
    let passes: Vec<usize> = if s.v2 {
        let rows = s.block * asking.len();
        (rows > 0).then_some(rows).into_iter().collect()
    } else {
        asking
            .iter()
            .map(|&max| (max + s.first).min(s.block))
            .filter(|&n| n > s.first)
            .collect()
    };
    passes
        .iter()
        .flat_map(|&rows| {
            // A DFlash 2 pass's output rows: each block's after its first.
            let out = rows / s.block * (s.block - s.first);
            let head = s
                .head
                .filter(|h| s.v2 && h.takes(out))
                .map(|h| h.values(out));
            std::iter::repeat_n(rows * s.n_embd, s.n_layer).chain(head)
        })
        .collect()
}

/// The sums of a round's `sums` after the first `done` (a failed round's left).
pub(crate) fn sums_left(sums: &[usize], done: u32) -> &[usize] {
    sums.get(done as usize..).unwrap_or_default()
}

/// Runs an all-reduce of `n` zeros over share `t`'s ranks for each `n` of `sizes`, in order,
/// through the op a draft pass sums with (the same exchanges as the other ranks' pass).
pub(crate) fn send_zero_sums(
    backend: &mut Backend,
    t: &TpShare,
    sizes: &[usize],
) -> Result<(), String> {
    let Some(&max) = sizes.iter().max() else {
        return Ok(());
    };
    #[cfg(test)]
    if FAIL_ZERO_SUMS.get() {
        return Err("no graph for the zero sums (test)".into());
    }
    let size = 16 + 4 * sizes.len();
    let ctx = Context::new(size, size);
    let zeros = ctx
        .new_tensor(types::F32, &[max as i64])
        .named("zeros")
        .as_input();
    let mut graph = ctx.new_graph(size);
    for &n in sizes {
        let x = ctx.view_1d(zeros, n as i64, 0);
        graph.expand(t.sums.all_reduce(&ctx, t.rank, x));
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .map_err(|e| e.to_string())?;
    zeros.set_f32(&vec![0.0; max]);
    backend.compute(&graph).map_err(|e| e.to_string())
}

/// The first position whose row a ring of `window` positions still holds when a sequence of
/// `n_tokens` tokens (a request's [`DraftRequest::tokens`]) has had every row before its last
/// token taken in. Rows below it are overwritten before any pass reads the ring: a prompt's
/// chunks come with the whole prompt as `tokens`, and the prompt's last rows arrive (and take
/// those cells) before the first draft; a decode step's rows end at the token before the last.
fn ring_keep_from(n_tokens: usize, window: usize) -> usize {
    n_tokens.saturating_sub(1 + window)
}

/// The first of a step's `ran` rows (positions from `start`, of a sequence of `n_tokens`
/// tokens) that [`DflashDrafter::ingest`] takes in; `ran` when none. A ring holds `window`
/// positions, so a chunk's rows before its last `window` are overwritten; and a piece of
/// [`INGEST_CHUNK`] rows that the sequence's later rows overwrite before any pass reads the
/// ring (a long prompt's early chunks) is left out whole, so the pieces taken in are the same
/// ones, of the same rows, as without the cut. Never grows when `n_tokens` shrinks.
fn ingest_from(n_tokens: usize, start: usize, ran: usize, window: usize) -> usize {
    let keep = ring_keep_from(n_tokens, window);
    let mut at = ran.saturating_sub(window);
    while at < ran {
        let n = INGEST_CHUNK.min(ran - at);
        if start + at + n > keep {
            return at;
        }
        at += n;
    }
    ran
}

/// Consecutive groups of `(item, rows)` of at most `cap` rows each (an item of more rows than
/// `cap` alone), in order.
fn pack_rows(items: impl Iterator<Item = (usize, usize)>, cap: usize) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut rows = 0;
    for (item, n) in items {
        match groups.last_mut() {
            Some(g) if rows + n <= cap => g.push(item),
            _ => {
                groups.push(vec![item]);
                rows = 0;
            }
        }
        rows += n;
    }
    groups
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in row.iter().enumerate() {
        if x > row[best] {
            best = i;
        }
    }
    best
}

/// The checkpoint's logit scale (0: none) and soft cap (0: none) applied to a logit.
fn logit_transform(x: f32, scale: f32, softcap: f32) -> f32 {
    let x = if scale != 0.0 { x * scale } else { x };
    if softcap > 0.0 {
        softcap * (x / softcap).tanh()
    } else {
        x
    }
}

/// `softmax(transform(row) / temperature)`, where the transform is the checkpoint's logit scale
/// and soft cap.
fn softmax_row(row: &[f32], temperature: f32, scale: f32, softcap: f32) -> Vec<f32> {
    let t = |x: f32| logit_transform(x, scale, softcap);
    let max = row.iter().map(|&x| t(x)).fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = row
        .iter()
        .map(|&x| ((t(x) - max) / temperature).exp())
        .collect();
    let sum: f32 = p.iter().sum();
    p.iter_mut().for_each(|x| *x /= sum);
    p
}

/// The index `u` (uniform in `[0, 1)`) falls on in the distribution `p`.
fn sample(p: &[f32], u: f64) -> usize {
    let mut acc = 0f64;
    for (i, &x) in p.iter().enumerate() {
        acc += x as f64;
        if u < acc {
            return i;
        }
    }
    // Rounding: the last token with any mass.
    p.iter().rposition(|&x| x > 0.0).unwrap_or(0)
}

impl ModelDrafter for DflashDrafter {
    fn hidden_layers(&self) -> Vec<usize> {
        self.model.cfg.target_layers.clone()
    }

    fn later_bytes(&self) -> usize {
        if self.pool.is_some() {
            return 0;
        }
        let made = self.caches.len() + self.spare.len();
        let cfg = &self.model.cfg;
        cache::CachePool::slot_bytes(cfg, cfg.block_size, self.model.window)
            * self.max_seqs.saturating_sub(made)
    }

    fn step(&mut self, batch: &mut [DraftRequest<'_>]) -> Result<(), String> {
        let before = self.round_start();
        let r = self.step_from(batch, Src::Host);
        self.round_end(batch, before, r)
    }

    /// The take-in graph gathers the rows it needs where the target's step left them: the
    /// same floats as from the host, without reading every captured row back (#1181).
    fn reads_device_rows(&self) -> Option<usize> {
        self.device
    }

    fn step_device(
        &mut self,
        batch: &mut [DraftRequest<'_>],
        rows: &DeviceHidden<'_>,
    ) -> Result<(), String> {
        let before = self.round_start();
        let r = if rows.first.len() != batch.len() {
            Err(format!(
                "{} first rows for {} requests",
                rows.first.len(),
                batch.len()
            ))
        } else {
            self.step_from(batch, Src::Device(rows))
        };
        self.round_end(batch, before, r)
    }

    fn release(&mut self, seq: SeqId) {
        self.held.remove(&seq);
        if let Some(c) = &mut self.conv {
            c.release(seq);
        }
        let Some(c) = self.caches.remove(&seq) else {
            return;
        };
        if let Some(slot) = c.slot() {
            // Its views go; the slot takes the next sequence.
            drop(c);
            self.pool
                .as_mut()
                .expect("a slot is of the pool")
                .give(slot);
        } else if self.spare.len() < SPARE_CACHES
            || (self.opts.reserve_caches && self.spare.len() < self.max_seqs)
        {
            self.spare.push(c);
        }
    }

    /// DFlash 2 runs the whole block whatever the depth.
    fn block_drafts(&self) -> Option<usize> {
        self.model.cfg.v2.is_some().then(|| self.max_drafts())
    }

    /// With [`DflashOptions::hold_take_ins`] ([`Self::hold`]): DFlash 2, and DFlash (#1377),
    /// whose rounds take each sequence in alone, so a round of 16 gated sequences ran 16
    /// take-in graphs a step. A drafter split over the two GPUs of `--tp 2` too: a take-in sums
    /// nothing over the ranks ([`round_sums`]), and both ranks hold the same rows, as each gets
    /// every round's requests. Not over machines, where it was not measured.
    fn holds_take_ins(&self) -> bool {
        let pair = |t: &TpShare| matches!(t.sums, DraftSums::Pair(_));
        self.opts.hold_take_ins && self.opts.tp.as_ref().is_none_or(pair)
    }

    /// A lone request takes in its rows from [`ingest_from`] on (`step` runs [`Self::ingest`]
    /// for it).
    fn rows_read_from(&self, n_tokens: usize, start: usize, ran: usize) -> usize {
        ingest_from(n_tokens, start, ran, self.model.window)
    }
}

/// [`ModelDrafter::block_drafts`] of the `--spec dflash` drafter at `path`, from its config
/// alone (no weights read): the ranks above 0 of tensor parallelism over machines (#619), which
/// leave the drafting to rank 0 but must verify as many rows.
pub fn block_drafts_of(path: &std::path::Path) -> Result<Option<usize>, String> {
    let cfg = Source::open(path)?
        .config(Flavor::Dflash)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(cfg
        .v2
        .is_some()
        .then(|| cfg.block_size - model::first_row(Flavor::Dflash, &cfg)))
}

/// What the drafter at `path` (`--spec dflash`, or `dspark` by `flavor`) reads from a
/// hyper-connection target, and at which layers, from its config alone (no weights read): every
/// rank of tensor parallelism over machines reads it, also the ones that leave the drafting to
/// rank 0. The layers count as the loaded drafter's do, also where the target's drafters name
/// layer inputs (`reads`, a target of `n_layer` layers).
pub fn taps_of(
    path: &std::path::Path,
    flavor: Flavor,
    reads: &DrafterReads,
    n_layer: usize,
) -> Result<(Taps, Vec<usize>), String> {
    let source = Source::open(path)?;
    let mut cfg = source
        .config(flavor)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if reads.ids_are_inputs {
        cfg.read_inputs(n_layer, matches!(source, Source::Gguf(_)))
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok((cfg.taps, cfg.target_layers))
}
