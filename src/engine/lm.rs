//! The real engine for Qwen3.5 / 3.6 GGUF models (`qwen35`, `qwen35moe`) and Qwen3.8-Flash-Next
//! (`qwen4exp`) on the CPU or one GPU.
//!
//! [`LmEngine::generate`] renders and tokenizes the prompt on the caller's task (so
//! template errors and context overflows come back as request errors), then queues the request
//! for the worker thread. The worker owns the model, the backend, the compute allocator and the
//! decode state; it prefills the prompt (in chunks of [`PREFILL_CHUNK`] tokens) and then
//! decodes one token per step, streaming [`TokenEvent`]s back.
//!
//! The worker runs continuous batching (#34). Every step it admits waiting requests (in the
//! order of [`super::queue`]: FCFS by default) while there
//! are sequence slots and KV blocks for them, then runs one forward pass over every decoding
//! sequence (one token each) plus prefill chunks of admitted prompts, up to
//! `max_batch_tokens` tokens in all, and hands each sequence its row of logits. Attention K/V
//! live in a block pool ([`crate::kv`]); a prompt that starts with a cached prefix shares its
//! blocks and resumes from a saved recurrent state ([`super::saved_states`]). Decoding
//! sequences keep their recurrent states in slots `0..n`, so a decode step's DeltaNet layers
//! run as one `n`-sequence op and repeat the same graph (see [`Executor`]).
//!
//! Per-sequence work ([`Active`]: sampler, detokenizer, reasoning / tool-call / stop parsers,
//! counters) is separate from the model step.
//!
//! With speculative decoding on ([`LmConfig::spec`], see [`crate::spec`]), decoding
//! sequences feed their last token plus drafts as one verify group; each sequence accepts a
//! prefix of its drafts plus a bonus token, trims its KV block table, and its recurrent state
//! is advanced by the kept tokens only ([`Executor::commit`]).

mod adaptive;
mod arrivals;
mod auto_recover;
mod bandwidth;
mod captures;
mod chat_format;
pub mod conv_tier;
mod dead_thread;
mod draft_defer;
mod draft_repeat;
mod draft_tree;
mod early_commit;
mod even;
mod first_rows;
mod fit;
mod grid;
mod host_tier;
mod host_time;
mod image_room;
mod kv_fit;
mod kv_split;
mod kv_vmm;
mod layout;
mod lend_again;
mod load_cache;
mod long_fit;
mod mtp_ngram;
mod nan_row;
mod node;
mod pair_tp;
mod pipe;
mod pipe_auto;
pub mod pipe_split;
mod plan;
mod preempt;
mod prompt_lp;
pub mod rank_settings;
mod reasoning_stop;
pub mod report;
mod response_format;
mod ring_room;
mod slo;
mod slot_backing;
mod spec;
mod ssd_tier;
mod steering;
mod stream;
mod take_in_later;
mod think_budget;
mod tp_node;
pub mod tp_pair;
mod verify_warmup;
mod vision;
mod vram;
mod vram_trace;
mod waves;
use chat_format::ChatFormat;
use response_format::{Constraint, FirstCall, GrammarCache, MaskPool};

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::model_meta::ModelMeta;
use super::queue::{Scheduling, SchedulingPolicy, Ticket, WaitQueue};
use super::ring_checkpoints::{self, RingCheckpoints};
use super::sampling::{NO_TOKEN, Sampler, best_token};
use super::saved_states::{
    DropRule, Kind as SaveKind, SavedStates, Stored, message_save_due, save_points, step_save_due,
};
use super::stop::StopMatcher;
use super::{
    Engine, EngineError, EngineStats, FinishReason, GenerateRequest, ModelInfo, Prompt,
    SamplingParams, TokenEvent, TokenStream, Usage,
};
use crate::chat_template::{ChatTemplate, Markup, Rendered};
use crate::gguf::GgufFile;
use crate::kv::radix::{PrefixMatch, RadixCache};
use crate::kv::{BlockId, BlockPool, BlockTable};
use crate::model::core::kept_rows::Keep;
use crate::model::core::{
    Executor, Group, KV_BLOCK, KvPool, KvRing, Logits, Media, Model, PROMPT_GRAPHS, Pool,
    PromptNext, SeqInput, SpecPool, StatePool, StepPart, StepsGrow,
};
use crate::residency::ExpertMode;
use crate::residency::fallback::known_node;
use crate::spec::accept;
use crate::spec::{
    DeviceHidden, Draft, DraftRequest, SeqId, SpecConfig, SpecCounters, TargetInfo, TokenDrafter,
};
use crate::tokenizer::{Context, RecentPrompts, Seen, Tokenizer};
use crate::vision::hold::MmprojMode;
pub use pipe::DEFAULT_MIN_GROUP as DEFAULT_PIPELINE_MIN_GROUP;
pub use preempt::KvAdmission;
use preempt::Waiting;
pub use slo::SloTargets;
pub use spec::set_take_in_now as set_mtp_take_in_now;
pub use spec::set_take_in_sorted as set_mtp_take_in_sorted;
use spec::{Drafting, SeqTarget, draft_cap};
pub use take_in_later::set_take_in_later as set_mtp_take_in_later;

/// Default [`LmConfig::pipeline_prompt`]: eight 512-token micro-chunks per step.
pub const PIPELINE_PROMPT: usize = 4096;

/// With no ring and KV slot free, a prompt that shares this many tokens with a warm sequence
/// takes it over however long that one is: reading them again costs more than a template's
/// first tokens do ([`Worker::warm_match`]).
const SHARED_WORTH_TAKING: usize = 2048;

/// Whether a prompt that shares less than half of a warm sequence, and would resume `resumed`
/// tokens from it, leaves it alone ([`Worker::warm_match`]): with a ring and KV slot to `spare`
/// always, else unless the sequence is the `oldest`, which goes anyway, or the prompt would have
/// [`SHARED_WORTH_TAKING`] tokens to read again.
fn leaves_alone(resumed: usize, spare: bool, oldest: bool) -> bool {
    spare || !oldest && resumed < SHARED_WORTH_TAKING
}

/// Prompt tokens per prefill graph. Bounds the attention scores buffer
/// (`n_kv × chunk × n_head` floats) for long prompts.
pub const PREFILL_CHUNK: usize = 512;

/// `--ring-checkpoint-every` by default.
pub const RING_CHECKPOINT_EVERY: usize = 1024;

/// `--ring-checkpoint-span` by default.
pub const RING_CHECKPOINT_SPAN: usize = 8192;

/// Bytes of recent prompts the tokenizer keeps (`--tokenizer-cache-mib`) by default: some sixty
/// chats of 128K tokens.
pub const TOKENIZER_CACHE: usize = 64 << 20;

/// Tokens per forward pass (`--max-batch-tokens`) by default.
pub const MAX_BATCH_TOKENS: usize = 1024;

/// Default [`LmConfig::grammar_threads`]: a cached mask is a lookup, a new grammar state a
/// walk of the vocabulary's trie; two threads keep a few such walks per step off the sampling.
pub const GRAMMAR_THREADS: usize = 2;

/// The default on a GPU that shares its memory with the host (GB10; the owner's choice): a
/// 4K-token prompt chunk reads each routed expert once instead of once per 512 tokens.
/// Qwen3.8-Flash-Next on the GB10 prefilled ~2x faster (with ggml's MMQ experts); 8192 measured
/// the same speed with twice the step buffers. Greedy output differs from 1024-token steps
/// for prompts longer than a chunk (other step sums).
pub const MAX_BATCH_TOKENS_INTEGRATED: usize = 4096;

/// `LEGION_DEBUG_DRAFT_LOG=<file>` (debug): one line per lone block window (`B`: the block's
/// stated chances and what the window weighed) and per verified draft run (`W`: drafts,
/// accepted, step ms), to read beside Basalt's `--draft-log`.
fn draft_log(line: impl FnOnce() -> String) {
    use std::io::Write;
    static LOG: std::sync::OnceLock<Option<Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let log = LOG.get_or_init(|| {
        let path = std::env::var_os("LEGION_DEBUG_DRAFT_LOG")?;
        (std::fs::OpenOptions::new().create(true).append(true))
            .open(path)
            .ok()
            .map(Mutex::new)
    });
    if let Some(f) = log
        && let Ok(mut f) = f.lock()
    {
        let _ = writeln!(f, "{}", line());
    }
}

/// `--max-batch-tokens` when none is given; `integrated`: the engine's GPU shares the host's
/// memory ([`integrated_gpu`]).
pub fn default_max_batch_tokens(device: DeviceChoice, integrated: bool) -> usize {
    match device {
        DeviceChoice::Cuda if integrated => MAX_BATCH_TOKENS_INTEGRATED,
        _ => MAX_BATCH_TOKENS,
    }
}

/// `--prefill-chunk` when none is given: [`PREFILL_CHUNK`], or on an integrated GPU the whole
/// step (sliding-window rings already hold whole steps there, see [`LmConfig::ring_step`]).
pub fn default_prefill_chunk(
    device: DeviceChoice,
    integrated: bool,
    max_batch_tokens: usize,
) -> usize {
    match device {
        DeviceChoice::Cuda if integrated => max_batch_tokens.max(PREFILL_CHUNK),
        _ => PREFILL_CHUNK,
    }
}

/// Whether `--device cuda` runs on an integrated GPU: there is no discrete one, but an
/// integrated one (the engine's own choice, see `layout`).
pub fn integrated_gpu() -> bool {
    use crate::ggml::{DeviceKind, device_by_kind};
    device_by_kind(DeviceKind::Gpu).is_none() && device_by_kind(DeviceKind::IntegratedGpu).is_some()
}

/// Whether a drafter on the target's one GPU reads a prompt step's captured rows where the step
/// left them ([`crate::spec::ModelDrafter::step_device`], #1375): on discrete GPUs but V100s, whose
/// NVLink copies to the host were not measured against it. The executor still reads them back
/// where a step runs in parts or stages.
fn drafts_beside_prompts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !integrated_gpu() && !any_volta(&crate::ggml::devices()))
}

/// Whether the load drops the model files' pages from the page cache (#836): on an integrated
/// GPU, unless `--keep-load-cache`. There the weights, the KV cache and the step buffers come
/// out of the same memory as the page cache; allocated while tens of GiB of it sit in memory,
/// they get scattered pages, and about one server start in three ran every prompt kernel
/// 5-15% slower (an 8K-token prompt 4.2 -> 4.6-5.4 s on a DGX Spark). Freed first, they get
/// unfragmented memory. Bytes read later come from the files again: the same output.
pub fn release_load_cache(keep: bool, kind: Option<crate::ggml::DeviceKind>) -> bool {
    !keep && kind == Some(crate::ggml::DeviceKind::IntegratedGpu)
}

/// What `--moe-kernel auto` runs for the routed experts of big steps. The fused op
/// ([`crate::model::moe_ffn`]) on its `mma.m16n8k16` GEMMs (`mma16`: sm_80+) beats ggml's MMQ
/// `mul_mat_id` on the GB10 (Qwen3.8-Flash-Next, 8K-token prompt: 1,062 -> 1,260 tok/s), and
/// `auto` keeps it. Where the op only has Volta's `mma.m8n8k4`, which GPUs from sm_80 on emulate,
/// a GPU sharing the host's memory with every expert in device memory takes ggml's MMQ instead
/// (GB10: 457 vs 744 tok/s). Discrete GPUs keep the op until measured; experts in host memory
/// keep it (it stages them into VRAM). `integrated`, `cc_major`: the engine's GPU.
pub fn resolve_moe_kernel(
    kernel: crate::model::core::MoeKernel,
    mode: ExpertMode,
    integrated: bool,
    cc_major: Option<i32>,
    mma16: bool,
) -> crate::model::core::MoeKernel {
    use crate::model::core::MoeKernel;
    match (kernel, mode, cc_major) {
        (MoeKernel::Auto, ExpertMode::Device, Some(cc)) if integrated && cc >= 8 && !mma16 => {
            MoeKernel::Graph
        }
        (k, _, _) => k,
    }
}

/// Whether `dev`'s step compute buffers can spill into host memory (unified memory).
#[cfg(feature = "cuda")]
fn spills(dev: crate::ggml::Device) -> bool {
    cuda_index(dev)
        .and_then(crate::residency::cuda::spill_type)
        .is_some()
}

#[cfg(not(feature = "cuda"))]
fn spills(_: crate::ggml::Device) -> bool {
    false
}

/// The CUDA index of a ggml CUDA device (`CUDA<n>`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn cuda_index(dev: crate::ggml::Device) -> Option<usize> {
    dev.name().strip_prefix("CUDA")?.parse().ok()
}

/// Each stage's CUDA device: CUDA0, CUDA1, ... in order, but for a rank of a GPU pair
/// (`--tp 2`), whose one stage is on the pair's first or second GPU. (The stage's number off
/// CUDA, where nothing asks.)
fn stage_cuda(layout: &layout::Layout) -> Vec<usize> {
    (layout.stages.iter().enumerate())
        .map(|(s, (d, _))| d.and_then(cuda_index).unwrap_or(s))
        .collect()
}

/// Refuses a layout with a GPU this binary has no code of its architecture's level for
/// ([`crate::hw::cuda_arch::check`]): the stages' devices and tensor parallelism's GPUs.
#[cfg(feature = "cuda")]
fn check_gpu_code(layout: &layout::Layout) -> Result<(), LoadError> {
    for dev in layout_gpus(layout) {
        if let Some(index) = cuda_index(dev)
            && let Some(e) = crate::hw::cuda_arch::check(index, || dev.description())
        {
            return Err(LoadError::Device(e));
        }
    }
    Ok(())
}

/// Refuses `--dense-int8`'s copies on a layout with a GPU their kernel does not run on
/// ([`crate::model::dense_i8::refused`]); the code for it is [`check_gpu_code`]'s to check.
#[cfg(feature = "cuda")]
fn check_dense_int8(layout: &layout::Layout) -> Result<(), LoadError> {
    for dev in layout_gpus(layout) {
        if let Some(index) = cuda_index(dev)
            && let Some(cc) = crate::hw::per_device::compute_capability(index)
            && let Some(e) = crate::model::dense_i8::refused(index, &dev.description(), cc)
        {
            return Err(LoadError::Device(e));
        }
    }
    Ok(())
}

/// The layout's GPUs: the stages' devices and tensor parallelism's.
#[cfg(feature = "cuda")]
fn layout_gpus(layout: &layout::Layout) -> impl Iterator<Item = crate::ggml::Device> + '_ {
    layout
        .stages
        .iter()
        .filter_map(|s| s.0)
        .chain(layout.tp_devices.iter().copied())
}

/// Warns, once per GPU of the layout, when `--nvfp4-a4` asks for the W4A4 kernels and this
/// build has no FP4 code for that GPU ([`crate::model::nvfp4_a4::supported_on`]; an sm_121a
/// binary on an RTX 50, say, #1200): its NVFP4 matmuls stay W4A16 there.
#[cfg(feature = "cuda")]
fn warn_nvfp4_a4(layout: &layout::Layout, a4: crate::model::core::Nvfp4A4) {
    if a4 == crate::model::core::Nvfp4A4::Off {
        return;
    }
    let mut warned = std::collections::BTreeSet::new();
    for dev in layout_gpus(layout) {
        if let Some(index) = cuda_index(dev)
            && warned.insert(index)
            && !crate::model::nvfp4_a4::supported_on(index)
        {
            tracing::warn!(
                gpu = index,
                device = %dev.description(),
                "--nvfp4-a4: W4A4 kernels not in this build for this GPU, using W4A16"
            );
        }
    }
}

/// What the log says when the expert cache leaves out `layers` MoE layers of an NVFP4 checkpoint
/// (experts with a scale each) because `--nvfp4-cache` is not given (#1486); `None`: it leaves
/// none out.
fn nvfp4_uncached(layers: usize, slots: usize) -> Option<String> {
    (layers > 0).then(|| {
        format!(
            "expert cache: {layers} layers of NVFP4 experts stay out of it ({slots} slots in all), \
             so every step reads them from host memory. --nvfp4-cache caches them in VRAM; add \
             --nvfp4-stage for faster long prompts"
        )
    })
}

/// Whether any of `devs` (a meta device's GPUs) is a V100 (compute capability 7.0).
#[cfg(feature = "cuda")]
fn any_volta(devs: &[crate::ggml::Device]) -> bool {
    devs.iter()
        .filter_map(|&d| cuda_index(d))
        .filter_map(crate::residency::cuda::caps)
        .any(|c| (c.cc_major, c.cc_minor) == (7, 0))
}

#[cfg(not(feature = "cuda"))]
fn any_volta(_: &[crate::ggml::Device]) -> bool {
    false
}

/// VRAM below which a one-GPU or layer-split stage's decode state spills (#1131): it would not
/// fit at all. Under tensor parallelism it spills once it takes the reserve the steps need
/// (their buffers cannot spill there).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const STATE_SPILL_SLACK: usize = 512 << 20;

/// Whether stage `si`'s decode state spills into host memory (#1131), and its KV pool's
/// buffer type then: the state (`state.0` bytes over the stage's GPUs, `state.1` of them its
/// sliding-window rings) on discrete GPUs, when it does not fit beside the weights and
/// `reserve` (`tp`: tensor parallelism, one meta device or a `--tp-per-gpu` rank) or at all.
/// The rings (and the pool's blocks without a host tier) then go in VRAM as far as the reserve
/// and the rest of the state stay free, past that in pinned memory on each GPU's host NUMA
/// node, which the GPU reads over the link. `None` where it fits: as before.
#[cfg(feature = "cuda")]
fn state_spill(
    layout: &layout::Layout,
    hp: &crate::model::core::Hparams,
    si: usize,
    dev: crate::ggml::Device,
    (state, rings): (usize, usize),
    reserve: usize,
    tp: bool,
) -> Result<Option<crate::ggml::BufferType>, String> {
    let gpus = if layout.tp_devices.is_empty() {
        vec![dev]
    } else {
        layout.tp_devices.clone()
    };
    if !spill_needed(
        (state, rings),
        layout.free_for_split(si, 0),
        reserve,
        gpus.len(),
        tp,
    ) || gpus
        .iter()
        .any(|d| d.kind() != crate::ggml::DeviceKind::Gpu)
    {
        return Ok(None);
    }
    let n_dev = gpus.len();
    let keep = reserve + (state - rings) / n_dev;
    let buft = spill_buft(layout, hp, &gpus, keep)?;
    let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
    let free = layout.free_for_split(si, 0) / n_dev;
    let stay = free.saturating_sub(keep).min(rings / n_dev);
    tracing::warn!(
        state_gib_per_gpu = gib(state / n_dev),
        rings_gib_per_gpu = gib(rings / n_dev),
        free_gib_per_gpu = gib(free),
        reserve_gib = gib(reserve),
        "the decode state does not fit in GPU memory beside the weights and the reserve: {:.2} \
         GiB per GPU of the sliding-window rings go to pinned host memory, read over the link \
         (slower decode), {:.2} GiB stay in VRAM{}; fewer --max-seqs keep them there",
        gib(rings / n_dev - stay),
        gib(stay),
        if layout.tp_devices.is_empty() {
            ""
        } else {
            " (the cache fit below measures the steps, may bring them back, and says where the \
             chats' history goes)"
        }
    );
    Ok(Some(buft))
}

/// The buffer type of a decode state spilled over `gpus` ([`state_spill`]), leaving `keep`
/// bytes free per GPU: one GPU's, or a meta device's over the stage's tensor-parallel GPUs.
#[cfg(feature = "cuda")]
fn spill_buft(
    layout: &layout::Layout,
    hp: &crate::model::core::Hparams,
    gpus: &[crate::ggml::Device],
    keep: usize,
) -> Result<crate::ggml::BufferType, String> {
    let idx = gpus
        .iter()
        .map(|d| cuda_index(*d).ok_or_else(|| format!("{} is not a CUDA GPU", d.name())))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(if layout.tp_devices.is_empty() {
        crate::residency::cuda::spill_type_keeping(idx[0], keep).ok_or_else(|| {
            format!(
                "CUDA{}'s driver cannot map host NUMA memory (cuMemCreate)",
                idx[0]
            )
        })?
    } else {
        let wrapped = crate::residency::cuda::spill_devices(&idx, keep)?;
        crate::ggml::meta::meta_device(
            &wrapped,
            crate::model::core::tp::megatron_rule(hp, gpus.len()),
        )
        .ok_or("cannot create the tensor-parallel decode state's device")?
        .buffer_type()
    })
}

/// What a tensor-parallel step that does not fit in VRAM is allocated in instead of failing
/// (#1488, [`crate::model::core::TpSpill`]); `above`: the most tokens of a step the fit counted
/// besides the images'. `None` where a driver cannot map host memory: such a step then fails
/// its requests, as before.
#[cfg(feature = "cuda")]
fn tp_step_spill(
    layout: &layout::Layout,
    hp: &crate::model::core::Hparams,
    above: usize,
) -> Option<crate::model::core::TpSpill> {
    let gpus = layout.tp_devices.clone();
    let idx: Vec<usize> = gpus.iter().filter_map(|d| cuda_index(*d)).collect();
    // Each GPU's part is reachable by the others, as ggml's own buffers are (the sums' copies).
    let pairs: Vec<(usize, usize)> = (0..idx.len())
        .flat_map(|j| (0..j).map(move |i| (i, j)))
        .map(|(i, j)| (idx[i], idx[j]))
        .collect();
    crate::residency::cuda::share_lent_steps(&pairs);
    // A step comes here with the GPUs full: what ggml's pool and cuBLAS take while it runs must
    // still fit (cuBLAS ends the process where it does not).
    match spill_buft(layout, hp, &gpus, crate::ggml::pool_room::GROWTH_ROOM_MIN) {
        Ok(buft) => Some(crate::model::core::TpSpill {
            buft,
            gpus,
            above,
            always: (idx.iter()).any(|&i| crate::residency::step_copy::forced_host(i).is_some()),
            looked: None,
        }),
        Err(e) => {
            tracing::warn!("a step that does not fit in GPU memory fails its requests: {e}");
            None
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn tp_step_spill(
    _: &layout::Layout,
    _: &crate::model::core::Hparams,
    _: usize,
) -> Option<crate::model::core::TpSpill> {
    None
}

#[cfg(not(feature = "cuda"))]
fn state_spill(
    _: &layout::Layout,
    _: &crate::model::core::Hparams,
    _: usize,
    _: crate::ggml::Device,
    _: (usize, usize),
    _: usize,
    _: bool,
) -> Result<Option<crate::ggml::BufferType>, String> {
    Ok(None)
}

/// Whether a decode state of `state.0` bytes (`state.1` of them rings) over `n_dev` GPUs with
/// `free` bytes free between them spills ([`state_spill`]): only rings spill, so not without
/// them; under tensor parallelism (`tp`) once it leaves less than `reserve` per GPU, else once
/// it leaves less than [`STATE_SPILL_SLACK`].
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn spill_needed(
    (state, rings): (usize, usize),
    free: usize,
    reserve: usize,
    n_dev: usize,
    tp: bool,
) -> bool {
    let keep = if tp { reserve } else { STATE_SPILL_SLACK };
    rings > 0 && state > free.saturating_sub(keep * n_dev.max(1))
}

/// Blocks a slotted pool hands out at once over `n_seqs` lazily backed slots (#1131) whose
/// host tier backs `held` blocks: each slot is backed up to its blocks rounded up to a whole
/// chunk ([`crate::residency::cuda::LAZY_CHUNK_ROWS`] rows), so `n_seqs` chunks of the room go
/// to the rounding. Counts a slot's VRAM blocks as host ones (a bound, never short).
pub(crate) fn lazy_slot_cap(held: usize, n_seqs: usize) -> usize {
    held.saturating_sub(n_seqs * LAZY_CHUNK_BLOCKS)
}

/// [`crate::residency::cuda::LAZY_CHUNK_ROWS`] in blocks.
pub(crate) const LAZY_CHUNK_BLOCKS: usize = 4096 / KV_BLOCK;

/// VRAM per GPU kept free past the steps' measured buffers and their margin when the slots'
/// shared chunks take what the load left (#1159).
const LEND_SAFETY: usize = 512 << 20;
#[cfg(feature = "cuda")]
const _: () = assert!(LAZY_CHUNK_BLOCKS * KV_BLOCK == crate::residency::cuda::LAZY_CHUNK_ROWS);

/// Gives a tensor-parallel stage's spilled decode state ([`state_spill`]) a new share of VRAM:
/// what leaves `keep` bytes per GPU free, from the next [`Executor::resize_kv`] on. False when
/// its state did not spill.
#[cfg(feature = "cuda")]
fn respill_tp(exec: &mut Executor, layout: &layout::Layout, keep: usize) -> Result<bool, String> {
    if layout.tp_devices.is_empty() || !exec.kv_spilled(0) {
        return Ok(false);
    }
    let buft = spill_buft(layout, exec.hp(), &layout.tp_devices, keep)?;
    tracing::info!(
        keep_mib = keep >> 20,
        "the decode state's rings leave the step buffers' room in VRAM"
    );
    exec.set_kv_spill(0, buft);
    Ok(true)
}

#[cfg(not(feature = "cuda"))]
fn respill_tp(_: &mut Executor, _: &layout::Layout, _: usize) -> Result<bool, String> {
    Ok(false)
}

/// What `--mtp-window n` comes to for the head: the window it takes (0: none) and, when the
/// flag does not apply or does little, why (a warning).
#[derive(Debug, PartialEq)]
pub(crate) struct MtpWindow {
    pub window: usize,
    pub note: Option<String>,
}

/// `--mtp-window n` for an MTP head of architecture `arch`: it windows the head's dense paged
/// attention (`paged`), not Gemma 4's assistant (which reads the target's cache), not a gather
/// path, not a sparse (QSA) head layer (`head_sparse`); a window of the whole context
/// (`ctx_size`) changes nothing; one below a KV block (64) is allowed but noted.
pub(crate) fn mtp_window_check(
    n: usize,
    arch: &str,
    paged: bool,
    head_sparse: bool,
    ctx_size: usize,
) -> MtpWindow {
    let off = |why: String| MtpWindow {
        window: 0,
        note: Some(why),
    };
    if n == 0 {
        return MtpWindow {
            window: 0,
            note: None,
        };
    }
    if arch == "gemma4" {
        return off(
            "--mtp-window does not apply to Gemma 4's assistant (it reads the target's \
                    cache): ignored"
                .into(),
        );
    }
    if !paged {
        return off(
            "--mtp-window needs the MTP head's paged attention (this run gathers: \
                    --attention gather, a host KV cache, a cache type the paged kernels cannot \
                    read, or --tp > 1): ignored"
                .into(),
        );
    }
    if head_sparse {
        return off("--mtp-window: this MTP head's attention is sparse (QSA): ignored".into());
    }
    if n >= ctx_size {
        return off(format!(
            "--mtp-window {n} covers the whole {ctx_size}-token context: no effect"
        ));
    }
    MtpWindow {
        window: n,
        note: (n < KV_BLOCK).then(|| {
            format!(
                "--mtp-window {n} is under one KV block ({KV_BLOCK}): the head sees very little"
            )
        }),
    }
}

/// The draft ceiling where `--spec-k` is not given: the architecture's (`arch_default`), else 4.
/// qwen4exp on an integrated GPU (the GB10) drafts up to 8: under the depth policy that gained
/// on code, lists and recall (+5-10%) and left prose and the chats flat (#387).
///
/// qwen35 / qwen35moe drafting with their MTP head on an integrated GPU draft up to 8 too: the
/// verify step of the dense Qwen3.8-27B reads its 21 GB whatever its rows, so deep drafts are
/// cheap there (GB10, k=4 -> 8: code 37.2 -> 44.6, recall 45.1 -> 73.2 tok/s, prose flat).
///
/// qwen4exp's MTP head on two GPUs without peer access (`far_pair`, `--tp 2`) drafts up to 4: on two
/// L40S 166.3 tok/s for one user, against 162.0 at 2 and 161.2 at 6 (medians of three starts, #1467).
pub(crate) fn default_spec_k(
    arch: &str,
    arch_default: Option<usize>,
    integrated: bool,
    mtp: bool,
    far_pair: bool,
) -> usize {
    if integrated && (arch == "qwen4exp" || (mtp && matches!(arch, "qwen35" | "qwen35moe"))) {
        8
    } else if far_pair && mtp && arch == "qwen4exp" {
        4
    } else {
        arch_default.unwrap_or(4)
    }
}

/// Whether `auto` gives an MTP head smaller copies of its 16-bit matrices to draft with
/// ([`draft_head_copy`], [`mtp_lm_head`]): on an integrated GPU, and for qwen4exp heads where the two
/// ranks of `--tp 2` have no peer access (`far_pair`, #1467: how Flash-Next NVFP4 is measured on two L40S).
pub(crate) fn drafts_on_copies(arch: &str, integrated: bool, far_pair: bool) -> bool {
    integrated || (far_pair && arch == "qwen4exp")
}

/// Whether the MTP head drafts with Q8_0 copies of its wide matrices: `--spec-draft-head-type`,
/// with `auto` [`default_mtp_head_q8`]. `wide`: the head ships its dense matrices 16-bit
/// ([`mtp_head_wide`]).
pub(crate) fn draft_head_q8(
    arg: crate::model::core::DraftHeadType,
    arch: &str,
    integrated: bool,
    wide: bool,
) -> bool {
    use crate::model::core::DraftHeadType;
    match arg {
        DraftHeadType::Q8_0 => true,
        DraftHeadType::Model | DraftHeadType::F16 => false,
        DraftHeadType::Auto => default_mtp_head_q8(arch, integrated, wide),
    }
}

/// The type the MTP head's wide matrices are copied to (`--spec-draft-head-type`): F16 for
/// `f16`, Q8_0 where [`draft_head_q8`] says so, else none (the head as shipped).
pub(crate) fn draft_head_copy(
    arg: crate::model::core::DraftHeadType,
    arch: &str,
    integrated: bool,
    wide: bool,
) -> Option<crate::ggml::ffi::ggml_type> {
    if arg == crate::model::core::DraftHeadType::F16 {
        Some(crate::ggml::types::F16)
    } else {
        draft_head_q8(arg, arch, integrated, wide).then_some(crate::ggml::types::Q8_0)
    }
}

/// Whether `--spec-draft-head-type auto` drafts with the Q8_0 copy, on an integrated GPU only:
/// - qwen35 / qwen35moe, whose Qwen3.8-27B head is BF16 (810 MiB a draft pass, 430 as Q8_0;
///   GB10, k=4: cycle 108-113 -> 102-106 ms, code 33.7 -> 37.2, prose 26.2 -> 28.8 tok/s,
///   accepted length unchanged);
/// - qwen4exp when the head is `wide`: the NVFP4 checkpoint's own head (BF16 dense parts, #823;
///   175 -> 92 MiB a draft pass). The released Q8_0 head GGUF is not wide and stays as stored.
///
/// Drafts only: the output stays exact.
pub(crate) fn default_mtp_head_q8(arch: &str, integrated: bool, wide: bool) -> bool {
    integrated && (matches!(arch, "qwen35" | "qwen35moe") || (arch == "qwen4exp" && wide))
}

/// Whether a type is a 16- or 32-bit float one: a matrix [`default_mtp_head_q8`] /
/// [`mtp_lm_head`] would copy to fewer bytes.
pub(crate) fn wide_float(ty: crate::ggml::ffi::ggml_type) -> bool {
    use crate::ggml::types;
    [types::BF16, types::F16, types::F32].contains(&ty)
}

/// Whether the MTP head of `model` ships its dense matrices 16- or 32-bit: its `eh_proj`
/// (qwen4exp's NVFP4 checkpoint: BF16; the released head GGUF: Q8_0).
pub(crate) fn mtp_head_wide(model: &crate::model::core::Model) -> bool {
    let name = format!("blk.{}.nextn.eh_proj.weight", model.hp.n_layer);
    model.w(&name).is_ok_and(|t| wide_float(t.ty()))
}

/// The output head the MTP head drafts with (`--spec-draft-lm-head`): `auto` is `q4` for the
/// qwen4exp head on an integrated GPU when the target's output head is `wide_output` (16- or
/// 32-bit: the NVFP4 checkpoint's BF16 head, 65,536 draft rows 320 -> 90 MiB a draft pass; on
/// one GB10 the draft passes' head time went 2.65 -> 0.75 ms a token, #823), else `model`.
/// Drafts only: every token is verified with the target's own head.
pub(crate) fn mtp_lm_head(
    arg: crate::spec::DraftLmHead,
    arch: &str,
    integrated: bool,
    wide_output: bool,
) -> crate::spec::DraftLmHead {
    use crate::spec::DraftLmHead;
    match arg {
        DraftLmHead::Auto if integrated && arch == "qwen4exp" && wide_output => DraftLmHead::Q4,
        DraftLmHead::Auto => DraftLmHead::Model,
        h => h,
    }
}

/// Kept graph shapes where `--mtp-kept-graphs` / `--verify-kept-graphs` are not given (#858):
/// `(mtp, verify)`, or `None` for the engine-wide defaults (16 and 0). qwen4exp drafting with its
/// MTP head on an integrated GPU drafts up to 8 tokens ([`default_spec_k`]), so 4 sequences take
/// in 2-9 rows each: ~100 take-in shapes in a C=4 run, and ~30 verify shapes (pool counts) that
/// the stage's 3 shared mixed graphs cycled through. Kept, they stop being rebuilt and captured
/// again (GB10, det C=4 run: ~60 MTP + ~20 target builds per 10 s -> 0). The MTP head's kept
/// graphs share one buffer; each kept verify graph has its own (~35-55 MiB on the GB10).
/// On discrete GPUs too (#1369): Qwen4-35B-A3B over an AC922's 2 V100s drafts at most 2 tokens,
/// yet at 1 request the depth policy's 1-3 verify rows and the MTP passes cycled through the 3
/// shared mixed graphs (~40 builds and ~600 captures per 10 s), ~2% of the step time with the
/// GPUs idle; kept: ~8 builds, 0 captures. The kept verify graphs stay within
/// [`crate::model::core::default_verify_budget`] of the free VRAM (~250-300 MiB a V100 there).
/// The same kernels: the same bits.
pub(crate) fn default_kept_graphs(arch: &str, mtp: bool) -> Option<(usize, usize)> {
    (mtp && arch == "qwen4exp").then_some((256, 32))
}

/// The bytes a stage's kept verify graphs may hold ([`crate::model::core::Executor::set_verify_budget`]):
/// `--verify-kept-mib` when given (0: no limit), else
/// [`crate::model::core::default_verify_budget`] of the stage device's `free` bytes after the
/// load (#858: 32 kept verify graphs at 16 sequences grew past the 1.4 GiB they took at 4).
pub(crate) fn verify_budget(mib: Option<usize>, free: usize) -> usize {
    match mib {
        Some(m) => m << 20,
        None => crate::model::core::default_verify_budget(free),
    }
}

/// The MTP head's attention window where `--mtp-window` is not given: the last 32,768
/// positions for qwen4exp's head on an integrated GPU (the GB10: at 64K depth the head's dense
/// attention cost 1.4 ms a pass, and the 64K grid cells went 34.1 / 35.1 -> 42.4 / 40.0 tok/s
/// with it; Strata's default too; verification stays exact), else every position (0).
pub(crate) fn default_mtp_window(arch: &str, mtp: bool, integrated: bool) -> usize {
    if mtp && integrated && arch == "qwen4exp" {
        32768
    } else {
        0
    }
}

/// Whether `--spec-max-batch` leaves the MTP head's depth to its cost model where
/// `--spec-gate-cost-model` is not given (`gate_cost_model` false): qwen4exp's head (`mtp`,
/// not `--spec-fixed`) on one integrated GPU (`single`: no tensor parallelism, no second
/// stage or machine). There a step's rows cost little next to the weights it reads, so drafts
/// still pay at large batches; the depth policy weighs each depth against the measured verify
/// step and drafts nothing where it does not pay. The same with `--tp 2` on two GPUs without peer
/// access (`far_pair`, #1467), whose 16 users were measured drafting. Elsewhere the gate stays.
pub(crate) fn default_mtp_ungated(
    arch: &str,
    mtp: bool,
    fixed: bool,
    integrated: bool,
    single: bool,
    far_pair: bool,
) -> bool {
    mtp && !fixed && (integrated && single || far_pair) && arch == "qwen4exp"
}

/// Whether `--spec-max-batch` leaves a block drafter's depth (DFlash 2, `block`, not
/// `--spec-fixed`) to its cost model where `--spec-gate-cost-model` is not given: for a
/// qwen4exp target on one integrated GPU (`single`: no tensor parallelism, no second stage or
/// machine, #1373). There a verify step's rows cost little next to the weights it reads, so a
/// few drafts still pay at 16 users; the depth policy drafts nothing where they do not. Also
/// for Muse Glimmer with `--tp 2` on two GPUs without peer access (`far_pair`): on two L40S the
/// gate cut 6 users' 1,265 tok/s to 321 at 8 on text the drafter copies. And for Muse Glimmer on
/// one integrated GPU (#1460), with the short passes of [`default_short_block_from`], where
/// `one_muse` says so: a Q4_K target ([`mostly_q4k`]; the NVFP4 one's prose at 16 users was a
/// little slower drafting) without `--spec-max-batch`, as a gate the user set holds. Other
/// targets' existing DFlash commands stay gated (`--spec-gate-cost-model off` ungates them).
pub(crate) fn default_block_ungated(
    arch: &str,
    block: bool,
    fixed: bool,
    integrated: bool,
    single: bool,
    far_pair: bool,
    one_muse: bool,
) -> bool {
    let muse = arch == crate::model::muse::ARCH;
    let one_integrated = integrated && single && (arch == "qwen4exp" || muse && one_muse);
    block && !fixed && (one_integrated || far_pair && muse)
}

/// `--spec-draft-short-block` where it is not given: the fewest drafting sequences whose pass
/// runs only the positions asked for, if any. For a Muse Glimmer target's DFlash 2 drafter
/// (`dflash`; DFlash's passes are short anyway) without a fixed depth, with a Q4_K target
/// (`q4k`) on one integrated GPU (`single`), the batches from [`MUSE_DFLASH_MAX_BATCH`] on
/// (#1460): with whole blocks of 16 for every user, prose at 16 users gained little over not
/// drafting. Smaller batches run whole blocks, as the drafter was trained.
pub(crate) fn default_short_block_from(
    arch: &str,
    dflash: bool,
    fixed: bool,
    single: bool,
    q4k: bool,
) -> Option<usize> {
    (arch == crate::model::muse::ARCH && dflash && !fixed && single && q4k)
        .then_some(MUSE_DFLASH_MAX_BATCH)
}

/// Whether more than half of the layers' weights `ty` finds are Q4_K (a UD-Q4_K_XL file keeps
/// some layers in other types).
pub(crate) fn mostly_q4k(
    layers: usize,
    ty: impl Fn(usize) -> Option<crate::ggml::ffi::ggml_type>,
) -> bool {
    let q4k = (0..layers).filter(|&il| ty(il) == Some(crate::ggml::types::Q4_K));
    q4k.count() * 2 > layers
}

/// `--spec-draft-hold-take-ins` where it is not given: for a qwen4exp target (#1373) and for Muse
/// Glimmer without a fixed depth (`muse`, #1377), but not for a drafter split over two GPUs with
/// peer access (`near_split`), where it was not measured (#1428).
pub(crate) fn default_hold_take_ins(qwen4exp: bool, muse: bool, near_split: bool) -> bool {
    qwen4exp || muse && !near_split
}

/// Batch size from which the depth policy times plain steps first and prices them by themselves
/// ([`crate::spec::depth::DepthModel::time_plain_from`]), if at all: the batches
/// `--spec-max-batch` would stop, for an ungated Muse Glimmer block drafter (`muse_ungated`) with
/// `--tp 2` on two GPUs without peer access (`far_pair`, #1428). Other targets' block drafters
/// (Flash-Next's DFlash 2) keep their policy.
pub(crate) fn plain_steps_from(
    muse_ungated: bool,
    far_pair: bool,
    max_batch: usize,
) -> Option<usize> {
    (muse_ungated && far_pair).then_some(max_batch)
}

/// `--spec-max-batch` where it is not given, if the model has a default of its own (#1377): a
/// Muse Glimmer target's DFlash drafter (`dflash`) drafting each round's users in one pass
/// (`one_pass`, `--spec-draft-one-pass`), not at a fixed depth, on one integrated GPU
/// (`single`). One draft pass for all users reads the 202K-row output head once a round, so
/// drafts still pay at 8 to 10 users on a GB10: 8 users 108.6 tok/s, 9 users 106.7 and 10 users
/// 111.3, against 94.7, 91.7 and 100.2 without drafting (gated at 8: 92.6 at 8 users, 89.9 at
/// 9); 12 and 16 users as gated at 8. Elsewhere `None` (8).
pub(crate) fn default_max_batch(
    arch: &str,
    dflash: bool,
    one_pass: bool,
    fixed: bool,
    single: bool,
) -> Option<usize> {
    (arch == crate::model::muse::ARCH && dflash && one_pass && !fixed && single)
        .then_some(MUSE_DFLASH_MAX_BATCH)
}

/// [`default_max_batch`] for Muse Glimmer's DFlash drafter.
pub(crate) const MUSE_DFLASH_MAX_BATCH: usize = 11;

/// `--spec-max-batch` where it is not given for a DeepSeek-V4.1-Flash target's DSpark drafter
/// (`dspark`, #1408): [`DS41_DSPARK_MAX_BATCH`], drafts only while one sequence decodes. A
/// verify step of 2+ sequences leaves the experts' matvec range (8 rows): on two GB10s under
/// tensor parallelism 4 users decoded 23.9 tok/s drafting and 55.6 without, 1 user 24.2
/// drafting and 22.5 without. `--spec-fixed` (and `--deterministic`) still draft at every
/// batch size, as the gate leaves fixed depths.
pub(crate) fn default_dspark_max_batch(arch: &str, dspark: bool) -> Option<usize> {
    (arch == crate::model::deepseek41::ARCH && dspark).then_some(DS41_DSPARK_MAX_BATCH)
}

/// [`default_dspark_max_batch`]'s gate.
pub(crate) const DS41_DSPARK_MAX_BATCH: usize = 2;

/// `--spec-max-batch` where it is not given for NemoChonk's MTP head (`mtp`, #1414):
/// [`NEMOCHONK_MTP_MAX_BATCH`], drafts only while one sequence decodes, at every batch size
/// (no `gate_until`, [`nemochonk_mtp_gated_everywhere`]). On 2 V100s (layer split, expert
/// cache) MTP's verify steps leave the matvec range of the 512-expert MoE: 4 users decoded
/// 72.1 tok/s drafting and 81.6 without, 16 users 47.3 and 75.9, 1 user 65-75 drafting and
/// 55-57 without. `--spec-fixed` (and `--deterministic`) still draft at every batch size.
pub(crate) fn default_nemochonk_mtp_max_batch(arch: &str, mtp: bool) -> Option<usize> {
    (arch == crate::model::nemochonk::ARCH && mtp).then_some(NEMOCHONK_MTP_MAX_BATCH)
}

/// [`default_nemochonk_mtp_max_batch`]'s gate.
pub(crate) const NEMOCHONK_MTP_MAX_BATCH: usize = 2;

/// Whether the `--spec-max-batch` gate stops an `arch` target's MTP drafts at every batch size
/// from it on by default, not only up to the matvec steps' 8 sequences
/// (`vram::mtp_gate_until_default`): NemoChonk's (#1414; 16 users lost 38% drafting past 8).
pub(crate) fn nemochonk_mtp_gated_everywhere(arch: &str) -> bool {
    arch == crate::model::nemochonk::ARCH
}

/// Whether a NemoChonk target's MTP head drafts its whole ceiling (`--spec-k`, the model's 2 by
/// default) every step below its gate ([`default_nemochonk_mtp_max_batch`]) rather than the
/// depth the cost model picks: not with `--spec-fixed`, which drafts it at every batch size.
/// 2 V100s, 1 user, the three bench chats at 384 tokens (#1414): 85 tok/s under the cost model
/// with `--spec-k 2`, 90 at a fixed 2, 72 at a fixed 3, 78.6 under the cost model up to 4.
pub(crate) fn nemochonk_mtp_fixed_below_gate(arch: &str, mtp: bool, fixed: bool) -> bool {
    arch == crate::model::nemochonk::ARCH && mtp && !fixed
}

/// The depth a DeepSeek-V4.1-Flash target's DSpark drafter (`dspark`, #1408) drafts at every
/// step below its gate ([`default_dspark_max_batch`]) where `--spec-k` is not given, if the
/// model has one: [`DS41_DSPARK_K`]. Not with a fixed depth (`--spec-fixed`,
/// `--deterministic`), which drafts it at every batch size anyway. Acceptance alone
/// (`--spec-p-floor`) drafted 2+ on only about half the steps (2.35 tokens a step against 2.55
/// at a fixed 3), while 3 drafts cost little more than 1 to verify: on two GB10s under tensor
/// parallelism 1 user decoded 24 tok/s that way and 30.5-31 at a fixed 3 (22.5 without
/// drafting). Elsewhere `None`: the depth follows acceptance.
pub(crate) fn default_dspark_fixed_k(arch: &str, dspark: bool, fixed: bool) -> Option<usize> {
    (arch == crate::model::deepseek41::ARCH && dspark && !fixed).then_some(DS41_DSPARK_K)
}

/// [`default_dspark_fixed_k`]'s depth.
pub(crate) const DS41_DSPARK_K: usize = 3;

/// `--spec-gated-depth` where it is not given, if the model has a default of its own (#1377):
/// where [`default_max_batch`] has one (a Muse Glimmer target's DFlash drafter in one pass, not
/// at a fixed depth, on one integrated GPU). Two drafts per sequence still pay at 12 and 16
/// users there: a dense 30B's verify step of three rows a sequence costs little more than one
/// row, and one pass drafts every user (one GB10, total tok/s at 12 / 16 users: depth 1
/// 141 / 168 and 134 / 165, depth 2 138 / 174 and 136 / 175 in two sessions; no drafting 118 /
/// 152). Elsewhere `None` (0: no drafts past the gate).
pub(crate) fn default_gated_depth(
    arch: &str,
    dflash: bool,
    one_pass: bool,
    fixed: bool,
    single: bool,
) -> Option<usize> {
    default_max_batch(arch, dflash, one_pass, fixed, single).map(|_| MUSE_DFLASH_GATED_DEPTH)
}

/// [`default_gated_depth`] for Muse Glimmer's DFlash drafter.
pub(crate) const MUSE_DFLASH_GATED_DEPTH: usize = 2;

/// Why `--spec-draft-vocab n` cannot apply, if it cannot: it is for the MTP heads of qwen4exp,
/// qwen35 and glm5-next and for DFlash drafters (`dflash`), and below the vocabulary's size.
pub(crate) fn draft_vocab_unused(
    n: usize,
    mtp: bool,
    dflash: bool,
    arch: &str,
    n_vocab: i64,
) -> Option<String> {
    if n == 0 {
        None
    } else if !dflash
        && (!mtp || !matches!(arch, "qwen4exp" | "qwen35" | "qwen35moe" | "glm5-next"))
    {
        Some(format!(
            "--spec-draft-vocab applies to the MTP heads of qwen4exp, qwen35 and glm5-next \
             (--spec mtp) and to DFlash drafters (--spec dflash) only, not {arch}: ignored"
        ))
    } else if n as i64 >= n_vocab {
        Some(format!(
            "--spec-draft-vocab {n} covers the whole {n_vocab}-token vocabulary: no effect"
        ))
    } else {
        None
    }
}

/// Whether a DFlash drafter of a hyper-connection target reads its layers as the mean of their
/// residual streams (`--spec-draft-taps`; `own`: what its checkpoint says).
fn stream_mean_taps(flag: crate::spec::DraftTaps, own: crate::spec::dflash::Taps) -> bool {
    use crate::spec::{DraftTaps, dflash::Taps};
    match flag {
        DraftTaps::Auto => own == Taps::StreamMean,
        DraftTaps::NextBlock => false,
        DraftTaps::StreamMean => true,
    }
}

/// A DFlash drafter's `--spec-draft-vocab-list` rows (with `--spec-draft-vocab`'s first
/// `first`; `None`: the two cover the whole vocabulary), or why the list cannot be read: the
/// drafter fails on that only if it borrows the target's head (#1394).
pub(crate) fn dflash_list_rows(
    list: &str,
    first: usize,
    n_vocab: usize,
) -> Result<Option<Vec<u32>>, String> {
    let ids = crate::spec::draft_vocab::load(list, n_vocab)
        .map_err(|e| format!("--spec-draft-vocab-list: {e}"))?;
    Ok(crate::spec::draft_vocab::rows(ids, first, n_vocab))
}

/// Why `--spec-draft-vocab-list` cannot apply, if it cannot: it is for the qwen4exp MTP head
/// (`mtp`) and for DFlash drafters that borrow the target's head (`dflash`, #1394), on one
/// machine (`splittable`: no `--tp-rank`, no model split over nodes, whose heads are cut or
/// run on another rank).
pub(crate) fn draft_vocab_list_unused(
    mtp: bool,
    dflash: bool,
    arch: &str,
    splittable: bool,
) -> Option<String> {
    if !dflash && (!mtp || arch != "qwen4exp") {
        Some(format!(
            "--spec-draft-vocab-list applies to the qwen4exp MTP head (--spec mtp) and to \
             DFlash drafters (--spec dflash) only, not {arch}{}: ignored",
            if mtp {
                ""
            } else {
                " without --spec mtp or dflash"
            }
        ))
    } else if !splittable {
        Some(
            "--spec-draft-vocab-list runs on one machine only (not over ranks or nodes): ignored"
                .into(),
        )
    } else {
        None
    }
}

/// Why `--spec-draft-lm-head q4` does not apply to the MTP head of `arch`, if it does not: only
/// the qwen4exp, qwen35 and glm5-next heads draft with the copy.
pub(crate) fn mtp_lm_head_unused(h: crate::spec::DraftLmHead, arch: &str) -> Option<String> {
    (h == crate::spec::DraftLmHead::Q4
        && !matches!(arch, "qwen4exp" | "qwen35" | "qwen35moe" | "glm5-next"))
    .then(|| {
        format!(
            "--spec-draft-lm-head applies to the MTP heads of qwen4exp, qwen35 and glm5-next \
             only, not {arch}: ignored"
        )
    })
}

/// Whether the model's own MTP head drafts: `--spec mtp` without a draft model or token drafter.
/// Decided before `--spec-k` gets its default, so `k` 0 means "not given" here (every default
/// is above 0), not "no drafting".
pub fn drafts_with_mtp_head(spec: &SpecConfig) -> bool {
    spec.kind == crate::spec::SpecKind::Mtp
        && spec.model_drafter.is_none()
        && spec.token_drafter.is_none()
}

/// The MTP head `--spec-draft` names for `--spec mtp`: a head GGUF of its own, a Basalt pack's
/// MTP layer (#1394), or a safetensors checkpoint's `mtp.*` head (a whole checkpoint or a
/// head-only one). These heads share the target's embeddings and output head, so one head can
/// draft for another file of the same model: Qwen4-35B-A3B's 2026-12-07 MTP update for a GGUF
/// made before it, whose first head loses its chain past the third draft.
///
/// For a `target` that [`takes_named_head`] the head is checked first ([`named_head_problem`]).
pub(crate) fn open_mtp_draft(
    path: &std::path::Path,
    cfg: &LmConfig,
    target: &crate::model::core::Hparams,
) -> Result<GgufFile, LoadError> {
    let head = if path.is_dir() {
        let hf = crate::hf::OpenOptions {
            fp8: cfg.hf_fp8,
            mtp_sparse_head: cfg.mtp_sparse_head,
            ..Default::default()
        };
        crate::hf::open_mtp(path, &hf)?
    } else if crate::basalt::is_pack(path) {
        crate::basalt::open_mtp(path, cfg.mtp_sparse_head)?
    } else {
        GgufFile::open(path)?
    };
    if takes_named_head(target.arch.name())
        && let Some(why) = named_head_problem(
            head.tensors().iter().map(|t| t.name.as_str()),
            target.n_layer,
        )
    {
        return Err(LoadError::Device(format!(
            "--spec-draft {}: {why}",
            path.display()
        )));
    }
    Ok(head)
}

/// Whether a `--spec-draft` head replaces the MTP layer a model of `arch` has of its own, which
/// then stays unread. A model of another architecture with its own layer drafts with that and
/// warns that the file is ignored.
pub(crate) fn takes_named_head(arch: &str) -> bool {
    matches!(arch, "qwen4exp" | "glm5-next")
}

/// The tensors a head named by `--spec-draft` may carry besides its MTP block
/// (`blk.{n_layer}`): the shared ones a head file may bring along.
pub(crate) const NAMED_HEAD_SHARED: &[&str] =
    &["token_embd.weight", "output.weight", "output_norm.weight"];

/// Why a `--spec-draft` head with tensors `names` cannot replace the model's own
/// (#1394), if it cannot: only its one MTP block and [`NAMED_HEAD_SHARED`] tensors, the forms
/// Basalt packs, safetensors `mtp.*` heads (whole or head-only) and head GGUFs take. A lower
/// or later block's tensor would load on the head's stage and rank while placement and the
/// host tier plan it elsewhere (or not at all), so the load refuses it, naming the tensor.
pub(crate) fn named_head_problem<'a>(
    names: impl IntoIterator<Item = &'a str>,
    n_layer: usize,
) -> Option<String> {
    let mut any = false;
    for n in names {
        let block = n
            .strip_prefix("blk.")
            .and_then(|r| r.split('.').next())
            .and_then(|l| l.parse::<usize>().ok());
        match block {
            Some(l) if l == n_layer => any = true,
            None if NAMED_HEAD_SHARED.contains(&n) => {}
            _ => {
                return Some(format!(
                    "`{n}` is not part of an MTP head for this model (block {n_layer}, plus {})",
                    NAMED_HEAD_SHARED.join(", ")
                ));
            }
        }
    }
    (!any).then(|| format!("no MTP block (blk.{n_layer}.*) in the file"))
}

/// The safetensors checkpoint options of a load. Over two nodes with the MTP head drafting
/// (#560), GLM-5.3-Flash's BF16 MTP experts load as NVFP4 (~10 GiB less on rank 1, so the split
/// MTP off takes fits with the head): only the drafter reads them, and greedy verify keeps the
/// target's tokens. Under tensor parallelism over machines too: each rank then holds its rows of
/// the NVFP4 experts (~3.4 GiB less per rank on two Sparks than its rows in BF16).
/// `LEGION_DEBUG_NODE_MTP_BF16=1` keeps them BF16, for A/B.
/// The chat template a model renders with: `--chat-template-file` (`file`) before the
/// checkpoint's own `tokenizer.chat_template`.
fn template_source(
    gguf: &GgufFile,
    file: Option<&std::path::Path>,
) -> Result<Option<String>, LoadError> {
    match file {
        Some(path) => std::fs::read_to_string(path).map(Some).map_err(|e| {
            LoadError::Device(format!("--chat-template-file {}: {e}", path.display()))
        }),
        None => Ok(gguf.get_str("tokenizer.chat_template")),
    }
}

/// `src` compiled with the model's BOS and EOS texts, and the tokens only it may write.
fn compile_template(src: &str, tokenizer: &Tokenizer) -> Result<ChatTemplate, LoadError> {
    let text = |id: Option<u32>| {
        id.and_then(|i| tokenizer.token_text(i))
            .unwrap_or_default()
            .to_string()
    };
    Ok(
        ChatTemplate::new(src, &text(tokenizer.bos_id()), &text(tokenizer.eos_id()))?
            .with_markup(Markup::new(tokenizer.markup(src))),
    )
}

/// The template's probe ([`crate::chat_template::caps`]), the effort switch it gives and what
/// `/v1/models` says about the model's reasoning.
fn probe_template(
    template: Option<&ChatTemplate>,
    chat_format: &ChatFormat,
) -> (
    Option<crate::chat_template::caps::Caps>,
    think_budget::Switch,
    crate::engine::model_meta::Reasoning,
) {
    let caps = template.map(crate::chat_template::caps::probe);
    let switch = think_budget::Switch::of(caps.as_ref());
    let reasoning =
        think_budget::reasoning(&switch, caps.as_ref(), chat_format.think_marks().is_some());
    (caps, switch, reasoning)
}

/// What `legion template-caps` prints for a checkpoint.
pub struct TemplateReport {
    /// The template the server renders with.
    pub source: Option<String>,
    pub caps: Option<crate::chat_template::caps::Caps>,
    pub reasoning: crate::engine::model_meta::Reasoning,
}

/// A checkpoint's chat template capabilities and reasoning, as the server would publish them
/// (`legion template-caps`): the checkpoint's headers only (no tensor data), no GPU. `file` is a
/// `--chat-template-file`.
pub fn template_report(
    model: &std::path::Path,
    file: Option<&std::path::Path>,
) -> Result<TemplateReport, LoadError> {
    let gguf = GgufFile::open(model)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let chat_format = ChatFormat::detect(&tokenizer).for_arch(gguf.architecture().as_deref());
    let source = template_source(&gguf, file)?;
    let template = source
        .as_deref()
        .map(|src| compile_template(src, &tokenizer))
        .transpose()?;
    let (caps, _, reasoning) = probe_template(template.as_ref(), &chat_format);
    Ok(TemplateReport {
        source,
        caps,
        reasoning,
    })
}

fn hf_options(cfg: &LmConfig) -> crate::hf::OpenOptions {
    let bf16 = std::env::var_os("LEGION_DEBUG_NODE_MTP_BF16").is_some_and(|v| v == "1");
    let split = cfg.node.is_some() || cfg.tp_net.is_some();
    crate::hf::OpenOptions {
        fp8: cfg.hf_fp8,
        mtp_nvfp4: split && drafts_with_mtp_head(&cfg.spec) && !bf16,
        dense_fp8: cfg.dense_fp8,
        head_fp8: cfg.head_fp8,
        hc_fp8: cfg.hc_fp8,
        dense_nvfp4: cfg.dense_nvfp4,
        dense_int8: cfg.dense_int8,
        mtp_sparse_head: cfg.mtp_sparse_head,
        glm_hc_f32: cfg.glm_hc_f32,
    }
}

/// The first of `--dense-fp8`, `--head-fp8` and `--hc-fp8` in `cfg`, for an error's text.
fn fp8_copy_flag(cfg: &LmConfig) -> Option<&'static str> {
    [
        (cfg.dense_fp8, "--dense-fp8"),
        (cfg.head_fp8, "--head-fp8"),
        (cfg.hc_fp8, "--hc-fp8"),
    ]
    .into_iter()
    .find_map(|(on, flag)| on.then_some(flag))
}

/// `--dense-fp8` runs on one device per layer, or under tensor parallelism over machines
/// (`--tp-rank`, #1183), where each rank copies its share of the weights with the whole rows'
/// scales ([`crate::tp_net::shard::qwen4::copy_piece`]), or `--tp-per-gpu` (the same shares in
/// one process, #1467), whose check says for which models. Not on `--tp`'s meta device: it
/// splits weights by its own rules, which would cut the copies' rows from their per-row scales.
/// The same for `--head-fp8` and `--hc-fp8`, given with it or by themselves.
fn check_dense_fp8(cfg: &LmConfig) -> Result<(), String> {
    if let Some(flag) = fp8_copy_flag(cfg)
        && cfg.tp > 1
    {
        return Err(format!(
            "{flag} does not run under tensor parallelism over one machine's GPUs yet \
             (--tp; over machines, --tp-rank, it does)"
        ));
    }
    // `--dense-int8`: the ranks' shares are cut with the FP8 copies' row scales.
    if cfg.dense_int8 && (cfg.node.is_some() || cfg.tp_net.is_some()) {
        return Err("--dense-int8 runs on one machine without tensor parallelism only".into());
    }
    // `--head-fp8`: a model split over machines checks only the dense copies' mode between
    // ranks. Under tensor parallelism over machines every rank holds the head, and so its copy,
    // whole, and reads its share of the rows (`--tp-head-split`, #1418).
    if cfg.head_fp8 && cfg.node.is_some() {
        return Err("--head-fp8 does not run with a model split over machines".into());
    }
    // `--hc-fp8`: under tensor parallelism over machines every rank holds the mixers, and so
    // their copies, whole (#1418; the ranks check that they agree). A model split over machines
    // compares no such setting between its ranks.
    if cfg.hc_fp8 && cfg.node.is_some() {
        return Err("--hc-fp8 does not run with a model split over machines".into());
    }
    Ok(())
}

/// Whether the depth policy may draft for a group of decoding sequences that leaves the
/// pipeline while another is in flight (`piped_remote`: on rank 0 of a model over two nodes,
/// #560). It may not: the two ranks' pieces of a round take about as long as each other, so a
/// verify step's extra rows cost about what they return in tokens, and the draft round adds
/// to the round after both (GLM-5.3-Flash NVFP4 on two Sparks at 4 users: 15.3 tok/s drafting
/// against 18.5 without). `LEGION_DEBUG_NODE_GROUP_DRAFTS=1` lets the policy choose (the old
/// behaviour, for A/B). Whole steps (fewer sequences than groups form at) draft as before.
fn groups_drafts(piped_remote: bool) -> bool {
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !piped_remote
        || *OLD.get_or_init(|| {
            std::env::var_os("LEGION_DEBUG_NODE_GROUP_DRAFTS").is_some_and(|v| v == "1")
        })
}

/// Why `--glm-parallel-decode` cannot draft as `spec` asks (none when it can): no drafting, or
/// GLM's own MTP head (on the last GPU, #669). Other drafters are not wired to the parallel
/// steps.
pub(crate) fn glm_par_spec_refusal(spec: &SpecConfig) -> Option<&'static str> {
    (spec.kind != crate::spec::SpecKind::None && !drafts_with_mtp_head(spec)).then_some(
        "--glm-parallel-decode drafts with the model's MTP head only (--spec mtp) or not at all",
    )
}

/// The most logits rows a parallel step of `max_seqs` decoding sequences outputs: a row per
/// sequence (and prompt slot), times `verify_k + 1` with the MTP head verifying up to
/// `verify_k` drafts; never more than a step's tokens.
pub(crate) fn glm_par_out_rows(
    max_seqs: usize,
    prefill_slots: usize,
    verify_k: Option<usize>,
) -> usize {
    ((max_seqs.max(1) + prefill_slots.max(1)) * (verify_k.unwrap_or(0) + 1))
        .min(crate::model::glm5next::par::MAX_TOKENS)
}

/// The tensors of a GGUF's own MTP layer (`blk.{n_layer}.*`) that a load leaves unread because
/// nothing drafts with them (`mtp` false): GLM-5.3-Flash (`glm5-next`), whose layer's routed
/// experts would otherwise take a share of the last GPU's expert cache, and its dense weights
/// VRAM there (#632), and GLM-5 (`glm-dsa`, whose MTP head Legion does not run yet). Other
/// architectures load theirs as before.
pub(crate) fn unused_mtp_tensors<'a>(
    names: impl IntoIterator<Item = &'a str>,
    arch: &str,
    n_layer: usize,
    mtp: bool,
) -> Vec<String> {
    if mtp || !matches!(arch, "glm5-next" | crate::model::glm_dsa::ARCH) {
        return Vec::new();
    }
    names
        .into_iter()
        .filter(|n| {
            n.strip_prefix("blk.")
                .and_then(|r| r.split('.').next())
                .and_then(|l| l.parse::<usize>().ok())
                .is_some_and(|l| l >= n_layer)
        })
        .map(str::to_owned)
        .collect()
}

/// The tensors of a model's own MTP layer (`blk.{n_layer}.*`, [`takes_named_head`]) that a load
/// leaves unread because `--spec-draft` names the head that drafts (`replaced`, #1394): without this
/// the model's own head would load and the named one would be ignored.
pub(crate) fn replaced_mtp_tensors<'a>(
    names: impl IntoIterator<Item = &'a str>,
    arch: &str,
    n_layer: usize,
    replaced: bool,
) -> Vec<String> {
    if !replaced || !takes_named_head(arch) {
        return Vec::new();
    }
    names
        .into_iter()
        .filter(|n| {
            n.strip_prefix("blk.")
                .and_then(|r| r.split('.').next())
                .and_then(|l| l.parse::<usize>().ok())
                .is_some_and(|l| l >= n_layer)
        })
        .map(str::to_owned)
        .collect()
}

/// `tensors` without the model's own MTP layer when a `--spec-draft` head replaces it
/// (`replaced`, as the load skips it, [`replaced_mtp_tensors`]).
pub(crate) fn without_replaced_head(
    tensors: Vec<crate::gguf::TensorInfo>,
    arch: &str,
    n_layer: usize,
    replaced: bool,
) -> Vec<crate::gguf::TensorInfo> {
    let skipped = replaced_mtp_tensors(
        tensors.iter().map(|t| t.name.as_str()),
        arch,
        n_layer,
        replaced,
    );
    tensors
        .into_iter()
        .filter(|t| !skipped.contains(&t.name))
        .collect()
}

/// The tensors of the head `--spec-draft` names, as [`Model::load_mtp`] loads them (without the
/// copies of `target`'s own it leaves out, [`head_skips`]; this rank's share under tensor
/// parallelism over machines, [`tp_node::mtp_share`]), when `--spec mtp` drafts with it on a
/// model that [`takes_named_head`] (#1394). A head that does not fit `hp` is an
/// error here, before the model loads. Only for the machine that loads the head: the caller
/// keeps rank 0 of a node split, whose head runs on rank 1, from reading the file.
///
/// [`Model::load_mtp`]: crate::model::core::Model::load_mtp
/// [`head_skips`]: crate::model::core::mtp::head_skips
pub(crate) fn named_mtp_head(
    cfg: &LmConfig,
    target: &GgufFile,
    hp: &crate::model::core::Hparams,
) -> Result<Option<Vec<crate::gguf::TensorInfo>>, LoadError> {
    Ok(match &cfg.spec.draft {
        Some(path) if drafts_with_mtp_head(&cfg.spec) && takes_named_head(hp.arch.name()) => {
            let head = tp_node::mtp_share(cfg, open_mtp_draft(path, cfg, hp)?, hp)?;
            let arch = hp
                .arch
                .mtp_head(hp, &head)
                .map_err(|e| LoadError::Device(format!("--spec-draft {}: {e}", path.display())))?;
            let skip =
                crate::model::core::mtp::head_skips(&arch, |name| target.tensor(name).is_some());
            let mut tensors = head.tensors();
            tensors.retain(|t| !skip.contains(&t.name));
            Some(tensors)
        }
        _ => None,
    })
}

/// Whether `--glm-parallel-mtp` is in effect: not with a head named by `--spec-draft`, as the
/// shards are cut from the model's own MTP layer, which that head replaces.
fn splits_mtp_head(cfg: &LmConfig) -> bool {
    let named = drafts_with_mtp_head(&cfg.spec) && cfg.spec.draft.is_some();
    cfg.glm_parallel_mtp && !named
}

/// Whether prefix caching's saved states go to pinned host memory (#441): with the expert cache
/// (`cache`, which takes the VRAM they would) on discrete GPUs, for a model with recurrent state
/// and saved slots, without tensor parallelism, unless `--prefix-states-vram` (`vram`).
pub(crate) fn saved_states_host(
    cache: bool,
    discrete: bool,
    saved_slots: usize,
    slot_state: bool,
    tp: usize,
    vram: Option<bool>,
) -> bool {
    cache && discrete && saved_slots > 0 && slot_state && tp <= 1 && vram != Some(true)
}

/// The saved states for `max_seqs` chats that all stay in the KV cache (#1528), `given` at least:
/// a chat leaves two a turn (its prompt's end, its reply's), and with room for two each the
/// chats in between took the oldest one's: it was read again, 17 s for 112K tokens, although
/// its KV was there. At most 32 (62 MiB each with Qwen4-35B).
pub(crate) fn chat_states(given: usize, max_seqs: usize) -> usize {
    given.max((4 * max_seqs).min(32))
}

/// The states an automatic count ([`chat_states`]) has memory for, and what `make` made of them:
/// `most`, or where that fails half as many, and so on down to `least` ([`LEAST_STATES`]). The
/// error of `least` if there is none for it either.
fn states_that_fit<T, E: std::fmt::Display>(
    most: usize,
    least: usize,
    mut make: impl FnMut(usize) -> Result<T, E>,
) -> Result<(usize, T), E> {
    let mut n = most;
    loop {
        match make(n) {
            Ok(made) => return Ok((n, made)),
            Err(e) if n <= least => return Err(e),
            Err(e) => {
                let fewer = (n / 2).max(least);
                tracing::warn!("no memory for {n} saved prefix-cache states ({e}): {fewer} then");
                n = fewer;
            }
        }
    }
}

/// The saved states of an automatic count that a load needs memory for: as many as it took
/// whatever `--max-seqs` is.
const LEAST_STATES: usize = 8;

/// Whether prefix caching's saved states go to pinned host memory to make room for a context
/// (#1263): `eligible` (discrete GPUs, a model with recurrent state, no tensor parallelism, no
/// prompt-step state captures, not already on the host), some `saved_slots`, not kept in VRAM
/// by `--prefix-states-vram` (`vram`), a KV pool that fits `fit` blocks with them in VRAM, fewer than the `need` blocks
/// of a context, and `without()` (the fit with them on the host) at least `need`. `without` is
/// called only when the rest holds.
pub(crate) fn saved_states_make_room(
    eligible: bool,
    saved_slots: usize,
    vram: Option<bool>,
    fit: Option<usize>,
    without: impl FnOnce() -> Option<usize>,
    need: usize,
) -> bool {
    eligible
        && saved_slots > 0
        && vram != Some(true)
        && fit.is_some_and(|f| f < need)
        && without().is_some_and(|f| f >= need)
}

/// A prompt of at least this many tokens that reuses nothing, and an eviction of as many cached
/// tokens, is logged with its reason: a few seconds of reading.
const LONG_MISS: usize = 4096;

/// Recurrent-state slots for sequences being prefilled, above the decode slots: at most this
/// many prompts prefill at once ([`LmConfig::prefill_slots`]'s default).
pub const PREFILL_SLOTS: usize = 4;

/// [`LmConfig::stream_thread_seqs`]'s default.
pub const STREAM_THREAD_SEQS: usize = 8;

/// Device memory left free for compute buffers when the KV pool is sized automatically, per
/// GPU stage (`--compute-headroom`'s default, [`LmConfig::compute_headroom`]). A round figure
/// from the first automatic pool (Qwen3.5 4B on a 24 GB card), not a measurement.
pub const COMPUTE_HEADROOM: usize = 2 << 30;

/// On a GPU that shares the host's memory (GB10), also left free when the KV pool is sized:
/// the OS and the engine's host side keep this much (`--uma-free-gib`'s default) ...
pub const UMA_HEADROOM: usize = 16 << 30;

/// ... and what comes after the pool: the compute buffers (decode, verify and MTP graphs, ggml's
/// pools) take a fixed part and big prompt steps more per 1024 tokens of `--max-batch-tokens`.
/// Measured on the GB10 with Qwen3.8-Flash-Next (262K-token pool, MTP): after the pool, free
/// memory fell another 9.7 GiB with 4096-token steps and 15.7 GiB with 8192 (an 8K prompt at
/// 64K depth), i.e. ~3.7 GiB + 1.5 GiB per 1K. With these figures 16 GiB stay free. Measured
/// at 64K depth on Qwen3.8-Flash-Next only: other architectures need re-measuring.
const UMA_STEP_FIXED: usize = 2 << 30;
/// The 1.5 GiB per 1K, split (#1183): each of the [`PROMPT_GRAPHS`] kept prompt graphs holds a
/// compute buffer as big as its step (the load measured 1,789 MiB at 4,096 tokens and 78K
/// depth, 2,284 MiB at 258K: ~434 MiB per 1K at 64K depth), and the rest grows once whatever
/// the kept graphs (ggml's pools, the MTP head's prompt passes): ~234 MiB per 1K.
const UMA_STEP_GRAPH_PER_1K: usize = 434 << 20;
const UMA_STEP_ONCE_PER_1K: usize = 234 << 20;
const UMA_STEP_BYTES_PER_1K: usize = PROMPT_GRAPHS * UMA_STEP_GRAPH_PER_1K + UMA_STEP_ONCE_PER_1K;
/// What a kept prompt graph's buffer grows per 1K step tokens past [`LEAN_STEP_TOKENS`] when
/// the model scores its context in chunks of at most that many tokens
/// ([`crate::model::core::arch::Arch::chunks_step_scores`], #1183): the four measured
/// Qwen3.8-Flash-Next buffers (1,789 MiB at 4,096 tokens and 78K depth; 2,284, 4,550 and
/// 6,817 MiB at 4,096, 8,192 and 12,288 tokens at the end of a 262K context) fit 0.385 MiB
/// per token plus 0.703 bytes per token per position of context within 0.4%, and chunked
/// steps keep the second part at a 4,096-token step's: ~394 MiB per 1K (434 at 64K depth
/// with it).
const UMA_STEP_CHUNKED_PER_1K: usize = 394 << 20;

/// Steps of more than this many tokens (`--max-batch-tokens`) on a GPU sharing the host's
/// memory keep fewer prompt graphs when [`PROMPT_GRAPHS`] do not fit beside the KV pool
/// ([`lean_prompt_graphs`]): the GB10's default step, whose memory stays as it was.
pub const LEAN_STEP_TOKENS: usize = MAX_BATCH_TOKENS_INTEGRATED;

/// Lets `pool` hand out the blocks the lend `l` has mapped, and no lent ones.
fn hand_out_mapped(pool: &mut BlockPool, l: &kv_vmm::KvLend) {
    match l.tiered {
        true => pool.set_fast(l.mapped as u32),
        false => pool.set_slow_limit(l.mapped as u32),
    }
}

/// The blocks a move of cached chats out of VRAM takes at least ([`Worker::kv_to_host`]): 2,048
/// tokens, about what a short chat's turn fills.
const KV_MOVE_LEAST: usize = 2048 / KV_BLOCK;

/// The blocks mapped of a lent tail past what a prompt takes, for its reply: a longer one's next
/// blocks are in system memory first ([`Worker::grow`]).
const KV_REPLY_AHEAD: usize = preempt::OPEN_ENDED_RESERVE as usize / KV_BLOCK;

/// The fewest KV blocks a host tier without memory must find it for before it grows again: 16,384
/// tokens, what it pins at a time.
const KV_REOPEN_LEAST: usize = 16_384 / KV_BLOCK;

/// On such a GPU the automatic pool also holds at most this many tokens (or `--ctx-size`, if
/// more): the default `max_seqs x ctx_size` would take all of the memory (#301).
pub(crate) const UMA_KV_TOKENS: usize = 262_144;

/// The automatic KV pool's size before the memory check without a part in system memory
/// ([`kv_split`]), in blocks: one context per
/// sequence, at most the larger of a context and [`CACHE_KV_TOKENS`] with the expert cache
/// (`cache`), or of a context and [`UMA_KV_TOKENS`] on a GPU sharing the host's memory.
pub(crate) fn auto_kv_want(max_seqs: usize, ctx_blocks: usize, cache: bool, shared: bool) -> usize {
    let mut want = max_seqs.saturating_mul(ctx_blocks);
    if cache {
        want = want.min(ctx_blocks.max(CACHE_KV_TOKENS.div_ceil(KV_BLOCK)));
    }
    if shared {
        want = want.min(ctx_blocks.max(UMA_KV_TOKENS.div_ceil(KV_BLOCK)));
    }
    want
}

/// A given KV pool (`--kv-cache-tokens`, `blocks`) against what fits next to the reserve
/// (`fit`; `None`: no GPU). On a GPU sharing the host's memory a pool past the reserve is an
/// error: the memory it takes is the OS's (#301). On discrete GPUs with `--keep-vram-free`
/// (`reserve`, bytes; #1399) too: the reserve wins over the given pool. Elsewhere it is the
/// user's call (a discrete GPU fails its allocation instead).
pub(crate) fn kv_explicit(
    blocks: usize,
    fit: Option<usize>,
    shared: bool,
    reserve: usize,
) -> Result<usize, String> {
    match fit {
        Some(f) if shared && blocks > f => Err(format!(
            "--kv-cache-tokens {} does not fit next to the memory this GPU (it shares the host's \
             memory) keeps free for the OS and the prompt steps: room for {} tokens",
            blocks * KV_BLOCK,
            f * KV_BLOCK
        )),
        Some(f) if reserve > 0 && blocks > f => Err(format!(
            "--kv-cache-tokens {} does not fit beside --keep-vram-free ({} MiB) and the compute \
             headroom: room for {} tokens. Lower --kv-cache-tokens or --keep-vram-free",
            blocks * KV_BLOCK,
            reserve >> 20,
            f * KV_BLOCK
        )),
        _ => Ok(blocks),
    }
}

/// The KV pool's blocks given that `fit` blocks fit: at least a context (`ctx_blocks`). A
/// given size (`explicit`) below that is an error. An automatic one is raised to a context,
/// except on a GPU sharing the host's memory (`shared`): there a context that does not fit
/// next to the reserve is an error, since the memory it takes is the OS's (#301).
pub(crate) fn kv_floor(
    fit: usize,
    ctx_blocks: usize,
    explicit: bool,
    shared: bool,
    native: bool,
    types: crate::model::core::kv_type::KvTypes,
) -> Result<usize, LoadError> {
    if fit >= ctx_blocks {
        return Ok(fit);
    }
    let tokens = |b: usize| b * KV_BLOCK;
    if explicit {
        return Err(LoadError::Device(format!(
            "--kv-cache-tokens must hold at least --ctx-size ({}) tokens",
            tokens(ctx_blocks)
        )));
    }
    if shared {
        return Err(LoadError::Device(format!(
            "a {}-token context does not fit next to the memory this GPU (it shares the host's \
             memory) keeps free for the OS and the prompt steps: room for {} tokens. Lower \
             --ctx-size, --max-batch-tokens or --uma-free-gib",
            tokens(ctx_blocks),
            tokens(fit)
        )));
    }
    if native {
        return Err(LoadError::NoRoom(no_room_for_native(
            tokens(ctx_blocks),
            tokens(fit),
            types,
        )));
    }
    Ok(ctx_blocks)
}

/// The error when the KV cache cannot hold the model's native context of `native` tokens
/// (the default without --ctx-size): what fits, and the options.
pub(crate) fn no_room_for_native(
    native: usize,
    fits: usize,
    types: crate::model::core::kv_type::KvTypes,
) -> String {
    format!(
        "the model's native context of {native} tokens does not fit: the KV cache has room for \
         {fits} tokens. Options: --ctx-size {fits} (or less); {}more GPUs (--tp); a \
         host-memory KV tier (--kv-host-tokens; automatic on a discrete GPU whose driver maps \
         host NUMA memory)",
        quantized_option(types)
    )
}

/// The quantized-cache option of a context error, unless the cache is quantized already.
fn quantized_option(types: crate::model::core::kv_type::KvTypes) -> &'static str {
    if types.is_f16() {
        "a quantized cache (--cache-type-k q8_0 --cache-type-v q8_0, about half the bytes per \
         token); "
    } else {
        ""
    }
}

/// Device memory the automatic KV pool leaves free on a device of `kind`, with steps of up to
/// `max_batch_tokens`, and on a GPU sharing the host's memory `uma_free` for the OS
/// (`--uma-free-gib`, [`UMA_HEADROOM`] by default). Without the unified-memory reserve the
/// pool took 32.7 GiB on the GB10 (Qwen3.8-Flash-Next, 262K context, 16 sequences) and the
/// box hung (#301). `fixed`: `--compute-headroom` ([`COMPUTE_HEADROOM`] by default), all of
/// it on a discrete GPU, the fixed part beside the rest on one sharing the host's memory.
pub(crate) fn kv_headroom(
    fixed: usize,
    kind: crate::ggml::DeviceKind,
    max_batch_tokens: usize,
    uma_free: usize,
) -> usize {
    kv_headroom_kept(fixed, kind, max_batch_tokens, uma_free, PROMPT_GRAPHS)
}

/// `--keep-vram-free` (`reserve`) on a device of `kind`: all of it on a discrete GPU, nothing
/// elsewhere (a GPU sharing the host's memory leaves `--uma-free-gib` for other programs).
pub(crate) fn reserve_on(kind: crate::ggml::DeviceKind, reserve: usize) -> usize {
    if kind == crate::ggml::DeviceKind::Gpu {
        reserve
    } else {
        0
    }
}

/// Whether the KV fit's `fit` blocks (beside `--keep-vram-free`, `reserve`) fall short of the
/// `need`ed context, which the context floor ([`kv_floor`]) would then take out of the reserve:
/// with a reserve the load refuses instead. Without one the floor stays as it was.
pub(crate) fn reserve_spent(reserve: usize, fit: usize, need: usize) -> bool {
    reserve > 0 && fit < need
}

/// The largest context (tokens) that fits when [`reserve_spent`] refuses a load: the `fit`
/// blocks in VRAM plus the host tier's `host_blocks`, less the draft's `spec_k` tokens. Without
/// a host tier, the VRAM-only estimate.
pub(crate) fn reserve_most_ctx(fit: usize, host_blocks: usize, spec_k: usize) -> usize {
    (fit.saturating_add(host_blocks) * KV_BLOCK).saturating_sub(spec_k)
}

/// A lend's micro-chunk cap (#1216) from the longest that fits (`cap`, whole KV blocks) of the
/// full `micro`: 0 (no cap) when the full one fits, or when not even [`MIN_LENT_MICRO`] does
/// (the step then spills as before). With `--keep-vram-free` on the stage that falls short
/// (`reserve_short`, #1399), [`MIN_LENT_MICRO`] instead: the smallest step, never the full
/// one, beside the reserve.
pub(crate) fn lent_micro_cap(micro: usize, cap: usize, reserve_short: bool) -> usize {
    if cap >= micro {
        0
    } else if cap >= MIN_LENT_MICRO {
        cap
    } else if reserve_short && MIN_LENT_MICRO < micro {
        MIN_LENT_MICRO
    } else {
        0
    }
}

/// What a lend's step buffers may take on a device of `kind` with `free` bytes free now: less
/// `keep` (scratch and margin) and `--keep-vram-free` (`reserve`, on discrete GPUs only, #1399),
/// which is not the lend's to take.
pub(crate) fn lend_free(
    free: usize,
    keep: usize,
    kind: crate::ggml::DeviceKind,
    reserve: usize,
) -> usize {
    free.saturating_sub(keep.saturating_add(reserve_on(kind, reserve)))
}

/// Whether `--compute-headroom auto` measures this load's headroom ([`fit_auto_headroom`]):
/// one process on discrete GPUs only (`discrete`), the KV pool sized automatically in VRAM
/// (no `--kv-cache-tokens`, no host tier given, no managed memory), no expert cache (`cache`:
/// the cache measures its own steps and takes what they leave) and no tensor parallelism
/// (whose fit measures its steps already). Elsewhere the fixed headroom stays.
pub(crate) fn auto_headroom_fit(cfg: &LmConfig, cache: bool, discrete: bool) -> bool {
    cfg.compute_headroom_auto && auto_headroom_applies(cfg, cache, discrete)
}

/// [`auto_headroom_fit`] whether or not `auto` was asked for: where it would be measured.
pub(crate) fn auto_headroom_applies(cfg: &LmConfig, cache: bool, discrete: bool) -> bool {
    discrete
        && !cache
        && cfg.tp <= 1
        && cfg.tp_pair.is_none()
        && cfg.tp_net.is_none()
        && cfg.node.is_none()
        && cfg.kv_cache_tokens.is_none()
        && cfg.kv_host_tokens.unwrap_or(0) == 0
        && cfg.kv_memory == KvMemory::Device
}

/// What `--compute-headroom auto` keeps free on a stage for its compute buffers: the kept
/// graphs of the biggest steps it runs (two prompt steps of `--max-batch-tokens` at the end of
/// the context, a full verify batch and a full decode batch, as the expert cache counts them),
/// the MTP head's full-batch passes (`mtp`), the vision tower's scratch (`vision`, on the
/// first GPU), and [`AUTO_MARGIN`] for what grows outside the measured buffers.
pub(crate) fn auto_headroom_bytes(
    prompt: usize,
    decode: usize,
    verify: usize,
    mtp: usize,
    vision: usize,
) -> usize {
    prompt
        .saturating_mul(2)
        .saturating_add(decode)
        .saturating_add(verify)
        .saturating_add(mtp)
        .saturating_add(vision)
        .saturating_add(AUTO_MARGIN)
}

/// `--compute-headroom auto`'s margin over the measured buffers, for what grows outside them
/// (ggml's CUDA pool, cuBLAS's workspace). Measured on a GTX 1660 Ti (Fara1.5-4B Q4_K_M, q8_0
/// K / q4_0 V cache, 16K context): a 15.8K-token prompt took 1,788 MiB past the loaded server,
/// 183 MiB more than the measured buffers and a 256 MiB margin; on an RTX 4090 (Q8_0, F16
/// cache, 131K context) a 127K-token prompt took ~240 MiB of a measured 986.
pub(crate) const AUTO_MARGIN: usize = 512 << 20;

/// The KV blocks `--compute-headroom auto` sizes the pool to: on each stage what its `free`
/// bytes (with a one-block pool) hold of blocks of `per` bytes beside its measured `need` and
/// `reserve` (`--keep-vram-free`), the tightest stage's, at most `want`. `None` when that is
/// less than `ctx_blocks` (one context).
pub(crate) fn auto_headroom_blocks(
    stages: &[(usize, usize, usize)],
    reserve: usize,
    want: usize,
    ctx_blocks: usize,
) -> Option<usize> {
    let fit = stages
        .iter()
        .map(|&(free, need, per)| free.saturating_sub(need.saturating_add(reserve)) / per.max(1))
        .min()
        .unwrap_or(0);
    (fit >= ctx_blocks).then(|| fit.min(want.max(ctx_blocks)))
}

/// The largest multiple of `step` below `hi` for which `fits` holds, assuming it holds for
/// every smaller one (the step buffers and the KV cache both grow with the context); 0 when
/// none does. About log2(hi / step) calls.
pub(crate) fn largest_fitting<E>(
    hi: usize,
    step: usize,
    mut fits: impl FnMut(usize) -> Result<bool, E>,
) -> Result<usize, E> {
    let step = step.max(1);
    let (mut lo, mut hi) = (0usize, hi.div_ceil(step));
    // `lo` fits (0: nothing yet), `hi` does not.
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid * step)? {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(lo * step)
}

/// `--compute-headroom auto`'s error for an `asked` context that does not fit: the largest that
/// does (`most`) and what the asked one's steps need (`need`, the largest stage's).
pub(crate) fn auto_no_room(asked: usize, most: usize, need: usize, reserve: usize) -> String {
    let need = if need > 0 {
        format!("{} MiB, measured", need >> 20)
    } else {
        "more than could be allocated".into()
    };
    format!(
        "a {asked}-token context does not fit in GPU memory beside the compute headroom its \
         steps need ({need}) and --keep-vram-free ({} MiB): the largest --ctx-size (a multiple \
         of 1024) that fits is {most}. Lower --ctx-size, --max-batch-tokens (smaller steps \
         need less) or --keep-vram-free, or quantize the cache",
        reserve >> 20,
    )
}

/// [`kv_headroom`] with `kept` prompt graphs kept per stage
/// ([`crate::model::core::Executor::set_prompt_graphs`]) instead of [`PROMPT_GRAPHS`]: each
/// one fewer leaves [`UMA_STEP_GRAPH_PER_1K`] less per 1K step tokens.
pub(crate) fn kv_headroom_kept(
    fixed: usize,
    kind: crate::ggml::DeviceKind,
    max_batch_tokens: usize,
    uma_free: usize,
    kept: usize,
) -> usize {
    kv_headroom_step(fixed, kind, max_batch_tokens, uma_free, kept, false)
}

/// Whether this load's prompt steps can take the chunked QSA scores (#1183,
/// [`crate::model::core::arch::Arch::chunks_step_scores`]): only on the paged attention path
/// as the load resolved it (`paged`: `--attention`, with `auto` falling back to gather where
/// the device, cache types or kernels do not page). Gather, and tensor parallelism (which
/// gathers, see the attention set at load), score a whole group through the mask, so their
/// steps keep the unchunked charge.
pub(crate) fn paged_step_scores(tp: usize, paged: bool) -> bool {
    tp <= 1 && paged
}

/// [`kv_headroom_kept`] for a model that does (`chunked`) or does not score its context in
/// chunks of at most [`LEAN_STEP_TOKENS`] tokens
/// ([`crate::model::core::arch::Arch::chunks_step_scores`], #1183): with chunks, steps of
/// more tokens charge each kept graph [`uma_step_graph_bytes`] instead of
/// [`UMA_STEP_GRAPH_PER_1K`] per 1K. Steps of up to [`LEAN_STEP_TOKENS`] charge the same
/// bytes either way.
pub(crate) fn kv_headroom_step(
    fixed: usize,
    kind: crate::ggml::DeviceKind,
    max_batch_tokens: usize,
    uma_free: usize,
    kept: usize,
    chunked: bool,
) -> usize {
    match kind {
        crate::ggml::DeviceKind::IntegratedGpu => {
            let kept = kept.clamp(1, PROMPT_GRAPHS);
            let k = max_batch_tokens.div_ceil(1024);
            let steps = if chunked && max_batch_tokens > LEAN_STEP_TOKENS {
                kept.saturating_mul(uma_step_graph_bytes(max_batch_tokens, true))
                    .saturating_add(k.saturating_mul(UMA_STEP_ONCE_PER_1K))
            } else {
                let per_1k = if kept == PROMPT_GRAPHS {
                    UMA_STEP_BYTES_PER_1K
                } else {
                    kept * UMA_STEP_GRAPH_PER_1K + UMA_STEP_ONCE_PER_1K
                };
                k.saturating_mul(per_1k)
            };
            fixed
                .saturating_add(uma_free)
                .saturating_add(UMA_STEP_FIXED)
                .saturating_add(steps)
        }
        _ => fixed,
    }
}

/// What the KV fit on a GPU sharing the host's memory charges each kept prompt graph's
/// buffer for steps of `max_batch_tokens` ([`kv_headroom_step`]): [`UMA_STEP_GRAPH_PER_1K`]
/// per 1K, or with `chunked` scores past [`LEAN_STEP_TOKENS`] a [`LEAN_STEP_TOKENS`] step's
/// and [`UMA_STEP_CHUNKED_PER_1K`] per 1K more (the context-long part stays a chunk's).
pub(crate) fn uma_step_graph_bytes(max_batch_tokens: usize, chunked: bool) -> usize {
    let k = max_batch_tokens.div_ceil(1024);
    let base = LEAN_STEP_TOKENS / 1024;
    if chunked && k > base {
        base * UMA_STEP_GRAPH_PER_1K + (k - base).saturating_mul(UMA_STEP_CHUNKED_PER_1K)
    } else {
        k.saturating_mul(UMA_STEP_GRAPH_PER_1K)
    }
}

/// What the KV fit on a device of `kind` charges for an architecture's context-long prompt
/// step bytes (#1410, [`crate::model::core::arch::Arch::step_context_bytes`]): `per_buffer`
/// for each of the `kept` prompt graphs' buffers (clamped as [`kv_headroom_step`] does) on a
/// GPU sharing the host's memory, whose buffers come out of the OS's memory; none on discrete
/// GPUs, whose fixed headroom and measurements stand.
pub(crate) fn ctx_step_reserve(
    kind: crate::ggml::DeviceKind,
    kept: usize,
    per_buffer: usize,
) -> usize {
    match kind {
        crate::ggml::DeviceKind::IntegratedGpu => {
            kept.clamp(1, PROMPT_GRAPHS).saturating_mul(per_buffer)
        }
        _ => 0,
    }
}

/// Prompt graphs each stage keeps (#1183): [`PROMPT_GRAPHS`], unless steps are `big` (over
/// [`LEAN_STEP_TOKENS`] on one GPU sharing the host's memory, see [`lean_steps`]) and the KV
/// pool does not fit beside the step buffers of that many: then the most of fewer, down to
/// one, with which it `fits`. When none fits, [`PROMPT_GRAPHS`] (the load then fails as
/// before, with that room). A prompt graph not kept is built again for its next step: the
/// same graph and bits, its build (~25-30 ms per 4,096 tokens on the GB10) not hidden behind
/// the step before below two kept graphs.
pub(crate) fn lean_prompt_graphs(big: bool, fits: impl Fn(usize) -> bool) -> usize {
    if !big || fits(PROMPT_GRAPHS) {
        return PROMPT_GRAPHS;
    }
    (1..PROMPT_GRAPHS)
        .rev()
        .find(|&k| fits(k))
        .unwrap_or(PROMPT_GRAPHS)
}

/// Whether a load may keep fewer prompt graphs for its steps ([`lean_prompt_graphs`]): steps
/// of over [`LEAN_STEP_TOKENS`] (`max_batch_tokens`) on one GPU sharing the host's memory
/// (`shared`, one stage, no tensor parallelism), where the KV pool's reserve counts them.
pub(crate) fn lean_steps(shared: bool, stages: usize, tp: usize, max_batch_tokens: usize) -> bool {
    shared && stages == 1 && tp <= 1 && max_batch_tokens > LEAN_STEP_TOKENS
}

/// Whether a load may fall back from the big steps' default to the default steps, or keep
/// fewer prompt graphs ([`lean_prompt_graphs`]), when the KV pool does not fit beside the big
/// steps' buffers: not with a tensor-parallel pair (`tp_pair`) or a host KV tier
/// (`kv_host_tokens` above 0). With the expert cache too (#1404): its kept prompt graphs
/// each hold a buffer of their own, as the fit charges them, and the executor keeps no more
/// than [`crate::model::core::Executor::set_prompt_graphs`] says while the cache is not lent
/// (one while it is). Before, such a load (a GB10 with `--experts cache`, 16,384-token steps)
/// was refused instead. The big steps' default goes back to the default steps there rather
/// than keep fewer graphs ([`big_step_graphs`]); a `--max-batch-tokens` given keeps fewer.
pub(crate) fn lean_allowed(tp_pair: bool, kv_host_tokens: Option<usize>) -> bool {
    !tp_pair && kv_host_tokens.is_none_or(|t| t == 0)
}

/// The fewest kept prompt graphs the big steps' default (#1375) keeps before a load falls back
/// to the default steps: one, or with the expert cache (`cache`) all [`PROMPT_GRAPHS`] (#1404).
/// With the cache, Flash-Next NVFP4 on a GB10 (tiered pool, 40,960-token pool) prefilled 8K
/// at 1,656 tok/s and 32K at 1,937 with two kept graphs at 16,384-token steps against
/// 1,969-1,997 and 2,085-2,269 at the default 4,096-token steps, the same output.
pub(crate) fn big_step_graphs(cache: bool) -> usize {
    if cache { PROMPT_GRAPHS } else { 1 }
}

/// Whether the vision tower loads before the KV pool is sized (#1195): when the first stage
/// (where it runs) is a discrete GPU, so the fit's free memory has its weights already. On a
/// GPU sharing the host's memory it loads after the pool, as it did on the CPU: what it takes
/// there is host memory, which [`kv_headroom`]'s share for the OS and the host side covers.
pub(crate) fn tower_before_kv(first: Option<crate::ggml::DeviceKind>) -> bool {
    first == Some(crate::ggml::DeviceKind::Gpu)
}

/// What the KV fit keeps free on stage `stage` (a device of `kind`) beside [`kv_headroom`] for
/// the GPU vision tower's largest image (`scratch`, 0 without a GPU tower; #1195). Only with
/// every expert in VRAM (`ExpertMode::Device`) on a discrete GPU: nothing sized after the pool
/// leaves the scratch room there. With the expert cache it is kept out of the cache's budget,
/// with host experts out of the kept step graphs' budget; on a GPU sharing the host's memory
/// the OS's share covers it ([`tower_before_kv`]).
pub(crate) fn tower_kv_reserve(
    mode: ExpertMode,
    kind: crate::ggml::DeviceKind,
    stage: usize,
    scratch: usize,
) -> usize {
    if mode == ExpertMode::Device && stage == 0 && tower_before_kv(Some(kind)) {
        scratch
    } else {
        0
    }
}

/// A local tensor-parallel KV fit's error: no room is [`LoadError::NoRoom`], so a GPU vision
/// tower on the first GPU can move to the CPU and the load retry ([`vision_cpu_retry`]).
pub(crate) fn tp_fit_error(e: fit::FitError<LoadError>) -> LoadError {
    match e {
        fit::FitError::Measure(e) => e,
        fit::FitError::NoRoom { ctx, compute } => LoadError::NoRoom(format!(
            "no room for a KV cache of {ctx} tokens next to {} MiB of compute buffers per GPU",
            compute >> 20
        )),
    }
}

/// Whether [`LmEngine::load`] may load `cfg` a second time with the vision tower on the CPU
/// after the KV fit's [`LoadError::NoRoom`]: a tower that would run on the GPU (`--mmproj`, or
/// an HF checkpoint's own) in the default `--mmproj-mode` (any other was asked for), one CUDA process (no tensor-parallel ranks over GPUs or machines,
/// no node split). Local tensor parallelism (`--tp N` on the meta device) is one process: its
/// tower takes the first GPU (#1217), and the retry puts it back on the CPU.
pub(crate) fn vision_cpu_retry(cfg: &LmConfig) -> bool {
    matches!(cfg.device, DeviceChoice::Cuda)
        && cfg.mmproj_mode == MmprojMode::Swap
        && (cfg.mmproj.is_some() || (!cfg.no_mmproj && cfg.model_path.is_dir()))
        && cfg.node.is_none()
        && !cfg.tp_per_gpu
        && cfg.tp_pair.is_none()
        && cfg.tp_net.is_none()
}

/// `--mmproj`: the vision tower (#146), else an HF checkpoint's own (#1195), for a language
/// model of architecture `arch` and width `n_embd`, on CUDA device `gpu` (the CPU without
/// one). Under tensor parallelism over ranks only rank 0 loads it (`follower`: a rank above
/// 0, which loads none): it encodes, and the other ranks get the images' rows with the steps
/// (#1195 stage D). A model split by layers (`--node-rank`) takes no images yet.
fn load_vision(
    cfg: &LmConfig,
    arch: &str,
    n_embd: usize,
    tokenizer: &Tokenizer,
    gpu: Option<usize>,
    follower: bool,
) -> Result<Option<Arc<vision::Vision>>, LoadError> {
    if follower {
        return Ok(None);
    }
    let mode = cfg.mmproj_mode;
    Ok(match &cfg.mmproj {
        Some(_) if cfg.node.is_some() => {
            return Err(LoadError::Device(
                "--mmproj: not with --node-rank (yet)".into(),
            ));
        }
        Some(path) => Some(Arc::new(vision::Vision::load(
            path,
            arch,
            n_embd,
            tokenizer,
            cfg.threads,
            gpu,
            mode,
        )?)),
        None if cfg.no_mmproj || !cfg.model_path.is_dir() => None,
        None if cfg.node.is_some() => {
            tracing::info!(
                "vision: the checkpoint's vision tower is not loaded with --node-rank \
                 (yet): text only"
            );
            None
        }
        None => match vision::Vision::from_checkpoint(
            &cfg.model_path,
            arch,
            n_embd,
            tokenizer,
            cfg.threads,
            gpu,
            mode,
        ) {
            Ok(v) => v.map(Arc::new),
            Err(e) if mode.insists() => {
                return Err(LoadError::Device(format!(
                    "the checkpoint's vision tower: {e} (--no-mmproj serves text only)"
                )));
            }
            Err(e) => {
                tracing::warn!(error = %e, "vision: the checkpoint's vision tower did not load; text only");
                None
            }
        },
    })
}

/// The most tokens one image takes when the language model's image tokens see each other
/// (Gemma 4, `bidirectional`; #1217): such an image runs whole in one step and one micro-chunk,
/// so the sliding-window rings must hold a step of that many tokens. From the pixel limits of
/// the tower [`load_vision`] loads, read from its metadata alone (on a GPU sharing the host's
/// memory the rings are sized before the tower loads), also on the ranks that load none (they
/// run rank 0's steps). 0 without a tower, or with images that read causally (Qwen-VL): the
/// rings and steps as without images.
fn largest_image(cfg: &LmConfig, bidirectional: bool) -> usize {
    if !bidirectional || cfg.node.is_some() {
        return 0;
    }
    let tower = match &cfg.mmproj {
        Some(path) => vision::open_mmproj(path).ok(),
        None if cfg.no_mmproj || !cfg.model_path.is_dir() => None,
        None => crate::hf::open_vision(&cfg.model_path).ok().flatten(),
    };
    tower
        .and_then(|g| crate::vision::VisionHparams::from_gguf(&g).ok())
        .map_or(0, |hp| hp.max_image_tokens())
}

/// The ring step [`KvRing::for_window`] sizes the sliding-window rings for: a prompt step of
/// `ring_step` tokens, a verify step of `spec_k + 1`, or an image of `image` tokens
/// ([`largest_image`]) in a step or micro-chunk of its own, whichever is longest. Without
/// images (`image` 0) the step as before #1217.
pub(crate) fn ring_hold(ring_step: usize, spec_k: usize, image: usize) -> usize {
    ring_step.max(spec_k + 1).max(image)
}

/// Whether an image's step reads its window ahead of its writes: tensor parallelism on this
/// machine's GPUs (`local_tp`) with plain caches (not `compact` ones). It always gathers cells,
/// so `paged`, what `--attention` gives one GPU (`auto`: paged), says nothing about it.
pub(crate) fn reads_window_early(local_tp: bool, paged: bool, compact: bool) -> bool {
    let gathers = local_tp || !paged;
    local_tp && gathers && !compact
}

/// The image step the rings are sized for ([`ring_hold`]'s `image`), of images of up to `image`
/// tokens and a sliding window of `window` positions. `early`: an image's step reads the window
/// before it writes over it ([`crate::model::core::GroupShape::early`]), so the rings need a
/// cell for each of the image's tokens, not for the window beside them (#1488: with the 1,600
/// positions of 512-token steps Gemma 4 31B's rings take what they take without images).
pub(crate) fn ring_image(window: usize, image: usize, early: bool) -> usize {
    if early {
        KvRing::early_step(window, image)
    } else {
        image
    }
}

/// With the expert cache, the default KV pool: at least `--ctx-size`, at most this many tokens
/// (Strata's `--kv-resident` default). Sequences wait for KV blocks when it is full; the VRAM
/// goes to expert slots, which every step reads. `--kv-cache-tokens` overrides it.
const CACHE_KV_TOKENS: usize = 32 * 1024;

/// Where the model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceChoice {
    Cpu,
    /// The first GPU (CUDA0): every weight, the KV cache and the recurrent state live there.
    Cuda,
}

#[derive(Debug, Clone)]
pub struct LmConfig {
    pub model_path: std::path::PathBuf,
    /// `--mmproj`: a vision tower for the model (Qwen3.5 / Qwen3.6, #146; Qwen3.8-Flash-Next,
    /// #1195; Gemma 4 and Nemotron 3.5 Bolt, #1217 / #1220; NemoChonk Nano, #1489), an mmproj
    /// GGUF or an HF checkpoint directory whose tower is taken; requests may then carry images.
    /// Without it, an HF checkpoint's own tower (`model.visual.*`) is loaded unless [`Self::no_mmproj`].
    pub mmproj: Option<std::path::PathBuf>,
    /// `--no-mmproj`: text only, an HF checkpoint's vision tower is not loaded.
    pub no_mmproj: bool,
    /// `--mmproj-mode`: where the tower's weights are and what computes an image (#1488).
    /// [`LmEngine::load`]'s second attempt takes the CPU where a GPU tower in the default mode
    /// left the context no room on a small GPU (#1214).
    pub mmproj_mode: MmprojMode,
    /// `--chat-template-file`: a Jinja chat template used instead of the model's
    /// (`tokenizer.chat_template`), e.g. for a Basalt pack, which ships none for Qwen4.
    pub chat_template_file: Option<std::path::PathBuf>,
    /// Model id reported by /v1/models; `None` takes `general.name` or the file name.
    pub model_name: Option<String>,
    pub device: DeviceChoice,
    /// Max tokens per sequence (prompt + output); 0 for the model's native context
    /// (`context_length` in the GGUF), which is then an error if the cache cannot hold it.
    pub ctx_size: usize,
    /// CPU threads for the CPU backend.
    pub threads: usize,
    /// Sequences generated at once.
    pub max_seqs: usize,
    /// Tokens per forward pass: one per decoding sequence plus prefill chunks.
    pub max_batch_tokens: usize,
    /// `--prefill-slots`: prompts prefilling at once, each in a recurrent-state slot above the
    /// decode slots ([`PREFILL_SLOTS`] by default).
    pub prefill_slots: usize,
    /// KV cache capacity in tokens over all sequences and the prefix cache (`None`:
    /// `max_seqs × ctx_size`, less if device memory is short).
    pub kv_cache_tokens: Option<usize>,
    /// On a GPU sharing the host's memory: bytes the automatic KV pool leaves free for the OS
    /// beside the step buffers' share (`--uma-free-gib`, [`kv_headroom`]).
    pub uma_free: usize,
    /// `--compute-headroom`: bytes each GPU stage keeps free for compute buffers when the KV
    /// pool is sized automatically ([`COMPUTE_HEADROOM`] by default). On a GPU sharing the
    /// host's memory it is the fixed part of [`kv_headroom`], beside `uma_free` and the
    /// measured step charge. Also the expert cache's reserve where no step was measured.
    pub compute_headroom: usize,
    /// Whether `--compute-headroom` was given: the load then measures the longest prompt
    /// step's compute buffer on a discrete GPU (where nothing else measures it) and warns when
    /// it does not fit.
    pub compute_headroom_given: bool,
    /// `--compute-headroom auto`: the headroom is measured at load ([`auto_headroom_fit`]):
    /// the biggest steps' compute buffers and [`AUTO_MARGIN`] per GPU. Where it cannot be
    /// measured, `compute_headroom` (the default) as without it.
    pub compute_headroom_auto: bool,
    /// `--keep-vram-free`: bytes of every discrete GPU left free for other programs, taken off
    /// its free memory before every automatic budget (KV pool, expert cache, lends). 0 by
    /// default. Not on a GPU sharing the host's memory (`uma_free` is that share there).
    pub keep_vram_free: usize,
    /// `--auto-recover-memory` (#1397): after this long idle, the steps' compute buffers go
    /// back to the GPU ([`auto_recover`]). `None` (the default): kept, as before.
    pub auto_recover_memory: Option<std::time::Duration>,
    /// `--control-vector` ([`crate::model::core::cvec`]); `None`: no vector.
    pub control_vector: Option<crate::model::core::cvec::Options>,
    /// Where the KV cache lives ([`KvMemory`]).
    pub kv_memory: KvMemory,
    /// KV cache tokens past what fits in device memory, in a host tier (#352): pinned memory on
    /// each GPU's NUMA node, read over the link (0: none). A layer split or one GPU. `None`:
    /// automatic, a tier only when a context does not fit in a discrete GPU's memory, sized to
    /// the rest of the pool and the nodes' free memory (see `host_tier`).
    pub kv_host_tokens: Option<usize>,
    /// With a host tier: tokens of VRAM staging slots per GPU that prefill copies host blocks
    /// into, so each step reads a host block over the link once instead of once per query
    /// tile; taken from the device blocks. Steps reaching more host tokens run in pieces. Sparse
    /// attention copies into the step's own buffer (`qsa_attn::host_copy`). 0: neither.
    pub kv_stage_tokens: usize,
    /// Under `--tp`: whether each sequence gets its own slot of the KV cache, which attention
    /// reads in place (no gathered copy), the slot's first part in VRAM and the rest in the
    /// host tier ([`KvSlots`]).
    pub kv_slots: KvSlots,
    /// With sequence slots that reach the host tier: prompt steps of at least this many query
    /// rows per sequence copy a sequence's keys and values into the compute buffers before
    /// attention, so the host part crosses the link once per layer rather than once per tile
    /// of query rows (#1153; the same bits). 0: attention reads the slot in place.
    pub kv_slot_stage_rows: usize,
    /// Conversation cold tier: `--conv-disk`, content-addressed KV blocks and state
    /// checkpoints on NVMe ([`conv_tier`]); `None`: the tier is off.
    pub conv_disk: Option<conv_tier::ConvDiskCfg>,
    /// Cold-tier hydrate: pool blocks one `place()` uploads before handing the step
    /// back (`--conv-disk-hydrate-budget`). The disk reads and sha checks run ahead of the
    /// engine on the task's producer, so this bounds only the engine-thread stall.
    pub conv_hydrate_budget: usize,
    /// Cold-tier hydrate: at most this many conversations hydrating at once
    /// (`--conv-disk-hydrate-tasks`); the rest place on memory alone, as before.
    pub conv_hydrate_tasks: usize,
    /// Cold-tier hydrate: one staging thread per pipeline stage for a revive's uploads
    /// (`--conv-disk-hydrate-fan`, [`Executor::conv_hydrate_blocks`]); off: one thread walks
    /// the stages in turn. The same bytes land either way.
    pub conv_hydrate_fan: bool,
    /// For tests: `--kv-vmm-keep`'s bookkeeping with this many kept tokens over pools that keep
    /// their memory, so it runs without a GPU ([`kv_vmm::KvLend::dry`]).
    pub kv_lend_dry: Option<usize>,
    /// For tests, with [`Self::kv_lend_dry`]: the cache's tokens past these are a KV host tier's.
    pub kv_tier_dry: Option<usize>,
    /// Saved recurrent states for prefix caching; 0 turns prefix caching off.
    pub prefix_cache_states: usize,
    /// Which saved state goes when they are all taken (`--prefix-cache-drop`).
    pub prefix_cache_drop: DropRule,
    /// [`Self::prefix_cache_states`] was not given: more of them where they live in system memory
    /// beside a KV cache that holds every chat ([`chat_states`], #1528).
    pub prefix_cache_states_auto: bool,
    /// With prefix caching on a model with recurrent state: also save the state every this
    /// many prompt tokens (`--prefix-cache-interval`, [`super::saved_states::save_points`]);
    /// 0: only at branch points and ends.
    pub prefix_cache_interval: usize,
    /// With prefix caching: bytes of recent prompts' text and ids kept, so a chat's next turn
    /// tokenizes only its new part (`--tokenizer-cache-mib`, [`crate::tokenizer::RecentPrompts`]);
    /// 0: off.
    pub tokenizer_cache: usize,
    /// With prefix caching on a model with sliding-window rings (Gemma 4): copies of rings
    /// kept in pinned host memory for the warm sequences ([`RingCheckpoints`]); `None`:
    /// [`ring_checkpoint_slots`]'s default.
    pub ring_checkpoints: Option<usize>,
    /// A ring checkpoint every this many prompt tokens (at the step that ends past it) over the
    /// last [`Self::ring_checkpoint_span`] tokens of a prompt; 0: at prompt ends only.
    pub ring_checkpoint_every: usize,
    pub ring_checkpoint_span: usize,
    /// Log why a prompt resumed nothing from the warm sequences.
    pub ring_checkpoint_log: bool,
    /// `--undeclared-tool-calls call`: a well-formed call naming a tool the request did not
    /// declare is handed to the client instead of being left in the reply's text.
    pub undeclared_tool_calls: bool,
    /// `--tool-grammar`: every tool call of a request with tools (and a `tool_choice` other
    /// than `none`) is constrained by the call grammar, not only strict tools' calls.
    pub tool_grammar: bool,
    /// `--stop-on-reasoning-close`: a chat reply ends on its format's reasoning close when no
    /// reasoning is open ([`reasoning_stop`]).
    pub stop_on_reasoning_close: bool,
    /// `--deterministic`'s admission in waves ([`waves`]): an idle engine gathers requests
    /// until none arrived for this long, admits them in a fixed order, and holds later ones
    /// until it is idle again. `None`: admit requests as they arrive.
    pub deterministic_gather: Option<std::time::Duration>,
    /// `--admit-gather-ms`: an idle engine that gets a request first takes what else arrives
    /// until none has for this long ([`waves::gather`]), then admits them all in arrival
    /// order, so a burst of requests starts its prompts in one step. Nothing is held while
    /// requests run. `None`: admit requests as they arrive.
    pub admit_gather: Option<std::time::Duration>,
    /// `--prefix-capture-cut` (debug): spaced save points end their prompt chunk even where
    /// the step could save the state inside it ([`Executor::can_capture_states`]), as before
    /// in-step saves; for exactness comparisons.
    pub prefix_capture_cut: bool,
    /// `--prefix-state-digests` (debug): log a digest of every saved recurrent state as it is
    /// saved and resumed from ([`crate::model::core::StatePool::slot_digests`]).
    pub prefix_state_digests: bool,
    /// Requests allowed to wait for admission before `generate` fails with `Overloaded`.
    pub max_waiting: usize,
    /// The order waiting requests are admitted in (`--scheduling-policy`, [`super::queue`]).
    pub scheduling: SchedulingPolicy,
    /// Sequences running at once from which new sequences' text goes to a thread of its own
    /// (`--stream-thread-seqs`, [`stream`]); 0: always on the engine thread.
    pub stream_thread_seqs: usize,
    /// How admission sizes a request's KV cache (`--kv-admission`, [`KvAdmission`]).
    pub kv_admission: KvAdmission,
    /// `--itl-target` / `--ttft-target` / `--decode-floor`: each step's prompt budget from a
    /// step-time model ([`slo`]); off by default.
    pub slo: SloTargets,
    /// Speculative decoding (off by default).
    pub spec: SpecConfig,
    /// `--spec mtp`: the head drafts over the first this many tokens only (0: all).
    pub draft_vocab: usize,
    /// `--spec mtp` on qwen4exp: the head drafts over this list's tokens only
    /// (`--spec-draft-vocab-list`: `builtin` or a file, [`crate::spec::draft_vocab::load`]).
    pub draft_vocab_list: Option<String>,
    /// With [`Self::draft_vocab_list`]: per sequence, the head also drafts over this many of
    /// its conversation's tokens the list lacks (`--spec-draft-vocab-conv`; 0: none).
    pub draft_vocab_conv: usize,
    /// `--spec mtp`: the head attends to the last this many positions only (0: all; `None`: the
    /// default for the model and device, [`default_mtp_window`]).
    pub mtp_window: Option<usize>,
    /// `--spec mtp` on a safetensors checkpoint: its head attends sparsely through its own
    /// indexer (`--mtp-sparse-head`, [`crate::hf::OpenOptions::mtp_sparse_head`]).
    pub mtp_sparse_head: bool,
    /// `--spec mtp`: which weights the head drafts with (`--spec-draft-head-type`).
    pub draft_head_type: crate::model::core::DraftHeadType,
    /// The CPU backend's reference kernels: slower, but every op gives the same bits whatever
    /// the batch (for tests that compare batched or speculative runs with plain ones).
    pub use_ref: bool,
    /// On a GPU: keep the routed experts in host memory, mapped from the file, and let the
    /// GPU read them in place (unified-memory GPUs only).
    pub host_experts: bool,
    /// How a safetensors checkpoint's FP8 weights load.
    pub hf_fp8: crate::hf::Fp8Mode,
    /// Activation precision of NVFP4 matmuls.
    pub nvfp4_act: crate::model::core::Nvfp4Act,
    /// Activations of FP8 matmuls.
    pub fp8_act: crate::model::core::Fp8Act,
    /// Which kernels run NVFP4 matmuls on CUDA.
    pub nvfp4_mm: crate::model::core::Nvfp4Mm,
    /// Weights converted to F16 at load (`--weights-fp16`).
    pub fp16: crate::weights::Fp16Load,
    /// Which NVFP4 matmuls take 4-bit activations (W4A4 kernels).
    pub nvfp4_a4: crate::model::core::Nvfp4A4,
    /// `--dense-fp8`: FP8 copies of a Qwen3.8-Flash-Next or GLM-5.3-Flash checkpoint's BF16 dense
    /// projections, made at load, for decode and verify steps ([`crate::hf::dense_fp8`]).
    pub dense_fp8: bool,
    /// `--dense-fp8-prompt`: prompt steps read those copies too, as W8A8 GEMMs
    /// ([`crate::model::core::Model::set_dense_fp8_prompt`]); the BF16 weights they copy are
    /// then not loaded ([`crate::hf::dense_fp8::left_out`]).
    pub dense_fp8_prompt: bool,
    /// `--head-fp8`: a qwen4exp checkpoint's BF16 output head gets an FP8 copy, read by the
    /// steps that read the dense copies, or by every step without `dense_fp8`
    /// ([`crate::hf::OpenOptions::head_fp8`]).
    pub head_fp8: bool,
    /// `--hc-fp8`: a qwen4exp checkpoint's BF16 hyper-connection mixer matrices get FP8 copies,
    /// read by the few-token mixer op in the steps that read the dense copies, or in every step
    /// it takes without `dense_fp8` ([`crate::hf::OpenOptions::hc_fp8`]).
    pub hc_fp8: bool,
    /// `--dense-nvfp4`: with `dense_fp8`, a GLM-5.3-Flash checkpoint's copies are NVFP4
    /// ([`crate::hf::OpenOptions::dense_nvfp4`]).
    pub dense_nvfp4: bool,
    /// `--dense-int8`: with `dense_fp8`, a qwen4exp checkpoint's copies are int8
    /// ([`crate::hf::OpenOptions::dense_int8`]).
    pub dense_int8: bool,
    /// `--glm-hc-f32`: a GLM-5.3-Flash checkpoint's hyper-connection mixer rows widened to F32
    /// at load ([`crate::hf::OpenOptions::glm_hc_f32`]).
    pub glm_hc_f32: bool,
    /// Where the routed experts live and the VRAM expert cache (see [`crate::residency`]).
    pub residency: crate::residency::ResidencyConfig,
    /// GPUs to split the layers over (CUDA0, CUDA1, ...; one pipeline stage each).
    pub gpus: usize,
    /// Tensor parallelism: run every layer split over this many GPUs (CUDA0, CUDA1, ...) as
    /// one meta device ([`crate::ggml::meta`]); 1 for none. Excludes a layer split.
    pub tp: usize,
    /// Under `tp > 1`: the first of the `tp` GPUs (CUDA<first_gpu>, ...), so one server can run a
    /// copy of the model on each group of GPUs (`--tp-replicas`, [`super::replicas`]); 0 otherwise.
    pub first_gpu: usize,
    /// Prompt tokens per prefill chunk (default [`PREFILL_CHUNK`]). Bigger chunks read each
    /// host-resident expert once for more tokens; attention's scratch grows with them.
    pub prefill_chunk: usize,
    /// A prompt that needs several steps takes them in equal parts (multiples of
    /// [`KV_BLOCK`](crate::model::core::KV_BLOCK)) instead of full steps and a short last one
    /// (`--prefill-even`, [`even`]). Off by default.
    pub prefill_even: bool,
    /// Prompt chunks bigger than this many tokens hold whole multiples of it, and a prompt's
    /// part past them runs alone, as in steps of this size (`--prompt-step-grid`, [`grid`]); 0
    /// for none (the default).
    pub prompt_grid: usize,
    /// On a grid where the fold runs: the fewest tokens of a prompt's last part past the
    /// whole cells that run in their step (`--prompt-fold-min`, [`grid::fold_min_with`]).
    /// `None` (the default): the model's exact floor
    /// ([`crate::model::core::Model::exact_fold_min`], #1375), else [`grid::FOLD_MIN_TOKENS`];
    /// either gives the same output as the grid's steps.
    pub prompt_fold_min: Option<usize>,
    /// None of `max_batch_tokens`, `prefill_chunk` and `prompt_grid` was given (the serve
    /// defaults): the loader may take [`grid::BIG_STEP`]-token steps on a
    /// [`MAX_BATCH_TOKENS_INTEGRATED`] grid where they keep the default steps' bits
    /// ([`grid::big_steps_default`], #1375).
    pub prompt_steps_auto: bool,
    /// A prompt's first chunk takes at most this many tokens ([`grid::first_take`]; 0: no
    /// cap). Set by [`grid::big_steps_default`]: one grid cell; 0 where the n-gram rows are
    /// resident ([`grid::first_cell_kept`]).
    pub prompt_first_cell: usize,
    /// A step shared with decoding rows or other prompts takes at most this many tokens
    /// ([`grid::shared_step_cap`]; 0: no cap). Set by [`grid::big_steps_default`]: one grid
    /// cell, kept when [`Self::prompt_first_cell`] is lifted, so shared steps cut prompts where
    /// the default steps do.
    pub prompt_shared_cell: usize,
    /// With sliding-window rings: the most prompt tokens a sequence takes per step (its rings
    /// hold the window plus one step). `None`: `max_batch_tokens` on a GPU sharing memory with
    /// the host (GB10: room for the bigger rings, and whole steps prefill faster), else
    /// `prefill_chunk` (small rings for small VRAM).
    pub ring_step: Option<usize>,
    /// With several stages: a prefill chunk longer than this runs as micro-chunks of this
    /// many tokens, pipelined over the stages (0: never). Pair it with a `prefill_chunk` a few
    /// times as long.
    pub pipeline_micro: usize,
    /// With several stages: a prompt prefilling alone (nothing decoding, no other prompt)
    /// takes up to this many tokens per step, run as `pipeline_micro` micro-chunks, so the
    /// stages work at once on consecutive micro-chunks and the pipeline fills and drains once
    /// per step rather than once per chunk (0: steps of a chunk). Each micro-chunk's graph is
    /// at most `pipeline_micro` tokens (with rings at most their step), whatever this is.
    pub pipeline_prompt: usize,
    /// `--pipeline-auto` (#1467): with several stages that hold every routed expert, a prompt
    /// prefilling alone takes steps of up to [`pipe_auto::STEP`] tokens in micro-chunks sized
    /// by its length ([`pipe_auto::micro`]), instead of the two sizes above.
    pub pipeline_auto: bool,
    /// The first layer of every stage after the first (empty: an even split by bytes over
    /// `gpus` stages). On the CPU it makes stages of their own backends, for tests.
    pub layer_split: Vec<usize>,
    /// How attention reads the KV cache (see [`crate::model::core::Attention`]).
    pub attention: crate::model::core::Attention,
    /// How routed experts run over a batch (see [`crate::model::core::MoeKernel`]).
    pub moe_kernel: crate::model::core::MoeKernel,
    /// How a per-layer n-gram table is read on a GPU (see [`crate::residency::lookup_table`]).
    pub ngram: crate::residency::lookup_table::TableOptions,
    /// With several stages, split decode and verify batches into one micro-batch per stage
    /// (see [`crate::model::core::Executor::set_split_batches`]).
    pub split_batches: bool,
    /// With several stages, the decoding sequences as this many groups whose steps are in
    /// flight over the stages at once, a stage running one group's step while the next stage
    /// runs another's ([`crate::model::core::Executor::pipe_round`]; #415). 0 or 1: off (whole
    /// steps). Prompts being read run as whole steps: the groups drain first.
    pub pipeline_groups: usize,
    /// With [`Self::pipeline_groups`] 0: the default groups where they are measured to pay
    /// ([`pipe::default_groups`]; `legion serve` without `--pipeline-groups`). False: 0 is off.
    pub pipeline_groups_auto: bool,
    /// Fewest decoding sequences per group in flight ([`Self::pipeline_groups`]); fewer
    /// sequences make fewer groups. Default [`DEFAULT_PIPELINE_MIN_GROUP`]; 1 lets four
    /// sequences run as four groups over four stages (#752).
    pub pipeline_min_group: usize,
    /// `--pipeline-mtp-split` (#765): with [`Self::pipeline_groups`] and the MTP head, measure
    /// the rounds' stage times ([`LmEngine::mtp_split_hint`], [`pipe_split`]) for a split that
    /// gives the last stage fewer layers. Off: no measuring.
    pub pipeline_mtp_split: bool,
    /// `--split-last-extra` (#814): without a `layer_split`, the automatic split counts the
    /// last stage as also doing this many layers' worth of other work per step (output head,
    /// MTP drafts) and gives it fewer layers ([`pipe_split::mtp_split`]). 0: the split by
    /// bytes.
    pub split_last_extra: f64,
    /// A model split over two machines (#562, [`crate::node`]): this machine's rank, its
    /// peer and the split; `None`: the whole model here.
    pub node: Option<crate::node::NodeConfig>,
    /// Tensor parallelism over machines (#619, [`crate::tp_net`]): this machine's rank and
    /// every rank's address; `None`: the whole model here.
    pub tp_net: Option<crate::tp_net::TpNetConfig>,
    /// With `tp` 2: run the two GPUs as two ranks of this process instead of one meta device
    /// (`--tp-per-gpu`, [`tp_pair`]): each GPU its own executor, graphs and launch thread over
    /// its share of the model, the layers' partial sums added over NVLink.
    pub tp_per_gpu: bool,
    /// How `--tp 2` computes the routed experts of long prompts (`--tp-prefill`).
    pub tp_prefill: TpPrefill,
    /// Set by `--tp-per-gpu` for each of its ranks' loads (not a setting).
    pub tp_pair: Option<tp_pair::TpPairRank>,
    /// `--tp-head-split` for the two ranks of one process (over machines:
    /// [`crate::tp_net::TpNetConfig::head_split`]).
    pub tp_pair_head_split: bool,
    /// GLM-5.3-Flash over several GPUs: every GPU works on every token (attention by heads,
    /// dense and shared FFNs by rows, routed experts expert-parallel, the LM head by rows; one
    /// all-reduce per sublayer; [`crate::model::glm5next::par`]) instead of one pipeline stage
    /// at a time, prompts and decode alike.
    pub glm_parallel_decode: bool,
    /// qwen4exp over an even number of GPUs: while a stage runs a decode or verify step, the
    /// other GPU of its NVLink pair computes half of each of its MoE layers' routed experts
    /// ([`crate::model::core::pair`]).
    pub pair_tp: bool,
    /// With `glm_parallel_decode`: which GPUs write their exchange payloads straight into
    /// another GPU's VRAM ([`crate::model::glm5next::par::exchange::PeerWrites`]).
    pub glm_exchange_peer: crate::model::glm5next::par::exchange::PeerWrites,
    /// With `glm_parallel_decode`: the tokens of a prompt's step while it borrows the expert
    /// cache (`--glm-prompt-step`, [`crate::model::glm5next::par::step_tokens`]); at most
    /// [`crate::model::glm5next::par::MAX_TOKENS`] keeps every step at that size.
    pub glm_prompt_step: usize,
    /// With `glm_parallel_decode`: which routed experts each GPU owns (`--glm-expert-split`,
    /// [`crate::model::glm5next::par::assign`]).
    pub glm_expert_split: crate::model::glm5next::par::assign::ExpertSplit,
    /// With `glm_parallel_decode`: GPU `d` owns `glm_expert_shares[d]` parts of the routed
    /// experts (`--glm-expert-shares`, [`crate::model::glm5next::par::expert_bounds_shared`]);
    /// empty: an even split.
    pub glm_expert_shares: Vec<u32>,
    /// With `glm_parallel_decode` and the MTP head drafting: its passes on every GPU
    /// (`--glm-parallel-mtp`, [`crate::model::glm5next::par::mtp`]).
    pub glm_parallel_mtp: bool,
    /// With `glm_parallel_mtp`: after steps of at most this many sequences, the commits queued
    /// after the pass and the target step's cache work beside its launches (0: never;
    /// `--glm-mtp-overlap-seqs`, [`crate::model::core::Executor::set_glm_mtp_overlap`]).
    pub glm_mtp_overlap_seqs: usize,
    /// With `glm_parallel_decode`: a decode step's routed experts balanced within each GPU pair
    /// (`--glm-pair-balance`, [`crate::model::glm5next::par::balance`]).
    pub glm_pair_balance: bool,
    /// With `glm_parallel_decode`: the next layer's router guess logged beside the routing and
    /// the prefetch predictors' report (`--glm-prefetch-stats`, #745,
    /// [`crate::residency::ep_prefetch`]).
    pub glm_prefetch_stats: bool,
    /// With `glm_parallel_decode`: the balance over every GPU, uncached experts also moving
    /// across the pairs (`--glm-cross-balance`, #731); implies `glm_pair_balance`.
    pub glm_cross_balance: bool,
    /// With `glm_parallel_decode`: the next layer's guessed uncached experts copied into VRAM
    /// ahead, at most this many per GPU and layer, 0 off (`--glm-prefetch`, #747,
    /// [`crate::model::glm5next::par::prefetch`]).
    pub glm_prefetch: usize,
    /// With `glm_parallel_decode`: a decode step's uncached routed experts split over both
    /// GPUs of their pair by rows (`--glm-pair-split`, [`crate::model::glm5next::par::split`]).
    pub glm_pair_split: bool,
    /// Legion's decode expert matvec on CUDA (default), or ggml's mul_mat_id everywhere.
    pub expert_mv: bool,
    /// Paged prefill attention (and speculative verify steps) on sm_70 GPUs through the m8n8k4
    /// one-pass kernel instead of the WMMA one (other GPUs keep their default). Greedy output
    /// differs from the default by rounding order (P rounded to F16 against the running max,
    /// one pass, 64-wide MMA chains against WMMA's 16-wide). Over q8_0 / q4_0 caches too with
    /// `paged_quant_prefill` (#1398).
    pub paged_prefill_m884: bool,
    /// Prompt attention on Turing GPUs without tensor cores through the one-pass FP32 FMA
    /// kernel instead of the WMMA one (other GPUs keep their default). Greedy output can differ
    /// from the default (no F16 rounding of Q and P, one pass, another summation order).
    pub tu_attn_ffma: bool,
    /// Decode steps over a q8_0 / q4_0 cache on GPUs whose prefill kernels read F16 only
    /// (before sm_80): through the paged decode kernel instead of the gather path, prompt steps
    /// unchanged ([`crate::model::core::Model::set_quant_decode`]). Not the default's bits.
    pub paged_quant_decode: bool,
    /// Every step over a q8_0 / q4_0 cache on GPUs before sm_80 reads it in place, prompt
    /// steps included, as on sm_80+ ([`crate::model::core::Model::set_quant_prefill`], #1398).
    /// Not the default's bits.
    pub paged_quant_prefill: bool,
    /// qwen4exp prompt steps: ggml's indexer chain (pool mask, lightning indexer, bias add)
    /// instead of Legion's one-op scores (the same bits), for comparisons.
    pub qsa_scores_ggml: bool,
    /// qwen4exp prompt steps: ggml's `top_k` for the indexer's pools instead of Legion's
    /// one-launch top-k (the same pools but for exact ties at the threshold).
    pub qsa_topk_ggml: bool,
    /// qwen4exp prompt steps: the indexer's scores and top-k as two passes over the scores
    /// instead of the top-k from the candidates the scores kernel keeps (#1392; the same
    /// bits), for comparisons.
    pub qsa_topk_unfused: bool,
    /// qwen4exp: the generic hc_post_norm kernel instead of the register one on sm_80+ and sm_70
    /// (the same bits), for comparisons.
    pub hc_post_norm_generic: bool,
    /// Integrated GPUs: keep the model files' pages in the page cache through the load
    /// (`--keep-load-cache`; else [`release_load_cache`] drops them before the weights and
    /// before the caches are allocated).
    pub keep_load_cache: bool,
    /// GLM-5.3-Flash: the cached experts' selection bonus in decode and verify steps
    /// ([`crate::model::glm5next::set_route_bias`]; 0: off).
    pub glm_route_bias: f32,
    /// GLM-5.3-Flash: soft pruning, the `(layer, expert)` pairs and their selection penalty
    /// ([`crate::model::glm5next::soft_prune`]).
    pub glm_prune: Option<crate::model::glm5next::SoftPrune>,
    /// GLM-5 (`glm-dsa`): the looped blocks and passes `--glm-loop` sets in place of the
    /// checkpoint's ([`crate::model::glm_dsa::set_loop_override`]).
    pub glm_loop: Option<crate::model::glm_dsa::GlmLoop>,
    /// How long prompts borrow the expert cache's VRAM (with staging, see [`LongPrompts`]).
    pub long_prompts: LongPrompts,
    /// Keep every position of the sliding-window layers too, instead of a ring of their
    /// window per sequence ([`crate::model::core::KvRing`]).
    pub swa_full: bool,
    /// Rings for the sliding-window layers of a model with a per-sequence state too
    /// (DeepSeek-V4.1), which then has no prefix cache; without it such a model keeps every
    /// position unless prefix caching is off.
    pub swa_ring: bool,
    /// Gemma 4 only: compact caches for the global layers without a value projection
    /// (`--gemma4-compact-global-kv`, [`Model::set_gemma4_compact_global_kv`]).
    pub gemma4_compact_global_kv: bool,
    /// The K and V caches' element types (`--cache-type-k` / `--cache-type-v`).
    pub cache_types: crate::model::core::KvTypes,
    /// Rings with gather attention too (by default only paged attention gets them): for
    /// tensor parallelism, whose attention gathers (ring layers gather through the rings).
    pub ring_gather: bool,
    /// Gather attention by cells, as tensor parallelism does (always under `tp > 1`): for
    /// tests of that path on one device.
    pub cell_gather: bool,
    /// Kernel and load switches ([`crate::engine::switches`]); default: none set.
    pub switches: crate::engine::switches::Switches,
    /// Threads that find grammar-constrained sequences' next token masks while the forward
    /// pass runs (`--grammar-threads`; 0: at sampling, on the engine thread). Started the
    /// first time a sequence is constrained.
    pub grammar_threads: usize,
}

/// Long prompts with an expert cache that stages (`--prefill-staging`): while a prompt with at
/// least `min_tokens` tokens left is being read, the cache lends its VRAM
/// ([`Executor::lend_experts`]): its slots become staging buffers (each layer's experts copied
/// into VRAM before its matmuls) and room for big steps, of up to `batch_tokens` tokens, in
/// pipeline rounds of up to `micro` tokens. Decode keeps the full cache the rest of the time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongPrompts {
    /// Prompt tokens left from which a prompt borrows the cache (0: never).
    pub min_tokens: usize,
    /// Prompt tokens left from which a shorter prompt borrows the cache for staging only: its
    /// steps keep the chunks of an unlent cache, so the same outputs (0: never). `None` until
    /// the engine loads: then the model's default ([`short_prompt_default`]).
    pub short_min_tokens: Option<usize>,
    /// Image tokens left from which a prompt with images borrows the cache for staging as a
    /// short prompt does (0: never; #1369): image tokens route to fewer experts than text, and
    /// read in place a step re-reads the hot uncached ones. `None` until the engine loads:
    /// then the model's default ([`short_image_default`]).
    pub short_image_tokens: Option<usize>,
    pub batch_tokens: usize,
    /// Tokens per step when no sequence is decoding: a prompt alone is read in as few steps as
    /// possible, as the pipeline fills and drains once per step (a 123K prompt in two 64K steps
    /// costs 37 rounds instead of 34 on 4 GPUs: +9% prefill). With decoding sequences the step
    /// stays at `batch_tokens`, so they wait no longer than before.
    pub alone_tokens: usize,
    /// The pipeline micro-chunk, at most (see [`Self::micro_for`]).
    pub micro: usize,
    /// Micro-chunks per pipeline stage a step aims for (0: always [`Self::micro`]).
    pub micro_per_stage: f32,
    /// Cut each step into micro-chunks of about equal size ([`Self::even_micro`]) rather than
    /// full ones and a short last one (`--long-micro-even`; off by default, as other chunk
    /// boundaries change the float summation order).
    pub even: bool,
    /// Ramp the last micro-chunks of a step down to this many tokens (`--long-micro-taper`,
    /// see [`Executor::set_micro_taper`]; 0: off, as other chunk boundaries change the float
    /// summation order).
    pub taper: usize,
    /// Run a step's micro-chunks without rounds (`--long-dataflow`, see
    /// [`Executor::set_dataflow`]).
    pub dataflow: bool,
    /// Peer access between neighbouring stages' GPUs for the dataflow hand-off
    /// (`--long-dataflow-peer`, see [`Executor::set_dataflow_peer`]).
    pub dataflow_peer: bool,
    /// The dataflow hand-off without host waits, and launch-ahead (`--long-dataflow-async`,
    /// see [`Executor::set_dataflow_async`]).
    pub dataflow_async: bool,
    /// The most tokens a lent step takes, whatever `--max-batch-tokens` says
    /// ([`Self::cap_lent_steps`]; `usize::MAX`: no cap).
    pub lent_step_cap: usize,
}

impl Default for LongPrompts {
    fn default() -> Self {
        Self {
            min_tokens: 2048,
            short_min_tokens: None,
            short_image_tokens: None,
            batch_tokens: 65536,
            alone_tokens: 262144,
            micro: 4096,
            micro_per_stage: 2.0,
            even: false,
            taper: 0,
            dataflow: false,
            dataflow_peer: false,
            dataflow_async: false,
            lent_step_cap: usize::MAX,
        }
    }
}

/// The smallest adaptive micro-chunk ([`LongPrompts::micro_for`]).
const MIN_MICRO: usize = 2048;

/// The smallest micro-chunk a lend caps long prompts to (#1216, [`Worker::long_micro_cap`]):
/// below it, staging every expert per micro-chunk costs more than a spilled step buffer.
const MIN_LENT_MICRO: usize = 512;

/// VRAM a lend's micro-chunk cap leaves free beside the long step buffer and
/// [`crate::model::core::LENT_SCRATCH`] (#1216).
const LENT_MICRO_MARGIN: usize = 64 << 20;

/// #1216: a stage's long prompt step compute buffer at [`LongPrompts::micro`] tokens, as
/// measured at load after no past and after the longest ([`Worker::long_past`]).
#[derive(Debug, Clone, Copy)]
struct LongStep {
    device: Option<crate::ggml::Device>,
    first: usize,
    last: usize,
}

impl LongStep {
    /// The buffer for a micro-chunk ending at most `end` tokens in: linear in the past
    /// between the two measurements (an indexer's scores grow with it), at most `last`.
    fn at(&self, end: usize, long_past: usize) -> usize {
        let grow = self.last.saturating_sub(self.first) as u128;
        let past = end.min(long_past) as u128;
        self.first + (grow * past / long_past.max(1) as u128) as usize
    }
}

/// [`LongPrompts::even_micro`]'s micro-chunks are whole KV blocks.
const EVEN_STEP: usize = KV_BLOCK;

/// GLM-5.3-Flash over several GPUs with an expert cache: a prompt borrows the cache for staging
/// from this many tokens left ([`LongPrompts::short_min_tokens`]), the fewest a pass stages its
/// experts for ([`crate::residency::STAGE_MIN_TOKENS`]). In place, a short prompt's passes read
/// every uncached expert over the link at the in-place rate; staged, a layer's experts arrive by
/// DMA before its matmuls (#579, Maya-S on 4 V100s). Its steps keep their chunks, and staging
/// only moves where an expert is read from: the same outputs.
pub const GLM_SHORT_PROMPT: usize = crate::residency::STAGE_MIN_TOKENS;

/// One GPU whose prompt steps are routing-gated (every routed expert in host memory, or the
/// bounded host tier where [`short_gate_ram`], #37): a prompt borrows the cache for staging from this many tokens left
/// ([`LongPrompts::short_min_tokens`]). Its steps then copy only the experts they route to, by
/// DMA, instead of reading every uncached one in place, with an unlent step's chunks and ops
/// ([`crate::residency::experts::ExpertResidency::set_short_lend`]): the same outputs.
pub const SHORT_GATE_PROMPT: usize = crate::residency::STAGE_MIN_TOKENS;

/// [`LongPrompts::short_min_tokens`]' default: [`GLM_SHORT_PROMPT`] for GLM-5.3-Flash over
/// several stages, [`SHORT_GATE_PROMPT`] where `gated` (one GPU with routing-gated prompt
/// steps, a model whose graph builds an unlent step's ops in a short lend), else 0.
pub fn short_prompt_default(glm: bool, stages: usize, gated: bool) -> usize {
    if glm && stages > 1 {
        GLM_SHORT_PROMPT
    } else if gated {
        SHORT_GATE_PROMPT
    } else {
        0
    }
}

/// Image tokens from which a prompt with images borrows the cache for staging over several
/// stages ([`LongPrompts::short_image_tokens`], #1369). Read in place, image tokens' steps
/// re-read the few hot uncached experts they route to (a step's expert matmul fetches an
/// expert once per token tile): on an AC922 with 2 GPUs, Qwen3.8-Flash-Next images of 797 /
/// 504 tokens prefill in 2.85 / 2.0 s staged vs 3.4 / 2.33 s in place, and their replies end
/// sooner too. The 329-token one gains 0.1 s (1.70 vs 1.80 s), less than the reply's first
/// steps lose to the refill after the lend, and text of these lengths gains next to nothing.
pub const SHORT_IMAGE_PROMPT: usize = 384;

/// [`LongPrompts::short_image_tokens`]' default: [`SHORT_IMAGE_PROMPT`] over several stages for
/// a model whose graph builds an unlent step's ops in a short lend (`gated`, not
/// GLM-5.3-Flash's or DeepSeek's own graph), else 0.
pub fn short_image_default(stages: usize, gated: bool) -> usize {
    if stages > 1 && gated {
        SHORT_IMAGE_PROMPT
    } else {
        0
    }
}

/// Whether the bounded host tier's short prompts borrow the cache by default
/// ([`SHORT_GATE_PROMPT`]) when their staged passes do not learn RAM slots
/// (`LEGION_DEBUG_SLOT_LEARN=0`, [`crate::residency::host_tier::slot_learn`]; they do by
/// default, and short prompts then borrow it at any size): where its RAM slots hold at least
/// half of each layer's experts. With fewer, the in-place reads of a short prompt's misses are
/// what keep the RAM slots on what recent prompts route to, and staging them instead costs the
/// next prompts more checkpoint reads (#37 round 41 on an RTX 4090: 2K-8K prompts 0.3-0.5 s
/// slower with 111 of 512 slots a layer, a tie with 320).
pub fn short_gate_ram(slots: usize, experts: usize) -> bool {
    2 * slots >= experts
}

/// Whether prompt steps are routing-gated, so short prompts may borrow the cache by default
/// ([`SHORT_GATE_PROMPT`]): one stage with a route gate (`route_gate` tokens), and without split
/// waits (`--prefill-stage-pieces`), which the gate does not take (the residency's own check,
/// `ExpertResidency::gates`): there a short prompt's staged steps would wait for every
/// uncached expert's copy, so short prompts read their experts in place as before.
fn short_gate_steps(route_gate: usize, stage_pieces: usize, stages: usize) -> bool {
    route_gate > 0 && stage_pieces == 0 && stages == 1
}

/// Whether short prompts' lends build an unlent step's ops over the staged copies (#37,
/// [`crate::residency::experts::ExpertResidency::set_short_lend`]): models on the shared expert
/// graph (not GLM-5.3-Flash's or DeepSeek's own), unless `LEGION_DEBUG_SHORT_GATE=0` (staged
/// steps take the fused expert op, and short prompts lend only where asked, as before).
fn short_gate_on(own_graph: bool) -> bool {
    !own_graph && std::env::var_os("LEGION_DEBUG_SHORT_GATE").is_none_or(|v| v != "0")
}

/// Whether short prompts' lends are lean (#1369, [`Executor::set_lean_lend`]): of the slot
/// tails such a lend takes, only those its staging buffers are made of are unmapped; the rest
/// stay mapped, so the restore after it maps no VRAM for them (on an AC922 with 2 GPUs, ~0.25 s
/// a V100 the reply's first steps ran beside). The same slots lent, the same staging: the same
/// outputs. Unless `LEGION_DEBUG_LEAN_LEND=0` (every lent tail unmapped, as before).
fn lean_short_lend() -> bool {
    std::env::var_os("LEGION_DEBUG_LEAN_LEND").is_none_or(|v| v != "0")
}

impl LongPrompts {
    /// Lent steps of at most `cap` tokens: the long steps' sizes and the final lent step
    /// budget ([`Self::lent_budget`]), which `--max-batch-tokens` would otherwise raise.
    pub fn cap_lent_steps(&mut self, cap: usize) {
        self.batch_tokens = self.batch_tokens.min(cap);
        self.alone_tokens = self.alone_tokens.min(cap);
        self.lent_step_cap = self.lent_step_cap.min(cap);
    }

    /// On a pair's ranks (`--tp 2`, #1439) prompts borrow the cache from [`PAIR_LONG_PROMPT`]
    /// tokens, unless `--long-prompt-tokens` set another number than the default.
    pub fn pair_min_tokens(&mut self) {
        if self.min_tokens == Self::default().min_tokens {
            self.min_tokens = PAIR_LONG_PROMPT;
        }
    }

    /// A lent step's token budget: `planned` (the long steps' size or the default steps',
    /// whichever is bigger, or a host tier pass), at most [`Self::lent_step_cap`].
    pub fn lent_budget(&self, planned: usize) -> usize {
        planned.min(self.lent_step_cap)
    }

    /// [`Self::short_min_tokens`] when it is set and below [`Self::min_tokens`].
    pub fn short_from(&self) -> Option<usize> {
        self.short_min_tokens
            .filter(|&n| n > 0 && n < self.min_tokens)
    }

    /// [`Self::short_image_tokens`] when it is set and below [`Self::min_tokens`].
    pub fn short_image_from(&self) -> Option<usize> {
        self.short_image_tokens
            .filter(|&n| n > 0 && n < self.min_tokens)
    }

    /// The pipeline micro-chunk for a step of `tokens` prompt tokens over `stages` stages:
    /// about [`Self::micro_per_stage`] micro-chunks per stage, in 256-token steps, at least
    /// 2048 tokens and at most [`Self::micro`]. The pipeline fills and drains for about
    /// `stages - 1` micro-chunk times a step, so a mid-size prompt wants smaller ones and a
    /// long one the full size. Adapted from Strata-AC922's STRATA_PREFILL_ADAPT
    /// (eelgaev/Strata-AC922, 90cdb8b, MIT).
    pub fn micro_for(&self, tokens: usize, stages: usize) -> usize {
        if self.micro_per_stage <= 0.0 || stages < 2 {
            return self.micro;
        }
        let want = (tokens as f64 / (self.micro_per_stage as f64 * stages as f64)).ceil() as usize;
        want.next_multiple_of(256)
            .clamp(MIN_MICRO.min(self.micro), self.micro)
    }

    /// The micro-chunk for a step of `tokens` prompt tokens with [`Self::even`]: as many
    /// micro-chunks as [`Self::micro_for`]'s size needs, of about equal size (rounded up to
    /// whole KV blocks, at most that size). The executor cuts a step into full micro-chunks
    /// and the rest, and a short last micro-chunk still stages about every routed expert of
    /// its layers (a 123K prompt over 2 GPUs: 30 x 4096 tokens, then 312 tokens for ~0.6 s;
    /// equal ones read the same prompt in 31 rounds of ~4000 tokens). Builds on Strata-AC922's
    /// per-prompt chunk (STRATA_PREFILL_ADAPT, eelgaev/Strata-AC922 90cdb8b, MIT), whose last
    /// chunk is the rest as here by default.
    pub fn even_micro(&self, tokens: usize, stages: usize) -> usize {
        let cap = self.micro_for(tokens, stages);
        if cap == 0 || tokens <= cap {
            return cap;
        }
        let n = tokens.div_ceil(cap);
        tokens.div_ceil(n).next_multiple_of(EVEN_STEP).min(cap)
    }
}

impl LmConfig {
    /// Defaults for everything but the model.
    pub fn new(model_path: impl Into<std::path::PathBuf>, device: DeviceChoice) -> Self {
        Self {
            model_path: model_path.into(),
            mmproj: None,
            no_mmproj: false,
            mmproj_mode: MmprojMode::default(),
            chat_template_file: None,
            model_name: None,
            device,
            ctx_size: 8192,
            threads: 8,
            max_seqs: 16,
            max_batch_tokens: MAX_BATCH_TOKENS,
            prefill_slots: PREFILL_SLOTS,
            kv_cache_tokens: None,
            uma_free: UMA_HEADROOM,
            compute_headroom: COMPUTE_HEADROOM,
            compute_headroom_given: false,
            compute_headroom_auto: false,
            keep_vram_free: 0,
            auto_recover_memory: None,
            control_vector: None,
            kv_memory: KvMemory::Device,
            kv_host_tokens: None,
            kv_stage_tokens: 16384,
            kv_slots: KvSlots::Auto,
            kv_slot_stage_rows: KV_SLOT_STAGE_ROWS,
            conv_disk: None,
            conv_hydrate_budget: 256,
            conv_hydrate_tasks: 4,
            conv_hydrate_fan: false,
            kv_lend_dry: None,
            kv_tier_dry: None,
            prefix_cache_states: 8,
            prefix_cache_drop: DropRule::default(),
            prefix_cache_states_auto: false,
            prefix_cache_interval: 0,
            tokenizer_cache: TOKENIZER_CACHE,
            ring_checkpoints: None,
            ring_checkpoint_every: RING_CHECKPOINT_EVERY,
            ring_checkpoint_span: RING_CHECKPOINT_SPAN,
            ring_checkpoint_log: false,
            undeclared_tool_calls: false,
            tool_grammar: false,
            stop_on_reasoning_close: false,
            deterministic_gather: None,
            admit_gather: None,
            prefix_capture_cut: false,
            prefix_state_digests: false,
            max_waiting: 1024,
            scheduling: SchedulingPolicy::Fcfs,
            stream_thread_seqs: STREAM_THREAD_SEQS,
            kv_admission: KvAdmission::Reserve,
            slo: SloTargets::default(),
            spec: SpecConfig::default(),
            draft_vocab: 0,
            draft_vocab_list: None,
            draft_vocab_conv: 0,
            mtp_window: None,
            mtp_sparse_head: false,
            draft_head_type: Default::default(),
            use_ref: false,
            host_experts: false,
            hf_fp8: crate::hf::Fp8Mode::Raw,
            nvfp4_act: crate::model::core::Nvfp4Act::A8,
            fp8_act: crate::model::core::Fp8Act::A8,
            nvfp4_mm: crate::model::core::Nvfp4Mm::Auto,
            fp16: Default::default(),
            nvfp4_a4: crate::model::core::Nvfp4A4::Off,
            dense_fp8: false,
            dense_fp8_prompt: false,
            head_fp8: false,
            hc_fp8: false,
            dense_nvfp4: false,
            dense_int8: false,
            glm_hc_f32: false,
            residency: Default::default(),
            gpus: 1,
            tp: 1,
            first_gpu: 0,
            prefill_chunk: PREFILL_CHUNK,
            prefill_even: false,
            prompt_grid: 0,
            prompt_fold_min: None,
            prompt_steps_auto: false,
            prompt_first_cell: 0,
            prompt_shared_cell: 0,
            ring_step: None,
            pipeline_micro: PREFILL_CHUNK,
            pipeline_prompt: PIPELINE_PROMPT,
            pipeline_auto: false,
            layer_split: Vec::new(),
            attention: Default::default(),
            moe_kernel: Default::default(),
            ngram: Default::default(),
            split_batches: false,
            pipeline_groups: 0,
            pipeline_groups_auto: false,
            pipeline_min_group: DEFAULT_PIPELINE_MIN_GROUP,
            pipeline_mtp_split: false,
            split_last_extra: 0.0,
            node: None,
            tp_net: None,
            tp_per_gpu: false,
            tp_prefill: TpPrefill::Rows,
            tp_pair: None,
            tp_pair_head_split: false,
            glm_parallel_decode: false,
            pair_tp: false,
            glm_exchange_peer: Default::default(),
            glm_prompt_step: crate::model::glm5next::par::PROMPT_TOKENS,
            glm_expert_split: Default::default(),
            glm_expert_shares: Vec::new(),
            glm_parallel_mtp: false,
            glm_mtp_overlap_seqs: 1,
            glm_pair_balance: false,
            glm_prefetch_stats: false,
            glm_cross_balance: false,
            glm_prefetch: 0,
            glm_pair_split: false,
            expert_mv: true,
            qsa_scores_ggml: false,
            qsa_topk_ggml: false,
            qsa_topk_unfused: false,
            hc_post_norm_generic: false,
            keep_load_cache: false,
            glm_route_bias: 0.0,
            glm_prune: None,
            glm_loop: None,
            paged_prefill_m884: false,
            tu_attn_ffma: false,
            paged_quant_decode: false,
            paged_quant_prefill: false,
            long_prompts: LongPrompts::default(),
            swa_full: false,
            swa_ring: false,
            gemma4_compact_global_kv: false,
            ring_gather: false,
            cell_gather: false,
            cache_types: Default::default(),
            switches: Default::default(),
            grammar_threads: GRAMMAR_THREADS,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(transparent)]
    Gguf(#[from] crate::gguf::GgufError),
    #[error(transparent)]
    Tokenizer(#[from] crate::tokenizer::TokenizerError),
    #[error(transparent)]
    Template(#[from] crate::chat_template::ChatTemplateError),
    #[error(transparent)]
    Model(#[from] crate::model::core::ModelError),
    #[error(transparent)]
    Ggml(#[from] crate::ggml::GgmlError),
    #[error("{0}")]
    Device(String),
    /// The KV fit's: the context does not fit in GPU memory beside the weights (where a GPU
    /// vision tower can be the cause, [`LmEngine::load`] loads again with it on the CPU).
    #[error("{0}")]
    NoRoom(String),
}

impl LoadError {
    /// Whether a buffer (the weights', the KV cache's, a graph's) found no memory.
    fn is_alloc(&self) -> bool {
        use crate::ggml::GgmlError::Alloc;
        use crate::model::core::ModelError;
        matches!(
            self,
            Self::Ggml(Alloc { .. })
                | Self::Model(ModelError::Ggml(Alloc { .. }))
                | Self::Model(ModelError::Load(crate::weights::LoadError::Ggml(
                    Alloc { .. }
                )))
        )
    }
}

pub struct LmEngine {
    /// Build full ordering keys only for `--deterministic` waves.
    deterministic_waves: bool,
    info: ModelInfo,
    tokenizer: Arc<Tokenizer>,
    /// [`LmConfig::tokenizer_cache`]; `None`: off.
    recent: Option<Arc<RecentPrompts>>,
    /// `--mmproj`: what turns a request's images into tokens and rows.
    vision: Option<Arc<vision::Vision>>,
    template: Option<ChatTemplate>,
    chat_format: ChatFormat,
    /// How the template takes `reasoning_effort` ([`think_budget::Switch`]).
    effort_switch: think_budget::Switch,
    /// Whether the worker saves a state where a chat's latest user message starts
    /// ([`Self::message_start`]).
    saves_messages: bool,
    grammars: Mutex<GrammarCache>,
    /// `--undeclared-tool-calls call` (the strict-call grammar and the reply's parser).
    undeclared_tool_calls: bool,
    /// `--tool-grammar` ([`LmConfig::tool_grammar`]).
    tool_grammar: bool,
    ctx_size: usize,
    /// The KV pool's blocks and the drafts per verify step, as the worker's admission counts
    /// them ([`kv_fit`]): a request that can never fit is refused before it queues.
    kv_blocks: usize,
    spec_k: usize,
    max_waiting: usize,
    /// Requests submitted and not yet admitted.
    queued: Arc<AtomicUsize>,
    /// Admitted sequences not yet done (prefilling, decoding or preempted), the worker's
    /// [`stream::Outbox::live`].
    live: Arc<AtomicUsize>,
    stats: Arc<Mutex<EngineStats>>,
    /// The dashboard's slots view, written by the worker ([`super::slot_board`]).
    board: Arc<super::slot_board::SlotBoard>,
    /// `None` only while dropping.
    submit: Option<std::sync::mpsc::Sender<Job>>,
    /// Requests sent and taken in (`--pipeline-auto`'s steps end early when one waits).
    arrived: Arc<arrivals::Arrivals>,
    /// Requests being checked and tokenized ([`waves::gather_burst`]).
    coming: Arc<waves::Coming>,
    worker: Option<std::thread::JoinHandle<()>>,
    /// Why the worker thread ended, if it panicked ([`dead_thread`]).
    died: dead_thread::Died,
    #[cfg(test)]
    faults: Arc<nan_row::Faults>,
    /// `--tp 2` with one rank per GPU: what the ranks sum through, the worker's.
    pair: Option<std::sync::Weak<crate::model::core::pair::sum::PairSum>>,
    load_report: report::LoadReport,
    /// Decoding groups in flight, the default resolved ([`Self::pipeline_groups`]).
    pipeline_groups: usize,
    /// `--pipeline-mtp-split`'s measurements, shared with the worker (#765).
    split_probe: Option<Arc<Mutex<pipe_split::Probe>>>,
    /// The loaded control vector, as requests see it ([`steering`]).
    control_vector: Option<steering::Vector>,
    /// The conversation cold tier's handle, shared with the worker: `/health`'s counters.
    conv_tier: Option<conv_tier::ConvTier>,
    /// An automatic KV host tier's place in the process's plan (#1163): dropped after the
    /// worker (and the tier with it).
    _tier_plan: Option<host_tier::Reservation>,
    /// [`Engine::set_warming`], shared with the worker.
    warming: Arc<AtomicBool>,
    /// [`Engine::set_verify_warmup`], shared with the worker, and what [`Engine::verify_warmup`]
    /// asks for.
    verify_warming: Arc<AtomicBool>,
    verify_warmup: Option<super::VerifyWarmup>,
    /// [`Engine::refits_cache`]; [`Engine::refit_after_warmup`], shared with the worker.
    refits_cache: bool,
    refit_go: Arc<AtomicBool>,
}

impl Drop for LmEngine {
    /// Stops the worker and waits for it, so device memory is freed before the process exits
    /// (the CUDA runtime aborts if a backend is freed after it shut down).
    fn drop(&mut self) {
        self.submit.take();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

/// A tokenized request waiting for the worker.
struct Job {
    wave_key: Option<Box<waves::RequestKey>>,
    grammar: Option<crate::grammar::Grammar>,
    /// The call grammar of strict tools ([`LmEngine::compile_strict_tools`]).
    tool_grammar: Option<crate::grammar::Grammar>,
    /// `tool_choice` asks for a call ([`LmEngine::compile_required`]).
    first_call: Option<FirstCall>,
    prompt: Vec<u32>,
    /// Its tokens before the latest user message's text; 0 where nothing is saved there
    /// ([`LmEngine::message_start`]).
    message: usize,
    /// The prompt's images ([`vision`]).
    media: Option<Arc<Media>>,
    /// What the prefix cache knows the prompt by, when not its tokens ([`Seq::cache_key`]).
    key: Option<Vec<u32>>,
    /// Its control-vector setting.
    steering: steering::Steering,
    sampling: SamplingParams,
    max_tokens: u32,
    /// The request set no limit: `max_tokens` is the rest of the context, and its KV blocks grow
    /// with the reply ([`preempt`]).
    open_ended: bool,
    stop: Vec<String>,
    ignore_eos: bool,
    min_tokens: u32,
    /// Split reasoning, and whether the prompt already opened it; content trimming.
    start: ReplyStart,
    /// The request's thinking budget in reasoning tokens ([`think_budget`]).
    budget: Option<u32>,
    /// The request's tools, for the tool-call parser (none: no parsing).
    tools: Vec<super::Tool>,
    out: mpsc::UnboundedSender<TokenEvent>,
    cancel: CancellationToken,
    /// `GenerateRequest::scheduling`.
    sched: Scheduling,
    /// When `generate` queued it (its queue wait ends at admission).
    queued_at: Instant,
    /// The server's request number ([`crate::dashboard::hub::current_request`]), 0 without.
    request: u64,
    /// Held while the job waits; dropped when it is admitted or discarded.
    _queued: QueueSlot,
    /// The live cold-tier hydration ([`conv_tier::HydrateTask`]): spawned by the first
    /// `place()` that finds a plan, carried across its `Wait` retries, cleared when the
    /// extension lands or aborts. A job that dies parked keeps its uploaded blocks until
    /// the step-head sweep returns them.
    hydrate: Option<Arc<conv_tier::HydrateTask>>,
    /// Milliseconds this job spent parked waiting on its cold-tier hydration's uploads
    /// before admission (the revive part of its queue wait; the request-done line reports it).
    hydrate_ms: f64,
    /// When a revive-wait parked this job; flushed into `hydrate_ms` when it is placed.
    hydrating_since: Option<Instant>,
}

/// One place in the waiting queue; frees itself when dropped.
struct QueueSlot(Arc<AtomicUsize>);

impl Drop for QueueSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// VRAM the expert cache leaves beside the measured step compute buffers, for the steps that
/// need a little more than measured.
pub(crate) const COMPUTE_MARGIN: usize = 256 << 20;

/// The most tokens a step of a long prompt's lend takes on one GPU for a model whose routed
/// experts have no gate (NemoChonk): a 4,096-token step's buffer and ggml's scratch fit a
/// V100's lent cache (17K and 62K prompts at ~1,070 tok/s on one V100, no spill).
const GATELESS_LENT_STEP: usize = 4096;

/// [`GATELESS_LENT_STEP`] for each rank of a GPU pair (`--tp 2`, #1439), whose experts, and so
/// their buffers, are half as wide. On a V100 ggml's `mul_mat_id` launches a few kernels per
/// routed expert in such a step, a cost every rank pays for every layer whatever its rows:
/// bigger steps pay it less often. On two V100s a 34K prompt read at 1,213 tok/s in steps of
/// 4,096 tokens, 1,336 at 8,192 and 1,360 at 16,384, whose buffers (4.7 GiB) left part of the
/// KV pool's tail no VRAM.
const PAIR_LENT_STEP: usize = 8192;

/// [`LongPrompts::min_tokens`]' default on a pair's ranks. Below it a prompt reads the experts
/// its cache misses in place, over the host link, for every layer on both GPUs. On two V100s
/// (NemoChonk, two runs) borrowed from 512 tokens a 0.6K prompt read in 0.85 s instead of 1.0, a
/// 1K one in 1.35 instead of 1.55, a 1.7K one in 1.85 instead of 2.5.
const PAIR_LONG_PROMPT: usize = 512;

/// Shared memory ggml-cuda's `mul_mat_id` keeps a token of a step in: its MMQ and MMF paths
/// group the tokens by expert first (`mm_ids_helper`, 4 bytes a token) and abort when the
/// step's tokens do not fit what one block may opt into (#1430).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const MMID_BYTES_PER_TOKEN: usize = 4;

/// [`mmid_token_cap`] rounds down to whole multiples of this many tokens.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const MMID_CAP_STEP: usize = 1024;

/// The most tokens one ggml-cuda `mul_mat_id` takes on a GPU with `smem` bytes of opt-in
/// shared memory a block, in whole [`MMID_CAP_STEP`]s: 24,576 on an RTX 4090 or a GB10
/// (99 KiB) and on a V100 (96 KiB).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn mmid_token_cap(smem: usize) -> usize {
    smem / MMID_BYTES_PER_TOKEN / MMID_CAP_STEP * MMID_CAP_STEP
}

/// Steps whose graphs hand ggml's `mul_mat_id` at most `cap` tokens (#1430), for a model
/// with routed experts on it ([`crate::model::moe_ffn::ggml_layers`]). On one stage (a whole
/// step per graph): a long prompt's lent steps and the plain steps. Over several stages: the
/// pipeline micro-chunks and `--max-batch-tokens` (micro-chunks split a lone prompt only, so a
/// step of several prompts is one graph), and with `--pipeline-micro 0` (a plain step is one
/// graph) everything one stage caps. Only sizes over `cap` change. Whether anything changed.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn cap_mmid_steps(cfg: &mut LmConfig, stages: usize, cap: usize) -> bool {
    let sizes = |cfg: &LmConfig| {
        (
            cfg.long_prompts,
            cfg.max_batch_tokens,
            cfg.prefill_chunk,
            cfg.pipeline_micro,
        )
    };
    let before = sizes(cfg);
    cfg.max_batch_tokens = cfg.max_batch_tokens.min(cap);
    if stages > 1 {
        cfg.long_prompts.micro = cfg.long_prompts.micro.min(cap);
        cfg.pipeline_micro = cfg.pipeline_micro.min(cap);
    }
    if stages <= 1 || cfg.pipeline_micro == 0 {
        cfg.long_prompts.cap_lent_steps(cap);
        cfg.prefill_chunk = cfg.prefill_chunk.min(cap);
    }
    before != sizes(cfg)
}

/// [`cap_mmid_steps`]' `cap` for `layout`'s GPUs and the layers of `gguf` whose routed experts
/// run on ggml's `mul_mat_id` (how many): `None` without such layers or GPUs.
#[cfg(feature = "cuda")]
fn mmid_cap(cfg: &LmConfig, gguf: &GgufFile, layout: &layout::Layout) -> Option<(usize, usize)> {
    let smem = layout_gpus(layout)
        .filter_map(cuda_index)
        .map(crate::hw::per_device::smem_optin)
        .filter(|&s| s > 0)
        .min()?;
    let arch = gguf.architecture().unwrap_or_default();
    let own = crate::model::moe_ffn::own_expert_dispatch(&arch);
    let graph = cfg.moe_kernel == crate::model::core::MoeKernel::Graph;
    // (`--moe-low-bit`'s types which the fused op never takes on one of the GPUs stay there too.)
    let gpus: Vec<_> = match cfg.moe_kernel {
        crate::model::core::MoeKernel::Fused => Vec::new(),
        _ => layout_gpus(layout)
            .filter_map(cuda_index)
            .map(crate::hw::per_device::cc)
            .collect(),
    };
    let layers = crate::model::moe_ffn::ggml_layers(gguf, own, graph, &gpus).len();
    let cap = mmid_token_cap(smem as usize);
    (layers > 0 && cap > 0).then_some((cap, layers))
}

/// How long the engine idles before the expert cache takes back the VRAM a long prompt's lend
/// left without slots (#1194, [`Worker::recv_idle`]): back-to-back long prompts (a client's
/// next one within this) still find it lent.
const IDLE_REFILL_AFTER: std::time::Duration = std::time::Duration::from_secs(5);

/// Tokens of each GPU's KV pool that keep VRAM by default where `--kv-vmm-keep` is on by
/// default (a V100 layer split of 2 GPUs with the expert cache, #814).
const KV_VMM_KEEP_DEFAULT: usize = 32768;

/// How often the worker refreshes [`EngineStats`]' expert cache counters (the interactive
/// status line redraws every 350 ms).
const EXPERT_STATS_EVERY: std::time::Duration = std::time::Duration::from_millis(250);

/// VRAM per GPU the tensor-parallel cache fit keeps free beyond the measured compute buffers,
/// for what grows outside them (ggml's CUDA pools, NCCL's and the meta backend's staging):
/// 512 MiB, and 128 MiB more per 1024 tokens of `--max-batch-tokens` past the first 1024.
/// Measured on Gemma 4 31B over two V100s: at 1024 tokens the peak left ~550 MiB of the 512 MiB
/// margin free; at 4096 (four 8K prompts at once) ~350 MiB.
fn tp_margin(max_batch_tokens: usize) -> usize {
    (512 << 20) + (max_batch_tokens.saturating_sub(1024) >> 10) * (128 << 20)
}

/// Tensor parallelism's cache sizing, as llama.cpp's graph reserve: measure the compute
/// buffers of the steps the engine keeps graphs of (on a meta backend the graphs of a kind
/// share one buffer: the mixed steps, i.e. prompt chunks, verify batches or both batched
/// together; the decode batches; with `mtp`, the MTP head's passes), all on each GPU at once,
/// and give the KV cache what is left on the fullest GPU, minus a margin ([`tp_margin`]). The
/// cache is sized for steps that gather no more keys than one sequence at the full context (the
/// executor's gather budget splits the others), so the steps measured are the corners of that
/// budget; what the cache then leaves free widens the budget ([`fit::wide_budgets`], measured
/// too), up to every sequence in one step. Nothing then allocates while serving except within
/// those buffers. A context that does not fit is an
/// error naming what it needs and the largest one whose own buffers leave room for its cache
/// ([`fit::fit_context`]); `native`: the context is the model's own (no --ctx-size).
/// `image_step`: the tokens of the largest image that runs whole (0: none), whose step is
/// measured too; `step_room`: set to the step buffers' room as planned.
/// Returns the KV blocks.
#[allow(clippy::too_many_arguments)]
fn fit_tp_cache(
    exec: &mut Executor,
    layout: &layout::Layout,
    cfg: &mut LmConfig,
    sched: fit::Sched,
    mtp: bool,
    native: bool,
    tier: TpTier,
    vision_scratch: usize,
    image_step: usize,
    step_room: &mut Option<image_room::StepRoom>,
) -> Result<(usize, usize), LoadError> {
    // The GPU tower's largest image (#1217) runs on the first GPU beside the steps: its scratch
    // stays free (on every GPU, as the cache splits evenly; 0 without a GPU tower, or where it
    // takes what is free when it comes: `image_room::scratch_held`).
    // `--keep-vram-free` stays free on every GPU beside them.
    let margin = tp_margin(sched.max_batch) + vision_scratch + cfg.keep_vram_free;
    let spec_k = sched.spec_k;
    let err = |what: String| {
        move |e: crate::model::core::ModelError| {
            LoadError::Device(format!("cannot build {what}: {e}"))
        }
    };
    // The rings (if any) are allocated already, beside the probe's one block.
    let per = exec.kv_block_bytes();
    let mut last = [0usize; 4];
    let asked = cfg.ctx_size;
    // The compute buffers measured at the asked context (for the error if it does not fit).
    let mut at_asked = 0;
    // Free bytes per GPU now, with the probe cache allocated.
    let free = layout.free_for_split(0, 0) / layout.tp_devices.len().max(1);
    // TurboQuant caches are read in place (#1538): no gather budget, so the steps measured are
    // those of every sequence at the full context, with block tables of that width.
    let paged = exec.paged();
    let budget =
        |ctx: usize| fit::budget(ctx, spec_k) * if paged { sched.max_seqs.max(1) } else { 1 };
    // `keys`: the gather budget of the steps measured (sequence slots gather nothing).
    let measure_steps = |exec: &mut Executor,
                         ctx: usize,
                         keys: usize|
     -> Result<[usize; 4], LoadError> {
        // A meta buffer keeps the per-device views that graphs make of its tensors (the
        // cache's) until a compute rotates them out; allocating graph after graph without
        // computing would fill its room for them (a ggml abort). Each measurement starts on
        // a fresh one-block probe cache. With sequence slots, every graph does, on one that
        // holds the span the slot views read (attention pads it to 256 keys): each graph
        // views the cache per sequence and layer.
        let slots = exec.kv_slot_blocks() > 0;
        // With slot prompt copies on (#1153, `fit_tp_slots`), only the buffers of the steps
        // that make them: when decode and verify steps and drafts have too few rows.
        let prompts_only = exec.kv_slot_stage().0 > spec_k + 1;
        let probe = if slots {
            (ctx + spec_k).next_multiple_of(256).div_ceil(KV_BLOCK) + 1
        } else {
            1
        };
        let fresh = |exec: &mut Executor| {
            exec.resize_kv(probe)
                .map_err(|e| LoadError::Device(format!("cannot allocate the probe KV cache: {e}")))
        };
        if !paged {
            fresh(exec)?;
        }
        // In slots nothing is gathered: decode steps and drafts with every sequence at the
        // full context.
        let c = if slots {
            fit::slot_corners(&sched, ctx)
        } else {
            fit::corners_within(&sched, ctx, keys)
        };
        let mut most = |steps: &[Vec<crate::model::core::StepPart>]| -> Result<usize, LoadError> {
            let mut most = 0;
            for parts in steps {
                if slots {
                    fresh(exec)?;
                }
                most = most.max(
                    exec.measure_groups(parts)
                        .map_err(err(format!("a step of {parts:?} at context {ctx}")))?[0],
                );
            }
            Ok(most)
        };
        // A meta backend keeps the graphs of each kind in one shared buffer, grown to the
        // largest: the mixed ones in one, the decode ones in another.
        let mixed = most(&c.mixed)?;
        let decode = if prompts_only { 0 } else { most(&c.decode)? };
        // The MTP head's passes: drafts (one token per sequence); a head with its own cache
        // also takes in what the target ran (up to a piece of a prompt, or a verify's rows).
        let (mtp_decode, mtp_mixed) = if mtp && spec_k > 0 {
            let mut d = 0;
            for &(n, span) in c.drafts.iter().filter(|_| !prompts_only) {
                if slots {
                    fresh(exec)?;
                }
                d = d.max(
                    exec.measure_mtp(n, 1, span.saturating_sub(1))
                        .map_err(err(format!("a {n}-sequence MTP pass")))?,
                );
            }
            let m = if exec.mtp_shares_kv() {
                0
            } else {
                let chunk = sched.chunk.min(sched.max_batch).max(1);
                let piece = exec
                    .measure_mtp(1, spec::TAKE_IN_PIECE.min(chunk), ctx.saturating_sub(chunk))
                    .map_err(err("an MTP take-in piece".into()))?;
                let (n, span) = c.drafts[0];
                let n_tok = spec::TAKE_IN_TAIL + spec_k + 1;
                let rows = exec
                    .measure_mtp(n, n_tok, span.saturating_sub(n_tok))
                    .map_err(err("an MTP take-in batch".into()))?;
                piece.max(rows)
            };
            (d, m)
        } else {
            (0, 0)
        };
        tracing::debug!(
            ctx,
            mixed_mib = mixed >> 20,
            decode_mib = decode >> 20,
            mtp_decode_mib = mtp_decode >> 20,
            mtp_mixed_mib = mtp_mixed >> 20,
            keys,
            "tensor-parallel compute buffers measured"
        );
        Ok([mixed, decode, mtp_decode, mtp_mixed])
    };
    let measure_keys = |exec: &mut Executor, ctx: usize, keys: usize| {
        if !paged {
            return measure_steps(exec, ctx, keys);
        }
        // The probe cache first: it clamps the tables' width.
        exec.resize_kv(1)
            .map_err(|e| LoadError::Device(format!("cannot allocate the probe KV cache: {e}")))?;
        exec.measuring_seq_tokens(fit::widest(&sched, ctx), |exec| {
            measure_steps(exec, ctx, keys)
        })
    };
    let measure_raw = |exec: &mut Executor, ctx: usize| measure_keys(exec, ctx, budget(ctx));
    // The buffers grow about linearly with the context: from two small measurements, a
    // context whose buffers alone would not fit is never measured (allocating them would abort
    // in ggml's meta backend).
    let (c0, c1) = (asked.min(2048), asked.min(4096));
    let line = |exec: &mut Executor, (c0, c1): (usize, usize)| -> Result<Line, LoadError> {
        let first = measure_raw(exec, c0)?;
        let small = first.iter().sum::<usize>();
        if c1 <= c0 {
            return Ok((small, 0.0, first, [0.0; 4]));
        }
        let second = measure_raw(exec, c1)?;
        let grow = |a: usize, b: usize| b.saturating_sub(a) as f64 / (c1 - c0) as f64;
        let slope = grow(small, second.iter().sum());
        let slopes = std::array::from_fn(|i| grow(first[i], second[i]));
        Ok((small, slope, second, slopes))
    };
    let (small, slope, ..) = line(exec, (c0, c1))?;
    let estimate = |ctx: usize| small + (slope * ctx.saturating_sub(c0) as f64) as usize;
    let ctx_blocks = (asked + spec_k).div_ceil(KV_BLOCK);
    let want = sched.max_seqs.max(1) * ctx_blocks;
    // Per-sequence slots: attention reads each sequence's slot in place, so the compute
    // buffers no longer hold a gathered copy of its context.
    let slots = match cfg.kv_slots {
        KvSlots::Off => false,
        // Read in place wherever the blocks are.
        _ if paged => false,
        _ if !exec.reads_kv_slots() => {
            if cfg.kv_slots == KvSlots::On {
                tracing::warn!("--kv-slots on: this model's attention does not read slots");
            }
            false
        }
        KvSlots::On => true,
        KvSlots::Auto => {
            !matches!(tier, TpTier::Off)
                && layout.free_for_split(0, estimate(asked) + margin) / per.max(1) < want
        }
    };
    if slots {
        // Measured past the sliding layers' windows: their rings' reads stop growing there,
        // and only the masks still grow with the context (decode steps and drafts with every
        // sequence at that span, `fit::slot_corners`).
        let at = (asked.min(16384), asked.min(32768));
        let images = (image_step, step_room);
        return fit_tp_slots(exec, layout, cfg, sched, tier, margin, at, images, |exec| {
            line(exec, at)
        });
    }
    // The contexts measured: each one's buffers, and what of the largest image's step it leaves
    // no room for.
    let mut tried: Vec<(usize, [usize; 4], usize)> = Vec::new();
    let mut measure = |ctx: usize| -> Result<usize, LoadError> {
        let compute = if estimate(ctx) + margin > free {
            tracing::debug!(
                ctx,
                estimate_mib = estimate(ctx) >> 20,
                "tensor-parallel compute buffers estimated (too big to measure)"
            );
            estimate(ctx)
        } else {
            let mut m = measure_raw(exec, ctx)?;
            let mut short = 0;
            // An image's step (#1488; slots plan it apart), as far as the context fits beside it.
            if image_step > 0 {
                let parts = fit::image_step(&sched, ctx, image_step, Executor::gather_span(1));
                let image = exec
                    .measuring_seq_tokens(fit::widest(&sched, ctx), |exec| exec.plan_groups(&parts))
                    .map_err(err(format!("an image's step at context {ctx}")))?;
                let n_dev = layout.tp_devices.len().max(1);
                let kv = ((ctx + spec_k).div_ceil(KV_BLOCK) * per).div_ceil(n_dev);
                let extra = image.saturating_sub(m[0]);
                let compute = m.iter().sum::<usize>() + margin;
                // Free as the fit reads it next: an older figure a few MiB higher would hold
                // more than there is and turn the context down.
                let now = layout.free_for_split(0, 0) / n_dev;
                let held = image_room::image_held(extra, now, compute, kv);
                short = extra - held;
                m[0] += held;
            }
            tried.push((ctx, m, short));
            m.iter().sum()
        };
        if ctx == asked {
            at_asked = compute;
        }
        Ok(compute + margin)
    };
    // A host tier (#317): the asked context stays, its cache takes the room the compute
    // buffers leave on the GPUs and the tier the rest.
    let mut host = 0;
    let mut tiered = None;
    if !matches!(tier, TpTier::Off) {
        let compute = measure(asked)?;
        // `--kv-cache-tokens` with a tier: the blocks kept in the GPUs, as without --tp.
        let device = (layout.free_for_split(0, compute) / per.max(1))
            .min(want)
            .min(
                cfg.kv_cache_tokens
                    .map_or(usize::MAX, |t| t.div_ceil(KV_BLOCK)),
            );
        host = match &tier {
            TpTier::Blocks(h) => *h,
            TpTier::Auto(nodes) => {
                host_tier::auto_host_blocks(device, ctx_blocks, want, device, nodes)
                    .map_err(LoadError::Device)?
            }
            TpTier::Off => 0,
        };
        if host > 0 {
            if device == 0 || device + host < ctx_blocks {
                return Err(LoadError::NoRoom(format!(
                    "--kv-host-tokens {}: with the {} tokens the GPUs hold next to {} MiB of \
                     compute buffers per GPU, that is short of the {asked}-token context",
                    host * KV_BLOCK,
                    device * KV_BLOCK,
                    compute >> 20
                )));
            }
            tiered = Some(fit::Fitted {
                ctx: asked,
                n_blocks: device,
                compute,
            });
        }
    }
    let fitted = match tiered {
        Some(f) => Ok(f),
        None => fit::fit_context(
            asked,
            spec_k,
            sched.max_seqs,
            per,
            |compute| layout.free_for_split(0, compute),
            measure,
        ),
    }
    .map_err(tp_fit_error)?;
    if fitted.ctx < asked {
        // Never lowered silently: say what the asked context needs and what fits. No room, so
        // a GPU vision tower on the first GPU can move to the CPU and retry (#1217).
        let n_dev = layout.tp_devices.len().max(1);
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        let kv = per * (asked + spec_k).div_ceil(KV_BLOCK) / n_dev;
        let what = if native {
            format!("the model's native context of {asked} tokens")
        } else {
            format!("a {asked}-token context")
        };
        return Err(LoadError::NoRoom(format!(
            "{what} does not fit on {n_dev} GPUs: per GPU it needs {:.1} GiB of KV cache and \
             {:.1} GiB of compute buffers (and a {:.1} GiB margin), next to {:.1} GiB free. \
             The largest context that fits is {}. Options: --ctx-size {} (or less); {}more \
             GPUs (--tp); a host-memory KV tier (--kv-host-tokens)",
            gib(kv),
            gib(at_asked),
            gib(margin),
            gib(free),
            fitted.ctx,
            fitted.ctx,
            quantized_option(exec.kv_types()),
        )));
    }
    let n_blocks = fitted.n_blocks;
    cfg.ctx_size = fitted.ctx;
    // The search may have ended on a context that did not fit.
    let mut image_short = 0;
    if let Some(&(_, m, short)) = tried.iter().rfind(|t| t.0 == fitted.ctx) {
        (last, image_short) = (m, short);
    }
    if image_short > 0 {
        tracing::warn!(
            ctx_size = fitted.ctx,
            short_mib = image_short >> 20,
            "the largest image's step does not fit in GPU memory beside this context: such a \
             step then takes host memory too (slower)"
        );
    }
    // One sequence's span per step is what the cache was sized beside. Several long sequences
    // over it run as several steps, each reading all the weights: where the cache leaves room,
    // steps gather more, up to all sequences' spans. The cache and the context stay as fitted.
    let mut keys = if paged { 0 } else { budget(cfg.ctx_size) };
    let mut compute = fitted.compute;
    if host == 0 && !paged {
        for wide in fit::wide_budgets(&sched, cfg.ctx_size, n_blocks) {
            // Too big to allocate even without the cache: never measured (see above).
            if estimate(wide) + margin > free {
                continue;
            }
            // Only a wider step is lost where one can't be measured: the cache is fitted already.
            let m = match measure_keys(exec, cfg.ctx_size, wide) {
                // The room held for an image's step stays.
                Ok([mixed, rest @ ..]) => [mixed.max(last[0]), rest[0], rest[1], rest[2]],
                Err(e) => {
                    tracing::warn!(keys = wide, "steps that gather more not measured: {e}");
                    continue;
                }
            };
            let with = m.iter().sum::<usize>() + margin;
            if layout.free_for_split(0, with) / per.max(1) >= n_blocks {
                (keys, compute, last) = (wide, with, m);
                break;
            }
        }
    }
    exec.resize_kv(n_blocks)
        .map_err(|e| LoadError::Device(format!("cannot allocate {n_blocks} KV blocks: {e}")))?;
    exec.set_max_seq_tokens(cfg.ctx_size + spec_k);
    // What the buffers were measured for.
    exec.set_gather_budget(keys);
    let least_free = layout
        .tp_devices
        .iter()
        .map(|d| d.memory().0)
        .min()
        .unwrap_or(0);
    let [mixed, decode, mtp_decode, mtp_mixed] = last;
    *step_room = Some(image_room::StepRoom {
        compute: compute.saturating_sub(margin),
        mixed,
        image: None,
        copies: None,
        given: 0,
    });
    tracing::info!(
        ctx_size = cfg.ctx_size,
        kv_cache_tokens = n_blocks * KV_BLOCK,
        sequences_at_full_context = n_blocks / (cfg.ctx_size + spec_k).div_ceil(KV_BLOCK).max(1),
        mixed_mib = mixed >> 20,
        decode_mib = decode >> 20,
        mtp_decode_mib = mtp_decode >> 20,
        mtp_mixed_mib = mtp_mixed >> 20,
        headroom_mib = least_free.saturating_sub(compute - margin) >> 20,
        step_gathers_tokens = keys,
        gpus = layout.tp_devices.len().max(1),
        host_tier_tokens = host * KV_BLOCK,
        "tensor-parallel cache fitted"
    );
    Ok((n_blocks, host))
}

/// Tensor-parallel compute buffers measured at two contexts `c0 < c1`: their sum at `c0`, its
/// growth per position, the buffers (mixed, decode, MTP decode, MTP mixed) at `c1`, and each
/// one's growth per position.
type Line = (usize, f64, [usize; 4], [f64; 4]);

/// [`fit_tp_cache`] with per-sequence slots ([`KvSlots`]): each of `max_seqs` sequences gets a
/// slot of the asked context (rounded up to 64 blocks, a whole number of the tier's mapping
/// granules), its first blocks in VRAM, as many as the room the compute buffers leave allows
/// (`--kv-cache-tokens` caps it), and the rest in the host tier. The buffers are measured by
/// `line` at two lengths past the rings' saturation (a probe cache of the asked context could
/// not be allocated) and extended to the asked context; they hardly grow with it (the mask's).
#[allow(clippy::too_many_arguments)]
fn fit_tp_slots(
    exec: &mut Executor,
    layout: &layout::Layout,
    cfg: &mut LmConfig,
    sched: fit::Sched,
    tier: TpTier,
    margin: usize,
    (c0, c1): (usize, usize),
    (image_step, step_room): (usize, &mut Option<image_room::StepRoom>),
    mut line: impl FnMut(&mut Executor) -> Result<Line, LoadError>,
) -> Result<(usize, usize), LoadError> {
    const ROUND: usize = 64;
    let spec_k = sched.spec_k;
    let asked = cfg.ctx_size;
    let n_seqs = sched.max_seqs.max(1);
    let slot_blocks = (asked + spec_k).div_ceil(KV_BLOCK).next_multiple_of(ROUND);
    exec.set_kv_slot_blocks(slot_blocks);
    let (small, slope, last, slopes) = line(exec)?;
    let compute = small + (slope * asked.saturating_sub(c0) as f64) as usize;
    // The largest image's step (#1488), at the same two contexts, the others' slots as full.
    let image = if image_step > 0 {
        let mut at = |ctx: usize| -> Result<(usize, usize), LoadError> {
            let probe = (ctx + spec_k).next_multiple_of(256).div_ceil(KV_BLOCK) + 1;
            exec.resize_kv(probe).map_err(|e| {
                LoadError::Device(format!("cannot allocate the probe KV cache: {e}"))
            })?;
            let parts = fit::image_step(&sched, ctx, image_step, ctx);
            // Planned, not allocated: a server whose text fits starts, and such a step takes
            // host memory where VRAM is short.
            let bytes = exec.plan_groups(&parts).map_err(|e| {
                LoadError::Device(format!(
                    "cannot build an image's step at context {ctx}: {e}"
                ))
            })?;
            Ok((ctx, bytes))
        };
        let first = at(c0)?;
        let second = if c1 > c0 { at(c1)? } else { first };
        Some(image_room::ImageLine::through(first, second))
    } else {
        None
    };
    let mut steps = image_room::StepRoom {
        compute,
        mixed: last[0] + (slopes[0] * asked.saturating_sub(c1) as f64) as usize,
        image,
        copies: None,
        given: 0,
    };
    // What an image at the end of the context takes past the buffers planned: slots that share
    // VRAM give it up when such an image comes, any others leave it free.
    let image_extra = steps.extra(&[asked], false);
    // Prompt steps' copies of their spans (#1153): measured again with them, they are made
    // only up to the span whose buffers with them take no more than these buffers sized for
    // the asked context, so they never take room from the cache or the rings. Switched on
    // with the slots' VRAM part (`LmEngine::load`).
    let mut upto = 0;
    if cfg.kv_slot_stage_rows > 0 && c1 > c0 {
        exec.set_kv_slot_stage(cfg.kv_slot_stage_rows, 0, usize::MAX);
        let (_, _, with, with_slopes) = line(exec)?;
        // Every buffer measured again: the mixed steps' and the MTP head's take-ins, and the
        // decode steps' and drafts' when they have as many rows.
        let c = (c0, c1);
        let span =
            |i: usize| slot_stage_span((last[i], slopes[i]), (with[i], with_slopes[i]), c, asked);
        upto = (0..4).filter(|&i| with[i] > 0).map(span).min().unwrap_or(0);
        // #1409: longer spans are copied too, into room the slots' shared chunks give up while
        // such a prompt is read ([`Worker::make_copy_room`]).
        let grown = |b: usize, s: f64| b + (s * asked.saturating_sub(c1) as f64) as usize;
        // Not where decode steps (one row) copy too: their graphs outlive the prompt, and the
        // room would not come back.
        let prompts_only = cfg.kv_slot_stage_rows > 1;
        steps.copies = (prompts_only && upto > 0 && upto < asked).then(|| image_room::CopyRoom {
            with: std::array::from_fn(|i| {
                (with[i] > 0).then(|| {
                    let far = grown(with[i], with_slopes[i]);
                    image_room::ImageLine::through((c1, with[i]), (asked, far))
                })
            }),
            planned: std::array::from_fn(|i| grown(last[i], slopes[i])),
            upto,
        });
    }
    exec.set_kv_slot_stage(0, 0, upto);
    let per = exec.kv_block_bytes().max(1);
    let most = cfg
        .kv_cache_tokens
        .map_or(usize::MAX, |t| t.div_ceil(KV_BLOCK));
    let shares = lend_fits(exec, layout);
    let room = |more: usize| (layout.free_for_split(0, compute + margin + more) / per).min(most);
    // Every slot in VRAM, with an image's room beside them: nothing to share. Else slots that
    // can share take that room too.
    let tiered = !matches!(tier, TpTier::Off);
    let device_for = |all: usize| {
        let fits = (room(image_extra), room(0));
        image_room::slots_beside_image(fits, all, shares, tiered)
    };
    let all = n_seqs * slot_blocks;
    let (mut device, mut image_free) = device_for(all);
    // A spilled decode state (#1131) kept the load's reserve free, short of these buffers: its
    // rings take less VRAM, the buffers all they need; the slots then live in the host tier.
    let was_spilled = device / n_seqs < ROUND && exec.kv_spilled(0);
    let mut spilled = was_spilled;
    if was_spilled {
        let probe = |exec: &mut Executor| {
            exec.resize_kv(1)
                .map_err(|e| LoadError::Device(format!("cannot allocate the probe KV cache: {e}")))
        };
        let respill = |exec: &mut Executor, keep: usize| -> Result<(), LoadError> {
            if respill_tp(exec, layout, keep).map_err(LoadError::Device)? {
                probe(exec)?;
            }
            Ok(())
        };
        respill(exec, compute + margin)?;
        // The load's reserve may be more than the buffers take: rings that fit beside these
        // are plain VRAM again, and the slots share what they leave (#1488).
        spilled = !(shares && image_room::rings_fit(room(0), ROUND));
        if spilled {
            // Nothing the slots could give up: an image's room stays free too.
            if image_extra > 0 {
                respill(exec, compute + margin + image_extra)?;
            }
            (device, image_free) = (room(image_extra), true);
            if !image_room::rings_fit(device, ROUND) {
                tracing::warn!(
                    keep_mib = (compute + margin + image_extra) >> 20,
                    "the sliding-window rings leave no GPU memory beside the step buffers: what \
                     does not fit of them and the chats' whole history go to pinned host memory, \
                     read over the link (slower decode); fewer --max-seqs keep them in VRAM"
                );
            }
        } else {
            exec.clear_kv_spill(0);
            probe(exec)?;
            (device, image_free) = device_for(all);
            tracing::info!(
                history_tokens = device * KV_BLOCK,
                "the sliding-window rings fit in GPU memory beside the measured step buffers: \
                 the chats' history takes what they leave"
            );
        }
    }
    // #1159: where the slots do not all fit, the VRAM is not split into a fixed share per slot
    // (idle slots' shares left empty while a long sequence reads most of its context over the
    // link): the slots share it in whole chunks, the running sequences' first, idle warm ones
    // giving theirs up to the host tier. Only where blocks live changes, never what is read.
    let (hbm_slot, lend) =
        image_room::slot_share(device, n_seqs, slot_blocks, ROUND, spilled, shares);
    exec.set_kv_slot_lend(lend, compute + margin);
    // #1523: with file cache in the GPUs' memory the slots may share VRAM later, when it is gone
    // ([`Worker::image_chunks_back`]): backed as they fill, as slots that share are.
    let cache = if lend == 0 && hbm_slot == 0 && shares {
        gpu_page_cache(&layout.tp_devices)
    } else {
        0
    };
    exec.set_kv_slot_cache(cache);
    let waits = cache > 0;
    if lend == 0 {
        // The image's room is free already, or its step takes host memory.
        steps.image = None;
        steps.copies = None;
        if image_free {
            steps.compute += image_extra;
        } else if image_extra > 0 {
            tracing::warn!(
                image_mib = image_extra >> 20,
                "no room in GPU memory for an image at the end of the context: its step then \
                 takes host memory too (slower); a shorter --ctx-size leaves it enough"
            );
        }
    } else if lend * per / layout.tp_devices.len().max(1) < image_extra {
        tracing::warn!(
            image_mib = image_extra >> 20,
            history_tokens = lend * KV_BLOCK,
            "an image at the end of the context needs more GPU memory than the chats' history \
             can give up: its step then takes host memory too (slower); a shorter --ctx-size \
             leaves it enough"
        );
    }
    *step_room = Some(steps);
    let n_blocks = n_seqs * slot_blocks;
    let dev = n_seqs * hbm_slot;
    let host = n_blocks - dev;
    let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
    let n_dev = layout.tp_devices.len().max(1);
    let auto = matches!(tier, TpTier::Auto(_));
    if hbm_slot == 0 && lend == 0 && !image_room::host_only(auto, was_spilled, image_step) {
        return Err(LoadError::NoRoom(format!(
            "--kv-slots: no room for {ROUND} blocks of KV cache per sequence on the GPUs next to \
             {:.1} GiB of compute buffers per GPU; lower --max-seqs{}",
            gib(compute),
            (crate::hw::numa::page_cache_note(&gpu_page_caches(&layout.tp_devices)))
                .map_or(String::new(), |n| format!(". Now {n}"))
        )));
    }
    if host > 0 {
        match &tier {
            TpTier::Off => {
                return Err(LoadError::NoRoom(format!(
                    "--kv-slots: {n_seqs} slots of {} tokens need {:.1} GiB of KV cache per GPU, \
                     the GPUs have room for {:.1} GiB, and there is no host tier \
                     (--kv-host-tokens 0 or --kv-cache-tokens without it); lower --ctx-size or \
                     --max-seqs",
                    slot_blocks * KV_BLOCK,
                    gib(n_blocks * per / n_dev),
                    gib(device * per / n_dev),
                )));
            }
            TpTier::Auto(nodes) => {
                // One slot's context on the host at least; past what the budgets for a tier
                // pinned at load hold, or with shared VRAM chunks, the slots' host blocks are
                // backed as they fill (#1131), from the looser budgets of such tiers (#1163).
                let lazy = lend > 0 || waits || host_tier::budget_blocks(nodes) < host;
                let lazy_nodes: Vec<host_tier::Node>;
                let nodes = if lazy {
                    lazy_nodes = nodes.iter().map(|n| n.backed_as_filled()).collect();
                    &lazy_nodes
                } else {
                    nodes
                };
                let held = host_tier::auto_host_blocks(
                    hbm_slot,
                    slot_blocks,
                    host + hbm_slot,
                    hbm_slot,
                    nodes,
                )
                .map_err(LoadError::Device)?;
                // Every slot backed (`held` = `host`) needs no room past the slots' chunks.
                if held < host || (lazy && lend == 0) {
                    let cap = lazy_slot_cap(held, n_seqs);
                    if held < host && cap < slot_blocks {
                        return Err(LoadError::Device(format!(
                            "--kv-slots: the host has room for {} tokens of KV cache past the \
                             GPUs ({}), short of one {}-token context besides the {n_seqs} \
                             sequences' backing; lower --ctx-size or --max-seqs",
                            held * KV_BLOCK,
                            host_tier::room_note(nodes),
                            slot_blocks * KV_BLOCK
                        )));
                    }
                    exec.set_kv_slot_host_budget(Some(held));
                }
            }
            // Given: the slots, not the flag, size it.
            TpTier::Blocks(_) => {}
        }
    }
    // Shared: their VRAM held as the slots' would be until the tier takes it.
    let held = if lend > 0 { lend } else { dev };
    exec.resize_kv(held.max(1))
        .map_err(|e| LoadError::Device(format!("cannot allocate {held} KV blocks: {e}")))?;
    exec.set_max_seq_tokens(asked + spec_k);
    // Nothing is gathered.
    exec.set_gather_budget(0);
    let [mixed, decode, mtp_decode, mtp_mixed] = last;
    tracing::info!(
        ctx_size = asked,
        slots = n_seqs,
        slot_tokens = slot_blocks * KV_BLOCK,
        device_tokens_per_slot = hbm_slot * KV_BLOCK,
        shared_device_tokens = lend * KV_BLOCK,
        mixed_mib = mixed >> 20,
        decode_mib = decode >> 20,
        mtp_decode_mib = mtp_decode >> 20,
        mtp_mixed_mib = mtp_mixed >> 20,
        compute_estimate_mib = compute >> 20,
        deepest_image_extra_mib = image_extra >> 20,
        prompt_copy_tokens = exec.kv_slot_stage().2,
        gpus = n_dev,
        host_tier_tokens = host * KV_BLOCK,
        host_backed_tokens = exec.kv_slot_host_budget().unwrap_or(host) * KV_BLOCK,
        "tensor-parallel cache fitted in per-sequence slots"
    );
    Ok((dev, host))
}

/// The page cache in the memory of `gpus`, as `(node, bytes)`, of nodes with 64 MiB or more:
/// asked only at a load and when memory ran short (#1523). Empty where GPU memory is no NUMA
/// node.
fn gpu_page_caches(gpus: &[crate::ggml::Device]) -> Vec<(u32, u64)> {
    let nodes: Vec<u32> = (gpus.iter())
        .filter_map(|d| crate::hw::numa::gpu_memory_node(&gpu_bus_id(*d)?))
        .collect();
    if nodes.is_empty() {
        return Vec::new();
    }
    let mut cache = crate::hw::numa::Topology::detect()
        .map(|t| crate::hw::numa::memory_only_page_cache(&t, 64 << 20))
        .unwrap_or_default();
    cache.retain(|(n, _)| nodes.contains(n));
    cache
}

/// The PCI address of `dev`; `None` for no CUDA device.
fn gpu_bus_id(dev: crate::ggml::Device) -> Option<String> {
    #[cfg(feature = "cuda")]
    return crate::residency::cuda::bus_id(cuda_index(dev)?);
    #[cfg(not(feature = "cuda"))]
    {
        let _ = dev;
        None
    }
}

/// The most page cache on one of `gpus` ([`gpu_page_caches`]).
fn gpu_page_cache(gpus: &[crate::ggml::Device]) -> usize {
    let most = gpu_page_caches(gpus).into_iter().map(|(_, b)| b).max();
    most.map_or(0, |b| usize::try_from(b).unwrap_or(usize::MAX))
}

/// Whether the sequence slots of a tensor-parallel cache can share VRAM in chunks (#1159):
/// every cache tensor's chunk of [`LAZY_CHUNK_BLOCKS`] blocks on each GPU (its heads split
/// evenly) is whole mapping granules (a q8_0 row's 17/16 of a power of two is not).
#[cfg(feature = "cuda")]
fn lend_fits(exec: &Executor, layout: &layout::Layout) -> bool {
    let n = layout.tp_devices.len().max(1);
    let Some(gran) = layout
        .tp_devices
        .first()
        .and_then(|d| cuda_index(*d))
        .and_then(crate::residency::cuda::tp_tier_granularity)
    else {
        return false;
    };
    let rows = LAZY_CHUNK_BLOCKS * KV_BLOCK;
    let bytes = exec.kv_cell_tensor_bytes();
    !bytes.is_empty()
        && bytes
            .iter()
            .all(|&b| b % n == 0 && (b / n * rows) % gran == 0)
}

#[cfg(not(feature = "cuda"))]
fn lend_fits(_: &Executor, _: &layout::Layout) -> bool {
    false
}

/// A tensor-parallel cache's host tier (#317), for [`fit_tp_cache`].
enum TpTier {
    /// None: the cache is what the GPUs hold.
    Off,
    /// `--kv-host-tokens`, in blocks.
    Blocks(usize),
    /// Automatic: only when one context does not fit in the GPUs, sized as
    /// [`host_tier::auto_host_blocks`] does on these nodes.
    Auto(Vec<host_tier::Node>),
}

/// The tier [`fit_tp_cache`] may give a tensor-parallel cache of `block_bytes` per block (over
/// all the GPUs): as given, or automatic where every GPU's driver maps host NUMA memory, from
/// the budgets `owner` shares with the process's other loads ([`host_tier::serve_node`]).
fn tp_tier(
    cfg: &LmConfig,
    layout: &layout::Layout,
    block_bytes: usize,
    owner: host_tier::Owner,
) -> Result<TpTier, String> {
    if let Some(t) = cfg.kv_host_tokens {
        return Ok(if t == 0 {
            TpTier::Off
        } else {
            TpTier::Blocks(t.div_ceil(KV_BLOCK))
        });
    }
    if cfg.kv_cache_tokens.is_some() {
        return Ok(TpTier::Off);
    }
    let n_dev = layout.tp_devices.len().max(1);
    let mut nodes: Vec<host_tier::Node> = Vec::new();
    for d in &layout.tp_devices {
        let (Some(device), true) = (cuda_index(*d), d.kind() == crate::ggml::DeviceKind::Gpu)
        else {
            return Ok(TpTier::Off);
        };
        let Some(node) = tier_node(device) else {
            return Ok(TpTier::Off);
        };
        let bytes = (block_bytes / n_dev) as u64;
        match nodes.iter_mut().find(|n| n.node == node) {
            Some(n) => n.block_bytes += bytes,
            None => nodes.push(host_tier::serve_node(owner, node, bytes).ok_or_else(|| {
                format!("cannot read NUMA node {node}'s memory for the KV host tier")
            })?),
        }
    }
    Ok(TpTier::Auto(nodes))
}

/// Where the KV cache lives (#352).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum KvMemory {
    /// GPU memory, sized to what fits.
    #[default]
    Device,
    /// CUDA managed memory, which may exceed the GPUs' memory (the driver pages it to and from
    /// host memory), as llama.cpp's `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` runs: a capacity
    /// baseline for the host tier. ggml reads that variable at its first allocation and then
    /// makes every allocation managed (weights too), so it must be set in the environment;
    /// `--kv-cache-tokens` then sizes the cache past the GPUs' memory, under `--tp` too.
    Managed,
}

/// How the two GPUs of `--tp 2` share out the work of prompts (#1465).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum TpPrefill {
    /// As in every step: half of the heads and of every expert's rows on each GPU, the rest on
    /// both.
    #[default]
    Rows,
    /// Half of the experts on each GPU, whole ([`crate::residency::whole`]): NemoChonk.
    Experts,
    /// What both GPUs would do for every token, each does for half of a step's tokens
    /// ([`crate::model::core::shares`]): Qwen4's mixers and its sparse attention's scores.
    Tokens,
}

/// Per-sequence KV slots under tensor parallelism.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum KvSlots {
    /// On when the model's attention reads slots and the asked context needs a host tier.
    #[default]
    Auto,
    /// On where the model's attention reads slots.
    On,
    /// Off: attention gathers each step's cells into the compute buffers.
    Off,
}

/// Default [`LmConfig::kv_slot_stage_rows`]: prompt steps only (an MTP verify has `k + 1` rows),
/// and enough rows that flash attention reads the span in several tiles.
pub const KV_SLOT_STAGE_ROWS: usize = 64;

/// Attention's keys grow in steps of this many tokens: a long prompt's copies do too (#1409).
const COPY_STEP: usize = 256;

/// The longest span sequence-slot attention copies (#1153), from a compute buffer measured at
/// contexts `c0 < c1` without the copies and with them, each as (bytes at `c1`, growth per
/// position): the span at which the buffer with the copies takes no more than the one without
/// them at the `asked` context it is sized for, in whole blocks, and never below `c0` (0: no
/// copies). The copies then take no room from the KV cache or the rings.
pub(crate) fn slot_stage_span(
    (base, slope): (usize, f64),
    (with, with_slope): (usize, f64),
    (c0, c1): (usize, usize),
    asked: usize,
) -> usize {
    let at = |b: usize, s: f64, ctx: usize| b as f64 + s * (ctx as f64 - c1 as f64);
    let room = at(base, slope, asked);
    let span = if with_slope <= 0.0 {
        if with as f64 <= room { asked } else { 0 }
    } else {
        // The line with the copies meets the room.
        let s = c1 as f64 + (room - with as f64) / with_slope;
        s.clamp(0.0, asked as f64) as usize
    };
    if span < c0 {
        return 0;
    }
    span / KV_BLOCK * KV_BLOCK
}

/// The environment variable ggml-cuda reads for managed allocations.
pub const UNIFIED_MEMORY_ENV: &str = "GGML_CUDA_ENABLE_UNIFIED_MEMORY";

/// Checks `--kv-memory managed` against the environment ggml reads (`value`: the variable's).
fn check_kv_memory(m: KvMemory, value: Option<&str>) -> Result<(), String> {
    match (m, value) {
        (KvMemory::Device, _) | (KvMemory::Managed, Some("1")) => Ok(()),
        (KvMemory::Managed, _) => Err(format!(
            "--kv-memory managed needs {UNIFIED_MEMORY_ENV}=1 in the environment (ggml-cuda \
             reads it at its first allocation); start legion with it set"
        )),
    }
}

/// `--kv-memory managed` with `--kv-cache-tokens` under tensor parallelism: that many cache
/// tokens (at least one full context), in managed memory that may exceed the GPUs' memory, so
/// no fit against the compute buffers; the context stays as asked.
fn managed_tp_cache(
    exec: &mut Executor,
    cfg: &LmConfig,
    tokens: usize,
    spec_k: usize,
) -> Result<usize, LoadError> {
    let n_blocks = tokens
        .div_ceil(KV_BLOCK)
        .max((cfg.ctx_size + spec_k).div_ceil(KV_BLOCK));
    exec.resize_kv(n_blocks).map_err(|e| {
        LoadError::Device(format!("cannot allocate {n_blocks} managed KV blocks: {e}"))
    })?;
    exec.set_max_seq_tokens(cfg.ctx_size + spec_k);
    exec.set_gather_budget(if exec.paged() {
        0
    } else {
        fit::budget(cfg.ctx_size, spec_k)
    });
    tracing::info!(
        ctx_size = cfg.ctx_size,
        kv_cache_tokens = n_blocks * KV_BLOCK,
        kv_cache_gib = (n_blocks * exec.kv_block_bytes()) as f64 / (1u64 << 30) as f64,
        "tensor-parallel cache in managed memory (not fitted: the driver pages it)"
    );
    Ok(n_blocks)
}

/// The host tiers of a layout's KV pools (#352): per stage, its GPU's ordinal and NUMA node,
/// the first `hbm_blocks` blocks in device memory. A tensor-parallel cache's one tier, over a
/// meta device, keeps the first `slot.0` blocks of each `slot.1`-block sequence slot in VRAM
/// (`slot.1` 0: no slots, the first `slot.0` of the whole cache), backed as they fill with
/// `slot.2`, sharing `slot.3` more VRAM blocks (#1159). Elsewhere the host blocks are pinned
/// about `grow_blocks` at a time as they are needed (0: all at once).
fn kv_tiers(
    layout: &layout::Layout,
    hp: &crate::model::core::Hparams,
    hbm_blocks: usize,
    (stage_blocks, grow_blocks, grow_keys): (usize, usize, bool),
    slot: (usize, usize, bool, usize),
) -> Result<Vec<Option<crate::model::core::KvTier>>, String> {
    if !layout.tp_devices.is_empty() {
        let devices = layout
            .tp_devices
            .iter()
            .map(|d| cuda_index(*d).ok_or("--kv-host-tokens needs CUDA GPUs"))
            .collect::<Result<Vec<_>, _>>()?;
        return tp_tier_for(hp, &devices, hbm_blocks, slot).map(|t| vec![Some(t)]);
    }
    layout
        .stages
        .iter()
        .map(|(d, _)| {
            let d = d.ok_or("--kv-host-tokens needs a GPU")?;
            let device = cuda_index(d).ok_or("--kv-host-tokens needs CUDA GPUs")?;
            let tier = tier_for(device, hbm_blocks, stage_blocks, grow_blocks)?;
            Ok(Some(crate::model::core::KvTier { grow_keys, ..tier }))
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn tier_for(
    device: usize,
    hbm_blocks: usize,
    stage_blocks: usize,
    grow_blocks: usize,
) -> Result<crate::model::core::KvTier, String> {
    let caps = crate::residency::cuda::caps(device).ok_or("cannot query the GPU")?;
    // A GPU with no host NUMA node: host memory of no node (`Caps::host_node`).
    let Some(node) = caps.host_node.filter(|_| caps.host_numa_vmm) else {
        return Err(format!(
            "--kv-host-tokens: CUDA{device}'s driver cannot map host NUMA memory (cuMemCreate)"
        ));
    };
    Ok(crate::model::core::KvTier {
        device,
        node,
        hbm_blocks,
        stage_blocks,
        grow_blocks,
        grow_keys: false,
        lends: false,
        split: None,
        alias: None,
    })
}

#[cfg(not(feature = "cuda"))]
fn tier_for(_: usize, _: usize, _: usize, _: usize) -> Result<crate::model::core::KvTier, String> {
    Err("--kv-host-tokens needs CUDA".into())
}

/// A tensor-parallel cache's tier over CUDA devices `devices` (#317): a meta device split as
/// the model's, whose buffer type keeps each GPU's first `hbm_blocks` blocks in its VRAM and
/// the rest on its host node; with sequence slots of `slot.1` blocks, each slot's first
/// `slot.0` ([`kv_tiers`]), its host blocks backed as it fills with `slot.2`
/// ([`Executor::set_kv_slot_host_budget`]). Prefill reads the host blocks in place (no staging slots: tensor
/// parallelism's attention gathers or reads slots).
#[cfg(feature = "cuda")]
fn tp_tier_for(
    hp: &crate::model::core::Hparams,
    devices: &[usize],
    hbm_blocks: usize,
    (slot_hbm, slot_blocks, lazy, lend): (usize, usize, bool, usize),
) -> Result<crate::model::core::KvTier, String> {
    let split = |alias| -> Result<crate::model::core::SplitTier, String> {
        let tiered = crate::residency::cuda::tp_tier_devices(
            devices,
            slot_hbm * KV_BLOCK,
            slot_blocks * KV_BLOCK,
            alias,
            lazy,
            lend / LAZY_CHUNK_BLOCKS,
        )
        .map_err(|e| format!("--kv-host-tokens: {e}"))?;
        let meta = crate::ggml::meta::meta_device(
            &tiered,
            crate::model::core::tp::megatron_rule(hp, devices.len()),
        )
        .ok_or("cannot create the tensor-parallel KV tier's device")?;
        Ok(crate::model::core::SplitTier(meta.buffer_type()))
    };
    let node = tier_node(devices[0]).ok_or("--kv-host-tokens: no host NUMA node")?;
    Ok(crate::model::core::KvTier {
        device: devices[0],
        node,
        hbm_blocks,
        stage_blocks: 0,
        grow_blocks: 0,
        grow_keys: false,
        lends: false,
        split: Some(split(false)?),
        // Slots: the MTP head's views through an alias (see `tp_tier_devices`).
        alias: if slot_blocks > 0 {
            Some(split(true)?)
        } else {
            None
        },
    })
}

#[cfg(not(feature = "cuda"))]
fn tp_tier_for(
    _: &crate::model::core::Hparams,
    _: &[usize],
    _: usize,
    _: (usize, usize, bool, usize),
) -> Result<crate::model::core::KvTier, String> {
    Err("--kv-host-tokens needs CUDA".into())
}

/// Per NUMA node of the stages' GPUs: the bytes a host block of an automatic tier takes there,
/// and the node's memory. `None` where a stage is on no CUDA GPU or its driver cannot map host
/// NUMA memory (`needed`: warned about, a context does not fit without it).
fn auto_tier_nodes(
    layout: &layout::Layout,
    cfg: &LmConfig,
    owner: host_tier::Owner,
    stage_bytes: &[usize],
    needed: bool,
) -> Result<Option<Vec<host_tier::Node>>, LoadError> {
    let mut nodes: Vec<host_tier::Node> = Vec::new();
    for (si, (d, _)) in layout.stages.iter().enumerate() {
        let Some(device) = d.and_then(cuda_index) else {
            return Ok(None);
        };
        let Some(node) = tier_node(device) else {
            if needed {
                tracing::warn!(
                    "the {}-token context does not fit in CUDA{device}'s memory, and its driver \
                     cannot map host NUMA memory for a KV host tier",
                    cfg.ctx_size
                );
            }
            return Ok(None);
        };
        let bytes = stage_bytes.get(si).copied().unwrap_or(0) as u64;
        // `--tp-per-gpu`: the other rank pins as much for each block, on the same node when
        // its GPU is there.
        let bytes = bytes * pair_ranks_on(cfg.tp_pair.as_ref(), node);
        match nodes.iter_mut().find(|n| n.node == node) {
            Some(n) => n.block_bytes += bytes,
            None => nodes.push(host_tier::serve_node(owner, node, bytes).ok_or_else(|| {
                LoadError::Device(format!(
                    "cannot read NUMA node {node}'s memory for the KV host tier"
                ))
            })?),
        }
    }
    Ok(Some(nodes))
}

/// The automatic host tier's tokens (`--kv-host-tokens` not given) of a load that
/// [`kv_split`] does not size: 0 unless a context does
/// not fit in GPU memory (`fit_full` blocks, before the expert cache's share) on a layer split
/// or one discrete CUDA GPU with an automatic pool; then the rest of the automatic pool (`want`)
/// past the `n_blocks` the device holds, capped by the budgets of the GPUs' NUMA nodes
/// ([`host_tier::node_budget`], shared with the process's other loads). Where the tier cannot
/// be had (no host NUMA memory through VMM), 0: the load goes on as without it (and fails as
/// before when a native context does not fit). Also the most host tokens the budgets hold.
/// `stage_bytes`: per stage, the bytes a KV block takes over its pools (the MTP head's own with
/// the last stage's), all of which the tier holds past the device blocks.
fn auto_host_tokens(
    layout: &layout::Layout,
    cfg: &LmConfig,
    owner: host_tier::Owner,
    stage_bytes: &[usize],
    (fit, fit_full): (Option<usize>, Option<usize>),
    (ctx_blocks, n_blocks): (usize, usize),
    (want, shared, spec_k, auto_ok): (usize, bool, usize, bool),
) -> Result<(usize, usize), LoadError> {
    let (Some(_), Some(full)) = (fit, fit_full) else {
        return Ok((0, 0));
    };
    if cfg.tp > 1 || shared || cfg.kv_cache_tokens.is_some() || full >= ctx_blocks {
        return Ok((0, 0));
    }
    let Some(nodes) = auto_tier_nodes(layout, cfg, owner, stage_bytes, true)? else {
        return Ok((0, 0));
    };
    let blocks =
        host_tier::auto_host_blocks(full, ctx_blocks, want, n_blocks, &nodes).map_err(|e| {
            // What fits in VRAM alone, with the headroom and reserve this load keeps (#1396).
            LoadError::NoRoom(format!(
                "{e}. In GPU memory alone the largest --ctx-size that fits is about {} with \
                 --compute-headroom {} MiB and --keep-vram-free {} MiB (a smaller headroom{} \
                 leaves more)",
                (full * KV_BLOCK).saturating_sub(spec_k),
                cfg.compute_headroom >> 20,
                cfg.keep_vram_free >> 20,
                if auto_ok {
                    ", or --compute-headroom auto,"
                } else {
                    ""
                }
            ))
        })?;
    Ok((
        blocks * KV_BLOCK,
        host_tier::budget_blocks(&nodes) * KV_BLOCK,
    ))
}

/// Per NUMA node, the bytes one host block of a load's tier takes there: an automatic
/// tensor-parallel tier's as sized (`tp_nodes`), else each stage's (`stage_bytes`) on its
/// tier's node (`stage_nodes`; `None`: no tier).
fn tier_plan_bytes(
    tp_nodes: &[host_tier::Node],
    stage_nodes: &[Option<u32>],
    stage_bytes: &[usize],
) -> Vec<(u32, u64)> {
    if !tp_nodes.is_empty() {
        return tp_nodes.iter().map(|n| (n.node, n.block_bytes)).collect();
    }
    let mut out: Vec<(u32, u64)> = Vec::new();
    for (node, &bytes) in stage_nodes.iter().zip(stage_bytes) {
        let Some(node) = *node else { continue };
        match out.iter_mut().find(|p| p.0 == node) {
            Some(p) => p.1 += bytes as u64,
            None => out.push((node, bytes as u64)),
        }
    }
    out
}

/// The owner of this load's KV host tier in the process's plan ([`host_tier::Ledger`]):
/// `--tp-per-gpu`'s ranks share their pair's group, any other load has one of its own.
fn tier_owner(cfg: &LmConfig) -> host_tier::Owner {
    match &cfg.tp_pair {
        Some(p) => host_tier::Owner {
            group: p.group,
            rank: p.rank,
        },
        None => host_tier::Owner {
            group: host_tier::new_group(),
            rank: 0,
        },
    }
}

/// The `--tp-per-gpu` ranks whose KV host tiers would sit on NUMA node `node`, this one's
/// included (1 without the pair): the pair's budget there split evenly between them, from the
/// node's memory as the first of them read it ([`host_tier::serve_node`]).
fn pair_ranks_on(pair: Option<&tp_pair::TpPairRank>, node: u32) -> u64 {
    let Some(p) = pair else { return 1 };
    1 + u64::from(p.other_gpus().any(|gpu| tier_node(gpu) == Some(node)))
}

/// The NUMA node a KV host tier of CUDA device `device` would use, if the driver can map one.
#[cfg(feature = "cuda")]
fn tier_node(device: usize) -> Option<u32> {
    let caps = crate::residency::cuda::caps(device)?;
    caps.host_node.filter(|_| caps.host_numa_vmm)
}

#[cfg(not(feature = "cuda"))]
fn tier_node(_: usize) -> Option<u32> {
    None
}

/// The link the layout's GPUs read host memory over: NVLink when they use the host's page
/// tables (an AC922), NVLink-C2C when they also are a Grace Hopper's
/// ([`crate::residency::unified::c2c`]), else PCIe.
#[cfg(feature = "cuda")]
fn tier_link(layout: &layout::Layout) -> host_tier::TierLink {
    use crate::residency::unified::{LinkAttrs, c2c};
    let caps = |d: Option<crate::ggml::Device>| {
        d.and_then(cuda_index)
            .and_then(crate::residency::cuda::caps)
    };
    // Tensor parallelism: the GPUs under the meta device (which has no CUDA index).
    let caps: Vec<_> = if !layout.tp_devices.is_empty() {
        layout.tp_devices.iter().map(|&d| caps(Some(d))).collect()
    } else {
        layout.stages.iter().map(|(d, _)| caps(*d)).collect()
    };
    let nvlink = caps
        .iter()
        .all(|c| c.is_some_and(|c| c.pageable_uses_host_page_tables));
    if !nvlink {
        host_tier::TierLink::Pcie
    } else if caps
        .iter()
        .flatten()
        .all(|c| c2c(std::env::consts::ARCH, LinkAttrs::from(c)))
    {
        host_tier::TierLink::C2c
    } else {
        host_tier::TierLink::Nvlink
    }
}

#[cfg(not(feature = "cuda"))]
fn tier_link(_: &layout::Layout) -> host_tier::TierLink {
    host_tier::TierLink::Pcie
}

/// Per stage, where its rings are saved ([`Executor::enable_ring_saves`]): pinned memory on
/// its GPUs' NUMA node, or plain host memory where this driver cannot place it.
#[cfg(feature = "cuda")]
fn ring_save_bufts(layout: &layout::Layout) -> Vec<crate::ggml::BufferType> {
    let pinned = |devs: Vec<usize>| {
        let node = (devs.first().copied())
            .and_then(crate::residency::cuda::caps)
            .map(|c| c.host_node.unwrap_or(c.host_numa_id.max(0) as u32));
        node.and_then(|n| crate::residency::cuda::host_arena(n, &devs).ok())
            .unwrap_or(layout.host)
    };
    if !layout.tp_devices.is_empty() {
        let devs = layout
            .tp_devices
            .iter()
            .filter_map(|&d| cuda_index(d))
            .collect();
        return vec![pinned(devs)];
    }
    (layout.stages.iter())
        .map(|(d, _)| {
            d.and_then(cuda_index)
                .map_or(layout.host, |i| pinned(vec![i]))
        })
        .collect()
}

#[cfg(not(feature = "cuda"))]
fn ring_save_bufts(layout: &layout::Layout) -> Vec<crate::ggml::BufferType> {
    layout.stages.iter().map(|_| layout.host).collect()
}

/// Free memory on the NUMA node of the first GPU's ring copies ([`ring_save_bufts`]), if known.
#[cfg(feature = "cuda")]
fn ring_save_free(layout: &layout::Layout) -> Option<u64> {
    let dev = (layout.tp_devices.first().copied())
        .or_else(|| layout.stages.first().and_then(|(d, _)| *d))
        .and_then(cuda_index)?;
    let caps = crate::residency::cuda::caps(dev)?;
    let node = u32::try_from(caps.host_numa_id).ok().or(caps.host_node)?;
    host_tier::node_memory(node).map(|m| m.free)
}

#[cfg(not(feature = "cuda"))]
fn ring_save_free(_: &layout::Layout) -> Option<u64> {
    None
}

/// Ring checkpoints kept by default per ring ([`RingCheckpoints`]), memory permitting.
pub const RING_CHECKPOINTS_PER_RING: usize = 3;

/// Checkpoint slots for `rings` rings of `bytes` each: `given` (`--ring-checkpoints`; 0, off:
/// one per ring, the single copy at a prompt's end of [`RingCheckpoints::single`]), else
/// [`RING_CHECKPOINTS_PER_RING`] per ring where a third of the host memory left (`free`)
/// holds them, never fewer than one per ring (a warm sequence's copy at its last prompt's end);
/// one per ring where the free memory is unknown (an integrated GPU's memory is its KV
/// cache's too: [`ring_room::RingRoom::fit`] then takes those that do not fit away).
pub fn ring_checkpoint_slots(
    given: Option<usize>,
    rings: usize,
    bytes: usize,
    free: Option<u64>,
) -> usize {
    if let Some(n) = given {
        return if n == 0 { rings } else { n };
    }
    let fit = free.map_or(0, |f| (f / 3) as usize / bytes.max(1));
    fit.min(RING_CHECKPOINTS_PER_RING * rings).max(rings)
}

/// A host tier backed as its sequences grow (#1131) counted the node's free memory at load,
/// which pinned checkpoints then take: `slots` checkpoints of `bytes` each, of which those
/// past one per ring (`rings`, the old single save) come out of the tier's `budget` blocks of
/// `block_bytes`, never below `keep` blocks (one context besides the sequences' backing),
/// fewer checkpoints if they do not fit. The slots and the tier's new budget.
pub fn ring_checkpoints_in_budget(
    slots: usize,
    rings: usize,
    bytes: usize,
    budget: Option<usize>,
    block_bytes: usize,
    keep: usize,
) -> (usize, Option<usize>) {
    let Some(held) = budget else {
        return (slots, None);
    };
    let spare = held.saturating_sub(keep) * block_bytes;
    let extra = slots.saturating_sub(rings).min(spare / bytes.max(1));
    let slots = slots.min(rings) + extra;
    let held = held - (extra * bytes).div_ceil(block_bytes.max(1));
    (slots, Some(held))
}

/// Prefix caching's copies of `rings` rings ([`RingCheckpoints`]), allocated and logged, no more
/// than fit beside `reserve` ([`ring_room::RingRoom::reserve`]). Where they fill a lazily backed host tier's memory its budget shrinks.
/// Returns the bytes taken; [`Executor::ring_save_slots`] says how many copies there are.
fn save_rings(
    exec: &mut Executor,
    layout: &layout::Layout,
    cfg: &LmConfig,
    reserve: Option<u64>,
    rings: usize,
    max_seqs: usize,
) -> u64 {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let bytes = exec.ring_copy_bytes();
    // A host tier backed as it fills holds its budget's memory only later: the checkpoints get
    // a third of what it leaves of the node, at most.
    let budget = exec.kv_slot_host_budget();
    let block_bytes = exec.kv_block_bytes();
    let free = reserve.is_none().then(|| ring_save_free(layout)).flatten();
    let free = free.map(|f| budget.map_or(f, |b| f.min((b * block_bytes) as u64)));
    let slots = ring_checkpoint_slots(cfg.ring_checkpoints, rings, bytes, free);
    let (slots, budget) = ring_checkpoints_in_budget(
        slots,
        rings,
        bytes,
        budget,
        block_bytes,
        exec.kv_slot_blocks() + max_seqs * LAZY_CHUNK_BLOCKS,
    );
    let room = ring_room::RingRoom {
        bufts: ring_save_bufts(layout),
        reserve,
    };
    let saved = match room.fit(slots, bytes) {
        0 => Ok(0),
        n => exec.enable_ring_saves(&room.bufts, n),
    };
    let saved = match saved {
        Ok(saved) => saved as u64,
        Err(e) => {
            tracing::warn!(
                error = %e,
                "prefix caching: no room to save the rings; a warm sequence resumes only while \
                 its ring still holds the window"
            );
            return 0;
        }
    };
    // Another rank may have had room for fewer.
    let made = exec.ring_save_slots();
    if made > 0 {
        if budget.is_some() && budget != exec.kv_slot_host_budget() {
            exec.set_kv_slot_host_budget(budget);
        }
        tracing::info!(
            gib = gib(saved),
            checkpoints = made,
            every = cfg.ring_checkpoint_every,
            span = cfg.ring_checkpoint_span,
            host_tier_backed_tokens = budget.map(|b| b * KV_BLOCK),
            "prefix caching: finished sequences stay warm, their rings saved at the end of each \
             prompt and every `every` tokens over its last `span` (context checkpoints, in pinned \
             host memory)"
        );
    }
    if made < slots {
        tracing::warn!(
            made,
            wanted = slots,
            sequences = rings,
            gib_each = gib(bytes as u64),
            kept_free_gib = reserve.map(gib),
            missing_gib = gib(((slots - made) * bytes) as u64),
            "prefix caching: this GPU shares the host's memory, which holds fewer ring copies \
             than wanted. A cached chat without one resumes only while its ring still holds the \
             window, else its prompt is read again. For more copies lower --uma-free-gib (memory \
             kept for the OS and other programs) or --max-seqs"
        );
    }
    saved
}

/// Under tensor parallelism each GPU gathers its share of a cache row (its KV heads) by cells
/// with ggml's `get_rows`, whose CUDA kernel reads IQ4_NL in 256-value super-blocks: every
/// attention layer's per-GPU row must be a multiple of 256 values for an IQ4_NL cache.
fn tp_cache_rows_fit(
    hp: &crate::model::core::Hparams,
    types: crate::model::core::KvTypes,
    tp: usize,
) -> Result<(), String> {
    use crate::model::core::KvType;
    if types.k != KvType::Iq4Nl && types.v != KvType::Iq4Nl {
        return Ok(());
    }
    for il in (0..hp.n_layer).filter(|&il| hp.owns_kv(il)) {
        let (d, n_kv) = hp.kv_dims(il);
        // A compact cache's granules are wider (#551).
        let d = d + hp.compact_kv(il);
        // Uneven KV heads stay whole on every GPU (`tp::uneven_kv_layers`).
        let row = if n_kv % tp as i64 == 0 {
            d * n_kv / tp as i64
        } else {
            d * n_kv
        };
        if row % 256 != 0 {
            return Err(format!(
                "--cache-type iq4_nl with --tp {tp}: layer {il}'s cache row per GPU is {row} \
                 values ({n_kv} KV heads of {d}), and the CUDA gather reads IQ4_NL in 256-value \
                 super-blocks; pick another cache type (q4_0 is the same size)"
            ));
        }
    }
    Ok(())
}

/// `--gemma4-compact-global-kv`: a Gemma 4 model's compact caches
/// ([`Model::set_gemma4_compact_global_kv`]), and a line on what they take per token, or that
/// the model has none (any other model: one line, nothing else changes).
fn gemma4_compact_global_kv(model: &mut Model, types: crate::model::core::KvTypes) {
    let plain: usize = global_kv_layers(&model.hp)
        .map(|il| model.hp.kv_cell_bytes(il, types))
        .sum();
    let layers = model.set_gemma4_compact_global_kv();
    if layers.is_empty() {
        tracing::info!(
            arch = model.hp.arch.name(),
            "--gemma4-compact-global-kv: not a Gemma 4 model with global layers without a value \
             projection, plain KV cache"
        );
        return;
    }
    let hp = &model.hp;
    let compact: usize = global_kv_layers(hp)
        .map(|il| hp.kv_cell_bytes(il, types))
        .sum();
    let all: usize = (0..hp.n_layer)
        .filter(|&il| hp.owns_kv(il))
        .map(|il| hp.kv_cell_bytes(il, types))
        .sum();
    tracing::info!(
        ?layers,
        rotated_dims = hp.compact_kv(layers[0]),
        global_bytes_per_token = compact,
        plain_global_bytes_per_token = plain,
        all_bytes_per_token = all,
        "Gemma 4 compact global KV cache"
    );
}

/// The global (not sliding-window) layers of `hp` with a cache of their own.
fn global_kv_layers(hp: &crate::model::core::Hparams) -> impl Iterator<Item = usize> + '_ {
    (0..hp.n_layer).filter(|&il| hp.owns_kv(il) && !hp.sliding_layer(il))
}

/// [`LmConfig::ring_step`], given whether the first stage's GPU shares memory with the host.
fn ring_step(cfg: &LmConfig, integrated: bool) -> usize {
    cfg.ring_step
        .unwrap_or(if integrated {
            cfg.max_batch_tokens
        } else {
            cfg.prefill_chunk
        })
        .max(1)
}

/// The longest ring step at which `fits`: `step`, else halved (whole KV blocks) down to
/// `floor`; `step` itself when none fits (the KV fit then refuses the load as before).
pub(crate) fn fitting_ring_step(step: usize, floor: usize, fits: impl Fn(usize) -> bool) -> usize {
    let mut s = step;
    loop {
        if fits(s) {
            return s;
        }
        let next = (s / 2 / KV_BLOCK * KV_BLOCK).max(floor);
        if next >= s {
            return step;
        }
        s = next;
    }
}

/// Whether the sliding-window layers of `hp` keep a ring of their window per sequence: with
/// paged attention (`paged`, or an architecture whose attention always reads in place), rings
/// for gather attention or a quantized cache, unless `--swa-full`. A model with a per-sequence
/// state as well (DeepSeek-V4.1's token history) resumes no cached prefix with rings (neither
/// the radix tree nor warm sequences): there only without prefix caching, or with `--swa-ring`.
pub(crate) fn use_rings(hp: &crate::model::core::Hparams, cfg: &LmConfig, paged: bool) -> bool {
    let prefixes_kept = !hp.has_slot_state() || cfg.prefix_cache_states == 0 || cfg.swa_ring;
    hp.arch.swa_window() > 0
        && (paged || hp.arch.always_paged() || cfg.ring_gather || !cfg.cache_types.is_f16())
        && !cfg.swa_full
        && prefixes_kept
}

/// The CUDA indices of the layout's GPUs: its stages', or under tensor parallelism the meta
/// device's.
#[cfg(feature = "cuda")]
fn layout_cuda(layout: &layout::Layout) -> Vec<usize> {
    let mut out: Vec<usize> = (layout.stages.iter().filter_map(|(d, _)| *d))
        .chain(layout.tp_devices.iter().copied())
        .filter_map(cuda_index)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Routed experts the GPUs read in place from plain host memory (the model file's mapping or a
/// CPU buffer, with no pinned expert arena): where every GPU reads pageable memory (an AC922's
/// ATS, the GB10, HMM), nothing to do, as before; else the expert ranges are registered with
/// the driver for the GPUs to read at the same addresses ([`fallback::host_expert_read`]),
/// kept with the model, or the load stops with what to do instead.
#[cfg(feature = "cuda")]
fn register_host_experts(model: &mut Model, layout: &layout::Layout) -> Result<(), LoadError> {
    use crate::residency::fallback::{self, HostExpertRead};
    let gpus = layout_cuda(layout);
    let caps: Vec<_> = gpus
        .iter()
        .filter_map(|&d| crate::residency::cuda::caps(d))
        .collect();
    if caps.is_empty() || caps.len() < gpus.len() {
        return Ok(());
    }
    let read = fallback::host_expert_read(
        caps.iter().all(|c| c.pageable_access),
        // The kernels take the tensors' host pointers: the registered memory must be read there.
        caps.iter()
            .all(|c| c.host_register && c.host_pointer_registered),
        caps.iter().all(|c| c.read_only_register),
    );
    if read == HostExpertRead::InPlace {
        return Ok(());
    }
    // The routed experts in host memory outside a pinned arena, with the padding past their
    // last row the kernels read ([`crate::ggml::mapped_tail_padding`]).
    let host_experts = |w: &crate::weights::Weights| -> Vec<(usize, usize)> {
        w.tensors()
            .filter(|&t| {
                t.name().contains("_exps.")
                    && t.is_host()
                    && crate::residency::arena_node_of(t).is_none()
            })
            .map(|t| {
                // SAFETY: reading the data pointer and the live buffer of an allocated host
                // tensor.
                let (p, end) = unsafe {
                    let buf = (*t.raw()).buffer;
                    let base = crate::ggml::ffi::ggml_backend_buffer_get_base(buf) as usize;
                    let size = crate::ggml::ffi::ggml_backend_buffer_get_size(buf);
                    ((*t.raw()).data as usize, base + size)
                };
                // Never past the buffer (a mapped file's tensors keep their padding inside it).
                let pad = crate::ggml::mapped_tail_padding(t.ty(), t.ne()[0]);
                (p, (t.nbytes() + pad).min(end.saturating_sub(p)))
            })
            .filter(|&(p, n)| p != 0 && n > 0)
            .collect()
    };
    let mut ranges = host_experts(model.weights());
    if let Some(w) = model.mtp_weights() {
        ranges.extend(host_experts(w));
    }
    if ranges.is_empty() {
        return Ok(());
    }
    let gib = ranges.iter().map(|r| r.1).sum::<usize>() as f64 / (1u64 << 30) as f64;
    let stop = |why: &str| {
        LoadError::Device(format!(
            "{gib:.1} GiB of routed experts are in host memory, and {why}: fit them in VRAM \
             (--experts device, with more GPUs or a smaller quant), or run on a driver and kernel \
             with HMM (pageable memory access)"
        ))
    };
    let read_only = match read {
        HostExpertRead::InPlace => return Ok(()),
        HostExpertRead::Refuse(why) => return Err(stop(why)),
        HostExpertRead::Register { read_only } => read_only,
    };
    let start = Instant::now();
    let pins = crate::residency::cuda::register_host(gpus[0], &ranges, read_only)
        .map_err(|e| stop(&format!("registering them with the driver failed ({e})")))?;
    tracing::info!(
        gib,
        read_only,
        seconds = start.elapsed().as_secs_f64(),
        "routed experts in host memory: the GPUs cannot read pageable memory (no ATS or HMM), \
         so they are registered with the driver (cuMemHostRegister) and read in place through it{}",
        if read_only {
            ""
        } else {
            " (not read-only on this driver: the mapped file's pages are copied as they pin)"
        }
    );
    model.keep_host_pins(Box::new(pins));
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn register_host_experts(_: &mut Model, _: &layout::Layout) -> Result<(), LoadError> {
    Ok(())
}

/// The host arenas for the routed experts of a model on the CUDA devices `gpus`, one per stage: pinned
/// memory on the stage GPU's NUMA node, readable by every GPU of that node (`(buffer type,
/// node)`), so each GPU reads its own layers' experts from its own socket's memory. Without
/// them (no CUDA build, or a driver that cannot place host memory through VMM) the experts
/// stay mapped from the file, and the cache mode falls back to reading them in place.
fn expert_arenas(
    mode: &mut ExpertMode,
    gpus: &[usize],
    split: &mut Option<usize>,
    shares: &[u32],
) -> Option<Vec<(crate::ggml::BufferType, u32)>> {
    #[cfg(feature = "cuda")]
    {
        let nodes: Vec<u32> = (gpus.iter())
            .map(|&d| {
                crate::residency::cuda::caps(d).map_or(0, |c| {
                    // No host NUMA node: host memory of no node (`Caps::host_node`).
                    c.host_node.unwrap_or(c.host_numa_id.max(0) as u32)
                })
            })
            .collect();
        // Expert parallelism (`--glm-parallel-decode`): one arena every GPU maps, each expert
        // on the node of the GPU that owns it.
        if let Some(n_expert) = *split {
            // The plan's bounds (`glm_par_plan`).
            let bounds =
                crate::model::glm5next::par::expert_bounds_shared(n_expert, nodes.len(), shares);
            let by_expert: Vec<u32> = (0..n_expert as u32)
                .map(|e| nodes[crate::model::glm5next::par::expert_owner(&bounds, e)])
                .collect();
            match crate::residency::cuda::host_arena_split(&by_expert, gpus) {
                Ok(b) => {
                    tracing::info!(
                        ?nodes,
                        "expert arena split by owner: each GPU's experts on its own node"
                    );
                    return Some(nodes.iter().map(|&n| (b, n)).collect());
                }
                Err(e) => {
                    tracing::warn!(error = %e, "no split host arena: no parallel decode");
                    *split = None;
                }
            }
        }
        let made: Result<Vec<_>, String> = nodes
            .iter()
            .map(|&node| {
                let devs: Vec<usize> = (gpus.iter().zip(&nodes))
                    .filter(|&(_, &n)| n == node)
                    .map(|(&d, _)| d)
                    .collect();
                crate::residency::cuda::host_arena(node, &devs).map(|b| (b, node))
            })
            .collect();
        match made {
            Ok(a) => return Some(a),
            Err(e) => tracing::warn!(error = %e, "no pinned host arena for the experts"),
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (gpus, shares);
        *split = None;
    }
    if *mode == ExpertMode::Cache {
        tracing::warn!("the expert cache needs the host arena: reading the experts in place");
        *mode = ExpertMode::Host;
    }
    None
}

/// `--glm-expert-split` for the MoE layers `moe` of `gguf` under `cfg`: interleaved only where
/// the renumbering changes nothing else ([`crate::model::glm5next::par::assign`]). An expert
/// profile and `--glm-prune` name experts by their file ids and `--weights-fp16-gates` converts
/// the router's rows as the file has them, so with any of them, or a layer whose experts cannot
/// be renumbered, the split stays contiguous (said in the log).
fn glm_expert_split(
    gguf: &GgufFile,
    cfg: &LmConfig,
    moe: std::ops::Range<usize>,
) -> crate::model::glm5next::par::assign::ExpertSplit {
    use crate::model::glm5next::par::assign::{ExpertSplit, check_layer};
    if cfg.glm_expert_split == ExpertSplit::Contiguous {
        return ExpertSplit::Contiguous;
    }
    let why = if cfg.residency.profile.is_some() {
        Some("an expert profile names the file's experts".to_string())
    } else if cfg.glm_prune.is_some() {
        Some("--glm-prune names the file's experts".to_string())
    } else if cfg.fp16.mode != crate::weights::WeightsFp16::Off && cfg.fp16.gates {
        Some("--weights-fp16-gates converts the router as the file has it".to_string())
    } else {
        moe.into_iter().find_map(|il| check_layer(gguf, il).err())
    };
    match why {
        Some(why) => {
            tracing::warn!(%why, "--glm-expert-split interleave: keeping the contiguous split");
            ExpertSplit::Contiguous
        }
        None => cfg.glm_expert_split,
    }
}

/// GLM's parallel steps' plan over the layout's GPUs (stage `d` on GPU `d`, which keeps the
/// stage's layers' mirrored weights under their own names) and the tensors it loads instead of
/// the ones it splits.
fn glm_par_plan(
    gguf: &GgufFile,
    layout: &layout::Layout,
    cfg: &LmConfig,
) -> Result<
    (
        crate::model::glm5next::par::ParPlan,
        crate::model::glm5next::par::TpTensors,
    ),
    LoadError,
> {
    use crate::model::glm5next::par::{ParPlan, exchange::MAX_DEV};
    let hp = crate::model::core::Hparams::from_gguf(gguf)?;
    let p = crate::model::glm5next::params(&hp).ok_or_else(|| {
        LoadError::Device("--glm-parallel-decode: not a GLM-5.3-Flash model".into())
    })?;
    let n_dev = layout.stages.len();
    if n_dev > MAX_DEV {
        return Err(LoadError::Device(format!(
            "--glm-parallel-decode: {n_dev} GPUs, at most {MAX_DEV}"
        )));
    }
    let owner: Vec<usize> = (0..hp.n_layer).map(|il| layout.stage_of(il)).collect();
    let split = glm_expert_split(gguf, cfg, p.n_dense..hp.n_layer);
    let shares = &cfg.glm_expert_shares;
    if !shares.is_empty() && shares.len() != n_dev {
        return Err(LoadError::Device(format!(
            "--glm-expert-shares: {} shares for {n_dev} GPUs",
            shares.len()
        )));
    }
    if !shares.is_empty() && split != crate::model::glm5next::par::assign::ExpertSplit::Contiguous {
        return Err(LoadError::Device(
            "--glm-expert-shares needs --glm-expert-split contiguous".into(),
        ));
    }
    let plan = ParPlan::new(n_dev, owner, hp.n_expert as usize)
        .share_experts(shares)
        .split_experts(split);
    // `--glm-parallel-mtp` (#717): with the head drafting, its layer in the file and the
    // experts in the file's order (the head's layer is not renumbered).
    let head_layer = gguf
        .tensor(&format!("blk.{}.ffn_gate_inp.weight", hp.n_layer))
        .is_some();
    let drafting = drafts_with_mtp_head(&cfg.spec);
    let mtp = splits_mtp_head(cfg) && drafting && head_layer;
    if cfg.glm_parallel_mtp && !splits_mtp_head(cfg) {
        tracing::warn!("--glm-parallel-mtp ignored: --spec-draft's head runs on the last GPU");
    } else if cfg.glm_parallel_mtp && !mtp {
        tracing::warn!("--glm-parallel-mtp ignored: the MTP head is not drafting");
    } else if mtp && plan.order.is_some() {
        tracing::warn!("--glm-parallel-mtp ignored with --glm-expert-split interleave");
    }
    let interleaved = plan.order.is_some();
    let plan = plan
        .split_mtp(mtp && !interleaved)
        .balance_pairs(cfg.glm_pair_balance)
        .predict_next(cfg.glm_prefetch_stats)
        .balance_cross(cfg.glm_cross_balance)
        .prefetch(cfg.glm_prefetch)
        .split_pairs(cfg.glm_pair_split);
    let err = |e: String| LoadError::Device(format!("--glm-parallel-decode: {e}"));
    plan.check(&hp, p).map_err(err)?;
    let tensors = plan.tensors(gguf, p).map_err(err)?;
    Ok((plan, tensors))
}

/// `--glm-parallel-decode`'s steps on `cfg`: every step is a parallel one (no pipeline rounds,
/// no KV host tier) of at most [`MAX_TOKENS`](crate::model::glm5next::par::MAX_TOKENS) tokens,
/// and a prompt of [`GLM_SHORT_PROMPT`] tokens or more borrows the expert cache for staging
/// (each GPU copies its own uncached experts of a layer into VRAM before the layer's matmuls).
/// With prompt steps bigger than that (`--glm-prompt-step`, #686) it borrows the cache as a
/// long prompt ([`LongPrompts`]): steps of up to that many tokens, for which the startup sizes
/// what a lend frees (its measured step buffer); else it keeps its chunks (the short-prompt
/// lend), as before #686.
pub(crate) fn glm_par_steps(cfg: &mut LmConfig) {
    use crate::model::glm5next::par::{MAX_TOKENS, step_tokens};
    let max = MAX_TOKENS;
    cfg.max_batch_tokens = cfg.max_batch_tokens.min(max);
    cfg.prefill_chunk = cfg.prefill_chunk.min(max);
    cfg.pipeline_micro = 0;
    cfg.pipeline_prompt = 0;
    cfg.kv_host_tokens = Some(0);
    cfg.long_prompts.short_min_tokens = Some(GLM_SHORT_PROMPT);
    let step = step_tokens(cfg.glm_prompt_step);
    if step > max {
        cfg.long_prompts.min_tokens = GLM_SHORT_PROMPT;
        cfg.long_prompts.batch_tokens = step;
        cfg.long_prompts.alone_tokens = step;
        cfg.long_prompts.micro = step;
    } else {
        cfg.long_prompts.min_tokens = usize::MAX;
        cfg.long_prompts.micro = cfg.long_prompts.micro.min(max);
    }
}

/// Hands the model its parallel decode plan and the exchange between its GPUs (inboxes in
/// each GPU's own node's pinned memory, slots for steps of up to `max_tokens` tokens).
fn set_glm_par(
    model: &mut Model,
    layout: &layout::Layout,
    plan: crate::model::glm5next::par::ParPlan,
    max_out: usize,
    peers: crate::model::glm5next::par::exchange::PeerWrites,
    max_tokens: usize,
) -> Result<(), LoadError> {
    #[cfg(feature = "cuda")]
    {
        let hp = &model.hp;
        let p = crate::model::glm5next::params(hp)
            .ok_or_else(|| LoadError::Device("--glm-parallel-decode: not GLM".into()))?;
        let nodes: Vec<u32> = layout
            .arenas
            .as_ref()
            .map(|a| a.iter().map(|&(_, n)| n).collect())
            .unwrap_or_else(|| vec![0; plan.n_dev]);
        let slot = crate::model::glm5next::par::slot_bytes(
            hp.n_embd, p.hc, hp.n_vocab, plan.n_dev, max_tokens, max_out,
        );
        // A step of `MAX_TOKENS`'s reduce goes to a peer's VRAM; a longer prompt step's take
        // the host inboxes (VRAM stays with the expert cache).
        let peer_slot = crate::model::glm5next::par::peer_slot_bytes(
            hp.n_embd,
            crate::model::glm5next::par::MAX_TOKENS,
        );
        let ex = crate::model::glm5next::par::exchange::Exchange::pinned(
            &nodes,
            slot,
            &plan.bounds,
            peers,
            peer_slot,
        )
        .map_err(|e| LoadError::Device(format!("--glm-parallel-decode: {e}")))?;
        tracing::info!(
            gpus = plan.n_dev,
            ?nodes,
            bounds = ?plan.bounds,
            experts = if plan.order.is_some() { "interleaved" } else { "contiguous" },
            slot_kib = slot / 1024,
            max_tokens,
            ?peers,
            peer_writer_masks = ?ex.peer_mask(),
            peer_slot_kib = peer_slot / 1024,
            "GLM parallel steps: attention heads, FFN rows and experts split over the GPUs"
        );
        model.set_glm_par(Some(crate::model::glm5next::par::GlmPar {
            plan,
            ex,
            max_tokens,
        }));
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (model, layout, plan, max_out, peers, max_tokens);
        Err(LoadError::Device(
            "--glm-parallel-decode needs a CUDA build".into(),
        ))
    }
}

/// Opens an architecture's per-layer n-gram table (`per_layer_token_embd`, gathered on the CPU every
/// step) as a lookup-table store ([`crate::residency::lookup_table`]): locked in RAM, mapped, or
/// read from the SSD (`--ngram-io`, `auto` by default, decided now that the experts' host memory
/// is taken). Its RAM and threads go to the NUMA node of stage 0's GPU, which its rows feed. It
/// never goes to VRAM (the owner's rule: VRAM is for expert slots).
///
/// The rows reach the GPU as a step input, copied on the engine thread's own stream before the
/// step's graph runs: not behind the expert cache's copies, which have a stream of their own.
fn open_ngram_table(
    model: &mut Model,
    gguf: &GgufFile,
    layout: &layout::Layout,
    topo: Option<&crate::hw::numa::Topology>,
    opts: &crate::residency::lookup_table::TableOptions,
) -> Result<Option<report::NgramPlacement>, LoadError> {
    if !model.hp.arch.ngram_table() {
        return Ok(None);
    }
    let Some(parts) = Model::ngram_table_info(gguf) else {
        if crate::model::qwen4::ngram_table_gathered(gguf) {
            return Err(LoadError::Device(
                "n-gram table: its ranges do not make whole rows of the table".into(),
            ));
        }
        return Ok(None);
    };
    open_lookup_table(model, parts, layout, topo, opts, "n-gram table").map(Some)
}

/// Opens the lookup table over `parts` ([`crate::residency::lookup_table::LookupTable::open_parts`])
/// as [`open_ngram_table`] does and reads the model's n-gram rows through it: qwen4exp's
/// per-layer n-gram table, or DeepSeek-V4.1-Flash's Engram tables (`what` names it in the log).
fn open_lookup_table(
    model: &mut Model,
    parts: Vec<crate::residency::lookup_table::TableFile>,
    layout: &layout::Layout,
    topo: Option<&crate::hw::numa::Topology>,
    opts: &crate::residency::lookup_table::TableOptions,
    what: &str,
) -> Result<report::NgramPlacement, LoadError> {
    let bytes: u64 = parts.iter().map(|p| p.bytes()).sum();
    let node = layout
        .arenas
        .as_ref()
        .and_then(|a| a.first().and_then(|&(_, n)| known_node(n)));
    let gpu = layout.stages[0].0;
    #[cfg(feature = "cuda")]
    let node = node.or_else(|| {
        gpu.and_then(cuda_index)
            .and_then(crate::residency::cuda::caps)
            .and_then(|c| u32::try_from(c.host_numa_id).ok())
    });
    let mut opts = opts.clone();
    opts.node = opts.node.or(node);
    // Only a GPU that shares the host's memory (a CPU run has no GPU allocations to come).
    opts.unified |= gpu.is_some_and(|d| d.kind() == crate::ggml::DeviceKind::IntegratedGpu);
    let gib = bytes as f64 / (1u64 << 30) as f64;
    let table = crate::residency::lookup_table::LookupTable::open_parts(parts, &opts, topo)
        .map_err(|e| LoadError::Device(format!("{what}: {e}")))?;
    let c = table.choice();
    tracing::info!(
        io = ?c.io,
        reason = %c.reason,
        gib,
        node = opts.node,
        locked = c.locked,
        ram_cache_gib = c.ram_cache_bytes as f64 / (1u64 << 30) as f64,
        hot_rows = c.hot_rows,
        seconds = c.seconds,
        "{what}"
    );
    let placement = report::NgramPlacement {
        bytes,
        io: report::value_name(&c.io),
        locked: c.locked,
        node: opts.node,
        ram_cache_bytes: c.ram_cache_bytes,
        hot_rows: c.hot_rows,
        hot_bytes: c.hot_bytes,
        reason: c.reason.clone(),
    };
    model.set_ngram_table(table);
    Ok(placement)
}

/// Puts the hottest experts of every tiered MoE layer in its stage's free VRAM (or, on the
/// CPU, in a host copy of `--expert-cache-gib` per stage).
/// `compute`: per stage, the compute buffers its kept graphs take at most (two prompt or verify
/// steps and a decode step, measured); empty for the fixed `headroom` (`--compute-headroom`,
/// [`COMPUTE_HEADROOM`] by default). `cfg.cache_reserve` is kept free on top for
/// the decode and verify graphs, ggml's pools and cuBLAS, and `keep_vram_free`
/// (`--keep-vram-free`) for other programs on discrete GPUs. `long`: per stage, a long prompt
/// step's compute buffer, measured, for what a lend must free (empty: lends every slot).
/// `pinned`: per stage, what of `compute` stays allocated once taken (ggml's pool copy of the
/// LM head, `vram::head_pool_bytes`), which a lend does not find free.
/// `fit`: per stage, empty at load; the refit's rebuild ([`Refit`]) gives the
/// free VRAM the load measured before the first cache (what a lend's need is reckoned
/// from) and the budget measured after the warmup. Returns the per-stage budgets.
#[allow(clippy::too_many_arguments)]
fn build_expert_cache(
    exec: &mut Executor,
    layout: &layout::Layout,
    cfg: &crate::residency::ResidencyConfig,
    headroom: usize,
    keep_vram_free: usize,
    compute: &[usize],
    long: &[usize],
    pinned: &[usize],
    fit: &[Option<(usize, u64)>],
) -> Result<Vec<u64>, LoadError> {
    use crate::residency::experts::{ExpertResidency, LayerPlace};
    let hp = exec.hp().clone();
    let gpu = layout.stages[0].0.is_some();
    let fit_of = |i: usize| fit.get(i).copied().flatten();
    // Per stage's GPU: the asked size, if it fits, or all that the step buffers leave.
    let budgets = layout
        .stages
        .iter()
        .enumerate()
        .map(|(i, (d, _))| {
            if let Some((_, budget)) = fit_of(i) {
                return Ok(budget);
            }
            d.map_or(Ok(0), |dev| {
                // Measured: the two biggest prompt steps' buffers and a margin; otherwise the
                // fixed headroom.
                let compute = compute.get(i).map_or(headroom, |&b| b + COMPUTE_MARGIN);
                vram::cache_budget(
                    cfg.cache_bytes,
                    dev.memory().0,
                    compute + cfg.cache_reserve as usize + reserve_on(dev.kind(), keep_vram_free),
                    &dev.name(),
                )
            })
        })
        .collect::<Result<Vec<u64>, String>>()
        .map_err(LoadError::Device)?;
    // Per stage's GPU: what a lend must free beside its staging buffers. A long step's buffer,
    // a margin and the reserve, less what the cache leaves free (the step graphs a lend drops
    // among it).
    let mut cfg = cfg.clone();
    // No `--cpu-expert-share`: `auto` on an x86 host with one CUDA GPU, else off (#37,
    // [`crate::residency::cpu_share::default_auto`]).
    #[cfg(feature = "cuda")]
    let cuda_gpus = layout_gpus(layout)
        .filter_map(cuda_index)
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    #[cfg(not(feature = "cuda"))]
    let cuda_gpus = 0;
    if cfg.cpu_share.unset {
        cfg.cpu_share = cfg.cpu_share.resolved(cuda_gpus);
        tracing::debug!(
            cuda_gpus,
            share = cfg.cpu_share.share,
            auto = cfg.cpu_share.auto,
            "cpu expert share: the default for this run"
        );
    }
    // The MTP head (layer n_layer) takes long prompts in as K/V only: no staging.
    cfg.stage_below = Some(hp.n_layer);
    let stage_cuda = stage_cuda(layout);
    cfg.cache_beside = vec![0; stage_cuda.iter().max().map_or(0, |&d| d + 1)];
    if let Some(asked) = cfg.cache_bytes {
        for (i, (&c, (d, _))) in stage_cuda.iter().zip(&layout.stages).enumerate() {
            let keep = compute.get(i).map_or(headroom, |&b| b + COMPUTE_MARGIN);
            let free = d.map_or(0, |d| {
                (d.memory().0).saturating_sub(keep + reserve_on(d.kind(), keep_vram_free))
            }) as u64;
            cfg.cache_beside[c] = free.saturating_sub(cfg.cache_reserve + asked);
        }
    }
    if cfg.lend_keep.is_empty() && !long.is_empty() {
        // What index keys take of the slot tails later is no long step's then.
        let keys = exec.kv_keys_ahead();
        let need: Vec<u64> = layout
            .stages
            .iter()
            .enumerate()
            .map(|(i, (d, _))| {
                // `--keep-vram-free` is not the cache's to lend. A refit reckons from the
                // free VRAM of the first build: what is in use since then is not the cache's.
                let free = d.map_or(0, |dev| {
                    fit_of(i)
                        .map_or_else(|| dev.memory().0, |(free, _)| free)
                        .saturating_sub(reserve_on(dev.kind(), keep_vram_free))
                }) as u64;
                let beside = free.saturating_sub(budgets[i]);
                let need = long.get(i).copied().unwrap_or(0)
                    + keys.get(i).copied().unwrap_or(0)
                    + 2 * COMPUTE_MARGIN
                    + pinned.get(i).copied().unwrap_or(0);
                (need as u64 + cfg.lend_reserve.unwrap_or(cfg.cache_reserve)).saturating_sub(beside)
            })
            .collect();
        // The cache looks it up by CUDA device.
        cfg.lend_need = vec![0; stage_cuda.iter().max().map_or(0, |&d| d + 1)];
        for (&d, n) in stage_cuda.iter().zip(need) {
            cfg.lend_need[d] = n;
        }
    }
    // GLM's parallel decode: every GPU caches its own experts of every layer, in an entry per
    // (layer, GPU) beside the owner's ([`crate::model::glm5next::par::ep_layers`]).
    // Gateless routed experts (NemoChonk): slots with a stand-in gate. The host's share runs
    // SwiGLU experts, so not those.
    if !hp.arch.routed_gate() {
        cfg.gateless = true;
        cfg.cpu_share.share = 0.0;
    }
    let ep_cuda = exec.model().glm_par.as_ref().map(|par| {
        let (ep, cuda) = crate::model::glm5next::par::ep_layers(&par.plan, hp.n_layer + 1);
        cfg.ep = Some(ep);
        // `--glm-pair-balance`, `--glm-pair-split`: every device keeps the owners' cached
        // experts per layer.
        cfg.ep_cached = par.plan.pair_balance || par.plan.pair_split;
        // `--glm-prefetch-stats`: the next layer's router guess has a log of its own (#745).
        cfg.ep_predict = par.plan.predict_next;
        // `--glm-prefetch`: every GPU keeps a staging ring for the next layer's experts (#747).
        cfg.ep_prefetch = par.plan.prefetch;
        // The host's share computes beside one stage's graph: not with every GPU at once.
        cfg.cpu_share.share = 0.0;
        cuda
    });
    // `--pair-tp`: a paired layer's owner caches its half of the experts, a copy of the layer
    // on the owner's NVLink pair the other ([`crate::model::core::pair::ep_layers`]).
    let ep_cuda = ep_cuda.or_else(|| {
        let p = exec.model().pair_tp()?;
        let (ep, cuda) =
            crate::model::core::pair::ep_layers(&p.owner, hp.n_layer + 1, p.n_expert, |il| {
                layout.stage_of(il)
            });
        cfg.ep = Some(ep);
        // A prompt runs on the owner alone, over every expert: its staging copies the half the
        // owner does not cache too.
        cfg.ep_stage_all = true;
        // Both GPUs of a pair compute in a paired step: not the host's share beside them.
        cfg.cpu_share.share = 0.0;
        Some(cuda)
    });
    let real: Vec<usize> = cfg
        .ep
        .as_ref()
        .map_or_else(|| (0..=hp.n_layer).collect(), |e| e.real.clone());
    let cfg = &cfg;
    let budget = |cuda: Option<usize>| -> u64 {
        match cuda {
            Some(d) => (stage_cuda.iter().position(|&s| s == d))
                .and_then(|i| budgets.get(i).copied())
                .unwrap_or(0),
            None => cfg.cache_bytes.unwrap_or(0),
        }
    };
    let model = exec.model();
    let find = |name: &str| {
        // An entry's name: its model layer's tensor.
        let name = match name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .and_then(|(i, rest)| Some((real.get(i.parse::<usize>().ok()?)?, rest)))
        {
            Some((il, rest)) => format!("blk.{il}.{rest}"),
            None => name.to_string(),
        };
        let name = name.as_str();
        let t = model.tensor(name)?;
        // Per-expert scales need the cache's scale pool: with `--nvfp4-cache` the residency
        // builds it (`ResidencyConfig::nvfp4_cache`, the design:
        // `docs/ac922-nvfp4-residency.md`); without the flag those models keep plain experts.
        let scale = name.strip_suffix(".weight").map(|b| format!("{b}.scale"));
        if scale.is_some_and(|s| model.tensor(&s).is_some()) && !cfg.nvfp4_cache {
            return None;
        }
        (!gpu || crate::residency::arena_node_of(t).is_some()).then_some(t)
    };
    let place = |il: usize| {
        let stage = match &ep_cuda {
            Some(cuda) => *cuda.get(il)?,
            None => layout.stage_of(il),
        };
        let buft = match layout.stages[stage].0 {
            Some(d) => d.buffer_type(),
            None => layout.host,
        };
        Some(LayerPlace {
            cuda: gpu.then(|| stage_cuda[stage]),
            buft,
        })
    };
    // The scale source of a kind stack, by (entry) layer name: the same id map `find` runs,
    // read as the checkpoint keeps it (the pool copies its values; no arena condition).
    let fscale = |name: &str| {
        let name = match name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .and_then(|(i, rest)| Some((real.get(i.parse::<usize>().ok()?)?, rest)))
        {
            Some((il, rest)) => format!("blk.{il}.{rest}"),
            None => name.to_string(),
        };
        model.tensor(&name)
    };
    let mut r = ExpertResidency::new(
        real.len(),
        hp.n_expert as usize,
        hp.n_expert_used as usize,
        find,
        fscale,
        place,
        budget,
        cfg,
    )
    .map_err(|e| LoadError::Device(format!("expert cache: {e}")))?;
    // The MTP head (layer n_layer) takes long prompts in as K/V only: no staging.
    r.stage_below(hp.n_layer);
    let s = r.stats();
    tracing::info!(
        layers = s.layers,
        slots = s.slots,
        gib = s.slot_bytes as f64 / (1u64 << 30) as f64,
        profile = ?cfg.profile,
        "expert cache"
    );
    if gpu && !cfg.nvfp4_cache {
        let scaled = |il: &usize| {
            let scale = |kind| format!("blk.{il}.ffn_{kind}_exps.scale");
            ["gate", "up", "down"]
                .iter()
                .any(|k| model.tensor(&scale(k)).is_some())
        };
        // Once: both ranks of `--tp 2` load, and the warmup's refit builds the cache again.
        static SAID: std::sync::Once = std::sync::Once::new();
        // Expert parallelism lists a layer once per GPU.
        let layers: std::collections::BTreeSet<_> = real.iter().filter(|il| scaled(il)).collect();
        if let Some(what) = nvfp4_uncached(layers.len(), s.slots) {
            SAID.call_once(|| tracing::warn!("{what}"));
        }
    }
    #[cfg(feature = "cuda")]
    if gpu {
        use crate::model::core::expert_mv::{self, peer};
        let nodes = stage_numa_nodes(&stage_cuda);
        let paired = hp.arch.peer_decode_pairs();
        // Expert parallelism: each GPU reads its own experts' misses from its own node, no
        // peer fetch.
        // Nor for a rank over two GPU pairs, whose neighbours run the other rank.
        let two_pairs = (exec.model().pair_sum_at(0)).is_some_and(|(s, _)| s.pairs() > 1);
        let on = if ep_cuda.is_some() || two_pairs {
            peer::set_auto(false);
            false
        } else {
            peer_fetch_on(&nodes, paired)
        };
        // The side-stream miss copy rides along where the peer fetch is on by choice: alone it
        // measured no gain on GLM, with the peer +10% at C=4.
        expert_mv::overlap::set_auto(paired && on);
        if on && !connect_peers(&r, &nodes) && peer::forced().is_none() {
            // The automatic choice: GPUs that cannot all connect decode as before, without the
            // split pair of ops.
            peer::set_auto(false);
        }
        // The peer's staging buffers at their most now (#1194), not at the first decode step,
        // after something else may have taken the VRAM the cache left.
        if peer::enabled() {
            let bytes = expert_mv::overlap::peer_stage_bytes(r.max_slot_bytes());
            match peer::preallocate(bytes) {
                Ok(bufs) => {
                    for (device, b, host) in bufs {
                        tracing::info!(
                            device,
                            mib = b.div_ceil(1 << 20),
                            host,
                            "expert peer staging allocated"
                        );
                    }
                }
                Err(e) => tracing::warn!(error = %e, "expert peer staging: not allocated at load"),
            }
        }
        if cfg.stage_peer && ep_cuda.is_none() {
            stage_peers(&r, &nodes)?;
        }
    }
    // A cache on another GPU than its stage's would hand the kernels addresses their GPU does
    // not map: an MMU fault in the first step.
    if gpu
        && let Some((d, _)) = (r.slot_bytes_by_cuda().iter()).find(|(d, _)| !stage_cuda.contains(d))
    {
        return Err(LoadError::Device(format!(
            "expert cache: slots on CUDA{d}, the stages run on {stage_cuda:?}"
        )));
    }
    exec.set_experts(Some(r));
    Ok(budgets)
}

/// The expert cache's refit (#1194): what the load built the expert cache from, to build it
/// again once the server's startup warmup has run the steps that allocate on first use. At load
/// the cache leaves `--expert-cache-reserve-mib` free beside the measured step buffers for
/// those allocations (ggml-cuda's pool, cuBLAS workspaces, Legion's kernel scratch), a fixed
/// guess: on two V100s with Qwen3.8-Flash-Next ~0.4-0.6 GiB of the 1 GiB stayed free under 16
/// users. The refit measures instead, and keeps [`vram::REFIT_KEEP`] free for what the warmup
/// did not run (pool growth past it is refused before it aborts, [`crate::ggml::pool_room`]).
pub(super) struct Refit {
    layout: layout::Layout,
    cfg: crate::residency::ResidencyConfig,
    headroom: usize,
    keep_vram_free: usize,
    compute: Vec<usize>,
    /// The MTP head's full-batch draft and take-in buffers that [`Self::compute`]'s last stage
    /// already holds (`--spec-gate-cost-model off`, else 0).
    mtp_head: usize,
    /// Per stage: one prompt step's compute buffer that `--expert-cache-fill-prompt-room` gave
    /// the cache at load (0 where it did not): the refit keeps it free, so that a short
    /// prompt's steps (no lend) run in VRAM as beside the reserve.
    prompt: Vec<usize>,
    /// Per stage: what the kept step graphs' buffers hold at most after the refit
    /// ([`Executor::set_compute_budget`]): the measured steps with one prompt step, so that
    /// the next prompt step's buffer still finds VRAM before the oldest is dropped.
    step_budget: Vec<usize>,
    long: Vec<usize>,
    pinned: Vec<usize>,
    /// Per stage: the free VRAM the first build saw (`None`: the CPU).
    free_before: Vec<Option<usize>>,
    /// Per stage: the first build's budget.
    budgets: Vec<u64>,
}

impl Refit {
    /// Per stage: what stays free beside the cache for the step compute buffers, as at load
    /// (the measured buffers and their margin, or the fixed headroom), one prompt step's room
    /// ([`Self::prompt`]), the MTP head's pass buffers on the last stage as the warmup grew
    /// them (`mtp`; the rebuild frees them) past what the load's room already held of them
    /// ([`Self::mtp_head`]), `--keep-vram-free` and [`vram::REFIT_KEEP`], without the reserve.
    fn keep(&self, i: usize, d: crate::ggml::Device, mtp: usize) -> usize {
        let last = i + 1 == self.layout.stages.len();
        self.compute
            .get(i)
            .map_or(self.headroom, |&b| b + COMPUTE_MARGIN)
            + self.prompt.get(i).copied().unwrap_or(0)
            + if last {
                vram::refit_mtp_extra(self.mtp_head, mtp)
            } else {
                0
            }
            + reserve_on(d.kind(), self.keep_vram_free)
            + vram::REFIT_KEEP
    }

    /// Builds the cache again at what each stage's GPU has free beside the step compute
    /// buffers, now that the warmup's steps took what they allocate on first use. First an
    /// estimate with the cache in place (free VRAM, the cache's slots and the kept step
    /// graphs' and MTP passes' buffers, all of which the rebuild frees): no rebuild when no
    /// GPU's budget would move by [`vram::REFIT_MIN`]. Returns whether it rebuilt.
    fn run(&self, exec: &mut Executor) -> Result<bool, String> {
        let Some(old) = exec.model().experts().map(|x| x.stats()) else {
            return Ok(false);
        };
        // The MTP head's pass buffers as the warmup's passes grew them (their buffers grow to
        // the biggest pass and stay): kept free on the last stage.
        let mtp = exec.mtp_buffer_bytes();
        let last = self.layout.stages.len().saturating_sub(1);
        let slot_bytes = exec
            .model()
            .experts()
            .map(|x| x.slot_bytes_by_cuda())
            .unwrap_or_default();
        let stage_gpu = |i: usize| self.layout.stages.get(i).and_then(|(d, _)| *d);
        let estimate: Vec<Option<u64>> = (0..self.layout.stages.len())
            .map(|i| {
                let d = stage_gpu(i)?;
                let cuda = cuda_index(d)?;
                let slots = (slot_bytes.iter())
                    .find(|&&(c, _)| c == cuda)
                    .map_or(0, |&(_, b)| b) as usize;
                let free = d.memory().0
                    + slots
                    + exec.kept_buffer_bytes(i)
                    + if i == last { mtp } else { 0 };
                Some(vram::refit_budget(free, self.keep(i, d, mtp)))
            })
            .collect();
        let hp = exec.hp();
        let all = old.slots >= old.layers * hp.n_expert.max(0) as usize;
        if !vram::refit_worth(&self.budgets, &estimate, all) {
            tracing::info!(
                budget_mib = ?self.budgets.iter().map(|&b| b >> 20).collect::<Vec<_>>(),
                estimate_mib = ?estimate.iter().map(|b| b.map(|b| b >> 20)).collect::<Vec<_>>(),
                "expert cache refit: the measured budget is the load's, the cache stays"
            );
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        exec.quiesce().map_err(|e| e.to_string())?;
        // Frees the cache's VRAM and the kept step graphs' and MTP passes' buffers (they are
        // built again).
        exec.set_experts(None);
        let fit: Vec<Option<(usize, u64)>> = (0..self.layout.stages.len())
            .map(|i| {
                let d = stage_gpu(i)?;
                let before = self.free_before.get(i).copied().flatten()?;
                Some((
                    before,
                    vram::refit_budget(d.memory().0, self.keep(i, d, mtp)),
                ))
            })
            .collect();
        let build = |exec: &mut Executor, fit: &[Option<(usize, u64)>]| {
            build_expert_cache(
                exec,
                &self.layout,
                &self.cfg,
                self.headroom,
                self.keep_vram_free,
                &self.compute,
                &self.long,
                &self.pinned,
                fit,
            )
        };
        let budgets = match build(exec, &fit) {
            Ok(b) => b,
            // The old cache is gone: one more at the smaller of the load's budget and the
            // measured one less the reserve, so that the server keeps a cache.
            Err(e) => {
                tracing::warn!(error = %e, "expert cache refit: rebuild failed, once more smaller");
                let reserve = self.cfg.cache_reserve;
                let fit: Vec<_> = (fit.iter().zip(&self.budgets))
                    .map(|(f, &load)| f.map(|(b, m)| (b, load.min(m.saturating_sub(reserve)))))
                    .collect();
                build(exec, &fit).map_err(|e| e.to_string())?
            }
        };
        // The kept step graphs within the room the cache left them (see `Self::step_budget`).
        exec.set_compute_budget(self.step_budget.clone());
        let new = exec.model().experts().map(|x| x.stats());
        tracing::info!(
            load_budget_mib = ?self.budgets.iter().map(|&b| b >> 20).collect::<Vec<_>>(),
            budget_mib = ?budgets.iter().map(|&b| b >> 20).collect::<Vec<_>>(),
            prompt_room_mib = ?self.prompt.iter().map(|&b| b >> 20).collect::<Vec<_>>(),
            mtp_mib = mtp >> 20,
            step_budget_mib = ?self.step_budget.iter().map(|&b| b >> 20).collect::<Vec<_>>(),
            slots_before = old.slots,
            slots = new.map_or(0, |s| s.slots),
            ms = t0.elapsed().as_secs_f64() * 1e3,
            "expert cache refit: built again at the VRAM measured after the warmup"
        );
        Ok(true)
    }
}

/// By CUDA device, the host NUMA node of the stages' GPUs `stage_cuda` (`None` when unknown, and for
/// a GPU that is no stage's: another rank of a pair may run there).
#[cfg(feature = "cuda")]
fn stage_numa_nodes(stage_cuda: &[usize]) -> Vec<Option<u32>> {
    let n = stage_cuda.iter().max().map_or(0, |&d| d + 1);
    (0..n)
        .map(|d| {
            let caps = stage_cuda
                .contains(&d)
                .then(|| crate::residency::cuda::caps(d))??;
            u32::try_from(caps.host_numa_id).ok()
        })
        .collect()
}

/// The expert peer fetch over an expert cache on GPUs: as `--expert-peer-fetch` /
/// `--no-expert-peer-fetch` force it, else [`peer::auto`](crate::model::core::expert_mv::peer::auto)'s
/// choice for these stages (#522), or [`peer::auto_paired`]'s for an architecture that asks for
/// it (`paired`), which graphs built from now on follow. Says what it chose.
#[cfg(feature = "cuda")]
fn peer_fetch_on(nodes: &[Option<u32>], paired: bool) -> bool {
    use crate::model::core::expert_mv::peer;
    if let Some(on) = peer::forced() {
        return on;
    }
    let platform = crate::residency::Platform::of(&crate::hw::HardwareInfo::detect());
    let coherent = platform == crate::residency::Platform::CoherentNvlink;
    let verdict = if paired {
        peer::auto_paired(coherent, nodes)
    } else {
        peer::auto(coherent, nodes)
    };
    if let Err(why) = verdict {
        tracing::debug!(
            ?why,
            "expert peer fetch off (--expert-peer-fetch forces it on)"
        );
    }
    peer::set_auto(verdict.is_ok());
    verdict.is_ok()
}

/// The expert peer fetch: connects each stage GPU to its NVLink peer (the other stage GPU on its
/// host NUMA node), which fetches missed experts for it while it runs alone. Without a peer,
/// or when connecting fails (said once), a GPU decodes as without the switch. Whether every
/// stage GPU got its peer.
#[cfg(feature = "cuda")]
fn connect_peers(r: &crate::residency::experts::ExpertResidency, nodes: &[Option<u32>]) -> bool {
    use crate::model::core::expert_mv::peer;
    let mut all = true;
    for (device, p) in peer::pairs(nodes).into_iter().enumerate() {
        let Some(p) = p else {
            tracing::warn!(
                device,
                "expert peer fetch: no other stage GPU on this GPU's node"
            );
            all = false;
            continue;
        };
        let made = r
            .share_host_parts(device, p)
            .and_then(|shared| peer::connect(device, p, shared));
        match made {
            Ok(()) => tracing::info!(
                device,
                peer = p,
                "expert peer fetch (--no-expert-peer-fetch turns it off)"
            ),
            Err(e) => {
                tracing::warn!(device, peer = p, error = %e, "expert peer fetch: no peer");
                all = false;
            }
        }
    }
    all
}

/// `--prefill-peer-stage`: each stage GPU's NVLink pair (the other stage GPU on its node) reads
/// its host experts and writes into its staged ranges, so a prompt's staging copies split over
/// both GPUs' links while the pair is idle ([`crate::residency::staging`]). As Project Maya's
/// two-GPU prefill staging (mw00/project-maya, MIT). Must run before the cache is first lent.
/// Every peer must reach its GPU's memory (`cuDeviceCanAccessPeer`): a pair without peer access
/// (two PCIe GPUs on different root complexes) stops the load with a clear error rather than
/// faulting in the first prompt's staging.
#[cfg(feature = "cuda")]
fn stage_peers(
    r: &crate::residency::experts::ExpertResidency,
    nodes: &[Option<u32>],
) -> Result<(), LoadError> {
    use crate::model::core::expert_mv::peer;
    let pairs = peer::pairs(nodes);
    let missing = crate::residency::fallback::missing_peer_access(
        &pairs,
        crate::model::core::pair::link::can_access,
    );
    if !missing.is_empty() {
        let list: Vec<String> = (missing.iter())
            .map(|(p, d)| format!("CUDA{p} cannot access CUDA{d}'s memory"))
            .collect();
        return Err(LoadError::Device(format!(
            "--prefill-peer-stage needs peer access between the paired GPUs, and {} (no peer \
             access between them): drop --prefill-peer-stage",
            list.join(", ")
        )));
    }
    for (device, p) in pairs.into_iter().enumerate() {
        let Some(p) = p else {
            tracing::warn!(
                device,
                "prefill peer staging: no other stage GPU on this GPU's node"
            );
            continue;
        };
        match r.share_host_parts(device, p) {
            Ok(_) => {
                crate::residency::cuda::set_stage_peer(device, p);
                tracing::info!(device, peer = p, "prefill peer staging");
            }
            Err(e) => tracing::warn!(device, peer = p, error = %e, "prefill peer staging: no peer"),
        }
    }
    Ok(())
}

/// What [`load_report`] takes from [`LmEngine::load`]'s own decisions.
struct LoadFacts<'a> {
    mode: ExpertMode,
    native_ctx: bool,
    auto_tier: bool,
    /// KV blocks in all, and of them in device memory.
    n_blocks: usize,
    hbm_blocks: usize,
    /// Per stage: its KV host tier's NUMA node (empty without a tier).
    tier_nodes: &'a [Option<u32>],
    bytes_per_token: usize,
    ring: Option<KvRing>,
    /// Per stage's layers: its states' and rings' bytes, as the KV fit counted them.
    state_bytes: &'a dyn Fn(&std::ops::Range<usize>) -> usize,
    /// Per stage: the measured step compute buffers (empty when not measured).
    compute: &'a [usize],
    /// Whether the KV fit charged chunked step scores ([`paged_step_scores`]).
    chunked_scores: bool,
    /// The context-long bytes the KV fit charged each kept prompt graph's buffer
    /// ([`ctx_step_reserve`], #1410).
    ctx_step_bytes: usize,
    /// Whether the KV fit charged the kept prompt graphs' shared buffers
    /// ([`crate::model::core::prompt_buffers`], #836).
    prompt_buffers_shared: bool,
    /// The GPU vision tower's largest image's scratch (0 without one), as the KV fit kept it.
    vision_scratch: usize,
    ngram: Option<report::NgramPlacement>,
    engram: Option<report::NgramPlacement>,
    /// The blocks a full-length chat takes ([`kv_fit::context_blocks`]).
    chat_blocks: usize,
    /// Saved prefix-cache states in pinned host memory, all stages (and the rings' copies on a
    /// GPU sharing that memory).
    saved_host_bytes: u64,
    /// Tensor parallelism over machines: the pinned exchange buffers made at load (#1133).
    tp_buffer_bytes: u64,
}

/// Where a load put everything: the layout's stages and weight bytes, the KV pools and host
/// tier as allocated, the expert cache's slots, the n-gram table's resolved tier, and each
/// device's free memory once loaded.
fn load_report(
    layout: &layout::Layout,
    exec: &mut Executor,
    cfg: &LmConfig,
    f: LoadFacts<'_>,
) -> report::LoadReport {
    use report::{HostUse, add_host};
    let hp = exec.hp().clone();
    let weights = layout.stage_bytes_with_mtp(exec.model().weights(), exec.model().mtp_weights());
    let kv = exec.kv_stage_bytes();
    let host_blocks = f.n_blocks - f.hbm_blocks;
    let gpu = layout.stages[0].0.is_some();
    let prompt_graphs =
        crate::model::core::prompt_buffers(exec.prompt_graphs(), f.prompt_buffers_shared);
    let chunked = f.chunked_scores;
    let mut stages: Vec<report::StageMemory> = layout
        .stages
        .iter()
        .enumerate()
        .map(|(si, (d, layers))| {
            let (block, staging) = kv.get(si).copied().unwrap_or_default();
            let mut s = report::StageMemory {
                device: d.map_or_else(|| "CPU".into(), |d| d.name()),
                description: d.map(|d| d.description()).filter(|s| !s.is_empty()),
                layers: layers.clone(),
                weights: weights.get(si).copied().unwrap_or(0),
                kv_tokens: f.hbm_blocks * KV_BLOCK,
                kv_bytes: (f.hbm_blocks * block) as u64,
                kv_staging_bytes: staging as u64,
                states_bytes: (f.state_bytes)(layers) as u64,
                compute_bytes: f.compute.get(si).map(|&b| b as u64),
                ..Default::default()
            };
            if let Some(d) = d {
                let kv_reserve = kv_headroom_step(
                    cfg.compute_headroom,
                    d.kind(),
                    cfg.max_batch_tokens,
                    cfg.uma_free,
                    prompt_graphs,
                    chunked,
                ) + ctx_step_reserve(d.kind(), prompt_graphs, f.ctx_step_bytes)
                    + tower_kv_reserve(f.mode, d.kind(), si, f.vision_scratch)
                    + reserve_on(d.kind(), cfg.keep_vram_free);
                s.kv_reserve_bytes = Some(kv_reserve as u64);
                if f.mode == ExpertMode::Cache && cfg.residency.cache_bytes.is_none() {
                    // As `build_expert_cache`'s budget: the measured buffers and a margin, or
                    // the fixed headroom, then the reserve.
                    let compute = f
                        .compute
                        .get(si)
                        .map_or(cfg.compute_headroom, |&b| b + COMPUTE_MARGIN);
                    s.expert_reserve_bytes = Some(
                        (compute + reserve_on(d.kind(), cfg.keep_vram_free)) as u64
                            + cfg.residency.cache_reserve,
                    );
                }
                let (free, total) = d.memory();
                s.free_bytes = Some(free as u64);
                s.total_bytes = Some(total as u64);
            }
            s.tp_devices = layout
                .tp_devices
                .iter()
                .map(|d| {
                    let (free, total) = d.memory();
                    (d.name(), free as u64, total as u64)
                })
                .collect();
            s
        })
        .collect();
    // The expert cache's slots, by the stage of their layer.
    let mut experts = None;
    if hp.n_expert > 0 {
        let fetch = report::value_name(&cfg.residency.fetch);
        let mut summary = report::ExpertSummary {
            n_expert: hp.n_expert as usize,
            n_used: hp.n_expert_used.max(0) as usize,
            fetch,
            on_disk: exec.model().ssd_experts().is_some() || exec.model().host_tier().is_some(),
            ssd_slots: exec.model().ssd_experts().map(|s| s.n_slots()),
            ..Default::default()
        };
        if let Some(r) = exec.experts_mut() {
            let layers = r.layer_slots();
            let stage_cuda: Vec<Option<usize>> = layout
                .stages
                .iter()
                .map(|(d, _)| d.and_then(cuda_index))
                .collect();
            report::add_expert_slots(&mut stages, &stage_cuda, &layers, |il| layout.stage_of(il));
            summary.cached_layers = layers.len();
            summary.slots_min = layers.iter().map(|l| l.2).min().unwrap_or(0);
            summary.slots_max = layers.iter().map(|l| l.2).max().unwrap_or(0);
            // Staging VRAM by CUDA index; the stages run on CUDA0, CUDA1, ... in order.
            for (cuda, bytes) in r.stage_bytes() {
                if let Some(s) = stages.get_mut(cuda) {
                    s.expert_staging_bytes = Some(bytes);
                }
            }
        }
        experts = Some(summary);
    }
    // Host memory: the weights the layout keeps off the devices, by where they went.
    let mut host = Vec::new();
    let table = f.ngram.is_some().then_some("per_layer_token_embd.weight");
    let mut place_host = |name: &str, bytes: u64, stage: Option<usize>, il: Option<usize>| {
        if stage.is_some() || Some(name) == table {
            return;
        }
        if name.contains("_exps.") {
            let arena = layout.arenas.as_ref().and_then(|a| {
                let si = il.map_or(layout.stages.len() - 1, |il| layout.stage_of(il));
                a.get(si).map(|&(_, node)| node)
            });
            match arena {
                Some(node) => add_host(&mut host, known_node(node), HostUse::ExpertArena, bytes),
                None => add_host(&mut host, None, HostUse::MappedExperts, bytes),
            }
        } else if layout.shared_host.is_some() && layout::SHARED.contains(&name) {
            add_host(&mut host, None, HostUse::SharedWeights, bytes);
        } else {
            add_host(&mut host, None, HostUse::HostWeights, bytes);
        }
    };
    let layer = |name: &str| -> Option<usize> {
        name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
    };
    if gpu {
        for (name, bytes) in exec.model().weights().sizes() {
            place_host(name, bytes, layout.device_stage(name), layer(name));
        }
        for (name, bytes) in exec
            .model()
            .mtp_weights()
            .into_iter()
            .flat_map(|w| w.sizes())
        {
            // The MTP head's experts belong to its layer, on the last stage.
            place_host(name, bytes, layout.mtp_device_stage(name), None);
        }
    }
    // The KV host tier, per node.
    if host_blocks > 0 {
        for (si, node) in f.tier_nodes.iter().enumerate() {
            let bytes = (host_blocks * kv.get(si).map_or(0, |k| k.0)) as u64;
            let node = node.and_then(known_node);
            add_host(&mut host, node, HostUse::KvHostTier, bytes);
            if let Some(h) = host
                .iter_mut()
                .find(|h| h.node == node && h.kind == HostUse::KvHostTier)
            {
                h.tokens = Some(host_blocks * KV_BLOCK);
            }
        }
    }
    add_host(&mut host, None, HostUse::SavedStates, f.saved_host_bytes);
    add_host(&mut host, None, HostUse::TpBuffers, f.tp_buffer_bytes);
    host.sort_by_key(|h| (h.node.is_none(), h.node, h.kind));
    let types = exec.kv_types();
    report::LoadReport {
        expert_mode: (hp.n_expert > 0).then(|| report::value_name(&f.mode)),
        tp: if layout.tp_devices.is_empty() {
            0
        } else {
            layout.tp_devices.len()
        },
        stages,
        host,
        kv: report::KvSummary {
            ctx_size: cfg.ctx_size,
            native: f.native_ctx,
            device_tokens: f.hbm_blocks * KV_BLOCK,
            host_tokens: host_blocks * KV_BLOCK,
            staging_tokens: exec.kv_stage_blocks() * KV_BLOCK,
            host_auto: f.auto_tier,
            host_grows: exec.kv_backed_blocks() < f.hbm_blocks + host_blocks,
            full_chats: f.n_blocks / f.chat_blocks.max(1),
            max_seqs: cfg.max_seqs.max(1),
            types: format!(
                "{}/{}",
                report::value_name(&types.k),
                report::value_name(&types.v)
            ),
            bytes_per_token: f.bytes_per_token as u64,
            rings: f.ring.map(|r| (r.sets, r.positions())),
        },
        experts,
        ngram: f.ngram,
        engram: f.engram,
    }
}

/// What [`fit_auto_headroom`] measures for.
struct AutoSteps {
    /// A prompt step's tokens (`--max-batch-tokens`) and the context before it (the rest).
    tokens: usize,
    ctx: usize,
    max_seqs: usize,
    spec_k: usize,
    /// The MTP head drafts (its full-batch passes are measured too).
    mtp: bool,
    /// The GPU vision tower's largest image's scratch, on the first stage.
    vision: usize,
}

/// `--compute-headroom auto` (#1396), as vLLM's profile run or llama.cpp's graph reserve: with
/// the KV pool at one block, measures on each stage the compute buffers of the biggest steps
/// the server runs ([`auto_headroom_bytes`]), then sizes the pool to what they, the margin and
/// `--keep-vram-free` leave (`per`: each stage's bytes per block; `want`: the automatic pool's
/// blocks; `ctx_blocks`: one context's) and allocates it. A context that does not fit is an
/// error naming the largest `--ctx-size` that does (`NoRoom`: a GPU vision tower then moves
/// to the CPU and the load retries). Returns the blocks and the headroom, the largest stage's.
fn fit_auto_headroom(
    exec: &mut Executor,
    layout: &layout::Layout,
    cfg: &LmConfig,
    s: &AutoSteps,
    per: &[usize],
    (want, ctx_blocks): (usize, usize),
) -> Result<(usize, usize), LoadError> {
    // A graph that cannot be built is an error; one that cannot be allocated is a context
    // that does not fit (`NoRoom`: the search below goes on at smaller contexts).
    let measure_err = |what: String| {
        move |e: crate::model::core::ModelError| {
            use crate::model::core::ModelError as E;
            let msg = format!("--compute-headroom auto: cannot measure {what}: {e}");
            match e {
                E::Layout(_) | E::Unsupported(_) | E::Architecture(_) | E::Metadata(_) => {
                    LoadError::Device(msg)
                }
                _ => LoadError::NoRoom(msg),
            }
        }
    };
    // Per stage: what the steps of a `ctx`-token context need ([`auto_headroom_bytes`]), and
    // the measured parts.
    let measure = |exec: &mut Executor, ctx: usize| {
        let tokens = s.tokens.min(ctx).max(1);
        let n_past = ctx.saturating_sub(tokens);
        // Decode and verify batches with every sequence at the full context.
        let past = ctx.saturating_sub(s.spec_k + 1);
        // The block tables as wide as a context, or an MTP take-in pass if wider.
        let width = (ctx + s.spec_k).max(spec::TAKE_IN_TAIL + s.spec_k + 1);
        let (prompt, decode, verify, mtp) = exec.measuring_seq_tokens(width, |exec| {
            let prompt = exec
                .measure_prompt_step(tokens, n_past)
                .map_err(measure_err(format!("a {tokens}-token prompt step")))?;
            let decode = exec
                .measure_step(s.max_seqs, 1, past, false)
                .map_err(measure_err(format!(
                    "a {}-sequence decode step",
                    s.max_seqs
                )))?;
            let verify = if s.spec_k > 0 {
                exec.measure_step(s.max_seqs, s.spec_k + 1, past, true)
                    .map_err(measure_err(format!(
                        "a {}-sequence verify step",
                        s.max_seqs
                    )))?
            } else {
                vec![0; prompt.len()]
            };
            let mtp = if s.mtp && s.spec_k > 0 {
                let draft = exec
                    .measure_mtp(s.max_seqs, 1, past)
                    .map_err(measure_err("a full batch's MTP draft pass".into()))?;
                let take_in = if exec.mtp_shares_kv() {
                    0
                } else {
                    let n_tok = spec::TAKE_IN_TAIL + s.spec_k + 1;
                    exec.measure_mtp(s.max_seqs, n_tok, past.saturating_sub(n_tok))
                        .map_err(measure_err("a full batch's MTP take-in pass".into()))?
                };
                draft + take_in
            } else {
                0
            };
            Ok::<_, LoadError>((prompt, decode, verify, mtp))
        })?;
        let last = prompt.len().saturating_sub(1);
        let need: Vec<usize> = (0..prompt.len())
            .map(|i| {
                auto_headroom_bytes(
                    prompt[i],
                    decode[i],
                    verify[i],
                    if i == last { mtp } else { 0 },
                    if i == 0 { s.vision } else { 0 },
                )
            })
            .collect();
        Ok::<_, LoadError>((need, [prompt, decode, verify, vec![mtp]]))
    };
    // Per stage: its free bytes once the one-block pool is replaced, the need, the block bytes.
    let stages_with = |need: &[usize]| -> Vec<(usize, usize, usize)> {
        (layout.stages.iter().enumerate())
            .filter(|(_, (d, _))| d.is_some())
            .map(|(si, _)| {
                let per = per.get(si).copied().unwrap_or(0);
                (
                    layout.free_for_split(si, 0) + per,
                    need.get(si).copied().unwrap_or(0),
                    per,
                )
            })
            .collect()
    };
    // The steps' buffers grow with the context too: the largest context whose own steps and KV
    // cache fit, measured, for the error when the asked one does not.
    let no_room = |exec: &mut Executor, need: usize| -> LoadError {
        let blocks_of = |ctx: usize| kv_fit::context_blocks(ctx, s.spec_k);
        let most = largest_fitting(s.ctx, 1024, |ctx| match measure(exec, ctx) {
            Ok((need, _)) => Ok(auto_headroom_blocks(
                &stages_with(&need),
                cfg.keep_vram_free,
                0,
                blocks_of(ctx),
            )
            .is_some()),
            Err(LoadError::NoRoom(_)) => Ok(false),
            Err(e) => Err(e),
        });
        match most {
            Ok(most) => LoadError::NoRoom(auto_no_room(s.ctx, most, need, cfg.keep_vram_free)),
            Err(e) => e,
        }
    };
    let (need, [prompt, decode, verify, mtp]) = match measure(exec, s.ctx) {
        Ok(m) => m,
        Err(LoadError::NoRoom(msg)) => {
            tracing::warn!("{msg}");
            return Err(no_room(exec, 0));
        }
        Err(e) => return Err(e),
    };
    let mib = |v: &[usize]| v.iter().map(|&b| b >> 20).collect::<Vec<_>>();
    tracing::info!(
        tokens = s.tokens.min(s.ctx),
        ctx = s.ctx,
        prompt_mib = ?mib(&prompt),
        decode_mib = ?mib(&decode),
        verify_mib = ?mib(&verify),
        mtp_mib = ?mib(&mtp),
        vision_mib = s.vision >> 20,
        margin_mib = AUTO_MARGIN >> 20,
        headroom_mib = ?mib(&need),
        keep_vram_free_mib = cfg.keep_vram_free >> 20,
        "compute headroom auto: measured (2 x prompt + decode + verify + MTP + vision) + margin"
    );
    let Some(n_blocks) =
        auto_headroom_blocks(&stages_with(&need), cfg.keep_vram_free, want, ctx_blocks)
    else {
        return Err(no_room(exec, need.iter().copied().max().unwrap_or(0)));
    };
    exec.resize_kv(n_blocks)
        .map_err(|e| LoadError::NoRoom(format!("cannot allocate {n_blocks} KV blocks: {e}")))?;
    // The one-block pool capped the sequences' block tables: a context again.
    exec.set_max_seq_tokens(s.ctx + s.spec_k);
    Ok((n_blocks, need.iter().copied().max().unwrap_or(0)))
}

/// `--compute-headroom` (#1396): measures the compute buffer of a `tokens`-token prompt step
/// after `n_past` (the scheduler's biggest: `--max-batch-tokens` or a whole image, at the end
/// of the context) on each stage, logs it beside the headroom and warns on each discrete GPU
/// whose headroom is below it
/// (or where it could not be allocated at all): a prompt that long may then fail to allocate.
/// Logging only; the buffer is dropped again.
fn check_compute_headroom(
    exec: &mut Executor,
    layout: &layout::Layout,
    headroom: usize,
    tokens: usize,
    n_past: usize,
) {
    let measured = match exec.measure_prompt_step(tokens, n_past) {
        Ok(m) => m,
        Err(e) => {
            tracing::warn!(
                tokens,
                n_past,
                headroom_mib = headroom >> 20,
                error = %e,
                "--compute-headroom: a prompt step this long could not be allocated beside the \
                 KV pool: long prompts may fail; give a larger --compute-headroom or a smaller \
                 --ctx-size"
            );
            return;
        }
    };
    tracing::info!(
        tokens,
        n_past,
        headroom_mib = headroom >> 20,
        prompt_step_mib = ?measured.iter().map(|&b| b >> 20).collect::<Vec<_>>(),
        "compute headroom: the longest prompt step's compute buffer per stage"
    );
    for (si, ((d, _), &bytes)) in layout.stages.iter().zip(&measured).enumerate() {
        let Some(d) = d.filter(|d| d.kind() == crate::ggml::DeviceKind::Gpu) else {
            continue;
        };
        if bytes > headroom {
            tracing::warn!(
                stage = si,
                device = %d.name(),
                prompt_step_mib = bytes >> 20,
                headroom_mib = headroom >> 20,
                "--compute-headroom is below the longest prompt step's compute buffer: long \
                 prompts may fail to allocate"
            );
        }
    }
}

/// What [`log_memory_plan`] takes from [`LmEngine::load`]'s own decisions.
struct MemoryPlanFacts<'a> {
    ctx_size: usize,
    max_seqs: usize,
    /// KV blocks in all.
    n_blocks: usize,
    kv_lend: Option<&'a kv_vmm::KvLend>,
    /// Per stage: its pools' tail lent to the expert cache at load (empty without a lend).
    kv_lent_bytes: &'a [usize],
    /// Per stage: the VRAM kept free of the expert cache for step compute buffers, and the
    /// prompt steps' room the cache took (empty when the load measured none).
    planned_compute: &'a [usize],
    compute_spill: &'a [usize],
    /// `--compute-headroom`: what the KV fit kept free per GPU for compute buffers.
    compute_headroom: usize,
}

/// Logs the memory plan (#1196, [`plan`]) once loaded: per GPU and in host memory, from the
/// load report, the load's own decisions and the driver. Printing only.
fn log_memory_plan(
    layout: &layout::Layout,
    exec: &mut Executor,
    report: &report::LoadReport,
    f: MemoryPlanFacts<'_>,
) {
    let experts = exec
        .experts_mut()
        .map(|r| r.slot_bytes_by_cuda())
        .unwrap_or_default();
    let expert_shrunk = exec
        .experts_mut()
        .map(|r| r.shrunk().to_vec())
        .unwrap_or_default();
    let gpu = |d: crate::ggml::Device| {
        let (free, total) = d.memory();
        plan::Gpu {
            device: d.name(),
            name: d.description(),
            cuda: cuda_index(d),
            total: total as u64,
            free: free as u64,
        }
    };
    let keep_tokens = f.kv_lend.map(|l| l.keep * KV_BLOCK);
    let lent_tokens = exec.kv_slot_lend() * KV_BLOCK;
    let n_stages = exec.stage_layers().len();
    let mut gpus = Vec::new();
    for (si, ((d, _), s)) in layout.stages.iter().zip(&report.stages).enumerate() {
        let Some(d) = d.filter(|d| d.kind() != crate::ggml::DeviceKind::Cpu) else {
            continue;
        };
        // Tensor parallelism: one stage over the meta device's GPUs.
        let devs: Vec<plan::Gpu> = if layout.tp_devices.is_empty() {
            vec![gpu(d)]
        } else {
            layout.tp_devices.iter().map(|&d| gpu(d)).collect()
        };
        let at = |v: &[usize]| v.get(si).map_or(0, |&b| b as u64);
        let facts = plan::StageFacts {
            kv_lent: at(f.kv_lent_bytes),
            // The slots' shared VRAM (#1159) with the tokens the load placed there.
            kv_vram_tokens: keep_tokens.unwrap_or(s.kv_tokens + lent_tokens),
            compute_allocated: if si < n_stages {
                exec.compute_bytes(si) as u64
            } else {
                0
            },
            compute_planned: at(f.planned_compute),
        };
        gpus.extend(plan::stage_gpus(s, &facts, &devs, &experts));
    }
    let mut host = plan::host_from_report(report);
    host.kv_spill_max = f.kv_lend.map_or(0, |l| l.host_budget as u64);
    host.compute_spill_max = f.compute_spill.iter().sum::<usize>() as u64;
    host.available = crate::residency::lookup_table::MemInfo::read().available;
    let tail_tokens = f
        .kv_lend
        .map_or(0, |l| l.n_blocks.saturating_sub(l.keep) * KV_BLOCK);
    let lent = f.kv_lent_bytes.iter().sum::<usize>() as u64;
    plan::log(&plan::MemoryPlan {
        context: plan::ContextPlan {
            ctx_size: f.ctx_size,
            max_seqs: f.max_seqs,
            kv_pool_tokens: f.n_blocks * KV_BLOCK,
            kv_host_tier_tokens: report.kv.host_tokens,
            kv_spill_tokens: plan::spill_tokens(tail_tokens, lent, host.kv_spill_max),
            compute_headroom: f.compute_headroom as u64,
        },
        gpus,
        host,
        expert_shrunk,
        kv_host_tier_nodes: host_tier::serve_plan(),
    });
}

/// The model's id: `--model-name`, else the checkpoint's `general.name`, else its file stem.
fn model_id(cfg: &LmConfig, gguf: &GgufFile) -> String {
    cfg.model_name.clone().unwrap_or_else(|| {
        gguf.get_str("general.name").unwrap_or_else(|| {
            cfg.model_path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "model".into())
        })
    })
}

impl LmEngine {
    /// Loads the model (blocking: run it off the async runtime) and starts the worker thread.
    /// On one discrete GPU with a vision tower, where the context does not fit beside the GPU
    /// tower (its weights and its largest image's scratch, #1195), once more with the tower on
    /// the CPU, as before #1195 (a GTX 1660 Ti's 6 GB: Qwen3.5-4B Q4_K_M, its f16 mmproj and a
    /// 12K q8_0 context fit then, #1214).
    pub fn load(cfg: LmConfig) -> Result<Self, LoadError> {
        let retry = vision_cpu_retry(&cfg).then(|| cfg.clone());
        let mode = cfg.mmproj_mode;
        vision::clear_placed_on_gpu();
        match Self::load_once(cfg) {
            // Asked for: no silent switch.
            Err(LoadError::NoRoom(e)) if mode.insists() && vision::placed_on_gpu() => {
                let less = match mode {
                    MmprojMode::Vram => "ram or swap keep the vision tower's weights out of VRAM, ",
                    _ => "",
                };
                Err(LoadError::NoRoom(format!(
                    "{e} (with --mmproj-mode {}: {less}cpu takes no GPU memory for images)",
                    mode.name()
                )))
            }
            Err(LoadError::NoRoom(e)) if retry.is_some() && vision::placed_on_gpu() => {
                tracing::warn!(
                    error = %e,
                    "vision: the context does not fit beside the GPU vision tower; loading \
                     again with the tower on the CPU"
                );
                let mut cfg = retry.expect("checked above");
                cfg.mmproj_mode = MmprojMode::Cpu;
                Self::load_once(cfg)
            }
            // #1523: a buffer that did not fit where file cache holds the GPUs' memory.
            Err(e) if e.is_alloc() => {
                match crate::hw::numa::page_cache_note(&gpu_page_caches(&crate::ggml::devices())) {
                    Some(note) => Err(LoadError::Device(format!("{e}. Now {note}"))),
                    None => Err(e),
                }
            }
            r => r,
        }
    }

    fn load_once(mut cfg: LmConfig) -> Result<Self, LoadError> {
        let refused = tp_pair::pair_only_refused(&cfg).or_else(|| tp_pair::prefill_refused(&cfg));
        if let Some(why) = refused {
            return Err(LoadError::Device(why));
        }
        // A dense qwen35 has no meta-device split: `--tp 2` runs it as two ranks (#1163).
        if !cfg.tp_per_gpu && tp_pair::implied(&cfg) {
            tracing::info!("--tp 2 on this architecture: one rank per GPU (as --tp-per-gpu)");
            cfg.tp_per_gpu = true;
        }
        // `--auto-recover-memory` (#1397) releases this rank's compute buffers only; refused
        // before any rank connects (a missing peer would keep the load waiting).
        if cfg.auto_recover_memory.is_some()
            && let Some(why) = auto_recover::refuse_ranks(
                cfg.tp_per_gpu || cfg.tp_pair.is_some() || cfg.tp_net.is_some(),
                cfg.node.is_some(),
            )
        {
            return Err(LoadError::Device(why));
        }
        // Tensor parallel ranks get every sequence's factor with the step
        // ([`crate::node::WireSeq::steer`]); the nodes of a model split by layers and GLM's shared
        // experts of a decode step do not steer.
        if cfg.control_vector.is_some() && (cfg.node.is_some() || cfg.glm_parallel_decode) {
            return Err(LoadError::Device(
                "--control-vector does not run with --glm-parallel-decode or a model split over \
                 machines by layers yet"
                    .into(),
            ));
        }
        // BF16 delta-rule states (#1375) are measured on one GPU's pool; tensor parallel ranks
        // (one machine's GPUs or several machines') keep F32.
        if cfg.switches.gdn_state_bf16 == Some(true)
            && (cfg.tp > 1 || cfg.tp_per_gpu || cfg.tp_net.is_some())
        {
            return Err(LoadError::Device(
                "--gdn-state bf16 is not supported with tensor parallelism".into(),
            ));
        }
        // `--tp-per-gpu`: rank 1 loads on a thread of its own, this call goes on as rank 0.
        if cfg.tp_per_gpu {
            return tp_pair::load(cfg);
        }
        crate::model::core::expert_mv::set_enabled(
            cfg.expert_mv && matches!(cfg.device, DeviceChoice::Cuda),
        );
        crate::model::cluster_select::set_cuda(matches!(cfg.device, DeviceChoice::Cuda));
        // Bit-identical either way; faster on the GB10 (`--glm-linear-plain`: off).
        crate::model::glm5next::ops::set_gb10_linear(
            matches!(cfg.device, DeviceChoice::Cuda) && integrated_gpu(),
        );
        // qwen4exp's MoE tails folded into the next norm (#836): the same bits, prompt steps
        // about 1% faster on the GB10 (`--hc-moe-fold` / `--no-hc-moe-fold` choose).
        crate::model::qwen4::set_moe_fold(
            matches!(cfg.device, DeviceChoice::Cuda) && integrated_gpu(),
        );
        // A prompt's short last chunk no longer defers the MTP take-in before it on an
        // integrated GPU (#1375) or a PCIe one (#1383), where reading the chunk's rows back
        // costs more; V100s (NVLink on an AC922) keep deferring.
        spec::set_take_in_now(
            matches!(cfg.device, DeviceChoice::Cuda)
                && spec::take_in_now_default(integrated_gpu(), any_volta(&crate::ggml::devices())),
        );
        // A prompt's earlier chunks go into the MTP head after its first token on an integrated
        // GPU (#1375): the same passes, out of the time to the first token.
        take_in_later::set_take_in_later(
            matches!(cfg.device, DeviceChoice::Cuda)
                && take_in_later::take_in_later_default(integrated_gpu()),
        );
        cfg.switches.apply();
        node::check_config(&cfg)?;
        tp_node::check_config(&cfg)?;
        check_dense_fp8(&cfg).map_err(LoadError::Device)?;
        slo::check(cfg.slo, cfg.pipeline_groups, cfg.node.is_some()).map_err(LoadError::Device)?;
        crate::model::core::paged::set_m884_prefill(cfg.paged_prefill_m884);
        crate::model::qwen4::qsa_attn::set_ggml_paths(cfg.qsa_scores_ggml, cfg.qsa_topk_ggml);
        crate::model::qwen4::qsa_attn::set_score_top_k(!cfg.qsa_topk_unfused);
        crate::model::qwen4::set_generic_post_norm(cfg.hc_post_norm_generic);
        crate::model::glm5next::set_route_bias(cfg.glm_route_bias);
        crate::model::glm_dsa::set_loop_override(cfg.glm_loop);
        check_kv_memory(
            cfg.kv_memory,
            std::env::var(UNIFIED_MEMORY_ENV).ok().as_deref(),
        )
        .map_err(LoadError::Device)?;
        if cfg.kv_memory == KvMemory::Managed {
            tracing::warn!(
                "--kv-memory managed: every ggml CUDA allocation is managed memory (weights too); \
                 keep `legion serve --numa auto` (the default) or name the GPUs' node so \
                 paged-out memory stays local"
            );
        }
        let mut gguf = GgufFile::open_with(&cfg.model_path, &hf_options(&cfg))?;
        // A GPU pair's meta device: Gemma 4 steers in its one graph.
        if cfg.control_vector.is_some()
            && cfg.tp > 1
            && !cfg.tp_per_gpu
            && gguf.architecture().as_deref() != Some("gemma4")
        {
            return Err(LoadError::Device(
                "--control-vector does not run with this architecture's --tp (one executor over \
                 the GPUs) yet"
                    .into(),
            ));
        }
        // `/v1/models`' meta (#1395): the whole checkpoint's, before a rank takes its share.
        let mut model_meta = ModelMeta::from_gguf(&gguf, &cfg.model_path, None);
        // `--control-vector-override`: in the weights, before anything plans or cuts them.
        let fixed_vector = (cfg.control_vector.as_ref())
            .filter(|o| o.override_weights)
            .map(|o| steering::override_weights(&mut gguf, o, cfg.fp16))
            .transpose()
            .map_err(LoadError::Device)?;
        // Tensor parallelism over machines (#619): this rank's share of every layer, and the
        // connections to the other ranks.
        let (gguf, mut tp_start) = tp_node::start(&cfg, gguf)?;
        // No --ctx-size: the model's native context, in full or not at all.
        let native_ctx = cfg.ctx_size == 0;
        if native_ctx {
            let native = crate::model::core::Hparams::from_gguf(&gguf)?.n_ctx_train;
            cfg.ctx_size = usize::try_from(native)
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    LoadError::Device(format!(
                        "the model gives no native context ({native}): pass --ctx-size"
                    ))
                })?;
            tracing::info!(
                ctx_size = cfg.ctx_size,
                "context: the model's native one (--ctx-size lowers it)"
            );
        }
        let sampling = crate::engine::sampling_defaults::ModelSampling::from_gguf(&gguf);
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf)?);
        let chat_format = ChatFormat::detect(&tokenizer)
            .for_arch(gguf.architecture().as_deref())
            .with_tool_quirks(crate::engine::tool_parser::ToolQuirks::from_gguf(
                &gguf,
                &cfg.model_path,
            ));
        let template_src = template_source(&gguf, cfg.chat_template_file.as_deref())?;
        model_meta.n_vocab = Some(tokenizer.vocab_size() as u64).filter(|&n| n > 0);
        model_meta.chat_template = template_src.clone();
        let template = template_src
            .map(|src| compile_template(&src, &tokenizer))
            .transpose()?;
        // What the template can do, probed once (#1421): `/props`, `/v1/models` and the
        // request's `reasoning_effort` read it.
        let (template_caps, effort_switch, reasoning) =
            probe_template(template.as_ref(), &chat_format);
        model_meta.template_caps = template_caps;
        model_meta.reasoning = reasoning;
        let id = model_id(&cfg, &gguf);
        // Bigger prompt steps on the default steps' grid where they keep those steps' bits
        // (#1375): `--max-batch-tokens`, `--prefill-chunk` or `--prompt-step-grid` keep theirs.
        // `small_steps`: the default steps they replace, taken back at the KV fit when the pool
        // does not fit beside the big steps' buffers (#1183).
        let mut small_steps = None;
        if cfg.prompt_steps_auto
            && grid::big_steps_default(
                gguf.architecture().as_deref(),
                crate::model::core::Hparams::from_gguf(&gguf)?.n_expert,
                matches!(cfg.device, DeviceChoice::Cuda) && integrated_gpu(),
                cfg.gpus,
                cfg.tp,
                cfg.node.is_some() || cfg.tp_net.is_some() || cfg.tp_pair.is_some(),
            )
        {
            small_steps = Some((cfg.max_batch_tokens, cfg.prefill_chunk));
            cfg.max_batch_tokens = grid::BIG_STEP;
            cfg.prefill_chunk = grid::BIG_STEP;
            cfg.prompt_grid = MAX_BATCH_TOKENS_INTEGRATED;
            cfg.prompt_first_cell = MAX_BATCH_TOKENS_INTEGRATED;
            cfg.prompt_shared_cell = MAX_BATCH_TOKENS_INTEGRATED;
            crate::model::core::set_router_cell(cfg.prompt_grid);
            tracing::info!(
                max_batch_tokens = cfg.max_batch_tokens,
                grid = cfg.prompt_grid,
                first_chunk = cfg.prompt_first_cell,
                "prompt steps: bigger steps on the default steps' grid, the same output \
                 (--max-batch-tokens / --prompt-step-grid choose)"
            );
        }

        // NemoChonk past its indexer's budget on the gather path (`--attention gather`, tensor
        // parallelism, `--device cpu`, a cache or heads the kernels do not take): prompt steps
        // whose dense scores fit. Paged steps score in chunks.
        let nc_cap = |hp: &crate::model::core::Hparams| {
            let paged = cfg.tp <= 1
                && crate::model::nemochonk::steps_page(
                    hp,
                    cfg.attention,
                    matches!(cfg.device, DeviceChoice::Cuda),
                    cfg.cache_types,
                    cfg.paged_quant_prefill,
                );
            crate::model::nemochonk::prompt_step_cap(hp, cfg.ctx_size, paged)
        };
        if cfg.prompt_steps_auto
            && let Some(cap) = nc_cap(&crate::model::core::Hparams::from_gguf(&gguf)?)
            && cap < cfg.max_batch_tokens
        {
            cfg.max_batch_tokens = cap;
            cfg.prefill_chunk = cfg.prefill_chunk.min(cap);
            tracing::info!(
                max_batch_tokens = cap,
                ctx_size = cfg.ctx_size,
                "prompt steps: NemoChonk's long-context attention scores fit (--max-batch-tokens \
                 chooses)"
            );
        }

        let layout = layout::Layout::plan(&cfg, &gguf)?;
        // Gateless routed experts (NemoChonk) run on ggml's `mul_mat_id`, whose scratch comes
        // from ggml-cuda's pool as the graph runs, outside the step buffer. On one GPU a long
        // prompt's lend has no pipeline micro-chunk to bound its steps: a 16.8K-token step's
        // 5.4 GiB buffer spilled into host memory beside the expert cache and left the pool no
        // VRAM (an abort on a V100). Steps of at most `GATELESS_LENT_STEP` tokens there.
        if layout.stages.len() == 1
            && layout.stages[0].0.is_some()
            && !crate::model::core::Hparams::from_gguf(&gguf)?
                .arch
                .routed_gate()
        {
            let cap = match &cfg.tp_pair {
                // A drafter model on the first rank's GPU leaves no room for the bigger step
                // (NemoChonk with DFlash 2 on two V100s: ggml-cuda's pool ran out and aborted).
                Some(_) if cfg.spec.kind != crate::spec::SpecKind::Dflash => PAIR_LENT_STEP,
                _ => GATELESS_LENT_STEP,
            };
            cfg.long_prompts.cap_lent_steps(cap);
            if cfg.tp_pair.is_some() {
                cfg.long_prompts.pair_min_tokens();
            }
        } else if cfg.tp_pair.is_some()
            && layout.mode == ExpertMode::Cache
            && layout.stages.len() == 1
        {
            // A rank with one stage has no pipeline micro-chunk to bound its steps (over two GPU
            // pairs it has, #1438), so they are capped (#1443): a 32K prompt's one step of Qwen4-35B-A3B took 9 GiB and spilled out of a 16 GB V100.
            cfg.long_prompts.cap_lent_steps(PAIR_LENT_STEP);
        }
        // Routed experts on ggml-cuda's `mul_mat_id` (types the fused op does not take, such as
        // the IQ4_XS layers of a UD-Q4_K_M GGUF): its tokens-by-expert grouping holds a step in
        // shared memory, and a lone long prompt's one big step aborted (#1430).
        #[cfg(feature = "cuda")]
        if let Some((cap, layers)) = mmid_cap(&cfg, &gguf, &layout)
            && cap_mmid_steps(&mut cfg, layout.stages.len(), cap)
        {
            tracing::info!(
                max_tokens = cap,
                layers,
                "prompt steps: at most what ggml's expert matmul (mul_mat_id) takes, for the \
                 layers whose routed experts run on it"
            );
        }
        // A GPU this binary has no code of its architecture for fails here, before any weight
        // is read, not mid-serve (#1201).
        #[cfg(feature = "cuda")]
        check_gpu_code(&layout)?;
        #[cfg(feature = "cuda")]
        if gguf.get(crate::hf::dense_fp8::INT8_KEY).is_some() {
            check_dense_int8(&layout)?;
        }
        let mode = layout.mode;
        // `--meta-co-init` on a meta device unless told otherwise (#1361), before any kept
        // graph is made (a graph registers itself only while it is on). A load without a meta
        // device leaves it as it is: only `--no-meta-co-init` turns it off.
        crate::ggml::co_init::apply_default(
            cfg.switches.meta_co_init,
            !layout.tp_devices.is_empty(),
        );
        // Gemma 4's split argmax and norm ops on a meta device unless told otherwise (#1361):
        // set before the meta backend is made, which takes the external ops then.
        crate::model::gemma4::meta_ops::apply_defaults(
            gguf.architecture().as_deref().unwrap_or_default(),
            cfg.switches.meta_argmax,
            cfg.switches.meta_norm_add,
        );
        // So do a control vector's, and the TurboQuant caches' (#1538).
        if cfg.control_vector.is_some() || (cfg.tp > 1 && cfg.cache_types.has_tq()) {
            crate::ggml::meta_ext::set_enabled(true);
        }
        // Q4_0 matvecs of one input as one launch on a meta device unless told otherwise
        // (#1359): set before the meta backend is made, too.
        crate::model::core::q8_group::meta::apply_default(
            gguf.architecture().as_deref().unwrap_or_default(),
            cfg.switches.meta_group_mv,
        );
        let mut backends = layout.backends()?;
        for b in &mut backends {
            b.set_threads(cfg.threads);
            b.set_use_ref(cfg.use_ref);
        }
        let device = layout.stages[0].0;
        let buft = backends[0].buffer_type();
        let t = Instant::now();
        let place = |info: &crate::gguf::TensorInfo| layout.place(info);
        // An arena is filled by its own node's CPUs (the reader pins its workers there).
        let topo = crate::hw::numa::Topology::detect().ok();
        let mut opts = crate::load_io::Options::configured();
        if layout.arenas.is_some() {
            opts.topology = topo.as_ref();
        }
        let head_copy = [self::layout::HEAD_COPY];
        if layout.head_copy {
            opts.aliases = &head_copy;
        }
        // Routed experts that do not fit, read from the checkpoint as routed (#560).
        // Over two machines (#562) every weight of the share is in memory: no SSD tier.
        let ssd_layers = if layout.node.is_some() {
            None
        } else {
            ssd_tier::plan(&cfg, &gguf, &layout)?
        };
        let mut skip = ssd_layers
            .as_deref()
            .map(crate::residency::ssd_experts::skipped_tensors)
            .unwrap_or_default();
        // Routed experts that do not fit in the host memory of a discrete-GPU machine: a
        // bounded set of RAM slots, the rest read from the checkpoint as routed (#37).
        let host_tier = if ssd_layers.is_some() {
            None
        } else {
            ssd_tier::host_tier_plan(&cfg, &gguf, &layout)?
        };
        if host_tier.is_some() {
            let n_layer = crate::model::core::Hparams::from_gguf(&gguf)?.n_layer;
            skip.extend(crate::residency::host_tier::skipped_tensors(n_layer));
            // The RAM is the experts': the n-gram table stays on the SSD.
            if cfg.ngram.io == crate::residency::lookup_table::TableIo::Auto {
                cfg.ngram.io = crate::residency::lookup_table::TableIo::Direct;
            }
            // The direct table's row cache is the share the tier left it (without `--ngram-ram`,
            // [`crate::residency::host_tier::bounded_table_cache`]).
            if cfg.ngram.io == crate::residency::lookup_table::TableIo::Direct
                && cfg.ngram.ram == crate::residency::lookup_table::RamBudget::Auto
                && cfg.ngram.ram_cache_bytes.is_none()
                && let Some(t) = &host_tier
            {
                cfg.ngram.ram_cache_bytes = Some(t.plan.table);
            }
            // Prompts lend the VRAM cache and run as staged passes
            // ([`crate::residency::host_tier`]), shorter ones than elsewhere: a chunk of an
            // unlent cache reads the checkpoint for what it routes to.
            if cfg.long_prompts.min_tokens == LongPrompts::default().min_tokens {
                cfg.long_prompts.min_tokens = ssd_tier::HOST_TIER_LONG;
            }
        }
        // The same machine and model with every routed expert in host memory (no tier): the
        // saved routing heat and the KV tail's lend below serve its VRAM slots all the same.
        let tier_whole = host_tier.is_none()
            && ssd_layers.is_none()
            && ssd_tier::host_tier_applies(&cfg, &gguf, &layout)?;
        // The routing heat of the last run fills the VRAM slots (and the tier's RAM slots) at
        // load.
        if (host_tier.is_some() || tier_whole) && cfg.residency.profile.is_none() {
            cfg.residency.tier_heat = ssd_tier::host_tier_heat_path(&gguf);
        }
        // With every routed expert in host memory, that heat sizes the layers too (#37 round
        // 17: +1.2% decode on a 24 GB card). `LEGION_DEBUG_HEAT_SIZES=0` keeps even sizes, for
        // A/B runs.
        cfg.residency.tier_heat_sizes = tier_whole
            && cfg.residency.tier_heat.is_some()
            && std::env::var_os("LEGION_DEBUG_HEAT_SIZES").is_none_or(|v| v != "0");
        // #37: there, prompt steps up to a few thousand tokens copy only the experts their
        // tokens route to (`crate::residency::route_gate`; `LEGION_DEBUG_ROUTE_GATE=0` copies
        // every uncached expert, as before). The output is the same either way.
        if tier_whole && layout.stages.len() == 1 {
            cfg.residency.route_gate = crate::residency::route_gate::gate_upto();
        }
        // With the bounded host tier too, whose passes then read from the checkpoint only the
        // experts the tokens route to (`LEGION_DEBUG_ROUTE_GATE_TIER=0`: every one, as before).
        if host_tier.is_some() && layout.stages.len() == 1 {
            cfg.residency.route_gate = crate::residency::route_gate::tier_gate_upto();
        }
        // There, short prompts borrow the cache for routing-gated staging too (#37).
        let route_gated = short_gate_steps(
            cfg.residency.route_gate,
            cfg.residency.stage_pieces,
            layout.stages.len(),
        );
        // Its one GPU's reserve beside the cache, where `--expert-cache-reserve-mib` is at its
        // default: what was measured in use there, not the layer splits' share.
        if (host_tier.is_some() || tier_whole)
            && cfg.residency.cache_reserve == crate::residency::CACHE_RESERVE
        {
            // A long prompt's lend leaves free what it did with the default reserve: the staged
            // passes are sized to it.
            cfg.residency.lend_reserve = Some(ssd_tier::HOST_TIER_LEND_RESERVE);
            cfg.residency.cache_reserve = ssd_tier::HOST_TIER_RESERVE;
            // One stage's shared host memory is the embeddings moved off the tier's GPU.
            if host_tier.is_some() && layout.shared_host.is_some() && layout.stages.len() == 1 {
                cfg.residency.cache_reserve += ssd_tier::HOST_TIER_EMBD_RESERVE;
            }
        }
        // Every routed expert in host memory there: more swaps a pass, where
        // `--expert-swaps` is not given (placement only).
        if tier_whole && !cfg.residency.swaps_given {
            cfg.residency.swaps.budget = ssd_tier::HOST_TIER_WHOLE_SWAPS;
        }
        // And a lower swap margin (#1371), where `--expert-swap-margin` is not given, with the
        // slots long prompts keep out of its churn (placement only).
        if tier_whole && !cfg.residency.margin_given {
            cfg.residency.swaps.margin = ssd_tier::HOST_TIER_WHOLE_MARGIN;
            cfg.residency.kept_bonus = ssd_tier::HOST_TIER_WHOLE_KEPT_BONUS;
        }
        // The other machine's layers and head.
        let hp_file = crate::model::core::Hparams::from_gguf(&gguf)?;
        skip.extend(layout.node_skipped(&gguf, hp_file.n_layer));
        // GLM-5.3-Flash's MTP layer when nothing drafts with it (#632).
        let drafting_mtp = drafts_with_mtp_head(&cfg.spec);
        // GLM-5's (`glm-dsa`, no MTP drafting yet) sits after its blocks, which a looped
        // GLM-5.4 runs as more layer slots than it has.
        let mtp_layer =
            crate::model::glm_dsa::params(&hp_file).map_or(hp_file.n_layer, |p| p.n_phys);
        skip.extend(unused_mtp_tensors(
            gguf.tensors().iter().map(|t| t.name.as_str()),
            hp_file.arch.name(),
            mtp_layer,
            drafting_mtp,
        ));
        // The model's own MTP layer when `--spec-draft` names the head that drafts (#1394).
        skip.extend(replaced_mtp_tensors(
            gguf.tensors().iter().map(|t| t.name.as_str()),
            hp_file.arch.name(),
            hp_file.n_layer,
            drafting_mtp && cfg.spec.draft.is_some(),
        ));
        // DeepSeek-V4.1-Flash's Engram tables: read through a lookup table, never mapped (or
        // read ahead) as weights (#591).
        let engram = crate::model::deepseek41::engram::lookup_table(&gguf, &hp_file);
        if let Some((_, names)) = &engram {
            skip.extend(names.iter().cloned());
        }
        // A safetensors n-gram table spread over several files: read in place through its
        // lookup table (on the CPU too), never gathered into memory as a weight.
        let ngram_gathered =
            hp_file.arch.ngram_table() && crate::model::qwen4::ngram_table_gathered(&gguf);
        if ngram_gathered {
            skip.push(crate::model::qwen4::NGRAM_TABLE.to_string());
        }
        // GLM's parallel steps: the GPUs' shards and mirrors load with the weights, in place
        // of the tensors they split.
        let glm_plan = if layout.glm_par {
            if ssd_layers.is_some() {
                return Err(LoadError::Device(
                    "--glm-parallel-decode needs every routed expert in memory (no SSD tier)"
                        .into(),
                ));
            }
            if let Some(why) = glm_par_spec_refusal(&cfg.spec) {
                return Err(LoadError::Device(why.into()));
            }
            if cfg.kv_host_tokens.is_some_and(|t| t > 0) {
                return Err(LoadError::Device(
                    "--glm-parallel-decode has no KV host tier yet".into(),
                ));
            }
            glm_par_steps(&mut cfg);
            Some(glm_par_plan(&gguf, &layout, &cfg)?)
        } else {
            None
        };
        let (glm_extra, glm_recipes) = match glm_plan.as_ref() {
            Some((_, t)) => {
                skip.extend(t.skip.iter().cloned());
                (t.extra.clone(), Some(&t.recipes))
            }
            None => (Vec::new(), None),
        };
        // `--dense-fp8 --dense-fp8-prompt` (#1183): every step reads the FP8 copies (prompt
        // steps where `Model::set_dense_fp8_prompt` takes the flag, below), so the BF16
        // weights they copy stay out of the load: their bytes go to the KV pool and the step
        // buffers, which are sized to the memory left.
        let (dense_left, dense_bytes) = crate::hf::dense_fp8::left_out(
            &crate::hf::dense_fp8::listed(&gguf),
            cfg.dense_fp8_prompt && crate::model::fp8::fp8_mma(),
            // (Not those left out already: another machine's layers.)
            |n| {
                if skip.iter().any(|s| s == n) {
                    return None;
                }
                gguf.tensor(n).map(|t| t.size)
            },
        );
        if !dense_left.is_empty() {
            // (The file's sizes: under `--tp-rank` this rank leaves out only its share.)
            tracing::info!(
                weights = dense_left.len(),
                file_gib = dense_bytes as f64 / (1u64 << 30) as f64,
                rank_share = cfg.tp_net.is_some(),
                "--dense-fp8-prompt: the BF16 weights with FP8 copies are not loaded (every \
                 step reads the copies)"
            );
            skip.extend(dense_left);
        }
        opts.skip = &skip;
        opts.extra = &glm_extra;
        opts.extra_recipes = glm_recipes;
        // The page cache an earlier load left behind out of the way of the weights.
        let drop_cache =
            release_load_cache(cfg.keep_load_cache, device.map(crate::ggml::Device::kind));
        if drop_cache {
            gguf.release_page_cache();
        }
        // And while the load reads, wherever little memory is left (#1456).
        let mut cache_watch = drop_cache.then(|| {
            let files = gguf.file_cache();
            load_cache::Watch::start(load_cache::mem_free, move || files.release())
        });
        let mut model = Model::load_converted(&gguf, place, &opts, cfg.fp16)?;
        if let Some(s) = &tp_start {
            let first = layout.stages.iter().map(|(_, r)| r.start).collect();
            s.set_sums(&mut model, first);
        }
        if cfg.tp_pair.is_some() && cfg.tp_prefill == TpPrefill::Tokens {
            model.set_pair_shares(crate::model::core::shares::PAIR_MIN_TOKENS);
            tracing::info!(
                min_tokens = crate::model::core::shares::PAIR_MIN_TOKENS,
                "--tp-prefill tokens: big steps share out the mixers and the sparse attention's \
                 scores by tokens"
            );
        }
        if let Some((rank, ranks, place)) = tp_node::moe_ep(&cfg) {
            model.set_tp_moe_ep(rank, ranks, place)?;
        } else if let Some(t) = &cfg.tp_net
            && crate::model::deepseek41::params(&model.hp).is_some()
        {
            // DeepSeek-V4.1-Flash's shares hold whole experts ([`tp_net::shard::deepseek41`]).
            model.set_tp_moe_ep(t.rank, t.n_ranks(), None)?;
        }
        if let Some(layers) = &ssd_layers {
            let tier = ssd_tier::build(&cfg, &gguf, &layout, &model.hp, layers)?;
            model.set_ssd_experts(tier);
        }
        if let Some(plan) = &host_tier {
            let tier = ssd_tier::host_tier_build(&cfg, &gguf, &layout, &model.hp, plan)?;
            model.set_host_tier(tier);
        }
        if cfg.pair_tp {
            pair_tp::set_up(&cfg, &mut model, &layout)?;
        }
        if layout.head_copy
            && let Some(head) = model.weights().get(self::layout::HEAD_COPY.0)
        {
            tracing::info!(
                stage = layout.stages.len() - 1,
                mib = head.nbytes() as f64 / (1u64 << 20) as f64,
                "tied LM head: a copy of the token embeddings on the last GPU"
            );
        }
        if cfg.gemma4_compact_global_kv {
            gemma4_compact_global_kv(&mut model, cfg.cache_types);
        }
        let glm = crate::model::glm5next::params(&model.hp).is_some();
        // Inkling-2's decode steps capture the GLM and DeepSeek ops of its graph (#1221);
        // every other model's captures stay as they were.
        crate::model::core::stage_ops::set_inkling_shared(
            crate::model::inkling2::params(&model.hp).is_some(),
        );
        let short_gate =
            short_gate_on(glm || crate::model::deepseek41::params(&model.hp).is_some());
        let route_gated = route_gated
            && host_tier.as_ref().is_none_or(|t| {
                crate::residency::host_tier::slot_learn()
                    || short_gate_ram(t.plan.slots, model.hp.n_expert as usize)
            });
        let long_prompts = LongPrompts {
            short_min_tokens: Some(cfg.long_prompts.short_min_tokens.unwrap_or_else(|| {
                short_prompt_default(glm, layout.stages.len(), short_gate && route_gated)
            })),
            short_image_tokens: Some(
                (cfg.long_prompts.short_image_tokens)
                    .unwrap_or_else(|| short_image_default(layout.stages.len(), short_gate)),
            ),
            ..cfg.long_prompts
        };
        if let Some(prune) = &cfg.glm_prune {
            if crate::model::glm5next::params(&model.hp).is_none() {
                return Err(LoadError::Device(
                    "--glm-prune: not a GLM-5.3-Flash model".into(),
                ));
            }
            let n = crate::model::glm5next::soft_prune(&model, prune)?;
            tracing::info!(
                pairs = n,
                penalty = prune.penalty,
                "--glm-prune: soft-pruned experts"
            );
        }
        // A cache split by heads is gathered cell by cell (see `Model::set_cell_gather`).
        model.set_cell_gather(cfg.tp > 1 || cfg.cell_gather);
        let integrated = device.is_some_and(|d| d.kind() == crate::ggml::DeviceKind::IntegratedGpu);
        let k_given = cfg.spec.k > 0;
        if cfg.spec.k == 0 {
            cfg.spec.k = default_spec_k(
                model.hp.arch.name(),
                model.hp.arch.default_spec_k(),
                integrated,
                cfg.spec.kind == crate::spec::SpecKind::Mtp,
                cfg.tp_pair.as_ref().is_some_and(|p| p.sum.over_host()),
            );
        }
        // A DSpark drafter of DeepSeek-V4.1-Flash drafts a fixed depth below its gate (#1408):
        // `--spec-k` where given, else the model's.
        if let Some(k) = default_dspark_fixed_k(
            model.hp.arch.name(),
            cfg.spec.kind == crate::spec::SpecKind::Dspark,
            cfg.spec.fixed,
        ) {
            if !k_given {
                cfg.spec.k = k;
            }
            cfg.spec.fixed_below_gate = true;
            tracing::info!(
                k = cfg.spec.k,
                "the model's DSpark depth: drafts this many every step below --spec-max-batch \
                 decoding sequences (--spec-k N sets it)"
            );
        }
        if nemochonk_mtp_fixed_below_gate(
            model.hp.arch.name(),
            cfg.spec.kind == crate::spec::SpecKind::Mtp,
            cfg.spec.fixed,
        ) {
            cfg.spec.fixed_below_gate = true;
            tracing::info!(
                k = cfg.spec.k,
                "NemoChonk MTP: drafts this many every step below --spec-max-batch decoding \
                 sequences (--spec-k N sets it)"
            );
        }
        if let Some((plan, _)) = &glm_plan {
            let k = drafting_mtp.then(|| cfg.spec.verify_k());
            let max_out = glm_par_out_rows(cfg.max_seqs, cfg.prefill_slots, k);
            set_glm_par(
                &mut model,
                &layout,
                plan.clone(),
                max_out,
                cfg.glm_exchange_peer,
                crate::model::glm5next::par::step_tokens(cfg.glm_prompt_step),
            )?;
        }
        let ngram = if device.is_some() || ngram_gathered {
            let pair = cfg.tp_pair.as_ref().map(|p| &*p.table);
            tp_pair::one_table(pair, &mut model, |model| {
                open_ngram_table(model, &gguf, &layout, topo.as_ref(), &cfg.ngram)
            })?
        } else {
            None
        };
        // On the CPU too: the weights left the tables out.
        let engram = match engram {
            Some((parts, _)) => Some(open_lookup_table(
                &mut model,
                parts,
                &layout,
                topo.as_ref(),
                &cfg.ngram,
                "Engram tables",
            )?),
            None => None,
        };
        model.keep_a8(cfg.nvfp4_act == crate::model::core::Nvfp4Act::A8);
        model.set_fp8_act(cfg.fp8_act);
        if model.set_dense_fp8_prompt(cfg.dense_fp8_prompt) {
            tracing::info!("--dense-fp8-prompt: prompt steps read the FP8 copies as W8A8 GEMMs");
        } else if cfg.dense_fp8_prompt {
            tracing::warn!(
                "--dense-fp8-prompt ignored: no FP8 copies in the model (--dense-fp8) or no FP8 \
                 tensor cores on this GPU"
            );
        }
        model.set_nvfp4_mm(cfg.nvfp4_mm);
        model.set_nvfp4_a4(cfg.nvfp4_a4);
        #[cfg(feature = "cuda")]
        warn_nvfp4_a4(&layout, cfg.nvfp4_a4);
        #[cfg(feature = "cuda")]
        let dev_caps = device
            .and_then(cuda_index)
            .and_then(crate::residency::cuda::caps);
        #[cfg(feature = "cuda")]
        let caps = dev_caps.map(|c| (c.cc_major, c.cc_minor, c.sms));
        #[cfg(not(feature = "cuda"))]
        let caps: Option<(i32, i32, i32)> = None;
        // The defaults that let step buffers spill into host memory (the expert cache taking
        // the prompt room, `--kv-vmm` on a 2-GPU split): a V100's, and a GH200's (#1215,
        // `unified::spill_default`; an AC922 and a GB10 as before).
        #[cfg(feature = "cuda")]
        let spill_default = crate::residency::unified::spill_default_here(
            dev_caps
                .as_ref()
                .map(crate::residency::unified::LinkAttrs::from),
        );
        #[cfg(not(feature = "cuda"))]
        let spill_default = false;
        let cc = caps.map(|c| (c.0, c.1));
        let cc_major = cc.map(|c| c.0);
        // V100 (#574): the GB10 prompt kernels too (Maya-S, 8K-token prompt 565 -> 804 tok/s), but
        // the plain Q6_K decode GEMV (the staged one ~11% slower there). Ampere (8.0 to 8.7,
        // #1212) likewise: without them its prompt products run linear_mm, no tensor cores; the
        // decode GEMV stays the plain one. The same bits.
        let volta = cc == Some((7, 0));
        let ampere = cc.is_some_and(crate::hw::per_device::ampere);
        if (volta || ampere) && cfg.switches.glm_gb10_linear.is_none() {
            crate::model::glm5next::ops::set_gb10_linear(true);
        }
        crate::model::glm5next::ops::set_gb10_gemv(!(volta || ampere));
        // #1405: BF16 weights still take the BF16 decode GEMV on V100 (~3.4x the plain one at
        // 1 token, ~3.8x at 4; the same bits)
        crate::model::glm5next::ops::set_bf16_mv(volta);
        // #594: long prompt steps' Q6_K products through F16 weights and linear_tc (sm_80+, the
        // same bits)
        crate::model::glm5next::ops::set_q6k_f16(cc_major.is_some_and(|m| m >= 8));
        crate::model::core::gdn_scan::set_gpu(cc);
        crate::model::core::gdn_mma::set_gpu(cc);
        crate::model::core::gdn::set_gpu(cc_major);
        crate::model::qwen4::set_xn16_gpu(cc);
        crate::model::core::mmq_preq::set_gpu(cc_major);
        crate::model::core::mmq_ids::set_gpu(cc);
        crate::model::core::mmq_few::set_gpu(cc);
        crate::model::core::mmid_group::set_gpu(cc);
        crate::model::core::nvfp4_once::set_gpu(cc);
        crate::model::core::nvfp4_mvq::set_gpu(cc);
        crate::model::qwen4::set_up_mix_gpu(cc_major, caps.map_or(0, |c| c.2));
        crate::model::q8_mmq::set_gpu(cc, caps.map_or(0, |c| c.2));
        // #1214: a GTX 16xx's prompt matmuls on dp4a (no tensor cores to run MMQ's MMA on).
        let tu11x = device
            .and_then(cuda_index)
            .is_some_and(crate::hw::per_device::turing_without_tensor_cores);
        crate::model::tu_mmq::set_gpu(if tu11x { caps.map_or(0, |c| c.2) } else { 0 });
        if tu11x && cfg.tu_attn_ffma {
            // After set_m884_prefill above (one prefill choice for the process; m8n8k4 is
            // sm_70's).
            crate::model::core::paged::set_ffma_prefill(true);
        }
        // #1214: decode steps over a quantized cache page where only the decode kernel reads it.
        if device.is_some() {
            model.set_quant_decode(cfg.paged_quant_decode);
            model.set_quant_prefill(cfg.paged_quant_prefill);
            if cfg.paged_quant_decode {
                let on = crate::model::core::paged::decode_reads_types(cfg.cache_types, true);
                tracing::info!(
                    on,
                    "--paged-quant-decode: decode steps read the quantized cache in place"
                );
            }
            if cfg.paged_quant_prefill {
                let on = !cfg.cache_types.is_f16()
                    && crate::model::core::paged::reads_types(cfg.cache_types, true);
                tracing::info!(
                    on,
                    "--paged-quant-prefill: every step reads the quantized cache in place"
                );
            }
            // Debug: sm_70 / sm_75's prefill kernels on a newer GPU (after the choices above).
            if std::env::var("LEGION_DEBUG_PAGED_WMMA").is_ok_and(|v| v == "1") {
                tracing::warn!("LEGION_DEBUG_PAGED_WMMA: prefill attention on the WMMA kernels");
                crate::model::core::paged::force_wmma_prefill();
            }
        }
        let mma16 = device.is_some() && crate::model::moe_ffn::mma16();
        let moe_kernel = resolve_moe_kernel(cfg.moe_kernel, mode, integrated, cc_major, mma16);
        if moe_kernel != cfg.moe_kernel {
            tracing::info!(?moe_kernel, ?cc_major, mma16, "routed experts of big steps");
        }
        model.set_moe_kernel(moe_kernel);
        let mtp = drafting_mtp;
        // Rank 0 of a model over two nodes: the MTP head runs on rank 1 (#560), which loads it,
        // keeps its cache and drafts there; this rank drafts through the link.
        let head_on_peer = layout.node.as_ref().is_some_and(|s| s.head_on_peer());
        if mtp && cfg.spec.draft_temperature > 0.0 {
            let par = splits_mtp_head(&cfg);
            if let Some(why) = spec::undrawn(layout.node.is_some(), par, cfg.draft_vocab_conv) {
                return Err(LoadError::Device(why));
            }
            model.keep_mtp_logits();
        }
        if cfg.mtp_window.is_some_and(|n| n > 0) && !mtp {
            tracing::warn!(
                mtp_window = cfg.mtp_window,
                "--mtp-window applies to an MTP head (--spec mtp) only: ignored"
            );
        }
        // Not given: the default, whose notes (a window past the context, say) are not warnings.
        let mtp_window_given = cfg.mtp_window.is_some();
        let mtp_window = cfg
            .mtp_window
            .unwrap_or_else(|| default_mtp_window(model.hp.arch.name(), mtp, integrated));
        // Before the executor reads them.
        // On a pair DFlash's verify steps too: its depth moves from round to round, and three
        // shared slots rebuilt the step's graph on both GPUs each time (#1467).
        let pair_dflash = cfg.tp_pair.is_some() && cfg.spec.kind == crate::spec::SpecKind::Dflash;
        if let Some((m, v)) = default_kept_graphs(model.hp.arch.name(), mtp || pair_dflash) {
            if cfg.switches.mtp_kept_graphs.is_none() {
                crate::model::core::set_mtp_kept_graphs(m);
            }
            if cfg.switches.verify_kept_graphs.is_none() {
                crate::model::core::set_verify_kept_graphs(v);
            }
        }
        // `--verify-warmup` (#1467): one sequence's verify graphs before the first request, and its
        // listed pools padded so that they last. Every rank alike: the shapes must agree.
        let verify_warm = model.hp.arch.name() == "qwen4exp"
            && (mtp || cfg.spec.kind == crate::spec::SpecKind::Dflash)
            && crate::model::core::verify_kept_graphs() > 0
            // Measured on two GPUs without peer access only.
            && (cfg.switches.verify_warmup)
                .unwrap_or(cfg.tp_pair.as_ref().is_some_and(|p| p.sum.over_host()));
        crate::model::qwen4::set_one_seq_pool_pad(if verify_warm {
            verify_warmup::POOL_PAD
        } else {
            0
        });
        // Several sequences' listed pools padded too (`--qsa-pool-pad-steps`), or a full batch's
        // verify graphs change shape every few steps: 16 users who get 256 tokens each at 1-6 drafts
        // go through ~100 shapes at 64 pools, 10 at 64 steps (#1467). Masked: the same bits.
        if verify_warm && cfg.switches.qsa_pool_pad_steps.is_none() {
            crate::model::qwen4::set_step_pool_steps(verify_warmup::SEVERAL_PAD_STEPS);
        }
        // `--spec-gate-cost-model` not given: the MTP head's cost model, not the gate, decides
        // its drafts at large batches where that is the default (#1374), before anything
        // below sizes for the drafting batch.
        if !cfg.spec.gate_cost_model_given
            && default_mtp_ungated(
                model.hp.arch.name(),
                mtp,
                cfg.spec.fixed,
                integrated,
                cfg.tp <= 1
                    && cfg.tp_pair.is_none()
                    && tp_start.is_none()
                    && layout.node.is_none()
                    && layout.stages.len() == 1,
                cfg.tp_pair.as_ref().is_some_and(|p| p.sum.over_host()),
            )
        {
            cfg.spec.gate_cost_model = false;
            tracing::info!(
                max_batch = cfg.spec.max_batch,
                "MTP drafts past --spec-max-batch where the depth policy finds they pay, on \
                 this kind of GPU (--spec-gate-cost-model on: gated as elsewhere)"
            );
        }
        let dflash =
            cfg.spec.kind == crate::spec::SpecKind::Dflash && cfg.spec.model_drafter.is_none();
        // `--spec-draft-vocab-list` (#1394): the qwen4exp head drafts over the list's tokens
        // and --spec-draft-vocab's first rows, if given.
        let mut vocab_list = false;
        // A DFlash drafter's list (#1394): the drafter cuts the head it borrows to its rows.
        let mut dflash_list = None;
        if let Some(list) = cfg.draft_vocab_list.as_deref() {
            let splittable =
                cfg.tp <= 1 && cfg.tp_pair.is_none() && tp_start.is_none() && layout.node.is_none();
            match draft_vocab_list_unused(mtp, dflash, model.hp.arch.name(), splittable) {
                Some(why) => tracing::warn!(list, "{why}"),
                // Whether the drafter borrows the target's head, which is what a list cuts,
                // shows when it loads: a list that cannot be read fails it only then.
                None if dflash => {
                    let n_vocab = model.hp.n_vocab as usize;
                    match dflash_list_rows(list, cfg.draft_vocab, n_vocab) {
                        Err(e) => dflash_list = Some(Err(e)),
                        Ok(None) => tracing::warn!(
                            list,
                            draft_vocab = cfg.draft_vocab,
                            "--spec-draft-vocab-list with --spec-draft-vocab covers the whole \
                             vocabulary: no effect"
                        ),
                        Ok(Some(ids)) => {
                            tracing::info!(
                                list,
                                first = cfg.draft_vocab,
                                rows = ids.len(),
                                conversation_rows = cfg.draft_vocab_conv,
                                "DFlash drafts over a token list"
                            );
                            dflash_list = Some(Ok(ids));
                        }
                    }
                    vocab_list = true;
                }
                None => {
                    let n_vocab = model.hp.n_vocab as usize;
                    let ids = crate::spec::draft_vocab::load(list, n_vocab)
                        .map_err(|e| LoadError::Device(format!("--spec-draft-vocab-list: {e}")))?;
                    match crate::spec::draft_vocab::rows(ids, cfg.draft_vocab, n_vocab) {
                        None => tracing::warn!(
                            list,
                            draft_vocab = cfg.draft_vocab,
                            "--spec-draft-vocab-list with --spec-draft-vocab covers the whole \
                             vocabulary: no effect"
                        ),
                        Some(ids) => {
                            tracing::info!(
                                list,
                                first = cfg.draft_vocab,
                                rows = ids.len(),
                                "MTP drafts over a token list"
                            );
                            model.set_draft_ids(ids);
                            // `--spec-draft-vocab-conv`: each sequence's conversation tokens
                            // the list lacks too (Basalt's context rows).
                            if cfg.draft_vocab_conv > 0 {
                                tracing::info!(
                                    rows = cfg.draft_vocab_conv,
                                    "MTP drafts over the list and each conversation's own \
                                     tokens outside it"
                                );
                                model.set_draft_conv(cfg.draft_vocab_conv);
                            }
                        }
                    }
                    vocab_list = true;
                }
            }
        }
        if cfg.draft_vocab_conv > 0 && model.draft_ids().is_none() && dflash_list.is_none() {
            tracing::warn!(
                "--spec-draft-vocab-conv adds rows to a --spec-draft-vocab-list head: ignored"
            );
        }
        // The rows of the target's head a DFlash drafter scores its drafts with (0: all).
        // With a list, --spec-draft-vocab only joins it (above): no first-rows limit of its
        // own, also where the two cover the whole vocabulary.
        let draft_vocab = if vocab_list { 0 } else { cfg.draft_vocab };
        let mut dflash_vocab = 0;
        match draft_vocab_unused(
            draft_vocab,
            mtp,
            dflash,
            model.hp.arch.name(),
            model.hp.n_vocab,
        ) {
            Some(why) => tracing::warn!(draft_vocab, "{why}"),
            None if dflash => dflash_vocab = draft_vocab,
            None => {
                model.set_draft_vocab(draft_vocab);
                // GLM-5.3-Flash: the number tokens too, which its vocabulary keeps far past
                // the first rows (#1172).
                if model.hp.arch.name() == "glm5-next"
                    && let Some(ids) = model.glm_draft_ids(|i| tokenizer.token_to_piece(i))
                {
                    tracing::info!(
                        draft_vocab,
                        rows = ids.len(),
                        "MTP drafts over the first tokens and the number tokens"
                    );
                    model.set_draft_ids(ids);
                }
            }
        }
        if mtp && !head_on_peer && !model.has_mtp() {
            // The head's GGUF, else a safetensors checkpoint's own head (`mtp.*`), as shipped.
            let head = match cfg.spec.draft.as_ref() {
                Some(path) => open_mtp_draft(path, &cfg, &model.hp)?,
                None if cfg.model_path.is_dir() => {
                    let hf = crate::hf::OpenOptions {
                        fp8: cfg.hf_fp8,
                        mtp_sparse_head: cfg.mtp_sparse_head,
                        ..Default::default()
                    };
                    crate::hf::open_mtp(&cfg.model_path, &hf)?
                }
                // A Basalt pack's own MTP layer.
                None if crate::basalt::is_pack(&cfg.model_path) => {
                    crate::basalt::open_mtp(&cfg.model_path, cfg.mtp_sparse_head)?
                }
                None => {
                    return Err(LoadError::Device(
                        "the model has no MTP head: pass its GGUF with --spec-draft".into(),
                    ));
                }
            };
            // On the last stage, where the head runs (a Gemma 4 assistant's blocks are
            // numbered from 0, which `place` puts on the first stage).
            let head = tp_node::mtp_share(&cfg, head, &model.hp)?;
            model.load_mtp(&head, |info: &crate::gguf::TensorInfo| {
                layout.place_mtp(info)
            })?;
            if drop_cache {
                head.release_page_cache();
            }
            if let Some(path) = &cfg.spec.draft {
                tracing::info!(
                    file = %path.display(),
                    "MTP drafts with --spec-draft's head, not with a layer of the model's own"
                );
            }
        } else if mtp && !head_on_peer {
            match &cfg.spec.draft {
                Some(path) => tracing::warn!(
                    file = %path.display(),
                    "--spec-draft ignored: this {} model has an MTP layer of its own, which drafts",
                    model.hp.arch.name()
                ),
                None => tracing::info!("MTP drafts with the model's own layer"),
            }
        }
        // GPUs that cannot read pageable memory: their experts in host memory registered.
        if device.is_some() {
            register_host_experts(&mut model, &layout)?;
        }
        // `--control-vector`: next to the layers it applies to, before the caches are sized.
        let control_vector = match (&cfg.control_vector, &fixed_vector) {
            (Some(o), Some(v)) => {
                model_meta.control_vector = Some(steering::describe(&o.path, v, true));
                Some(steering::Vector::new(v, true))
            }
            (Some(o), None) => {
                let v = crate::model::core::cvec::ControlVector::open(
                    o,
                    &model.hp,
                    gguf.architecture().as_deref().unwrap_or_default(),
                )
                .map_err(LoadError::Device)?;
                model.set_control_vector(Some(&v))?;
                let info = steering::describe(&o.path, &v, false);
                tracing::info!(
                    file = %info.file,
                    mode = %info.mode,
                    scale = info.scale,
                    default = %info.default,
                    layers = ?v.layers().collect::<Vec<_>>(),
                    rank = v.rank(),
                    "control vector loaded: {}",
                    if v.default_on {
                        "every reply is steered unless its request says \"control_vector\": false"
                    } else {
                        "only requests with \"control_vector\": true (or a factor) are steered"
                    }
                );
                model_meta.control_vector = Some(info);
                Some(steering::Vector::new(&v, false))
            }
            (None, _) => None,
        };
        // The MoE routers' BF16 copies (#836) before the caches take the memory left.
        model.prepare_router_bf16(&mut backends);
        // And `--bf16-pack`'s packed copies (#1422).
        model.prepare_bf16_pack();
        model.prepare_nc_hc(&mut backends);
        // What the load read out of the way of the KV cache and the step buffers.
        if drop_cache {
            gguf.release_page_cache();
        }
        if device.is_some() {
            // Each stage's own layers only, converted weights and the MTP head included (Strata-AC922
            // fd96643 logs the same split).
            let gib: Vec<f64> = layout
                .stage_bytes_with_mtp(model.weights(), model.mtp_weights())
                .iter()
                .map(|&b| (b as f64 / (1u64 << 30) as f64 * 100.0).round() / 100.0)
                .collect();
            let layers: Vec<_> = layout.stages.iter().map(|(_, r)| r.clone()).collect();
            tracing::info!(?layers, weights_gib = ?gib, weights_fp16 = ?cfg.fp16.mode, "weights per stage");
        }
        let hp = model.hp.clone();
        // The vision tower: on a discrete GPU loaded before the KV pool and the expert cache
        // are sized, so its weights are in use then, and its largest image's scratch is kept
        // free of the pool (every expert in VRAM, `tower_kv_reserve`), of the cache or of the
        // kept step graphs (host experts). Elsewhere after the pool (`tower_before_kv`).
        let vision_arch = gguf.architecture().unwrap_or_default();
        // The tower runs on the first stage's GPU (#1195), the CPU without one. Local tensor
        // parallelism's one stage is the meta device: the tower takes its first GPU (#1217).
        let vision_dev = (layout.tp_devices.first().copied())
            .or_else(|| layout.stages.first().and_then(|(d, _)| *d));
        let vision_gpu = (vision_dev.and_then(cuda_index)).filter(|_| cfg.mmproj_mode.on_gpu());
        let vision_early = tower_before_kv(vision_dev.map(|d| d.kind()));
        // Under tensor parallelism only rank 0 loads it (#1195 stage D).
        let vision_follower = tp_start.as_ref().is_some_and(|s| s.rank() > 0);
        // An image whose tokens see each other runs whole (#1217): steps and micro-chunks of
        // up to this many tokens for it, and rings that hold them.
        let image_step = largest_image(&cfg, hp.arch.image_tokens_bidirectional());
        let mut vision = if vision_early {
            load_vision(
                &cfg,
                &vision_arch,
                hp.n_embd as usize,
                &tokenizer,
                vision_gpu,
                vision_follower,
            )?
        } else {
            None
        };
        // Tensor parallelism on this machine's GPUs (one meta device): what images need there
        // comes out of the chat history's VRAM, so they keep as little of it as they can
        // (#1488).
        let local_tp =
            !layout.tp_devices.is_empty() && cfg.tp_net.is_none() && cfg.tp_pair.is_none();
        #[cfg(feature = "cuda")]
        if local_tp {
            // Before the fit, which counts what is free then (#1523).
            let mut heads: Vec<i64> = (0..hp.n_layer).map(|il| hp.kv_dims(il).0).collect();
            heads.sort_unstable();
            heads.dedup();
            let cache = [cfg.cache_types.k, cfg.cache_types.v].map(|t| t.ggml() as u32);
            let weights = (std::iter::once(model.weights()).chain(model.mtp_weights()))
                .flat_map(|w| w.types())
                .collect::<std::collections::BTreeSet<u32>>();
            let weights: Vec<u32> = weights.into_iter().collect();
            let gpus: Vec<usize> = (layout.tp_devices.iter())
                .filter_map(|d| cuda_index(*d))
                .collect();
            crate::ggml::gpu_full::kernels::load(&gpus, |name| {
                crate::ggml::gpu_full::names::wanted(name, &heads, &cache, &weights)
            });
        }
        // The mode the tower runs in: one without a host copy keeps its weights in VRAM.
        let vision_mode = vision.as_ref().map_or(cfg.mmproj_mode, |v| v.mode());
        let vision_lean = image_room::lean(local_tp, vision_early, image_step, vision_mode);
        // The GPU tower's scratch at the largest image (0 on the CPU, or not loaded yet).
        let early_scratch = vision.as_ref().map_or(0, |v| v.gpu_scratch_bytes());
        let max_seqs = cfg.max_seqs.max(1);
        let prefill_slots = cfg.prefill_slots.max(1);
        // Every chat's states beside every chat's KV (#1528), where they take no VRAM.
        if cfg.prefix_cache_states_auto
            && cfg.prefix_cache_states > 0
            && saved_states_host(
                mode == ExpertMode::Cache,
                (layout.stages.iter())
                    .all(|(d, _)| d.is_some_and(|d| d.kind() == crate::ggml::DeviceKind::Gpu)),
                1,
                hp.has_slot_state(),
                cfg.tp,
                cfg.switches.saved_states_vram,
            )
        {
            cfg.prefix_cache_states = chat_states(cfg.prefix_cache_states, max_seqs);
        }
        // And slots for the ends of a long prompt's last steps (#1434).
        let step_slots = match cfg.prefix_cache_states {
            0 => 0,
            _ if !hp.has_slot_state() => 0,
            _ => super::saved_states::STEP_SLOTS,
        };
        // And where the latest user message starts, for a model that asks for it.
        let message_slots = match step_slots {
            0 => 0,
            _ if !hp.arch.saves_messages() => 0,
            _ => super::saved_states::MESSAGE_SLOTS,
        };
        let mut saved_slots = cfg.prefix_cache_states + step_slots + message_slots;
        // With the expert cache on discrete GPUs the saved states live in pinned host memory:
        // their VRAM goes to expert slots (#441). Also when a context does not fit beside them
        // in VRAM (`saved_states_make_room`, below).
        let mut saved_host = saved_states_host(
            mode == ExpertMode::Cache,
            layout
                .stages
                .iter()
                .all(|(d, _)| d.is_some_and(|d| d.kind() == crate::ggml::DeviceKind::Gpu)),
            saved_slots,
            hp.has_slot_state(),
            cfg.tp,
            cfg.switches.saved_states_vram,
        );
        let target = TargetInfo {
            n_layer: hp.n_layer,
            n_embd: hp.n_embd as usize,
            n_vocab: hp.n_vocab as usize,
            model: cfg.model_path.clone(),
            draft: cfg.spec.draft.clone(),
            gpu: device.is_some(),
            threads: cfg.threads,
            ctx_size: cfg.ctx_size,
            max_seqs: max_seqs + prefill_slots,
            use_ref: cfg.use_ref,
            reads: hp.arch.drafter_reads(&hp),
        };
        // One GPU of one machine: no tensor parallelism, no second stage or node.
        let one_gpu = cfg.tp <= 1
            && cfg.tp_pair.is_none()
            && tp_start.is_none()
            && layout.node.is_none()
            && layout.stages.len() == 1;
        // #1373's DFlash defaults (held take-ins, a 4-bit head, ungated, a shared depth prior)
        // apply to qwen4exp targets only, whose DFlash drafting is new with it; other targets'
        // DFlash commands keep their output unless the flags ask for them.
        let qwen4exp = hp.arch.name() == "qwen4exp";
        // Held take-ins also for Muse Glimmer's DFlash drafter (#1377): gated at 8+ users, it
        // took each sequence's step in alone, 16 small graphs a step at 16 users. Not with a
        // fixed depth (--spec-fixed, --deterministic), whose rounds always draft.
        let muse = hp.arch.name() == crate::model::muse::ARCH && !cfg.spec.fixed;
        // Nor by default where `--tp 2` splits it over two GPUs with peer access: not measured.
        let near_split = tp_node::splits_drafter(&cfg)
            && cfg.tp_pair.as_ref().is_some_and(|p| !p.sum.over_host());
        let holds = default_hold_take_ins(qwen4exp, muse, near_split);
        cfg.spec.draft_hold_take_ins.get_or_insert(holds);
        // And one draft pass for every drafting user (#1377): it drafted each one alone, a
        // read of the 202K-row head each.
        cfg.spec.draft_one_pass.get_or_insert(muse);
        cfg.spec.draft_shared_prior.get_or_insert(qwen4exp);
        // And short draft passes for a Q4_K one's large batches on one integrated GPU (#1460).
        let muse_q4k = muse
            && mostly_q4k(hp.n_layer, |il| {
                let gate = model.w(&format!("blk.{il}.ffn_gate.weight")).ok()?;
                Some(gate.ty())
            });
        if cfg.spec.draft_short_block_from.is_none() {
            cfg.spec.draft_short_block_from = default_short_block_from(
                hp.arch.name(),
                dflash,
                cfg.spec.fixed,
                integrated && one_gpu,
                muse_q4k,
            );
        }
        // `--spec-max-batch` not given: the model's default where it has one (#1377).
        if !cfg.spec.max_batch_given
            && let Some(n) = default_max_batch(
                hp.arch.name(),
                dflash,
                cfg.spec.draft_one_pass == Some(true),
                cfg.spec.fixed,
                integrated && one_gpu,
            )
            .or_else(|| {
                default_dspark_max_batch(
                    hp.arch.name(),
                    cfg.spec.kind == crate::spec::SpecKind::Dspark,
                )
            })
            .or_else(|| {
                default_nemochonk_mtp_max_batch(
                    hp.arch.name(),
                    cfg.spec.kind == crate::spec::SpecKind::Mtp,
                )
            })
        {
            cfg.spec.max_batch = n;
            tracing::info!(
                max_batch = n,
                "the model's --spec-max-batch default: its drafter drafts below this many \
                 decoding sequences (--spec-max-batch N sets it)"
            );
        }
        // `--spec-gated-depth` not given: the model's default where it has one (#1377).
        if cfg.spec.gated_depth.is_none()
            && let Some(n) = default_gated_depth(
                hp.arch.name(),
                dflash,
                cfg.spec.draft_one_pass == Some(true),
                cfg.spec.fixed,
                integrated && one_gpu,
            )
        {
            cfg.spec.gated_depth = Some(n);
            tracing::info!(
                gated_depth = n,
                max_batch = cfg.spec.max_batch,
                "the model's --spec-gated-depth default on this integrated GPU: DFlash drafts \
                 at most this deep from --spec-max-batch decoding sequences on"
            );
        }
        let mut drafting = match tp_node::rank0_drafting(&cfg)? {
            Some(d) => d,
            None => {
                let share = tp_node::draft_share(&cfg, tp_start.as_ref());
                // A qwen4exp target's DFlash drafter scores with a 4-bit copy of a 16-bit head
                // on one integrated GPU unless `--spec-draft-lm-head model` (#1373).
                let auto_q4 = qwen4exp && integrated && one_gpu;
                let vocab = spec::DflashVocab {
                    first: dflash_vocab,
                    list: dflash_list.take(),
                    conv: cfg.draft_vocab_conv,
                };
                // The drafter sits on the first GPU of a pair, beside half of the target (#1467): its
                // embeddings' VRAM goes to the target (NemoChonk with DFlash 2 on two V100s: 1,576
                // cached experts there instead of 1,067, decode 5-7% faster).
                let embd_host = cfg.tp_pair.is_some()
                    && !integrated
                    && target.gpu
                    && model.w("output.weight").is_ok();
                Drafting::new(
                    &cfg.spec,
                    &target,
                    vocab,
                    share,
                    auto_q4,
                    !integrated,
                    embd_host,
                )
                .map_err(LoadError::Device)?
            }
        };
        // `--spec-gated-depth` and `--spec-gate-queued` are for model drafters (#1377):
        // model-free drafters (n-gram) and MTP heads keep the gate as it was, nothing past
        // `--spec-max-batch` and only the decoding sequences counted.
        if !gate_options_apply(&drafting) {
            cfg.spec.gated_depth = None;
            cfg.spec.gate_queued = false;
        }
        // A block drafter drafts its whole block in one pass: up to all of it without `--spec-k`
        // (the depth policy picks less where verify rows cost).
        if let (false, Some(n)) = (k_given, drafting.block_drafts()) {
            cfg.spec.k = n;
        }
        // `--spec-gate-cost-model` not given: a qwen4exp target's block drafter's cost model,
        // not the gate, decides its depth at many users on one integrated GPU (#1373), and
        // Muse Glimmer's with `--tp 2` without peer access, or a Q4_K one on one integrated GPU
        // (#1460).
        if !cfg.spec.gate_cost_model_given
            && default_block_ungated(
                hp.arch.name(),
                drafting.block_drafts().is_some(),
                cfg.spec.fixed,
                integrated,
                one_gpu,
                cfg.tp_pair.as_ref().is_some_and(|p| p.sum.over_host()),
                muse_q4k && !cfg.spec.max_batch_given,
            )
        {
            cfg.spec.gate_cost_model = false;
            tracing::info!(
                max_batch = cfg.spec.max_batch,
                "the block drafter drafts past --spec-max-batch where the depth policy finds \
                 it pays (--spec-gate-cost-model on: gated as elsewhere)"
            );
        }
        // `--spec-draft-tree`: refused where a tree would not run, never a silent line.
        if cfg.spec.draft_tree > 1 {
            // The paged kernel is built for compute capability 8.0 and newer; gather runs anywhere.
            let old_gpu = cfg.attention != crate::model::core::Attention::Gather
                && (device
                    .and_then(cuda_index)
                    .and_then(crate::hw::per_device::cc))
                .is_some_and(|cc| cc < (8, 0));
            let arch = hp.arch.name();
            let kernels = device.is_none()
                || cfg.attention == crate::model::core::Attention::Gather
                || model.tree_kernels_fit();
            if let Some(why) =
                draft_tree::unsupported(arch, &cfg, &drafting, one_gpu, old_gpu, kernels)
            {
                return Err(LoadError::Device(why));
            }
            tracing::info!(
                max_rows = cfg.spec.draft_tree,
                max_seqs = crate::spec::tree::MAX_SEQS,
                "draft trees: up to max_rows rows a sequence, plain lines past max_seqs decoding \
                 sequences and under a grammar"
            );
        }
        // `--spec-draft-repeat`: as above.
        if cfg.spec.draft_repeat > 0 {
            let (arch, rows) = (hp.arch.name(), cfg.spec.draft_repeat);
            let k = draft_repeat::whole(cfg.spec.k, &drafting);
            let why = draft_repeat::unsupported(arch, &drafting, one_gpu, rows, k);
            if let Some(why) = why {
                return Err(LoadError::Device(why));
            }
            tracing::info!(
                max_rows = rows,
                min_match = crate::spec::repeat::MIN_MATCH,
                "a sequence decoding alone drafts on behind its block from repeated text, up to \
                 max_rows rows"
            );
        }
        let spec_k = if drafting.is_on() {
            cfg.spec.verify_k()
        } else {
            0
        };
        // What a DFlash or DSpark drafter reads of the target and at which layers (#1418): every
        // rank of `--tp-rank` sets it, also the ones that leave the drafting to rank 0.
        let drafter_taps = spec::drafter_taps(&cfg.spec, &hp.arch.drafter_reads(&hp), hp.n_layer)
            .map_err(|e| LoadError::Device(format!("--spec-draft: {e}")))?;
        if let Some((own, layers)) = drafter_taps.clone() {
            // Rank 0 finds this out when it loads the drafter.
            if let Some(l) = layers.iter().find(|&&l| l >= hp.n_layer) {
                return Err(LoadError::Device(format!(
                    "--spec-draft: the drafter reads target layer {l}, the target has {} layers",
                    hp.n_layer
                )));
            }
            let mean = stream_mean_taps(cfg.spec.draft_taps, own);
            if qwen4exp {
                tracing::info!(
                    ?layers,
                    stream_mean = mean,
                    "the drafter's reads of the target's layers (--spec-draft-taps)"
                );
                model.set_draft_taps(layers, mean);
            } else if cfg.spec.draft_taps != crate::spec::DraftTaps::Auto {
                tracing::warn!(
                    "--spec-draft-taps applies to hyper-connection targets (qwen4exp) only, not \
                     {}: ignored",
                    hp.arch.name()
                );
            }
        }
        if matches!(drafting, Drafting::Model(_)) && !hp.arch.external_drafters() {
            return Err(LoadError::Device(format!(
                "external model drafters are not supported for {} models",
                hp.arch.name()
            )));
        }
        // Sliding-window layers keep a ring of their window per sequence, where attention
        // reads the cache in place (paged); a sequence's step is at most a prompt chunk.
        let window = hp.arch.swa_window();
        // A quantized cache: the paged kernels dequantize q8_0 and q4_0 on sm_80+, the sparse
        // attention kernels on every GPU (K and V both quantized, #263); the gather path every
        // type.
        let types = cfg.cache_types;
        let sparse = hp.arch.index_dim() > 0;
        let gpu_reads = !device.is_some()
            || if sparse {
                hp.arch.sparse_reads(&hp, types)
            } else {
                crate::model::core::paged::reads_types(types, cfg.paged_quant_prefill)
            };
        if !types.is_f16() {
            if sparse && cfg.attention != crate::model::core::Attention::Gather && !gpu_reads {
                return Err(LoadError::Device(format!(
                    "{} models' sparse attention reads --cache-type-k / --cache-type-v F16, or \
                     q8_0 / q4_0 / nvfp4 for both (not {:?} / {:?})",
                    hp.arch.name(),
                    types.k,
                    types.v
                )));
            }
            if cfg.attention == crate::model::core::Attention::Paged && !gpu_reads {
                return Err(LoadError::Device(format!(
                    "--attention paged does not read --cache-type-k {:?} / --cache-type-v {:?} \
                     on this device (F16; q8_0 and q4_0 on sm_80+, or with \
                     --paged-quant-prefill)",
                    types.k, types.v
                )));
            }
            if cfg.tp > 1 {
                tp_cache_rows_fit(&hp, types, cfg.tp).map_err(LoadError::Device)?;
            }
            crate::model::core::turboquant::check(&hp, types, cfg.tp, cfg.kv_slots == KvSlots::On)
                .map_err(LoadError::Device)?;
            crate::model::core::nvfp4_kv::check(
                &hp,
                types,
                sparse && hp.arch.sparse_reads(&hp, types),
                cfg.attention == crate::model::core::Attention::Gather,
                tp_pair::degree(&cfg),
                // Every stage's GPU: a layer split may mix generations.
                device.is_some().then(|| {
                    (stage_cuda(&layout).into_iter()).all(crate::model::nvfp4_a4::supported_on)
                }),
            )
            .map_err(LoadError::Device)?;
        }
        let paged = match cfg.attention {
            crate::model::core::Attention::Gather => false,
            crate::model::core::Attention::Paged => true,
            crate::model::core::Attention::Auto => {
                cfg!(feature = "cuda") && device.is_some() && gpu_reads && model.paged_kernels_fit()
            }
        };
        // Tensor parallelism gathers cells, through the rings too.
        if cfg.tp > 1 {
            cfg.ring_gather = true;
        }
        // A quantized cache (gather attention) is for long contexts: rings there too.
        let mut ring_step = ring_step(
            &cfg,
            device.is_some_and(|d| d.kind() == crate::ggml::DeviceKind::IntegratedGpu),
        );
        let rings_on = use_rings(&hp, &cfg, paged);
        // Tensor parallelism on this machine's GPUs reads the window ahead of an image's writes
        // (`Pass::write_kv`: gathered cells of plain caches), so its rings stay the text's.
        // Ranks keep rings that hold both: every rank checks them (`check_tp_image_step`).
        // Paged TurboQuant caches hold both too, as on one GPU.
        let early_window = reads_window_early(
            local_tp && !(paged && types.has_tq()),
            paged,
            cfg.gemma4_compact_global_kv,
        );
        let ring_image = ring_image(window, image_step, early_window);
        let ring_for = |step: usize| {
            rings_on
                .then(|| KvRing::for_window(window, ring_hold(step, spec_k, ring_image), max_seqs))
        };
        let mut ring = ring_for(ring_step);
        if rings_on && ring_image > ring_hold(ring_step, spec_k, 0) {
            tracing::info!(
                ring_step,
                image_tokens = image_step,
                ring_positions_text =
                    KvRing::for_window(window, ring_hold(ring_step, spec_k, 0), 1).positions(),
                ring_positions = ring.map_or(0, |r| r.positions()),
                "sliding-window rings hold the largest image (its tokens see each other: it \
                 runs in one step)"
            );
        }
        // Per stage: what its states take, and how many KV blocks fit next to them.
        let ctx_blocks = cfg.ctx_size.div_ceil(KV_BLOCK);
        // A sequence at the end of its context also holds the `spec_k` positions a verify step
        // writes past the last one it keeps: the automatic pool holds that per context, so a
        // request whose prompt and `max_tokens` fill `--ctx-size` runs with speculation on.
        // The floors (a context must fit) stay at `--ctx-size`.
        let seq_blocks = kv_fit::context_blocks(cfg.ctx_size, spec_k);
        let shared = layout
            .stages
            .iter()
            .any(|(d, _)| d.is_some_and(|d| d.kind() == crate::ggml::DeviceKind::IntegratedGpu));
        // Per stage: the KV blocks that fit next to the weights, the states and the reserve.
        let cache_split = mode == ExpertMode::Cache && cfg.residency.cache_bytes.is_none();
        let share = match (mode, cfg.residency.cache_bytes) {
            (ExpertMode::Cache, Some(b)) => vram::CacheShare::Bytes(b),
            _ if cache_split && cfg.kv_cache_tokens.is_none() => vram::CacheShare::Half,
            _ => vram::CacheShare::None,
        };
        // The MTP head's own KV pool, on the last stage, has as many blocks as the stages'.
        let mtp_block = match drafting {
            Drafting::Mtp(_) if !hp.arch.mtp_shares_kv() && !head_on_peer => {
                let head =
                    crate::model::core::paged::mtp_head_types(types, device.is_some(), sparse);
                KvPool::layer_block_bytes(&hp, hp.n_layer, head)
            }
            _ => 0,
        };
        // GLM's parallel steps: every GPU keeps every layer's latent cache and its share of
        // every KDA layer's heads' states ([`Executor::new_glm_par`]).
        let par_hp = layout
            .glm_par
            .then(|| crate::model::glm5next::par::shard_hparams(&hp, layout.stages.len()));
        let pool_hp = par_hp.as_ref().unwrap_or(&hp);
        let pool_layers = |layers: &std::ops::Range<usize>| {
            if par_hp.is_some() {
                0..hp.n_layer
            } else {
                layers.clone()
            }
        };
        // Per stage: what its rings take.
        let ring_bytes_with = |layers: &std::ops::Range<usize>, ring: Option<KvRing>| {
            ring.map_or(0, |r| {
                r.sets
                    * r.positions()
                    * KvPool::sliding_token_bytes(pool_hp, pool_layers(layers), types)
            })
        };
        // Per stage: what its recurrent and speculative states and its rings take.
        let vram_saved = std::cell::Cell::new(if saved_host { 0 } else { saved_slots });
        let state_bytes_with = |layers: &std::ops::Range<usize>, ring: Option<KvRing>| {
            let layers = &pool_layers(layers);
            let hp = pool_hp;
            let mut state_bytes = (max_seqs + prefill_slots + vram_saved.get())
                * StatePool::slot_bytes_layers(hp, layers.clone());
            if spec_k > 0 {
                state_bytes += (max_seqs + prefill_slots)
                    * SpecPool::slot_bytes_layers(hp, spec_k + 1, layers.clone());
            }
            state_bytes + ring_bytes_with(layers, ring)
        };
        // Whether prompt steps past 4,096 tokens score the context in chunks (#1183): their
        // kept graphs' buffers then grow only with their tokens past it. Not on the mask path
        // ([`paged_step_scores`]), which scores the whole group.
        let chunked =
            paged_step_scores(cfg.tp, paged) && hp.arch.chunks_step_scores(&hp, LEAN_STEP_TOKENS);
        // One GPU sharing the host's memory, with every step graph planned afresh
        // (`--deterministic`), keeps its kept prompt graphs in two shared compute buffers
        // (#836, [`crate::model::core::prompt_buffers`]): the KV fits charge those. Not with an
        // expert cache, whose lends drop them (its graphs then take a buffer each). Without
        // fresh plans each kept graph keeps a buffer of its own, as the fits charge then.
        let buffers_shared = shared
            && mode != ExpertMode::Cache
            && cfg.tp <= 1
            && cfg.tp_pair.is_none()
            && crate::model::core::prompt_buffer_reserve()
            && crate::model::core::prompt_buffers_sharing(
                layout.stages.len() == 1,
                crate::ggml::fresh_plans(),
            );
        let charged = |kept: usize| crate::model::core::prompt_buffers(kept, buffers_shared);
        // The prompt step the fits charge: `--max-batch-tokens`, or a smaller one the big
        // steps' default falls back to (`small_steps`, below).
        let step_tokens = std::cell::Cell::new(cfg.max_batch_tokens);
        // The context the fits charge context-long step buffers at (#1410,
        // [`ctx_step_reserve`]): `--ctx-size`, or a smaller one while the largest that fits is
        // searched for.
        let fit_ctx = std::cell::Cell::new(cfg.ctx_size);
        let ctx_step = || {
            hp.arch
                .step_context_bytes(&hp, fit_ctx.get(), step_tokens.get())
        };
        // `--compute-headroom auto` (#1396): the pool starts at one block, the steps' buffers
        // are measured beside it and the pool is then sized to what they leave
        // ([`fit_auto_headroom`]). Until then the fits below keep only the margin free.
        let all_discrete = layout
            .stages
            .iter()
            .all(|(d, _)| d.is_some_and(|d| d.kind() == crate::ggml::DeviceKind::Gpu));
        let auto_applies = auto_headroom_applies(&cfg, mode == ExpertMode::Cache, all_discrete);
        let auto_fit = auto_headroom_fit(&cfg, mode == ExpertMode::Cache, all_discrete);
        if cfg.compute_headroom_auto && !auto_fit {
            tracing::warn!(
                headroom_mib = cfg.compute_headroom >> 20,
                "--compute-headroom auto: measured only on discrete GPUs with an automatic KV \
                 pool in VRAM, no expert cache and no tensor parallelism; this load keeps the \
                 fixed headroom"
            );
        }
        let fit_headroom = if auto_fit {
            COMPUTE_MARGIN
        } else {
            cfg.compute_headroom
        };
        // `buffers`: the prompt graphs' compute buffers each stage is charged for, one per kept
        // graph ([`lean_prompt_graphs`]) or the shared ones (`charged`).
        // Also what every expert in VRAM leaves for the KV pool ([`kv_split::Room`]).
        let beside_experts = std::cell::Cell::new(usize::MAX);
        let expert_bytes: Vec<u64> = (layout.stages.iter())
            .map(|(_, layers)| {
                (model.weights().sizes())
                    .filter(|(name, _)| {
                        name.contains("_exps.")
                            && layout::layer_of(name).is_some_and(|il| layers.contains(&il))
                    })
                    .map(|(_, bytes)| bytes)
                    .sum()
            })
            .collect();
        let fit_with = |ring: Option<KvRing>, log: bool, buffers: usize| {
            beside_experts.set(usize::MAX);
            layout
                .stages
                .iter()
                .enumerate()
                .filter_map(|(si, (d, layers))| {
                    let dev = (*d)?;
                    let state_bytes = state_bytes_with(layers, ring);
                    let reserve = kv_headroom_step(
                        fit_headroom,
                        dev.kind(),
                        step_tokens.get(),
                        cfg.uma_free,
                        buffers,
                        chunked,
                    ) + ctx_step_reserve(dev.kind(), buffers, ctx_step())
                        + tower_kv_reserve(mode, dev.kind(), si, early_scratch)
                        + reserve_on(dev.kind(), cfg.keep_vram_free);
                    let free = layout.free_for_split(si, 0);
                    let room = layout
                        .free_for_split(si, reserve)
                        .saturating_sub(state_bytes);
                    let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
                    if log {
                        tracing::info!(
                            device = %dev.name(),
                            free_gib = gib(free),
                            states_gib = gib(state_bytes),
                            reserve_gib = gib(reserve),
                            "KV pool sizing"
                        );
                    }
                    let mtp = if si + 1 == layout.stages.len() {
                        mtp_block
                    } else {
                        0
                    };
                    let per = KvPool::block_bytes_paged(
                        pool_hp,
                        pool_layers(layers),
                        ring.is_some(),
                        types,
                    );
                    let beside = kv_split::beside_experts(room, expert_bytes[si]);
                    let beside = vram::kv_fit(beside, per + mtp, vram::CacheShare::None).0;
                    beside_experts.set(beside_experts.get().min(beside));
                    Some(vram::kv_fit(room, per + mtp, share))
                })
                .fold(None, |acc: Option<(usize, usize)>, (f, full)| {
                    Some(acc.map_or((f, full), |(a, b)| (a.min(f), b.min(full))))
                })
        };
        // On a GPU sharing the host's memory the rings hold whole batches (`ring_step`): with
        // many sequences of a wide sliding-window model they can leave no room for the
        // context (Gemma 4 31B, 16 sequences at 262144 on a GB10: 63 GiB of rings, #1132).
        // Then shorter ring steps (a sequence's prompt steps get as short), halved down to
        // [`PREFILL_CHUNK`], until the context fits; a load that fits as it is keeps its step.
        if shared
            && cfg.ring_step.is_none()
            && cfg.kv_cache_tokens.is_none()
            && cfg.tp <= 1
            && let Some(r) = ring
        {
            // Charged three buffers of their own, shared or not (#836): the ring step bounds the
            // prompt steps, so where they cut a prompt must not follow the buffers' sharing.
            let fits = |step: usize| {
                fit_with(ring_for(step), false, PROMPT_GRAPHS).is_none_or(|f| f.0 >= ctx_blocks)
            };
            let step = fitting_ring_step(ring_step, PREFILL_CHUNK, fits);
            if step != ring_step {
                let shorter = ring_for(step).expect("rings on");
                tracing::info!(
                    ctx_size = cfg.ctx_size,
                    max_seqs,
                    ring_step_was = ring_step,
                    ring_step = step,
                    ring_positions_was = r.positions(),
                    ring_positions = shorter.positions(),
                    "shorter sliding-window rings so the context fits (a sequence's prompt \
                     steps are at most the ring step)"
                );
                ring_step = step;
                ring = Some(shorter);
            }
        }
        let stage_state_bytes = |layers: &std::ops::Range<usize>| state_bytes_with(layers, ring);
        let stage_ring_bytes = |layers: &std::ops::Range<usize>| ring_bytes_with(layers, ring);
        // Prompt steps over 4,096 tokens on a GPU sharing the host's memory (#1183): when the
        // pool (as given, else a context) does not fit beside three kept prompt graphs' buffers,
        // the stage keeps fewer, down to one; smaller steps keep three as before. With the
        // expert cache too (#1404, [`lean_allowed`]).
        let lean_ok = lean_allowed(cfg.tp_pair.is_some(), cfg.kv_host_tokens);
        let pool_need = cfg
            .kv_cache_tokens
            .map_or(ctx_blocks, |t| t.div_ceil(KV_BLOCK));
        // The big steps' default (#1375) where the pool does not fit beside even one kept graph
        // of that step (Qwen3.8-Flash-Next NVFP4 beside a 262,144-token pool on a GB10, #1183):
        // the default steps, as without the big steps, instead of refusing the load. A pool
        // that fits keeps the big step. Smaller steps on the grid were tried: 12,288 with one
        // kept graph left the same output but cost 5% at 32K (graph builds no longer hidden).
        // With the expert cache already where three kept graphs do not fit ([`big_step_graphs`]).
        let mut back_to_small = false;
        if let Some((small, _)) = small_steps
            && ring.is_none()
            && lean_ok
            && fit_with(
                ring,
                false,
                charged(big_step_graphs(mode == ExpertMode::Cache)),
            )
            .is_some_and(|f| f.0 < pool_need)
        {
            step_tokens.set(small);
            back_to_small = true;
        }
        let lean = lean_steps(shared, layout.stages.len(), cfg.tp, step_tokens.get()) && lean_ok;
        let prompt_graphs = lean_prompt_graphs(lean, |kept| {
            fit_with(ring, false, charged(kept)).is_none_or(|f| f.0 >= pool_need)
        });
        let mut fit = fit_with(ring, true, charged(prompt_graphs));
        // A small discrete GPU (a 6 GB card, #1263) whose context does not fit beside the saved
        // prefix-cache states keeps them in pinned host memory, as with the expert cache (#441),
        // when the context then fits. Loads whose context fits keep them in VRAM as before. Not
        // when prompt steps save states inside them (`--prefix-cache-interval` on an
        // architecture that captures): those need the saved states beside the running ones
        // (`Executor::can_capture_states`), else the save points cut the steps and move bits.
        let discrete = layout
            .stages
            .iter()
            .all(|(d, _)| d.is_some_and(|d| d.kind() == crate::ggml::DeviceKind::Gpu));
        let captures =
            cfg.prefix_cache_interval > 0 && !cfg.prefix_capture_cut && hp.arch.state_captures();
        if saved_states_make_room(
            !saved_host && discrete && hp.has_slot_state() && cfg.tp <= 1 && !captures,
            saved_slots,
            cfg.switches.saved_states_vram,
            fit.map(|f| f.0),
            || {
                vram_saved.set(0);
                fit_with(ring, false, charged(prompt_graphs)).map(|f| f.0)
            },
            pool_need,
        ) {
            saved_host = true;
            fit = fit_with(ring, true, charged(prompt_graphs));
            tracing::info!(
                states = saved_slots,
                ctx_size = cfg.ctx_size,
                "saved prefix-cache states go to pinned host memory: the context does not fit \
                 beside them in VRAM"
            );
        } else {
            vram_saved.set(if saved_host { 0 } else { saved_slots });
        }
        if back_to_small && let Some((max_batch, chunk)) = small_steps {
            // The default steps, no grid, as without the big steps' default.
            let big = cfg.max_batch_tokens;
            cfg.max_batch_tokens = max_batch;
            cfg.prefill_chunk = chunk;
            cfg.prompt_grid = 0;
            cfg.prompt_first_cell = 0;
            cfg.prompt_shared_cell = 0;
            crate::model::core::set_router_cell(0);
            tracing::info!(
                max_batch_tokens = cfg.max_batch_tokens,
                big_step = big,
                kv_tokens = pool_need * KV_BLOCK,
                kept_graphs = big_step_graphs(mode == ExpertMode::Cache),
                "prompt steps: the default steps, the KV pool does not fit beside the big \
                 step's kept prompt graphs' buffers (kept_graphs of them; three with the \
                 expert cache)"
            );
        }
        if prompt_graphs < PROMPT_GRAPHS {
            tracing::info!(
                max_batch_tokens = cfg.max_batch_tokens,
                kv_tokens = pool_need * KV_BLOCK,
                prompt_graphs,
                "prompt steps keep fewer graphs: the KV pool does not fit beside three \
                 kept prompt graphs' buffers at this step size (a graph not kept is built again, \
                 same output)"
            );
        }
        let fit_full = fit.map(|f| f.1);
        let fit = fit.map(|f| f.0);
        let tier_owner = tier_owner(&cfg);
        // Per stage: the bytes a block takes over its pools, the MTP head's with the last
        // stage's, as the fit counts them (the host tier holds them all).
        let tier_stage_bytes: Vec<usize> = (layout.stages.iter().enumerate())
            .map(|(si, (_, layers))| {
                let mtp = if si + 1 == layout.stages.len() {
                    mtp_block
                } else {
                    0
                };
                KvPool::block_bytes_paged(pool_hp, pool_layers(layers), ring.is_some(), types) + mtp
            })
            .collect();
        // One full-length context per sequence by default (#1528): the part of it in VRAM and the
        // rest in system memory, whichever of the two is not given. As before on GPUs sharing
        // the host's memory, over machines, with GLM's parallel steps or `--tp`'s one cache, and
        // where flags ask for another use of the pool (`--kv-vmm`, `--compute-headroom auto`) or
        // for a cold tier on disk, which reads the host blocks as one piece of memory. Nor with
        // `--kv-cache-tokens` beside an expert cache sized after it: a host tier takes the
        // experts' VRAM there, for its index keys (NemoChonk on two L40S: 104 tok/s instead of
        // 116) or as the pool's unused tail is not lent to them (Qwen4-35B-A3B: 104 instead of
        // 144, 262,144 tokens both).
        let given = cache_split && cfg.kv_cache_tokens.is_some();
        let splittable = discrete
            && cfg.tp <= 1
            && cfg.tp_net.is_none()
            && layout.node.is_none()
            && !layout.glm_par
            && !auto_fit
            && cfg.kv_memory == KvMemory::Device
            && cfg.switches.kv_vmm != Some(true)
            && cfg.switches.kv_vmm_keep.is_none()
            && cfg.conv_disk.is_none()
            && (cfg.kv_cache_tokens.is_none() || cfg.kv_host_tokens.is_none());
        let splits = splittable && !given;
        // Its line at start where that is less than a full-length context for every chat.
        let given_short = splittable && given;
        let split_nodes = match cfg.kv_host_tokens {
            None if splits => auto_tier_nodes(&layout, &cfg, tier_owner, &tier_stage_bytes, false)?
                .map(|n| {
                    n.into_iter()
                        .map(host_tier::Node::grown)
                        .collect::<Vec<_>>()
                }),
            _ => None,
        };
        let split_host = match cfg.kv_host_tokens {
            Some(t) if splits && t > 0 => Some(t.div_ceil(KV_BLOCK)),
            _ => split_nodes.as_deref().map(host_tier::budget_blocks),
        };
        // The keys that blocks in system memory leave in VRAM, of the stage with the most of them.
        let keys = (layout.stages.iter().zip(&tier_stage_bytes))
            .map(|((_, layers), &block)| kv_split::Keys {
                host: KvPool::host_block_vram(pool_hp, pool_layers(layers)),
                block,
            })
            .max_by(|a, b| (a.host * b.block).cmp(&(b.host * a.block)))
            .unwrap_or(kv_split::Keys { host: 0, block: 1 });
        let chats = (max_seqs, seq_blocks);
        let reads = cache_split.then(|| kv_split::Reads {
            top: hp.arch.sparse_top(),
            ctx: cfg.ctx_size,
            experts_used: hp.n_expert_used.max(0) as usize,
            experts: hp.n_expert.max(0) as usize,
            copied: types.is_f16()
                && cfg.kv_stage_tokens > 0
                && layout.stages.iter().all(|(d, _)| {
                    d.and_then(cuda_index).is_some_and(|d| {
                        crate::model::qwen4::qsa_attn::host_copy::supported(&hp, d)
                    })
                }),
        });
        // An automatic part in system memory: as much of it as costs no speed, more where more
        // chats get their full length by it. With the most blocks the cache can have in all.
        let mut kv_reach = 0;
        // One GPU whose end of the KV pool is lent to the experts, and the blocks in VRAM where it
        // has no room for that ([`kv_split::TailFit`]).
        let mut kv_one_gpu = false;
        let mut kv_small = None;
        let budget = split_host.unwrap_or(0);
        let split_host = match (&split_nodes, split_host, fit) {
            (Some(_), Some(h), Some(fit)) => {
                let before = auto_kv_want(max_seqs, seq_blocks, cache_split, shared);
                let room = kv_split::Room {
                    fit,
                    beside_experts: if cache_split { beside_experts.get() } else { 0 },
                };
                let (mut host, reach) = kv_split::host_blocks(chats, before, room, reads, h, keys);
                kv_reach = reach;
                if cache_split
                    && layout.stages.len() == 1
                    && tp_start.is_none()
                    && cfg.tp_pair.is_none()
                {
                    let had = before.min(fit);
                    let tail = had.saturating_sub(KV_VMM_KEEP_DEFAULT.div_ceil(KV_BLOCK));
                    // What the chats do not have in VRAM, if system memory has room for more.
                    let device = kv_split::device_blocks(chats, before, room, reads, host, keys);
                    let all = max_seqs.saturating_mul(seq_blocks);
                    let far = host.min(all.saturating_sub(device));
                    let fits = kv_split::TailFit::new(fit, keys, tail, far, cfg.compute_headroom);
                    kv_one_gpu = fits.lends();
                    if !kv_one_gpu {
                        tracing::info!("{}", fits.note());
                        let (device, most) = kv_split::beside_steps(chats, had, host, keys);
                        (kv_small, host) = (Some(device), most);
                        kv_reach = (device + most).min(all);
                    }
                }
                Some(host)
            }
            _ => split_host,
        };
        let mut n_blocks = match cfg.kv_cache_tokens {
            // `--keep-vram-free` wins over a given pool (#1399): the fit kept it free. Refused
            // beside it, the pool is a capacity error, which a load with a GPU vision tower
            // tries again with the tower on the CPU (the reserve still checked).
            Some(t) => {
                let reserve = if discrete { cfg.keep_vram_free } else { 0 };
                kv_explicit(t.div_ceil(KV_BLOCK), fit, shared, reserve).map_err(|e| {
                    if shared {
                        LoadError::Device(e)
                    } else {
                        LoadError::NoRoom(e)
                    }
                })?
            }
            None => {
                let want = auto_kv_want(max_seqs, seq_blocks, cache_split, shared);
                match (fit, split_host) {
                    _ if kv_small.is_some() => kv_small.unwrap_or(want),
                    (Some(fit), Some(host)) => {
                        let beside_experts = beside_experts.get();
                        let room = kv_split::Room {
                            fit,
                            beside_experts,
                        };
                        kv_split::device_blocks(chats, want, room, reads, host, keys)
                    }
                    (Some(fit), None) => want.min(fit),
                    (None, _) => want,
                }
            }
        };
        // The host tier's tokens: as given, or automatic (a discrete GPU whose memory does not
        // hold a context, see `host_tier`), from the budgets this load shares with the
        // process's others (#1163); with the most the budgets hold.
        let auto_tier = cfg.kv_host_tokens.is_none();
        let (mut host_tokens, tier_most_tokens) = match cfg.kv_host_tokens {
            Some(t) => (t, usize::MAX),
            // `--compute-headroom auto`: the whole context in VRAM, or an error at load.
            None if auto_fit => (0, 0),
            None if split_nodes.is_some() => {
                let nodes = split_nodes.as_deref().unwrap_or_default();
                let most = split_host.unwrap_or(0);
                let host = kv_split::rest_of_chats(chats, ctx_blocks, n_blocks, most, nodes)
                    .map_err(LoadError::NoRoom)?;
                let vram = n_blocks + keys.cost(host);
                if let Some(fit) = fit.filter(|&fit| host > most && vram > fit) {
                    tracing::warn!(
                        "one chat of the full {} tokens and its index keys take {} MiB of VRAM a \
                         GPU, more than the {} MiB that the KV cache may have: less is left for \
                         a long prompt's steps, which may read slower. A shorter --ctx-size \
                         leaves them more",
                        cfg.ctx_size,
                        (vram * keys.block) >> 20,
                        (fit * keys.block) >> 20
                    );
                }
                (host * KV_BLOCK, most * KV_BLOCK)
            }
            None => auto_host_tokens(
                &layout,
                &cfg,
                tier_owner,
                &tier_stage_bytes,
                (fit, fit_full),
                (ctx_blocks, n_blocks),
                (
                    auto_kv_want(max_seqs, seq_blocks, cache_split, shared),
                    shared,
                    spec_k,
                    auto_applies,
                ),
            )?,
        };
        // Per node: the bytes a host block of an automatic tensor-parallel tier takes there
        // (`tp_tier`), for the process's plan.
        let mut tp_tier_nodes: Vec<host_tier::Node> = Vec::new();
        // Tensor parallelism: a small cache first, to measure the compute buffers next to it;
        // the cache is then sized to what they leave (see `fit_tp_cache`).
        let tp_fit = cfg.tp > 1;
        if tp_fit || auto_fit {
            n_blocks = 1;
        } else {
            // A host tier (below) holds the rest of a context.
            let host_blocks = host_tokens.div_ceil(KV_BLOCK);
            // `--keep-vram-free`: the context floor below raises a pool that does not fit to a
            // context, into the room the fit kept free; not into the reserve (#1396).
            if let Some(f) = fit_full
                && reserve_spent(
                    cfg.keep_vram_free,
                    f,
                    ctx_blocks.saturating_sub(host_blocks),
                )
            {
                return Err(LoadError::NoRoom(format!(
                    "a {}-token context does not fit in GPU memory beside --compute-headroom \
                     ({} MiB) and --keep-vram-free ({} MiB): the largest --ctx-size that fits is \
                     about {}. Lower --ctx-size or either reserve",
                    cfg.ctx_size,
                    cfg.compute_headroom >> 20,
                    cfg.keep_vram_free >> 20,
                    reserve_most_ctx(f, host_blocks, spec_k)
                )));
            }
            // A context that does not fit on a GPU sharing the host's memory, with step
            // buffers that grow with the context (#1410): the error names the largest context
            // that fits beside its own buffers, not the room left beside this one's.
            let floor_blocks = ctx_blocks.saturating_sub(host_blocks).max(1);
            if shared && n_blocks < floor_blocks && ctx_step() > 0 {
                let fits = |tokens: usize| {
                    fit_ctx.set(tokens);
                    let blocks = tokens.div_ceil(KV_BLOCK);
                    Ok::<_, std::convert::Infallible>(
                        fit_with(ring, false, charged(prompt_graphs)).is_none_or(|f| f.0 >= blocks),
                    )
                };
                let Ok(most) = largest_fitting(floor_blocks * KV_BLOCK, KV_BLOCK, fits);
                n_blocks = most / KV_BLOCK;
                fit_ctx.set(cfg.ctx_size);
            }
            n_blocks = kv_floor(
                n_blocks,
                ctx_blocks.saturating_sub(host_blocks).max(1),
                cfg.kv_cache_tokens.is_some(),
                shared,
                native_ctx,
                types,
            )?;
        }
        // `--tp-per-gpu`: the pools of both ranks the same size, the smaller one (#1475).
        let mut one_tier = false;
        if let Some(p) = &cfg.tp_pair {
            let host = host_tokens.div_ceil(KV_BLOCK);
            let mine = tp_pair::pool::Size {
                device: n_blocks,
                host,
            };
            let (size, agreed) = p.pool.agree(p.rank, mine);
            one_tier = agreed.one_tier;
            if size != mine {
                tracing::info!(
                    rank = p.rank,
                    kv_tokens = agreed.total * KV_BLOCK,
                    alone = (n_blocks + host) * KV_BLOCK,
                    "KV pool: as large as the other GPU's"
                );
                n_blocks = size.device;
                host_tokens = size.host * KV_BLOCK;
            }
        }
        // Per stage: where its decode state goes when it does not fit beside the weights (#1131).
        let kv_spill: Vec<Option<crate::ggml::BufferType>> = layout
            .stages
            .iter()
            .enumerate()
            .map(|(si, (d, layers))| {
                let dev = (*d)?;
                let reserve = kv_headroom_step(
                    fit_headroom,
                    dev.kind(),
                    cfg.max_batch_tokens,
                    cfg.uma_free,
                    charged(prompt_graphs),
                    chunked,
                ) + ctx_step_reserve(dev.kind(), charged(prompt_graphs), ctx_step())
                    + reserve_on(dev.kind(), cfg.keep_vram_free);
                let spill = state_spill(
                    &layout,
                    &hp,
                    si,
                    dev,
                    (stage_state_bytes(layers), stage_ring_bytes(layers)),
                    reserve,
                    !layout.tp_devices.is_empty() || cfg.tp_pair.is_some(),
                );
                match spill {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::warn!("the decode state cannot spill into host memory: {e}");
                        None
                    }
                }
            })
            .collect();
        // Saved states bound for pinned host memory are put there after (`saved_states_to_host`)
        // and never take VRAM beside the KV pool sized without them (#1263).
        let vram_saved_slots = if saved_host { 0 } else { saved_slots };
        let made = if par_hp.is_some() {
            Executor::new_glm_par(
                model,
                backends,
                n_blocks,
                max_seqs + prefill_slots,
                vram_saved_slots,
                ring,
                types,
            )
        } else {
            let stages: Vec<_> = backends
                .into_iter()
                .zip(layout.stages.iter().map(|(_, r)| r.clone()))
                .collect();
            Executor::new_staged_spill(
                model,
                stages,
                n_blocks,
                max_seqs + prefill_slots,
                vram_saved_slots,
                ring,
                types,
                kv_spill,
            )
        };
        let mut exec = made
            .and_then(|mut exec| {
                // The ranks of tensor parallelism over machines may defer their wide commits,
                // each its own (--tp-commit-in-verify-min-seqs, #1176).
                let tp_defer = crate::model::core::tp_commit_in_verify_min_seqs();
                if tp_start.is_some() && layout.node.is_none() && tp_defer > 0 {
                    exec.tp_deferred_commits(tp_defer);
                } else if layout.node.is_some() || tp_start.is_some() {
                    // Their commits are not deferred (`Executor::commit`), so neither are the
                    // pools' (#836 part 38).
                    exec.no_deferred_commits();
                }
                if spec_k > 0 {
                    exec.enable_spec(spec_k + 1)?;
                }
                Ok(exec)
            })
            // A capacity failure: NoRoom, so a GPU vision tower can move to the CPU and the
            // load retry (#1217). A layout error is not one: the retry would fail the same way.
            .map_err(|e| {
                let msg = format!(
                    "cannot allocate the decode state ({n_blocks} KV blocks, {max_seqs} sequences) \
                 on {}: {e}",
                    buft.name()
                );
                if matches!(e, crate::model::core::ModelError::Layout(_)) {
                    LoadError::Device(msg)
                } else {
                    LoadError::NoRoom(msg)
                }
            })?;
        // The stop tokens a pick below `min_tokens` may not take (#1176). Set before the node
        // and TP followers branch off: a layer split's rank 1 makes the step's picks.
        let stop_tokens = chat_format.stop_tokens(&tokenizer);
        exec.set_stop_tokens(&stop_tokens);
        let mut saved_host_bytes = 0u64;
        if saved_host {
            // Beside the chats' states those of a prompt's steps and messages.
            let others = saved_slots - cfg.prefix_cache_states;
            let least = match cfg.prefix_cache_states_auto {
                true => LEAST_STATES.min(cfg.prefix_cache_states),
                false => cfg.prefix_cache_states,
            };
            let (states, moved) = states_that_fit(cfg.prefix_cache_states, least, |n| {
                exec.saved_states_to_host(n + others)
            })
            .map_err(|e| {
                LoadError::Device(format!(
                    "cannot allocate the {} saved prefix-cache states in pinned host memory: {e}",
                    least + others
                ))
            })?;
            cfg.prefix_cache_states = states;
            saved_slots = states + others;
            saved_host_bytes = moved.iter().sum::<usize>() as u64;
            tracing::info!(
                states = saved_slots,
                gib = saved_host_bytes as f64 / (1u64 << 30) as f64,
                "saved prefix-cache states in pinned host memory (--prefix-states-vram keeps them \
                 in VRAM)"
            );
        }
        // Threads off CPU 0, each on its GPU's node: the engine thread (and the gather and
        // refill threads it spawns) with stage 0's, every stage's launches with their own.
        let stage_cpus: Vec<Vec<u32>> = match (&topo, &layout.arenas) {
            (Some(topo), Some(arenas)) => arenas
                .iter()
                .map(|&(_, node)| crate::hw::numa::helper_cpus(topo, node))
                .collect(),
            // `--numa auto` with GPUs on several nodes (#422): no arena to follow, the GPUs' own.
            (Some(topo), None) if crate::hw::numa_bind::per_gpu_threads() => layout
                .stages
                .iter()
                .map(|(d, _)| {
                    d.and_then(cuda_index)
                        .and_then(crate::hw::numa_bind::gpu_node)
                        .map_or_else(Vec::new, |node| crate::hw::numa::helper_cpus(topo, node))
                })
                .collect(),
            _ => Vec::new(),
        };
        // Off the cores of the host's expert share (#268), when it runs.
        let stage_cpus = crate::residency::cpu_share::leave_pool_cores(stage_cpus);
        let engine_cpus = stage_cpus.first().cloned().unwrap_or_default();
        if !engine_cpus.is_empty() {
            tracing::debug!(?stage_cpus, "helper threads pinned per stage");
        }
        exec.set_stage_cpus(stage_cpus);
        // A micro-chunk must fit the rings (their step), as a whole chunk does.
        let micro = match ring {
            Some(_) => cfg.pipeline_micro.min(ring_step),
            None => cfg.pipeline_micro,
        };
        exec.set_pipeline_micro(micro);
        // An image in one micro-chunk even past it (the rings hold it, `ring_hold`).
        exec.set_image_step(image_step);
        let pipeline_prompt = if layout.stages.len() > 1 && micro > 0 {
            cfg.pipeline_prompt
        } else {
            0
        };
        exec.set_split_batches(cfg.split_batches);
        exec.set_dataflow(cfg.long_prompts.dataflow);
        exec.set_dataflow_peer(cfg.long_prompts.dataflow_peer);
        exec.set_dataflow_async(cfg.long_prompts.dataflow_async);
        // Groups in flight need stages; a group's graphs come back with it (one per slot base
        // and kind: decode and verify).
        // Over two machines rank 1 is one more stage, and groups in flight are the default
        // (two: one on each machine; `--pipeline-groups 1` turns them off).
        let pipeline_groups = if layout.node.is_some() {
            if cfg.pipeline_groups == 0 {
                2
            } else {
                cfg.pipeline_groups
            }
        } else if layout.stages.len() > 1 && cfg.tp <= 1 && !layout.glm_par {
            let auto = pipe::default_groups(pipe::GroupsSetup {
                asked: cfg.pipeline_groups,
                auto: cfg.pipeline_groups_auto,
                flash_next: exec.model().hp.arch.name() == "qwen4exp"
                    && crate::model::qwen4::is_flash_next(&exec.model().hp),
                mtp: drafts_with_mtp_head(&cfg.spec),
                volta: (stage_cuda(&layout).into_iter())
                    .all(|d| crate::hw::per_device::cc(d) == Some((7, 0))),
                cache: mode == ExpertMode::Cache,
                pair_tp: cfg.pair_tp,
                stages: layout.stages.len(),
                slo: cfg.slo.is_on(),
                on_demand: cfg.kv_admission == KvAdmission::OnDemand,
            });
            if auto != cfg.pipeline_groups {
                tracing::info!(
                    groups = auto,
                    "decoding groups in flight over the 4 V100 stages by default \
                     (--pipeline-groups 1 turns them off)"
                );
            }
            auto
        } else {
            0
        };
        exec.set_pipe_graphs(2 * pipeline_groups.max(1));
        // The paged kernels are Legion's own ops, which a meta device cannot split: tensor
        // parallelism gathers (ggml ops only). But the TurboQuant ones, which run on each GPU's
        // own heads (#1538).
        exec.set_attention(if cfg.tp > 1 && !types.has_tq() {
            crate::model::core::Attention::Gather
        } else {
            cfg.attention
        });
        // Verify steps write up to k positions past the context.
        exec.set_max_seq_tokens(cfg.ctx_size + spec_k);
        // The expert cache's work after a target step runs beside the next draft pass, and
        // after a draft pass beside the next target step; over several GPUs, a decode or
        // verify step's work by stage beside the next stage's compute, also without MTP
        // (#267; `--no-after-overlap` turns it off).
        exec.set_after_overlap(cfg.switches.after_overlap.unwrap_or(true));
        // Each next stage of a decode or verify step queued while the one before computes
        // (#814; `--no-stage-launch-ahead` turns it off).
        exec.set_launch_ahead(cfg.switches.launch_ahead.unwrap_or(true));
        // A layer split's verify commit queued beside the first MTP draft pass (#814; on by
        // default on compute capability 7.x, `--no-commit-beside-draft` turns it off).
        exec.set_commit_beside_draft(
            cfg.switches
                .commit_beside_draft
                .unwrap_or_else(crate::model::core::q8_head::device_supported),
        );
        // Of that commit, the last stage's queued behind the second draft pass rather than in
        // front of it (#814; opt-in, `--commit-last-late`).
        exec.set_commit_last_late(cfg.switches.commit_last_late.unwrap_or(false));
        // Each stage's verify commit captured as one stage graph (#814; opt-in,
        // `--commit-capture`).
        crate::model::core::stage_ops::set_commit_capture(
            cfg.switches.commit_capture.unwrap_or(false),
        );
        // Each MTP draft pass queues the next one's inputs (#827; opt-in, `--mtp-ahead`).
        exec.set_mtp_ahead(cfg.switches.mtp_ahead.unwrap_or(false));
        // Of those passes, ones of up to N rows are queued before the last pass's picks land,
        // behind the GPU's own stop check (#827; opt-in, `--mtp-pipe-rows N`).
        exec.set_mtp_pipe_rows(cfg.switches.mtp_pipe_rows.unwrap_or(0));
        exec.set_glm_mtp_overlap(cfg.glm_mtp_overlap_seqs);
        match &drafting {
            Drafting::Model(d) => exec.capture_hidden(d.hidden_layers()),
            // Over machines rank 0 alone drafts, and this rank captures what its drafter reads too:
            // under `--tp-seq-par` every rank takes part in gathering a captured layer, and one
            // that captured nothing left rank 0 waiting for its share (#1541). Nobody reads the
            // rows here (`tp_node`). The GPUs of one machine's pair exchange nothing for them.
            Drafting::Rank0(_) if cfg.tp_net.is_some() => {
                let layers = drafter_taps.map(|(_, layers)| layers);
                exec.capture_hidden(layers.unwrap_or_default());
            }
            // Rank 1 holds the head and the last layer: nothing of it here.
            Drafting::Mtp(_) if head_on_peer => {}
            Drafting::Mtp(_) => {
                let wide_head = mtp_head_wide(exec.model());
                let far = cfg.tp_pair.as_ref().is_some_and(|p| p.sum.over_host());
                let copies = drafts_on_copies(hp.arch.name(), integrated, far);
                exec.set_mtp_head_copy(draft_head_copy(
                    cfg.draft_head_type,
                    hp.arch.name(),
                    copies,
                    wide_head,
                ));
                let wide_output = exec
                    .model()
                    .w("output.weight")
                    .is_ok_and(|t| wide_float(t.ty()));
                match mtp_lm_head_unused(cfg.spec.draft_lm_head, hp.arch.name()) {
                    Some(why) => tracing::warn!("{why}"),
                    None => exec.set_mtp_lm_head(mtp_lm_head(
                        cfg.spec.draft_lm_head,
                        hp.arch.name(),
                        copies,
                        wide_output,
                    )),
                }
                exec.enable_mtp().map_err(|e| {
                    LoadError::Device(format!("cannot allocate the MTP head's cache: {e}"))
                })?;
                let head_sparse = hp.arch.mtp_sparse()
                    || crate::model::qwen4::params(&hp)
                        .and_then(|p| p.qsa.as_ref())
                        .is_some_and(|q| q.layer(hp.n_layer));
                let check = mtp_window_check(
                    mtp_window,
                    hp.arch.name(),
                    exec.mtp_paged(),
                    head_sparse,
                    cfg.ctx_size,
                );
                if let Some(why) = &check.note {
                    if mtp_window_given {
                        tracing::warn!(mtp_window, "{why}");
                    } else {
                        tracing::debug!(mtp_window, "default window: {why}");
                    }
                }
                exec.set_mtp_window(check.window);
                exec.capture_hidden(vec![hp.n_layer - 1]);
            }
            _ => {}
        }
        if auto_fit {
            let steps = AutoSteps {
                // A step's prompt tokens: up to --max-batch-tokens (several prompts' chunks
                // batched, `--prefill-slots`), counted as one prompt's at the end of the
                // context, the most a step's buffers take. Smaller steps, a smaller headroom.
                // An image whose tokens see each other runs whole, past it.
                tokens: cfg
                    .max_batch_tokens
                    .max(image_step)
                    .min(cfg.ctx_size)
                    .max(1),
                ctx: cfg.ctx_size,
                max_seqs,
                spec_k,
                mtp: matches!(drafting, Drafting::Mtp(_)),
                vision: early_scratch,
            };
            let want = auto_kv_want(max_seqs, seq_blocks, false, false);
            let (blocks, headroom) = fit_auto_headroom(
                &mut exec,
                &layout,
                &cfg,
                &steps,
                &tier_stage_bytes,
                (want, seq_blocks),
            )?;
            n_blocks = blocks;
            cfg.compute_headroom = headroom;
        }
        // The step buffers' room as a tensor-parallel fit plans it.
        let mut step_room = None;
        if tp_fit {
            let mtp = matches!(drafting, Drafting::Mtp(_));
            let sched = fit::Sched {
                max_seqs,
                spec_k,
                // As the scheduler cuts prompts: the ring step with rings, else the chunk.
                chunk: if exec.kv_ring().is_some() {
                    ring_step
                } else {
                    cfg.prefill_chunk
                },
                max_batch: cfg.max_batch_tokens,
                prefill_slots,
            };
            n_blocks = match (cfg.kv_memory, cfg.kv_cache_tokens) {
                (KvMemory::Managed, Some(tokens)) => {
                    managed_tp_cache(&mut exec, &cfg, tokens, spec_k)?
                }
                _ => {
                    let tier = tp_tier(&cfg, &layout, exec.kv_block_bytes(), tier_owner)
                        .map_err(LoadError::Device)?;
                    if let TpTier::Auto(nodes) = &tier {
                        tp_tier_nodes = nodes.clone();
                    }
                    let (device, host) = fit_tp_cache(
                        &mut exec,
                        &layout,
                        &mut cfg,
                        sched,
                        mtp,
                        native_ctx,
                        tier,
                        image_room::scratch_held(vision_lean, early_scratch),
                        if local_tp { image_step } else { 0 },
                        &mut step_room,
                    )?;
                    host_tokens = host * KV_BLOCK;
                    device
                }
            };
        }
        // `--kv-vmm` (#814): the pools in reserved virtual ranges, before the cache is sized.
        // The default on a V100 (and a GH200, unmeasured: `spill_default`) with the expert cache
        // over a layer split of 2 GPUs (as measured on V100s, the same bits): the pools past the
        // first KV_VMM_KEEP_DEFAULT tokens go to the cache.
        let given_tier = kv_vmm::given_tier(host_tokens, split_nodes.is_some());
        // One GPU beside an automatic host tier: a long chat has its KV in VRAM while it runs,
        // the experts have that VRAM while it waits. Not where a long prompt's steps would get
        // too little beside it: the chat's KV past the kept blocks then stays in system memory.
        let one_gpu = kv_one_gpu && mode == ExpertMode::Cache;
        let kv_auto = (one_gpu
            // Or over the two ranks of `--tp 2` (#1439), each with the whole KV cache.
            || spill_default
                && (layout.stages.len() == 2 && tp_start.is_none() || cfg.tp_pair.is_some()))
            && cfg.switches.kv_vmm.is_none()
            && mode == ExpertMode::Cache
            && !tp_fit
            && layout.node.is_none()
            && given_tier == 0;
        // `--spec-gate-cost-model` not given: where MTP drafts pay again past the matvec
        // steps, the gate ends there (#814), before the MTP head's full-batch buffers and the
        // LM head's pool are sized below.
        if !cfg.spec.gate_cost_model_given
            && !nemochonk_mtp_gated_everywhere(hp.arch.name())
            && let Some(until) = vram::mtp_gate_until_default(
                matches!(drafting, Drafting::Mtp(_)),
                cfg.spec.fixed,
                volta,
                mode == ExpertMode::Cache,
                layout.stages.len(),
                tp_fit || tp_start.is_some() || layout.node.is_some(),
                cfg.spec.max_batch,
            )
        {
            cfg.spec.gate_until = until;
            tracing::info!(
                from = cfg.spec.max_batch,
                until,
                "MTP drafts stop only from --spec-max-batch to this many decoding sequences \
                 on this V100 layer split (--spec-gate-cost-model on: at any number above \
                 too; off: never)"
            );
        }
        // The bounded host tier (#37, an x86_64 PC's one discrete GPU): the same lend with no
        // flag, the pool past its first KV_VMM_KEEP_TIER tokens. There every VRAM slot saves
        // a copy over PCIe (or a checkpoint read), and the tail comes back when a chat needs
        // it (`Worker::kv_make_room`). With every expert in host memory (`tier_whole`) a slot
        // saves the same copy: the same lend.
        let kv_tier = kv_vmm::tier_default(
            exec.model().host_tier().is_some() || tier_whole,
            cfg.switches.kv_vmm,
            mode == ExpertMode::Cache,
            layout.stages.len(),
            tp_fit || tp_start.is_some() || layout.node.is_some(),
            given_tier,
        );
        // Not after a run whose chats were long (`kv_vmm::TierUse`): with the tail mapped the
        // cache is worse off than with no lend. This run's chats decide the next load's.
        let kv_long_file = (cfg.residency.tier_heat.as_deref())
            .filter(|_| kv_tier)
            .map(kv_vmm::tier_long_file);
        let kv_tier = kv_tier && !kv_long_file.as_ref().is_some_and(|f| f.exists());
        if kv_long_file.is_some() && !kv_tier {
            tracing::info!(
                kept_tokens = kv_vmm::KEEP_TIER,
                "host expert tier: the last run's chats held more KV tokens than the lend \
                 keeps most of the time: the KV pool's tail is not lent to the expert cache \
                 this run (--kv-vmm-keep lends it anyway)"
            );
        }
        let kv_auto = kv_auto || kv_tier;
        let kv_keep = cfg.switches.kv_vmm_keep.or(kv_auto.then_some(if kv_tier {
            kv_vmm::KEEP_TIER
        } else {
            KV_VMM_KEEP_DEFAULT
        }));
        let mut kv_vmm_all = false;
        if cfg.switches.kv_vmm == Some(true) || kv_auto {
            kv_vmm_all = kv_vmm::apply(&mut exec, &layout, tp_fit)?;
        }
        // `--kv-vmm-keep` (#814): the pools' tails, lent to the expert cache at its sizing.
        let mut kv_lend: Option<kv_vmm::KvLend> = None;
        // Per stage: the bytes of its tail lent at load (for the memory plan).
        let mut kv_lent_bytes: Vec<usize> = Vec::new();
        // The lent tail leaves the expert cache what index keys to come take (`Worker::kv_tail_cap`).
        let mut kv_tail_parts = false;
        // A host tier (#352): more blocks, in pinned host memory on each GPU's node, after the
        // ones that fit in device memory. The allocator hands out device blocks first.
        let mut hbm_blocks = n_blocks;
        if one_gpu && kv_vmm_all && !kv_tier && kv_keep.is_some() {
            // Lent, the blocks past the kept ones cost no expert its slot: as many as the cache
            // had in VRAM without system memory.
            let had = auto_kv_want(max_seqs, seq_blocks, cache_split, shared);
            hbm_blocks = hbm_blocks.max(had.min(fit.unwrap_or(0)));
        }
        // Per stage: the NUMA node of its KV host tier (for the startup report).
        let mut tier_nodes: Vec<Option<u32>> = Vec::new();
        // An automatic tier's place in the process's plan (#1163), for as long as the tier.
        let mut tier_plan: Option<host_tier::Reservation> = None;
        // One pinned as the chats fill it.
        let grows = split_nodes.is_some();
        let mut tier_grows: Option<host_tier::Growing> = None;
        // Sequence slots take the tier's buffers (and their alias) even all in VRAM.
        if host_tokens > 0 || exec.kv_slot_blocks() > 0 {
            let mut host_blocks = host_tokens.div_ceil(KV_BLOCK);
            // Tensor parallelism gathers: no staging slots.
            let stage_blocks = if cfg.tp > 1 {
                0
            } else {
                cfg.kv_stage_tokens.div_ceil(KV_BLOCK).min(host_blocks)
            };
            // The staging slots take device blocks' memory; an automatic tier takes them back,
            // up to what the nodes' budgets hold.
            let cost = exec
                .kv_stage_cost(stage_blocks)
                .min(hbm_blocks.saturating_sub(1));
            // Beside the running chats' few blocks the expert cache gives way instead: it is
            // sized after them.
            let beside = split_host.is_some() && cache_split && cfg.kv_cache_tokens.is_none();
            let cost = if beside { 0 } else { cost };
            hbm_blocks -= cost;
            if auto_tier {
                let sized = host_blocks;
                host_blocks += cost;
                if !tp_fit && sized > 0 {
                    host_blocks = host_blocks.min((tier_most_tokens / KV_BLOCK).max(sized));
                }
            }
            // Sequence slots: each slot's first blocks in VRAM.
            let slot_blocks = exec.kv_slot_blocks();
            let slot_hbm = if slot_blocks > 0 {
                hbm_blocks / max_seqs.max(1)
            } else {
                hbm_blocks
            };
            let mut tiers = kv_tiers(
                &layout,
                &hp,
                hbm_blocks,
                (
                    stage_blocks,
                    if grows {
                        host_tier::GROW_TOKENS / KV_BLOCK
                    } else {
                        0
                    },
                    // Their keys' VRAM serves the experts until then.
                    grows && cache_split,
                ),
                (
                    slot_hbm,
                    slot_blocks,
                    exec.kv_slot_host_budget().is_some() || exec.kv_slot_lend() > 0,
                    exec.kv_slot_lend(),
                ),
            )
            .map_err(LoadError::Device)?;
            for t in tiers.iter_mut().flatten() {
                t.lends = grows && kv_vmm_all && kv_keep.is_some();
            }
            if slot_blocks > 0 {
                // Only spans past a slot's VRAM blocks are copied (#1153).
                let upto = exec.kv_slot_stage().2;
                exec.set_kv_slot_stage(cfg.kv_slot_stage_rows, slot_hbm * KV_BLOCK, upto);
            }
            tier_nodes = tiers.iter().map(|t| t.map(|t| t.node)).collect();
            let nodes: Vec<u32> = tiers.iter().flatten().map(|t| t.node).collect();
            exec.set_kv_tiers(tiers);
            if auto_tier && host_blocks > 0 {
                // What it pins: every host block, or a lazily backed tier's budget (#1131),
                // the latter as it fills (#1163).
                let lazy = grows || exec.kv_slot_host_budget().is_some() || exec.kv_slot_lend() > 0;
                let backed = exec.kv_slot_host_budget().unwrap_or(host_blocks) as u64;
                let per_node = tier_plan_bytes(&tp_tier_nodes, &tier_nodes, &tier_stage_bytes);
                if grows {
                    // Both ranks of a pair grow at once, on their own nodes.
                    tier_grows = Some(host_tier::Growing(
                        (per_node.iter())
                            .map(|&(n, b)| (n, b * pair_ranks_on(cfg.tp_pair.as_ref(), n)))
                            .collect(),
                    ));
                }
                let per_node: Vec<(u32, u64)> =
                    per_node.into_iter().map(|(n, b)| (n, b * backed)).collect();
                tier_plan = Some(host_tier::reserve(tier_owner, &per_node, lazy));
            }
            n_blocks = hbm_blocks + host_blocks;
            exec.resize_kv(n_blocks).map_err(|e| {
                LoadError::Device(format!(
                    "cannot allocate a KV host tier of {} tokens: {e}",
                    host_blocks * KV_BLOCK
                ))
            })?;
            // A sequence may now span the device blocks and the host tier.
            exec.set_max_seq_tokens(cfg.ctx_size + spec_k);
            let gib = (host_blocks * exec.kv_block_bytes()) as f64 / (1u64 << 30) as f64;
            if host_blocks > 0 {
                tracing::info!(
                    device_tokens = hbm_blocks * KV_BLOCK,
                    host_tokens = host_blocks * KV_BLOCK,
                    stage_tokens = stage_blocks * KV_BLOCK,
                    host_gib = gib,
                    ?nodes,
                    "KV cache: a host tier past the device blocks"
                );
                if let Some(budget) = exec.kv_slot_host_budget() {
                    let link = tier_link(&layout);
                    let held = (budget * exec.kv_block_bytes()) as f64 / (1u64 << 30) as f64;
                    tracing::warn!(
                        "{max_seqs} sequences of {} tokens do not fit in GPU or host memory: \
                        each sequence slot keeps {} tokens in GPU memory and the rest in a KV \
                        host tier on NUMA node(s) {nodes:?}, backed with pinned memory as the \
                        sequences grow, up to {} tokens ({held:.1} GiB) at once; sequences wait \
                        for room past that. {}. Fewer --max-seqs or a shorter --ctx-size keep \
                        every slot backed",
                        cfg.ctx_size,
                        slot_hbm * KV_BLOCK,
                        budget * KV_BLOCK,
                        host_tier::speed_note(link)
                    );
                } else if auto_tier {
                    let link = tier_link(&layout);
                    if split_nodes.is_none() || fit_full.is_some_and(|f| f < ctx_blocks) {
                        tracing::warn!(
                            "the {}-token context does not fit in GPU memory: a KV host tier of {} \
                            tokens ({gib:.1} GiB of pinned memory on NUMA node(s) {nodes:?}) is on, \
                            after {} tokens in GPU memory. {}. --kv-host-tokens 0 turns it off",
                            cfg.ctx_size,
                            host_blocks * KV_BLOCK,
                            hbm_blocks * KV_BLOCK,
                            host_tier::speed_note(link)
                        );
                    }
                }
            }
        }
        // How many chats have their full length, where that is not all of them (#1528), and what
        // would make room for every one, sized as above.
        if splits && n_blocks < max_seqs.saturating_mul(seq_blocks) {
            let room = kv_split::Room {
                fit: fit.unwrap_or(usize::MAX),
                beside_experts: if cache_split { beside_experts.get() } else { 0 },
            };
            // The staging slots, as they were taken out above.
            let most = cfg.kv_stage_tokens.div_ceil(KV_BLOCK);
            let beside = cache_split && cfg.kv_cache_tokens.is_none();
            let staged = |host: usize| match beside {
                true => 0,
                false => exec.kv_stage_cost(most.min(host)),
            };
            let now = n_blocks - hbm_blocks;
            let given = cfg.kv_cache_tokens.map(|_| hbm_blocks + staged(now));
            let split = |ctx_size: usize| kv_split::Split {
                chats: (max_seqs, kv_fit::context_blocks(ctx_size, spec_k)),
                before: auto_kv_want(
                    max_seqs,
                    kv_fit::context_blocks(ctx_size, spec_k),
                    cache_split,
                    shared,
                ),
                room,
                reads: reads.map(|r| kv_split::Reads { ctx: ctx_size, ..r }),
                keys,
                given,
            };
            let all = split(cfg.ctx_size).host_for_all(now, staged);
            let more = match (kv_small, cfg.kv_host_tokens) {
                (_, Some(given)) => kv_split::More::Given(given, all),
                (Some(_), None) => kv_split::More::Steps(now),
                // System memory has more than the cache can use: their keys' VRAM is short. Of
                // more VRAM the expert cache takes its half.
                (None, None) => match all.filter(|&host| budget <= kv_reach && host > budget) {
                    Some(host) => kv_split::More::Memory(
                        (host - budget) as u64
                            * tier_stage_bytes.iter().sum::<usize>() as u64
                            * if cfg.tp_pair.is_some() { 2 } else { 1 },
                    ),
                    None => kv_split::More::Vram(
                        (max_seqs * seq_blocks).saturating_sub(kv_reach.saturating_sub(staged(now)))
                            as u64
                            * keys.host as u64
                            * if beside { 2 } else { 1 },
                    ),
                },
            };
            let shorter =
                kv_split::ctx_for_all(cfg.ctx_size, |c| split(c).holds_all(budget, staged));
            if let Some(note) = kv_split::short_note(chats, cfg.ctx_size, n_blocks, more, shorter) {
                tracing::warn!("{note}");
            }
        }
        if given_short {
            let most = cfg.kv_stage_tokens.div_ceil(KV_BLOCK);
            let staged = |host: usize| exec.kv_stage_cost(most.min(host));
            if let Some(note) = kv_split::given_note(chats, cfg.ctx_size, n_blocks, staged) {
                tracing::info!("{note}");
            }
        }
        // On a GPU sharing the host's memory (or the CPU) the tower loads here, after the KV
        // pool and before the expert cache takes what the GPU has left.
        if !vision_early {
            vision = load_vision(
                &cfg,
                &vision_arch,
                exec.hp().n_embd as usize,
                &tokenizer,
                vision_gpu,
                vision_follower,
            )?;
        }
        // The GPU tower's scratch at the largest image, on the first stage (0 on the CPU).
        let vision_scratch = vision.as_ref().map_or(0, |v| v.gpu_scratch_bytes());
        // The measured step compute buffers per stage (for the startup report).
        let mut measured_compute: Vec<usize> = Vec::new();
        // Per stage: a long prompt's micro-chunk step buffer as measured (#1216).
        let mut measured_long: Vec<usize> = Vec::new();
        // Per stage, for the memory plan: the VRAM kept free of the expert cache for step
        // compute buffers, and the prompt steps' room the cache took (may spill to host).
        let mut planned_compute: Vec<usize> = Vec::new();
        let mut compute_spill: Vec<usize> = Vec::new();
        // The first stage's steps where the cache kept nothing for images (#1489).
        let mut cache_steps: Option<image_room::CacheSteps> = None;
        // The expert cache's refit (#1194): what the worker builds the cache again from.
        let mut refit: Option<Refit> = None;
        if mode == ExpertMode::Cache {
            // The cache takes the VRAM the compute buffers leave: measure what the longest
            // prompt steps (a full chunk at the end of the context) need on each stage. A
            // given size (`--expert-cache-gib`) must leave them as much (#433).
            let gpu = layout.stages[0].0.is_some();
            let keys_grow = exec.kv_keys_to_come().iter().any(|&k| k > 0);
            let backed_blocks = exec.kv_backed_blocks();
            let mut steps_grow: Option<StepsGrow> = None;
            let (mut compute, long, measured_prompt) = if gpu {
                // A context shorter than a chunk (GLM-5's, capped at its indexer's budget)
                // never takes more than the context in one step.
                let mut tokens = cfg
                    .prefill_chunk
                    .min(cfg.max_batch_tokens)
                    .min(cfg.ctx_size)
                    .max(1);
                if layout.stages.len() > 1 && cfg.pipeline_micro > 0 {
                    tokens = tokens.min(cfg.pipeline_micro);
                }
                let n_past = cfg.ctx_size.saturating_sub(tokens);
                let err = |what: String| {
                    move |e: crate::model::core::ModelError| {
                        LoadError::Device(format!("cannot build {what}: {e}"))
                    }
                };
                // With the KV cache's rest in system memory, a step copies what it reads of it to
                // VRAM first (#1531): 0.5 GiB for a 262,144-token chat, which experts use better
                // (Qwen4-35B-A3B: 266 slots). A step without the room reads in place: 280 tokens
                // after 112K took 0.84 s instead of 0.82.
                let in_place = splits && host_tokens > 0;
                if in_place {
                    cfg.residency.protect_share = crate::residency::policy::PROTECT_SHARE;
                }
                let prompt = if in_place {
                    exec.measure_plain_prompt_step(tokens, n_past)
                } else {
                    exec.measure_prompt_step(tokens, n_past)
                }
                .map_err(err(format!("a {tokens}-token prompt step")))?;
                // A full decode batch, and with speculation a full verify batch: their graphs are
                // kept beside the prompt step's. With paged attention a batch's buffers grow
                // with the context its sequences read together (sparse attention lists every
                // sequence's pools), which the KV pool bounds: a full batch whose sequences share
                // the pool, or one long sequence beside short ones (`fit::beside`, #1381),
                // whichever takes more. Gather attention pads every sequence to the longest: a
                // full batch at the end of the context.
                let paged = exec.steps_paged();
                let mut batch = |blocks: usize, n_tok: usize, verify: bool| {
                    let pool = blocks * KV_BLOCK;
                    let past = if paged {
                        (pool / max_seqs.max(1)).min(cfg.ctx_size)
                    } else {
                        cfg.ctx_size
                    }
                    .saturating_sub(spec_k + 1);
                    let mut most = exec.measure_step(max_seqs, n_tok, past, verify)?;
                    let beside = fit::beside(max_seqs, n_tok, pool, cfg.ctx_size, verify);
                    if let Some(parts) = beside.filter(|_| paged) {
                        for (m, b) in most.iter_mut().zip(exec.measure_groups(&parts)?) {
                            *m = b.max(*m);
                        }
                    }
                    Ok(most)
                };
                let mut batches = |blocks: usize| {
                    let decode = batch(blocks, 1, false)
                        .map_err(err(format!("a {max_seqs}-sequence decode step")))?;
                    let verify = if spec_k > 0 {
                        batch(blocks, spec_k + 1, true)
                            .map_err(err(format!("a {max_seqs}-sequence verify step")))?
                    } else {
                        vec![0; prompt.len()]
                    };
                    Ok::<_, LoadError>((decode, verify))
                };
                // Where the cache gives VRAM as chats fill system memory, it leaves room for the
                // batches of a KV cache without that part, and gives the rest with the index
                // keys: NemoChonk's of 16 chats in 2.2M tokens take 0.5 GiB more than in 262,144.
                let first = (auto_kv_want(max_seqs, seq_blocks, true, shared).max(backed_blocks))
                    .min(n_blocks);
                let from = if keys_grow { first } else { n_blocks };
                let (decode, verify) = batches(from)?;
                if from < n_blocks {
                    let (d, v) = batches(n_blocks)?;
                    let sum = |d: &[usize], v: &[usize]| -> Vec<usize> {
                        d.iter().zip(v).map(|(d, v)| d + v).collect()
                    };
                    steps_grow = Some(StepsGrow {
                        from,
                        all: n_blocks,
                        bytes: (sum(&d, &v).iter().zip(sum(&decode, &verify)))
                            .map(|(all, now)| all.saturating_sub(now))
                            .collect(),
                    });
                }
                // A long prompt's micro-chunk over the lent cache: what a lend must free sizes
                // how much of the cache long prompts keep (`ResidencyConfig::lend_need`).
                // The bounded host tier (one GPU): a whole pass's step, as a kept slot's
                // experts are neither copied nor read from the checkpoint.
                let tier = exec.model().host_tier().is_some() && layout.stages.len() == 1;
                // #37: one GPU with every expert in host memory reads a prompt in one step.
                // The same pass-sized step sizes the slots its lends keep; a longer prompt's
                // lend keeps fewer (`ResidencyConfig::lend_more`), or none.
                // `LEGION_DEBUG_WHOLE_KEEP=0` lends every slot for every long prompt, as before
                // (A/B runs; the output is the same either way).
                let whole = tier_whole
                    && layout.stages.len() == 1
                    && std::env::var_os("LEGION_DEBUG_WHOLE_KEEP").is_none_or(|v| v != "0");
                let long = if cfg.residency.staging
                    && cfg.residency.lend_keep.is_empty()
                    && cfg.long_prompts.min_tokens > 0
                    && kv_split::sizes_long_step(
                        layout.stages.len(),
                        tier || whole || cfg.tp_pair.is_some(),
                        keys_grow,
                    ) {
                    let tokens = if tier || whole {
                        ssd_tier::HOST_TIER_PASS.min(cfg.ctx_size / 2)
                    } else if layout.stages.len() == 1 {
                        // A pair's rank (#1439) runs a whole step per graph, no micro-chunks; so
                        // does one GPU.
                        let l = &cfg.long_prompts;
                        l.lent_budget(l.alone_tokens.max(l.batch_tokens))
                            .min(cfg.ctx_size / 2)
                    } else {
                        cfg.long_prompts.micro
                    };
                    let long = exec
                        .measure_prompt_step(tokens, cfg.ctx_size.saturating_sub(tokens))
                        .map_err(err(format!("a {tokens}-token long prompt step")))?;
                    if whole {
                        cfg.residency.lend_spread_upto = tokens;
                        // #1430: what a longer prompt's bigger step takes beyond that one, so
                        // its lend keeps the slots that leave it room too. Only where the
                        // biggest step is bounded (ggml's `mul_mat_id` cap) and so measured
                        // itself: elsewhere such a lend keeps none. Always the biggest step:
                        // a prompt that joins while the cache is lent can fill it.
                        let l = &cfg.long_prompts;
                        let most = l.alone_tokens.max(l.batch_tokens).max(cfg.max_batch_tokens);
                        let to = l.lent_budget(most);
                        // Several prompts share a step, so a shorter context bounds nothing.
                        let bounded =
                            to > tokens && to <= cfg.ctx_size.min(3 * ssd_tier::HOST_TIER_PASS);
                        if bounded && cfg.tp_pair.is_none() {
                            match exec.measure_prompt_step(to, cfg.ctx_size - to) {
                                Ok(big) => {
                                    // A lent step's graph stages its experts: ~8% more
                                    // than the unlent one measured here.
                                    let bytes =
                                        (big[0] + big[0] / 12).saturating_sub(long[0]) as u64;
                                    tracing::info!(
                                        tokens,
                                        to,
                                        more_mib = bytes >> 20,
                                        "a longer prompt's bigger step, for the slots its lend keeps"
                                    );
                                    cfg.residency.lend_more = Some(bytes);
                                }
                                Err(e) => tracing::warn!(
                                    error = %e,
                                    to,
                                    "cannot measure a longer prompt's step: its lend keeps no slots"
                                ),
                            }
                        }
                    }
                    long
                } else {
                    Vec::new()
                };
                let mib = |v: &[usize]| v.iter().map(|&b| b >> 20).collect::<Vec<_>>();
                tracing::info!(
                    tokens,
                    prompt_mib = ?mib(&prompt),
                    decode_mib = ?mib(&decode),
                    verify_mib = ?mib(&verify),
                    long_mib = ?mib(&long),
                    "step compute buffers"
                );
                // Per stage: the kept mixed graphs (two prompt steps and a verify batch's
                // micro-batches, at most a full verify batch) and the decode graphs (a full
                // batch, whole or split).
                let compute: Vec<usize> = (0..prompt.len())
                    .map(|i| 2 * prompt[i] + verify[i] + decode[i])
                    .collect();
                (compute, long, prompt)
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
            // The MTP head's passes at a full batch, on the last stage, when nothing gates its
            // drafts there (`vram::mtp_full_batch`): its draft and take-in buffers, measured.
            // A fixed depth (`--spec-fixed`, `--deterministic`) drafts at every batch size too.
            let mtp_head = match vram::mtp_full_batch(
                gpu && matches!(drafting, Drafting::Mtp(_)) && !head_on_peer && spec_k > 0,
                !cfg.spec.fixed
                    && !crate::spec::adaptive::cost_model_ungated_large(max_seqs, &cfg.spec),
                max_seqs,
            ) {
                Some(n) => {
                    let past = if exec.steps_paged() {
                        let shared = (n_blocks * KV_BLOCK / n).min(cfg.ctx_size);
                        shared.saturating_sub(spec_k + 1)
                    } else {
                        cfg.ctx_size.saturating_sub(spec_k + 1)
                    };
                    let err = |what: &str| {
                        let what = what.to_string();
                        move |e: crate::model::core::ModelError| {
                            LoadError::Device(format!("cannot build {what}: {e}"))
                        }
                    };
                    let draft = exec
                        .measure_mtp(n, 1, past)
                        .map_err(err("a full batch's MTP draft pass"))?;
                    let take_in = if exec.mtp_shares_kv() {
                        0
                    } else {
                        let n_tok = spec::TAKE_IN_TAIL + spec_k + 1;
                        exec.measure_mtp(n, n_tok, past.saturating_sub(n_tok))
                            .map_err(err("a full batch's MTP take-in pass"))?
                    };
                    tracing::info!(
                        seqs = n,
                        draft_mib = draft >> 20,
                        take_in_mib = take_in >> 20,
                        "MTP head's compute buffers at a full batch (--spec-gate-cost-model off), \
                         kept free of the expert cache on the last GPU"
                    );
                    draft + take_in
                }
                None => 0,
            };
            // Room for the LM head at the most rows a step asks it for, on the last stage
            // (`vram::head_pool_bytes`): kept free of the cache, and not counted as room a long
            // prompt's lend finds free. The head's F16 copy is made in parts since #1478, but
            // the cache fills all it is given: without this room NemoChonk at 16 users and 3
            // fixed drafts could not allocate a step's buffer on the last GPU.
            let head_pool = if gpu {
                // A fixed depth drafts at every batch size: with `--spec-fixed --spec-k 3` at 16
                // sequences a verify step asks for 64 rows (NemoChonk's head, 1.5 GiB in F16,
                // ran the last GPU out of memory after warmup, #1414).
                let ungated = cfg.spec.fixed
                    || (crate::spec::adaptive::cost_model_ungated_large(max_seqs, &cfg.spec)
                        && matches!(drafting, Drafting::Mtp(_) | Drafting::Model(_)));
                let rows = vram::max_head_rows(
                    max_seqs,
                    spec_k,
                    ungated,
                    cfg.spec.max_batch,
                    depth_policy_max_rows(&cfg.spec, &drafting),
                )
                // `--spec-gated-depth`: every sequence may draft that deep past the gate (#1377).
                .max(gated_depth_rows(&cfg.spec, &drafting, max_seqs, spec_k));
                match exec.model().w("output.weight") {
                    Ok(w) if !w.is_host() && !w.is_meta() => vram::head_pool_bytes(
                        volta,
                        // SAFETY: a type query.
                        unsafe { crate::ggml::ffi::ggml_is_quantized(w.ty()) },
                        w.elements(),
                        w.ne()[0] as usize,
                        rows,
                    ),
                    _ => 0,
                }
            } else {
                0
            };
            if head_pool > 0 {
                tracing::info!(
                    head_pool_mib = head_pool >> 20,
                    "room for steps of 64+ LM head rows, kept free of the expert cache on the last \
                     GPU"
                );
            }
            // `--expert-cache-fill-prompt-room`: the prompt steps' room goes to the cache where
            // their buffers can spill into host memory. The default on V100s (an AC922) and a GH200,
            // and on the bounded host tier's machine and model with every routed expert in host
            // memory (`tier_whole`, #37 round 17): prompts of 2K and more lend the cache whole, so
            // only short ones' buffers may spill; ~120 more slots on a 24 GB card.
            // Not on a pair's rank (#1439), whose cache no refit builds again with a prompt step's
            // room free: its short prompts' buffers went to host memory step after step (a 1.6K
            // prompt read in 6.1 s, 2.4 s in VRAM).
            let fill_prompt_room = (cfg.residency)
                .fills_prompt_room((spill_default && cfg.tp_pair.is_none()) || tier_whole);
            if fill_prompt_room && layout.stages.iter().any(|(d, _)| d.is_some_and(spills)) {
                tracing::info!(
                    "expert cache takes the prompt steps' compute room (prompt buffers may spill \
                     into host memory; --no-expert-cache-fill-prompt-room keeps it)"
                );
            }
            let cache_compute: Vec<usize> = if fill_prompt_room {
                let prompt_room = compute
                    .iter()
                    .zip(&measured_prompt)
                    .map(|(&c, &p)| c.saturating_sub(2 * p));
                layout
                    .stages
                    .iter()
                    .zip(prompt_room.zip(&compute))
                    .map(
                        |((d, _), (lean, &full))| {
                            if d.is_some_and(spills) { lean } else { full }
                        },
                    )
                    .collect()
            } else {
                compute.clone()
            };
            compute_spill = compute
                .iter()
                .zip(&cache_compute)
                .map(|(&c, &l)| c.saturating_sub(l))
                .collect();
            // The head's room stays out of the kept step graphs' budget below: its graphs
            // keep buffers of their own.
            let mut cache_compute = cache_compute;
            if let Some(last) = cache_compute.last_mut() {
                *last += mtp_head + head_pool;
            }
            // The vision tower's scratch (#1195): its images run beside the steps.
            let kept = image_room::cache_scratch(
                cfg.tp_pair.is_some(),
                vision.as_ref().map(|v| v.projector()),
                vision_mode,
                vision_scratch,
            );
            if let Some(first) = cache_compute.first_mut() {
                if kept < vision_scratch {
                    cache_steps = Some(image_room::CacheSteps {
                        planned: *first + COMPUTE_MARGIN,
                        lent: 0,
                    });
                }
                *first += kept;
            }
            planned_compute = cache_compute.clone();
            let mut pinned = vec![0; cache_compute.len()];
            if let Some(last) = pinned.last_mut() {
                *last = head_pool;
            }
            // `--kv-vmm-keep` (#814): the pools' blocks past the kept ones give their VRAM to
            // the cache, and a lend must free it again beside a long step's buffers (the
            // blocks are mapped while the cache is lent).
            measured_long.clone_from(&long);
            let mut long = long;
            if let Some(tokens) = kv_keep {
                let tail = kv_vmm::tail_end(hbm_blocks, n_blocks, grows, one_tier);
                let plain = tail.is_some()
                    && exec.kv_slot_blocks() == 0
                    && layout.node.is_none()
                    && (tp_start.is_none() || cfg.tp_pair.is_some())
                    && cfg.long_prompts.min_tokens > 0
                    // No measured long step with every expert in host memory on one GPU: a
                    // lend there frees every slot, the tail's bytes among them.
                    && (!long.is_empty() || (tier_whole && kv_tier));
                if let Some((end, tiered)) = tail.filter(|_| kv_vmm_all && plain) {
                    let keep = crate::residency::kv_vmm::keep_blocks(tokens, KV_BLOCK, end);
                    if let Some((lend, bytes)) = kv_vmm::KvLend::at_load(
                        &exec,
                        &layout,
                        keep,
                        (end, tiered),
                        // A pair's ranks map all of it: they agree on no part.
                        kv_tier || (tiered && tp_start.is_none() && cfg.tp_pair.is_none()),
                        cfg.keep_vram_free,
                    )? {
                        for (l, b) in long.iter_mut().zip(&bytes) {
                            *l += b;
                        }
                        if tiered && lend.shape().1 {
                            exec.set_keys_ahead(lend.key_blocks(seq_blocks), &bytes);
                        }
                        kv_lent_bytes = bytes;
                        kv_lend = Some(lend);
                    }
                } else if cfg.switches.kv_vmm_keep.is_some() {
                    tracing::warn!(
                        "--kv-vmm-keep: needs --kv-vmm on every stage's GPU, no KV host tier, \
                         sequence slots, tensor parallelism or second node, and long prompts \
                         lending the cache (a layer split); ignored"
                    );
                }
            }
            if let (Some(steps), Some(&long)) = (&mut cache_steps, long.first()) {
                steps.lent = long + cfg.residency.cache_reserve as usize;
            }
            // The refit (#1194): a plain layer split over discrete GPUs, its cache sized by the
            // reserve now, is built again after the server's warmup at what that measured.
            let refits = cfg.residency.refit
                && gpu
                && layout
                    .stages
                    .iter()
                    .all(|(d, _)| d.is_some_and(|d| d.kind() == crate::ggml::DeviceKind::Gpu))
                && cfg.residency.cache_bytes.is_none()
                && cfg.residency.ep.is_none()
                && exec.model().host_tier().is_none()
                && exec.model().pair_tp().is_none()
                && !layout.glm_par
                && layout.node.is_none()
                && tp_start.is_none();
            // Then Legion's kernels this model can launch take their code's VRAM now, not on
            // first use after the cache took what was free.
            #[cfg(feature = "cuda")]
            if refits {
                let cuda: std::collections::BTreeSet<usize> =
                    layout_gpus(&layout).filter_map(cuda_index).collect();
                let mut types: Vec<_> =
                    (exec.model().weights().tensors()).map(|t| t.ty()).collect();
                types.sort_unstable();
                types.dedup();
                let filter = crate::model::core::kernel_preload::Filter {
                    arch: exec.hp().arch.name().to_string(),
                    types,
                    gb10: false,
                };
                crate::model::core::kernel_preload::all(
                    &cuda.into_iter().collect::<Vec<_>>(),
                    &filter,
                );
            }
            let free_now = || -> Vec<Option<usize>> {
                (layout.stages.iter())
                    .map(|(d, _)| d.map(|d| d.memory().0))
                    .collect()
            };
            let mut free_before = free_now();
            let build = |exec: &mut Executor, cache_compute: &[usize], residency: &_| {
                build_expert_cache(
                    exec,
                    &layout,
                    residency,
                    cfg.compute_headroom,
                    cfg.keep_vram_free,
                    cache_compute,
                    &long,
                    &pinned,
                    &[],
                )
            };
            // A plain GPU's long steps are cut to what a lend frees (#1530), but planned whole.
            let least = exec.one_plain_gpu() && !tier_whole && exec.model().host_tier().is_none();
            cfg.residency.lend_keep_least = least && (keys_grow || kv_lend.is_some());
            let mut budgets = build(&mut exec, &cache_compute, &cfg.residency)?;
            // The index keys of chats in system memory take the experts' VRAM as they come, if
            // the cache can give it beside the KV pools' lent tail (not a small one's, or a layout
            // without lent tails).
            let keys = exec.kv_keys_to_come();
            let more = |s: usize| (steps_grow.as_ref()).map_or(0, |g| g.bytes[s]);
            let gives =
                (layout.stages.iter().zip(&keys).enumerate()).all(|(s, ((d, _), &keys))| {
                    let cuda = d.and_then(|d| d.discrete_cuda());
                    let experts = exec.model().experts().zip(cuda);
                    let parts = kv_lend.as_ref().is_some_and(|l| l.shape().1);
                    let tail = match parts {
                        true => 0,
                        false => kv_lent_bytes.get(s).copied().unwrap_or(0),
                    };
                    let has = experts.map_or(0, |(x, c)| x.sellable(c));
                    kv_split::gives_keys(has, keys, more(s), tail)
                });
            if !gives {
                exec.set_experts(None);
                exec.back_kv_keys()
                    .map_err(|e| LoadError::Device(format!("the KV index keys: {e}")))?;
                // Without the keys: the refit would count their VRAM as free, and its lends free
                // that much less for a long prompt's steps.
                free_before = free_now();
                for (s, c) in cache_compute.iter_mut().enumerate() {
                    *c += more(s);
                }
                for (s, c) in compute.iter_mut().enumerate() {
                    *c += more(s);
                }
                planned_compute.clone_from(&cache_compute);
                // Nothing is to take slots later: the long steps have all of them.
                cfg.residency.lend_keep_least &= kv_lend.is_some();
                budgets = build(&mut exec, &cache_compute, &cfg.residency)?;
                steps_grow = None;
            }
            kv_tail_parts = gives
                && keys.iter().any(|&k| k > 0)
                && (kv_lend.as_ref()).is_some_and(|l| l.tiered && l.shape().1);
            if keys.iter().any(|&k| k > 0) {
                tracing::info!(
                    keys_mib = ?keys.iter().map(|k| k >> 20).collect::<Vec<_>>(),
                    steps_mib = ?steps_grow.iter().flat_map(|g| &g.bytes).map(|b| b >> 20)
                        .collect::<Vec<_>>(),
                    as_chats_come = gives,
                    "VRAM for the index keys of chats in system memory, and their steps' buffers"
                );
            }
            exec.set_steps_grow(steps_grow);
            if refits && (exec.model().experts()).is_some_and(|x| x.host_tier().is_none()) {
                // A prompt step's room the cache took on GPUs whose prompt buffers may spill
                // (`--expert-cache-fill-prompt-room`): the reserve kept it free in practice.
                // The refit keeps one prompt step's (short prompts run in VRAM) and holds the
                // kept step graphs to it.
                let prompt: Vec<usize> = (compute_spill.iter()).map(|&s| s / 2).collect();
                let step_budget = (compute.iter().zip(&compute_spill).zip(&prompt))
                    .map(|((&c, &s), &p)| c - s + p)
                    .collect();
                refit = Some(Refit {
                    layout: layout.clone(),
                    cfg: cfg.residency.clone(),
                    headroom: cfg.compute_headroom,
                    keep_vram_free: cfg.keep_vram_free,
                    compute: cache_compute.clone(),
                    mtp_head,
                    prompt,
                    step_budget,
                    long: long.clone(),
                    pinned: pinned.clone(),
                    free_before,
                    budgets,
                });
            }
            // The kept step graphs stay within what the cache left them (#430).
            exec.set_compute_budget(compute.iter().map(|&b| b + COMPUTE_MARGIN).collect());
            measured_compute = compute;
        } else if mode == ExpertMode::Host && cfg.tp <= 1 {
            // Host experts leave the KV pool's headroom free: the kept step graphs stay within
            // it, less the reserve, as beside the cache (#433). Discrete GPUs only (a GPU
            // sharing the host's memory has its own reserve).
            let discrete = layout
                .stages
                .iter()
                .all(|(d, _)| d.is_some_and(|d| d.kind() == crate::ggml::DeviceKind::Gpu));
            if discrete {
                let budget: Vec<usize> = layout
                    .stages
                    .iter()
                    .enumerate()
                    .map(|(i, (d, _))| {
                        // The vision tower's scratch stays free on the first stage (#1195).
                        let vision = if i == 0 { vision_scratch } else { 0 };
                        vram::free_budget(
                            d.map_or(0, |d| d.memory().0),
                            cfg.residency.cache_reserve as usize
                                + vision
                                + d.map_or(0, |d| reserve_on(d.kind(), cfg.keep_vram_free)),
                        )
                    })
                    .collect();
                tracing::info!(
                    budget_mib = ?budget.iter().map(|&b| b >> 20).collect::<Vec<_>>(),
                    "kept step graphs' budget"
                );
                exec.set_compute_budget(budget);
            }
        }
        if cfg.pair_tp {
            if exec.model().experts().is_none() {
                tracing::warn!(
                    "--pair-tp: no expert cache (every expert in VRAM): nothing to pair"
                );
            }
            exec.set_pair_tp(true);
        }
        if cfg.tp_pair.as_ref().is_some_and(|p| p.sum.pairs() > 1) {
            let m = exec.model();
            let on = (m.weights().tensors())
                .chain(m.mtp_weights().into_iter().flat_map(|w| w.tensors()))
                .map(|t| (t.name(), t.cuda_device()));
            if let Some(e) = layout.misplaced(on, &stage_cuda(&layout)) {
                return Err(LoadError::Device(format!("--tp 2 --gpus 4: {e}")));
            }
        }
        // Before the buffers below: one per kept prompt graph (#1183).
        exec.set_prompt_graphs(prompt_graphs);
        // What the kept prompt graphs' buffers still take on a GPU sharing the host's memory
        // where they are not reserved below (#1490).
        let mut prompt_later = 0;
        // An integrated GPU's kept prompt graphs' compute buffers, allocated now at the size
        // of a full chunk at the end of the context, so the first long prompt does not grow
        // them chunk by chunk (#836; `--no-prompt-buffer-reserve`).
        if layout.stages[0].0.is_some() {
            let t_reserve = std::time::Instant::now();
            let mut tokens = cfg
                .prefill_chunk
                .min(cfg.max_batch_tokens)
                .min(cfg.ctx_size)
                .max(1);
            if layout.stages.len() > 1 && cfg.pipeline_micro > 0 {
                tokens = tokens.min(cfg.pipeline_micro);
            }
            let n_past = cfg.ctx_size.saturating_sub(tokens);
            // What the KV fit charged each kept graph on a GPU sharing the host's memory
            // ([`uma_step_graph_bytes`], at 64K depth). Plus the context-long part an
            // architecture's steps hold (#1410). The buffers take all of it: a smaller step
            // early in the context can need more than the full one at its end.
            let charged =
                shared.then(|| uma_step_graph_bytes(cfg.max_batch_tokens, chunked) + ctx_step());
            let room = charged.unwrap_or(0);
            let reserved = exec
                .reserve_prompt_buffers(tokens, n_past, room, cfg.keep_vram_free)
                .map_err(|e| {
                    LoadError::Device(format!("cannot build a {tokens}-token prompt step: {e}"))
                })?;
            if reserved.iter().all(|&(n, _)| n == 0) {
                prompt_later = prompt_graphs * room;
            } else {
                tracing::info!(
                    tokens,
                    n_past,
                    buffers = ?reserved.iter().map(|r| r.0).collect::<Vec<_>>(),
                    mib_each = ?reserved.iter().map(|r| r.1 >> 20).collect::<Vec<_>>(),
                    // Fewer buffers than kept graphs: the graphs share them (#836).
                    kept_graphs = prompt_graphs,
                    charged_mib_each = ?charged.map(|b| b >> 20),
                    chunked_scores = chunked && cfg.max_batch_tokens > LEAN_STEP_TOKENS,
                    seconds = t_reserve.elapsed().as_secs_f64(),
                    "prompt compute buffers reserved"
                );
            }
            // `--compute-headroom` given (#1396): the longest prompt step's buffer on each
            // discrete GPU, which nothing else measures there, against the headroom the KV
            // pool left. Not with an expert cache, which sizes itself by its own measurement.
            let discrete = layout
                .stages
                .iter()
                .any(|(d, _)| d.is_some_and(|d| d.kind() == crate::ggml::DeviceKind::Gpu));
            if cfg.compute_headroom_given && mode != ExpertMode::Cache && discrete {
                // The scheduler's biggest prompt step (`--max-batch-tokens`, or a whole image).
                let step = cfg
                    .max_batch_tokens
                    .max(image_step)
                    .min(cfg.ctx_size)
                    .max(1);
                check_compute_headroom(
                    &mut exec,
                    &layout,
                    cfg.compute_headroom,
                    step,
                    cfg.ctx_size.saturating_sub(step),
                );
            }
        }
        // Where the KV fit charged two shared prompt buffers that did not form (too little
        // memory for two, or none reserved): the stage keeps no more prompt graphs than the
        // buffers it charged, each in a buffer of its own (#836). Fresh plans, so the same bits.
        let prompt_lanes = exec.prompt_buffers_shared();
        let kept = crate::model::core::prompt_graphs_as_reserved(
            prompt_graphs,
            buffers_shared,
            prompt_lanes,
        );
        if kept != prompt_graphs {
            tracing::info!(
                prompt_graphs_was = prompt_graphs,
                prompt_graphs = kept,
                "shared prompt compute buffers not reserved: as many kept prompt graphs as the \
                 KV fit left buffers for"
            );
            exec.set_prompt_graphs(kept);
        }
        // The kept verify graphs' bytes, where they keep a share of their own (#858).
        if crate::model::core::verify_kept_graphs() > 0 {
            let budget: Vec<usize> = layout
                .stages
                .iter()
                .map(|(d, _)| {
                    verify_budget(cfg.switches.verify_kept_mib, d.map_or(0, |d| d.memory().0))
                })
                .collect();
            tracing::info!(
                graphs = crate::model::core::verify_kept_graphs(),
                budget_mib = ?budget.iter().map(|&b| b >> 20).collect::<Vec<_>>(),
                "kept verify graphs' budget per stage (--verify-kept-mib)"
            );
            exec.set_verify_budget(budget);
            // One buffer for all of them where two GPUs without peer access run the ranks (#1467).
            let far = cfg.tp_pair.as_ref().is_some_and(|p| p.sum.over_host());
            exec.set_verify_shared(cfg.switches.verify_shared_buffer.unwrap_or(far));
        }
        tracing::info!(
            model = %id,
            backend = %exec.backend_name(),
            stages = ?exec.stage_layers(),
            experts = ?mode,
            seconds = t.elapsed().as_secs_f64(),
            ctx_size = cfg.ctx_size,
            max_seqs,
            kv_cache_tokens = n_blocks * KV_BLOCK,
            cache_type_k = ?types.k,
            cache_type_v = ?types.v,
            // Per token of context in the pool (the full-attention layers' only, with rings).
            kv_bytes_per_token =
                KvPool::block_bytes_paged(&hp, 0..hp.n_layer, ring.is_some(), types) / KV_BLOCK,
            kv_cache_gib = (n_blocks
                * KvPool::block_bytes_paged(&hp, 0..hp.n_layer, ring.is_some(), types))
                as f64
                / (1u64 << 30) as f64,
            "model loaded"
        );
        // What each GPU holds once loaded (weights, expert cache, KV pool, kept step graphs) and
        // what it leaves free, as the driver reports it. A lend logs its own free VRAM.
        let gpus: Vec<(usize, usize)> = layout
            .stages
            .iter()
            .filter_map(|(d, _)| d.filter(|d| d.kind() == crate::ggml::DeviceKind::Gpu))
            .map(|d| {
                let (free, total) = d.memory();
                (total.saturating_sub(free) >> 20, free >> 20)
            })
            .collect();
        if !gpus.is_empty() {
            tracing::info!(
                used_mib = ?gpus.iter().map(|g| g.0).collect::<Vec<_>>(),
                free_mib = ?gpus.iter().map(|g| g.1).collect::<Vec<_>>(),
                "VRAM after load"
            );
        }
        if let Some(r) = ring {
            let sliding = KvPool::sliding_token_bytes(&hp, 0..hp.n_layer, types);
            let full = KvPool::block_bytes_paged(&hp, 0..hp.n_layer, true, types) / KV_BLOCK;
            tracing::info!(
                kv_bytes_per_token_full_layers = full,
                kv_bytes_per_token_sliding_layers = sliding,
                ring_positions = r.positions(),
                rings = r.sets,
                rings_gib = (r.sets * r.positions() * sliding) as f64 / (1u64 << 30) as f64,
                context_tokens_total = n_blocks * KV_BLOCK,
                context_tokens_per_sequence = (n_blocks * KV_BLOCK).min(cfg.ctx_size),
                "sliding-window layers in rings (prefix cache off; --swa-full keeps every position)"
            );
        }

        // The other ranks' answers to "do all your main-pass MoE routers take Legion's kernel"
        // (their hello, by rank): the grid's fold below needs every rank's yes (#1183).
        let mut peer_router_miss: Vec<(usize, Option<String>)> = Vec::new();
        // Over two machines (#562): rank 1 runs its layers for rank 0 from here on; rank 0
        // connects to it, and both keep the smaller KV pool.
        if let Some(share) = &layout.node {
            let peer = cfg
                .node
                .as_ref()
                .map_or("", |n| n.peer.as_str())
                .to_string();
            if n_blocks > hbm_blocks {
                return Err(LoadError::Device(
                    "a KV host tier over two nodes: not supported".into(),
                ));
            }
            if share.rank == 1 {
                // The MTP head drafts here, for rank 0 (#560).
                let drafter = match drafting {
                    Drafting::Mtp(d) => Some(d),
                    _ => None,
                };
                return Err(node::follow(exec, drafter, share, &peer, n_blocks));
            }
            let link = crate::node::Link::connect(&peer, std::time::Duration::from_secs(600))
                .map_err(|e| LoadError::Device(format!("--node-peer {peer}: {e}")))?;
            let mut remote = crate::model::core::Remote::new(link);
            let theirs = match remote.call(crate::node::hello(hp.n_layer, share.split, n_blocks)) {
                Ok(crate::node::Reply::Hello {
                    n_blocks,
                    router_miss,
                    router_cell,
                }) => {
                    grid::same_router_cell(
                        1,
                        router_cell,
                        crate::model::core::router_cells::cell(),
                    )
                    .map_err(LoadError::Device)?;
                    peer_router_miss.push((1, router_miss));
                    n_blocks as usize
                }
                Ok(r) => {
                    return Err(LoadError::Device(format!(
                        "node rank 1 answered hello with {r:?}"
                    )));
                }
                Err(e) => return Err(LoadError::Device(format!("node rank 1: {e}"))),
            };
            if theirs < n_blocks {
                exec.resize_kv(theirs).map_err(|e| {
                    LoadError::Device(format!("cannot resize the KV pool to rank 1's: {e}"))
                })?;
                n_blocks = theirs;
                hbm_blocks = hbm_blocks.min(theirs);
            }
            tracing::info!(
                peer,
                layers = ?share.layers,
                kv_cache_tokens = n_blocks * KV_BLOCK,
                "node rank 0: rank 1 runs the layers from {}",
                share.split
            );
            exec.set_remote(remote);
        }
        if let Some(tokens) = cfg.kv_lend_dry
            && kv_lend.is_none()
        {
            let keep = crate::residency::kv_vmm::keep_blocks(tokens, KV_BLOCK, n_blocks);
            hbm_blocks = cfg.kv_tier_dry.map_or(hbm_blocks, |t| t / KV_BLOCK);
            kv_lend = kv_vmm::KvLend::dry(&exec, keep, hbm_blocks, hbm_blocks < n_blocks);
        }
        // Tensor parallelism over machines (#619): the ranks above 0 run rank 0's steps from
        // here on; rank 0 connects to them, and every rank keeps the fewest KV blocks.
        let mut tp_buffer_bytes = 0u64;
        if let Some(p) = &cfg.tp_pair
            && cfg.tp_prefill == TpPrefill::Experts
        {
            // The pair's GPUs are neighbours: rank 0's, then rank 1's.
            let peer = p.cuda + 1 - 2 * p.rank;
            (p.halves.tell(&exec, p.rank, peer))
                .map_err(|e| LoadError::Device(format!("--tp-prefill experts: {e}")))?;
        }
        // What the ring copies leave free where they share the GPU's memory (#1490): the OS's
        // share, the headroom for the step buffers still to come, the prompt buffers the load
        // did not reserve and the drafter's caches, made when a sequence first drafts.
        let ring_reserve = integrated.then(|| {
            let drafter = match &drafting {
                Drafting::Model(d) => d.later_bytes(),
                _ => 0,
            };
            (cfg.uma_free + cfg.compute_headroom + prompt_later + drafter) as u64
        });
        if let Some(mut start) = tp_start.take() {
            if cfg.tp_net.is_some() {
                start.compare(rank_settings::of(&rank_settings::Rank {
                    cfg: &cfg,
                    model: exec.model(),
                    paged: exec.steps_paged(),
                    captures: exec.captured_layers(),
                }));
            }
            // `--tp-per-gpu`'s ranks keep host tiers of their own (#1131): each reads its own
            // blocks past the device's in its steps, as one GPU alone does.
            let stages = cfg.tp_pair.as_ref().map_or(1, |p| p.sum.pairs());
            tp_node::check_exec(
                &exec,
                stages,
                cfg.tp_pair.is_none() && n_blocks > hbm_blocks,
            )?;
            if start.rank() > 0 {
                // `--tp-draft-split`: its share of the drafter runs rank 0's draft rounds.
                let drafter = match std::mem::replace(&mut drafting, Drafting::Off) {
                    Drafting::Model(d) => Some(d),
                    _ => None,
                };
                if cache_watch.take().is_some_and(|w| w.finish() > 0) {
                    load_cache::gather_free();
                }
                return Err(tp_node::follow(
                    exec,
                    start,
                    n_blocks,
                    ring_room::RingRoom {
                        bufts: ring_save_bufts(&layout),
                        reserve: ring_reserve,
                    },
                    drafter,
                    kv_lend,
                    cfg.gpus,
                ));
            }
            let splits = tp_node::PairSplits {
                drafter: tp_node::splits_drafter(&cfg),
                head: cfg.tp_pair_head_split,
            };
            let (blocks, presized, misses) =
                tp_node::lead(&mut exec, start, n_blocks, kv_lend.as_ref(), splits)?;
            // Every rank has loaded. One that reads the checkpoint over the network from this
            // machine has filled the page cache here again since the release above (21 GiB with
            // two DGX Sparks), and with little free memory left the kernel compacts it while
            // requests run (#1456).
            if drop_cache {
                gguf.release_page_cache();
            }
            peer_router_miss.extend(misses);
            tp_buffer_bytes = presized.map_or(0, |p| p.bytes as u64);
            n_blocks = n_blocks.min(blocks);
            hbm_blocks = hbm_blocks.min(blocks);
        }

        if cache_watch.take().is_some_and(|w| w.finish() > 0) {
            load_cache::gather_free();
        }

        // #1159: VRAM the fit could not see free (it measured the steps' buffers next to
        // what the load held then) goes to the slots' shared chunks too, the steps' buffers,
        // their margin and LEND_SAFETY left free.
        if exec.kv_slot_lend() > 0 {
            let least = (layout.tp_devices.iter())
                .map(|d| d.memory().0)
                .min()
                .unwrap_or(0);
            let keep = exec.kv_slot_lend_keep() + LEND_SAFETY;
            let n_dev = layout.tp_devices.len().max(1);
            let chunk = (LAZY_CHUNK_BLOCKS * exec.kv_block_bytes() / n_dev).max(1);
            let most = (max_seqs * exec.kv_slot_blocks()).saturating_sub(exec.kv_slot_lend());
            let want = (least.saturating_sub(keep) / chunk * LAZY_CHUNK_BLOCKS).min(most);
            if want > 0 {
                let added = exec.lend_kv_slots_more(want);
                tracing::info!(
                    added_tokens = added * KV_BLOCK,
                    shared_device_tokens = exec.kv_slot_lend() * KV_BLOCK,
                    free_mib = least >> 20,
                    kept_free_mib = keep >> 20,
                    "KV slots: more shared VRAM after the load"
                );
            }
        }
        // #1523: what file cache in the GPUs' memory took from the shared VRAM is owed to it.
        let mut owed_chunks = 0;
        if tp_fit
            && exec.kv_slot_blocks() > 0
            && hbm_blocks < max_seqs * exec.kv_slot_blocks()
            && (exec.kv_slot_lend() > 0 || exec.kv_slot_host_budget().is_some())
            && lend_fits(&exec, &layout)
        {
            let n_dev = layout.tp_devices.len().max(1);
            let chunk = (LAZY_CHUNK_BLOCKS * exec.kv_block_bytes() / n_dev).max(1);
            let all = max_seqs * exec.kv_slot_blocks();
            let more = all.saturating_sub(hbm_blocks + exec.kv_slot_lend()) / LAZY_CHUNK_BLOCKS;
            let cache = image_room::cache_owed(
                exec.kv_slot_cache(),
                gpu_page_cache(&layout.tp_devices),
                exec.kv_slot_lend(),
            );
            owed_chunks = (cache / chunk).min(more);
            if owed_chunks > 0
                && let Some(note) =
                    crate::hw::numa::page_cache_note(&gpu_page_caches(&layout.tp_devices))
            {
                tracing::warn!(
                    shared_device_tokens = exec.kv_slot_lend() * KV_BLOCK,
                    "the chats' history starts with less GPU memory than it could have \
                     (slower long chats): {note}. It takes up to {} tokens more once that memory \
                     is free, without a restart",
                    owed_chunks * LAZY_CHUNK_BLOCKS * KV_BLOCK
                );
            }
        }
        // Prefix caching where the radix tree cannot serve (rings, slots): warm sequences,
        // each ring saved at the end of its prompt in pinned host memory.
        let warm_on = saved_slots > 0
            && (ring.is_some() || exec.kv_slot_blocks() > 0)
            && !hp.has_slot_state();
        // On a GPU sharing the host's memory before the plan below, which counts them (#1490).
        let mut ring_saved_bytes = 0;
        if warm_on
            && integrated
            && let Some(r) = ring
        {
            ring_saved_bytes = save_rings(&mut exec, &layout, &cfg, ring_reserve, r.sets, max_seqs);
        }
        let load_report = load_report(
            &layout,
            &mut exec,
            &cfg,
            LoadFacts {
                mode,
                native_ctx,
                auto_tier,
                n_blocks,
                hbm_blocks,
                tier_nodes: &tier_nodes,
                bytes_per_token: KvPool::block_bytes_paged(
                    &hp,
                    0..hp.n_layer,
                    ring.is_some(),
                    types,
                ) / KV_BLOCK,
                ring,
                state_bytes: &stage_state_bytes,
                compute: &measured_compute,
                chunked_scores: chunked,
                ctx_step_bytes: ctx_step(),
                prompt_buffers_shared: buffers_shared,
                vision_scratch,
                ngram,
                engram,
                chat_blocks: seq_blocks,
                saved_host_bytes: saved_host_bytes + ring_saved_bytes,
                tp_buffer_bytes,
            },
        );
        log_memory_plan(
            &layout,
            &mut exec,
            &load_report,
            MemoryPlanFacts {
                ctx_size: cfg.ctx_size,
                max_seqs,
                n_blocks,
                kv_lend: kv_lend.as_ref(),
                kv_lent_bytes: &kv_lent_bytes,
                planned_compute: &planned_compute,
                compute_spill: &compute_spill,
                compute_headroom: cfg.compute_headroom,
            },
        );

        // Every rank has its weights (a pair's second one too): nothing pushes the table out now.
        if let Some(table) = exec.model().ngram_table()
            && let Some(r) = table.refill(|t| {
                if let Some(c) = gguf.checkpoint() {
                    c.release_pages();
                }
                gguf.shard_paths().for_each(|p| t.release_others(p));
            })
        {
            let gib = |b: Option<u64>| b.map(|b| b as f64 / (1u64 << 30) as f64);
            tracing::info!(
                missing_gib = ?gib(r.missing_before),
                missing_after_gib = ?gib(r.missing_after),
                checkpoint_cache_dropped = r.released,
                too_little_memory = r.skipped,
                seconds = r.seconds,
                "n-gram table not locked: its reclaimed pages read again after the load"
            );
        }

        let (submit, rx) = std::sync::mpsc::channel();
        let arrived = Arc::new(arrivals::Arrivals::default());
        let coming = Arc::new(waves::Coming::default());
        let warming = Arc::new(AtomicBool::new(false));
        let refits_cache = refit.is_some();
        let refit_go = Arc::new(AtomicBool::new(false));
        let expert_stats = exec.experts_mut().map(|experts| experts.stats());
        let board = Arc::new(super::slot_board::SlotBoard::new(max_seqs.max(1)));
        let stats = Arc::new(Mutex::new(EngineStats {
            rooflines: bandwidth::stage_rooflines(&layout),
            // Lazily backed slots (#1131): what the pool hands out at once.
            kv_blocks_total: exec
                .kv_slot_host_budget()
                .map_or(n_blocks, |held| lazy_slot_cap(held, max_seqs).min(n_blocks))
                as u32,
            expert_cache_slots: expert_stats.as_ref().map_or(0, |s| s.slots as u32),
            expert_cache_layers: expert_stats.as_ref().map_or(0, |s| s.layers as u32),
            ..Default::default()
        }));
        // A head with its own cache takes in every step's positions even when nothing is drafted;
        // a block drafter drafts any depth in one pass.
        let block = drafting.block_drafts().is_some();
        let make_depth = {
            let policy = (matches!(drafting, Drafting::Mtp(_)) || block) && !cfg.spec.fixed;
            let holds = matches!(&drafting, Drafting::Model(d) if d.holds_take_ins());
            let (take_in, steady) = (!exec.mtp_shares_kv(), exec.meta_co_init());
            let pad_longest = cfg.spec.pad_longest && cfg.spec.row_cost;
            let fast_climb = cfg.spec.fast_climb;
            let short_from = cfg.spec.draft_short_block_from;
            // Only where the problem was measured: `--tp 2` on two GPUs without peer access (#1467).
            let clean_prices = cfg.tp_pair.as_ref().is_some_and(|p| p.sum.over_host());
            // Batches the gate would stop, there: weighed against a plain step timed steady.
            let muse = hp.arch.name() == crate::model::muse::ARCH;
            let plain_from = plain_steps_from(
                muse && !cfg.spec.gate_cost_model,
                clean_prices,
                cfg.spec.max_batch,
            );
            move || {
                policy.then(|| {
                    if block {
                        let mut d = if holds {
                            crate::spec::depth::DepthModel::block_holding()
                        } else {
                            crate::spec::depth::DepthModel::block()
                        }
                        .pass_by_depth(short_from);
                        if let Some(n) = plain_from {
                            d.time_plain_from(n);
                        }
                        d
                    } else {
                        crate::spec::depth::DepthModel::new(take_in)
                            .pad_longest(pad_longest)
                            .steady_prices(steady)
                            .fast_climb(fast_climb)
                            .clean_prices(clean_prices)
                    }
                })
            }
        };
        let depth = make_depth();
        let (warm_depths, verify_warmup) = verify_warm
            .then(|| {
                let qsa = crate::model::qwen4::params(&hp).and_then(|p| p.qsa.as_ref());
                verify_warmup::plan(
                    spec_k.min(cfg.spec.k),
                    block,
                    crate::model::core::verify_kept_graphs(),
                    qsa.map_or((0, 0), |q| (q.top_k, q.kpool)),
                    cfg.ctx_size,
                )
            })
            .flatten()
            .map(|(combos, requests)| {
                let worker = verify_warmup::WarmDepths {
                    combos,
                    now: None,
                    on: false,
                    fresh: Box::new(make_depth),
                };
                (worker, requests)
            })
            .unzip();
        let verify_warming = Arc::new(AtomicBool::new(false));
        // Sequence slots (`--kv-slots`): one per admitted sequence, its blocks in order.
        let slot_blocks = exec.kv_slot_blocks();
        if warm_on
            && !integrated
            && let Some(r) = ring
        {
            let budget = exec.kv_slot_host_budget();
            save_rings(&mut exec, &layout, &cfg, ring_reserve, r.sets, max_seqs);
            if let Some(held) = exec.kv_slot_host_budget()
                && budget != Some(held)
                && let Ok(mut s) = stats.lock()
            {
                s.kv_blocks_total = lazy_slot_cap(held, max_seqs).min(n_blocks) as u32;
            }
        }
        let kv_admission = preempt::resolve(cfg.kv_admission, pipeline_groups, slot_blocks);
        let slo = slo::start(cfg.slo);
        // `--pipeline-mtp-split` (#765): the rounds' stage times, for the server's split.
        let split_probe = (cfg.pipeline_mtp_split
            && pipeline_groups > 1
            && drafts_with_mtp_head(&cfg.spec)
            && exec.stage_layers().len() > 1)
            .then(|| {
                let layers = exec.stage_layers().iter().map(|r| r.len()).collect();
                Arc::new(Mutex::new(pipe_split::Probe::new(layers)))
            });
        // After every measurement: from now on a step runs, in VRAM or not.
        // Any step may need it once something else takes the GPUs' memory (#1523).
        if local_tp && let Some(spill) = tp_step_spill(&layout, &hp, cfg.max_batch_tokens) {
            exec.set_tp_spill(spill);
        }
        crate::ggml::gpu_full::arm();
        let slot_host_budget = exec.kv_slot_host_budget();
        let slot_lend = exec.kv_slot_lend();
        let tower_leaves = (vision.as_ref())
            .filter(|_| vision_lean || cache_steps.is_some())
            .and_then(|v| v.steps_room());
        if let (Some(room), Some(told)) = (&step_room, &tower_leaves) {
            let kept = room.kept(exec.compute_bytes(0), cfg.max_batch_tokens.max(1));
            told.store(kept, Ordering::Relaxed);
        }
        if let (Some(steps), Some(told)) = (&cache_steps, &tower_leaves) {
            told.store(steps.left(false, exec.compute_bytes(0)), Ordering::Relaxed);
        }
        // Anywhere else the load kept room for the step buffers still to come: a tower copied
        // whole (`--mmproj-mode swap`) does not take it, its scratch and one matrix have
        // their own reserve.
        if let Some(told) = (vision.as_ref()).filter(|_| !vision_lean)
            && let Some(told) = told.whole_leaves()
        {
            told.store(cfg.compute_headroom, Ordering::Relaxed);
        }
        let image_desk = (vision.as_ref())
            .filter(|_| tower_leaves.is_some() && (slot_lend > 0 || cache_steps.is_some()))
            .map(|v| v.open_desk(cache_steps.is_some()));
        let ring_ckpt_slots = exec.ring_save_slots();
        // #1216: a lend caps the long prompt's micro-chunks to what each stage's GPU has left
        // free. GLM-5.3-Flash over a layer split only (not its parallel decode). Its step
        // buffer grows with the past (the indexer's scores): measured once more at none.
        let long_micro = cfg.long_prompts.micro;
        let long_step = if crate::model::glm5next::params(exec.hp()).is_some()
            && exec.model().glm_par.is_none()
            && measured_long.len() == layout.stages.len()
            && long_micro > 0
        {
            match exec.measure_prompt_step(long_micro, 0) {
                Ok(first) if first.len() == measured_long.len() => {
                    (layout.stages.iter().zip(first).zip(&measured_long))
                        .map(|(((d, _), b0), &b)| LongStep {
                            device: *d,
                            first: b0.min(b),
                            last: b,
                        })
                        .collect()
                }
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let long_past = cfg.ctx_size.saturating_sub(long_micro).max(1);
        // Prompts pipelined over several GPUs that hold every expert (#1467).
        let resident = pipeline_prompt > 0
            && layout.node.is_none()
            && ring.is_none()
            && layout.stages.iter().all(|(d, _)| d.is_some())
            && exec.model().experts().is_none();
        let mut pipe_auto = 0;
        if resident {
            let free: Vec<usize> = (layout.stages.iter())
                .map(|(d, _)| {
                    d.map_or(0, |d| {
                        let kept = reserve_on(d.kind(), cfg.keep_vram_free);
                        d.memory().0.saturating_sub(kept)
                    })
                })
                .collect();
            let (ctx, graphs) = (cfg.ctx_size, exec.prompt_graphs());
            let mut measure = |tokens: usize| {
                let tokens = tokens.min(ctx).max(1);
                (exec.measure_prompt_step(tokens, ctx.saturating_sub(tokens)))
                    .map_err(|e| tracing::warn!(error = %e, tokens, "prompt step not measured"))
                    .ok()
            };
            // `--pipeline-auto`: the largest micro-chunk the memory left on each GPU holds.
            let mut floor = None;
            if cfg.pipeline_auto {
                if let Some((tokens, bytes)) = pipe_auto::cap(&free, graphs, &mut measure) {
                    pipe_auto = tokens;
                    floor = Some(bytes);
                }
                tracing::info!(
                    max_micro = pipe_auto,
                    step = pipe_auto::STEP,
                    "--pipeline-auto: micro-chunks sized by the prompt (0: no room, the default's)"
                );
            }
            // Every kept prompt graph's buffer as big as the largest micro-chunk's, so that none
            // is freed and allocated again while a GPU runs.
            let floor =
                floor.or_else(|| measure(micro).filter(|b| pipe_auto::fits(b, &free, graphs)));
            if let Some(bytes) = floor {
                tracing::debug!(?bytes, graphs, "prompt graphs' buffers: the least size");
                exec.set_prompt_floor(bytes);
            }
        } else if cfg.pipeline_auto {
            tracing::info!(
                "--pipeline-auto: off (it needs several GPUs of this machine that hold every \
                 expert, and no sliding-window rings)"
            );
        }
        // The bounded host tier (one GPU): the pass step measured at load, which caps a
        // lend's passes to the VRAM it left free.
        let tier_step = match (&measured_long[..], &layout.stages[..]) {
            (&[bytes], [(device, _)]) if exec.model().host_tier().is_some() => {
                let tokens = ssd_tier::HOST_TIER_PASS.min(cfg.ctx_size / 2);
                Some(ssd_tier::TierStep {
                    device: *device,
                    bytes,
                    tokens,
                    past: cfg.ctx_size.saturating_sub(tokens),
                    lent: None,
                })
            }
            _ => None,
        };
        exec.set_tier_passes(tier_step.is_some());
        // The grid's fold (#1183) only where every MoE router's prompt-step logits come from
        // Legion's kernel (`--legion-router`) or from cuBLAS per grid cell (#1375): one cuBLAS
        // matmul over a whole step depends on the step's size. Over machines, the other ranks'
        // routers too (their hellos said).
        let router_miss = (cfg.prompt_grid > 0)
            .then(|| grid::router_miss(exec.model().grid_router_miss(), &peer_router_miss))
            .flatten();
        // The fold's floor: `--prompt-fold-min`, else the model's exact floor on one machine
        // (#1375: the largest token count where its prompt kernels switch path), else
        // FOLD_MIN_TOKENS. Ranks over machines keep FOLD_MIN_TOKENS (their own paths unknown here).
        let fold_floor = cfg.prompt_fold_min.unwrap_or_else(|| {
            peer_router_miss
                .is_empty()
                .then(|| exec.model().exact_fold_min())
                .flatten()
                .unwrap_or(grid::FOLD_MIN_TOKENS)
        });
        let prompt_grid_fold =
            grid::fold_min_with(cfg.prompt_grid > 0 && router_miss.is_none(), fold_floor);
        if prompt_grid_fold > 0 {
            tracing::info!(
                grid = cfg.prompt_grid,
                fold = prompt_grid_fold,
                "prompt steps: a prompt's last part of `fold` tokens or more past the grid's \
                 cells runs in their step (every main-pass MoE router gives a token the same bits in \
                 any step)"
            );
        } else if let Some(why) = router_miss.filter(|_| crate::model::core::legion_router_on()) {
            tracing::info!(
                grid = cfg.prompt_grid,
                "prompt steps: a prompt's last part past the grid's cells runs alone: {why}"
            );
        }
        // The conversation cold tier (`--conv-disk`): whole prompt blocks and
        // block-aligned saved states land on NVMe behind the engine, and revive a
        // conversation after a restart without recomputing it. It needs the radix
        // tree's block identity and host tiers the writer can address; slots, rings,
        // or a tensor-parallel tier keep it off.
        let conv = match cfg.conv_disk.clone() {
            None => None,
            Some(_) if slot_blocks > 0 || ring.is_some() => {
                tracing::warn!("conv tier: needs the radix block cache, no slots or rings: off");
                None
            }
            Some(_) if !exec.conv_tiers_addressable() => {
                tracing::warn!(
                    "conv tier: --conv-disk does not work with tensor parallelism yet: off"
                );
                None
            }
            // A rank above 0 keeps its own stage pools on its own machine: the dumps this
            // engine writes cover only the leader's stages, and `conv_hydrate_blocks` places
            // them there. A revived prefix would then be whole on the leader and stale on the
            // remote stage, whose layers read blocks no one wrote - wrong output with nothing
            // logged. Until the tier carries a rank's own blocks, the split runs without it.
            Some(_) if exec.has_remote() => {
                tracing::warn!(
                    "conv tier: a model split across nodes restores only the leader's stages: off"
                );
                None
            }
            Some(disk) => {
                let sig = conv_tier::Signature {
                    model: cfg
                        .model_name
                        .clone()
                        .unwrap_or_else(|| cfg.model_path.display().to_string()),
                    pack: conv_tier::pack_fingerprint(&cfg.model_path),
                    // Packed pool keys are dumped from `pkey - 1` rows into the block
                    // (`KvPool::pkey_shift`); blobs of the older layout, from the block's
                    // first row, carry another digest and stay foreign. So do blocks of the
                    // one-step plan a lone lent prompt ran before its cut (`conv_tier::plan_tag`).
                    digest: {
                        let cells = exec
                            .kv_cell_tensor_bytes()
                            .iter()
                            .map(|b| b.to_string())
                            .collect::<Vec<_>>()
                            .join("-");
                        let cells = match exec.kv_pkey_rows() {
                            0 => cells,
                            k => format!("{cells}-pk{k}"),
                        };
                        let plan =
                            conv_tier::plan_tag(cfg.long_prompts.min_tokens, cfg.prefill_even);
                        // `--deterministic`: its own blocks, under its own step settings.
                        let det = conv_tier::det_tag(
                            cfg.residency.deterministic,
                            &format!(
                                "{} {} {} {} {} {} {} {} {:?}{}",
                                cfg.max_batch_tokens.max(1),
                                cfg.prefill_chunk.max(1),
                                cfg.prompt_grid,
                                prompt_grid_fold,
                                cfg.prompt_first_cell,
                                cfg.prompt_shared_cell,
                                micro,
                                pipeline_prompt,
                                long_prompts,
                                // Nothing without the flag: the blocks kept before stay valid.
                                match pipe_auto {
                                    0 => String::new(),
                                    n => format!(" auto {n}"),
                                },
                            ),
                        );
                        format!("{cells}{plan}{det}")
                    },
                    quant: format!("{:?}", exec.kv_types()),
                    block_bytes: exec.kv_block_bytes() as u64,
                    block_tokens: KV_BLOCK as u32,
                };
                let (blocks, foreign, st) = conv_tier::scan(&disk, Some(&sig));
                let restore = disk.restore;
                let foreign_count = foreign.count();
                let tier = conv_tier::ConvTier::start(disk, blocks, foreign, sig);
                // Said only once the directory is ours: `take_writer` warns and runs the boot
                // without the cold tier when a second engine is still writing it.
                if tier.is_some() {
                    let disk_desc = tier
                        .as_ref()
                        .and_then(|t| t.disk_desc())
                        .unwrap_or_else(|| "no block device".into());
                    tracing::info!(
                        "conv tier: live {} blocks {} states {:.1} GiB ({} missing, {} foreign entries {:.1} GiB held to the cap, {} stranded, {} v3 migrated), restore {}, disk {}",
                        st.blocks,
                        st.states,
                        st.bytes as f64 / (1u64 << 30) as f64,
                        st.missing,
                        foreign_count,
                        st.foreign_bytes as f64 / (1u64 << 30) as f64,
                        st.stranded,
                        st.migrated,
                        if restore { "on" } else { "off" },
                        disk_desc,
                    );
                }
                tier
            }
        };
        let conv_handle = conv.clone();
        let conv_tmpl = if conv.is_some() {
            exec.conv_block_template()
        } else {
            Vec::new()
        };
        // `--auto-recover-memory` (#1397): on one stage without pipelined groups a prompt step
        // whose buffer does not fit fails before it runs, and runs again in smaller steps; so
        // such steps no longer spill into host memory past the smallest one.
        let auto_recover = cfg.auto_recover_memory.map(|idle| {
            let smaller_steps = exec.n_stages() == 1 && pipeline_groups <= 1;
            if smaller_steps {
                exec.set_spill_max_tokens(auto_recover::MIN_STEP);
            }
            tracing::info!(
                idle_s = idle.as_secs_f64(),
                smaller_steps,
                "--auto-recover-memory: the steps' compute buffers go back to the GPU after \
                 this long idle"
            );
            auto_recover::AutoRecover::new(idle, smaller_steps)
        });
        // The first-cell cap is for n-gram rows read from the SSD; with the rows resident a
        // prompt's first chunk takes a whole step, on the same grid cuts (#1375). Shared steps
        // keep their one-cell limit (`prompt_shared_cell`).
        let first_cell =
            grid::first_cell_kept(cfg.prompt_first_cell, exec.model().ple_rows_resident());
        if first_cell != cfg.prompt_first_cell {
            tracing::info!(
                first_cell = cfg.prompt_first_cell,
                "prompt steps: the n-gram rows are resident, a prompt's first chunk takes a \
                 whole step (the same cuts on the grid, the same output; shared steps stay \
                 one cell)"
            );
            cfg.prompt_first_cell = first_cell;
        }
        // Whether `--prefix-cache-interval` leaves the prompt steps whole (#649).
        let keeps_states = saved_slots > 0 && ring.is_none() && slot_blocks == 0;
        if keeps_states && hp.has_slot_state() {
            let l = &long_prompts;
            let lends = mode == ExpertMode::Cache && l.min_tokens < cfg.ctx_size;
            let step = if lends {
                l.lent_budget(l.alone_tokens.max(l.batch_tokens))
            } else if exec.paged() {
                pipeline_prompt.max(cfg.max_batch_tokens)
            } else {
                pipeline_prompt.max(cfg.max_batch_tokens.min(cfg.prefill_chunk))
            };
            let note = captures::IntervalNote {
                interval: cfg.prefix_cache_interval.next_multiple_of(KV_BLOCK),
                step: step.min(cfg.ctx_size),
                capture_cut: cfg.prefix_capture_cut,
                graph: exec.can_capture_states(),
                between: exec.stages_copy_states() && (micro > 0 || (lends && l.micro > 0)),
                host_only: saved_host && hp.arch.state_captures(),
                parallel: cfg.tp > 1 || exec.spans_ranks(),
            };
            match note.line() {
                Some((true, line)) => tracing::warn!("{line}"),
                Some((false, line)) => tracing::info!("{line}"),
                None => {}
            }
        }
        let exec_backed = exec.kv_backed_blocks();
        exec.log_addresses("loaded");
        let worker = Worker {
            exec,
            tokenizer: tokenizer.clone(),
            chat_format: chat_format
                .clone()
                .with_reasoning_stop(cfg.stop_on_reasoning_close),
            stop_tokens,
            masks: MaskPool::new(cfg.grammar_threads),
            pool: if slot_blocks > 0 {
                let mut pool =
                    BlockPool::slotted(max_seqs as u32, slot_blocks as u32, KV_BLOCK as u32);
                if let Some(held) = slot_host_budget {
                    pool.set_slotted_cap(lazy_slot_cap(held, max_seqs) as u32);
                }
                pool
            } else {
                // The lent tail's blocks come last (`--kv-vmm-keep`), before a host tier's.
                let fast = (kv_lend.as_ref().filter(|l| !l.tiered))
                    .map_or(hbm_blocks, |l| l.keep.min(hbm_blocks));
                let mut pool = BlockPool::with_fast(n_blocks as u32, KV_BLOCK as u32, fast as u32);
                // None of them is handed out before it has memory (#37).
                if let Some(l) = &kv_lend {
                    hand_out_mapped(&mut pool, l);
                }
                if tier_grows.is_some() {
                    pool.set_slow_limit(exec_backed as u32);
                }
                pool
            },
            kv_lend,
            refit,
            refit_go: refit_go.clone(),
            // A prefix hit would need the sliding-window layers' ring at the cut point, or
            // a sequence's slot to hold another's blocks: off.
            radix: (saved_slots > 0 && ring.is_none() && slot_blocks == 0)
                .then(|| RadixCache::new(KV_BLOCK as u32)),
            free_rings: ring.map_or_else(Vec::new, |r| (0..r.sets).rev().collect()),
            free_kv_slots: if slot_blocks > 0 {
                (0..max_seqs as u32).rev().collect()
            } else {
                Vec::new()
            },
            // Backed as they fill where the host cannot hold them all, or where they share
            // VRAM (#1159).
            slot_backing: (slot_host_budget.is_some() || slot_lend > 0).then(|| {
                slot_backing::SlotBacking::new(
                    max_seqs,
                    slot_blocks,
                    hbm_blocks / max_seqs.max(1),
                    slot_host_budget.unwrap_or(usize::MAX),
                    slot_lend,
                )
            }),
            warm: Vec::new(),
            warm_on,
            warm_stamp: 0,
            ring_window: window,
            ring_ckpts: if cfg.ring_checkpoints == Some(0) {
                RingCheckpoints::single(ring_ckpt_slots)
            } else {
                RingCheckpoints::new(ring_ckpt_slots)
            },
            ring_ckpt_every: cfg.ring_checkpoint_every,
            ring_ckpt_span: cfg.ring_checkpoint_span,
            ring_ckpts_log: cfg.ring_checkpoint_log,
            call_undeclared: cfg.undeclared_tool_calls,
            saved: SavedStates::with_steps(cfg.prefix_cache_states, step_slots, message_slots)
                .dropping(cfg.prefix_cache_drop),
            conv,
            conv_tmpl,
            conv_saves: Vec::new(),
            prefix_interval: cfg.prefix_cache_interval,
            hydrate_budget: cfg.conv_hydrate_budget,
            hydrate_tasks: cfg.conv_hydrate_tasks,
            hydrate_fan: cfg.conv_hydrate_fan,
            conv_det: cfg.residency.deterministic,
            conv_alone: false,
            parked: std::collections::HashMap::new(),
            dropped: Vec::new(),
            gather: cfg.deterministic_gather,
            admit_gather: cfg.admit_gather,
            capture_cut: cfg.prefix_capture_cut,
            state_digests: cfg.prefix_state_digests,
            end_saves: saved_slots > 0 && ring.is_none() && slot_blocks == 0 && hp.has_slot_state(),
            max_seqs,
            prefill_slots,
            scheduling: cfg.scheduling,
            kv_admission,
            kv_keep: 0,
            slo,
            max_batch_tokens: cfg.max_batch_tokens.max(1),
            prefill_chunk: cfg.prefill_chunk.max(1),
            prefill_even: cfg.prefill_even,
            prompt_grid: cfg.prompt_grid,
            prompt_grid_fold,
            prompt_first_cell: cfg.prompt_first_cell,
            prompt_shared_cell: cfg.prompt_shared_cell,
            ring_step,
            image_step,
            step_room,
            cache_steps,
            cache_tower: vision.clone().filter(|_| cache_steps.is_some()),
            before_image: None,
            drop_failed: None,
            step_gpus: layout.tp_devices.clone(),
            tower_leaves,
            image_desk,
            image_chunks: owed_chunks,
            owed_at_load: owed_chunks > 0,
            short_said: None,
            image_slots: false,
            image_first: false,
            image_alone: false,
            lend_waits: false,
            image_retry: None,
            settle_retry: None,
            max_ctx: cfg.ctx_size,
            reserved: 0,
            stats: stats.clone(),
            board: board.clone(),
            board_sig: [usize::MAX; 5],
            board_at: Instant::now(),
            // A block drafter's new sequences start from its recent chains (#1373,
            // `--spec-draft-shared-prior`).
            seq_prior: (block && depth.is_some() && cfg.spec.draft_shared_prior == Some(true))
                .then(Default::default),
            trees: (cfg.spec.draft_tree > 1).then(|| {
                crate::spec::tree::TreePolicy::new(cfg.spec.draft_tree).within(cfg.spec.max_rows)
            }),
            repeat: (cfg.spec.draft_repeat > 0).then(|| {
                crate::spec::repeat::Repeat::new(draft_repeat::most_rows(&cfg.spec), cfg.spec.fixed)
            }),
            depth,
            mtp_k: spec_k.min(cfg.spec.k),
            drafting,
            spec_k,
            spec_config: cfg.spec.clone(),
            draft_deferred: Vec::new(),
            waiting_now: 0,
            next_id: 0,
            long: long_prompts,
            micro,
            pipeline_prompt,
            pipe_auto,
            arrived: arrived.clone(),
            coming: coming.clone(),
            steady_steps: cfg.residency.deterministic,
            pipeline_groups,
            pipeline_min_group: cfg.pipeline_min_group.max(1),
            split_probe: split_probe.clone(),
            lent: false,
            lent_short: false,
            short_gate,
            short_gated: false,
            short_restore: false,
            lean_due: false,
            can_lend: lend_again::CanLend::new(cfg.long_prompts.min_tokens > 0),
            long_step,
            long_past,
            long_cap: 0,
            long_reserve: 0,
            keep_vram_free: cfg.keep_vram_free,
            auto_recover,
            last_prompt_step: 0,
            big_steps: Default::default(),
            work_before: 0,
            kv_tier,
            kv_tail_used: Instant::now(),
            kv_host: tier_grows,
            kv_moves: (split_host.is_some() || cfg.kv_tier_dry.is_some()) && n_blocks > hbm_blocks,
            kv_top: hp.arch.sparse_top(),
            kv_others: (false, 0),
            kv_tail_parts,
            regrow: false,
            kv_closed: None,
            kv_closed_at: Instant::now(),
            kv_short: false,
            kv_use: kv_vmm::TierUse {
                file: kv_long_file,
                keep: (kv_vmm::KEEP_TIER / KV_BLOCK) as u32,
                ..Default::default()
            },
            tier_step,
            tier_cap: Default::default(),
            tier_fresh: false,
            warming: warming.clone(),
            warming_seen: false,
            warm_depths,
            verify_warming: verify_warming.clone(),
            clock: Default::default(),
            outbox: stream::Outbox::new(tokenizer.clone(), cfg.stream_thread_seqs),
            step_scores: None,
            #[cfg(test)]
            faults: Default::default(),
        };
        #[cfg(test)]
        let faults = worker.faults.clone();
        let died = dead_thread::Died::default();
        let live = worker.outbox.live();
        let (kv_blocks, spec_k) = (worker.pool_blocks(), worker.spec_k);
        let thread_died = died.clone();
        let worker = std::thread::Builder::new()
            .name("legion-qwen35".into())
            // The main thread's size (`crate::cli`): a step of 16 new prompts over a meta
            // device (`--tp 2`, Gemma 4 31B with MTP) overflowed the default 2 MiB (#1131).
            .stack_size(64 << 20)
            .spawn(move || {
                if !engine_cpus.is_empty() {
                    let _ = crate::hw::numa::pin_current_thread(&engine_cpus);
                    // Placed: the threads it starts leave its core (#250).
                    crate::hw::host_core::mark_host_thread();
                }
                worker.run(rx, &thread_died)
            })
            .map_err(|e| LoadError::Device(format!("cannot start the worker thread: {e}")))?;

        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Ok(Self {
            deterministic_waves: cfg.residency.deterministic && cfg.deterministic_gather.is_some(),
            info: ModelInfo {
                id,
                owned_by: "legion".into(),
                created,
                context_length: Some(cfg.ctx_size as u32),
                sampling,
                vision: vision.is_some(),
                max_seqs: Some(cfg.max_seqs.max(1) as u32),
                meta: Arc::new(model_meta),
            },
            tokenizer,
            vision,
            template,
            chat_format,
            effort_switch,
            saves_messages: message_slots > 0,
            // Not without prefix caching: it could tell of other clients' prompts what nothing
            // else does.
            recent: (cfg.prefix_cache_states > 0)
                .then(|| RecentPrompts::new(cfg.tokenizer_cache))
                .flatten(),
            grammars: Mutex::new(GrammarCache::default()),
            undeclared_tool_calls: cfg.undeclared_tool_calls,
            tool_grammar: cfg.tool_grammar,
            ctx_size: cfg.ctx_size,
            kv_blocks,
            spec_k,
            max_waiting: cfg.max_waiting,
            queued: Arc::new(AtomicUsize::new(0)),
            live,
            stats,
            board,
            submit: Some(submit),
            arrived,
            coming,
            worker: Some(worker),
            died,
            #[cfg(test)]
            faults,
            pair: cfg.tp_pair.as_ref().map(|p| Arc::downgrade(&p.sum)),
            load_report,
            pipeline_groups,
            split_probe,
            control_vector,
            conv_tier: conv_handle,
            _tier_plan: tier_plan,
            warming,
            verify_warming,
            verify_warmup,
            refits_cache,
            refit_go,
        })
    }

    /// What the tests break in the worker.
    #[cfg(test)]
    pub(crate) fn faults(&self) -> &nan_row::Faults {
        &self.faults
    }

    /// A pair's next step fails on rank 0.
    #[cfg(test)]
    pub(crate) fn fail_next_step(&self) {
        let sum = self
            .pair
            .as_ref()
            .and_then(|p| p.upgrade())
            .expect("a pair");
        sum.fail_step.store(true, Ordering::Release);
    }

    /// Rank `rank` of a pair fails its next KV block copy.
    #[cfg(test)]
    pub(crate) fn fail_next_copy(&self, rank: usize) {
        let sum = self
            .pair
            .as_ref()
            .and_then(|p| p.upgrade())
            .expect("a pair");
        sum.fail_copy[rank].store(true, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn recent_prompts(&self) -> Option<&RecentPrompts> {
        self.recent.as_deref()
    }

    /// The decoding groups the engine runs: [`LmConfig::pipeline_groups`], or the default that
    /// [`LmConfig::pipeline_groups_auto`] chose. Below 2: whole steps.
    pub fn pipeline_groups(&self) -> usize {
        self.pipeline_groups
    }

    /// `--pipeline-mtp-split` (#765): what the decoding groups' rounds measured so far and the
    /// layer split it suggests ([`pipe_split::Probe::hint`]); `None` when not measuring or
    /// before enough rounds.
    pub fn mtp_split_hint(&self) -> Option<pipe_split::SplitHint> {
        self.split_probe.as_ref()?.lock().ok()?.hint()
    }

    /// Where the load put the model's weights, caches and tables (`legion serve`'s report).
    pub fn load_report(&self) -> &report::LoadReport {
        &self.load_report
    }

    /// The request's prompt tokens (what `generate` runs and reports as `prompt_tokens`), for
    /// chats how the reply starts ([`ReplyStart`]), and its images, placed in the tokens but
    /// not yet encoded ([`vision`]); then [`Self::message_start`], and what to keep of the prompt
    /// once the request is queued ([`RecentPrompts`]).
    #[allow(clippy::type_complexity)]
    fn prompt(
        &self,
        req: &GenerateRequest,
    ) -> Result<
        (
            Vec<u32>,
            ReplyStart,
            Vec<vision::Pending>,
            usize,
            Option<Seen>,
        ),
        EngineError,
    > {
        if req.model != self.info.id {
            return Err(EngineError::ModelNotFound(req.model.clone()));
        }
        let (rendered, reasoning) = self.render(req)?;
        let text = &rendered.text;
        // An off the engine enforces answers like the template's own: without the blank line
        // its close ends in.
        let close_space =
            || (self.chat_format.think_marks()).is_some_and(|m| m.ends_in_space(&self.tokenizer));
        let start = ReplyStart {
            reasoning,
            trim_content: matches!(req.prompt, Prompt::Chat { .. })
                && (self.chat_format.trims_content(&rendered.without_spelled())
                    || (self.engine_off(req) && close_space())),
            may_think: self.chat_format.may_think(&rendered.without_spelled()),
        };
        let images: Vec<&super::ImageInput> = match &req.prompt {
            Prompt::Chat { messages, .. } => messages.iter().flat_map(|m| &m.images).collect(),
            Prompt::Text(_) => Vec::new(),
        };
        let hashes: Vec<u64> = images.iter().map(|i| vision::image_hash(i)).collect();
        let salt = self.steering(req).unwrap_or_default().words();
        let context = Context {
            salt: &salt,
            pictures: self.vision.as_ref().map(|v| (v.pad(), &hashes[..])),
        };
        let (tokens, seen) = self.tokenizer.encode_prompt(
            text,
            matches!(req.prompt, Prompt::Chat { .. }),
            &rendered.plain,
            self.recent.as_ref(),
            context,
        );
        if images.is_empty() {
            let message = self.message_start(req, text, &tokens);
            return Ok((tokens, start, Vec::new(), message, seen));
        }
        let vision = self.vision.as_ref().ok_or_else(|| {
            EngineError::InvalidRequest("this model does not take images (no --mmproj)".into())
        })?;
        let (tokens, pending) = vision.expand(tokens, &images, &hashes)?;
        Ok((tokens, start, pending, 0, seen))
    }

    /// The prompt text, and for chats whether generation starts inside reasoning.
    fn render(&self, req: &GenerateRequest) -> Result<(Rendered, Option<bool>), EngineError> {
        let (system, tools) = match &req.prompt {
            Prompt::Text(text) => {
                let (text, plain) = (text.clone(), Vec::new());
                return Ok((Rendered { text, plain }, None));
            }
            Prompt::Chat { system, tools, .. } => (system.as_deref(), tools),
        };
        let (template, messages, kwargs) = self.template_args(req)?;
        let tools = super::listed_tools(tools, &req.template_kwargs);
        let rendered = template
            .render_chat(system, &messages, &tools, true, &kwargs)
            .map_err(|e| EngineError::InvalidRequest(e.to_string()))?;
        let reasoning = (self.chat_format).prompt_reasoning(&rendered.without_spelled());
        Ok((
            rendered,
            reasoning.filter(|_| req.response_format.is_none()),
        ))
    }

    /// How many of `tokens`, a chat's prompt rendered as `text`, come before its latest user
    /// message's text: where the state is saved for that message edited (#1434). 0 where
    /// nothing is saved there: no slot for it, a prompt too short, or no such message.
    fn message_start(&self, req: &GenerateRequest, text: &str, tokens: &[u32]) -> usize {
        let Prompt::Chat { system, tools, .. } = &req.prompt else {
            return 0;
        };
        if !self.saves_messages || tokens.len() <= super::saved_states::STEP_SAVE_MIN {
            return 0;
        }
        let tools = super::listed_tools(tools, &req.template_kwargs);
        self.template_args(req)
            .ok()
            .and_then(|(template, messages, kwargs)| {
                template.message_start(text, system.as_deref(), &messages, &tools, &kwargs)
            })
            .map_or(0, |at| self.tokenizer.tokens_within(tokens, text, at))
    }

    /// The chat template, and the messages and variables it renders `req` with.
    #[allow(clippy::type_complexity)]
    fn template_args(
        &self,
        req: &GenerateRequest,
    ) -> Result<
        (
            &ChatTemplate,
            Vec<super::Message>,
            serde_json::Map<String, Value>,
        ),
        EngineError,
    > {
        let template = self
            .template
            .as_ref()
            .ok_or_else(|| EngineError::InvalidRequest("this model has no chat template".into()))?;
        let (system, messages) = match &req.prompt {
            Prompt::Chat {
                system, messages, ..
            } => (system, &messages[..]),
            Prompt::Text(_) => (&None, &[][..]),
        };
        // The client's chat_template_kwargs, with `thinking` (already resolved from
        // them and reasoning_effort) as the template's `enable_thinking`.
        let mut kwargs = req.template_kwargs.clone();
        if let Some(on) = req.response_format.as_ref().map(|_| false).or(req.thinking) {
            kwargs.insert("enable_thinking".into(), Value::Bool(on));
        }
        // The effort as the template's own `reasoning_effort`, if it reads one (#1421);
        // the client's kwargs win, and an effort the template raises on is a 400.
        let effort = kwargs.remove(super::EFFORT_KWARG);
        kwargs.remove(super::BUDGET_KWARG);
        let off = kwargs.remove(super::OFF_KWARG) == Some(Value::Bool(true));
        kwargs.remove(super::CONTROL_VECTOR_KWARG);
        kwargs.remove(super::TOOL_CHOICE_KWARG);
        kwargs.remove(super::LOADED_TOOLS_KWARG);
        think_budget::effort_kwargs(&mut kwargs, effort, off, &self.effort_switch)
            .map_err(EngineError::InvalidRequest)?;
        let messages = super::later_system_turns(messages, system.is_some());
        Ok((template, messages, kwargs))
    }

    /// The request's control vector setting.
    fn steering(&self, req: &GenerateRequest) -> Result<steering::Steering, String> {
        steering::resolve(
            self.control_vector.as_ref(),
            req.template_kwargs.get(super::CONTROL_VECTOR_KWARG),
        )
    }

    /// Whether the request says no thinking and the template has no off, so the engine ends
    /// the reasoning (#1454). Never under a response format, which has none.
    fn engine_off(&self, req: &GenerateRequest) -> bool {
        req.template_kwargs.get(super::OFF_KWARG) == Some(&Value::Bool(true))
            && req.response_format.is_none()
            && !self.effort_switch.turns_off()
    }

    /// The request's thinking budget ([`think_budget`]): 0 for an off the template does not have
    /// ([`Self::engine_off`]), else the one it sent, else for a template
    /// without a reasoning switch of its own the one its `reasoning_effort` stands for.
    /// `None` without one, for a response format (its grammar decides every token) or a
    /// format without reasoning markers.
    fn thinking_budget(&self, req: &GenerateRequest) -> Result<Option<u32>, EngineError> {
        if req.response_format.is_some() || self.chat_format.think_marks().is_none() {
            return Ok(None);
        }
        if self.engine_off(req) {
            return Ok(Some(0));
        }
        if let Some(v) = req.template_kwargs.get(super::BUDGET_KWARG) {
            return match v.as_u64() {
                Some(n) => Ok(Some(u32::try_from(n).unwrap_or(u32::MAX))),
                None => Err(EngineError::InvalidRequest(
                    "the thinking budget must be a number of tokens".into(),
                )),
            };
        }
        Ok(match self.effort_switch {
            think_budget::Switch::None => req
                .template_kwargs
                .get(super::EFFORT_KWARG)
                .and_then(Value::as_str)
                .and_then(think_budget::effort_budget),
            _ => None,
        })
    }

    /// No request waits and no sequence runs: an image encode starting now has the GPU to
    /// itself (#1195, [`crate::vision::share`]). The queue is read first: a request moves from
    /// it to the live sequences, counted there before it leaves the queue.
    fn idle(&self) -> bool {
        self.queued.load(Ordering::Acquire) == 0 && self.live.load(Ordering::Acquire) == 0
    }

    /// `generate`'s first half: the request checked, its grammars compiled and its prompt
    /// tokenized, for [`Self::submit_prepared`] on this engine or on a replica of it
    /// (`--tp-replicas`: every replica loads the same model, so tokenizes alike).
    pub fn prepare(&self, req: GenerateRequest) -> Result<Prepared, EngineError> {
        let arriving = self.coming.enter();
        let mut p = self.prepare_for_any(req)?;
        p.arriving = Some(arriving);
        Ok(p)
    }

    /// [`Self::prepare`] for whichever replica takes the request: it counts as arrived where it
    /// is submitted, as it is, and not on the engine that only tokenizes it.
    fn prepare_for_any(&self, mut req: GenerateRequest) -> Result<Prepared, EngineError> {
        let grammar = req
            .response_format
            .as_ref()
            .map(|f| self.compile_format(f))
            .transpose()
            .map_err(|e| EngineError::InvalidRequest(e.to_string()))?;
        if grammar.is_some() {
            req.thinking = Some(false);
        }
        let budget = self.thinking_budget(&req)?;
        let steering = self.steering(&req).map_err(EngineError::InvalidRequest)?;
        let (prompt, start, images, message, seen) = self.prompt(&req)?;
        if prompt.is_empty() {
            return Err(EngineError::InvalidRequest("the prompt is empty".into()));
        }
        // Room for at least one generated token.
        if prompt.len() >= self.ctx_size {
            return Err(EngineError::ContextOverflow {
                prompt: prompt.len() as u32,
                context: self.ctx_size as u32,
            });
        }
        let open_ended = req.max_tokens == super::REST_OF_CONTEXT;
        let max_tokens = if open_ended {
            let left = kv_fit::rest(prompt.len(), self.ctx_size, self.spec_k, self.kv_blocks);
            if req.min_tokens > left {
                return Err(EngineError::MinTokens {
                    min: req.min_tokens,
                    left,
                });
            }
            left
        } else {
            req.max_tokens
        };
        // Nor one whose prompt and `max_tokens` need more KV cache than the pool holds: the
        // worker's admission would refuse it after it queued (#125).
        kv_fit::check(
            prompt.len(),
            max_tokens,
            self.ctx_size,
            self.spec_k,
            self.kv_blocks,
        )?;
        // The images through the vision tower, once the request is known to fit.
        let (media, key) = match &self.vision {
            Some(v) if !images.is_empty() => {
                let (media, key) = v.encode(&prompt, images, || self.idle())?;
                (Some(media), Some(key))
            }
            _ => (None, None),
        };
        let key = steering.key(&prompt, key);
        let wave_key = self
            .deterministic_waves
            .then(|| Box::new(waves::RequestKey::new(&req, start, budget)));
        // `tool_choice: "none"`: no `--tool-grammar` (strict tools stay as they were).
        let choice = super::ToolChoice::of(&req.template_kwargs);
        let all_tools = self.tool_grammar && choice != Some(super::ToolChoice::None);
        let tools = match req.prompt {
            Prompt::Chat { tools, .. } => tools,
            Prompt::Text(_) => Vec::new(),
        };
        // A response format already decides every token.
        let (tool_grammar, first_call) = match choice.filter(super::ToolChoice::forces) {
            _ if grammar.is_some() => (None, None),
            Some(choice) => {
                let (calls, first) = self
                    .compile_required(&tools, &choice, start.may_think)
                    .map_err(EngineError::InvalidRequest)?;
                (Some(calls), Some(first))
            }
            None => (self.compile_strict_tools(&tools, all_tools), None),
        };
        Ok(Prepared {
            arriving: None,
            wave_key,
            grammar,
            tool_grammar,
            first_call,
            prompt,
            seen,
            message,
            media,
            key,
            steering,
            sampling: req.sampling,
            max_tokens,
            open_ended,
            stop: req.stop,
            ignore_eos: req.ignore_eos,
            min_tokens: req.min_tokens,
            start,
            budget,
            tools,
            cancel: req.cancel,
            sched: req.scheduling,
        })
    }

    /// `generate`'s second half: queues a [`Prepared`] request. A full waiting queue hands it
    /// back (`Refused::Full`), so a replica router can offer it to another replica.
    pub fn submit_prepared(
        &self,
        p: Prepared,
    ) -> Result<TokenStream, super::replicas::Refused<Prepared>> {
        use super::replicas::Refused;
        if self
            .queued
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < self.max_waiting).then_some(n + 1)
            })
            .is_err()
        {
            return Err(Refused::Full(Box::new(p)));
        }
        let queued = QueueSlot(self.queued.clone());
        // Counted until the job is in the queue: dropped earlier, a burst could close without it.
        let arriving = p.arriving.unwrap_or_else(|| self.coming.enter());
        let (out, rx) = mpsc::unbounded_channel();
        self.submit
            .as_ref()
            .ok_or_else(|| {
                Refused::Failed(EngineError::Internal("the engine is shutting down".into()))
            })?
            .send(Job {
                wave_key: p.wave_key,
                grammar: p.grammar,
                tool_grammar: p.tool_grammar,
                first_call: p.first_call,
                prompt: p.prompt,
                message: p.message,
                media: p.media,
                key: p.key,
                steering: p.steering,
                sampling: p.sampling,
                max_tokens: p.max_tokens,
                open_ended: p.open_ended,
                stop: p.stop,
                ignore_eos: p.ignore_eos,
                min_tokens: p.min_tokens,
                start: p.start,
                budget: p.budget,
                tools: p.tools,
                out,
                cancel: p.cancel,
                sched: p.sched,
                queued_at: Instant::now(),
                request: crate::dashboard::hub::current_request(),
                _queued: queued,
                hydrate: None,
                hydrate_ms: 0.0,
                hydrating_since: None,
            })
            .map_err(|_| {
                Refused::Failed(EngineError::Internal("the model worker stopped".into()))
            })?;
        drop(arriving);
        self.arrived.sent();
        if let Some(seen) = p.seen {
            seen.keep();
        }
        Ok(Box::pin(dead_thread::Reply::new(rx, self.died.clone())))
    }
}

/// A request [`LmEngine::prepare`] checked and tokenized, not yet queued.
pub struct Prepared {
    /// Dropped once it is queued ([`waves::gather_burst`]); `None` until then for a request any
    /// replica may take.
    arriving: Option<waves::Arriving>,
    wave_key: Option<Box<waves::RequestKey>>,
    grammar: Option<crate::grammar::Grammar>,
    tool_grammar: Option<crate::grammar::Grammar>,
    first_call: Option<FirstCall>,
    prompt: Vec<u32>,
    /// What the tokenizer keeps of the prompt once the request is queued.
    seen: Option<Seen>,
    /// [`Job::message`].
    message: usize,
    media: Option<Arc<Media>>,
    key: Option<Vec<u32>>,
    steering: steering::Steering,
    sampling: SamplingParams,
    max_tokens: u32,
    /// The request set no limit: `max_tokens` is the rest of the context, and its KV blocks grow
    /// with the reply ([`preempt`]).
    open_ended: bool,
    stop: Vec<String>,
    ignore_eos: bool,
    min_tokens: u32,
    start: ReplyStart,
    budget: Option<u32>,
    tools: Vec<super::Tool>,
    cancel: CancellationToken,
    sched: Scheduling,
}

/// How a request's reply starts, from its rendered prompt.
#[derive(Debug, Clone, Copy, Default)]
struct ReplyStart {
    /// Split reasoning, and whether the prompt already opened it.
    reasoning: Option<bool>,
    /// The content's leading whitespace is trimmed ([`ChatFormat::trims_content`]).
    trim_content: bool,
    /// The model may open its reasoning itself ([`ChatFormat::may_think`]).
    may_think: bool,
}

impl super::replicas::Replica for LmEngine {
    type Prepared = Prepared;

    fn prepare(&self, req: GenerateRequest) -> Result<Prepared, EngineError> {
        self.prepare_for_any(req)
    }

    fn prompt(p: &Prepared) -> &[u32] {
        &p.prompt
    }

    fn submit(&self, p: Prepared) -> Result<TokenStream, super::replicas::Refused<Prepared>> {
        self.submit_prepared(p)
    }
}

impl Engine for LmEngine {
    fn models(&self) -> Vec<ModelInfo> {
        vec![self.info.clone()]
    }

    fn conv_stats(&self) -> Option<conv_tier::ConvTierSnap> {
        self.conv_tier.as_ref().map(|t| t.stats_snapshot())
    }

    fn stopped(&self) -> Option<String> {
        if let Some(why) = self.died.get() {
            return Some(why.clone());
        }
        match self.pair.as_ref()?.upgrade() {
            Some(sum) => sum.error(),
            None => Some("rank 0's thread ended".into()),
        }
    }

    fn stop_by(&self, by: Instant) {
        if let Some(t) = &self.conv_tier {
            t.stop_by(by);
        }
    }

    fn conv_disk_desc(&self) -> Option<String> {
        self.conv_tier.as_ref().and_then(|t| t.disk_desc())
    }

    fn check_response_format(
        &self,
        format: &super::ResponseFormat,
    ) -> Result<(), crate::grammar::GrammarError> {
        self.compile_format(format).map(|_| ())
    }

    fn generate(&self, req: GenerateRequest) -> Result<TokenStream, EngineError> {
        let p = self.prepare(req)?;
        self.submit_prepared(p).map_err(|e| match e {
            super::replicas::Refused::Full(_) => EngineError::Overloaded,
            super::replicas::Refused::Failed(e) => e,
        })
    }

    fn count_tokens(&self, req: &GenerateRequest) -> Result<u32, EngineError> {
        Ok(self.prompt(req)?.0.len() as u32)
    }

    fn stats(&self) -> EngineStats {
        let mut s = self.stats.lock().map(|s| *s).unwrap_or_default();
        // The cold tier's row rides along: the dashboard reads it from here, `/health` through
        // [`Engine::conv_stats`] - the same numbers, taken at the same moment.
        s.conv_tier = self.conv_stats();
        s
    }

    fn slot_groups(&self) -> Vec<Vec<super::slot_board::SlotView>> {
        vec![self.board.read(Instant::now())]
    }

    fn set_warming(&self, on: bool) {
        self.warming.store(on, Ordering::Release);
    }

    fn verify_warmup(&self) -> Option<super::VerifyWarmup> {
        self.verify_warmup.clone()
    }

    fn set_verify_warmup(&self, on: bool) {
        self.verify_warming.store(on, Ordering::Release);
    }

    fn refits_cache(&self) -> bool {
        self.refits_cache
    }

    fn refit_after_warmup(&self) {
        self.refit_go.store(true, Ordering::Release);
    }
}

/// Owns everything that touches the device, and the scheduler's bookkeeping.
struct Worker {
    exec: Executor,
    tokenizer: Arc<Tokenizer>,
    stop_tokens: Vec<u32>,
    chat_format: ChatFormat,
    /// Finds constrained sequences' next masks during the forward pass.
    masks: Arc<MaskPool>,
    pool: BlockPool,
    /// Prompt prefixes whose KV blocks are kept for reuse (`None`: prefix caching off).
    radix: Option<RadixCache>,
    saved: SavedStates,
    /// The conversation cold tier (`--conv-disk`): whole blocks and block-aligned saved
    /// states written behind the engine ([`conv_tier`]); `None`: off.
    conv: Option<conv_tier::ConvTier>,
    /// [`Executor::conv_block_template`], taken once at load: where a block id's bytes
    /// live in every pool, block by block.
    conv_tmpl: Vec<crate::model::core::ConvBlockBase>,
    /// Saved-state stores whose copies the step has still to make; flushed after
    /// [`Executor::copy_states`].
    conv_saves: Vec<ConvSave>,
    /// [`LmConfig::prefix_cache_interval`].
    prefix_interval: usize,
    /// [`LmConfig::conv_hydrate_budget`] / [`LmConfig::conv_hydrate_tasks`].
    hydrate_budget: usize,
    hydrate_tasks: usize,
    /// [`LmConfig::conv_hydrate_fan`].
    hydrate_fan: bool,
    /// The cold tier under `--deterministic`: chains salted with the prompt's length
    /// ([`conv_tier::det_salt`]), dumps only from lone prompt steps
    /// ([`conv_tier::det_step_fit`]), revives only for a request admitted alone.
    conv_det: bool,
    /// Under [`Self::conv_det`]: the request being admitted is the only one (nothing decoding,
    /// prefilling or waiting beside it), so it runs its prompt alone, as its cold run would.
    conv_alone: bool,
    /// Live hydrations: task address -> (handle for the step-head sweep, pool blocks
    /// uploaded and parked between steps). Entries die with their task: finalized,
    /// aborted, or swept after the job holding it vanished.
    parked: std::collections::HashMap<usize, (std::sync::Weak<conv_tier::HydrateTask>, Vec<u32>)>,
    /// Parked-task addresses whose job was dropped by this step's `retain`: the sweep at
    /// the next step's head returns their blocks and stops their producers.
    dropped: Vec<usize>,
    /// [`LmConfig::deterministic_gather`].
    gather: Option<std::time::Duration>,
    /// [`LmConfig::admit_gather`].
    admit_gather: Option<std::time::Duration>,
    /// [`LmConfig::prefix_capture_cut`].
    capture_cut: bool,
    /// [`LmConfig::prefix_state_digests`].
    state_digests: bool,
    /// Whether a finished sequence saves its state past its reply ([`Self::save_end`]): prefix
    /// caching on, through the radix tree, with recurrent state.
    end_saves: bool,
    max_seqs: usize,
    /// [`LmConfig::prefill_slots`].
    prefill_slots: usize,
    /// [`LmConfig::scheduling`].
    scheduling: SchedulingPolicy,
    /// [`LmConfig::kv_admission`], as it runs (see [`preempt::resolve`]).
    kv_admission: KvAdmission,
    /// `on-demand`: free blocks admission leaves for the decoding sequences' growth (one
    /// each, set by [`Self::make_room`]); 0 under `reserve`.
    kv_keep: usize,
    /// `--itl-target` / `--ttft-target`: the step budget's model and state ([`slo`]).
    slo: Option<slo::Slo>,
    max_batch_tokens: usize,
    prefill_chunk: usize,
    /// [`LmConfig::prefill_even`].
    prefill_even: bool,
    /// [`LmConfig::prompt_grid`].
    prompt_grid: usize,
    /// On [`Self::prompt_grid`]: a prompt's last part of at least this many tokens past the
    /// whole cells runs in their step ([`grid::fold_min`]; 0: never).
    prompt_grid_fold: usize,
    /// [`LmConfig::prompt_first_cell`].
    prompt_first_cell: usize,
    /// [`LmConfig::prompt_shared_cell`].
    prompt_shared_cell: usize,
    /// With rings: the most prompt tokens a sequence takes per step ([`LmConfig::ring_step`]).
    ring_step: usize,
    /// The most tokens one image whose tokens see each other takes ([`largest_image`]; 0
    /// without): a step holds such an image whole even past its room (the rings hold it).
    image_step: usize,
    /// The step buffers' room under tensor parallelism on this machine's GPUs, how many of
    /// them, and where a tower that takes what is free reads what to leave (#1488).
    step_room: Option<image_room::StepRoom>,
    /// The same for the steps beside an expert cache that kept nothing for images (#1489).
    cache_steps: Option<image_room::CacheSteps>,
    /// The tower then.
    cache_tower: Option<Arc<vision::Vision>>,
    /// The step buffers' bytes before the first image's step whose prompt still runs.
    before_image: Option<usize>,
    /// When dropping them after it last failed, until it works.
    drop_failed: Option<Instant>,
    step_gpus: Vec<crate::ggml::Device>,
    tower_leaves: Option<Arc<std::sync::atomic::AtomicUsize>>,
    /// Where images ask for the slots' shared VRAM, and the chunks of it they have now.
    image_desk: Option<Arc<image_room::Desk>>,
    /// The expert cache lent an image VRAM it has not back yet ([`Self::serve_images_cached`]).
    image_slots: bool,
    /// An image that came while the cache was lent has the VRAM of the long prompt's steps: they
    /// wait for it (#1527).
    image_first: bool,
    /// No step runs beside an image answered now: it may take the whole GPU.
    image_alone: bool,
    /// A prompt waits for an image to have the cache lent: the next image asks first, whatever
    /// is free, and that prompt goes ahead of it.
    lend_waits: bool,
    image_chunks: usize,
    /// Some of them are owed since the load ([`gpu_page_cache`], #1523): they leave free what
    /// the load would have.
    owed_at_load: bool,
    /// When a full GPU was last explained ([`Self::after_full_gpu`]).
    short_said: Option<Instant>,
    /// When they were last tried.
    image_retry: Option<Instant>,
    /// When a slot left in two places was last put right ([`Self::settle_slots`]).
    settle_retry: Option<Instant>,
    /// Max tokens per sequence.
    max_ctx: usize,
    /// Blocks promised to admitted sequences and not yet allocated: admission only counts free
    /// blocks beyond these, so a running sequence never runs out.
    reserved: usize,
    stats: Arc<Mutex<EngineStats>>,
    /// The dashboard's slots view ([`Self::publish_slots`]), what its sequences were at the
    /// last publish, and when.
    board: Arc<super::slot_board::SlotBoard>,
    board_sig: [usize; 5],
    board_at: Instant,
    drafting: Drafting,
    /// Max drafts per sequence and step (0: speculation off).
    spec_k: usize,
    spec_config: SpecConfig,
    /// DFlash prompt chunks' take-in-only rounds left for the next round that runs at once
    /// ([`draft_defer`], #1133), oldest first.
    draft_deferred: Vec<draft_defer::Round>,
    /// Requests waiting for a slot as the current step started: `--spec-gate-queued` counts
    /// them with the step's prompts and decoding sequences (#1377).
    waiting_now: usize,
    /// Rings of the sliding-window layers no sequence holds (with rings; empty without).
    free_rings: Vec<usize>,
    /// KV sequence slots no sequence holds (with slots; empty without).
    free_kv_slots: Vec<u32>,
    /// Slots whose host tier is backed as they fill (#1131): what each has backed.
    slot_backing: Option<slot_backing::SlotBacking>,
    /// Finished sequences whose cache is kept for prefix caching where the radix tree cannot
    /// serve (rings, slots); `warm_on`: whether finished sequences go there.
    warm: Vec<Warm>,
    warm_on: bool,
    /// The last [`Warm::stamp`].
    warm_stamp: u64,
    /// The sliding window the rings serve (with rings).
    ring_window: usize,
    /// Saved copies of the rings for the warm sequences ([`RingCheckpoints`]); none without
    /// rings or prefix caching; one per ring at its prompt's end with `--ring-checkpoints 0`
    /// ([`RingCheckpoints::single`]: no interval checkpoints, no guard in [`Self::warm_match`]).
    ring_ckpts: RingCheckpoints,
    /// `--ring-checkpoint-every` and `--ring-checkpoint-span`.
    ring_ckpt_every: usize,
    ring_ckpt_span: usize,
    /// `--ring-checkpoint-log`.
    ring_ckpts_log: bool,
    /// [`LmConfig::undeclared_tool_calls`].
    call_undeclared: bool,
    /// MTP drafting without `--spec-fixed`: the depth policy's measured costs
    /// ([`crate::spec::depth`]).
    depth: Option<crate::spec::depth::DepthModel>,
    /// A block drafter's (DFlash 2) chains of every sequence, the estimates a new sequence
    /// starts from (#1373): the fixed prior (a 0.7 acceptance per position) had 16 new users
    /// draft 7 deep for their first ~30 steps where the drafter's recent sequences settled at 4,
    /// each of those verify steps ~8% dearer for nothing.
    seq_prior: Option<crate::spec::adaptive::AdaptiveState>,
    /// `--spec-draft-tree`: what trees and lines are worth, and what their steps took.
    trees: Option<crate::spec::tree::TreePolicy>,
    /// `--spec-draft-repeat`: when repeated text is drafted behind a block.
    repeat: Option<crate::spec::repeat::Repeat>,
    /// The depth the drafts in flight were made for: verify steps take `1 +` this many rows per
    /// sequence (with `depth`; otherwise `1 + spec_k`).
    mtp_k: usize,
    /// The next sequence's [`SeqId`].
    next_id: SeqId,
    long: LongPrompts,
    /// Pipeline micro-chunk outside long prompts.
    micro: usize,
    /// Tokens per step of a prompt prefilling alone over several stages
    /// ([`LmConfig::pipeline_prompt`]; 0: off).
    pipeline_prompt: usize,
    /// The largest micro-chunk `--pipeline-auto` takes ([`pipe_auto::cap`]; 0: off).
    pipe_auto: usize,
    /// [`LmEngine::arrived`].
    arrived: Arc<arrivals::Arrivals>,
    /// [`LmEngine::coming`].
    coming: Arc<waves::Coming>,
    /// `--deterministic`: no step's size depends on when requests arrive.
    steady_steps: bool,
    /// Decoding groups in flight over the stages ([`LmConfig::pipeline_groups`]; below 2:
    /// off).
    pipeline_groups: usize,
    /// Fewest sequences per group ([`LmConfig::pipeline_min_group`]).
    pipeline_min_group: usize,
    /// `--pipeline-mtp-split`: each round's stage times and exiting work (#765).
    split_probe: Option<Arc<Mutex<pipe_split::Probe>>>,
    /// Whether the expert cache's VRAM is lent to a long prompt now.
    lent: bool,
    /// Whether the cache is lent to short prompts only (`LongPrompts::short_min_tokens`):
    /// steps are planned as with the cache.
    lent_short: bool,
    /// Whether a short prompt's lend builds an unlent step's ops over the staged copies
    /// ([`short_gate_on`], #37).
    short_gate: bool,
    /// Whether the cache is lent for a short prompt (not a long one, nor only for mapping the
    /// KV pools' tail) with [`Self::short_gate`] on: its steps build an unlent step's ops.
    short_gated: bool,
    /// Whether the last restore of the cache followed a short prompt's lend over several
    /// stages ([`Self::short_gated`], #1369): the steps after it do not wait for its refill
    /// ([`Self::wait_refill_at_admit`]).
    short_restore: bool,
    /// The current lend is lean (#1369, [`Self::lend_cache`]) and [`Self::lend_rest`] has not
    /// run: slot tails may still be mapped.
    lean_due: bool,
    /// Whether a prompt may have the cache lent.
    can_lend: lend_again::CanLend,
    /// #1216: per stage, its long prompt step's compute buffers as measured at load (empty:
    /// no cap, see [`Self::long_micro_cap`]).
    long_step: Vec<LongStep>,
    /// The past [`LongStep::last`] was measured after.
    long_past: usize,
    /// The micro-chunk cap of the current lend (0: none).
    long_cap: usize,
    /// VRAM a KV tail mapped during the current lend leaves free for its step buffers.
    long_reserve: usize,
    /// `--keep-vram-free` (#1399): VRAM a lend's step buffers ([`Self::long_micro_cap`], the
    /// host tier's passes) never count free on a discrete GPU.
    keep_vram_free: usize,
    /// `--auto-recover-memory` (#1397, [`auto_recover`]); `None`: off.
    auto_recover: Option<auto_recover::AutoRecover>,
    /// The largest prompt chunk of the last step whose target forward pass failed (0: none, or
    /// the pass ran), for [`auto_recover::AutoRecover::shrink`].
    last_prompt_step: usize,
    /// The size of a long prompt's steps on one GPU ([`long_fit`], #1530).
    big_steps: long_fit::BigSteps,
    /// [`crate::ggml::stage_graph::stats::step_work`] before the last step: whether that step built or
    /// captured a graph, for the depth policy.
    work_before: u64,
    /// The KV tail is lent with no flag for the bounded host tier ([`kv_vmm::tier_default`]).
    kv_tier: bool,
    /// When the tail was last mapped for, or held by, a decoding sequence
    /// ([`kv_vmm::tier_holds`]).
    kv_tail_used: Instant,
    /// The run's chat lengths, for the next load's lend.
    kv_use: kv_vmm::TierUse,
    /// The KV host tier is pinned as the sequences fill it ([`Self::back_kv_host`]).
    kv_host: Option<host_tier::Growing>,
    /// Cached chats leave VRAM to the running ones ([`Self::kv_to_host`]) and come back when they
    /// go on ([`Self::kv_to_vram`]).
    kv_moves: bool,
    /// The positions a token attends to at most (sparse attention; 0: all).
    kv_top: usize,
    /// While a request is admitted: whether others run, and the KV blocks the prompts among them
    /// still take.
    kv_others: (bool, usize),
    /// Whether the lent tail is mapped only as far as [`Self::kv_tail_cap`].
    kv_tail_parts: bool,
    /// Whether the expert cache still takes back what the lent KV tail held
    /// ([`Self::regrow_cache`]).
    regrow: bool,
    /// The blocks the pool has while the host has no memory for the rest.
    kv_closed: Option<usize>,
    /// When that was last found ([`Self::reopen_kv`]).
    kv_closed_at: Instant,
    /// The step just planned lacked blocks for it: nothing ran.
    kv_short: bool,
    /// The bounded host tier on one GPU: the device, and the bytes a prompt step took when
    /// measured at load and as lent (the first long lone prompt).
    tier_step: Option<ssd_tier::TierStep>,
    /// The most tokens a staged pass of the current lend takes
    /// ([`ssd_tier::host_tier_passes`]; 0: no cap).
    tier_cap: ssd_tier::TierPasses,
    /// No staged pass of the current lend has been planned yet: mapping more of the KV tail
    /// may size its passes again (later the split stays, and with it the output).
    tier_fresh: bool,
    /// [`Engine::set_warming`], and what the expert cache was last told of it
    /// ([`Self::warming_changed`]).
    warming: Arc<AtomicBool>,
    warming_seen: bool,
    /// `--verify-warmup` ([`verify_warmup`]): the depths its requests draft at, and whether they run
    /// ([`Engine::set_verify_warmup`]).
    warm_depths: Option<verify_warmup::WarmDepths>,
    verify_warming: Arc<AtomicBool>,
    /// `--kv-vmm-keep` (#814): the KV pools' tail, lent to the expert cache while no sequence
    /// needs it ([`kv_vmm::KvLend`]).
    kv_lend: Option<kv_vmm::KvLend>,
    /// The expert cache's refit (#1194): built again once the server's startup warmup is over
    /// ([`Self::warming_changed`]), when the server ran its full warmup (`refit_go`,
    /// [`Engine::refit_after_warmup`]); taken then.
    refit: Option<Refit>,
    refit_go: Arc<AtomicBool>,
    /// The engine thread's time per step by phase (#47).
    clock: host_time::HostClock,
    /// Sequences' text on the stream thread ([`stream`]): the step's messages.
    outbox: stream::Outbox,
    /// The prompt scores the running step's long tails give ([`prompt_lp::StepScores`]).
    step_scores: Option<Arc<prompt_lp::StepScores>>,
    #[cfg(test)]
    faults: Arc<nan_row::Faults>,
}

/// A finished sequence's cache, kept for the next prompt that starts with its tokens (the next
/// turn of a chat, the same prompt again): with rings the radix tree cannot share blocks (a
/// prefix hit needs the sliding-window layers' ring as it was at the cut point), nor with
/// slots (a slot holds only its own sequence's blocks). Like llama.cpp's slot reuse and
/// context checkpoints. Evicted, least recently finished first, when a sequence needs its
/// ring, slot or blocks.
struct Warm {
    table: BlockTable,
    ring: usize,
    kv_slot: u32,
    /// The tokens whose K/V the cache holds, from position 0.
    tokens: Vec<u32>,
    /// Positions up to here may have been written into the ring (drafts included).
    written: usize,
    /// Its last prompt's length (`tokens` goes on with the reply).
    prompt: usize,
    stamp: u64,
    /// The sequence's [`SeqId`] and request number, and when it finished (the slots view).
    seq: SeqId,
    request: u64,
    finished: Instant,
}

/// A saved state the cold tier snapshots once the step's copies ran.
struct ConvSave {
    slot: usize,
    /// The slot's entry it is ([`SavedStates::holds`]).
    id: u64,
    /// The chain of its block-aligned prefix, and that prefix's tokens.
    chain: String,
    tokens: u64,
}

/// [`Worker::warm_match`]: the warm sequence's index, the tokens resumed, and the ring
/// checkpoint its ring comes back from (slot, length), if any.
type WarmMatch = (usize, usize, Option<(usize, usize)>);

/// An admitted sequence.
struct Seq<'t> {
    active: Active<'t>,
    prompt: Vec<u32>,
    /// Its images ([`Media`]), if it has any.
    media: Option<Arc<Media>>,
    /// Its prefix-cache key ([`Seq::cache_key`]), when not its prompt's tokens.
    key: Option<Vec<u32>>,
    /// Its control-vector setting ([`steering`]).
    steering: steering::Steering,
    /// Tokens whose K/V and recurrent state are in the cache.
    n_past: usize,
    table: BlockTable,
    /// `table`'s block ids, as the model takes them.
    blocks: Vec<u32>,
    /// Of `Worker::reserved`, the part this sequence may still allocate.
    reserved: usize,
    /// Recurrent-state slot: `0..` while decoding (its index there), above `max_seqs` while
    /// prefilling.
    slot: usize,
    /// The token to feed next (decoding).
    next: u32,
    /// Prompt positions at which to save the recurrent state for prefix caching, ascending.
    saves: Vec<(usize, SaveKind)>,
    /// [`Job::message`].
    message: usize,
    /// A resumed preemption's live cold-tier hydration ([`Job::hydrate`]): a preempted
    /// sequence re-places through [`Worker::resume`], which may still owe uploads.
    hydrate: Option<Arc<conv_tier::HydrateTask>>,
    /// Total milliseconds parked waiting on cold-tier hydration uploads, admitted time
    /// ([`Job::hydrate_ms`]) plus revive-waits inside [`Worker::resume`] (request-done line).
    hydrate_ms: f64,
    /// Total milliseconds preempted out of the batch ([`preempt`], the request-done line).
    preempt_ms: f64,
    /// When the current preemption parked this sequence; flushed into `preempt_ms` on resume.
    paused_since: Option<Instant>,
    /// When a revive-wait inside [`Worker::resume`] parked this sequence; flushed into
    /// `hydrate_ms` when it is placed (mirrors [`Job::hydrating_since`]).
    hydrating_since: Option<Instant>,
    /// Under `--deterministic`: a prompt step of this sequence was shared with other rows
    /// ([`conv_tier::det_step_fit`]), so its blocks and states stay off the cold tier.
    conv_shared: bool,
    started: Instant,
    /// The engine's model bytes when the sequence was admitted (#391): the request-done line
    /// reports the steps since.
    bytes_at_start: crate::ggml::model_bytes::Totals,
    /// For drafters: the sequence so far (prompt, then every generated token up to `next`).
    /// Empty when speculation is off.
    history: Vec<u32>,
    id: SeqId,
    /// This sequence's model-free drafter.
    drafter: Option<Box<dyn TokenDrafter>>,
    /// Drafts to verify in the next step.
    draft: Draft,
    /// Its ring of the sliding-window layers' caches ([`crate::model::core::KvRing`]); 0
    /// without rings.
    ring: usize,
    /// Its slot of the KV cache, with slots ([`BlockPool::slotted`]); 0 without.
    kv_slot: u32,
    /// The most drafts `draft` was asked for.
    draft_cap: usize,
    adaptive: crate::spec::adaptive::AdaptiveState,
    /// `--spec-mtp-ngram`: drafts from earlier occurrences in the sequence.
    ngram: Option<crate::spec::mtp_ngram::MtpNgram>,
    /// Whether `draft` is the n-gram's, and its match-length class.
    draft_ngram: Option<usize>,
    /// Its place in the waiting queue: fair share's key, and under `--scheduling-policy
    /// priority` the order prompts get the prefill budget in.
    ticket: Ticket,
    /// Blocks its whole length needs (`prompt + max_tokens`, what `reserve` admission takes).
    need: usize,
    /// It set no limit and grows past what its admission reserved ([`preempt`]).
    open_ended: bool,
    /// Preempted while decoding and reading its tokens again ([`preempt`]): once read, it
    /// decodes on from `next` without sampling.
    resuming: bool,
    /// A prompt chunk the MTP head has yet to take in ([`DeferredTakeIn`]).
    take_in: Option<DeferredTakeIn>,
    /// Its earlier chunks the MTP head takes in after its first token ([`take_in_later`]).
    stashed: Vec<take_in_later::StashedTakeIn>,
    /// A step took a chunk of its prompt ([`grid::first_take`]).
    stepped: bool,
    /// The server's request number (`Job::request`).
    request: u64,
}

impl Seq<'_> {
    /// Its images, for the model's steps.
    fn media(&self) -> Option<&Media> {
        self.media.as_deref()
    }

    /// What its prompt chunk of `len` tokens ending at `end` returns ([`prompt_lp::chunk_logits`]).
    fn chunk_logits(&self, len: usize, end: usize) -> Logits {
        let a = &self.active;
        prompt_lp::chunk_logits(
            a.logits_kind(),
            a.prompt_logprobs,
            len,
            end,
            self.prompt.len(),
        )
    }

    /// What the prefix cache knows its prompt by: the prompt, each image's tokens told apart by
    /// the image ([`vision`]) and a steered sequence's by its setting ([`steering`]).
    fn cache_key(&self) -> &[u32] {
        self.key.as_ref().unwrap_or(&self.prompt)
    }
}

/// Where an admitted prompt starts ([`Worker::place`]).
struct Placed {
    table: BlockTable,
    /// Blocks reserved for it.
    fresh: usize,
    /// Prompt tokens the prefix cache matched, and those resumed from (in the cache).
    matched: usize,
    resumed: usize,
    ring: usize,
    kv_slot: u32,
}

enum Placement {
    Placed(Placed),
    /// Not enough free KV blocks yet.
    Wait,
    /// The cold-tier hydration's uploads are not done: the job waits on the disk→DRAM→VRAM
    /// revive, not on KV capacity. (`place()` cannot tell this from a KV-short `Wait` when a
    /// prior revive left `hydrate` set alongside a capacity bail, so the two are variants.)
    Revive,
    Failed(String),
}

/// The MTP head's take-in of a prompt chunk that left at most [`KV_BLOCK`] prompt tokens (#477).
/// A prompt that is not a whole number of KV blocks stops a step at its last full block (its
/// state is saved there for the prefix cache) and reads the rest in a step of its own; the
/// head's take-in of the long chunk (~0.6 s for a 123K prompt on two V100s) ran between those
/// two steps, before the prompt's first token. It now runs in the next step's
/// [`Worker::finish_step`], once the first token is out and before the rest's own take-in, so
/// the head runs the same passes in the same order.
struct DeferredTakeIn {
    /// The step's captured rows ([`crate::model::core::StepOutput::hidden`]).
    hidden: std::sync::Arc<Vec<Vec<f32>>>,
    /// Positions that step ran (the rows of each captured layer).
    n_step: usize,
    /// The chunk's first row in the step.
    off: usize,
    /// The chunk's first position, and its length.
    start: usize,
    ran: usize,
}

impl DeferredTakeIn {
    /// The chunk's rows of each captured layer.
    fn rows(&self) -> Vec<&[f32]> {
        self.hidden
            .iter()
            .map(|h| {
                let w = h.len() / self.n_step;
                &h[self.off * w..(self.off + self.ran) * w]
            })
            .collect()
    }
}

/// What admission decided about the queue's first job.
enum Admission<'t> {
    Admitted(Box<Seq<'t>>),
    /// Not enough free KV blocks yet.
    Wait(Job),
    Failed(Job, String),
}

impl Drop for Worker {
    /// The engine thread is leaving. Stop the cold tier's writer and wait for it *here*,
    /// ahead of the field drops: `conv` would otherwise outlive `exec`, and a dump still in
    /// its queue gathers KV bytes out of the freed arena (the SIGSEGV `dmesg` shows seconds
    /// after every stop, and a blob written from memory the next tenant already owns).
    fn drop(&mut self) {
        if let Some(conv) = &self.conv {
            conv.close();
        }
    }
}

impl Worker {
    /// The worker thread: [`Self::serve`], and what is left of it after a panic.
    fn run(mut self, rx: std::sync::mpsc::Receiver<Job>, died: &dead_thread::Died) {
        // Unwind safe: after a panic the worker is only dropped.
        let served = std::panic::AssertUnwindSafe(|| self.serve(rx));
        if let Err(panic) = std::panic::catch_unwind(served) {
            // Before the device memory goes, which may take long or never end.
            dead_thread::record(died, &*panic);
            // The stream thread's requests end too (the others did with their sequences).
            self.outbox = stream::Outbox::new(self.tokenizer.clone(), 0);
        }
    }

    fn serve(&mut self, rx: std::sync::mpsc::Receiver<Job>) {
        use arrivals::Take as _;
        let rx = arrivals::Counted {
            rx,
            arrivals: self.arrived.clone(),
        };
        let tokenizer = self.tokenizer.clone();
        let mut waiting: WaitQueue<Waiting<'_>> = WaitQueue::new(self.scheduling);
        let queue = |waiting: &mut WaitQueue<Waiting<'_>>, job: Job| {
            let sched = job.sched;
            waiting.push(Waiting::New(job), sched);
        };
        let mut prefilling: Vec<Seq<'_>> = Vec::new();
        let mut decoding: Vec<Seq<'_>> = Vec::new();
        // Decoding sequences in groups in flight ([`LmConfig::pipeline_groups`]).
        let mut pipe = pipe::Pipe::default();
        let mut open = true;
        let mut experts_at = Instant::now();
        // `LEGION_DEBUG_VRAM_TRACE` (#1194): free VRAM around every step.
        let mut vram_trace = vram_trace::VramTrace::from_env(
            crate::ggml::devices()
                .into_iter()
                .filter_map(cuda_index)
                .count(),
        );
        // `--deterministic` ([`waves`]): requests that arrived since the running wave started.
        let mut held: Vec<Job> = Vec::new();
        // Every block is free before the first request.
        self.kv_use.total = self.pool.free_blocks();
        loop {
            // The dashboard's slots view, before a step or idling (#1406).
            self.publish_slots(&prefilling, &decoding, &pipe);
            // The cache gets its VRAM back once no prompt is being read (before idling too).
            // `--kv-vmm-keep`: while the KV pools' tail holds some of the cache's VRAM, all but
            // that much (`restore_cache`).
            if prefilling.is_empty() && !pipe.is_active() {
                self.kv_shrink(&decoding);
                if self.regrow && !decoding.is_empty() {
                    self.regrow_cache();
                }
            }
            self.kv_use.note(decoding.len(), self.pool.free_blocks());
            if self.lent && prefilling.is_empty() {
                self.restore_cache();
            }
            if prefilling
                .iter()
                .all(|s| s.media().is_none() && !self.copies_far(s))
            {
                self.take_step_room_back();
            }
            self.image_alone = self.lent && (decoding.is_empty() || self.steady_steps);
            self.serve_images();
            // Block for work only when idle; otherwise take what arrived and keep stepping.
            if decoding.is_empty()
                && prefilling.is_empty()
                && !pipe.is_active()
                && waiting.is_empty()
            {
                if let Some(quiet) = self.gather {
                    // A new wave: what arrived meanwhile, and what follows within the window.
                    held.retain(|j| !(j.cancel.is_cancelled() || j.out.is_closed()));
                    if held.is_empty() {
                        if !open {
                            break;
                        }
                        self.outbox.flush();
                        match self.recv_idle(&rx) {
                            Ok(job) => {
                                self.prefetch_first(&job.prompt);
                                held.push(job);
                            }
                            Err(_) => break,
                        }
                    }
                    let first = held.len();
                    open &= waves::gather(&rx, quiet, &mut held);
                    for job in &held[first..] {
                        self.prefetch_first(&job.prompt);
                    }
                    waves::order(
                        &mut held,
                        |j| waves::WaveKey {
                            prompt: j.key.as_ref().unwrap_or(&j.prompt),
                            max_tokens: j.max_tokens,
                            min_tokens: j.min_tokens,
                            ignore_eos: j.ignore_eos,
                            request: j.wave_key.as_deref(),
                        },
                        |j| j.wave_key.as_ref().and(j.sched.share_key),
                    );
                    for job in held.drain(..) {
                        queue(&mut waiting, job);
                    }
                } else {
                    if !open {
                        break;
                    }
                    // Text queued outside a step (a preempted sequence's end) leaves before
                    // idling.
                    self.outbox.flush();
                    match self.recv_idle(&rx) {
                        Ok(job) => {
                            // Its first chunk's table rows, read while it is admitted
                            // ([`first_rows`]).
                            self.prefetch_first(&job.prompt);
                            queue(&mut waiting, job);
                            // `--admit-gather-ms`: the rest of a burst, admitted with it.
                            if let Some(quiet) = self.admit_gather {
                                let mut more = Vec::new();
                                open &= waves::gather_burst(&rx, quiet, &self.coming, &mut more);
                                for job in more {
                                    self.prefetch_first(&job.prompt);
                                    queue(&mut waiting, job);
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
            let mut at = Instant::now();
            loop {
                match rx.try_recv() {
                    Ok(job) if self.gather.is_some() => held.push(job),
                    Ok(job) => queue(&mut waiting, job),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        open = false;
                        break;
                    }
                }
            }
            waiting.retain(|w| {
                let keep = w.keep(&mut self.outbox);
                if !keep
                    && let Waiting::New(job) = w
                    && let Some(t) = &job.hydrate
                {
                    // A client that hangs up mid-hydrate: its parked blocks go back at the
                    // sweep below and its producer stops at its next wake-up.
                    self.dropped.push(Arc::as_ptr(t) as usize);
                }
                keep
            });
            for key in self.dropped.drain(..) {
                if let Some((wk, ids)) = self.parked.remove(&key) {
                    if let Some(t) = wk.upgrade() {
                        t.abort();
                    }
                    for id in ids {
                        self.pool.decref(BlockId(id));
                    }
                }
            }
            self.warming_changed();
            self.verify_warming_changed();
            // `on-demand`, and replies without a limit: room for the decoding sequences' next
            // step, victims preempted.
            if self.on_demand() || decoding.iter().chain(pipe.seqs()).any(|s| s.open_ended) {
                if let Err(e) =
                    self.make_room(&mut pipe, &mut decoding, &mut prefilling, &mut waiting)
                {
                    self.fail_all(&e, &mut pipe, &mut decoding, &mut prefilling);
                }
            } else {
                self.kv_keep = 0;
            }

            // Requests that reached the queue while the ones before them were admitted join the
            // same step (#37): requests sent together arrive a fraction of a millisecond
            // apart, and one that landed just after the drain above started its prompt a whole
            // step (on a 4090 with experts in host memory, ~0.9 s) after the others.
            // `--deterministic` holds them for the next wave instead ([`waves`]).
            loop {
                let mut short = false;
                // The rows this wave carries past. A hydration `Wait` is not a
                // capacity `Wait`: the row's producer is still reading, and trying the others
                // loses nothing. Carrying the row aside (rather than putting it back) keeps it
                // from being popped again *this* wave, where `place` would only repeat its
                // upload; its turn comes at once in the next one. Putting it back instead let
                // a first-in queue hand the same row out again as the next candidate, so one
                // hydrating row held the whole wave.
                let mut carried: Vec<(Waiting, Ticket)> = Vec::new();
                while !waiting.is_empty()
                    && decoding.len() + pipe.len() + prefilling.len() < self.max_seqs
                    && prefilling.len() < self.prefill_slots
                {
                    let slot = (self.max_seqs..self.max_seqs + self.prefill_slots)
                        .find(|s| prefilling.iter().all(|q| q.slot != *s))
                        .expect("a free prefill slot");
                    let running = decoding
                        .iter()
                        .chain(pipe.seqs())
                        .chain(prefilling.iter())
                        .map(|s| s.ticket.scheduling().share_key);
                    let (item, ticket) = waiting.pop(self.max_seqs, running).unwrap();
                    // `--deterministic`: the cold tier revives only a request alone in its
                    // wave ([`Worker::place`]).
                    self.conv_alone = decoding.is_empty()
                        && !pipe.is_active()
                        && prefilling.is_empty()
                        && waiting.is_empty()
                        && carried.is_empty();
                    self.kv_others = (
                        !decoding.is_empty() || pipe.is_active() || !prefilling.is_empty(),
                        (prefilling.iter())
                            .map(|s| {
                                let all = s.prompt.len().div_ceil(KV_BLOCK);
                                all.saturating_sub(s.table.blocks().len())
                            })
                            .sum(),
                    );
                    let admitted = match item {
                        Waiting::New(job) => match self.admit(&tokenizer, job, ticket, slot) {
                            Admission::Admitted(seq) => Ok(seq),
                            Admission::Wait(job) => Err(Waiting::New(job)),
                            Admission::Failed(job, e) => {
                                let _ = job.out.send(TokenEvent::Error(e));
                                continue;
                            }
                        },
                        Waiting::Preempted(seq) => match self.resume(seq, slot) {
                            preempt::Resume::Admitted(seq) => Ok(seq),
                            preempt::Resume::Wait(seq) => Err(Waiting::Preempted(seq)),
                            preempt::Resume::Failed => continue,
                        },
                    };
                    match admitted {
                        Ok(seq) => prefilling.push(*seq),
                        Err(item) => {
                            // Two different Waits come back from `admit`. A capacity Wait
                            // ends the pass: nothing else fits either, and trying would only
                            // thrash the pool. A hydration Wait does not: the row's producer
                            // is still reading and verifying the cold tier, `place` parked
                            // what it uploaded, and nothing is lost by letting the other
                            // reviving rows start *their* reads in this same pass (on an
                            // AC922, four full-window revivals otherwise hydrated one at a
                            // time, 4.3 s apart,
                            // and 17 s of a 35 s wall went before the fourth row entered,
                            // while `--conv-disk-hydrate-tasks 4` asked for four and never
                            // got one more than one).
                            match item {
                                Waiting::New(job) if job.hydrate.is_some() => {
                                    carried.push((Waiting::New(job), ticket));
                                }
                                other => {
                                    waiting.put_back(other, ticket);
                                    short = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                for (item, ticket) in carried {
                    waiting.put_back(item, ticket);
                }
                let room = decoding.len() + pipe.len() + prefilling.len() < self.max_seqs
                    && prefilling.len() < self.prefill_slots;
                if short || !room || self.gather.is_some() {
                    break;
                }
                let mut arrived = Vec::new();
                let (late, still) = waves::drain(&rx, &mut arrived);
                open &= still;
                if late == 0 {
                    break;
                }
                for job in arrived {
                    queue(&mut waiting, job);
                }
                waiting.retain(|w| w.keep(&mut self.outbox));
                tracing::debug!(late, "requests that arrived during admission join the step");
            }
            // Prefill budget goes to prompts in `prefilling`'s order: the queue's under
            // `priority` (a stable sort, so prompts already in order stay put).
            if self.scheduling == SchedulingPolicy::Priority {
                prefilling.sort_by_key(|s| s.ticket.order());
            }
            if decoding.is_empty() && prefilling.is_empty() && !pipe.is_active() {
                // Nothing admissible: the KV pool is short (for an idle engine, only while a
                // cold-tier dump still holds blocks) or a cold-tier hydration waits on its
                // producer. Neither ends with a new request, so the sleep is short in both cases.
                // The rows wait here too (a cold-tier window, or a short pool): refresh
                // the queue gauges, which the step path's block further down never reaches
                // while this branch loops. Outside the non-empty test: when the last row
                // leaves (a cancel during a hydration wait) the loop still passes here once
                // before blocking idle, so an empty queue clears its count and age instead
                // of leaving the last nonzero view up indefinitely.
                if let Ok(mut s) = self.stats.lock() {
                    let at = Instant::now();
                    s.waiting = (waiting.len() + held.len()) as u32;
                    s.waiting_oldest_ms = waiting
                        .oldest_age(at, |w| match w {
                            preempt::Waiting::New(job) => job.queued_at,
                            preempt::Waiting::Preempted(_) => at,
                        })
                        .into_iter()
                        .chain(
                            held.iter()
                                .map(|j| at.saturating_duration_since(j.queued_at)),
                        )
                        .max()
                        .map(|d| d.as_secs_f64() * 1e3);
                    s.waiting_classes = waiting.classes();
                    s.waiting_keys = waiting.waiting_keys();
                }
                if !waiting.is_empty() {
                    self.outbox.flush();
                    // Retry admission shortly instead of sleeping on `rx` until the next request:
                    // the boot warmup's first revive has none to wake this up, and a chat that
                    // waited for blocks here got no answer until someone else asked (#1451).
                    match rx.recv_timeout(std::time::Duration::from_millis(5)) {
                        Ok(job) if self.gather.is_some() => held.push(job),
                        Ok(job) => queue(&mut waiting, job),
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => open = false,
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    }
                }
                continue;
            }
            self.clock.lap(host_time::Phase::Loop, &mut at);
            let t_step = Instant::now();
            self.waiting_now = waiting.len();
            if let Some(t) = &mut vram_trace {
                t.before();
            }
            let stepped = if self.pipeline_groups > 1 {
                self.step_piped(&mut pipe, &mut decoding, &mut prefilling)
            } else {
                let mut waits = self.prompts_wait(&decoding, &mut prefilling);
                let stepped = self.step(&mut decoding, &mut prefilling);
                prefilling.append(&mut waits);
                stepped
            };
            if let Some(t) = &mut vram_trace {
                t.after(decoding.len() + pipe.len(), prefilling.len());
            }
            if let Some(slo) = &mut self.slo {
                // The whole step as a decoding stream waits for it: plan, forward pass,
                // sampling and drafts.
                slo.finished(t_step.elapsed(), stepped.is_ok());
            }
            let mut at = Instant::now();
            if self.auto_recover.is_some() {
                self.note_retake(t_step.elapsed(), stepped.is_ok());
            }
            self.after_full_gpu();
            if let Err(e) = stepped {
                // The KV host tier found no memory to grow (#1528): one sequence waits, to be read
                // again once the others leave it blocks, and the step is planned again.
                if std::mem::take(&mut self.kv_short)
                    && decoding.len() + pipe.len() + prefilling.len() > 1
                {
                    let whole = match pipe.is_active() {
                        true => self.pipe_drain(&mut pipe, &mut decoding),
                        false => Ok(()),
                    };
                    let left = whole.and_then(|()| {
                        self.preempt_one(true, &mut decoding, &mut prefilling, &mut waiting)
                    });
                    if left == Ok(true) {
                        continue;
                    }
                }
                // `--auto-recover-memory`: a prompt step that did not fit runs again smaller.
                match self.smaller_steps(&e, !prefilling.is_empty()) {
                    Ok(true) => continue,
                    Ok(false) => self.fail_all(&e, &mut pipe, &mut decoding, &mut prefilling),
                    Err(e) => self.fail_all(&e, &mut pipe, &mut decoding, &mut prefilling),
                }
            }
            // The expert cache's counters walk every layer: at the status line's pace only.
            let expert_stats = (experts_at.elapsed() >= EXPERT_STATS_EVERY)
                .then(|| self.exec.experts_mut().map(|experts| experts.stats()))
                .flatten();
            // The n-gram table's row cache counters, at the same pace.
            let ngram_stats = (experts_at.elapsed() >= EXPERT_STATS_EVERY)
                .then(|| self.exec.model().ngram_table().map(|t| t.stats()))
                .flatten();
            if expert_stats.is_some() || ngram_stats.is_some() {
                experts_at = Instant::now();
            }
            if let Ok(mut s) = self.stats.lock() {
                s.model_bytes = self.exec.model_bytes();
                s.running = (decoding.len() + pipe.len() + prefilling.len()) as u32;
                s.prefilling = prefilling.len() as u32;
                s.decoding = (decoding.len() + pipe.len()) as u32;
                s.waiting = (waiting.len() + held.len()) as u32;
                // The age of the row that has waited longest, across the queue and the rows
                // `--deterministic-gather-ms` holds back: those count as waiting here too.
                let at = Instant::now();
                s.waiting_oldest_ms = waiting
                    // A preempted row re-enters the queue with its own history; the age gauge
                    // is about fresh submissions waiting for a window, so it reads 0 for those.
                    .oldest_age(at, |w| match w {
                        preempt::Waiting::New(job) => job.queued_at,
                        preempt::Waiting::Preempted(_) => at,
                    })
                    .into_iter()
                    .chain(
                        held.iter()
                            .map(|j| at.saturating_duration_since(j.queued_at)),
                    )
                    .max()
                    .map(|d| d.as_secs_f64() * 1e3);
                s.waiting_classes = waiting.classes();
                s.waiting_keys = waiting.waiting_keys();
                s.kv_blocks_used = s.kv_blocks_total - self.pool.free_blocks();
                if let Some(experts) = expert_stats {
                    s.expert_cache_hits = experts.hits;
                    s.expert_cache_misses = experts.misses;
                }
                if let Some(t) = ngram_stats {
                    s.ngram_rows = t.rows;
                    s.ngram_cache_hits = t.cache_hits;
                    s.ngram_hot_rows = t.hot_rows;
                }
            }
            self.outbox.flush();
            self.clock.lap(host_time::Phase::Loop, &mut at);
            self.clock.step(decoding.len() + pipe.len());
        }
    }

    /// The next request, blocking while the engine is idle. #1194: a restore after a long
    /// prompt leaves the lent tails of the expert cache without VRAM until a step runs
    /// (`TailGate`, so that a long prompt right behind finds them still lent); when nothing
    /// came within [`IDLE_REFILL_AFTER`], the cache takes that VRAM back and refills now, so
    /// an idle engine keeps its VRAM in the cache rather than several GiB free per GPU.
    fn recv_idle(
        &mut self,
        rx: &impl arrivals::Take<Job>,
    ) -> Result<Job, std::sync::mpsc::RecvError> {
        let idle_since = Instant::now();
        // `--auto-recover-memory`: prompt steps cut down after running out of memory go back
        // to their full size with the next request.
        if let Some(a) = &mut self.auto_recover {
            a.idle_reset();
        }
        let mut refill =
            !self.lent && (self.exec.model().experts()).is_some_and(|x| x.refill_pending());
        // `--auto-recover-memory` (#1397): after IDLE, the compute buffers go back to the GPU.
        // Whichever of the refill and the release is due first runs first.
        let mut release = self.auto_recover.is_some();
        loop {
            let release_left = (self.auto_recover.as_ref())
                .filter(|_| release)
                .and_then(|a| a.wait_left(idle_since.elapsed()));
            let refill_left =
                refill.then(|| IDLE_REFILL_AFTER.saturating_sub(idle_since.elapsed()));
            // An image asks for the history's VRAM before its request is sent (#1488).
            let look = self.image_desk.is_some().then_some(image_room::LOOK);
            if self.drop_failed.is_some() {
                self.take_step_room_back();
            }
            self.serve_images();
            // Also for a tower on the CPU or none, which has no desk to look at.
            let half = (self.slot_backing.as_ref()).is_some_and(|b| b.half().is_some())
                || self.exec.kv_slots_torn();
            let again = image_room::idle_retry(
                self.drop_failed.is_some(),
                self.image_chunks + usize::from(self.image_slots),
                half,
            );
            let waits = (release_left.into_iter().chain(refill_left))
                .chain(look)
                .chain(again);
            let Some(left) = waits.min() else {
                return rx.recv();
            };
            match rx.recv_timeout(left) {
                Ok(job) => return Ok(job),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(std::sync::mpsc::RecvError);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            }
            if refill && idle_since.elapsed() >= IDLE_REFILL_AFTER {
                refill = false;
                let t = Instant::now();
                match self.exec.refill_experts() {
                    Ok(()) => tracing::info!(
                        ms = t.elapsed().as_secs_f64() * 1e3,
                        "expert cache refilled while idle"
                    ),
                    Err(e) => {
                        tracing::warn!(error = %e, "could not refill the expert cache")
                    }
                }
            }
            let due = (self.auto_recover.as_ref())
                .and_then(|a| a.wait_left(idle_since.elapsed()))
                .is_some_and(|l| l.is_zero());
            if release && due {
                // Once, released or not.
                release = false;
                self.release_compute(idle_since.elapsed());
            }
        }
    }

    /// `--auto-recover-memory` (#1397): the engine has idled for `idle`: gives the steps'
    /// compute buffers back to the GPU ([`Executor::release_compute`]) and logs what it freed.
    fn release_compute(&mut self, idle: std::time::Duration) {
        let t = Instant::now();
        match self.exec.release_compute() {
            Ok(r) => {
                let mib = |v: &[usize]| v.iter().map(|b| b >> 20).collect::<Vec<_>>();
                tracing::info!(
                    idle_s = idle.as_secs_f64(),
                    released_mib = r.bytes >> 20,
                    free_mib_before = ?mib(&r.free_before),
                    free_mib_after = ?mib(&r.free_after),
                    ms = t.elapsed().as_secs_f64() * 1e3,
                    "--auto-recover-memory: idle, compute working memory given back to the GPU \
                     (KV cache, weights and saved states kept)"
                );
                if let Some(a) = &mut self.auto_recover {
                    a.note_released(r.bytes);
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, "--auto-recover-memory: could not release the compute buffers")
            }
        }
    }

    /// `--auto-recover-memory` (#1397), after a step that took `step` and ended `ok`: the
    /// first step after a release took the compute memory back; logs that and its time.
    fn note_retake(&mut self, step: std::time::Duration, ok: bool) {
        let Some(released) = self.auto_recover.as_mut().and_then(|a| a.take_released()) else {
            return;
        };
        let free = (self.exec.stage_devices().iter())
            .map(|d| d.memory().0 >> 20)
            .collect::<Vec<_>>();
        tracing::info!(
            ok,
            step_ms = step.as_secs_f64() * 1e3,
            compute_mib = self.exec.compute_bytes_all() >> 20,
            released_mib = released >> 20,
            free_mib = ?free,
            "--auto-recover-memory: the first step after the release took compute memory back \
             (its time includes building its graphs and allocating their buffers again)"
        );
    }

    /// The token budget of a step over the lent cache on one GPU, `max_batch` or what fits
    /// ([`long_fit`], #1530), and whether such a step fails rather than spill. Not `big`, the
    /// host tier's passes (sized by [`Self::size_tier_pass`]), rings (small steps), several stages
    /// (micro-chunks, [`Self::long_micro_cap`]) and tensor parallelism: as they are. The decoding
    /// sequences take `n_tok` rows each, drafts to `verify` among them.
    fn fit_big_step(
        &mut self,
        big: bool,
        max_batch: usize,
        decoding: &[Seq<'_>],
        prefilling: &[Seq<'_>],
        (n_tok, verify): (usize, bool),
    ) -> usize {
        let on = big && self.exec.one_plain_gpu() && self.exec.kv_ring().is_none();
        if on != self.big_steps.on {
            self.big_steps.on = on;
            // `--auto-recover-memory` has a cap of its own for every step.
            let steps = self.auto_recover.as_ref().is_some_and(|a| a.smaller_steps);
            let most = if steps {
                auto_recover::MIN_STEP
            } else if on {
                // An image that runs whole cannot run again smaller: it may spill.
                long_fit::MIN_FIT.max(self.image_step)
            } else {
                usize::MAX
            };
            self.exec.set_spill_max_tokens(most);
        }
        if !on || prefilling.is_empty() {
            return max_batch;
        }
        let prompts: Vec<_> = (prefilling.iter())
            .map(|s| (s.n_past, s.prompt.len() - s.n_past))
            .collect();
        let left: usize = prompts.iter().map(|p| p.1).sum();
        let cap = auto_recover::capped(max_batch, self.big_steps.cap());
        let want = (left + decoding.len() * n_tok).min(cap);
        let writing = (decoding.iter().map(|s| s.n_past).max()).map(|n_past| StepPart {
            n_seqs: decoding.len(),
            n_tok,
            n_past,
            verify,
        });
        let free = self.exec.stage_free(0);
        let reach = long_fit::reach(&long_fit::parts(want, writing, &prompts));
        if want <= long_fit::MIN_FIT || self.big_steps.surely_fits(want, reach, free) {
            return self.big_steps.rows(max_batch, want, want);
        }
        let t = Instant::now();
        // The MTP head takes the step in before the step's buffer goes. A drafter of its own
        // keeps the buffers it made at load.
        let piece = match self.drafting {
            Drafting::Mtp(_) => spec::TAKE_IN_PIECE,
            _ => 0,
        };
        let (exec, steps) = (&mut self.exec, &mut self.big_steps);
        let mut asked = None;
        let fit = long_fit::fit_step(want, |tokens| {
            let parts = long_fit::parts(tokens, writing, &prompts);
            match exec.prompt_step_room(&parts, piece) {
                Ok((need, room)) => {
                    steps.note_plan(tokens, long_fit::reach(&parts), need);
                    asked.get_or_insert((need, room));
                    Some((need, room))
                }
                Err(e) => {
                    tracing::debug!(error = %e, tokens, "a long prompt's step cannot be planned");
                    None
                }
            }
        });
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let (need, room) = asked.unwrap_or_default();
        let (need_mib, room_mib) = (need >> 20, room >> 20);
        if fit == want {
            tracing::debug!(
                tokens = want,
                need_mib,
                room_mib,
                ms,
                "a long prompt's step fits"
            );
            return self.big_steps.rows(max_batch, want, fit);
        }
        tracing::info!(
            tokens = want,
            need_mib,
            room_mib,
            step_tokens = fit,
            ms,
            "a long prompt's step cut to what fits the free VRAM"
        );
        fit
    }

    /// `--auto-recover-memory` (#1397): whether a step that failed with `error` runs again in
    /// smaller prompt steps (its compute buffer did not fit; [`auto_recover`]). `Err`: the
    /// error to fail the requests with instead, when even the smallest step does not fit.
    fn smaller_steps(&mut self, error: &str, prompts: bool) -> Result<bool, String> {
        let tokens = self.last_prompt_step;
        // A long prompt's step on one GPU (#1530): in half, until the cache is restored.
        if self.big_steps.on
            && prompts
            && tokens > 0
            && auto_recover::is_step_oom(error)
            && !self.exec.step_partial()
            && let Some(cap) = self.big_steps.shrink(tokens)
        {
            tracing::warn!(
                tokens,
                step_tokens = cap,
                error,
                "a long prompt's step did not get its memory: running it again in smaller steps"
            );
            return Ok(true);
        }
        let Some(a) = self.auto_recover.as_mut() else {
            return Ok(false);
        };
        // A step that ran some of its micro-chunks cannot run again as if none of it ran.
        if !a.smaller_steps
            || !prompts
            || tokens == 0
            || !auto_recover::is_step_oom(error)
            || self.exec.step_partial()
        {
            return Ok(false);
        }
        match a.shrink(tokens) {
            Some(cap) => {
                tracing::warn!(
                    tokens,
                    step_tokens = cap,
                    error,
                    "--auto-recover-memory: a prompt step did not fit in GPU memory (another \
                     program may hold it): running it again in smaller steps"
                );
                Ok(true)
            }
            None => Err(auto_recover::smallest_step_error(error, tokens)),
        }
    }

    /// Admits `job` into prefill slot `slot`: matches its prompt against the prefix cache,
    /// reserves KV blocks for its whole length (`on-demand`: for its prompt, [`preempt`]) and
    /// sets up its recurrent state.
    fn admit<'t>(
        &mut self,
        tokenizer: &'t Tokenizer,
        mut job: Job,
        ticket: Ticket,
        slot: usize,
    ) -> Admission<'t> {
        let len = job.prompt.len();
        let mut max_tokens = job.max_tokens;
        let need = kv_fit::blocks(len, max_tokens, self.max_ctx, self.spec_k);
        self.reopen_kv(need.saturating_sub(self.pool_blocks()));
        // `LmEngine::prepare` gave a request without a limit the rest of its context. What the
        // cache has now may be less, its tier in system memory having found no more: the rest of that.
        if job.open_ended {
            let rest = kv_fit::rest(len, self.max_ctx, self.spec_k, self.pool_blocks());
            max_tokens = max_tokens.min(rest.max(job.min_tokens));
        }
        let need = kv_fit::blocks(len, max_tokens, self.max_ctx, self.spec_k);
        // `LmEngine::prepare` refused a request this large already; this stays as the guard.
        if let Err(e) = kv_fit::check(
            len,
            max_tokens,
            self.max_ctx,
            self.spec_k,
            self.pool_blocks(),
        ) {
            return Admission::Failed(job, e.to_string());
        }
        let open_ended = job.open_ended && self.can_grow();
        let take = self.admit_blocks(len, need, open_ended);
        // The hydration (if any) is `place()`'s to drive; a `Wait` hands it back with the job.
        let mut hydrate = job.hydrate.take();
        let Placed {
            table,
            fresh,
            matched,
            resumed,
            ring,
            kv_slot,
        } = match self.place(
            job.key.as_ref().unwrap_or(&job.prompt),
            take,
            slot,
            &mut hydrate,
        ) {
            Placement::Placed(p) => p,
            Placement::Revive => {
                // The revive-wait clock: parked now, flushed at the next attempt's verdict.
                // A hydration can answer `Revive` on several attempts in a row, so bank what
                // the previous parking already waited before restarting the clock: overwriting
                // the stamp would drop the span between the two attempts out of `hydrate_ms`.
                if let Some(since) = job.hydrating_since.take() {
                    job.hydrate_ms += since.elapsed().as_secs_f64() * 1e3;
                }
                job.hydrating_since = Some(Instant::now());
                job.hydrate = hydrate;
                return Admission::Wait(job);
            }
            Placement::Wait => {
                // A capacity wait: if a revive-wait was running (a prior attempt parked here
                // while hydration was live), bank its time first, then let the clock idle.
                if let Some(since) = job.hydrating_since.take() {
                    job.hydrate_ms += since.elapsed().as_secs_f64() * 1e3;
                }
                job.hydrate = hydrate;
                return Admission::Wait(job);
            }
            Placement::Failed(e) => {
                if let Some(since) = job.hydrating_since.take() {
                    job.hydrate_ms += since.elapsed().as_secs_f64() * 1e3;
                }
                if hydrate.is_some() {
                    self.hydrate_abort(&mut hydrate, false);
                }
                return Admission::Failed(job, e);
            }
        };
        if let Some(since) = job.hydrating_since.take() {
            job.hydrate_ms += since.elapsed().as_secs_f64() * 1e3;
        }
        debug_assert!(
            hydrate.is_none(),
            "a placed sequence leaves no live hydration"
        );
        // The blocks it may take, so the limit it ends at.
        job.max_tokens = max_tokens;
        let stateless = self.stateless();
        let mut seq = Seq {
            active: Active::new(
                tokenizer,
                &self.chat_format,
                &job,
                self.max_ctx,
                &self.masks,
                &mut self.outbox,
                self.next_id,
                self.call_undeclared,
            ),
            blocks: table.blocks().iter().map(|b| b.0).collect(),
            table,
            reserved: fresh,
            slot,
            next: 0,
            n_past: resumed,
            saves: if self.saved.is_empty() || stateless {
                Vec::new()
            } else {
                save_points(len, matched, resumed, KV_BLOCK, self.prefix_interval)
            },
            message: job.message,
            started: Instant::now(),
            bytes_at_start: self.exec.model_bytes(),
            hydrate_ms: job.hydrate_ms,
            preempt_ms: 0.0,
            paused_since: None,
            hydrating_since: None,
            history: if self.drafting.is_on()
                || self.warm_on
                || self.reads_again()
                || self.end_saves
                || open_ended
            {
                job.prompt.clone()
            } else {
                Vec::new()
            },
            id: self.next_id,
            drafter: self.drafting.for_seq(),
            draft: Draft::default(),
            ring,
            kv_slot,
            draft_cap: 0,
            adaptive: self.seq_prior.clone().unwrap_or_default(),
            ngram: (self.spec_config.mtp_ngram > 0 && matches!(self.drafting, Drafting::Mtp(_)))
                .then(|| crate::spec::mtp_ngram::MtpNgram::new(self.spec_config.mtp_ngram)),
            draft_ngram: None,
            hydrate: None,
            conv_shared: false,
            ticket,
            need,
            open_ended,
            resuming: false,
            take_in: None,
            stashed: Vec::new(),
            stepped: false,
            request: job.request,
            prompt: job.prompt,
            media: job.media,
            key: job.key,
            steering: job.steering,
        };
        self.next_id += 1;
        if self.drafting.is_on() {
            seq.active.spec = Some(SpecCounters::default());
        }
        self.drafter_takes(&seq);
        seq.active.cached = resumed as u32;
        if let Ok(mut s) = self.stats.lock() {
            s.prefix_cache_hit_tokens += resumed as u64;
        }
        let _ = seq.active.out.send(TokenEvent::Started {
            prompt_tokens: len as u32,
        });
        Admission::Admitted(Box::new(seq))
    }

    /// Tells the MTP drafter what it must know of `seq` under its id, before the first step with
    /// it: at its admission, and again after a preemption, which gives it a fresh id.
    fn drafter_takes(&mut self, seq: &Seq<'_>) {
        let Drafting::Mtp(d) = &mut self.drafting else {
            return;
        };
        // The head takes in an image's rows at its positions, as the target does (#1195).
        if let Some(media) = &seq.media {
            d.set_media(seq.id, media.clone());
        }
        // Its drafts are drawn where its tokens are (`--spec-draft-temperature`, #1504).
        d.set_sampler(seq.id, &seq.active.sampler, seq.prompt.len());
    }

    /// Retire a live hydration: stop its producer, return every parked pool block,
    /// forget the entry. `count` marks it as a failed revive (a tier-side fault); room
    /// shortages give the plan up silently, exactly as the inline path never ran at all.
    fn hydrate_abort(&mut self, hydrate: &mut Option<Arc<conv_tier::HydrateTask>>, count: bool) {
        if let Some(t) = hydrate.take() {
            let ids = self
                .parked
                .remove(&(Arc::as_ptr(&t) as usize))
                .map(|(_, ids)| ids)
                .unwrap_or_default();
            for id in ids {
                self.pool.decref(BlockId(id));
            }
            t.abort();
            if count {
                if let Some(tier) = &self.conv {
                    tier.stats().revive_aborts.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// Places `prompt` in prefill slot `slot`: matches it against the prefix cache and the
    /// warm sequences, reserves its `take` blocks (less those it resumes from), and sets up
    /// its ring, KV slot and recurrent state.
    fn place(
        &mut self,
        prompt: &[u32],
        take: usize,
        slot: usize,
        hydrate: &mut Option<Arc<conv_tier::HydrateTask>>,
    ) -> Placement {
        // What it takes over is read here.
        if let Err(e) = self.exec.mend_kv_slots() {
            return Placement::Failed(e);
        }
        if !self.kv_to_vram(prompt) {
            return Placement::Wait;
        }
        let len = prompt.len();
        // Longest cached prefix with a saved state, block-aligned, leaving at least one prompt
        // token to compute (its logits start the reply). A model without recurrent state
        // (Gemma 4) needs none: its KV blocks are the whole state.
        let (mut matched, mut resumed, mut from) = (0, 0, None);
        // A saved state past a reply, whose partly filled KV block this prompt takes over.
        let mut tail_from = None;
        let mut table = BlockTable::new();
        let stateless = self.stateless();
        // The cached entries this prompt resumes, locked until its blocks are reserved: making
        // room for them never drops them (#1451).
        let mut own = None;
        if let Some(radix) = &mut self.radix {
            let m = radix.match_prefix(prompt);
            matched = m.num_tokens as usize;
            let found = if stateless {
                let n = matched.min(len - 1) / KV_BLOCK * KV_BLOCK;
                (n > 0).then_some((None, n, None))
            } else {
                self.saved
                    .find(prompt, matched, KV_BLOCK)
                    .map(|f| (Some(f.slot), f.len, f.tail))
            };
            if let Some((saved_slot, n, tail)) = found {
                resumed = n;
                from = saved_slot;
                let full = &m.blocks[..n / KV_BLOCK];
                table = match tail {
                    None => BlockTable::from_shared(&mut self.pool, full),
                    Some(t) => {
                        // The full blocks and the tail, which holds tokens up to `n`.
                        let blocks: Vec<_> = full.iter().copied().chain([t]).collect();
                        let mut t = BlockTable::from_shared(&mut self.pool, &blocks);
                        t.truncate(&mut self.pool, n as u32);
                        tail_from = saved_slot;
                        t
                    }
                };
            }
            radix.unlock(&m);
            if resumed >= KV_BLOCK {
                own = Some(radix.match_prefix(&prompt[..resumed / KV_BLOCK * KV_BLOCK]));
            }
        }
        // A warm sequence's cache: its blocks, ring (as it is, or put back from its save) and
        // slot.
        let mut warm = None;
        if self.warm_on
            && let Some((i, m, restore)) = self.warm_match(prompt)
        {
            let mut w = self.warm.swap_remove(i);
            w.table.truncate(&mut self.pool, m as u32);
            table = std::mem::take(&mut w.table);
            resumed = m;
            warm = Some((w, restore));
        } else if self.warm_on && !self.warm.is_empty() && self.ring_ckpts_log {
            self.log_warm_miss(prompt);
        }
        // The cold tier's hydrate: a standing task reads and verifies the chain run
        // ahead of the engine - past what memory holds, cut back to the furthest boundary
        // whose saved state the tier has (stateless models need none), the same walk the
        // inline path ran. Each attempt uploads what is ready, up to `hydrate_budget`
        // blocks, and waits for the rest: cross-conversation hydrations, and the disk and
        // hashing work itself, overlap the decode windows instead of serializing on the
        // engine thread (where a burst of revives used to stall every other stream for the
        // whole verify and upload).
        let state_size = if stateless {
            None
        } else {
            Some(self.exec.conv_state_size() as u64)
        };
        if hydrate.is_none()
            && let Some(tier) = &self.conv
            // `--conv-disk-restore off` means what its name says: the tier is a writer only.
            // The handle still exists (dumps need it), so the reads have to be gated here -
            // otherwise a chain that survived the restart was revived anyway, on the theory
            // that a disabled flag merely makes hydrate unlucky rather than refused.
            && tier.cfg().restore
            // The startup warmup's prompts never touch the tier ([`Self::conv_live`]).
            && !self.warming.load(Ordering::Acquire)
            && resumed % KV_BLOCK == 0
            && (len - 1) / KV_BLOCK > resumed / KV_BLOCK
            && self.parked.len() < self.hydrate_tasks
            // `--deterministic`: only a request that runs alone, as its cold run does.
            && (!self.conv_det || self.conv_alone)
            && let Some(plan) =
                conv_tier::HydrateTask::plan(
                    tier,
                    prompt,
                    resumed,
                    KV_BLOCK,
                    self.conv_unit(),
                    state_size,
                    &conv_tier::det_salt(self.conv_det, len),
                )
        {
            let t = conv_tier::HydrateTask::start(tier, plan);
            let key = Arc::as_ptr(&t) as usize;
            self.parked.insert(key, (Arc::downgrade(&t), Vec::new()));
            *hydrate = Some(t);
        }
        // A plan's run is absolute (`[start, start + chains)`) while `resumed` is re-derived
        // every attempt: the RAM match can advance while the producer reads, so the run's
        // first blocks may already stand in the table. `ext` is the run's part memory does
        // not resume yet - counting the whole run again double-counted the prefix (and a resume past the prompt's end, see below).
        let (p_start, p_end) = match hydrate.as_ref() {
            Some(t) => {
                let p = t.plan_ref();
                (p.start, p.start + p.chains.len())
            }
            None => (0, 0),
        };
        let have = resumed / KV_BLOCK;
        let ext = p_end.saturating_sub(have.max(p_start));
        // The table holds a resumed prefix's partly filled last block too: counted as still to
        // take, a turn that fills the pool waited for a block that did not exist (#1451).
        let held = table.blocks().len();
        let mut fresh = take.saturating_sub(held + ext);
        // `on-demand` leaves the decoding sequences room to grow (0 under `reserve`).
        let mut want = fresh + self.kv_keep + ext;
        let available = |w: &Self| (w.pool.free_blocks() as usize).saturating_sub(w.reserved);
        if want > available(self) {
            // Too few blocks even without every cached chat: the running requests hold the
            // rest. Evict nothing until some of them end (#1451).
            if want > available(self) + self.evictable() {
                if hydrate.is_some() {
                    self.hydrate_abort(hydrate, false);
                    fresh = take.saturating_sub(held);
                    want = fresh + self.kv_keep;
                }
                if want > available(self) + self.evictable() && self.reserved > 0 {
                    self.unlock_prefix(own);
                    self.put_back(warm, table, resumed);
                    return Placement::Wait;
                }
            }
            let short = want.saturating_sub(available(self));
            let before = self.cached_blocks();
            if let Some(radix) = &mut self.radix {
                radix.evict(&mut self.pool, short as u32);
            }
            while want > available(self) && self.evict_warm() {}
            if want > available(self) {
                for b in self.saved.drop_tails(tail_from) {
                    self.pool.decref(b);
                }
            }
            self.log_evicted(before, "a new request's reservation");
            if want > available(self) {
                if hydrate.is_some() {
                    // Nothing fits even with the disk part given back: retire this hydrate
                    // (its producer parked at most the window cap) and place on memory alone.
                    self.hydrate_abort(hydrate, false);
                    fresh = take.saturating_sub(held);
                    want = fresh + self.kv_keep;
                }
                if want > available(self) {
                    self.unlock_prefix(own);
                    self.put_back(warm, table, resumed);
                    return Placement::Wait;
                }
            }
        }
        self.unlock_prefix(own);
        // Fill the run: upload what the producer verified, in chain order, up to this
        // step's budget, and park the pool references for the next attempt - nothing waits
        // on the engine except the uploads themselves. A dead plan (a trim race, an
        // integrity failure) aborts the extension exactly like the inline path did: the
        // blocks go back and memory's resume stands alone.
        let mut conv_state_bytes: Option<Vec<u8>> = None;
        if let Some(t) = hydrate.clone() {
            let key = Arc::as_ptr(&t) as usize;
            let tier = self.conv.clone().expect("a task is only born with a tier");
            let st = tier.stats();
            let mut ids: Vec<BlockId> = match self.parked.get_mut(&key) {
                Some((_, v)) => v.drain(..).map(BlockId).collect(),
                None => Vec::new(),
            };
            // `0` is documented as "the whole plan in one attempt" (before the producer thread
            // existed, every revive did that).
            let budget = if self.hydrate_budget == 0 {
                usize::MAX
            } else {
                self.hydrate_budget
            };
            let t0 = std::time::Instant::now();
            let d = t.take(budget);
            let take_ms = t0.elapsed().as_millis() as u64;
            let mut ok = true;
            // Where does a revival's wall go: waiting on the producer's read+verify, or in the
            // engine thread's own copies? Timed once per attempt, because the arms so far say
            // the barrier is ~13 s for four full-window rows and neither the tier's bytes on
            // disk (page-cache hits: `diskstats` reads 0 MiB/s during a storm) nor the upload
            // cadence (`--conv-disk-hydrate-budget` 256/1024 measured the same) moves it
            // (measured on an AC922).
            let uploaded_at = std::time::Instant::now();
            let mut uploaded = 0usize;
            let mut uploaded_mb = 0usize;
            if let Some(f) = d.failed {
                ok = false;
                match f {
                    conv_tier::HydrateFault::State => {
                        st.states_bad.fetch_add(1, Ordering::Relaxed);
                    }
                    conv_tier::HydrateFault::Blob => {
                        st.blobs_mismatch.fetch_add(1, Ordering::Relaxed);
                    }
                    conv_tier::HydrateFault::Gone => {}
                }
            }
            if ok {
                // Reserve the blocks first, then upload them as runs: the copies are one pass of
                // queued transfers per stage instead of ~98 synchronizes per block, which was 0.82
                // ms and 1.27 GB/s of the engine thread per block, measured on an AC922.
                let mut refs: Vec<(usize, &[u8])> = Vec::with_capacity(d.blobs.len());
                self.back_kv_host(d.blobs.len());
                for bytes in &d.blobs {
                    st.blobs_ok.fetch_add(1, Ordering::Relaxed);
                    st.bytes_hydrated
                        .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                    uploaded += 1;
                    uploaded_mb += bytes.len() >> 20;
                    let Some(b) = self.pool.allocate() else {
                        st.alloc_fails.fetch_add(1, Ordering::Relaxed);
                        ok = false;
                        break;
                    };
                    ids.push(b);
                    refs.push((b.0 as usize, bytes.as_slice()));
                }
                if ok && let Err(err) = self.exec.conv_hydrate_blocks(&refs, self.hydrate_fan) {
                    tracing::warn!("conv tier: hydrate blocks: {err}");
                    st.upload_fails.fetch_add(1, Ordering::Relaxed);
                    ok = false;
                }
            }
            if uploaded > 0 {
                tracing::info!(
                    blocks = uploaded,
                    mb = uploaded_mb,
                    upload_ms = uploaded_at.elapsed().as_millis() as u64,
                    take_ms,
                    pending = !d.done,
                    "conv tier: hydrate upload"
                );
            }
            if !ok {
                self.parked.remove(&key);
                t.abort();
                st.revive_aborts.fetch_add(1, Ordering::Relaxed);
                for b in ids {
                    self.pool.decref(b);
                }
                *hydrate = None;
            } else if !d.done {
                if let Some((_, v)) = self.parked.get_mut(&key) {
                    v.extend(ids.into_iter().map(|b| b.0));
                }
                self.put_back(warm, table, resumed);
                return Placement::Revive;
            } else if have < p_start {
                // Memory resumed *less* than the plan assumed (a warm sequence went away):
                // the run would leave a hole in the table, so it is stale. Hand the blocks
                // back and place on memory's resume alone; the next attempt re-plans from
                // the current resume point.
                for b in ids {
                    self.pool.decref(b);
                }
                self.parked.remove(&key);
                *hydrate = None;
                // Nothing of the run stands in the table now, so the prompt's whole tail is
                // still to compute: the room booked against `ext` goes back to the reservation.
                fresh = take.saturating_sub(held);
                st.states_stale.fetch_add(1, Ordering::Relaxed);
            } else {
                if d.state.is_some() {
                    st.states_ok.fetch_add(1, Ordering::Relaxed);
                }
                // The run covers blocks `[p_start, p_end)`; the table already holds the
                // prefix up to `have`, so the run's first `have - p_start` uploaded blocks are
                // duplicates. Appending them again pushed `resumed` past the prompt - the
                // panic this once caused sliced `prompt[417536..]` of a 261947-token prompt.
                let skip = have.saturating_sub(p_start).min(ids.len());
                for b in ids.drain(..skip) {
                    self.pool.decref(b);
                }
                table.extend_owned(&ids, KV_BLOCK as u32);
                resumed = p_end.max(have) * KV_BLOCK;
                // The disk state is the resume point's state only while the run is the
                // deepest thing we hold; a RAM state past `p_end` must not be rewound.
                conv_state_bytes = if p_end > have { d.state } else { None };
                st.tokens_hydrated
                    .fetch_add(ids.len() as u64 * KV_BLOCK as u64, Ordering::Relaxed);
                // A revive is a use: its blocks and state go to the head of
                // `--conv-disk-gib`'s least-recently-used order (only writes did before).
                if let (Some(tier), Some(t)) = (&self.conv, hydrate.as_ref()) {
                    tier.touch(&t.plan_ref().chains);
                }
                self.parked.remove(&key);
                *hydrate = None;
                tracing::info!(blocks = ids.len(), tokens = resumed, "conv tier: hydrated");
            }
        }
        self.reserved += fresh;
        // The prompt writes on into the tail block: into a copy of it, so the saved entry stays
        // for the same message edited (#1434), or into the block itself, and the entry goes (its
        // state is copied out below), and its reference with it.
        if let Some(s) = tail_from {
            if self.copy_tail(&mut table) {
                self.saved.spend(s);
            } else if let Some(b) = self.saved.take(s) {
                self.pool.decref(b);
            }
        }
        let (ring, kv_slot) = match warm {
            Some((w, restore)) => {
                if let Some((ckpt, at)) = restore {
                    self.exec.save_ring(w.ring, ckpt, at, true);
                    self.ring_ckpts.touch(ckpt);
                }
                // Its checkpoints past the resume point hold other tokens.
                self.ring_ckpts.truncate(w.ring, resumed);
                (w.ring, w.kv_slot)
            }
            None => self.take_ring_and_slot(),
        };

        let copied = match from {
            Some(s) => self.exec.copy_states(&[(Pool::Saved, s, Pool::Seq, slot)]),
            None => {
                self.exec.clear_slot(slot);
                Ok(())
            }
        };
        // The cold tier's state, if the run carried one, lands after the saved-slot
        // copy (it overwrites the whole region either way).
        let copied: Result<(), String> =
            copied
                .map_err(|e| e.to_string())
                .and_then(|()| match &conv_state_bytes {
                    Some(bytes) => self.exec.conv_state_restore(slot, bytes),
                    None => Ok(()),
                });
        if let Err(e) = copied {
            table.release(&mut self.pool);
            self.free_ring_and_slot(ring, kv_slot);
            self.reserved -= fresh;
            return Placement::Failed(e.to_string());
        }
        if self.state_digests && conv_state_bytes.is_some() {
            self.log_state_digest(Pool::Seq, slot, resumed, "resumed from the cold tier");
        } else if self.state_digests && from.is_some() {
            self.log_state_digest(Pool::Seq, slot, resumed, "resumed from");
        }
        // Defense in depth: a resume at or past the prompt's end would leave nothing to compute the
        // reply's first logits from, and `step` slices `prompt[n_past..]`. Resume earlier instead
        // of crashing the worker, and say so loudly: at the last whole block, or from the
        // start where a recurrent state would have to go back too (it cannot: the tokens between
        // would count twice). Inside the last block is fine: a saved reply's state (#1451).
        if resumed >= len {
            let cap = if stateless {
                (len - 1) / KV_BLOCK * KV_BLOCK
            } else {
                self.exec.clear_slot(slot);
                0
            };
            tracing::warn!(resumed, cap, "prefix cache: resume past the prompt clamped");
            table.truncate(&mut self.pool, cap as u32);
            resumed = cap;
        }
        if resumed == 0 {
            self.log_nothing_reused(prompt, matched);
        }
        Placement::Placed(Placed {
            table,
            fresh,
            matched,
            resumed,
            ring,
            kv_slot,
        })
    }

    /// Gives `table` a copy of its partly filled last block, which a saved state holds too. False
    /// (the table as it was) without a free block nobody reserved, where the pools cannot copy
    /// blocks, or with decoding groups in flight over the stages, which a copy would wait for.
    fn copy_tail(&mut self, table: &mut BlockTable) -> bool {
        let spare = self.pool.free_blocks() as usize > self.reserved + self.kv_keep;
        let Some(&from) = table.blocks().last() else {
            return false;
        };
        self.back_kv_host(1);
        if self.pipeline_groups > 1 || !spare || self.pool.allocatable() == 0 {
            return false;
        }
        let Some(to) = self.pool.allocate() else {
            return false;
        };
        match self.exec.copy_kv_blocks(&[(from.0, to.0)]) {
            Ok(true) => {
                table.replace_last(&mut self.pool, to);
                true
            }
            other => {
                if let Err(e) = other {
                    tracing::warn!(error = %e, "could not copy a cached chat's last KV block");
                }
                self.pool.decref(to);
                false
            }
        }
    }

    /// Undoes a [`Self::place`] that has to wait: the warm sequence it took over is warm again
    /// (as far as its first `resumed` tokens), or the table gives its blocks back.
    fn put_back(
        &mut self,
        warm: Option<(Warm, Option<(usize, usize)>)>,
        table: BlockTable,
        resumed: usize,
    ) {
        match warm {
            Some((mut w, _)) => {
                w.table = table;
                w.tokens.truncate(resumed);
                self.warm.push(w);
            }
            None => table.release(&mut self.pool),
        }
    }

    fn unlock_prefix(&mut self, own: Option<PrefixMatch>) {
        if let (Some(radix), Some(m)) = (&mut self.radix, own) {
            radix.unlock(&m);
        }
    }

    /// The blocks only cached chats hold: what evicting all of them frees.
    fn evictable(&self) -> usize {
        let sole = |b: &BlockId| self.pool.ref_count(*b) == 1;
        let radix = (self.radix.as_ref()).map_or(0, |r| r.evictable_blocks(&self.pool) as usize);
        let warm = (self.warm.iter())
            .flat_map(|w| w.table.blocks())
            .filter(|b| sole(b));
        radix + warm.count() + self.saved.tails().filter(sole).count()
    }

    fn cached_blocks(&self) -> usize {
        self.radix
            .as_ref()
            .map_or(0, |r| r.cached_blocks() as usize)
    }

    /// Logs an eviction of at least [`LONG_MISS`] cached tokens (`before`: the prefix cache's
    /// blocks before it).
    fn log_evicted(&self, before: usize, room_for: &str) {
        let tokens = before.saturating_sub(self.cached_blocks()) * KV_BLOCK;
        if tokens >= LONG_MISS {
            tracing::info!(
                tokens,
                room_for,
                "prefix cache: cached chats evicted, least recently used first"
            );
        }
    }

    /// Logs why a long prompt is read from its first token (#1451). `matched`: its tokens
    /// whose K/V is cached.
    fn log_nothing_reused(&self, prompt: &[u32], matched: usize) {
        if prompt.len() < LONG_MISS || self.radix.is_none() || self.warming.load(Ordering::Acquire)
        {
            return;
        }
        let state = self.saved.longest(prompt);
        let why = if state == prompt.len() && matched >= state {
            "the only saved state is after the whole prompt, which leaves no token to compute"
        } else if state > 0 {
            "a state of this chat is saved, but its K/V was evicted"
        } else if matched > 0 {
            "its start is cached, but no recurrent state is saved there"
        } else {
            "no cached prompt starts like it, or it was evicted"
        };
        tracing::info!(
            prompt_tokens = prompt.len(),
            cached_kv_tokens = matched,
            saved_state_tokens = state,
            why,
            "prefix cache: a long prompt reuses nothing"
        );
    }

    /// Ends every running sequence with error `e`: after a failed step (or `on-demand`'s
    /// state moves) their caches are unknown.
    fn fail_all<'t>(
        &mut self,
        e: &str,
        pipe: &mut pipe::Pipe<'t>,
        decoding: &mut Vec<Seq<'t>>,
        prefilling: &mut Vec<Seq<'t>>,
    ) {
        tracing::error!(error = %e, "batch step failed");
        // Saved states the step booked but never copied, and the tier's snapshots of them.
        self.conv_saves.clear();
        for b in self.saved.drop_pending() {
            self.pool.decref(b);
        }
        if self.pipeline_groups > 1 {
            self.exec.pipe_abort();
        }
        let grouped = pipe.take_all();
        for mut seq in decoding
            .drain(..)
            .chain(prefilling.drain(..))
            .chain(grouped)
        {
            seq.active.fail(&mut self.outbox, e.to_string());
            // A failed step leaves its cache unknown.
            self.release_as(&mut seq, false);
        }
    }

    fn pool_blocks(&self) -> usize {
        self.kv_closed.unwrap_or_else(|| self.exec.kv_blocks())
    }

    /// Before `need` more blocks are taken, with a KV host tier behind few blocks in VRAM: moves
    /// cached chats' blocks to the tier until VRAM has them. A chat that only waits for its next
    /// turn would keep the running ones from it.
    fn kv_to_host(&mut self, need: usize) {
        if !self.kv_moves || need <= self.pool.free_fast_blocks() as usize {
            return;
        }
        let Some(radix) = &mut self.radix else { return };
        let t = Instant::now();
        let from = radix.held_below(&self.pool, self.pool.fast_blocks());
        // Some more than asked, so that not every chat's step moves a few.
        let short = need - self.pool.free_fast_blocks() as usize;
        let n = from.len().min(short.max(KV_MOVE_LEAST));
        if n == 0 {
            return;
        }
        self.back_kv_host(self.pool.free_fast_blocks() as usize + n);
        let Some(radix) = &mut self.radix else { return };
        let pairs: Vec<(u32, u32)> = (from.iter().zip(self.pool.slow_free()))
            .take(n)
            .map(|(a, b)| (a.0, b))
            .collect();
        if pairs.is_empty() {
            return;
        }
        match self.exec.copy_kv_blocks(&pairs) {
            Ok(true) => {}
            Ok(false) => {
                self.kv_moves = false;
                return;
            }
            Err(e) => {
                tracing::warn!(error = %e, "could not move a cached chat to system memory");
                return;
            }
        }
        let map = (pairs.iter())
            .map(|&(a, b)| (BlockId(a), BlockId(b)))
            .collect();
        radix.rename(&map);
        for (a, b) in map {
            let taken = self.pool.take_slow(b);
            debug_assert!(taken, "a free block of the host tier");
            self.pool.decref(a);
        }
        tracing::debug!(
            ms = t.elapsed().as_secs_f64() * 1e3,
            tokens = pairs.len() * KV_BLOCK,
            "KV cache: cached chats moved to system memory, off the running ones' VRAM"
        );
    }

    /// Whether the KV pools' lent tail has blocks the pool does not hand out: not mapped, or mapped but
    /// held back since [`Self::kv_tail_to_tier`], until [`Self::kv_shrink`] takes them.
    fn kv_tail_left(&self) -> bool {
        (self.kv_lend.as_ref()).is_some_and(|l| !l.full() || self.kv_held_back(l))
    }

    fn kv_held_back(&self, l: &kv_vmm::KvLend) -> bool {
        l.tiered && (self.pool.fast_blocks() as usize) < l.mapped
    }

    /// Whether the lent tail beside a KV host tier is mapped only as far as the chats need.
    fn kv_parts(&self) -> bool {
        !self.kv_tier && (self.kv_lend.as_ref()).is_some_and(|l| l.tiered && l.shape().1)
    }

    /// The blocks the lent tail may be mapped up to, where index keys take the expert cache's VRAM
    /// as chats come: beside it the chats on it, which move to system memory when it goes, and
    /// `ahead` more blocks there still find theirs.
    /// Without that the host tier stopped growing, and the other long chats were read again each
    /// turn. `None`: all of it.
    fn kv_tail_cap(&self, ahead: usize) -> Option<usize> {
        let lend = self.kv_lend.as_ref().filter(|_| self.kv_tail_parts)?;
        let room = self.exec.kv_tail_room(lend.key_blocks(ahead));
        Some(lend.blocks_within(&self.exec, &room))
    }

    /// Before `prompt` is placed while nobody else runs: moves the chats cached on the lent end of the
    /// blocks in VRAM to the host tier, where the prompt needs none of them ([`kv_vmm::leaves_tail`]).
    /// Else it takes blocks there, as the long chat fills the kept ones too, and the expert cache
    /// misses that VRAM for its whole reply. The next [`Self::kv_shrink`] gives it back.
    fn kv_leave_tail(&mut self, prompt: &[u32]) {
        let Some((keep, end)) =
            (self.kv_lend.as_ref().filter(|l| l.tiered && l.grown)).map(|l| (l.keep, l.n_blocks))
        else {
            return;
        };
        if self.kv_others.0 || self.radix.is_none() {
            return;
        }
        // Chats came since it was mapped: the next index keys would not get their VRAM.
        let mapped = self.kv_lend.as_ref().map_or(0, |l| l.mapped);
        if self.kv_tail_cap(0).is_some_and(|cap| cap < mapped) {
            self.kv_tail_to_tier(keep as u32..end as u32);
            self.kv_shrink(&[]);
            return;
        }
        let Some(radix) = &mut self.radix else {
            return;
        };
        // Locked, so that making room does not move it.
        let m = radix.match_prefix(prompt);
        let tail = keep as u32..end as u32;
        let own = m.blocks.iter().filter(|b| tail.contains(&b.0)).count();
        let near = m.blocks.iter().filter(|b| b.0 < tail.start).count();
        let want = prompt.len().div_ceil(KV_BLOCK) + KV_MOVE_LEAST;
        if kv_vmm::leaves_tail(own, want, keep) {
            self.kv_tail_to_tier(tail);
            self.kv_to_host(want.saturating_sub(near));
        }
        if let Some(radix) = &mut self.radix {
            radix.unlock(&m);
        }
    }

    /// Before [`Self::kv_to_vram`] looks for room: maps the lent end of the blocks in VRAM for a
    /// chat in system memory that the kept ones have no room for, where it would read or write
    /// slowly from there: with dense attention, with a long prompt still to read, or alone (sparse
    /// attention wrote 11 to 22% slower at 100K from system memory on one L40S). Not where it
    /// would wait for the running ones all the same.
    fn kv_tail_for(&mut self, prompt: &[u32]) {
        let Some(end) = (self
            .kv_lend
            .as_ref()
            .filter(|l| l.tiered && self.kv_tail_left()))
        .map(|l| l.n_blocks) else {
            return;
        };
        let (fast, Some(radix)) = (self.pool.fast_blocks(), &mut self.radix) else {
            return;
        };
        let m = radix.match_prefix(prompt);
        let near = m.blocks.iter().filter(|b| b.0 < fast).count();
        let far = m.blocks.len() - near;
        let want = (prompt.len().div_ceil(KV_BLOCK) + KV_MOVE_LEAST).saturating_sub(near);
        let room = self.pool.free_fast_blocks() as usize + radix.held_below(&self.pool, fast).len();
        radix.unlock(&m);
        let (others, ahead) = self.kv_others;
        let unread = prompt.len() - m.num_tokens as usize;
        let slow = self.kv_top == 0 || unread >= self.long.min_tokens.max(1);
        let room = room.saturating_sub(ahead);
        let most = self
            .kv_tail_cap(self.max_ctx.div_ceil(KV_BLOCK))
            .map_or(end, |cap| cap.max(fast as usize));
        let fits = !others && slow || want <= room + (most - fast as usize);
        if far > 0
            && (slow || !others)
            && want > room
            && fits
            && let Err(e) = self.kv_make_room(want, false)
        {
            tracing::warn!(error = %e, "a cached chat is read from system memory");
        }
    }

    /// Before `prompt` is placed: moves what a cached chat has of it in system memory to VRAM,
    /// and other cached chats out of there for it ([`kv_split::come_back`]). False: it waits for
    /// the running ones' VRAM.
    fn kv_to_vram(&mut self, prompt: &[u32]) -> bool {
        if !self.kv_moves {
            return true;
        }
        if self.radix.is_none() {
            return true;
        }
        self.kv_leave_tail(prompt);
        self.kv_tail_for(prompt);
        let Some(radix) = &mut self.radix else {
            return true;
        };
        let t = Instant::now();
        let fast = self.pool.fast_blocks();
        // Locked, so that making room does not move it.
        let m = radix.match_prefix(prompt);
        let far: Vec<BlockId> = (m.blocks.iter().copied())
            .filter(|&b| b.0 >= fast && self.pool.ref_count(b) == 1)
            .collect();
        let near = m.blocks.iter().filter(|b| b.0 < fast).count();
        // The reply's first tokens too.
        let want = (prompt.len().div_ceil(KV_BLOCK) + KV_MOVE_LEAST).saturating_sub(near);
        let idle = radix.held_below(&self.pool, fast).len();
        let (others, ahead) = self.kv_others;
        let room = (self.pool.free_fast_blocks() as usize + idle).saturating_sub(ahead);
        // What it has in VRAM already takes its part of it.
        let alone = (fast as usize).saturating_sub(near);
        let come = kv_split::come_back(want, far.len(), room, alone, others, self.kv_top);
        // In rounds: with little free in system memory, what comes back makes the room there for
        // the next chats to leave VRAM.
        let n = come.unwrap_or(0);
        let mut moved = 0;
        if n > self.pool.free_fast_blocks() as usize && self.kv_top == 0 {
            // A full cache: the longest unused chat goes, as it would without system memory.
            self.back_kv_host(n);
            let slow = (self.pool.allocatable() - self.pool.free_fast_blocks()) as usize;
            let short = (4 * KV_MOVE_LEAST).min(n).saturating_sub(slow);
            if let Some(radix) = self.radix.as_mut().filter(|_| short > 0) {
                radix.evict(&mut self.pool, short as u32);
            }
        }
        while moved < n {
            let free = self.pool.free_fast_blocks() as usize;
            if free < n - moved {
                self.kv_to_host(n - moved);
            }
            let pairs: Vec<(u32, u32)> = (far[moved..n].iter())
                .zip(self.pool.fast_free())
                .map(|(a, b)| (a.0, b))
                .collect();
            // Not block by block: the rest is read where it is.
            if pairs.len() < KV_MOVE_LEAST.min(n - moved) {
                break;
            }
            match self.exec.copy_kv_blocks(&pairs) {
                Ok(true) => {}
                Ok(false) => {
                    self.kv_moves = false;
                    break;
                }
                Err(e) => {
                    tracing::warn!(error = %e, "could not move a cached chat back to VRAM");
                    break;
                }
            }
            let map = (pairs.iter())
                .map(|&(a, b)| (BlockId(a), BlockId(b)))
                .collect();
            if let Some(radix) = &mut self.radix {
                radix.rename(&map);
            }
            for (a, b) in map {
                let taken = self.pool.take_fast(b);
                debug_assert!(taken, "a free block in VRAM");
                self.pool.decref(a);
            }
            moved += pairs.len();
        }
        if n > 0 {
            tracing::debug!(
                ms = t.elapsed().as_secs_f64() * 1e3,
                tokens = moved * KV_BLOCK,
                left = (far.len() - moved) * KV_BLOCK,
                "KV cache: a chat that goes on moved back to VRAM"
            );
        }
        if let Some(radix) = &mut self.radix {
            radix.unlock(&m);
        }
        come.is_some()
    }

    /// Before `need` more blocks are taken: pins as much more of a KV host tier that grows
    /// ([`host_tier::Growing`]) as they take. Without the memory for it the pool stays as large
    /// as it is: the cached chats give their blocks back then, and new requests wait.
    fn back_kv_host(&mut self, need: usize) {
        let free = self.pool.allocatable() as usize;
        if self.kv_host.is_none() || need <= free {
            return;
        }
        self.reopen_kv(need - free);
        let Some(tier) = self.kv_host.as_ref().filter(|_| self.kv_closed.is_none()) else {
            return;
        };
        let (have, t) = (self.exec.kv_backed_blocks(), Instant::now());
        let to = self.pool.limit_for(need as u32) as usize;
        // Whole pieces are pinned: what they take, not the blocks asked for.
        let more = (self.exec.kv_backed_upto(to)).saturating_sub(self.pool.slow_limit() as usize);
        let short = tier.short(more, host_tier::own_file_pages(), host_tier::node_memory);
        // What the driver refused, or VRAM for index keys, is not there a second later.
        let again = std::time::Duration::from_secs(if short.is_some() { 0 } else { 60 });
        let tried = short.is_none();
        let pinned = match short {
            Some((node, m)) => Err(format!(
                "node {node} has {:.1} GiB free, {:.1} GiB of it page cache",
                m.free as f64 / (1u64 << 30) as f64,
                m.cache as f64 / (1u64 << 30) as f64,
            )),
            None => self.exec.back_kv_host(to),
        };
        let backed = self.exec.kv_backed_blocks();
        #[cfg(test)]
        let (pinned, backed) = match self.faults.tier_part.lock().unwrap().take() {
            Some(blocks) => (Err("a test's piece".to_string()), blocks as usize),
            None => (pinned, backed),
        };
        if tried {
            // The pieces before one that failed have their memory.
            self.pool.set_slow_limit(backed as u32);
        }
        if pinned.is_ok() {
            tracing::debug!(
                ms = t.elapsed().as_secs_f64() * 1e3,
                tokens = (backed - have) * KV_BLOCK,
                pinned_tokens = backed * KV_BLOCK,
                "KV host tier: pinned more memory for the chats"
            );
        }
        if let Err(e) = &pinned {
            let blocks = self.pool.close_past_limit();
            tracing::warn!(
                kv_tokens = blocks as usize * KV_BLOCK,
                planned_tokens = self.exec.kv_blocks() * KV_BLOCK,
                "KV host tier: no more memory for it ({e}): the KV cache stays at kv_tokens until \
                 there is; the least recently used chats are read again"
            );
            self.kv_closed = Some(blocks as usize);
            self.kv_closed_at = Instant::now() + again;
            if let Ok(mut s) = self.stats.lock() {
                s.kv_blocks_total = blocks;
            }
        }
        if pinned.is_ok() && backed == self.exec.kv_blocks() {
            self.kv_host = None;
        }
    }

    /// Before a request that needs `need` blocks more than the cache has, one that waited to be
    /// read again, and a sequence that needs `need` more than are free: a KV host tier that found
    /// no memory to grow ([`Self::back_kv_host`]) may grow again once the host has it, looked at
    /// once a second. Not for less than [`KV_REOPEN_LEAST`], or it would end and start over with
    /// every few blocks.
    fn reopen_kv(&mut self, need: usize) {
        #[cfg(test)]
        if let Some(blocks) = self.faults.tier_ends.lock().unwrap().take() {
            let all = self.exec.kv_blocks() as u32;
            // Behind a lent tail where there is one.
            let lend = self.kv_lend.as_ref().filter(|l| l.tiered);
            let fast = lend.map_or(blocks, |l| l.n_blocks as u32);
            self.pool = BlockPool::with_fast(all, KV_BLOCK as u32, fast);
            self.pool.set_slow_limit(blocks);
            if let Some(l) = lend {
                hand_out_mapped(&mut self.pool, l);
            }
            let node = crate::residency::fallback::NO_NODE;
            // With a part to come the check finds the memory, and the driver refuses it.
            let part = self.faults.tier_part.lock().unwrap().is_some();
            let needs = if part { vec![] } else { vec![(node, u64::MAX)] };
            self.kv_host = Some(host_tier::Growing(needs));
        }
        let (Some(tier), Some(closed)) = (&self.kv_host, self.kv_closed) else {
            return;
        };
        #[cfg(test)]
        let back = self.faults.tier_back.swap(false, Ordering::Relaxed);
        #[cfg(not(test))]
        let back = false;
        if !back && self.kv_closed_at.elapsed().as_secs() < 1 {
            return;
        }
        self.kv_closed_at = Instant::now();
        let more = need
            .max(KV_REOPEN_LEAST)
            .min(self.exec.kv_blocks().saturating_sub(closed));
        let more = (self.exec.kv_backed_upto(closed + more))
            .saturating_sub(closed)
            .max(1);
        let short = tier.short(more, host_tier::own_file_pages(), host_tier::node_memory);
        if !back && short.is_some() {
            return;
        }
        #[cfg(test)]
        if back {
            self.kv_host = Some(host_tier::Growing(Vec::new()));
        }
        self.pool.open_past_limit();
        self.kv_closed = None;
        let blocks = self.exec.kv_blocks();
        if let Ok(mut s) = self.stats.lock() {
            s.kv_blocks_total = blocks as u32;
        }
        tracing::info!(
            kv_tokens = blocks * KV_BLOCK,
            "KV host tier: there is memory for it again"
        );
    }

    /// The warm sequence ([`Warm`]) to resume `prompt` from: its index, the tokens resumed
    /// (the longest common prefix, leaving one prompt token to compute) and, when its ring
    /// comes back from a checkpoint ([`RingCheckpoints`]), that copy's slot and length.
    ///
    /// A warm sequence that would keep less than half its tokens is left alone: a request that
    /// shares only a template's first tokens with a chat (a title or follow-up request, another
    /// chat) would otherwise take the chat's cache over and cut it down to those tokens. It gets
    /// a free ring and KV slot. Without one, a prompt that shares less than
    /// [`SHARED_WORTH_TAKING`] gets those of the least recently finished sequence, the only one
    /// it may cut: that one goes anyway (#1471). One that shares more (a long chat with an early
    /// message edited) resumes there. Not with checkpoints off (`--ring-checkpoints 0`).
    fn warm_match(&self, prompt: &[u32]) -> Option<WarmMatch> {
        let ring = self.exec.kv_ring();
        let holds = |m: usize, end: usize| self.ring_holds(m, end);
        let guard = !self.ring_ckpts.is_single();
        let spare = self.spare_ring_and_slot();
        // The one a new sequence would evict without a spare ring and slot.
        let goes = self.oldest_warm();
        let mut best: Option<WarmMatch> = None;
        for (i, w) in self.warm.iter().enumerate() {
            let common = (w.tokens.iter().zip(prompt))
                .take_while(|(a, b)| a == b)
                .count();
            let m = common.min(prompt.len().saturating_sub(1));
            let got = if holds(m, w.written) {
                Some((m, None))
            } else if ring.is_some() {
                (self.ring_ckpts.best(w.ring, m, holds)).map(|(m, at, slot)| (m, Some((slot, at))))
            } else {
                None
            };
            // A prompt sharing little of a warm sequence (a side request sharing the chat
            // template or a system prompt) takes another ring and slot rather than this
            // sequence's cache; one that covers its whole last prompt (the same question again)
            // resumes it.
            let little = 2 * m < w.tokens.len() && m + 1 < w.prompt;
            let steals = |resumed| guard && little && leaves_alone(resumed, spare, goes == Some(i));
            if let Some((m, restore)) = got
                && m > 0
                && !steals(m)
                && best.is_none_or(|b| m > b.1)
            {
                best = Some((i, m, restore));
            }
        }
        best
    }

    /// Whether a ring written up to position `end` still holds the window a token at `m`
    /// reads (each position overwrites the one `positions` before it; a step's drafts run
    /// ahead). Always without rings.
    fn ring_holds(&self, m: usize, end: usize) -> bool {
        (self.exec.kv_ring())
            .is_none_or(|r| m + r.positions() >= end + self.ring_window + self.spec_k + 2)
    }

    /// Whether a new sequence would get a free ring and KV slot without evicting a warm one.
    fn spare_ring_and_slot(&self) -> bool {
        let rings = self.exec.kv_ring().is_some();
        let slots = self.pool.slot_blocks() > 0;
        !(rings && self.free_rings.is_empty()) && !(slots && self.free_kv_slots.is_empty())
    }

    /// Saves ring `ring` as it is after `at` tokens in a checkpoint slot.
    fn save_checkpoint(&mut self, ring: usize, at: usize) {
        if let Some(slot) = self.ring_ckpts.store(ring, at) {
            self.exec.save_ring(ring, slot, at, false);
        }
    }

    /// `--ring-checkpoint-log`: why `prompt` resumed nothing from the warm sequences: per warm
    /// sequence, the tokens it shares and its ring's checkpoints.
    fn log_warm_miss(&self, prompt: &[u32]) {
        for w in &self.warm {
            let common = (w.tokens.iter().zip(prompt))
                .take_while(|(a, b)| a == b)
                .count();
            let ckpts: Vec<usize> = self.ring_ckpts.of(w.ring).iter().map(|c| c.0).collect();
            tracing::info!(
                prompt_tokens = prompt.len(),
                warm_tokens = w.tokens.len(),
                common,
                written = w.written,
                checkpoints = ?ckpts,
                "prefix cache: no warm resume"
            );
        }
    }

    /// Writes the dashboard's slots view ([`super::slot_board`]) when the sequences changed
    /// (one admitted, finished, moved to decoding or evicted), and while a dashboard is attached
    /// every [`super::slot_board::REFRESH`] for the token counts. Otherwise a compare of a few
    /// counters.
    fn publish_slots(
        &mut self,
        prefilling: &[Seq<'_>],
        decoding: &[Seq<'_>],
        pipe: &pipe::Pipe<'_>,
    ) {
        use super::slot_board::{Entry, REFRESH, SlotState};
        let sig = [
            self.next_id as usize,
            self.warm_stamp as usize,
            self.warm.len(),
            prefilling.len(),
            decoding.len() + pipe.len(),
        ];
        if sig == self.board_sig
            && !(crate::dashboard::hub::wanted() && self.board_at.elapsed() >= REFRESH)
        {
            return;
        }
        self.board_sig = sig;
        self.board_at = Instant::now();
        let rings = self.exec.kv_ring().is_some();
        let slots = self.pool.slot_blocks() > 0;
        let place = |ring: usize, kv_slot: u32| {
            if slots {
                Some(kv_slot)
            } else if rings {
                Some(ring as u32)
            } else {
                None
            }
        };
        let running = |seq: &Seq<'_>, state| Entry {
            key: seq.id + 1,
            fixed: place(seq.ring, seq.kv_slot),
            state,
            request: seq.request,
            context: seq.n_past as u32,
            prompt: seq.prompt.len() as u32,
            generated: seq.active.generated,
            ring: rings.then_some(seq.ring as u32),
            kv_slot: slots.then_some(seq.kv_slot),
            finished: None,
        };
        let mut entries: Vec<Entry> = Vec::with_capacity(self.max_seqs);
        entries.extend(prefilling.iter().map(|q| running(q, SlotState::Prefill)));
        entries.extend(
            decoding
                .iter()
                .chain(pipe.seqs())
                .map(|q| running(q, SlotState::Decode)),
        );
        entries.extend(self.warm.iter().map(|w| Entry {
            key: w.seq + 1,
            fixed: place(w.ring, w.kv_slot),
            state: SlotState::Warm,
            request: w.request,
            context: w.tokens.len() as u32,
            prompt: w.prompt as u32,
            generated: w.tokens.len().saturating_sub(w.prompt) as u32,
            ring: rings.then_some(w.ring as u32),
            kv_slot: slots.then_some(w.kv_slot),
            finished: Some(w.finished),
        }));
        self.board.publish(&entries);
    }

    /// The least recently finished warm sequence's index.
    fn oldest_warm(&self) -> Option<usize> {
        (0..self.warm.len()).min_by_key(|&i| self.warm[i].stamp)
    }

    /// Drops the least recently finished warm sequence: its blocks, ring and slot are free
    /// again. False when there is none.
    fn evict_warm(&mut self) -> bool {
        let Some(i) = self.oldest_warm() else {
            return false;
        };
        let w = self.warm.swap_remove(i);
        w.table.release(&mut self.pool);
        self.free_ring_and_slot(w.ring, w.kv_slot);
        true
    }

    /// A free ring and KV slot (0 without), a warm sequence's if none is free: at most
    /// max_seqs sequences are admitted, one ring and slot each.
    fn take_ring_and_slot(&mut self) -> (usize, u32) {
        let rings = self.exec.kv_ring().is_some();
        let slots = self.pool.slot_blocks() > 0;
        while ((rings && self.free_rings.is_empty()) || (slots && self.free_kv_slots.is_empty()))
            && self.evict_warm()
        {}
        (
            if rings {
                // The lowest free ring: a decode state that spills keeps its VRAM for the
                // first rings (`residency::ring_plan`), so a few users read theirs from VRAM.
                let i = (0..self.free_rings.len())
                    .min_by_key(|&i| self.free_rings[i])
                    .expect("a free ring per admitted sequence");
                self.free_rings.swap_remove(i)
            } else {
                0
            },
            if slots {
                // The lowest free slot too: a step's graph reads its sequences' slots in place,
                // so their slots are part of its shape (#1361). Freed slots taken last-in
                // first-out gave every burst of requests a new order of slots and with it new
                // verify, draft and decode graphs on a meta device (~20 ms of host time each,
                // the GPUs idle); lowest first, a burst finds the slots, and the graphs, of
                // the one before. Where a sequence's keys live never changes its outputs.
                let i = (0..self.free_kv_slots.len())
                    .min_by_key(|&i| self.free_kv_slots[i])
                    .expect("a free KV slot per admitted sequence");
                // In order: the backing's trims take the least recently freed first.
                self.free_kv_slots.remove(i)
            } else {
                0
            },
        )
    }

    fn free_ring_and_slot(&mut self, ring: usize, kv_slot: u32) {
        if self.exec.kv_ring().is_some() {
            self.ring_ckpts.clear(ring);
            self.free_rings.push(ring);
        }
        if self.pool.slot_blocks() > 0 {
            self.free_kv_slots.push(kv_slot);
            // Shared VRAM goes back at once, for the slots that run (#1159).
            if self.slot_backing.as_ref().is_some_and(|b| b.lends()) {
                match self.exec.trim_kv_slot(kv_slot as usize) {
                    Ok(()) => {
                        if let Some(b) = &mut self.slot_backing {
                            b.trimmed(kv_slot);
                        }
                    }
                    Err(e) => tracing::error!(kv_slot, "cannot give back a KV slot: {e}"),
                }
            }
        }
    }

    /// Whether a sequence's whole state is its KV cache (no recurrent layers): prefix caching
    /// then resumes at any cached block boundary, with no saved state.
    fn stateless(&self) -> bool {
        let hp = self.exec.hp();
        !hp.has_slot_state()
    }

    /// Backs slot `slot`'s first `blocks` blocks where its host tier is backed as it fills
    /// ([`slot_backing`]), idle slots giving back their room first if needed; where the slots
    /// share VRAM, as many of them in it as it has, warm slots' moved out if needed.
    fn back_slot(&mut self, slot: u32, blocks: usize) -> Result<(), String> {
        self.note_unlent();
        let Some(b) = &self.slot_backing else {
            return Ok(());
        };
        let mut warm: Vec<(u64, u32)> = self.warm.iter().map(|w| (w.stamp, w.kv_slot)).collect();
        warm.sort_unstable();
        let warm: Vec<u32> = warm.into_iter().map(|w| w.1).collect();
        let Some(plan) = b.plan(slot, blocks, &self.free_kv_slots, &warm)? else {
            return Ok(());
        };
        for &s in &plan.trim {
            self.exec.trim_kv_slot(s as usize)?;
            if let Some(b) = &mut self.slot_backing {
                b.trimmed(s);
            }
        }
        for &(w, keep) in &plan.demote {
            let Some(b) = &mut self.slot_backing else {
                break;
            };
            let (to, _) = b.held(w);
            let moved = (self.exec).back_kv_slot(w as usize, to * KV_BLOCK, keep * KV_BLOCK);
            match &moved {
                Ok(()) => b.backed(w, to, keep),
                Err(_) => b.half_moved(w, keep),
            }
            moved?;
        }
        self.exec
            .back_kv_slot(slot as usize, plan.to * KV_BLOCK, plan.lent * KV_BLOCK)?;
        if let Some(b) = &mut self.slot_backing {
            b.backed(slot, plan.to, plan.lent);
        }
        Ok(())
    }

    /// Before a step that runs images ending at `depths` tokens of their chats (longer than a
    /// prompt step; beside other prompt chunks: `others`): the slots' shared VRAM gives up what
    /// its buffers need past the room planned for them (#1488), warm slots' blocks first. They
    /// go on in the host tier, the same rows. [`Self::take_step_room_back`] ends it.
    fn make_image_room(&mut self, depths: &[usize], others: bool) -> Result<(), String> {
        let extra = self.step_room.map_or(0, |r| r.extra(depths, others));
        let Some((less, gone)) = self.borrow_for_steps(extra, &[])? else {
            return Ok(());
        };
        tracing::info!(
            image_ends_at = ?depths,
            extra_mib = extra >> 20,
            given_tokens = gone * KV_BLOCK,
            shared_device_tokens = self.exec.kv_slot_lend() * KV_BLOCK,
            "an image deep in a chat: the chats' history gave up GPU memory for its step"
        );
        if gone < less {
            tracing::warn!(
                short_tokens = (less - gone) * KV_BLOCK,
                "the chats' history has no more GPU memory to give up for this image's step: what \
                 is short goes to host memory (slower)"
            );
        }
        Ok(())
    }

    /// Takes from the slots' shared VRAM what is short of `extra` bytes per GPU past the step
    /// buffers' plan, `first`'s blocks before the others': the blocks asked for and given.
    /// `None`: nothing is short, or nothing is shared.
    fn borrow_for_steps(
        &mut self,
        extra: usize,
        first: &[u32],
    ) -> Result<Option<(usize, usize)>, String> {
        let (Some(room), Some(b)) = (self.step_room, &self.slot_backing) else {
            return Ok(None);
        };
        let bytes = self.shared_chunk_bytes();
        let chunks = room.chunks(extra, bytes);
        if !b.lends() || chunks == 0 {
            return Ok(None);
        }
        let less = chunks * LAZY_CHUNK_BLOCKS;
        let gone = self.give_up_shared(less, first)?;
        if let Some(room) = &mut self.step_room {
            room.given += gone / LAZY_CHUNK_BLOCKS * bytes;
        }
        self.tell_steps_room();
        Ok(Some((less, gone)))
    }

    /// Whether `s` is a prompt whose next steps read more of its chat than the planned step
    /// buffers hold a copy of (#1409).
    fn copies_far(&self, s: &Seq<'_>) -> bool {
        let next = (s.n_past + self.max_batch_tokens).min(s.prompt.len());
        (self.step_room.and_then(|r| r.copies)).is_some_and(|c| next > c.upto)
    }

    /// Before a step of `chunks` (index into `prefilling`, tokens): a prompt that reads further
    /// back than the planned step buffers hold a copy of borrows the rest from the slots' shared
    /// VRAM (#1409), its own blocks first, so that flash attention does not read the host part
    /// over the link once per tile of its rows. As much as its span takes now, more as it grows;
    /// [`Self::take_step_room_back`] ends it. The same bits either way: a copy.
    fn make_copy_room(&mut self, prefilling: &[Seq<'_>], chunks: &[(usize, usize)], image: bool) {
        let Some(c) = (self.step_room.and_then(|r| r.copies)).filter(|_| !chunks.is_empty()) else {
            return;
        };
        let (rows, from, _) = self.exec.kv_slot_stage();
        let far = (chunks.iter())
            .filter(|&&(i, len)| {
                len >= rows && prefilling[i].n_past + len > c.upto && !image && rows > 0
            })
            .map(|&(i, len)| {
                let s = &prefilling[i];
                // With the chunk after it, whose graph may be built during this step.
                let end = (s.n_past + len + self.max_batch_tokens).min(s.prompt.len());
                (end.next_multiple_of(COPY_STEP), s.kv_slot)
            })
            .max();
        let Some((want, slot)) = far else {
            self.exec.set_kv_slot_stage(rows, from, c.upto);
            return;
        };
        match self.borrow_for_steps(c.extra(want), &[slot]) {
            Ok(Some((_, gone))) if gone > 0 => tracing::info!(
                span_tokens = want,
                given_tokens = gone * KV_BLOCK,
                shared_device_tokens = self.exec.kv_slot_lend() * KV_BLOCK,
                "a long prompt: the chats' history lent GPU memory for its steps' copies"
            ),
            Ok(_) => {}
            // It reads on without: slower, the same bits.
            Err(e) => tracing::warn!("no GPU memory from the history for a long prompt: {e}"),
        }
        let given = self.step_room.map_or(0, |r| r.given);
        let upto = c.reach(want, given, COPY_STEP);
        self.exec.set_kv_slot_stage(rows, from, upto);
    }

    /// Between steps, once no prompt with an image or past the planned copies is being read: the
    /// step buffer it grew is dropped (the next prompt or verify step allocates its own again),
    /// and the slots' shared VRAM has back what [`Self::make_image_room`] (#1488) and
    /// [`Self::make_copy_room`] (#1409) took.
    fn take_step_room_back(&mut self) {
        let given = self.step_room.map_or(0, |r| r.given);
        let before = self.before_image;
        if before.is_none() && given == 0 {
            return;
        }
        if !image_room::drops_steps(before, self.exec.compute_bytes_all(), given) {
            self.before_image = None;
            return;
        }
        if self
            .drop_failed
            .is_some_and(|t| t.elapsed() < image_room::RETRY)
        {
            return;
        }
        if let Some(c) = self.step_room.and_then(|r| r.copies) {
            let (rows, from, _) = self.exec.kv_slot_stage();
            self.exec.set_kv_slot_stage(rows, from, c.upto);
        }
        let t = Instant::now();
        let freed = match self.exec.drop_prompt_steps() {
            Ok(freed) => freed,
            // Tried again until it works: nothing of an image stays in VRAM.
            Err(e) => {
                if self.drop_failed.replace(t).is_none() {
                    tracing::error!(
                        "a long prompt's or an image's step buffer stays, tried again: {e}"
                    );
                }
                return;
            }
        };
        self.before_image = None;
        self.drop_failed = None;
        let Some(room) = self.step_room.filter(|r| r.given > 0) else {
            self.tell_steps_room();
            return tracing::info!(
                freed_mib = freed >> 20,
                ms = t.elapsed().as_secs_f64() * 1e3,
                "the image's step is over: its step buffers are freed"
            );
        };
        let chunk = self.shared_chunk_bytes();
        let free = (self.step_gpus.iter()).map(|d| d.memory().0).min();
        let held = self.exec.compute_bytes(0);
        let back = room.back(free.unwrap_or(0), held, self.max_batch_tokens, chunk);
        let added = self.exec.lend_kv_slots_more(back * LAZY_CHUNK_BLOCKS);
        if let Some(b) = &mut self.slot_backing {
            b.grown(added);
        }
        // What does not fit yet is tried again every `image_room::RETRY` ([`Self::serve_images`]).
        self.image_chunks += room.given / chunk - added / LAZY_CHUNK_BLOCKS;
        if let Some(room) = &mut self.step_room {
            room.given = 0;
        }
        self.tell_steps_room();
        tracing::info!(
            freed_mib = freed >> 20,
            back_tokens = added * KV_BLOCK,
            shared_device_tokens = self.exec.kv_slot_lend() * KV_BLOCK,
            ms = t.elapsed().as_secs_f64() * 1e3,
            "the long prompt or image is read: the chats' history has its GPU memory back"
        );
    }

    /// Bytes per GPU of one chunk of the slots' shared VRAM.
    fn shared_chunk_bytes(&self) -> usize {
        (LAZY_CHUNK_BLOCKS * self.exec.kv_block_bytes() / self.step_gpus.len().max(1)).max(1)
    }

    /// The slots' shared VRAM gives up to `less` blocks back to the GPUs, `first`'s and warm
    /// slots' first; their rows go on in the host tier. The blocks given up.
    fn give_up_shared(&mut self, less: usize, first: &[u32]) -> Result<usize, String> {
        self.note_unlent();
        if self.slot_backing.is_none() {
            return Ok(0);
        }
        let mut warm: Vec<(u64, u32)> = self.warm.iter().map(|w| (w.stamp, w.kv_slot)).collect();
        warm.sort_unstable();
        let warm: Vec<u32> = (first.iter().copied())
            .chain(warm.into_iter().map(|w| w.1))
            .collect();
        let Some(b) = &mut self.slot_backing else {
            return Ok(0);
        };
        // Failed part-way: the chunks stay the slot's and the move is tried again
        // ([`Self::settle_slots`], or the next image's). No row is lost, and what is not mapped
        // is before the next step ([`Executor::mend_kv_slots`]).
        let exec = &self.exec;
        let moved = b.give_up(less, &warm, |slot, to, keep| {
            exec.back_kv_slot(slot as usize, to * KV_BLOCK, keep * KV_BLOCK)
        });
        // Also what slots gave up before one failed: it comes back with the rest.
        let gone = self.exec.unlend_kv_slots(less.min(b.spare()));
        b.shrunk(gone);
        match moved {
            Err(e) if gone == 0 => return Err(e),
            Err(e) => tracing::warn!(
                given_tokens = gone * KV_BLOCK,
                asked_tokens = less * KV_BLOCK,
                "the chats' history gave up less GPU memory than asked: {e}"
            ),
            Ok(()) => {}
        }
        Ok(gone)
    }

    /// With no image that needs their VRAM: slots whose move to the host tier failed part-way
    /// have their shared VRAM back whole, so none reads rows over the link that it has VRAM for.
    fn settle_slots(&mut self, idle: bool) {
        let half = self.slot_backing.as_ref().and_then(|b| b.half());
        if half.is_none() && !self.exec.kv_slots_torn() {
            return;
        }
        let since = self.settle_retry.map(|t| t.elapsed());
        if !image_room::tries_again(1, idle, since) {
            return;
        }
        self.settle_retry = Some(Instant::now());
        let (Some(slot), Some(b)) = (half, &mut self.slot_backing) else {
            // A slot given back whose range is not whole.
            if let Err(e) = self.exec.mend_kv_slots() {
                tracing::debug!("{e}");
            }
            return;
        };
        let (to, lent) = b.held(slot);
        match (self.exec).back_kv_slot(slot as usize, to * KV_BLOCK, lent * KV_BLOCK) {
            Ok(()) => {
                b.backed(slot, to, lent);
                tracing::info!(
                    slot,
                    "a chat's history is whole again after a move that failed"
                );
            }
            Err(e) => tracing::debug!(slot, "a chat's history is still in two places: {e}"),
        }
    }

    /// What the tower leaves the language model's steps ([`image_room::StepRoom::kept`],
    /// [`image_room::CacheSteps::left`]).
    fn steps_kept(&self) -> usize {
        if let Some(steps) = self.cache_steps {
            // The prompts wait for an image that has their buffers.
            let lent = self.lent && !self.image_first;
            return steps.left(lent, self.exec.compute_bytes(0));
        }
        self.step_room.map_or(0, |r| {
            r.kept(self.exec.compute_bytes(0), self.max_batch_tokens)
        })
    }

    /// Tells the tower what the steps may still take: an image being read leaves it free.
    fn tell_steps_room(&self) {
        if let Some(told) = &self.tower_leaves {
            told.store(self.steps_kept(), Ordering::Relaxed);
        }
    }

    /// Gives the history back what fits now of the chunks images took: the blocks given back.
    fn image_chunks_back(&mut self) -> usize {
        self.note_unlent();
        self.image_retry = Some(Instant::now());
        let chunk = self.shared_chunk_bytes();
        let free = (self.step_gpus.iter()).map(|d| d.memory().0).min();
        let keeps = image_room::Keeps {
            steps: self.steps_kept(),
            load: (self.owed_at_load)
                .then(|| self.exec.kv_slot_lend_keep() + LEND_SAFETY)
                .map_or(0, |k| k.saturating_sub(self.exec.compute_bytes(0))),
            spilled: self.exec.tp_spilled(),
        };
        let back =
            image_room::chunks_back(self.image_chunks, free.unwrap_or(0), keeps.most(), chunk);
        let added = self.exec.lend_kv_slots_more(back * LAZY_CHUNK_BLOCKS);
        if let Some(b) = &mut self.slot_backing {
            b.grown(added);
        }
        self.image_chunks -= added / LAZY_CHUNK_BLOCKS;
        self.owed_at_load &= self.image_chunks > 0;
        added
    }

    /// Books the shared VRAM a step on a full GPU took itself ([`Executor::take_unlent`]):
    /// owed to the history until it is free again.
    fn note_unlent(&mut self) -> usize {
        let gone = self.exec.take_unlent();
        if let Some(b) = self.slot_backing.as_mut().filter(|_| gone > 0) {
            b.shrunk(gone);
            self.image_chunks += gone / LAZY_CHUNK_BLOCKS;
            self.image_retry = Some(Instant::now());
        }
        gone
    }

    /// After a step (#1523): where the GPUs were too full for it, the chats give up shared VRAM
    /// so that the next steps run in VRAM again; they get it back once it is free. Says what
    /// file cache takes of the GPUs' memory, if any.
    fn after_full_gpu(&mut self) {
        let gone = self.note_unlent();
        let mut want = self.exec.take_gpu_short();
        if crate::ggml::gpu_full::take_pool_full() {
            want = want.max(crate::ggml::pool_room::GROWTH_ROOM_MIN);
        }
        if want == 0 && gone == 0 {
            return;
        }
        if crate::ggml::gpu_full::due(&mut self.short_said)
            && let Some(note) = crate::hw::numa::page_cache_note(&gpu_page_caches(&self.step_gpus))
        {
            tracing::warn!("a GPU is full: {note}");
        }
        if want == 0 || self.step_gpus.is_empty() || self.slot_backing.is_none() {
            return;
        }
        let free = (self.step_gpus.iter()).map(|d| d.memory().0).min();
        let chunks = image_room::chunks_for(want, free.unwrap_or(0), self.shared_chunk_bytes());
        if chunks == 0 {
            return;
        }
        match self.give_up_shared(chunks * LAZY_CHUNK_BLOCKS, &[]) {
            Ok(0) => {}
            Ok(gone) => {
                self.image_chunks += gone / LAZY_CHUNK_BLOCKS;
                self.image_retry = Some(Instant::now());
                tracing::warn!(
                    given_tokens = gone * KV_BLOCK,
                    shared_device_tokens = self.exec.kv_slot_lend() * KV_BLOCK,
                    want_mib = want >> 20,
                    free_mib = free.unwrap_or(0) >> 20,
                    "a GPU is full: the chats' history gave up GPU memory for the steps (its \
                     rows go on in host memory); it has it back once memory is free"
                );
            }
            Err(e) => {
                tracing::warn!("a GPU is full and the chats' history could not give way: {e}")
            }
        }
    }

    /// Between steps: an image about to be read gets the free VRAM it asked for from the slots'
    /// shared chunks, and they get it back after the last one (#1488). Never fails a request:
    /// what is not given, the image does without.
    fn serve_images(&mut self) {
        if self.cache_steps.is_some() {
            self.serve_images_cached();
            return;
        }
        let desk = self.image_desk.clone();
        let Some((desk, (want, n))) = desk.as_ref().and_then(|d| Some((d, d.order()?))) else {
            // Without a desk (no images) only a long prompt's chunks are owed (#1409).
            let idle = desk.as_ref().is_none_or(|d| d.idle());
            self.settle_slots(idle);
            // What did not fit when the images were done: tried again without another image.
            let since = self.image_retry.map(|t| t.elapsed());
            if image_room::tries_again(self.image_chunks, idle, since) {
                let t = Instant::now();
                let added = self.image_chunks_back();
                if added > 0 {
                    tracing::info!(
                        back_tokens = added * KV_BLOCK,
                        shared_device_tokens = self.exec.kv_slot_lend() * KV_BLOCK,
                        ms = t.elapsed().as_secs_f64() * 1e3,
                        "GPU memory is free again: the chats' history has back what steps took"
                    );
                }
            }
            return;
        };
        let t = Instant::now();
        let chunk = self.shared_chunk_bytes();
        let free = |d: Option<&crate::ggml::Device>| d.map_or(0, |d| d.memory().0);
        if want > 0 {
            // The tower is on the first GPU; every GPU gives up the same blocks.
            let chunks = image_room::chunks_for(want, free(self.step_gpus.first()), chunk);
            if chunks > 0 {
                match self.give_up_shared(chunks * LAZY_CHUNK_BLOCKS, &[]) {
                    Ok(gone) => {
                        self.image_chunks += gone / LAZY_CHUNK_BLOCKS;
                        tracing::info!(
                            want_mib = want >> 20,
                            given_tokens = gone * KV_BLOCK,
                            shared_device_tokens = self.exec.kv_slot_lend() * KV_BLOCK,
                            ms = t.elapsed().as_secs_f64() * 1e3,
                            "an image is read: the chats' history lent it GPU memory"
                        );
                    }
                    Err(e) => tracing::error!("no GPU memory from the history for an image: {e}"),
                }
            }
        } else if self.image_chunks > 0 {
            let added = self.image_chunks_back();
            tracing::info!(
                back_tokens = added * KV_BLOCK,
                shared_device_tokens = self.exec.kv_slot_lend() * KV_BLOCK,
                ms = t.elapsed().as_secs_f64() * 1e3,
                "the images are read: the chats' history has its GPU memory back"
            );
        }
        desk.done(n);
    }

    /// [`Self::serve_images`] where the expert cache kept nothing for images (#1527): it gives an
    /// image's scratch the VRAM of its least used slots and has it back after the last one. While
    /// it is lent to a long prompt, that prompt's step buffers go instead and its next step waits
    /// for the image ([`Self::image_first`]).
    fn serve_images_cached(&mut self) {
        let (Some(desk), Some(steps)) = (self.image_desk.clone(), self.cache_steps) else {
            return;
        };
        let t = Instant::now();
        let order = desk.order_and_steps();
        match order {
            Some((want, counted, _)) if want > 0 => {
                // A prompt that waited for the last image to have the cache lent goes ahead of this
                // one: an image that asks holds no lend up.
                if !self.lent && std::mem::take(&mut self.lend_waits) {
                    return;
                }
                // And one that has it lent has a step before the next image.
                if self.lent && std::mem::take(&mut self.image_first) {
                    self.tell_steps_room();
                    return;
                }
                let mut freed = 0;
                desk.clear(self.image_alone);
                if self.lent {
                    self.image_first = true;
                    match self.exec.drop_prompt_steps() {
                        Ok(n) => freed = n,
                        Err(e) => tracing::error!("a long prompt's step buffers stay: {e}"),
                    }
                }
                let kept = match self.lent {
                    true => self.steps_kept(),
                    false => steps.left(false, self.exec.compute_bytes(0)),
                };
                if let Some(t) = &self.tower_leaves {
                    t.store(kept, Ordering::Relaxed);
                }
                let want = want.saturating_sub(counted).saturating_add(kept);
                let given = self.exec.give_image_room(want).unwrap_or_else(|e| {
                    tracing::error!("no GPU memory from the expert cache for an image: {e}");
                    // Slots may be gone all the same: they are taken back after the image.
                    self.image_slots = true;
                    0
                });
                self.image_slots |= given > 0;
                if given + freed > 0 {
                    tracing::info!(
                        want_mib = want >> 20,
                        slots_mib = given >> 20,
                        steps_mib = freed >> 20,
                        ms = t.elapsed().as_secs_f64() * 1e3,
                        "an image is read: GPU memory lent to it"
                    );
                }
            }
            _ => {
                if order.is_some() && std::mem::take(&mut self.image_first) {
                    self.tell_steps_room();
                }
                let since = self.image_retry.map(|t| t.elapsed());
                let due = order.is_some() || image_room::tries_again(1, desk.idle(), since);
                // A restore's refill is let finish first: it would be waited for here.
                if self.image_slots && due && !self.exec.expert_refill_in_flight() {
                    self.image_retry = Some(t);
                    let room = self.steps_kept() + crate::ggml::pool_room::GROWTH_ROOM_MIN;
                    match self.exec.take_image_room(room) {
                        Ok(all) => self.image_slots = !all,
                        Err(e) => tracing::warn!("the expert cache lacks an image's memory: {e}"),
                    }
                    if !self.image_slots {
                        tracing::info!(
                            ms = t.elapsed().as_secs_f64() * 1e3,
                            "the images are read: the expert cache has its GPU memory back"
                        );
                    }
                }
            }
        }
        if let Some((.., n)) = order {
            desk.set_prompt_waits(self.image_first);
            desk.done(n);
        }
    }

    /// Whether prompt `s` has the expert cache lent, as a long one (`true`) or a short one.
    fn lends_for(&self, s: &Seq<'_>) -> Option<bool> {
        let left = s.prompt.len() - s.n_past;
        let can = self.can_lend.to_prompt(s.id);
        if !can || left >= self.long.min_tokens {
            return can.then_some(true);
        }
        // #1369: a prompt with that many image tokens left too.
        let images = || {
            s.media()
                .map_or(0, |m| m.image_tokens(s.n_past..s.prompt.len()))
        };
        let short = self.long.short_from().is_some_and(|n| left >= n)
            || (self.long.short_image_from()).is_some_and(|n| images() >= n);
        short.then_some(false)
    }

    /// Notes [`Self::lend_waits`], and has the next image ask. The room told the tower stays: an
    /// image being read takes its scratch by it, and the lend comes after that image.
    fn set_lend_waits(&mut self, waits: bool) {
        self.lend_waits = waits;
        if let (Some(desk), true) = (&self.image_desk, self.cache_steps.is_some()) {
            desk.set_prompt_waits(waits || self.image_first);
        }
    }

    /// The prompts that sit out the next step for an image ([`Self::image_first`], or one whose
    /// end their lend would wait for), while the chats in `decoding` go on. Where none does, or
    /// the step's rows must not depend on when an image came (`--deterministic`), the image is
    /// waited for here and none sits out.
    fn prompts_wait<'t>(
        &mut self,
        decoding: &[Seq<'t>],
        prefilling: &mut Vec<Seq<'t>>,
    ) -> Vec<Seq<'t>> {
        self.set_lend_waits(false);
        if prefilling.is_empty() {
            return Vec::new();
        }
        if !self.lent {
            // An image that asks for VRAM does not run: a lend goes ahead of it.
            let reads = !decoding.is_empty()
                && !self.steady_steps
                && self.cache_tower.as_ref().is_some_and(|v| v.reads());
            let waits: Vec<_> = match reads {
                true => (prefilling.extract_if(.., |s| self.lends_for(s).is_some())).collect(),
                false => Vec::new(),
            };
            self.set_lend_waits(!waits.is_empty());
            return waits;
        }
        if !self.image_first {
            return Vec::new();
        }
        if !decoding.is_empty() && !self.steady_steps {
            return std::mem::take(prefilling);
        }
        let (tower, desk) = (self.cache_tower.clone(), self.image_desk.clone());
        if let (Some(tower), Some(desk)) = (tower, desk) {
            // Until the encode is over, or the next image asks: its order is served after a step.
            tower.wait();
            if desk.order().is_some_and(|(want, _)| want == 0) {
                self.serve_images();
            }
        }
        Vec::new()
    }

    /// Grows `seq`'s block table to hold `n` tokens, from its reservation.
    /// Room for `k` drafted tokens past the kept positions of every decoding sequence not in
    /// `done` and every prompt in `joined` ([`Self::grow`]).
    fn grow_for_drafts(
        &mut self,
        decoding: &mut [Seq<'_>],
        done: &[usize],
        prefilling: &mut [Seq<'_>],
        joined: &[usize],
        k: usize,
    ) -> Result<(), String> {
        for (i, seq) in decoding.iter_mut().enumerate() {
            if !done.contains(&i) {
                self.grow(seq, seq.n_past + k)?;
            }
        }
        for &i in joined {
            let seq = &mut prefilling[i];
            self.grow(seq, seq.n_past + k)?;
        }
        Ok(())
    }

    /// [`Self::grow`] while a step is planned: one a KV host tier found no memory for can wait
    /// ([`Self::kv_short`]). While that tier grows, the drafts made after the step get their blocks
    /// here too: then none can wait any more, and every sequence would end with an error.
    fn grow_step(&mut self, seq: &mut Seq<'_>, n: usize) -> Result<(), String> {
        let n = match self.kv_host {
            Some(_) => (n + self.spec_k).min(seq.need * KV_BLOCK).max(n),
            None => n,
        };
        let grown = self.grow(seq, n);
        self.kv_short = grown.is_err() && self.kv_closed.is_some();
        grown
    }

    fn grow(&mut self, seq: &mut Seq<'_>, n: usize) -> Result<(), String> {
        let have = seq.table.num_tokens() as usize;
        if n <= have {
            return Ok(());
        }
        let before = seq.table.blocks().len();
        // The bounded host tier (#37) maps the tail as far as the sequences need: one that
        // needs more maps more.
        // In the middle of a reply that stalls its stream: sparse attention reads a few blocks in
        // system memory first.
        let fast = self.pool.fast_blocks();
        let waits = self.kv_parts() && self.kv_top > 0 && !self.lent;
        let few = waits
            && (self.kv_lend.as_ref()).is_some_and(|l| l.grown)
            && seq.blocks.iter().filter(|&&b| b >= fast).count() < KV_REPLY_AHEAD;
        if let Some(l) = (self.kv_lend.as_ref()).filter(|_| !few && self.kv_tail_left()) {
            // #1196: a resumed prefix with blocks the last shrink kept in host memory gets
            // them back in VRAM before this step reads them.
            let keep = l.keep as u32;
            let resume = l.host_held > 0 && seq.blocks.iter().any(|&b| b >= keep);
            let need = n.div_ceil(KV_BLOCK).saturating_sub(before);
            self.kv_make_room(need, resume)?;
        }
        let need = n.div_ceil(KV_BLOCK).saturating_sub(before);
        self.kv_to_host(need);
        self.back_kv_host(need);
        // And where that has no memory for them, the rest of the tail after all.
        if few
            && self.pool.allocatable() < need as u32
            && self.kv_tail_left()
            && let Err(e) = self.kv_make_room(need, false)
        {
            tracing::warn!(error = %e, "no VRAM for a reply that system memory has no room for");
        }
        if self.pool.slot_blocks() > 0 {
            seq.table
                .append_in(&mut self.pool, (n - have) as u32, seq.kv_slot)
                .map_err(|e| e.to_string())?;
            self.back_slot(seq.kv_slot, seq.table.blocks().len())?;
        } else if seq.table.append(&mut self.pool, (n - have) as u32).is_err() {
            // Reservations make this unreachable; the cache can still give blocks back.
            if let Some(radix) = &mut self.radix {
                radix.evict(&mut self.pool, (n - have).div_ceil(KV_BLOCK) as u32);
            }
            seq.table
                .append(&mut self.pool, (n - have) as u32)
                .map_err(|e| e.to_string())?;
        }
        let added = seq.table.blocks().len() - before;
        seq.blocks
            .extend(seq.table.blocks()[before..].iter().map(|b| b.0));
        let used = added.min(seq.reserved);
        seq.reserved -= used;
        self.reserved -= used;
        Ok(())
    }

    /// Gives back a finished sequence's blocks and the rest of its reservation; with
    /// `warm_on` its cache stays as a [`Warm`] sequence.
    fn release(&mut self, seq: &mut Seq<'_>) {
        self.release_as(seq, self.warm_on);
    }

    /// [`Self::release`]; `keep`: as a warm sequence (when it has a cache).
    fn release_as(&mut self, seq: &mut Seq<'_>, keep: bool) {
        // Ended inside its prompt: the states it saved there have no K/V in the prefix cache.
        self.saved.read(seq.cache_key());
        let table = std::mem::take(&mut seq.table);
        let n = seq.n_past.min(seq.history.len());
        // A warm sequence is matched by its tokens, which do not tell images apart.
        if keep && n > 0 && seq.media.is_none() {
            self.warm_stamp += 1;
            self.warm.push(Warm {
                table,
                ring: seq.ring,
                kv_slot: seq.kv_slot,
                tokens: seq.steering.keyed(&seq.history[..n]),
                written: seq.n_past + self.spec_k + 1,
                prompt: seq.prompt.len().min(n),
                stamp: self.warm_stamp,
                seq: seq.id,
                request: seq.request,
                finished: Instant::now(),
            });
        } else {
            table.release(&mut self.pool);
            self.free_ring_and_slot(seq.ring, seq.kv_slot);
        }
        self.reserved -= seq.reserved;
        seq.reserved = 0;
        match &mut self.drafting {
            Drafting::Model(d) => {
                d.release(seq.id);
                // Its take-ins still waiting go with its state (#1133).
                self.draft_deferred.retain_mut(|r| r.release(seq.id));
                // The other ranks' shares of it (`--tp-draft-split`).
                self.exec.tp_draft_release(seq.id);
            }
            Drafting::Mtp(d) => {
                d.release(seq.id);
                // Its chunks still waiting for the head go with it.
                if !seq.stashed.is_empty() {
                    seq.stashed.clear();
                    self.exec.mtp_stash_done();
                } else {
                    // A buffer a step reserved that no chunk's rows went into.
                    self.exec.mtp_stash_drop_idle();
                }
                // The head's drafter on node rank 1 (#560).
                self.exec.release_remote_drafts(seq.id);
            }
            _ => {}
        }
    }

    /// Queue cold-tier dumps of the whole blocks of `tokens`, held by the block ids of
    /// `blocks` (a sequence's table order). Chains the tier already stores or has
    /// queued skip the slice build; the dumped blocks are referenced until the writer
    /// has flushed them, and [`Self::step`] gives the references back on its acks.
    /// Content-addressed (the chain is the token prefix's hash), so it is safe to call
    /// for the same prompt again: the tier dedups.
    ///
    /// `reserve` drops that many chains from the end of the run: bytes the engine has
    /// ordered but a device may not have finished writing. A chain the tier does not have
    /// is not an error - `chain_run` stops the walk there - so the reserved chains are
    /// simply dumped by whichever completion comes after their writes settle.
    fn conv_dump_blocks(
        &mut self,
        tokens: &[u32],
        blocks: &[BlockId],
        reserve: usize,
        salt: &[u8],
    ) {
        if !self.conv_live() {
            return;
        }
        let Some(tier) = self.conv.clone() else {
            return;
        };
        let n = (tokens.len() / KV_BLOCK)
            .min(blocks.len())
            .saturating_sub(reserve);
        if n == 0 {
            return;
        }
        let chains = conv_tier::block_chains_salted(salt, &tokens[..n * KV_BLOCK], KV_BLOCK);
        let mut jobs = Vec::new();
        for bi in 0..n {
            if tier.have(&chains[bi]) {
                continue;
            }
            let b = blocks[bi].0 as usize;
            let slices = self
                .conv_tmpl
                .iter()
                .map(|e| match e.host {
                    Some(h) if b >= e.hbm => conv_tier::Slice {
                        ptr: h + (b - e.hbm) * e.stride,
                        len: e.stride,
                        mem: conv_tier::Mem::Host,
                    },
                    _ => conv_tier::Slice {
                        ptr: e.dev + b * e.stride,
                        len: e.stride,
                        mem: conv_tier::Mem::Dev(e.device),
                    },
                })
                .collect();
            jobs.push(conv_tier::BlockJob {
                id: b as u32,
                slices,
                tokens: tokens[bi * KV_BLOCK..(bi + 1) * KV_BLOCK].to_vec(),
                chain: chains[bi].clone(),
                prev: bi.checked_sub(1).map(|p| chains[p].clone()),
            });
            self.pool.incref(blocks[bi]);
        }
        if !jobs.is_empty() {
            tier.queue_blocks(jobs);
        }
    }

    /// Whether the cold tier takes part in this request: on, and not the startup warmup
    /// ([`Engine::set_warming`]). The warmup's prompts neither revive from the tier nor dump to
    /// it: they are nobody's conversation, and a revived warmup prompt runs other steps than on
    /// a fresh boot (its 1,024-token step became 832 tokens after a revive at 192), so the
    /// buffers the warmup leaves would follow what the directory held.
    fn conv_live(&self) -> bool {
        self.conv.is_some() && !self.warming.load(Ordering::Acquire)
    }

    /// [`conv_tier::revive_unit`] of this engine's prompt steps.
    fn conv_unit(&self) -> usize {
        let grid = if self.prefill_even {
            0
        } else {
            self.prompt_grid
        };
        conv_tier::revive_unit(
            grid,
            self.max_batch_tokens.min(self.prefill_chunk),
            KV_BLOCK,
        )
    }

    /// [`SavedStates::store`] of a chat's state; what has to go is weighed by what the prefix
    /// cache still holds.
    fn save_state(
        &mut self,
        prefix: &[u32],
        kind: SaveKind,
        tail: Option<BlockId>,
    ) -> Option<Stored> {
        if self.saved.weighs()
            && let Some(radix) = &self.radix
        {
            (self.saved).look(|p| radix.cached_len(p) == p.len() / KV_BLOCK * KV_BLOCK);
        }
        self.saved.store(prefix, kind, tail)
    }

    /// Saves finished `seq`'s state, which holds its first `state_at` tokens (prompt and reply),
    /// for the next turn of its chat, which resends them ([`super::saved_states`]): their full
    /// blocks go into the radix tree, and the saved entry keeps the partly filled block after
    /// them. Queues the state's copy in `copies`, before any slot move.
    fn save_end(
        &mut self,
        seq: &Seq<'_>,
        state_at: usize,
        copies: &mut Vec<(Pool, usize, Pool, usize)>,
    ) {
        // A sequence with images is cached by a key its reply tokens do not extend.
        if !self.end_saves
            || seq.media.is_some()
            || state_at < KV_BLOCK
            || state_at > seq.history.len()
            || state_at > seq.table.num_tokens() as usize
        {
            return;
        }
        let tokens = &seq.steering.keyed(&seq.history[..state_at])[..];
        let Some(radix) = &mut self.radix else {
            return;
        };
        if self.saved.contains(tokens) {
            return;
        }
        radix.insert(&mut self.pool, tokens, seq.table.blocks());
        // A deferred take-in (#477) can still be writing the MTP head's rows for the run at
        // the end of this sequence's history, and the head's pool is part of the block
        // template: gathered a step early, the writer stores a whole block whose head range is
        // stale, under a hash of its own bytes (so every later check passes). Only a save
        // point at or past the run's first position can overlap it.
        let reserve = usize::from(seq.take_in.as_ref().is_some_and(|t| state_at > t.start)) * 2;
        let conv_fit = !(self.conv_det && seq.conv_shared);
        let salt = conv_tier::det_salt(self.conv_det, seq.cache_key().len());
        if conv_fit {
            self.conv_dump_blocks(tokens, seq.table.blocks(), reserve, &salt);
        }
        // Past the prompt's partial block (which the radix tree never holds), so only this
        // sequence holds it.
        let tail = (!state_at.is_multiple_of(KV_BLOCK)).then(|| {
            let b = seq.table.blocks()[state_at / KV_BLOCK];
            self.pool.incref(b);
            b
        });
        let prompt_end = seq.prompt.len() / KV_BLOCK * KV_BLOCK;
        match self.save_state(tokens, SaveKind::Reply { prompt_end }, tail) {
            Some(s) => {
                if let Some(b) = s.dropped {
                    self.pool.decref(b);
                }
                copies.push((Pool::Seq, seq.slot, Pool::Saved, s.slot));
                // The cold tier snapshots block-aligned saves once the step's copy lands.
                if conv_fit && self.conv_live() && state_at.is_multiple_of(self.conv_unit()) {
                    self.conv_saves.push(ConvSave {
                        slot: s.slot,
                        id: s.id,
                        chain: conv_tier::chain_of_salted(&salt, tokens),
                        tokens: state_at as u64,
                    });
                }
            }
            None => {
                if let Some(b) = tail {
                    self.pool.decref(b);
                }
            }
        }
    }

    /// Rolls `seq`'s block table back to `n` tokens after a verify step: whole blocks past
    /// the end go back to the pool and to the sequence's reservation (the next verify step
    /// takes them again). Shared prefix blocks are never past the end (drafts are written
    /// after the prompt), so they stay.
    fn trim(&mut self, seq: &mut Seq<'_>, n: usize) {
        let before = seq.table.blocks().len();
        seq.table.truncate(&mut self.pool, n as u32);
        let freed = before - seq.table.blocks().len();
        seq.blocks.truncate(seq.table.blocks().len());
        seq.reserved += freed;
        self.reserved += freed;
    }

    /// `--kv-vmm-keep` (#814): before `need` more blocks are taken, maps the KV pools' lent
    /// tail if the kept blocks cannot hold them. The prefix cache and warm sequences give kept
    /// blocks back first; then the expert cache is lent (as to a short prompt: steps stay
    /// planned as over the unlent cache), its freed VRAM backing the tail. Once no prompt is
    /// read, [`Self::restore_cache`] restores all of the cache but the tail's share, until
    /// [`Self::kv_shrink`].
    ///
    /// `resume` (#1196): a sequence resumes blocks past the kept ones that the last shrink
    /// kept in host memory: the tail is mapped whatever `need`, and those
    /// blocks are copied back into VRAM before a step reads them.
    ///
    /// The bounded host tier (#37) maps only the pieces of the tail the `need` blocks are in
    /// (the expert cache keeps the rest of its VRAM), and maps more when a sequence needs
    /// more. Whether anything was mapped.
    fn kv_make_room(&mut self, need: usize, resume: bool) -> Result<bool, String> {
        // Beside a KV host tier, whose free blocks a sequence could take as well: in VRAM. The
        // cached chats there move to the tier where that makes the room.
        let tiered = self.kv_lend.as_ref().is_some_and(|l| l.tiered);
        let short = |w: &Self| {
            need > match tiered {
                true => w.pool.free_fast_blocks(),
                false => w.pool.allocatable(),
            } as usize
        };
        if tiered && short(self) {
            let keep = self.pool.fast_blocks();
            let idle = (self.radix.as_ref()).map_or(0, |r| r.held_below(&self.pool, keep).len());
            if need <= self.pool.free_fast_blocks() as usize + idle {
                self.kv_to_host(need);
            }
        }
        if !resume {
            if need == 0 || !short(self) {
                return Ok(false);
            }
        }
        // Mapped VRAM that a chat left for a short prompt's sake, before the experts have it back.
        if let Some(l) = self.kv_lend.as_ref().filter(|l| self.kv_held_back(l)) {
            hand_out_mapped(&mut self.pool, l);
            if l.full() || !resume && !short(self) {
                return Ok(false);
            }
        }
        // The bounded host tier's lend (#37) evicts no cached chat to keep the tail unmapped:
        // reading a chat again costs seconds, the mapped tail a few percent of decode. But
        // cached chats never make a mapped tail grow (#1232, [`kv_vmm::tier_evicts`]).
        let evicts = !self.kv_tier
            || self.kv_lend.as_ref().is_some_and(|l| {
                l.full() || {
                    let cached = self.radix.as_ref().map_or(0, |r| r.sole_blocks(&self.pool));
                    let warm = (self.warm.iter())
                        .flat_map(|w| w.table.blocks())
                        .filter(|&&b| self.pool.ref_count(b) == 1 && self.pool.frees_allocatable(b))
                        .count();
                    // Saved reply tails go too when the rest is short (`drop_tails` below).
                    let tails = (self.saved.tails())
                        .filter(|&b| self.pool.ref_count(b) == 1 && self.pool.frees_allocatable(b))
                        .count();
                    let free = self.pool.allocatable() as usize;
                    kv_vmm::tier_evicts(l.grown, need, free, cached as usize + warm + tails)
                }
            });
        if !resume && evicts && !tiered {
            // Everything they hold is a kept block while the tail is lent, but blocks the
            // last shrink kept in host memory (#1196) or, with the bounded tier, past a
            // partial grow's limit (#1232): evicting a chat that holds only those makes no
            // room here, so it stays (#1451).
            let before = self.cached_blocks();
            if let Some(radix) = &mut self.radix {
                let n = need - self.pool.allocatable() as usize;
                radix.evict_allocatable(&mut self.pool, n as u32);
            }
            self.log_evicted(before, "a sequence that needs blocks that keep their VRAM");
            while short(self) && self.evict_warm() {}
            if short(self) {
                for b in self.saved.drop_tails(None) {
                    self.pool.decref(b);
                }
            }
            if !short(self) {
                return Ok(false);
            }
        }
        // The blocks to map below: as many free ones as `need` asks, and every one in use
        // (a resumed prefix's blocks held in host memory go back to VRAM).
        let mut blocks = match tiered {
            true => self.pool.fast_for(need as u32),
            false => self.pool.limit_for(need as u32),
        } as usize;
        if resume {
            blocks = blocks.max(self.pool.slow_used().last().map_or(0, |&b| b as usize + 1));
        }
        // Mapped in parts, no more than the chats and their replies take: the experts keep the rest.
        let parts = self.kv_parts();
        if parts {
            let (mapped, all) = (self.kv_lend.as_ref()).map_or((0, 0), |l| (l.mapped, l.n_blocks));
            let cap = self.kv_tail_cap(self.max_ctx.div_ceil(KV_BLOCK));
            let ahead = self.pool.fast_for((need + KV_REPLY_AHEAD) as u32) as usize;
            match kv_vmm::map_to(mapped, blocks, ahead, cap.unwrap_or(all)) {
                Some(upto) => blocks = upto,
                None => return Ok(false),
            }
        }
        let t = Instant::now();
        // VRAM nothing uses (the cache holds every expert) takes the blocks without a lend.
        let idle = (!self.lent && !resume)
            .then(|| self.exec.refill_room())
            .flatten()
            .filter(|&room| {
                let lend = self.kv_lend.as_ref().expect("a lent KV tail");
                lend.host_held == 0 && lend.fits_free(&self.exec, blocks, room)
            });
        if idle.is_none() && !self.lent && self.can_lend.to_tail() {
            // Lent for the mapping alone (most of a second): all of the tail at once, as the
            // next sequence would lend it again for more. Only a long prompt's lend maps parts,
            // and a lend beside an automatic host tier.
            if !parts {
                blocks = usize::MAX;
            }
            self.lend_cache(0, 0, usize::MAX, false);
            if self.lent {
                self.lent_short = true;
                self.exec.set_pipeline_micro(self.micro);
                self.exec.set_micro_taper(0);
            }
        }
        // A short prompt's lean lend: the tail's VRAM is what a full lend frees.
        self.lend_rest();
        self.kv_tail_used = Instant::now();
        let lend = self.kv_lend.as_mut().expect("a lent KV tail");
        let (host_held, end) = (lend.host_held, lend.n_blocks as u32);
        // Steps are cut to the free VRAM there ([`Self::fit_big_step`]).
        let cut = parts && self.exec.one_plain_gpu() && self.exec.kv_ring().is_none();
        let reserve = kv_vmm::tail_reserve(cut, self.long_reserve, idle);
        let grown = self
            .exec
            .tp_kv_grow(reserve)
            .and_then(|()| lend.make_way(&mut self.exec, reserve, blocks))
            .and_then(|()| lend.grow(&self.exec, reserve, blocks));
        let (mapped, unmapped) = (lend.mapped, lend.unmapped_vram());
        hand_out_mapped(&mut self.pool, lend);
        let (bytes, restored, host) = match grown {
            Ok(b) => b,
            Err(e) => {
                // Blocks kept in host memory may have lost their bytes: nothing resumes them.
                if host_held > 0 {
                    let keep = self.kv_lend.as_ref().map_or(0, |l| l.keep as u32);
                    self.kv_evict_tail(keep..end);
                }
                return Err(format!("--kv-vmm-keep: cannot map the KV pools' tail: {e}"));
            }
        };
        tracing::info!(
            ms = t.elapsed().as_secs_f64() * 1e3,
            mib = bytes >> 20,
            from_host_mib = restored >> 20,
            host_mib = host >> 20,
            mapped_tokens = mapped * KV_BLOCK,
            unmapped_mib = unmapped >> 20,
            cache_lent = self.lent,
            resume,
            "KV pools' tail mapped for a sequence past the kept blocks (--kv-vmm-keep); the \
             pools hand out blocks up to mapped_tokens, the expert cache keeps unmapped_mib"
        );
        if host > 0 {
            tracing::warn!(
                host_mib = host >> 20,
                "no VRAM left for part of the KV pools' tail: it is served from host memory \
                 (slower attention past the kept blocks) instead of failing the request"
            );
        }
        Ok(true)
    }

    /// The expert cache's refit (#1194): builds the expert cache again at the VRAM measured now
    /// ([`Refit::run`]). Not while the cache is lent or refilling (a long prompt's): it then
    /// stays as the load built it.
    fn refit_cache(&mut self, refit: &Refit) {
        let busy = self.lent
            || (self.exec.model().experts()).is_some_and(|x| x.is_lent() || x.refill_pending());
        if busy {
            tracing::warn!("expert cache refit: the expert cache is lent; it stays as loaded");
            return;
        }
        match refit.run(&mut self.exec) {
            Ok(true) => {
                let slots = (self.exec.model().experts()).map_or(0, |x| x.stats().slots);
                if let Ok(mut s) = self.stats.lock() {
                    s.expert_cache_slots = slots as u32;
                }
            }
            Ok(false) => {}
            Err(e) => tracing::warn!(error = %e, "expert cache refit: the rebuild failed"),
        }
    }

    /// Drafts at every depth in turn while `--verify-warmup`'s requests run; over, the depth policy
    /// starts as it was built (its steps were first runs, slower than any later one).
    fn verify_warming_changed(&mut self) {
        let on = self.verify_warming.load(Ordering::Acquire);
        let Some(w) = self.warm_depths.as_mut().filter(|w| w.on != on) else {
            return;
        };
        w.on = on;
        w.now = None;
        if !on {
            self.depth = (w.fresh)();
            if let Some(p) = &mut self.seq_prior {
                *p = Default::default();
            }
        }
    }

    /// The (depth, drafts) the next step of `batch` drafting sequences takes for `--verify-warmup`:
    /// one sequence's, while its requests run and the depth policy would choose.
    fn warm_pair(&mut self, batch: usize) -> Option<(usize, usize)> {
        let policy = self.depth.is_some();
        let w = self.warm_depths.as_mut()?;
        w.now = None;
        if !w.on || batch != 1 || !policy {
            return None;
        }
        let (pair, again) = w.combos.next();
        w.now = Some(pair);
        if again {
            let (graphs, bytes, free) = self.exec.verify_kept_memory(0);
            tracing::info!(
                kept_verify_graphs = graphs,
                buffers_mib = bytes >> 20,
                free_vram_mib = free >> 20,
                "--verify-warmup: every depth ran at this context length"
            );
        }
        Some(pair)
    }

    /// Tells the expert cache when the startup warmup begins or is over
    /// ([`Engine::set_warming`]): it does not learn from the warmup's prompts where a saved
    /// routing heat file filled its slots (the bounded host tier). Over: the last warmup
    /// step's deferred cache work runs first, still unlearned.
    fn warming_changed(&mut self) {
        let on = self.warming.load(Ordering::Acquire);
        if on == self.warming_seen {
            return;
        }
        self.warming_seen = on;
        // The refit (#1194): the warmup's steps took what they allocate on first use; the
        // cache is built again at what that left (the new one starts unwarmed). Only after the
        // server's full warmup: without it the cache stays as the load sized it.
        if !on
            && let Some(refit) = self.refit.take()
            && self.refit_go.load(Ordering::Acquire)
        {
            self.refit_cache(&refit);
        }
        // The warm refill (`--expert-warm-refill`, #1194) counts the traffic after the warmup.
        if let Some(experts) = self.exec.experts_mut() {
            experts.set_warming(on);
        }
        // Only such a cache is told; every other load runs as before.
        if !(self.exec.model().experts()).is_some_and(|x| x.holds_warmup()) {
            return;
        }
        if !on && let Err(e) = self.exec.quiesce() {
            tracing::warn!(error = %e, "could not finish the warmup's steps");
        }
        if let Some(experts) = self.exec.experts_mut() {
            experts.set_hold(on);
        }
    }

    /// Evicts every cached prefix and warm sequence holding a block of `tail`, then the
    /// saved tails if a block there is still in use: the KV pools' tail gives its blocks back
    /// without keeping them (as before #1196).
    fn kv_evict_tail(&mut self, tail: std::ops::Range<u32>) {
        if let Some(radix) = &mut self.radix {
            radix.evict_in(&mut self.pool, tail.clone());
        }
        let past = |w: &Warm| w.table.blocks().iter().any(|b| tail.contains(&b.0));
        while let Some(i) = self.warm.iter().position(past) {
            let w = self.warm.swap_remove(i);
            w.table.release(&mut self.pool);
            self.free_ring_and_slot(w.ring, w.kv_slot);
        }
        if !self.pool.used_in(tail).is_empty() {
            for b in self.saved.drop_tails(None) {
                self.pool.decref(b);
            }
        }
    }

    /// One eviction of a holder of a tail block (`keep` on) for the host copy's budget
    /// ([`kv_vmm::evict_tail_holder`]; warm sequences least recently finished first).
    fn kv_evict_tail_holder(&mut self, keep: u32) -> bool {
        let warm = &mut self.warm;
        let mut freed = None;
        let evicted = kv_vmm::evict_tail_holder(
            &mut self.pool,
            self.radix.as_mut(),
            &mut self.saved,
            keep,
            |pool| {
                let past = |w: &Warm| w.table.blocks().iter().any(|b| b.0 >= keep);
                let Some(i) = (0..warm.len())
                    .filter(|&i| past(&warm[i]))
                    .min_by_key(|&i| warm[i].stamp)
                else {
                    return false;
                };
                let w = warm.swap_remove(i);
                w.table.release(pool);
                freed = Some((w.ring, w.kv_slot));
                true
            },
        );
        if let Some((ring, slot)) = freed {
            self.free_ring_and_slot(ring, slot);
        }
        evicted
    }

    /// Before the KV pools' tail goes back with cached chats on it (#1196): moves the rest of
    /// those chats there too, off the kept blocks, as far as the tail's free blocks and the
    /// host `budget` go. A long chat fills the kept blocks before it reaches the tail; left
    /// there, the next short request evicted all of it for a few blocks, and the chat's next turn
    /// read everything again (#1451). Under `--tp 2` every rank copies the blocks (#1472); when one
    /// cannot, the chat stays where it is on all of them, and the copies made are on free blocks
    /// that the shrink after this takes back. Resuming it maps the tail either way. Not under the
    /// bounded host tier, which maps the tail rather than evict.
    fn kv_move_to_tail(&mut self, keep: u32, budget: usize) {
        let (Some(radix), Some(lend)) = (&mut self.radix, &self.kv_lend) else {
            return;
        };
        if self.kv_tier {
            return;
        }
        let t = Instant::now();
        let from = radix.movable_past(&self.pool, keep);
        let to = self.pool.slow_free();
        let used = self.pool.slow_used();
        let n = kv_vmm::movable(from.len().min(to.len()), budget, |n| {
            let mut held = [&used[..], &to[..n]].concat();
            held.sort_unstable();
            lend.host_plan(&held).bytes
        });
        if n == 0 {
            return;
        }
        let pairs: Vec<(u32, u32)> = (from.iter().zip(&to))
            .take(n)
            .map(|(a, &b)| (a.0, b))
            .collect();
        match self.exec.copy_kv_blocks(&pairs) {
            Ok(true) => {}
            Ok(false) => return,
            Err(e) => {
                tracing::warn!(error = %e, "could not move a cached chat to the KV pools' tail");
                return;
            }
        }
        let map = (pairs.iter())
            .map(|&(a, b)| (BlockId(a), BlockId(b)))
            .collect();
        radix.rename(&map);
        for (a, b) in map {
            let taken = self.pool.take_slow(b);
            debug_assert!(taken, "a free block of the tail");
            self.pool.decref(a);
        }
        tracing::info!(
            ms = t.elapsed().as_secs_f64() * 1e3,
            tokens = n * KV_BLOCK,
            "KV pools: the rest of the cached long chats moved to the tail, off the blocks that \
             keep their VRAM"
        );
    }

    /// Before the blocks `tail` of the VRAM part go back to the expert cache beside a KV host tier:
    /// moves what is cached on them to the tier, pinning more of it, the saved states' partly
    /// filled blocks too. Where the tier has no room, the least recently used chats go, and at
    /// last what is left on the tail.
    fn kv_tail_to_tier(&mut self, tail: std::ops::Range<u32>) {
        let t = Instant::now();
        self.pool.set_fast(tail.start);
        let (mut from, mut to) = (Vec::new(), Vec::new());
        while self.kv_moves {
            from = match &self.radix {
                Some(r) => r.held_in(&self.pool, tail.clone(), self.saved.tails()),
                None => break,
            };
            self.back_kv_host(self.pool.free_fast_blocks() as usize + from.len());
            to = self.pool.slow_free();
            let short = from.len().saturating_sub(to.len()) as u32;
            let radix = self.radix.as_mut().filter(|_| short > 0);
            if radix.is_none_or(|r| r.evict(&mut self.pool, short) == 0) {
                break;
            }
        }
        let pairs: Vec<(u32, u32)> = (from.iter().zip(to)).map(|(a, b)| (a.0, b)).collect();
        let copied = match pairs.is_empty() {
            true => Ok(false),
            false => self.exec.copy_kv_blocks(&pairs),
        };
        match copied {
            Ok(true) => {
                let map = (pairs.iter())
                    .map(|&(a, b)| (BlockId(a), BlockId(b)))
                    .collect();
                if let Some(radix) = &mut self.radix {
                    radix.rename(&map);
                }
                self.saved.rename_tails(&map);
                for (a, b) in map {
                    let taken = self.pool.take_slow(b);
                    debug_assert!(taken, "a free block of the host tier");
                    // One reference of each holder.
                    while !self.pool.decref(a) {
                        self.pool.incref(b);
                    }
                }
                tracing::debug!(
                    ms = t.elapsed().as_secs_f64() * 1e3,
                    tokens = pairs.len() * KV_BLOCK,
                    "KV cache: cached chats moved to system memory, off the VRAM lent again"
                );
            }
            Ok(false) => {}
            Err(e) => tracing::warn!(error = %e, "could not move cached chats to system memory"),
        }
        if !self.pool.used_in(tail.clone()).is_empty() {
            self.kv_evict_tail(tail);
        }
    }

    /// `--kv-vmm-keep` (#814): gives the KV pools' tail back to the expert cache once no
    /// decoding sequence holds a block of it (cached prefixes and warm sequences on it go);
    /// the slots a restore left without VRAM for it are refilled (a lent cache's restore
    /// refills them). Nothing may be in flight (`pipe`).
    ///
    /// #1196: the cached prefixes, warm sequences and saved tails on it stay
    /// as far as the pieces holding their blocks fit in the host budget (least recently used
    /// go first); those pieces are copied into host memory and mapped where they were, and
    /// the next [`Self::kv_make_room`] copies them back.
    fn kv_shrink(&mut self, decoding: &[Seq<'_>]) {
        let Some((keep, budget)) = self
            .kv_lend
            .as_ref()
            .filter(|l| l.grown)
            .map(|l| (l.keep as u32, l.host_budget))
        else {
            return;
        };
        let (end, tiered) = (self.kv_lend.as_ref()).map_or((0, false), |l| (l.n_blocks, l.tiered));
        let tail = keep..end as u32;
        if decoding
            .iter()
            .any(|s| s.blocks.iter().any(|b| tail.contains(b)))
        {
            self.kv_tail_used = Instant::now();
            return;
        }
        // The bounded host tier: mapped when a sequence was admitted whose reply will pass the
        // kept blocks (`plan_step`); it stays until that reply is over.
        if self.kv_tier {
            let ahead = kv_vmm::tier_blocks_ahead(
                (decoding.iter()).map(|s| (s.need_ahead(), s.table.blocks().len())),
            );
            let free = (keep as usize).min(self.pool.fast_blocks() as usize)
                - self.pool.used_in(0..keep).len();
            if ahead > free {
                self.kv_tail_used = Instant::now();
                return;
            }
        }
        // The bounded host tier: a long chat's next turn finds its tail mapped.
        let in_use = !self.pool.used_in(tail.clone()).is_empty();
        if kv_vmm::tier_holds(self.kv_tier, in_use, self.kv_tail_used.elapsed()) {
            return;
        }
        // Beside a KV host tier too, until another chat writes: nobody else wants the VRAM.
        if kv_vmm::waits_on_tail(tiered, in_use, decoding.len()) {
            return;
        }
        if tiered {
            self.kv_tail_to_tier(tail.clone());
        }
        let mut host = None;
        if !tiered && self.pool.slow_in_use() > 0 {
            if budget > 0 {
                self.kv_move_to_tail(keep, budget);
                host = kv_vmm::fit_host(
                    budget,
                    self,
                    |w| {
                        let held = w.pool.slow_used();
                        w.kv_lend.as_ref().expect("checked above").host_plan(&held)
                    },
                    |w| w.kv_evict_tail_holder(keep),
                );
            }
            if host.is_none() {
                self.kv_evict_tail(tail.clone());
            }
        }
        if host.is_none() && !self.pool.used_in(tail.clone()).is_empty() {
            // Something else holds one: it stays mapped.
            if let Some(l) = &self.kv_lend {
                hand_out_mapped(&mut self.pool, l);
            }
            return;
        }
        // Nothing held past the kept blocks: a lend as without host memory.
        let host = host.filter(|h| h.bytes > 0);
        let t = Instant::now();
        let mut shrunk = self.kv_shrink_ranks(host.as_ref());
        if host.is_some()
            && let Err(e) = &shrunk
        {
            let e = e.clone();
            // Some pieces may be without their bytes: evict what the tail holds, then lend
            // it as without host memory (or map it all again if something still holds it).
            tracing::warn!(error = %e, "cannot keep the KV tail in host memory; evicting what it holds");
            self.kv_evict_tail(tail.clone());
            shrunk = if self.pool.slow_in_use() == 0 {
                self.kv_shrink_ranks(None)
            } else {
                let lend = self.kv_lend.as_mut().expect("checked above");
                self.exec
                    .tp_kv_grow(0)
                    .and_then(|()| lend.grow(&self.exec, 0, usize::MAX))
                    .and(Err(e))
            };
        }
        // The pool hands out only blocks with memory behind them (#37).
        if let Some(l) = &self.kv_lend {
            hand_out_mapped(&mut self.pool, l);
        }
        match shrunk {
            Ok(bytes) => {
                let host_mib = self.kv_lend.as_ref().map_or(0, |l| l.host_held >> 20);
                // A host tier that found no VRAM for index keys looks again.
                self.kv_closed_at = self.kv_closed_at.min(Instant::now());
                tracing::info!(
                    ms = t.elapsed().as_secs_f64() * 1e3,
                    mib = bytes >> 20,
                    host_mib,
                    "KV pools' tail lent to the expert cache again (--kv-vmm-keep); its \
                     blocks still in use moved to host memory (host_mib)"
                );
                // The slots a restore left without VRAM for the tail (a lent cache gets them
                // back with its restore).
                if !self.lent
                    && let Err(e) = self.exec.refill_experts()
                {
                    tracing::warn!(error = %e, "could not refill the expert cache");
                }
                // The layers' even shares (#37): every layer's tail is mapped at
                // its full size again by a lend and the restore the loop runs next.
                let cut = (self.exec.model().experts()).is_some_and(|x| x.cut_slots() > 0);
                // Or, without a chat waiting for that, a layer between two steps.
                self.regrow = cut && !self.lent && self.exec.experts_regrow();
                if cut && !self.lent && !self.regrow && self.can_lend.to_tail() {
                    self.lend_cache(0, 0, usize::MAX, false);
                    self.lent_short = self.lent;
                }
            }
            // The next sequence past the kept blocks maps what is unmapped again.
            Err(e) => {
                tracing::warn!(error = %e, "--kv-vmm-keep: cannot give the KV pools' tail back")
            }
        }
    }

    /// Between two steps, after [`Self::kv_shrink`]: one more layer of the expert cache has its
    /// share of the tail's VRAM back ([`Executor::regrow_experts`]).
    fn regrow_cache(&mut self) {
        self.regrow = match self.exec.regrow_experts() {
            Ok(true) => true,
            Ok(false) => {
                let cut = (self.exec.model().experts()).map_or(0, |x| x.cut_slots());
                tracing::info!(
                    slots_left_out = cut,
                    "expert cache: has the KV tail's VRAM back, a layer between two steps"
                );
                false
            }
            Err(e) => {
                tracing::warn!(error = %e, "could not give the expert cache its VRAM back");
                false
            }
        };
    }

    /// [`kv_vmm::KvLend::shrink`] on every rank of a GPU pair (`--tp 2`), this one last; the bytes
    /// given back here. One that fails may have unmapped part of its tail: whichever it was, no
    /// rank's tail counts as mapped then ([`kv_vmm::KvLend::unsure`]), so the pool hands out none
    /// of its blocks before the next grow has mapped them on all of them.
    fn kv_shrink_ranks(&mut self, host: Option<&kv_vmm::HostPlan>) -> Result<usize, String> {
        // None with a KV host tier: `host` is then `None`.
        let held = host.map(|_| self.pool.slow_used()).unwrap_or_default();
        let others = self.exec.tp_kv_shrink(held);
        let lend = self.kv_lend.as_mut().expect("a lent KV tail");
        let here = lend.shrink(&mut self.exec, host);
        let done = others.and(here);
        if done.is_err() {
            lend.unsure();
        }
        done
    }

    /// Lends the expert cache's VRAM to the long prompt about to be read (see [`LongPrompts`]);
    /// on failure the cache keeps it until the next such prompt ([`lend_again`]). `tokens`: every
    /// prompt's tokens still to read (they share the big steps the lend sizes for); `longest`: the
    /// longest prompt's (its re-pack threshold, [`crate::residency::ResidencyConfig::lend_repack`],
    /// is per prompt).
    ///
    /// `lean` (#1369, a short prompt's lend): slot tails the staging does not take stay mapped
    /// ([`Executor::set_lean_lend`]) until [`Self::lend_rest`]; the micro-chunk cap counts them
    /// free, as a full lend leaves them.
    fn lend_cache(&mut self, tokens: usize, longest: usize, end: usize, lean: bool) {
        // The lend counts the cache's reserve free: an image being read may have it (#1489).
        if let (Some(steps), Some(told)) = (self.cache_steps, self.tower_leaves.clone()) {
            let left = steps.left(true, self.exec.compute_bytes(0));
            told.store(left, Ordering::Relaxed);
            if let Some(v) = self.cache_tower.clone() {
                // One that asks for VRAM meanwhile has it after the lend's first step.
                v.wait();
            }
        }
        let t = Instant::now();
        // After a failed one, all there is ([`lend_again::CanLend::tokens`]).
        let lean = lean && self.can_lend.to_tail();
        self.exec.set_lean_lend(lean);
        let lent = (self.exec).lend_experts(self.can_lend.tokens(tokens), longest);
        self.exec.set_lean_lend(false);
        self.lean_due = lean && matches!(lent, Ok(true));
        match lent {
            Ok(true) => {
                self.lent = true;
                self.can_lend.worked();
                let extra = if lean {
                    self.exec.lean_left_bytes()
                } else {
                    Vec::new()
                };
                (self.long_cap, self.long_reserve) = self.long_micro_cap(end, &extra);
                self.exec.set_pipeline_micro(self.capped(self.long.micro));
                self.exec.set_micro_taper(self.long.taper);
                self.tier_fresh = true;
                self.size_tier_pass();
                tracing::info!(
                    ms = t.elapsed().as_secs_f64() * 1e3,
                    "expert cache lent to a long prompt"
                );
            }
            Ok(false) => self.can_lend.off(),
            Err(e) => {
                let again = self.exec.tp_lead().is_none();
                tracing::warn!(error = %e, again, "could not lend the expert cache; this prompt runs without staging");
                self.can_lend.failed(again);
                self.restore_cache();
            }
        }
    }

    /// After a lean lend ([`Self::lend_cache`]), before something needs the VRAM a full lend
    /// frees (a long prompt's big steps, the KV pools' tail): lends the slot tails it left
    /// mapped ([`Executor::lend_rest`]). The micro-chunk cap already counted them free.
    fn lend_rest(&mut self) {
        if !std::mem::take(&mut self.lean_due) || !self.lent {
            return;
        }
        let t = Instant::now();
        match self.exec.lend_rest() {
            Ok(bytes) if bytes > 0 => tracing::info!(
                ms = t.elapsed().as_secs_f64() * 1e3,
                mib = bytes >> 20,
                "expert cache: the short prompt's lend lent its other slot tails too"
            ),
            Ok(_) => {}
            Err(e) => tracing::warn!(error = %e, "could not lend the rest of the expert cache"),
        }
    }

    /// The bounded host tier: a pass's step buffer stays in the VRAM the lend left free now
    /// (the host's memory is the experts'). Sized again once the KV tail is mapped out of it.
    /// #37: as many passes as the tail mapped in full would leave room for (the split, and
    /// with it the output, of before the tail was mapped in parts), checked against the lent
    /// step's real buffer and a pass's pad ([`ssd_tier::host_tier_passes`]).
    fn size_tier_pass(&mut self) {
        let Some(step) = self.tier_step else { return };
        let Some(d) = step.device else { return };
        let scratch = crate::model::core::LENT_SCRATCH;
        let free = lend_free(d.memory().0, scratch, d.kind(), self.keep_vram_free);
        let lend = self.kv_lend.as_ref();
        let unmapped = lend.map_or(0, kv_vmm::KvLend::unmapped_vram);
        self.tier_cap =
            ssd_tier::host_tier_passes(free, LENT_MICRO_MARGIN, unmapped, &step, KV_BLOCK);
        tracing::info!(
            free_mib = free.saturating_sub(LENT_MICRO_MARGIN) >> 20,
            unmapped_mib = unmapped >> 20,
            pass_tokens = self.tier_cap.planned,
            fit_tokens = self.tier_cap.fit,
            "host expert tier: staged passes sized to the lent VRAM (a prompt fit_tokens \
             reads in as many passes takes those)"
        );
    }

    /// The bounded host tier (#37): the first lone prompt past the measured step's tokens
    /// measures a pass's step as lent, in an exact buffer ([`ssd_tier::TierStep::lent`]); its
    /// passes and every later lend's are sized to it.
    fn measure_tier_pass(&mut self) {
        let Some(step) = self.tier_step.filter(|s| s.lent.is_none()) else {
            return;
        };
        let t = Instant::now();
        // Measured once (0: not measured, the passes as planned).
        let lent = match self.exec.measure_lent_prompt_step(step.tokens, step.past) {
            Ok(v) => v.first().copied().unwrap_or(0),
            Err(e) => {
                tracing::warn!(error = %e, "host expert tier: cannot measure a lent pass step");
                0
            }
        };
        tracing::info!(
            ms = t.elapsed().as_secs_f64() * 1e3,
            tokens = step.tokens,
            load_mib = step.bytes >> 20,
            lent_mib = lent >> 20,
            "host expert tier: a lent pass step measured"
        );
        self.tier_step = Some(ssd_tier::TierStep {
            lent: Some(lent),
            ..step
        });
    }

    /// Takes the expert cache's VRAM back after a long prompt; the slots refill in the
    /// background while steps run on.
    /// `--kv-vmm-keep` (#814): while the KV pools' tail is mapped, what it holds of the cache's
    /// VRAM is missing at every layer's last slots, a few each, until [`Self::kv_shrink`] gives it
    /// back: their experts are read from host memory. VRAM no slot ever took goes first.
    fn restore_cache(&mut self) {
        let t = Instant::now();
        let leave = self
            .kv_lend
            .as_ref()
            .filter(|l| l.grown)
            .map_or(&[][..], |l| &l.leave[..]);
        let kv_tail = !leave.is_empty();
        if let Err(e) = self.exec.restore_experts_leaving(leave) {
            tracing::warn!(error = %e, "could not restore the expert cache");
            self.can_lend.off();
        }
        self.short_restore = self.short_gated && self.exec.n_stages() > 1;
        self.lent = false;
        self.image_first = false;
        self.lent_short = false;
        self.short_gated = false;
        self.long_cap = 0;
        self.long_reserve = 0;
        self.tier_cap = Default::default();
        self.tier_fresh = false;
        self.big_steps.restored();
        self.exec.set_pipeline_micro(self.micro);
        self.exec.set_micro_taper(0);
        tracing::info!(
            ms = t.elapsed().as_secs_f64() * 1e3,
            kv_tail,
            "expert cache restored, refilling"
        );
    }

    /// Whether a step that runs without the lend first waits for the refill the last restore
    /// started ([`Executor::experts_step_unlent`], #37 round 28). Not
    /// after a short prompt's lend over several stages (#1369): such a lend takes nearly all of
    /// the cache, so its refill maps each GPU's cache again and copies it back (~0.28 s on two
    /// V100s), which the reply's first decode step waited for. The steps run on with every
    /// lent expert read from host memory, and an after-step takes the refill in once its
    /// thread is done: the same expert matmuls on the same weights, so the same outputs.
    fn wait_refill_at_admit(&self) -> bool {
        !self.short_restore
    }

    /// #1216: the longest micro-chunk (in whole KV blocks, at least [`MIN_LENT_MICRO`]) whose
    /// long step buffer for a prompt ending `end` tokens in fits each stage GPU's free VRAM
    /// now (just after a lend) beside [`crate::model::core::LENT_SCRATCH`], and the VRAM a KV
    /// tail mapped during the lend must leave for it; `(0, 0)` (no cap) when the full
    /// [`LongPrompts::micro`] fits, nothing was measured, or not even [`MIN_LENT_MICRO`] fits
    /// (the step then spills as before). The buffer grows about linearly with the micro-chunk
    /// and with the past ([`LongStep::at`]).
    /// Smaller micro-chunks stage every expert more often, but a long step's buffer in host
    /// memory ran prompts ~10x slower (an AC922 with 3 GPUs: GLM's staging ring takes nearly
    /// all of a GPU's lent cache).
    /// `extra` (#1369, a lean lend): per CUDA device, the bytes of the slot tails the lend left
    /// mapped, counted free as a full lend would have left them.
    fn long_micro_cap(&self, end: usize, extra: &[(usize, u64)]) -> (usize, usize) {
        let micro = self.long.micro;
        let mut cap = micro;
        // A stage with `--keep-vram-free` where not even the smallest micro-chunk fits (#1399).
        let mut reserve_short = false;
        let extra = |d: crate::ggml::Device| {
            let c = d.discrete_cuda();
            let mine = extra.iter().filter(|e| Some(e.0) == c);
            mine.map(|e| e.1 as usize).sum::<usize>()
        };
        for s in &self.long_step {
            let bytes = s.at(end, self.long_past);
            let Some(d) = s.device.filter(|_| bytes > 0) else {
                continue;
            };
            let keep = crate::model::core::LENT_SCRATCH + LENT_MICRO_MARGIN;
            let free = lend_free(d.memory().0 + extra(d), keep, d.kind(), self.keep_vram_free);
            let fits = (free as u128 * micro as u128 / bytes as u128) as usize;
            let fits = fits / KV_BLOCK * KV_BLOCK;
            reserve_short |= fits < MIN_LENT_MICRO && reserve_on(d.kind(), self.keep_vram_free) > 0;
            cap = cap.min(fits);
        }
        cap = lent_micro_cap(micro, cap, reserve_short);
        if cap == 0 {
            return (0, 0);
        }
        if reserve_short {
            tracing::warn!(
                micro = cap,
                keep_vram_free_mib = self.keep_vram_free >> 20,
                "a long prompt's step does not fit beside --keep-vram-free even at the smallest \
                 micro-chunk: it runs at that one (lower --keep-vram-free or --max-batch-tokens)"
            );
        }
        let step = (self.long_step.iter())
            .map(|s| (s.at(end, self.long_past) as u128 * cap as u128 / micro as u128) as usize)
            .max()
            .unwrap_or(0);
        let reserve = step + crate::model::core::LENT_SCRATCH + LENT_MICRO_MARGIN;
        tracing::info!(
            micro = cap,
            prompt_end = end.min(self.long_past),
            reserve_mib = reserve >> 20,
            free_mib = ?self
                .long_step
                .iter()
                .map(|s| s.device.map_or(0, |d| d.memory().0 >> 20))
                .collect::<Vec<_>>(),
            "long prompt micro-chunks capped to what the lend left free (step buffers stay in VRAM)"
        );
        (cap, reserve)
    }

    /// `micro` within the current lend's cap ([`Self::long_micro_cap`]).
    fn capped(&self, micro: usize) -> usize {
        if self.long_cap > 0 {
            micro.min(self.long_cap)
        } else {
            micro
        }
    }

    /// One forward pass: a token for every decoding sequence plus prefill chunks within the
    /// token budget; then sampling, prefix-cache inserts and state-slot moves.
    fn step<'t>(
        &mut self,
        decoding: &mut Vec<Seq<'t>>,
        prefilling: &mut Vec<Seq<'t>>,
    ) -> Result<(), String> {
        let batch = decoding.len();
        // Blocks the cold tier's writer has flushed may go back to the pool.
        let acks = self
            .conv
            .as_ref()
            .map(|t| t.drain_acks())
            .unwrap_or_default();
        for id in acks {
            self.pool.decref(BlockId(id));
        }
        let mut at = Instant::now();
        // Set below once the target's forward pass ran (an error before it never retries).
        self.last_prompt_step = 0;
        let longest = longest_chat(decoding.iter().chain(prefilling.iter()));
        (self.exec.chats_reach(longest)).map_err(|e| e.to_string())?;
        let Some(mut plan) = self.plan_step(decoding, prefilling, batch)? else {
            return Ok(());
        };
        let prompt_step = plan.chunks.iter().map(|c| c.1).max().unwrap_or(0);
        self.clock.lap(host_time::Phase::Plan, &mut at);
        // A step of one prompt's chunk alone that the MTP head takes in right after (not left
        // for the next step, [`DeferredTakeIn`]): its rows stay on the device for the head's
        // pieces, and only the last few are read back (#1183). A chunk that ends the prompt gets
        // the blocks of its bonus token and drafts now: after the step, growing waits until the
        // head has read those rows (`grow_after`), and the head's first pass writes past them.
        let mtp_device = match (&self.drafting, &plan.chunks[..]) {
            (Drafting::Mtp(_), &[(i, len)]) if decoding.is_empty() => {
                let s = &prefilling[i];
                let room = spec::device_take_in_room(
                    s.prompt.len(),
                    s.n_past,
                    len,
                    self.spec_k,
                    spec::take_in_now(),
                );
                room.zip(self.exec.mtp_rows_device())
                    .map(|(n, d)| (i, len, n, d))
            }
            _ => None,
        };
        if let Some((i, len, n, _)) = mtp_device {
            self.grow(&mut prefilling[i], n)?;
            // Rows that go into the MTP take-in stash: its buffer, allocated while the step
            // computes ([`take_in_later`]).
            self.reserve_stash(&prefilling[i], len);
        }
        let lone = decoding.is_empty() && prefilling.len() == 1;
        let (mut asked, spaced) = self.ask_captures(prefilling, &plan.chunks, lone);
        let fed = fed_tokens(decoding, &plan);
        // Which rows are padding, for the MoE layers' expert kernels (`pad_rows`).
        let pad = crate::model::core::pad_rows::register(
            &fed,
            decoding.iter().map(|s| 1 + s.draft.tokens.len()),
        );
        self.steer_slots(0, decoding);
        for &(i, _) in &plan.chunks {
            self.steer_slots(prefilling[i].slot, &prefilling[i..=i]);
        }
        let mut groups = Vec::new();
        if !decoding.is_empty() {
            groups.push(decode_group(decoding, &fed, &plan, 0));
        }
        for &(i, len) in &plan.chunks {
            let s = &prefilling[i];
            let end = s.n_past + len;
            groups.push(Group {
                slot: s.slot,
                seqs: vec![SeqInput {
                    tokens: &s.prompt[s.n_past..end],
                    n_past: s.n_past,
                    blocks: &s.blocks,
                    ring: s.ring,
                    logits: s.chunk_logits(len, end),
                    media: s.media(),
                    tree: None,
                }],
                verify: false,
            });
        }
        // A prompt's next chunk: its n-gram table rows are read (from the SSD with
        // `--ngram-io direct`) while this step computes; this step's fill does not wait for
        // them (#1183).
        // After a first chunk of one cell ([`grid::first_take`]): a whole step's.
        // Steps shared with decoding rows or other prompts stay one cell
        // ([`grid::shared_step_cap`]).
        let next_chunk = grid::shared_step_cap(
            self.max_batch_tokens.min(self.prefill_chunk),
            self.prompt_shared_cell,
            !(decoding.is_empty() && prefilling.len() == 1),
        );
        for &(i, len) in &plan.chunks {
            let s = &prefilling[i];
            let end = s.n_past + len;
            let ahead = grid::next_chunk_len(len, next_chunk, self.prompt_first_cell);
            let next = &s.prompt[end..(end + ahead).min(s.prompt.len())];
            if !next.is_empty() {
                self.exec
                    .model()
                    .prefetch_ngram_next(&s.prompt[..end], next);
                self.exec.model().prefetch_engram(&s.prompt[..end], next);
                // The other ranks of tensor parallelism read theirs too, before this step.
                self.exec.tp_prefetch_rows(&s.prompt[..end], next);
            }
        }
        // A step of one prompt's chunk alone builds the next chunk's graph while it computes
        // (`--no-prompt-build-ahead` turns it off): that chunk, as long as this one or the rest.
        let mut next_ids = Vec::new();
        let hint = match plan.chunks[..] {
            [(i, len)] if decoding.is_empty() => {
                let s = &prefilling[i];
                let end = s.n_past + len;
                let tokens = grid::next_chunk_len(len, next_chunk, self.prompt_first_cell)
                    .min(s.prompt.len() - end);
                // `--prompt-step-grid` cuts it as the step will (`plan_step`).
                let grid = if self.prefill_even {
                    0
                } else {
                    self.prompt_grid
                };
                let at_end = end + tokens == s.prompt.len();
                let fold_at = grid::fold_at(tokens, grid, self.prompt_grid_fold, at_end);
                let tokens = grid::grid_take_folded(tokens, grid, self.prompt_grid_fold, at_end);
                // Its tokens too: their n-gram rows are gathered while this step computes.
                next_ids.extend_from_slice(&s.prompt[end..end + tokens]);
                (tokens > 0).then(|| PromptNext {
                    tokens,
                    logits: s.chunk_logits(tokens, end + tokens),
                    fold_at,
                })
            }
            _ => None,
        };
        self.exec.set_prompt_next(hint);
        self.exec.set_prompt_next_ids(next_ids);
        self.exec.set_prompt_cuts(plan.cuts.clone());
        if let Some(&(i, len)) = plan.chunks.last() {
            self.ask_spaced_between(&prefilling[i], &spaced, &groups, &mut asked);
            self.ask_message_save(&prefilling[i], len, &groups, &mut asked);
            self.ask_inside_saves(&prefilling[i], len, &groups, &mut asked);
        }
        self.exec.set_prompt_fold(plan.fold);
        // A step of one prompt's chunk alone: its captured rows are read back only from the
        // first one the model drafter takes in (DFlash: its ring's, #1133). `history` holds at
        // most the tokens the drafter's request will name (`finish_step` may add the first
        // sampled token), which can only start the rows read earlier.
        let from = match (&self.drafting, &plan.chunks[..]) {
            (Drafting::Model(d), &[(i, len)]) if decoding.is_empty() => {
                let s = &prefilling[i];
                d.rows_read_from(s.history.len(), s.n_past, len)
            }
            _ => 0,
        };
        self.exec.set_hidden_from(from);
        // A decode or verify step: a drafter that gathers its take-in on the device reads the
        // captured rows where the step left them, not a copy of all of them on the host (#1181).
        // A plain decode step's rows go to the host for a drafter that holds take-ins back
        // (#1373): most likely the depth policy drafts nothing after it either.
        // On two GPUs that run as ranks without peer access a step with prompt chunks leaves its rows
        // there too: read back and uploaded again for the take-in they kept both GPUs idle for 11-18 ms
        // a step (two L40S; pairs with NVLink were not measured and keep the host copy). So does one
        // discrete GPU on PCIe: Qwen4-35B-A3B's five captured layers of an 8,192-token step are 336 MB,
        // 46-94 ms of an L40S idle (#1375).
        let on_device = match &self.drafting {
            Drafting::Model(d)
                if !plan.chunks.is_empty()
                    && (self.exec.is_far_pair() || drafts_beside_prompts()) =>
            {
                d.reads_device_rows()
            }
            Drafting::Model(d) if d.holds_take_ins() && !plan.verify => None,
            Drafting::Model(d) if plan.chunks.is_empty() => d.reads_device_rows(),
            _ => None,
        };
        self.exec.set_hidden_on_device(on_device);
        // The MTP head's take-in from the device (see `mtp_device` above).
        if let Some((_, len, _, device)) = mtp_device {
            self.exec.set_hidden_on_device(Some(device));
            self.exec
                .set_hidden_on_device_from(spec::take_in_host_from(len));
        }
        // Prompt log probabilities: a long tail's rows are scored as they are computed (#1468).
        let mut scores = prompt_lp::StepScores::default();
        if !decoding.is_empty() {
            let rows = |s: &SeqInput<'_>| s.logits.rows(s.tokens.len());
            scores.skip(groups[0].seqs.iter().map(rows).sum());
        }
        for &(i, len) in &plan.chunks {
            let s = &prefilling[i];
            let end = s.n_past + len;
            match s.active.prompt_logprobs {
                Some(p) => scores.chunk(p, len, end, &s.prompt),
                None => scores.skip(usize::from(end == s.prompt.len())),
            }
        }
        self.step_scores = None;
        let mut tail_use = crate::model::core::TailUse::Whole;
        if scores.any() {
            let (scores, read) = scores.reader();
            self.step_scores = Some(scores);
            tail_use = crate::model::core::TailUse::Read(read);
        }
        self.exec.set_tail_use(tail_use);
        self.clock.lap(host_time::Phase::Pack, &mut at);
        if plan.stops {
            let (sent, taken) = self.arrived.watch();
            self.exec.set_prompt_stop(sent, taken);
        }
        self.work_before = crate::ggml::stage_graph::stats::step_work();
        let t_step = Instant::now();
        let out = self.exec.step(&groups).map_err(|e| e.to_string());
        // `--auto-recover-memory`: only this pass failing runs again smaller; after it ran, an
        // error (a draft model's step in `finish_step`) fails the requests.
        self.last_prompt_step = auto_recover::retry_step(prompt_step, out.is_err());
        self.settle_captures(asked, out.is_ok());
        self.tell_steps_room();
        let out = out?;
        let step_ms = t_step.elapsed().as_secs_f64() * 1e3;
        self.clock.lap(host_time::Phase::Exec, &mut at);
        drop(groups);
        drop(pad);
        drop(fed);
        // Ended early for a request that arrived: the chunk is what ran of it.
        if let (Some(ran), [(_, len)]) = (self.exec.take_prompt_ran(), &mut plan.chunks[..]) {
            *len = ran;
        }
        self.finish_step(plan, out, step_ms, decoding, prefilling, 0, batch)
    }

    /// Whether `--spec-block-window` picks the window of `seqs` drafting sequences: one, under
    /// a block drafter's depth policy (not `--spec-fixed` or `--deterministic`).
    fn block_window_solo(&self, seqs: usize) -> bool {
        self.spec_config.block_window
            && seqs == 1
            && self.depth.as_ref().is_some_and(|d| d.is_block())
    }

    /// A step's plan: drops cancelled prompts, has the model-free drafters propose, grows the
    /// decoding sequences' block tables and picks the prompt chunks within the token budget.
    /// `batch`: the decoding sequences of the whole batch (with groups in flight, of every
    /// group), which drafting is gated on. `None`: nothing to run.
    fn plan_step<'t>(
        &mut self,
        decoding: &mut [Seq<'t>],
        prefilling: &mut Vec<Seq<'t>>,
        batch: usize,
    ) -> Result<Option<StepPlan>, String> {
        // Cancelled prompts stop before their next chunk.
        let mut i = 0;
        while i < prefilling.len() {
            if prefilling[i].active.cancelled() {
                let mut seq = prefilling.remove(i);
                seq.active
                    .finish(&mut self.outbox, FinishReason::Cancelled, None);
                self.release(&mut seq);
            } else {
                i += 1;
            }
        }
        // Every prompt cancelled and nothing decoding (a shutdown with requests in flight):
        // nothing to run.
        if decoding.is_empty() && prefilling.is_empty() {
            return Ok(None);
        }
        // Drafts: model-free drafters propose now (model drafters did after the last step).
        // Every decoding sequence then feeds `n_tok` tokens: its last one, its drafts, padding.
        let mut n_tok = 1;
        let mut depths = adaptive::StepDepth::default();
        let decode_batch = batch;
        // What the gate of drafters following acceptance weighs: with the prompts still
        // prefilling and the requests waiting (`--spec-gate-queued`, model drafters only).
        let gate_batch = crate::spec::adaptive::gate_batch(
            decode_batch,
            prefilling.len() + self.waiting_now,
            &self.spec_config,
        );
        // `--spec-block-window`: one sequence decoding in the whole batch (with groups in
        // flight, of every group), under a block drafter's depth policy.
        let block_window = self.block_window_solo(batch);
        let n_vocab = self.exec.model().hp.n_vocab as usize;
        if self.spec_k > 0 {
            for seq in decoding.iter_mut() {
                let cap = if seq.drafter.is_some() {
                    seq.adaptive_cap(&self.spec_config, decode_batch, self.max_ctx, &mut depths)
                } else {
                    // Model drafts were selected after the previous target step. Recheck
                    // load now without advancing the probe cadence a second time. The depth
                    // policy's drafters follow `--spec-gate-cost-model`.
                    // Drafters following acceptance keep up to `--spec-gated-depth` there, the
                    // gate counting what is queued as their drafts' did: a draft made below it
                    // is cut to that depth once the queue crosses it.
                    let gated = !self.spec_config.fixed
                        && if self.depth.is_some() {
                            crate::spec::adaptive::cost_model_gated(decode_batch, &self.spec_config)
                        } else {
                            gate_batch >= self.spec_config.max_batch
                        };
                    draft_cap(
                        if seq.active.constrained() {
                            0
                        } else if gated && self.depth.is_some() {
                            0
                        } else if gated {
                            self.spec_k
                                .min(crate::spec::adaptive::gated_depth(&self.spec_config))
                        } else {
                            self.spec_k
                        },
                        seq.active.max_tokens,
                        seq.active.generated,
                        self.max_ctx,
                        seq.n_past,
                    )
                };
                if let Some(d) = &mut seq.drafter {
                    seq.draft = Draft::default();
                    d.propose(&seq.history, cap, &mut seq.draft.tokens);
                }
                seq.draft.tokens.truncate(cap);
                // A drafter's pick from NaNs is no token (#1496): never fed to the model.
                if let Some(at) = (seq.draft.tokens.iter()).position(|&t| t as usize >= n_vocab) {
                    seq.draft.tokens.truncate(at);
                }
                // `--verify-warmup`: a head's early stop, as its graph differs.
                if let Some((_, drafts)) = self.warm_depths.as_ref().and_then(|w| w.now) {
                    seq.draft.tokens.truncate(drafts);
                }
                let made = seq.draft.tokens.len();
                seq.active.cut_at_trigger(&mut seq.draft);
                seq.active.cut_at_budget(&mut seq.draft.tokens);
                seq.cut_tree(cap);
                let mut n = seq.draft.tokens.len();
                // `--spec-block-window`: a lone sequence's block, verified only as far as its
                // drafts' stated chances pay for their rows.
                if let (true, Some(d), None) = (block_window, &self.depth, &seq.drafter)
                    && n > 0
                    && seq.draft.confidence.len() >= made
                {
                    let block = n;
                    n = d.draft_window(&seq.draft, made);
                    draft_log(|| {
                        let c = &seq.draft.confidence[..block];
                        let cs: Vec<String> = c.iter().map(|x| format!("{x:.4}")).collect();
                        format!(
                            "B {block} {n} {} | {}",
                            cs.join(" "),
                            d.block_window_debug(c)
                        )
                    });
                    // The drafts it drops are never judged: the step records its acceptance
                    // as capped at the window, not as the drafter falling short of its cap.
                    if n < seq.draft.tokens.len() {
                        seq.draft_cap = n;
                    }
                    seq.draft.tokens.truncate(n);
                    seq.draft.confidence.truncate(n);
                }
                seq.draft.probs.truncate(n);
                n_tok = n_tok.max(1 + seq.draft.tokens.len());
            }
        }
        // What a step that failed had added is not this one's.
        if let Some(r) = &mut self.repeat {
            r.now = None;
        }
        let block = self.whole_block(decoding, batch);
        // `--spec-draft-tree`: trees or lines, of as many rows as their chances pay for.
        let tree_rows =
            if self.trees_at(batch) && self.warm_depths.as_ref().is_none_or(|w| w.now.is_none()) {
                self.plan_trees(decoding)
            } else {
                decoding.iter_mut().for_each(|s| s.draft.tree = None);
                None
            };
        n_tok = tree_rows.unwrap_or(n_tok);
        let verify = n_tok > 1;
        if verify && tree_rows.is_none() {
            n_tok = verify_rows(
                n_tok - 1,
                self.depth.is_some().then_some(self.mtp_k),
                // The gate count the drafts were capped by: with the prompts and requests
                // still queued (`--spec-gate-queued`).
                gated_pad_k(
                    // Not to the rows only `--spec-draft-repeat` takes.
                    if self.repeat.is_some() {
                        self.spec_config.k
                    } else {
                        self.spec_k
                    },
                    gate_batch,
                    &self.spec_config,
                    self.depth.is_some(),
                )
                // Never fewer rows than a draft made.
                .max(n_tok - 1),
                // The block window picks the rows itself.
                self.spec_config.pad_longest || block_window,
            );
        }
        // `--spec-draft-repeat`: more drafts behind a whole block, where they pay.
        if let (Some(block), [seq]) = (block, &mut *decoding)
            && let Some(rows) = self.draft_on(seq, block, n_tok)
        {
            n_tok = rows;
        }
        for seq in decoding.iter_mut() {
            self.grow_step(seq, seq.n_past + n_tok)?;
        }
        // A long prompt borrows the expert cache's VRAM for staging and big steps; a short one
        // (`LongPrompts::short_min_tokens`) borrows it for staging only: its steps keep the
        // chunks and micro-chunks of an unlent cache, so its outputs stay the same.
        let left = |s: &Seq<'_>| s.prompt.len() - s.n_past;
        let long = prefilling.iter().any(|s| self.lends_for(s) == Some(true));
        let short = !long && prefilling.iter().any(|s| self.lends_for(s).is_some());
        // A restore's refill maps the slot VRAM a lend builds its staging on; a lend that
        // stops that thread at a layer boundary stages against a mix it cannot map
        // (`refill_in_flight`). A short prompt runs unstaged meanwhile - as when the cache
        // cannot lend at all - and the next step's lend finds a settled cache. A long prompt
        // (#1369) lends now and lets the refill finish first: its first step can take the
        // whole prompt (up to `pipeline_prompt` tokens), so deferred, every step of a prompt
        // right after another long one ran unstaged (~3.3K tokens on 2 V100s: 3.8 s, 0.9 s
        // lent).
        let in_flight = (long || short) && !self.lent && self.exec.expert_refill_in_flight();
        if in_flight && long {
            self.exec.set_lend_finishes_refill();
        }
        let refilling = in_flight && !long;
        if refilling {
            tracing::debug!("expert cache: a lend waits for the restore's slot refill");
        }
        if (long || short) && !self.lent && !refilling {
            let end = prefilling.iter().map(|s| s.prompt.len()).max().unwrap_or(0);
            // Every prompt's tokens: they share the big steps a lend sizes for (#37).
            let longest = prefilling.iter().map(left).max().unwrap_or(0);
            // #1369: a short prompt's lend unmaps only the slot tails its staging takes.
            let lean = !long && !self.kv_tier && lean_short_lend();
            self.lend_cache(prefilling.iter().map(left).sum(), longest, end, lean);
            self.can_lend.tried(prefilling.iter().map(|s| s.id));
            self.lent_short = !long;
            self.short_gated = self.lent && !long && self.short_gate;
            // `--kv-vmm-keep` with `--glm-parallel-decode` (#1174): a long prompt that will
            // pass the kept blocks maps the KV pools' tail now, while the VRAM the lend just
            // freed is free. Mapped mid-prompt, the prompt steps' buffers had taken it first
            // (cuMemCreate out of memory on 4 V100s with 16 sequences). The same blocks
            // and bits, mapped a few steps earlier.
            // The bounded host tier's lend (#37) too: its passes are sized to the VRAM free
            // once the tail is mapped (sized before, a 12K prompt's one pass found 960 MiB
            // less than planned and its buffer spilled into host memory).
            if long
                && self.lent
                && (self.exec.model().glm_par.is_some() || self.kv_tier)
                && self.kv_lend.as_ref().is_some_and(|l| !l.full())
            {
                let need = prefilling
                    .iter()
                    .map(|s| {
                        (s.prompt.len() + 1)
                            .div_ceil(KV_BLOCK)
                            .saturating_sub(s.table.blocks().len())
                    })
                    .sum();
                // #1196: resumed prefixes held in host memory go back to VRAM with the rest.
                let resume = self.kv_lend.as_ref().is_some_and(|l| {
                    l.host_held > 0
                        && prefilling
                            .iter()
                            .any(|s| s.blocks.iter().any(|&b| b >= l.keep as u32))
                });
                let first = self.kv_lend.as_ref().is_some_and(|l| !l.grown);
                let mapped = self.kv_make_room(need, resume)?;
                if mapped && self.kv_tier && (first || self.tier_fresh) {
                    self.size_tier_pass();
                }
            }
        }
        // The bounded host tier's lend (#37): sequences whose prompts and replies
        // (`max_tokens`) will pass the kept blocks map the tail while the prompt is read,
        // before the first token. Mapped in the middle of a reply, the lend and restore of
        // the expert cache around it stalled the stream for half a second.
        // Passes are sized again when the tail is first mapped, and when more of it is before
        // the lend's first pass (#37: mapped in parts); later the split stays.
        if self.kv_tier
            && !prefilling.is_empty()
            && self.kv_lend.as_ref().is_some_and(|l| !l.full())
        {
            let ahead = kv_vmm::tier_blocks_ahead(
                (prefilling.iter().chain(decoding.iter()))
                    .map(|s| (s.need_ahead(), s.table.blocks().len())),
            );
            let first = self.kv_lend.as_ref().is_some_and(|l| !l.grown);
            let mapped = self.kv_make_room(ahead, false)?;
            if mapped && self.lent && (first || self.tier_fresh) {
                self.size_tier_pass();
            }
        }
        // Mapped in parts: before the step is sized to the VRAM free now ([`Self::fit_big_step`]).
        // Mapped after, a prompt's first step found the tail's part of it gone, failed and ran
        // again at half the size.
        if long && self.lent && self.kv_parts() {
            let need = (prefilling.iter())
                .map(|s| {
                    (s.prompt.len() + 1)
                        .div_ceil(KV_BLOCK)
                        .saturating_sub(s.table.blocks().len())
                })
                .sum();
            self.kv_make_room(need, false)?;
        }
        // A long prompt turns a short lend into a long one until the cache is restored (the
        // rest of a long prompt keeps big steps), with all of the VRAM a long lend frees.
        if long {
            self.lend_rest();
            self.lent_short = false;
            self.short_gated = false;
        }
        // #37: a short prompt's lend builds an unlent step's ops over the staged copies. When
        // that fails (its flush of the last step's work), the cache keeps the other kind of
        // lend's ops, which this plan's chunks do not match: the step fails instead.
        self.exec
            .set_short_lend(self.short_gated)
            .map_err(|e| format!("could not mark the short prompt's lend: {e}"))?;
        // #37: a step that runs without the lend lets the expert cache's lent tails take
        // their VRAM back as it starts, so its after-step can swap over every slot.
        if !self.lent
            && self.wait_refill_at_admit()
            && let Err(e) = self.exec.experts_step_unlent()
        {
            tracing::warn!(error = %e, "could not refill the expert cache");
        }
        // #1369 `--expert-grouped`: prompt graphs built while lent experts were read from host
        // memory go once the refill brought them back (the op skips such layers).
        if !self.lent
            && let Err(e) = self.exec.experts_home_graphs()
        {
            tracing::warn!(error = %e, "could not drop the prompt graphs after the refill");
        }
        // Plan as a long prompt: big steps over the borrowed cache.
        let big = self.lent && !self.lent_short;
        if self.lent && !big {
            self.exec.set_pipeline_micro(self.micro);
            self.exec.set_micro_taper(0);
        } else if big {
            self.exec.set_micro_taper(self.long.taper);
        }
        let long_batch = if decoding.is_empty() {
            self.long.alone_tokens.max(self.long.batch_tokens)
        } else {
            self.long.batch_tokens
        };
        // The bounded host tier: passes of what the lend left free, the prompt in equal ones.
        let tier_pass = big && self.tier_cap.planned > 0;
        let max_batch = if tier_pass {
            // #37: a lone prompt's passes take the fit where that is as many (the same split);
            // beside other prompts the planned cap (their share of the budget stays).
            let left: usize = prefilling.iter().map(|s| s.prompt.len() - s.n_past).sum();
            // The lent step is measured for the first lone prompt longer than the step
            // measured (a shorter one's buffer is smaller than the step's): an 8K prompt's
            // lend pays no measure and no reallocation for it.
            let unmeasured = self
                .tier_step
                .is_some_and(|s| s.lent.is_none() && left > s.tokens);
            if self.tier_fresh && prefilling.len() == 1 && unmeasured {
                self.measure_tier_pass();
                self.size_tier_pass();
            }
            let fit_only = ssd_tier::tier_fit_only();
            let p = self.tier_cap;
            let take = if prefilling.len() == 1 {
                p.take(left, fit_only)
            } else {
                p.planned
            };
            let short = p.fit < p.planned && !p.same_count(left);
            if self.tier_fresh && !fit_only && prefilling.len() == 1 && short {
                tracing::warn!(
                    tokens = left,
                    pass_tokens = p.planned,
                    fit_tokens = p.fit,
                    "host expert tier: a staged pass may spill into host memory (fitting \
                     the VRAM left would take a pass more)"
                );
            }
            self.tier_fresh = false;
            self.long.lent_budget(take)
        } else if big {
            self.long.lent_budget(long_batch.max(self.max_batch_tokens))
        } else {
            self.max_batch_tokens
        };
        // The big steps' default (#1375) is for a prompt alone in its step: a step with
        // decoding rows or other prompts keeps the default step's size (one grid cell), so it
        // cuts its prompts where the default steps do.
        let shared_step = !(decoding.is_empty() && prefilling.len() == 1);
        // `--deterministic` with the cold tier: prompts of a step not run alone keep their
        // blocks and states off the tier (a lone cold run of them takes other steps).
        if !conv_tier::det_step_fit(self.conv_det, decoding.len(), prefilling.len()) {
            for s in prefilling.iter_mut() {
                s.conv_shared = true;
            }
        }
        let max_batch = grid::shared_step_cap(max_batch, self.prompt_shared_cell, shared_step);
        // The cold tier's revive point inside a lone long prompt ([`conv_tier::lent_cut`]):
        // its big step would hold the whole prompt, so no step end (and no state) inside it.
        let max_batch = match prefilling.first() {
            Some(s)
                if big
                    && !tier_pass
                    && !shared_step
                    && self.conv_live()
                    && !self.stateless()
                    && s.media().is_none() =>
            {
                conv_tier::lent_cap(
                    max_batch,
                    s.n_past,
                    s.prompt.len(),
                    self.conv_unit(),
                    self.long.min_tokens,
                    self.prefill_even,
                )
            }
            _ => max_batch,
        };
        // On one GPU a big step is one graph: no bigger than fits the VRAM free now (#1530).
        let max_batch = self.fit_big_step(
            big && !tier_pass,
            max_batch,
            decoding,
            prefilling,
            (n_tok, verify),
        );
        // A big step over several stages that holds more than the first prompt's chunk (#707):
        // the first prompt leads, as many tokens as it would take alone, run as micro-chunks;
        // the decoding sequences and the other prompts ride ahead of it as one micro-chunk of
        // at most the micro-chunk's tokens (`Executor::set_pipeline_riders`). One graph of all
        // of them (8K prompts: 3.3 GB per 8K tokens) spilled into host memory. Without rings:
        // their chunks are already small.
        let riders = big && self.exec.n_stages() > 1 && self.exec.kv_ring().is_none();
        self.exec.set_pipeline_riders(riders);
        let mut micro = 0;
        if big {
            let left: usize = match prefilling.first() {
                Some(lead) if riders => lead.prompt.len() - lead.n_past,
                _ => prefilling.iter().map(|s| s.prompt.len() - s.n_past).sum(),
            };
            micro = self.capped(
                self.long
                    .micro_for(left.min(max_batch), self.exec.n_stages()),
            );
            self.exec.set_pipeline_micro(micro);
        }
        // What the riders may take besides the decoding sequences' rows.
        let mut ride = micro.saturating_sub(decoding.len() * n_tok);
        let mut budget = max_batch.saturating_sub(decoding.len() * n_tok);
        // A prompt alone over several stages: a long step of micro-chunks (each a graph of at
        // most the micro-chunk), pipelined over the stages.
        let alone =
            self.pipeline_prompt > 0 && !big && decoding.is_empty() && prefilling.len() == 1;
        if alone {
            budget = budget.max(self.pipeline_prompt);
        }
        // `--pipeline-auto` (#1467): the prompt in as few steps as it takes, its micro-chunks
        // sized by what is left of it. Every other step has the sizes it has without.
        let auto = alone && self.pipe_auto > 0;
        let (mut auto_step, mut auto_stops) = (0, false);
        if auto {
            let left = prefilling[0].prompt.len() - prefilling[0].n_past;
            // A request that arrives ends the step between two micro-chunks, unless something in
            // it needs the whole chunk (states saved inside it, scored rows) or the steps must
            // not depend on when requests arrive (`--deterministic`).
            let s = &prefilling[0];
            let end = s.n_past + left.min(pipe_auto::STEP);
            auto_stops = !self.steady_steps
                && self.exec.prompt_steps_stop()
                && s.active.prompt_logprobs.is_none()
                && s.saves.iter().all(|&(at, _)| at >= end);
            auto_step = pipe_auto::step(left, auto_stops).max(1);
            budget = budget.max(auto_step);
            let micro = pipe_auto::micro(auto_step, self.exec.n_stages(), self.pipe_auto);
            self.exec.set_pipeline_micro(self.capped(micro));
        } else if self.pipe_auto > 0 && !self.lent {
            self.exec.set_pipeline_micro(self.micro);
        }
        // The gather attention path materializes `n_kv × chunk × n_head` scores, so its
        // chunks stay at --prefill-chunk; paged attention does not, and a bigger chunk reads
        // the weights (every routed expert, in a MoE) once for more tokens. Sparse attention
        // whose steps page (Qwen3.8-Flash-Next's paged sparse op, `Executor::steps_paged`)
        // takes a prompt alone in the same pipelined steps (#1368): in steps of a chunk each
        // stage waited for the one before it (a 1,024-token prompt over 2 V100s with the
        // expert cache: 3.0 s, pipelined 2.3 s). The micro-chunks are the chunks' graphs.
        let chunk = if alone && (self.exec.paged() || self.exec.steps_paged()) {
            // Micro-chunks of at most the ring step (see above).
            if auto {
                auto_step
            } else {
                self.pipeline_prompt
            }
        } else if self.exec.kv_ring().is_some() {
            // A step of a sequence must fit its rings (with the window before it).
            self.ring_step
        } else if self.exec.paged() {
            usize::MAX
        } else if big {
            // A borrowed cache stages every expert per step: the longer the better.
            long_batch
        } else {
            self.prefill_chunk
        };
        let chunk = grid::shared_step_cap(chunk, self.prompt_shared_cell, shared_step);
        // `--auto-recover-memory` (#1397): after a prompt step ran out of GPU memory, smaller
        // ones until the engine idles (no cap otherwise: the plan is as before).
        let oom_cap = self.auto_recover.as_ref().map_or(0, |a| a.cap());
        let chunk = auto_recover::capped(chunk, oom_cap);
        budget = auto_recover::capped(budget, oom_cap);
        // And a big step on one GPU that did not get its buffer, until the cache is restored.
        let chunk = auto_recover::capped(chunk, self.big_steps.cap());
        budget = auto_recover::capped(budget, self.big_steps.cap());
        // `--itl-target` / `--ttft-target`: the budget the targets allow, prompts at risk first,
        // judged at the steps they get (within the cap above).
        if self.slo.is_some() {
            budget = self.slo_budget(decoding, prefilling, n_tok, chunk, budget);
        }
        // Prompts always make some progress, even under a full decode batch.
        if budget == 0 && !prefilling.is_empty() {
            budget = KV_BLOCK;
        }
        // But after a long prompt step the writing chats have some steps alone (#1409).
        if !decoding.is_empty() && self.floor_owes(decoding) {
            budget = 0;
        }
        let mut chunks = Vec::new();
        let mut cuts = Vec::new();
        // The lone chunk's fold (`StepPlan::fold`).
        let mut fold = 0;
        let bidir = self.exec.model().hp.arch.image_tokens_bidirectional();
        let lone_leads = self.leads_in_micros(decoding.is_empty() && prefilling.len() == 1);
        for (i, seq) in prefilling.iter_mut().enumerate() {
            let take = if riders && !chunks.is_empty() {
                chunk.min(budget).min(ride)
            } else {
                chunk.min(budget)
            };
            if take == 0 {
                break;
            }
            // The most this step can hold of the prompt (the batch, rings and riders allow it).
            let room = take;
            // A prompt's first chunk: one grid cell under the big steps' default (#1375).
            let take = grid::first_take(take, self.prompt_first_cell, seq.stepped);
            let take = if self.prefill_even || tier_pass {
                even::even_take(
                    seq.prompt.len() - seq.n_past,
                    take,
                    crate::model::core::KV_BLOCK,
                )
            } else {
                take
            };
            let lead = i == 0 && lone_leads;
            let end = self.save_cut(seq, (seq.n_past + take).min(seq.prompt.len()), lead);
            // `--prompt-step-grid`: whole cells of the grid, the part past them alone, so the
            // chunk ends are those of grid-sized steps (even steps choose their own sizes); a
            // long enough last part of the prompt joins the cells' step where every MoE router
            // runs on Legion's kernel ([`grid::fold_min`]).
            // Where the fold took the last part in: its offset in the chunk (`grid::fold_at`).
            let mut folded = 0;
            let end = if self.prefill_even || tier_pass {
                end
            } else {
                let at_end = end == seq.prompt.len();
                let (grid, fold) = (self.prompt_grid, self.prompt_grid_fold);
                folded = grid::fold_at(end - seq.n_past, grid, fold, at_end);
                seq.n_past + grid::grid_take_folded(end - seq.n_past, grid, fold, at_end)
            };
            let folded_end = end;
            // An image whose tokens see each other runs in one step (#1217): a step stops at
            // its start, the next takes it whole, past the room when it is longer (up to the
            // largest image, which the rings hold). Text steps keep their room.
            let end = match seq.media() {
                Some(m) if bidir => m.uncut(seq.n_past, end, room.max(self.image_step)),
                _ => end,
            };
            // A prompt alone over several stages whose step ends at an anchor (#1369): the
            // steps after it in this one, pipelined (`anchor_cuts`).
            let end = if alone && !tier_pass {
                let (end, c) = self.anchor_cuts(seq, end, room);
                cuts = c;
                end
            } else {
                end
            };
            let len = end - seq.n_past;
            if len == 0 {
                continue;
            }
            // A chunk cut again after the fold (an image, an anchor) is no fold.
            if folded > 0 && end == folded_end {
                fold = folded;
            }
            self.grow_step(seq, end)?;
            seq.stepped = true;
            budget = budget.saturating_sub(len);
            // A lead of at most a micro-chunk runs in one graph with the riders: they share it.
            if !chunks.is_empty() || len <= micro {
                ride = ride.saturating_sub(len);
            }
            chunks.push((i, len));
        }
        // Images longer than the prompt steps the cache was sized beside (#1488).
        let mut image = false;
        if self.image_step > self.ring_step {
            let long = |&&(i, len): &&(usize, usize)| {
                bidir && len > self.ring_step && prefilling[i].media().is_some()
            };
            let depths: Vec<usize> = (chunks.iter().filter(long))
                .map(|&(i, len)| (prefilling[i].n_past + len).next_multiple_of(256))
                .collect();
            if !depths.is_empty() {
                let bytes = self.exec.compute_bytes_all();
                self.before_image.get_or_insert(bytes);
                self.make_image_room(&depths, chunks.len() > depths.len())?;
                image = true;
            }
        }
        // Prompts that read further back than the planned buffers copy (#1409).
        self.make_copy_room(prefilling, &chunks, image);
        // The lead last: its micro-chunks follow the riders' (rows in the order of groups,
        // which are the chunks').
        if riders && chunks.len() > 1 {
            chunks.rotate_left(1);
        }
        // `--long-micro-even`: equal micro-chunks over the prompt chunk as planned (only a
        // lone prompt chunk is cut into micro-chunks).
        if big
            && self.long.even
            && let [(_, len)] = chunks[..]
        {
            let micro = self.capped(self.long.even_micro(len, self.exec.n_stages()));
            self.exec.set_pipeline_micro(micro);
        }
        if self.slo.is_some() {
            self.slo_planned(decoding, prefilling, n_tok, &chunks);
        }
        // Only a prompt chunk alone in its step keeps its fold.
        let fold = if decoding.is_empty() && chunks.len() == 1 {
            fold
        } else {
            0
        };
        Ok(Some(StepPlan {
            stops: auto_stops,
            n_tok,
            verify,
            depths,
            trees: decoding.iter().map(|s| s.tree_rows(n_tok)).collect(),
            chunks,
            cuts,
            fold,
        }))
    }

    /// After a step (`out`, `step_ms` long) of the plan `plan`: samples, accepts drafts,
    /// commits, drafts the next step's tokens, moves finished prompts to `decoding` and lets
    /// finished sequences go. `decoding` holds state slots `base..` in order; `batch` is as
    /// for [`Self::plan_step`].
    #[allow(clippy::too_many_arguments)]
    fn finish_step<'t>(
        &mut self,
        plan: StepPlan,
        out: crate::model::core::StepOutput,
        step_ms: f64,
        decoding: &mut Vec<Seq<'t>>,
        prefilling: &mut Vec<Seq<'t>>,
        base: usize,
        batch: usize,
    ) -> Result<(), String> {
        let StepPlan {
            n_tok,
            verify,
            mut depths,
            chunks,
            ..
        } = plan;
        #[cfg(test)]
        let out = (self.faults).apply(out, decoding, prefilling, &chunks, n_tok);
        let mut at = Instant::now();
        let sampling = at;
        // A decode or verify step alone (no prompt chunk) times the target for the depth policy.
        let timed_rows =
            (chunks.is_empty() && !decoding.is_empty()).then(|| decoding.len() * n_tok);
        // Of a verify step's rows, those that carry drafts (the rest pad its shape).
        let drafted: usize = if verify {
            decoding.iter().map(|s| s.draft.tokens.len()).sum()
        } else {
            0
        };
        // The context the decoding sequences read (the depth policy's costs grow with it).
        let span = decoding.iter().map(|s| s.n_past + n_tok).max().unwrap_or(0);

        // Shared with the take-ins left for the next step ([`DeferredTakeIn`]).
        let hidden = std::sync::Arc::new(out.hidden);
        // Or the same rows still on the device ([`ModelDrafter::step_device`]).
        let hidden_dev = out.hidden_dev;
        let tail_error = out.tail_error;
        // A row without a pick has `NO_TOKEN` in its place (#1266, #1496).
        let n_vocab = self.exec.model().hp.n_vocab as usize;
        let mut rows = (out.argmax.into_iter())
            .map(|t| super::sampling::device_token(t, n_vocab))
            .zip(out.rows)
            .zip(out.kept.into_iter().chain(std::iter::repeat(Vec::new())))
            .map(|((t, row), kept)| (t, row, kept));
        let mut copies = Vec::new();
        let mut commits = Vec::new();
        let mut done = Vec::new();
        // Per finished sequence: the tokens its recurrent state holds ([`Self::save_end`]).
        let mut done_at = Vec::new();
        let mut step_spec = SpecCounters::default();
        // Per decoding sequence: (first position run, positions kept).
        let mut ran = Vec::with_capacity(decoding.len());
        // And the rows they are, for a tree's kept path with gaps between its rows (else empty).
        let mut paths = Vec::with_capacity(decoding.len());
        let mut step_trees = crate::spec::tree::TreeCounters::default();
        // The drafts `--spec-draft-repeat` added to the step.
        let mut added = 0;
        let mut step_repeat = crate::spec::repeat::RepeatCounters::default();
        // Tokens sampled this step, a sequence's last (its stop, or the length cap) included,
        // as for the prompts that end on their first token below.
        let mut sampled = 0u64;
        // Drafters, warm sequences and a preempted sequence's recompute read the tokens so far (a
        // reply without a limit may be recomputed whatever the admission).
        let keep_history = self.spec_k > 0 || self.warm_on || self.reads_again() || self.end_saves;
        // Whether a row's device argmax is the host argmax of its logits (#695).
        let exact = self.exec.model().hp.arch.argmax_first_of_ties();
        // A verify step over machines (#1176): every sequence's drafts are verified before any
        // of the step's text is made, so the other ranks get the commit as soon as its counts
        // are known instead of after the detokenizer, the stream sends and the stop strings
        // ([`early_commit`]). `early`: the pairs sent, which this rank then commits.
        let mut verified_early = Vec::new();
        let mut early = None;
        if verify
            && self.exec.early_commits()
            && decoding.iter().all(|s| early_commit::plain(&s.active))
        {
            verified_early = (decoding.iter_mut())
                .map(|seq| verify_drafts(seq, &mut rows, n_tok, exact, &self.stop_tokens))
                .collect();
            let stop = &self.stop_tokens[..];
            let ends = (decoding.iter().zip(&verified_early))
                .any(|(s, v)| early_commit::may_end(&s.active, s.n_past, &v.o, stop));
            if !ends {
                let pairs = early_commit::pairs(base, &verified_early);
                if self.exec.mirror_commit(&pairs) {
                    early = Some(pairs);
                }
            }
        }
        let mut verified_early = verified_early.into_iter();
        for (i, seq) in decoding.iter_mut().enumerate() {
            let start = seq.n_past;
            let mut appended = Vec::new();
            let mut finished = false;
            // A tree's rows it keeps, where they are not the first ones.
            let mut path = Vec::new();
            if !verify || seq.active.constrained() {
                seq.n_past += 1;
                let mut row = rows.next().expect("a logits row per decoding sequence");
                if verify {
                    for _ in 1..n_tok {
                        rows.next();
                    }
                }
                let row = seq.active.row(&mut row, exact, &self.stop_tokens);
                match seq
                    .active
                    .advance(row, seq.n_past, &self.stop_tokens, &mut self.outbox)
                {
                    Some(t) => {
                        seq.next = t;
                        appended.push(t);
                    }
                    None => finished = true,
                }
                if verify && !finished {
                    commits.push((base + i, 1));
                    self.trim(seq, seq.n_past);
                }
            } else {
                let mut v = match verified_early.next() {
                    Some(v) => v,
                    None => verify_drafts(seq, &mut rows, n_tok, exact, &self.stop_tokens),
                };
                // Drafts after an accepted end-of-generation token (or a tool call's opener)
                // were never verified (the step ended on an accepted draft: no token was
                // picked after it).
                let verified = if v.o.appended.len() == v.o.accepted {
                    v.o.accepted
                } else {
                    v.drafts.tokens.len()
                };
                // What the depth and tree policies learn from: the drafter's own drafts.
                let more = self.learn_repeat(&mut v, &mut step_repeat);
                added += more;
                let own = v.drafts.tokens.len() - more;
                let (own_judged, own_right) = (verified.min(own), v.o.accepted.min(own));
                self.learn_trees(&v, own_judged, n_tok, &mut step_trees);
                let Verified {
                    drafts,
                    o,
                    mut raw,
                    path: walked,
                } = v;
                let tree = drafts.tree.is_some();
                if let Some(c) = &mut seq.active.spec {
                    c.record(verified, o.accepted);
                }
                step_spec.record(verified, o.accepted);
                crate::dashboard::hub::record_spec(verified, o.accepted);
                // The n-gram's drafts teach the n-gram's estimates, not the head's.
                // A tree's teach only its own policy: they are no chain of one depth.
                let head = !seq.ngram_verified(drafts.tokens.len(), o.accepted) && !tree;
                if head {
                    seq.adaptive.record(own, own_right);
                    seq.adaptive.record_chain(seq.draft_cap, own, own_right);
                    if let Some(p) = &mut self.seq_prior {
                        p.record_chain(seq.draft_cap, own, own_right);
                    }
                }
                if let (Some(d), false) = (&mut self.depth, tree) {
                    // How far the head drafts: its own drafts only (cap 0 records none).
                    let cap = if head { seq.draft_cap } else { 0 };
                    d.record_drafts_judged(cap, own, own_judged, &drafts.confidence, own_right);
                    draft_log(|| {
                        format!(
                            "W {} {} {n_tok} {step_ms:.3}",
                            drafts.tokens.len(),
                            o.accepted
                        )
                    });
                }
                for (j, &t) in o.appended.iter().enumerate() {
                    seq.n_past += 1;
                    let row = StepRow::Picked(t, raw[j].take());
                    match seq
                        .active
                        .advance(row, seq.n_past, &self.stop_tokens, &mut self.outbox)
                    {
                        // The thinking budget's close took the token's place: the rows after
                        // it followed the model's token (the drafts end there, `cut_at_budget`).
                        Some(kept) if kept != t => {
                            seq.next = kept;
                            appended.push(kept);
                            break;
                        }
                        Some(t) => {
                            seq.next = t;
                            appended.push(t);
                        }
                        None => {
                            finished = true;
                            break;
                        }
                    }
                }
                // Not where the budget's close replaced a token: the rows after it are void.
                if o.poisoned && !finished && appended == o.appended {
                    seq.n_past += 1;
                    let row = StepRow::Poisoned;
                    (seq.active).advance(row, seq.n_past, &self.stop_tokens, &mut self.outbox);
                    finished = true;
                }
                if tree {
                    path = walked;
                    self.keep_tree(seq, start, &mut path)?;
                }
                if !finished {
                    commits.push((base + i, appended.len()));
                    let n_past = seq.n_past;
                    self.trim(seq, n_past);
                }
            }
            if (keep_history || seq.open_ended) && !appended.is_empty() {
                seq.history.extend(&appended);
                if let Some(d) = &mut seq.drafter {
                    d.accepted(&appended);
                }
                if let Some(ng) = &mut seq.ngram {
                    ng.appended(&appended);
                }
            }
            if finished {
                // A verify step left the state where the step started (finished sequences
                // are not committed), unless its commit went out early; a decode step
                // advanced it.
                done.push(i);
                let committed = early.is_some();
                if committed {
                    tracing::debug!(slot = base + i, "a sequence ended after its early commit");
                }
                done_at.push(early_commit::end_state(
                    verify, committed, start, seq.n_past,
                ));
            }
            sampled += appended.len() as u64 + u64::from(finished && !seq.active.poisoned);
            if path.iter().enumerate().all(|(j, &row)| j == row) {
                path.clear();
            }
            paths.push(path);
            ran.push((start, appended.len()));
        }
        let mut joined = Vec::new();
        let mut ended = Vec::new();
        // The step's logits rows so far, and the scores taken of them ([`prompt_lp`]).
        let mut row_at = decoding
            .iter()
            .map(|_| if verify { n_tok } else { 1 })
            .sum();
        let scores = self.step_scores.take();
        // Of `ended`: requests that sampled nothing, for want of memory for their prompt scores or
        // on a poisoned row.
        let mut failed = 0;
        // Preempted sequences that joined again (they sampled nothing).
        let mut rejoined = 0;
        for &(i, len) in &chunks {
            let seq = &mut prefilling[i];
            // Its rows of a scored prompt tail before the last one ([`prompt_lp`]).
            let end = seq.n_past + len;
            let mut last = None;
            if let Some(p) = seq.active.prompt_logprobs {
                let (first, n) = prompt_lp::scored_rows(p, len, end, seq.prompt.len());
                let all = prompt_lp::rows(p, len, end, seq.prompt.len());
                // A long tail's rows were scored as they were computed (#1468).
                let mut read = scores.iter().flat_map(|s| s.from(row_at));
                let scored: Vec<_> = (rows.by_ref().take(n))
                    .enumerate()
                    .filter_map(|(j, (_, row, _))| {
                        let read = read.next().flatten();
                        let pos = first + j + 1;
                        if row.is_empty() {
                            read
                        } else {
                            Some(prompt_lp::score(&row, pos, seq.prompt[pos], p.top))
                        }
                    })
                    .collect();
                row_at += all;
                // The row its first output token is sampled from: part of the tail too.
                last = (all > n).then(|| rows.next()).flatten();
                let no_last = last.as_ref().is_some_and(|(_, row, _)| row.is_empty());
                // Not computed: this request ends with the error, the others go on.
                if scored.len() < n || no_last {
                    seq.n_past += len;
                    let e = tail_error.clone();
                    let e =
                        e.unwrap_or_else(|| "the prompt's log probabilities are missing".into());
                    seq.active.fail(&mut self.outbox, e);
                    ended.push(i);
                    failed += 1;
                    continue;
                }
                // Scored by a row of NaNs (then the prompt's K/V holds them too).
                if scored.iter().any(|s| s.logprob.is_nan()) {
                    seq.n_past += len;
                    seq.active.poison(&mut self.outbox, seq.n_past);
                    ended.push(i);
                    failed += 1;
                    continue;
                }
                seq.active.send_prompt_logprobs(scored);
            } else {
                row_at += usize::from(end == seq.prompt.len());
            }
            seq.n_past += len;
            if let Some(&(at, kind)) = seq.saves.first()
                && at == seq.n_past
            {
                seq.saves.remove(0);
                if let Some(s) = self.save_state(&seq.cache_key()[..seq.n_past], kind, None) {
                    if let Some(b) = s.dropped {
                        self.pool.decref(b);
                    }
                    copies.push((Pool::Seq, seq.slot, Pool::Saved, s.slot));
                    // The cold tier snapshots block-aligned prompt saves too.
                    // Spaced checkpoints are thinned on the way to the disk: the tier
                    // keeps every anchor, the last four spaced points of the prompt, and one
                    // per `state_stride` older points. A revive already walks back to the
                    // deepest boundary with a state, so thinning costs re-prefill, never a
                    // miss: the saved RAM and disk go to more conversations.
                    // Only at the revive unit's multiples ([`conv_tier::revive_point`]): a
                    // state anywhere else is never resumed from.
                    if self.conv_live()
                        && !(self.conv_det && seq.conv_shared)
                        && seq.n_past.is_multiple_of(self.conv_unit())
                    {
                        let stride = self.conv.as_ref().expect("checked").cfg().state_stride;
                        let step = self.prefix_interval.div_ceil(KV_BLOCK) * KV_BLOCK;
                        let keep = kind != SaveKind::Spaced
                            || stride == 0
                            || step == 0
                            || seq.prompt.len().saturating_sub(seq.n_past) <= 4 * step
                            || seq.n_past % (stride * step) == 0;
                        if keep {
                            let salt = conv_tier::det_salt(self.conv_det, seq.cache_key().len());
                            let chain =
                                conv_tier::chain_of_salted(&salt, &seq.cache_key()[..seq.n_past]);
                            self.conv_saves.push(ConvSave {
                                slot: s.slot,
                                id: s.id,
                                chain,
                                tokens: seq.n_past as u64,
                            });
                        }
                    }
                }
            }
            // The last step's end before the latest user message: an edit anywhere in it reads
            // only the message again (#1434). Before the tail save: that one would hold the same
            // state in a slot the prompt's later ones take.
            if self.radix.is_some()
                && message_save_due(
                    seq.n_past,
                    seq.message,
                    seq.active.cached as usize,
                    len,
                    KV_BLOCK,
                )
                && let Some(s) =
                    (self.saved).store(&seq.cache_key()[..seq.n_past], SaveKind::Message, None)
            {
                copies.push((Pool::Seq, seq.slot, Pool::Saved, s.slot));
            }
            // Where one of a long prompt's last steps ends anyway: the prompt sent again with
            // its end edited resumes there (#1434).
            if self.radix.is_some()
                && step_save_due(
                    seq.n_past,
                    seq.prompt.len(),
                    seq.active.cached as usize,
                    len,
                    KV_BLOCK,
                )
                && let Some(s) =
                    (self.saved).store(&seq.cache_key()[..seq.n_past], SaveKind::Step, None)
            {
                copies.push((Pool::Seq, seq.slot, Pool::Saved, s.slot));
            }
            // The cold tier's own revive points: the state at the end of this prompt step,
            // when the step ends at a multiple of the revive unit and the prompt's rest fits
            // in one more step as big as this one ([`conv_tier::snapshot_due`]; the last step
            // or two of a prompt). They need no saved-state slot, so the tier revives with
            // prefix caching off too, and they never cut a step: a cold run's steps stay its
            // own. A state the tier already stores or has queued is not read off the GPUs
            // again (a repeated prompt with restore off, or past the hydrate limit).
            if self.conv_live()
                && !self.stateless()
                && seq.media().is_none()
                && !(self.conv_det && seq.conv_shared)
                && conv_tier::snapshot_due(
                    seq.n_past,
                    seq.prompt.len(),
                    len,
                    self.max_batch_tokens.min(self.prefill_chunk),
                    self.conv_unit(),
                )
            {
                let salt = conv_tier::det_salt(self.conv_det, seq.cache_key().len());
                let chain = conv_tier::chain_of_salted(&salt, &seq.cache_key()[..seq.n_past]);
                let known = self.conv.as_ref().is_some_and(|t| t.have_state(&chain));
                if !known && !self.conv_saves.iter().any(|c| c.chain == chain) {
                    let bytes = self.exec.conv_seq_state_snapshot(seq.slot);
                    if let Some(tier) = &self.conv {
                        tier.queue_state(conv_tier::StateJob {
                            bytes,
                            tokens: seq.n_past as u64,
                            chain,
                        });
                    }
                }
            }
            // A checkpoint of the ring inside the prompt's last part, where the next prompt of
            // a chat that rewrites its last turns leaves this one ([`RingCheckpoints`]).
            if !self.ring_ckpts.is_empty()
                && !self.ring_ckpts.is_single()
                && seq.media.is_none()
                && ring_checkpoints::due(
                    seq.n_past,
                    seq.prompt.len(),
                    self.ring_ckpts.latest(seq.ring),
                    self.ring_ckpt_every,
                    self.ring_ckpt_span,
                )
            {
                self.save_checkpoint(seq.ring, seq.n_past);
            }
            if seq.n_past < seq.prompt.len() {
                continue;
            }
            let row = last.or_else(|| rows.next());
            let mut row = row.expect("a logits row per finished prompt");
            if seq.resuming {
                // Read again after a preemption: `next` was sampled before it.
                seq.resuming = false;
                joined.push(i);
                rejoined += 1;
            } else {
                let row = seq.active.row(&mut row, exact, &self.stop_tokens);
                match seq
                    .active
                    .advance(row, seq.n_past, &self.stop_tokens, &mut self.outbox)
                {
                    Some(t) => {
                        seq.next = t;
                        joined.push(i);
                        if keep_history || seq.open_ended {
                            seq.history.push(t);
                            if let Some(d) = &mut seq.drafter {
                                d.accepted(&[t]);
                            }
                        }
                    }
                    None => ended.push(i),
                }
                // Before the prompt goes into the caches: the next one would resume from it.
                if seq.active.poisoned {
                    failed += 1;
                    continue;
                }
            }
            if let Some(radix) = &mut self.radix {
                radix.insert(&mut self.pool, seq.cache_key(), seq.table.blocks());
                self.saved.read(seq.cache_key());
            }
            // The prompt's last chains are the ones a deferred take-in can still be writing
            // (`conv_dump_blocks`' `reserve`), and the walk simply stops a chain short, the
            // way it stops at any chain the tier never kept.
            let reserve = usize::from(seq.take_in.is_some()) * 2;
            if !(self.conv_det && seq.conv_shared) {
                let salt = conv_tier::det_salt(self.conv_det, seq.cache_key().len());
                self.conv_dump_blocks(seq.cache_key(), seq.table.blocks(), reserve, &salt);
            }
            // The ring at the end of the prompt, for the next turn of a chat (which resumes
            // there: the reply's reasoning is not in its prompt) once the reply has gone
            // past what the ring holds.
            if !self.ring_ckpts.is_empty() {
                self.save_checkpoint(seq.ring, seq.n_past);
            }
        }
        // The step's text, to the stream thread before the device calls below.
        self.outbox.flush();
        self.clock.lap(host_time::Phase::Sample, &mut at);
        // GLM's parallel steps: the depth policy counts the step's host sampling as part of the
        // step (a full logits row, as `min_tokens` or a sampler asks for, cost ~3 ms of host time
        // there: a verify step's extra rows are not free).
        let sample_ms = if self.exec.parallel_steps() {
            sampling.elapsed().as_secs_f64() * 1e3
        } else {
            0.0
        };
        // One lock for the step's counters (the live status line's rates and the drafts').
        if let Ok(mut s) = self.stats.lock() {
            s.prompt_tokens += chunks.iter().map(|(_, len)| *len as u64).sum::<u64>();
            s.generated_tokens +=
                sampled + (joined.len() - rejoined) as u64 + (ended.len() - failed) as u64;
            if verify {
                s.spec.add(&step_spec);
                s.spec_tree.add(&step_trees);
                s.spec_repeat.add(&step_repeat);
            }
        }
        if verify {
            // Before any slot moves: the verify group's states are those of slots `base..`.
            self.clock.lap(host_time::Phase::Finish, &mut at);
            let t = Instant::now();
            match &early {
                // The pairs the other ranks commit: every slot of the group, a sequence that
                // ended after all included (its end save skipped, [`early_commit::end_state`]).
                Some(sent) => {
                    debug_assert!(early_commit::covers(sent, &commits));
                    self.exec.commit_mirrored(sent)
                }
                None => self.exec.commit(&commits),
            }
            .map_err(|e| e.to_string())?;
            let commit_ms = t.elapsed().as_secs_f64() * 1e3;
            self.clock.lap(host_time::Phase::Device, &mut at);
            tracing::debug!(
                step_ms,
                tokens = n_tok,
                seqs = decoding.len(),
                commit_ms,
                drafted = step_spec.drafted,
                accepted = step_spec.accepted,
                "verify step"
            );
            if let (Some(d), Some(rows)) = (&mut self.depth, timed_rows) {
                d.set_batch(batch);
                d.set_context(span);
                let ms = step_ms + commit_ms + sample_ms;
                if let (Some(r), 1) = (&mut self.repeat, batch) {
                    r.record_step(span, n_tok, ms);
                }
                if let Some(t) = &mut self.trees {
                    t.record_step(span, decoding.len(), n_tok, ms);
                }
                let built = crate::ggml::stage_graph::stats::step_work() != self.work_before;
                // Not a step wider than its drafter's own drafts made it.
                let priced = added == 0 && d.record_step_timed(rows, ms, built);
                // One sequence decoding in the whole batch (with groups in flight, of every
                // group), as `--spec-block-window` picks its window.
                if self.spec_config.block_window && added == 0 && batch == 1 {
                    d.record_lone_step(rows, ms);
                }
                if self.spec_config.row_cost && priced {
                    d.record_fill(rows, drafted, ms);
                }
            }
        } else if let (Some(d), Some(rows)) = (&mut self.depth, timed_rows) {
            d.set_batch(batch);
            d.set_context(span);
            let ms = step_ms + sample_ms;
            let built = crate::ggml::stage_graph::stats::step_work() != self.work_before;
            let priced = d.record_step_timed(rows, ms, built);
            if self.spec_config.block_window && batch == 1 {
                d.record_lone_step(rows, ms);
            }
            if self.spec_config.row_cost && priced {
                d.record_decode_fill(rows, ms);
            }
        }
        if matches!(self.drafting, Drafting::Model(_) | Drafting::Mtp(_)) {
            let k = self.spec_k;
            // These drafts will be verified by the next decode batch, including prompts
            // that just finished and excluding sequences that have ended.
            let draft_batch = batch - done.len() + joined.len();
            // What the gate of drafters following acceptance weighs: with the prompts still
            // prefilling and the requests waiting (`--spec-gate-queued`, #1377).
            let gate_batch = crate::spec::adaptive::gate_batch(
                draft_batch,
                prefilling.len().saturating_sub(joined.len() + ended.len()) + self.waiting_now,
                &self.spec_config,
            );
            // Drafts sit past the kept positions: room for them in the block tables (the
            // next step takes those blocks anyway). A drafter reading the step's rows on the
            // device (#1181) reads them first: growing can lend the expert cache, which drops
            // the kept graphs and with them the buffer those rows are in.
            let grow_after = !hidden_dev.is_empty();
            if !grow_after {
                self.grow_for_drafts(decoding, &done, prefilling, &joined, k)?;
            }
            let max_ctx = self.max_ctx;
            let draft_span = (joined.iter())
                .map(|&i| prefilling[i].n_past)
                .fold(span, usize::max);
            // The depth policy's choice for every sequence that drafts now (one verify shape).
            // Decoding groups in flight over two machines (#560): no drafts ([`groups_drafts`]).
            let piped_remote = self.exec.has_remote() && self.exec.pipe_in_flight() > 0;
            let warm = self.warm_pair(draft_batch);
            let trees = self.trees_at(draft_batch);
            let chosen = self.depth.as_mut().map(|d| {
                // `--verify-warmup`'s depth, every draft made whatever its chance.
                if let Some((depth, _)) = warm {
                    return (depth, 0.0, 0.0, None);
                }
                // One sequence's whole cycle at the depth chosen last ([`DepthModel::tick`]).
                d.tick(Instant::now());
                if crate::spec::adaptive::cost_model_gated(draft_batch, &self.spec_config)
                    || !groups_drafts(piped_remote)
                {
                    return (0, self.spec_config.p_min, self.spec_config.p_min, None);
                }
                // The head's ceiling (`--spec-k`; `k` may be the n-gram's deeper one).
                let k_max = (self.spec_config.k.min(k)).min(crate::spec::adaptive::MAX_GAIN_DEPTH);
                // `--spec-max-rows`: the verify step's rows within the cap.
                let k_max = crate::spec::adaptive::rows_depth_cap(
                    draft_batch,
                    k_max,
                    self.spec_config.max_rows,
                );
                let drafting: Vec<&Seq<'_>> = (decoding.iter().enumerate())
                    .filter(|(i, _)| !done.contains(i))
                    .map(|(_, s)| s)
                    .chain(joined.iter().map(|&i| &prefilling[i]))
                    .collect();
                if let [one] = drafting[..] {
                    d.one_sequence(one.id);
                }
                let gain = if d.large_batch(drafting.len()) {
                    crate::spec::adaptive::AdaptiveState::early_gain
                } else {
                    crate::spec::adaptive::AdaptiveState::gain
                };
                let gains: Vec<Vec<f32>> = (drafting.iter())
                    .map(|s| (0..=k_max).map(|j| gain(&s.adaptive, j)).collect())
                    .collect();
                // The next step reads about this step's span, and the prompts joining it.
                d.set_batch(drafting.len());
                d.set_context(draft_span);
                // The two rules below replace the choice.
                let fixed = crate::spec::adaptive::fixed_at(draft_batch, &self.spec_config);
                let window = self.spec_config.block_window
                    && d.is_block()
                    && draft_batch == 1
                    && drafting.len() == 1
                    || trees;
                let runs = |s: &&Seq<'_>| s.runs_depth(crate::spec::depth::FIRST_TIMED, max_ctx);
                d.set_runs_choice(!fixed && !window && drafting.iter().all(runs));
                // A MTP head's fixed depth, or no drafts where they are measured to lose (a
                // dense head in a long chat, #1479), unless `--spec-fixed-from` asks for them.
                let whole = crate::spec::adaptive::whole_at(draft_batch, &self.spec_config);
                let c = if whole && !d.is_block() {
                    d.fixed_whole(&gains, k_max)
                } else if fixed && !d.is_block() {
                    d.fixed_or_none(&gains, k_max)
                } else {
                    d.choose(&gains, k_max)
                };
                if crate::ggml::stage_graph::stats::logging() {
                    tracing::info!("draft depth: {}", d.explain(&gains, c));
                }
                let p_min = self.spec_config.p_min;
                // A model's fixed depth below the gate ([`nemochonk_mtp_fixed_below_gate`]):
                // every drafting step below `--spec-max-batch` sequences drafts the ceiling, as
                // `--spec-fixed` would (`AdaptiveState::select`'s rule), but where a MTP head's
                // passes cost more than they bring ([`DepthModel::fixed_or_none`]). At or past it (only
                // where the gate lets drafts through, e.g. `--spec-gate-cost-model off`) the
                // cost model picks as before.
                if fixed {
                    let k = if d.is_block() { k_max } else { c };
                    return (k, p_min, p_min, None);
                }
                // `--spec-block-window`: one sequence drafts the whole block; the next step's
                // plan verifies as much of it as its drafts' chances pay for
                // ([`DepthModel::block_window`]). The policy still chooses, so its depth follows
                // the measured steps for when several sequences decode again. With
                // `--spec-draft-tree` the plan cuts every sequence's block or tree itself.
                if window {
                    return (k_max, p_min, p_min, None);
                }
                (
                    c,
                    d.confidence_floor(&gains, c, p_min),
                    d.first_floor(&gains, c, p_min),
                    // `--spec-chain-stop`: the chain's chance prices each further draft too.
                    if self.spec_config.chain_stop {
                        d.chain_stop(&gains, c, p_min)
                    } else {
                        None
                    },
                )
            });
            let chosen = chosen.map(|(c, p_min, first_p_min, chain)| {
                tracing::debug!(
                    depth = c,
                    p_min,
                    first_p_min,
                    chain_floor = chain.map(|s| s.floor),
                    "mtp depth"
                );
                self.mtp_k = c;
                if let Drafting::Mtp(d) = &mut self.drafting {
                    d.set_p_min(p_min);
                    d.set_first_p_min(first_p_min);
                    d.set_chain_stop(chain);
                }
                c
            });
            let n_step: usize = decoding.len() * n_tok + chunks.iter().map(|c| c.1).sum::<usize>();
            let rows_of = |off: usize, n: usize| -> Vec<&[f32]> {
                hidden
                    .iter()
                    .map(|h| {
                        let w = h.len() / n_step;
                        &h[off * w..(off + n) * w]
                    })
                    .collect()
            };
            // A prompt's earlier chunks whose take-in waits for its first token
            // ([`take_in_later`], #1375): a step of one prompt's chunk alone (not its last) adds
            // the chunk where it may; any other step takes the stashed chunks in first, but a
            // prompt that ended at its first token drops them unless its blocks outlive it.
            let mut stashed_now = None;
            if let (&[(i, len)], Some(dev)) = (&chunks[..], hidden_dev.first())
                && decoding.is_empty()
                && !joined.contains(&i)
                && !ended.contains(&i)
                && self.stash_take_in(
                    &mut prefilling[i],
                    len,
                    &dev.slice(0, len),
                    rows_of(0, len)[0],
                )
            {
                stashed_now = Some(i);
            }
            if stashed_now.is_none() && prefilling.iter().all(|s| s.stashed.is_empty()) {
                self.exec.mtp_stash_drop_idle();
            }
            let reuse = self.blocks_outlive_prompts();
            for (j, seq) in prefilling.iter_mut().enumerate() {
                if seq.stashed.is_empty()
                    || stashed_now == Some(j)
                    || (ended.contains(&j) && !reuse)
                {
                    continue;
                }
                self.take_in_stashed(seq)?;
            }
            // The take-ins the step before left (#477): the prompts' first tokens are out, and
            // each goes before its prompt's chunk of this step.
            if let Drafting::Mtp(d) = &mut self.drafting {
                for &(i, _) in &chunks {
                    let seq = &mut prefilling[i];
                    let Some(t) = seq.take_in.take() else {
                        continue;
                    };
                    let started = Instant::now();
                    let mut scratch = Draft::default();
                    let mut one = [DraftRequest {
                        seq: seq.id,
                        tokens: &seq.history,
                        start: t.start,
                        ran: t.ran,
                        hidden: t.rows(),
                        max: 0,
                        out: &mut scratch,
                    }];
                    d.step(&mut self.exec, &mut one, &[&seq.blocks], &[seq.ring])?;
                    tracing::debug!(
                        positions = t.ran,
                        ms = started.elapsed().as_secs_f64() * 1e3,
                        "mtp deferred take-in"
                    );
                }
            }
            // A chunk that leaves at most a KV block of its prompt is taken in by the next step
            // ([`DeferredTakeIn`]); a head reading the target's cache takes nothing in. Not with
            // the head on node rank 1, which keeps only the last step's rows (#560).
            let defer = matches!(self.drafting, Drafting::Mtp(_))
                && !self.exec.mtp_shares_kv()
                && !self.exec.has_remote();
            // A DFlash round of prompt chunks alone may wait for the next round
            // ([`draft_defer`], #1133); not with sequences decoding, whose take-ins are short.
            let dflash_waits = self.spec_config.kind == crate::spec::SpecKind::Dflash
                && self.spec_config.model_drafter.is_none()
                && (0..decoding.len()).all(|i| done.contains(&i));
            let mut off = decoding.len() * n_tok;
            let ngram_step = mtp_ngram::NgramStep {
                depth: self.depth.as_ref(),
                batch: draft_batch,
                gated: !self.spec_config.fixed && draft_batch >= self.spec_config.max_batch,
                take_in: !self.exec.mtp_shares_kv(),
                ceiling: self.spec_config.ngram_k().min(k),
                shape: chosen.unwrap_or(self.spec_config.k.min(k)),
                max_ctx,
            };
            // A tree's kept rows lie apart: gathered here, or named to a drafter that reads them on
            // the device.
            let gathered: Vec<Vec<Vec<f32>>> = (paths.iter().enumerate())
                .map(|(i, path)| {
                    if path.is_empty() || !hidden_dev.is_empty() || done.contains(&i) {
                        return Vec::new();
                    }
                    draft_tree::gather(&rows_of(i * n_tok, n_tok), n_tok, &path[..ran[i].1])
                })
                .collect();
            let mut dev_paths: Vec<Vec<usize>> = Vec::new();
            // Whether any sequence drafts from the n-gram (its head request only takes in).
            let mut ngram_drafts = false;
            let mut batch = Vec::new();
            // Each request's KV blocks (the MTP head's cache uses the target's layout).
            let mut blocks: Vec<&[u32]> = Vec::new();
            let mut rings: Vec<usize> = Vec::new();
            // Each request's first row among the step's (the head on node rank 1 reads them
            // there, #560).
            let mut offs: Vec<usize> = Vec::new();
            for (i, seq) in decoding.iter_mut().enumerate() {
                if done.contains(&i) {
                    continue;
                }
                let (start, n) = ran[i];
                let max = match chosen {
                    Some(c) => seq.depth_cap(c, max_ctx, &mut depths),
                    None => seq.adaptive_cap(&self.spec_config, gate_batch, max_ctx, &mut depths),
                };
                seq.draft = Draft::default();
                seq.draft_cap = max;
                let max = seq.ngram_drafts(&self.exec, max, &ngram_step);
                ngram_drafts |= seq.draft_ngram.is_some();
                blocks.push(&seq.blocks);
                rings.push(seq.ring);
                offs.push(i * n_tok);
                dev_paths.push(std::mem::take(&mut paths[i]));
                batch.push(DraftRequest {
                    seq: seq.id,
                    tokens: &seq.history,
                    start,
                    ran: n,
                    hidden: if gathered[i].is_empty() {
                        rows_of(i * n_tok, n)
                    } else {
                        gathered[i].iter().map(Vec::as_slice).collect()
                    },
                    max,
                    out: &mut seq.draft,
                });
            }
            let mut chunk_of = vec![None; prefilling.len()];
            for &(i, len) in &chunks {
                chunk_of[i] = Some((off, len));
                off += len;
            }
            for (i, seq) in prefilling.iter_mut().enumerate() {
                let (Some((off, len)), false) = (chunk_of[i], ended.contains(&i)) else {
                    continue;
                };
                // Its rows kept for after its first token (above).
                if stashed_now == Some(i) {
                    seq.draft = Draft::default();
                    seq.draft_cap = 0;
                    continue;
                }
                // Not with its rows left on the device: those are gone by the next step.
                if defer
                    && hidden_dev.is_empty()
                    && !joined.contains(&i)
                    && seq.prompt.len() - seq.n_past <= KV_BLOCK
                {
                    seq.draft = Draft::default();
                    seq.draft_cap = 0;
                    seq.take_in = Some(DeferredTakeIn {
                        hidden: hidden.clone(),
                        n_step,
                        off,
                        start: seq.n_past - len,
                        ran: len,
                    });
                    continue;
                }
                let max = match (joined.contains(&i), chosen) {
                    (false, _) => 0,
                    (true, Some(c)) => seq.depth_cap(c, max_ctx, &mut depths),
                    (true, None) => {
                        seq.adaptive_cap(&self.spec_config, gate_batch, max_ctx, &mut depths)
                    }
                };
                seq.draft = Draft::default();
                seq.draft_cap = max;
                // Prompts still prefilling take in only.
                let max = if joined.contains(&i) {
                    seq.ngram_drafts(&self.exec, max, &ngram_step)
                } else {
                    max
                };
                ngram_drafts |= seq.draft_ngram.is_some();
                blocks.push(&seq.blocks);
                rings.push(seq.ring);
                offs.push(off);
                #[cfg(test)]
                if let Drafting::Mtp(d) = &self.drafting {
                    d.assert_sampler(seq.id, &seq.active.sampler);
                }
                batch.push(DraftRequest {
                    seq: seq.id,
                    tokens: &seq.history,
                    start: seq.n_past - len,
                    ran: len,
                    hidden: rows_of(off, len),
                    max,
                    out: &mut seq.draft,
                });
            }
            if !batch.is_empty() {
                self.clock.lap(host_time::Phase::Finish, &mut at);
                match &mut self.drafting {
                    Drafting::Model(d) => {
                        let mut t = Instant::now();
                        // `--tp-draft-split`: every rank runs the round, its share of the FFN. A
                        // round that fails on any rank still runs all its sums there (zeros), so
                        // the others' ends and the communicator stays usable (`DflashDrafter`'s
                        // `round_end`).
                        let wire = || {
                            (batch.iter().zip(&offs))
                                .map(|(r, &off)| crate::node::WireDraft {
                                    seq: r.seq,
                                    base: r.tokens.len().saturating_sub(1) as u32,
                                    tokens: r.tokens.last().copied().into_iter().collect(),
                                    start: r.start as u32,
                                    ran: r.ran as u32,
                                    off: off as u32,
                                    max: r.max as u32,
                                    blocks: Vec::new(),
                                    ring: 0,
                                })
                                .collect()
                        };
                        self.exec.tp_draft(wire).map_err(|e| e.to_string())?;
                        // A DFlash round of prompt chunks' take-ins only waits for the next
                        // round, which runs it first (#1133): after the prompt's first token.
                        let wait = dflash_waits
                            && self.draft_deferred.len() < draft_defer::MAX_ROUNDS
                            && draft_defer::defers(
                                draft_defer::on(),
                                !hidden_dev.is_empty(),
                                batch.iter().map(|r| r.max),
                                (batch.iter()).map(|r| {
                                    (d.rows_read_from(r.tokens.len(), r.start, r.ran), r.ran)
                                }),
                            );
                        if wait {
                            let reqs = (batch.iter().zip(&offs))
                                .map(|(r, &off)| draft_defer::Req {
                                    seq: r.seq,
                                    tokens: r.tokens.to_vec(),
                                    start: r.start,
                                    ran: r.ran,
                                    off,
                                })
                                .collect();
                            let round = draft_defer::Round::new(hidden.clone(), n_step, reqs);
                            self.draft_deferred.push(round);
                        } else {
                            // The rounds left before, in their order and ahead of this one:
                            // every rank runs a sequence's take-ins in the order it would have.
                            // One that fails still lets this round run, whose sums (with
                            // `--tp-draft-split`) the other ranks wait for.
                            let waited = !self.draft_deferred.is_empty();
                            let mut left = Ok(());
                            for round in std::mem::take(&mut self.draft_deferred) {
                                let t0 = Instant::now();
                                let (r, rows) = round.run(d.as_mut());
                                left = left.and(r);
                                // No DFlash pass names a step's rows later: they go back now.
                                if let Some(rows) = rows {
                                    self.exec.recycle_rows(rows);
                                }
                                let ms = t0.elapsed().as_secs_f64() * 1e3;
                                tracing::debug!(ms, "dflash deferred take-in");
                            }
                            if waited {
                                t = Instant::now();
                            }
                            let ran = if hidden_dev.is_empty() {
                                d.step(&mut batch)
                            } else {
                                let rows = DeviceHidden {
                                    layers: &hidden_dev,
                                    first: &offs,
                                    paths: &dev_paths,
                                };
                                d.step_device(&mut batch, &rows)
                            };
                            left?;
                            ran?;
                            let ms = t.elapsed().as_secs_f64() * 1e3;
                            tracing::debug!(ms, seqs = batch.len(), "model drafts");
                            // A block drafter's pass, timed without a prompt's take-in. One that
                            // holds take-ins back runs no pass in a round that drafts nothing.
                            // Any other's round that drafts nothing only takes in (#1436).
                            let asking = batch.iter().filter(|r| r.max > 0).count();
                            if let (Some(depth), true) = (&mut self.depth, chunks.is_empty()) {
                                depth.set_context(draft_span);
                                if asking > 0 {
                                    let deepest = batch.iter().map(|r| r.max).max().unwrap_or(0);
                                    depth.record_block_pass(batch.len(), asking, deepest, ms);
                                } else if !d.holds_take_ins() {
                                    depth.record_take_in(batch.len(), ms);
                                }
                            }
                        }
                    }
                    Drafting::Mtp(d) => {
                        let t = Instant::now();
                        // The next verify step's rows a sequence, padding included, where
                        // the round's drafts do not decide them (`verify_rows`).
                        d.set_verify_rows(if self.spec_config.pad_longest || !spec::pads_ahead() {
                            0
                        } else {
                            let depth = self.depth.is_some().then_some(self.mtp_k);
                            verify_rows(0, depth, self.spec_k, false)
                        });
                        let passes = if self.exec.has_remote() {
                            d.step_remote(&mut self.exec, &mut batch, &blocks, &rings, &offs)?
                        } else {
                            let rows = DeviceHidden {
                                layers: &hidden_dev,
                                first: &offs,
                                paths: &[],
                            };
                            let dev = (!hidden_dev.is_empty()).then_some(&rows);
                            d.step_rows(&mut self.exec, &mut batch, &blocks, &rings, dev)?
                        };
                        let ms = t.elapsed().as_secs_f64() * 1e3;
                        tracing::debug!(ms, passes, "mtp drafts");
                        // Without a prompt's take-in, the passes time the head alone (and
                        // an n-gram drafter's take-in without logits is not a draft pass).
                        if let (Some(depth), true) =
                            (&mut self.depth, chunks.is_empty() && !ngram_drafts)
                        {
                            depth.set_context(draft_span);
                            // A round without drafts only writes the head's K/V (#1479).
                            if batch.iter().any(|r| r.max > 0) {
                                depth.record_passes(batch.len(), passes, ms);
                            } else {
                                depth.record_take_in(batch.len(), ms);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                self.clock.lap(host_time::Phase::Device, &mut at);
            }
            if grow_after {
                self.grow_for_drafts(decoding, &done, prefilling, &joined, k)?;
            }
        }
        // Read: the next step copies its captured rows into them (#363), unless a take-in left
        // for the next step still holds them ([`DeferredTakeIn`]).
        match std::sync::Arc::try_unwrap(hidden) {
            Ok(hidden) => self.exec.recycle_rows(hidden),
            Err(held) => self.exec.hold_rows(held),
        }

        if let Some(mean) = depths.mean()
            && let Ok(mut stats) = self.stats.lock()
        {
            stats.spec_mean_k = mean;
        }

        // Finished sequences leave; the last decode slot fills each hole.
        for (&i, &state_at) in done.iter().zip(&done_at).rev() {
            let mut seq = decoding.swap_remove(i);
            self.log_done(&seq);
            if seq.active.poisoned {
                self.drop_poisoned(&mut seq);
            } else {
                if let Some(state_at) = state_at {
                    self.save_end(&seq, state_at, &mut copies);
                }
                self.release(&mut seq);
            }
            if i < decoding.len() {
                copies.push((Pool::Seq, base + decoding.len(), Pool::Seq, base + i));
                decoding[i].slot = base + i;
            }
        }
        let mut moving: Vec<(usize, bool)> = joined
            .iter()
            .map(|&i| (i, true))
            .chain(ended.iter().map(|&i| (i, false)))
            .collect();
        moving.sort_unstable_by_key(|&(i, _)| std::cmp::Reverse(i));
        let mut joining = Vec::new();
        for (i, joins) in moving {
            let mut seq = prefilling.remove(i);
            if joins {
                joining.push(seq);
            } else {
                self.log_done(&seq);
                if seq.active.poisoned {
                    self.drop_poisoned(&mut seq);
                    continue;
                }
                let state_at = seq.n_past;
                self.save_end(&seq, state_at, &mut copies);
                self.release(&mut seq);
            }
        }
        for mut seq in joining.into_iter().rev() {
            copies.push((Pool::Seq, seq.slot, Pool::Seq, base + decoding.len()));
            seq.slot = base + decoding.len();
            decoding.push(seq);
        }
        self.clock.lap(host_time::Phase::Finish, &mut at);
        let copied = self.exec.copy_states(&copies).map_err(|e| e.to_string());
        // Block-aligned saved states the step just copied: snapshot and queue them.
        if copied.is_ok() {
            self.saved.settle();
            for save in std::mem::take(&mut self.conv_saves) {
                let ConvSave {
                    slot,
                    id,
                    chain,
                    tokens,
                } = save;
                // All of the step's copies ran: a slot booked twice holds the later state.
                if !self.saved.holds(slot, id) {
                    tracing::debug!(
                        slot,
                        tokens,
                        "conv tier: a saved state's slot was taken again"
                    );
                    continue;
                }
                // Known to the tier already: no copy for `queue_state` to drop.
                if self.conv.as_ref().is_some_and(|t| t.have_state(&chain)) {
                    continue;
                }
                let bytes = self.exec.conv_state_snapshot(slot);
                if let Some(tier) = &self.conv {
                    tier.queue_state(conv_tier::StateJob {
                        bytes,
                        tokens,
                        chain,
                    });
                }
            }
        } else {
            self.conv_saves.clear();
        }
        if self.state_digests && copied.is_ok() {
            for &(_, _, to, s) in &copies {
                if to == Pool::Saved
                    && let Some(n) = self.saved.prefix_len(s)
                {
                    self.log_state_digest(Pool::Saved, s, n, "saved after the step");
                }
            }
        }
        self.clock.lap(host_time::Phase::Device, &mut at);
        copied
    }

    fn log_done(&self, seq: &Seq<'_>) {
        let (prefill_s, decode_tok_s) = done_timings(
            seq.started,
            seq.active.first_token,
            Instant::now(),
            seq.active.generated,
        );
        // The bytes the engine's steps had to read while the request ran ("model bytes",
        // #391: weights, routed experts, KV), over those steps' time: a batch's steps count once
        // for each request in it. `mem` is device memory against its roofline, `link` the host
        // link (in-place host reads and staging copies).
        let b = self.exec.model_bytes().since(&seq.bytes_at_start);
        let roofline = self.stats.lock().map(|s| s.roofline()).unwrap_or_default();
        let (pre, dec) = bandwidth::PhaseFigures::of_request(&b, roofline);
        let sched = seq.ticket.scheduling();
        // A short hash, never the API key or user itself.
        let share_key = sched.share_key.map(|k| k.to_string());
        tracing::info!(
            id = seq.request,
            prompt_tokens = seq.active.prompt_tokens,
            cached_tokens = seq.active.cached,
            completion_tokens = seq.active.generated,
            queue_ms = seq.active.queue_ms,
            priority = sched.priority,
            share_key = share_key.as_deref(),
            seconds = seq.started.elapsed().as_secs_f64(),
            prefill_seconds = prefill_s,
            decode_tok_s,
            prefill_model_gb = pre.gb,
            prefill_model_gb_s = b.prefill.gb_s(),
            prefill_mem_gb_s = pre.device_gb_s,
            prefill_mem_roofline_pct = pre.roofline_pct,
            prefill_link_gb_s = pre.link_gb_s,
            decode_model_gb = dec.gb,
            decode_model_gb_s = b.decoding().gb_s(),
            decode_mem_gb_s = dec.device_gb_s,
            decode_mem_roofline_pct = dec.roofline_pct,
            decode_link_gb_s = dec.link_gb_s,
            hydrate_ms = seq.hydrate_ms,
            preempt_ms = seq.preempt_ms,
            "request done"
        );
        if let Some(ng) = &seq.ngram {
            // `--spec-mtp-ngram`: the verify steps that drafted from the n-gram (part of the
            // request's spec counters).
            tracing::info!(
                ngram_steps = ng.counters.steps,
                ngram_drafted = ng.counters.drafted,
                ngram_accepted = ng.counters.accepted,
                "mtp n-gram drafts"
            );
        }
    }
}

/// What [`Worker::plan_step`] decided for a step.
struct StepPlan {
    /// A request that arrives may end the step between two micro-chunks (`--pipeline-auto`).
    stops: bool,
    /// Tokens each decoding sequence feeds: 1, or a verify step's `1 +` drafts and padding.
    n_tok: usize,
    verify: bool,
    depths: adaptive::StepDepth,
    /// Prompt chunks: (index in `prefilling`, tokens).
    chunks: Vec<(usize, usize)>,
    /// Per decoding sequence, its rows where they are a draft tree's (`--spec-draft-tree`).
    trees: Vec<Option<crate::model::core::tree::TreeRows>>,
    /// A lone prompt chunk's ends of the steps it stands for ([`Worker::anchor_cuts`]): offsets
    /// into the chunk, for [`Executor::set_prompt_cuts`].
    cuts: Vec<usize>,
    /// A lone prompt chunk the fold made ([`grid::fold_at`]): the offset in it where its
    /// folded last part starts, for [`Executor::set_prompt_fold`]; 0: no fold.
    fold: usize,
}

/// `--spec-max-rows` where it holds: the depth policy's (an MTP head or block drafter without a
/// fixed depth, as `depth` in the loader), 0 (no cap) otherwise.
fn depth_policy_max_rows(spec: &crate::spec::SpecConfig, drafting: &Drafting) -> usize {
    let policy = matches!(drafting, Drafting::Mtp(_)) || drafting.block_drafts().is_some();
    if policy && !spec.fixed {
        spec.max_rows
    } else {
        0
    }
}

/// The head rows a verify step past `--spec-max-batch` may take with `--spec-gated-depth`
/// (#1377): every sequence drafting that deep. Only where that depth is used: not under the
/// depth policy (MTP heads, block drafters such as DFlash 2, whose depth and rows follow
/// measured costs within `--spec-max-rows`) nor at a fixed depth (0 there).
fn gated_depth_rows(
    spec: &crate::spec::SpecConfig,
    drafting: &Drafting,
    max_seqs: usize,
    spec_k: usize,
) -> usize {
    let policy = matches!(drafting, Drafting::Mtp(_)) || drafting.block_drafts().is_some();
    if policy || spec.fixed {
        0
    } else {
        max_seqs * (1 + spec_k.min(crate::spec::adaptive::gated_depth(spec)))
    }
}

/// Whether `--spec-gated-depth` and `--spec-gate-queued` apply to `drafting` (#1377): a model
/// drafter fed the step's hidden states (DFlash, `--spec draft`, eagle3), here or on rank 0.
fn gate_options_apply(drafting: &Drafting) -> bool {
    matches!(drafting, Drafting::Model(_) | Drafting::Rank0(_))
}

/// The drafts a verify step of `batch` decoding sequences pads each sequence to without the
/// depth policy (`depth_policy`) or a fixed depth: `spec_k`, but past `--spec-max-batch` at
/// most `--spec-gated-depth` (#1377), which caps every draft there. A step of 16 users each
/// drafting one token then runs 2 rows a sequence, not `1 + spec_k` (a DFlash block: 16).
fn gated_pad_k(spec_k: usize, batch: usize, cfg: &SpecConfig, depth_policy: bool) -> usize {
    if depth_policy || cfg.fixed || batch < cfg.max_batch {
        spec_k
    } else {
        spec_k.min(crate::spec::adaptive::gated_depth(cfg))
    }
}

/// The rows each decoding sequence feeds in a verify step whose longest draft is `longest`
/// (at least 1). By default one verify shape whatever was drafted, so the step's graph is
/// built once and reused (padding rows cost little next to rebuilding a graph): `1 + spec_k`,
/// or with the depth policy (`depth`: the depth it chose, which changes rarely) `1 +` that
/// depth or the longest draft if deeper. With `pad_longest` (`--spec-pad-longest`) the step
/// pads only to its longest draft: fewer rows of attention, DeltaNet, dense and LM-head work
/// when every draft stopped early, at the price of a verify graph per row count.
fn verify_rows(longest: usize, depth: Option<usize>, spec_k: usize, pad_longest: bool) -> usize {
    1 + if pad_longest {
        longest
    } else {
        match depth {
            Some(k) => k.max(longest),
            None => spec_k,
        }
    }
}

/// A verify step's tokens per decoding sequence: [next, drafts.., padding up to n_tok]
/// (none for a decode step).
fn fed_tokens(decoding: &[Seq<'_>], plan: &StepPlan) -> Vec<Vec<u32>> {
    if plan.verify {
        decoding
            .iter()
            .map(|s| {
                let mut f = vec![s.next];
                f.extend(&s.draft.tokens);
                f.resize(plan.n_tok, s.next);
                f
            })
            .collect()
    } else {
        Vec::new()
    }
}

/// The tokens of the longest chat of `running`, its whole prompt's while it is read.
fn longest_chat<'s, 't: 's>(running: impl Iterator<Item = &'s Seq<'t>>) -> usize {
    let tokens = running.map(|s| s.prompt.len().max(s.n_past));
    tokens.max().unwrap_or(0)
}

/// The decode or verify group of `decoding` (state slots `slot..`), fed `fed`
/// ([`fed_tokens`]).
fn decode_group<'a>(
    decoding: &'a [Seq<'_>],
    fed: &'a [Vec<u32>],
    plan: &'a StepPlan,
    slot: usize,
) -> Group<'a> {
    let (verify, n_tok) = (plan.verify, plan.n_tok);
    Group {
        slot,
        seqs: decoding
            .iter()
            .enumerate()
            .map(|(i, s)| SeqInput {
                tokens: if verify {
                    &fed[i]
                } else {
                    std::slice::from_ref(&s.next)
                },
                n_past: s.n_past,
                blocks: &s.blocks,
                ring: s.ring,
                // Every row, padding included, so the step's shape (and graph) is
                // the same whatever each sequence drafted.
                logits: if verify {
                    s.active.verify_logits(n_tok)
                } else {
                    s.active.logits_kind()
                },
                media: s.media(),
                tree: plan.trees.get(i).and_then(Option::as_ref),
            })
            .collect(),
        verify,
    }
}

/// A finished request's prompt time (start to its first token) and decode speed (tokens after
/// the first over the time after it), as the server log reports them.
fn done_timings(
    started: Instant,
    first: Option<Instant>,
    now: Instant,
    generated: u32,
) -> (Option<f64>, Option<f64>) {
    let Some(first) = first else {
        return (None, None);
    };
    let decode = now.duration_since(first).as_secs_f64();
    let rate = (generated > 1 && decode > 0.0).then(|| f64::from(generated - 1) / decode);
    (Some(first.duration_since(started).as_secs_f64()), rate)
}

/// A sequence's share of a step's output.
enum StepRow<'a> {
    /// The row and its device argmax ([`super::sampling::device_token`]).
    Logits(&'a mut [f32], u32),
    /// The tokens the filters can keep, and their logits ([`crate::model::core::StepOutput::kept`]):
    /// without the stop tokens below `min_tokens`.
    Kept(&'a [u32], &'a mut [f32]),
    /// The argmax, for sequences that sample greedily ([`Active::logits_kind`]).
    Argmax(u32),
    /// A token speculative acceptance picked (and recorded in the sampler), with its row's raw
    /// logits when log probabilities are asked for.
    Picked(u32, Option<Vec<f32>>),
    /// A verify row nothing can be picked from ([`accept::Outcome::poisoned`]).
    Poisoned,
}

/// A row of a step: its device argmax, its logits, and the tokens they are of when not all came
/// back.
type Row = (u32, Vec<f32>, Vec<u32>);

/// What a step returns for a sequence that has `generated` of its `min_tokens` tokens:
/// `greedy` (no grammar, greedy sampling, no log probabilities) only its greedy pick, the
/// device argmax ([`Logits::Greedy`]), or below `min_tokens` the pick with the stop tokens
/// masked ([`Logits::Pick`]: the executor reads back only what that needs, often nothing, #1176);
/// otherwise the full row, or with `keep` only what its filters can keep of it ([`Logits::Kept`]).
fn logits_kind(greedy: bool, keep: Option<Keep>, generated: u32, min_tokens: u32) -> Logits {
    if !greedy {
        keep.map_or(Logits::Last, |k| Logits::Kept(k, generated < min_tokens))
    } else if generated >= min_tokens {
        Logits::Greedy
    } else {
        Logits::Pick
    }
}

/// What a verify step returns for `n` rows of a sequence whose [`logits_kind`] is `kind`: rows
/// `0..min_tokens - generated` of a [`Logits::Pick`] or [`Logits::Kept`] sequence are below
/// `min_tokens`.
fn verify_logits(kind: Logits, n: usize, generated: u32, min_tokens: u32) -> Logits {
    let masked = (min_tokens.saturating_sub(generated) as usize).min(n);
    match kind {
        Logits::Greedy => Logits::FirstGreedy(n),
        Logits::Pick => Logits::FirstPick(n, masked),
        Logits::Kept(k, _) => Logits::FirstKept(n, masked, k),
        _ => Logits::First(n),
    }
}

/// Ends `draft` at the first `open`, the token that opens a strict tool call, which is then a
/// step's last token: before it where the drafts are point masses (the row there picks it), after
/// it where they were drawn. Dropping a drawn opener unjudged would make openers rarer than the
/// model has them (#1495); the verify step ends on it once accepted ([`verify_drafts`]).
fn cut_at_opener(draft: &mut Draft, open: u32) {
    if let Some(at) = draft.tokens.iter().position(|&t| t == open) {
        let judged = usize::from(!draft.probs.is_empty());
        draft.tokens.truncate(at + judged);
    }
}

/// Whether an accepted token ends its verify step: a stop token, unless ignored, or the opener
/// of a strict tool call ([`cut_at_opener`]), whose next token is sampled under the call's
/// grammar, or the end of the reasoning before a required call.
fn ends_step(
    constraint: Option<&Constraint>,
    ignore_eos: bool,
    stop_tokens: &[u32],
) -> impl Fn(u32) -> bool {
    let open = constraint.and_then(Constraint::trigger);
    let close = constraint.and_then(Constraint::reasoning_end);
    move |t| (!ignore_eos && stop_tokens.contains(&t)) || open == Some(t) || close == Some(t)
}

/// A sequence's drafts verified against its rows of a verify step ([`verify_drafts`]).
struct Verified {
    drafts: Draft,
    o: accept::Outcome,
    /// Per appended token, its row's raw logits when kept (log probabilities).
    raw: Vec<Option<Vec<f32>>>,
    /// A tree's rows walked ([`crate::spec::tree::verify_tree`]); a line's: empty.
    path: Vec<usize>,
}

/// Verifies `seq`'s drafts (taken from it) against its `n_tok` rows of a verify step, the next
/// of `rows` ([`accept::verify`]). Touches nothing but `seq`'s drafts and sampler, so the
/// sequences of a step may be verified before any of them advances.
fn verify_drafts(
    seq: &mut Seq<'_>,
    rows: &mut impl Iterator<Item = Row>,
    n_tok: usize,
    exact: bool,
    stop_tokens: &[u32],
) -> Verified {
    let drafts = std::mem::take(&mut seq.draft);
    let a = &mut seq.active;
    let mut mine: Vec<_> = rows.by_ref().take(n_tok).collect();
    mine.truncate(1 + drafts.tokens.len());
    let mut target = SeqTarget {
        keep_raw: a.logprobs.is_some(),
        device_picks: exact && a.logprobs.is_none() && a.sampler.is_greedy(),
        rows: mine,
        sampler: &mut a.sampler,
        raw: Vec::new(),
        mask_rows: a.min_tokens.saturating_sub(a.generated) as usize,
        stop_tokens,
    };
    let ends = ends_step(a.constraint.as_ref(), a.ignore_eos, stop_tokens);
    let (o, path) = match &drafts.tree {
        Some(tree) => crate::spec::tree::verify_tree(&mut target, tree, ends),
        None => {
            let o = accept::verify(&mut target, &drafts.tokens, &drafts.probs, ends);
            (o, Vec::new())
        }
    };
    let raw = target.raw;
    Verified {
        drafts,
        o,
        raw,
        path,
    }
}

/// One sequence being generated: everything but the model state.
struct Active<'t> {
    sampler: Sampler,
    constraint: Option<Constraint>,
    /// Its text: detokenizer, parsers, stop strings, sends ([`stream`]).
    text: stream::Text<'t>,
    /// Counts it among the live sequences while it exists ([`stream::Outbox::text`]).
    _live: stream::Live,
    logprobs: Option<u32>,
    /// `SamplingParams::prompt_logprobs` ([`prompt_lp`]).
    prompt_logprobs: Option<crate::engine::PromptLogprobs>,
    /// The prompt positions whose scores were sent (a prompt read again after a preemption
    /// sends none twice).
    prompt_sent: usize,
    max_tokens: u32,
    prompt_tokens: u32,
    generated: u32,
    /// When the first token was generated (the prompt was read).
    first_token: Option<Instant>,
    /// `Job::ignore_eos`: a stop token does not end the sequence.
    ignore_eos: bool,
    /// `Job::min_tokens`: stop tokens are masked and stop strings unchecked below it.
    min_tokens: u32,
    /// Prompt tokens served from the prefix cache.
    cached: u32,
    /// Draft and acceptance counts, when speculation is on.
    spec: Option<SpecCounters>,
    max_ctx: usize,
    out: mpsc::UnboundedSender<TokenEvent>,
    cancel: CancellationToken,
    /// When the sequence was admitted (prefill starts).
    admitted: Instant,
    /// Milliseconds it waited in the queue before admission.
    queue_ms: f64,
    /// When its first token was sampled (decode starts).
    first: Option<Instant>,
    /// The request's thinking budget, when it sent one ([`think_budget`]).
    budget: Option<think_budget::ThinkBudget<'t>>,
    /// `--stop-on-reasoning-close` for a chat reply in a format with reasoning
    /// ([`reasoning_stop`]).
    reasoning_stop: Option<reasoning_stop::ReasoningStop>,
    /// It ended on a row no token can be picked from ([`nan_row`]): nothing of it stays cached.
    poisoned: bool,
}

impl<'t> Active<'t> {
    /// Sequence `id`'s state, its text where `outbox` puts it.
    fn new(
        tokenizer: &'t Tokenizer,
        chat_format: &ChatFormat,
        job: &Job,
        max_ctx: usize,
        masks: &Arc<MaskPool>,
        outbox: &mut stream::Outbox,
        id: SeqId,
        call_undeclared: bool,
    ) -> Self {
        let constraint = match (&job.grammar, &job.tool_grammar, chat_format.strict_tools()) {
            (Some(g), _, _) => Some(Constraint::format(g, masks)),
            (None, Some(g), Some((open, _))) => Some(Constraint::tools(
                g,
                open,
                chat_format.tool_quirks().lenient,
                masks,
            )),
            _ => None,
        };
        let constraint = match (constraint, &job.first_call) {
            (Some(c), Some(first)) => Some(c.requiring(first, job.start.reasoning == Some(true))),
            (c, _) => c,
        };
        let spec = stream::TextSpec {
            grammar: constraint.is_some(),
            reasoning: job.start.reasoning.map(|inside| {
                let tools: &[super::Tool] = if job.grammar.is_none() {
                    &job.tools
                } else {
                    &[]
                };
                let parser = chat_format.reasoning_parser(inside, tools, call_undeclared);
                // Trimmed content after reasoning the prompt left open: the engine's off, whose
                // close starts with a newline.
                if inside && job.start.trim_content {
                    parser.with_first_newline_dropped()
                } else {
                    parser
                }
            }),
            trim_content: job.start.trim_content,
            tools: (job.grammar.is_none() && (!job.tools.is_empty() || chat_format.framed()))
                .then(|| chat_format.tool_parser(&job.tools, call_undeclared)),
            stop: StopMatcher::new(job.stop.clone()),
            logprobs: job.sampling.logprobs,
            // The markup only goes where a parser takes it out again.
            shown: match job.grammar {
                None => chat_format.shown_for(
                    job.start.reasoning.is_some(),
                    !job.tools.is_empty() || chat_format.framed(),
                ),
                Some(_) => Vec::new(),
            },
            think_tags: chat_format
                .think_tags()
                .filter(|_| job.grammar.is_none() && job.start.reasoning.is_some()),
            out: job.out.clone(),
        };
        let (text, live) = outbox.text(tokenizer, id, spec);
        // Not under a response format: its grammar decides every token. A reply that owes a call
        // may have to close its reasoning ([`Self::instead_of_end`]): a budget it never spends.
        let budget = job
            .budget
            .or(job.first_call.as_ref().map(|_| u32::MAX))
            .filter(|_| job.grammar.is_none())
            .zip(chat_format.think_marks())
            .map(|(n, marks)| {
                think_budget::ThinkBudget::new(
                    marks,
                    tokenizer,
                    n,
                    job.start.reasoning == Some(true),
                )
            });
        // A chat reply that splits reasoning, not under a response format.
        let reasoning_stop = (chat_format.reasoning_stop())
            .filter(|_| job.grammar.is_none())
            .zip(job.start.reasoning)
            .map(|(marks, inside)| reasoning_stop::ReasoningStop::new(marks, inside));
        Self {
            sampler: Sampler::for_prompt(&job.sampling, &job.prompt),
            constraint,
            text,
            _live: live,
            logprobs: job.sampling.logprobs,
            prompt_logprobs: job.sampling.prompt_logprobs,
            prompt_sent: 0,
            max_tokens: job.max_tokens,
            prompt_tokens: job.prompt.len() as u32,
            generated: 0,
            first_token: None,
            ignore_eos: job.ignore_eos,
            min_tokens: job.min_tokens,
            cached: 0,
            spec: None,
            max_ctx,
            out: job.out.clone(),
            cancel: job.cancel.clone(),
            admitted: Instant::now(),
            queue_ms: job.queued_at.elapsed().as_secs_f64() * 1e3,
            first: None,
            budget,
            reasoning_stop,
            poisoned: false,
        }
    }

    /// What the step must return for this sequence ([`logits_kind`]).
    fn logits_kind(&self) -> Logits {
        let plain = !self.constrained() && self.logprobs.is_none();
        logits_kind(
            plain && self.sampler.is_greedy(),
            plain.then(|| self.sampler.keep()).flatten(),
            self.generated,
            self.min_tokens,
        )
    }

    /// What [`Self::advance`] samples from, for a step row with device argmax `t` and `logits`
    /// (empty for an argmax-only row). A full row a greedy sequence asked for only to mask its
    /// stop tokens below `min_tokens` is not scanned on the host when the device argmax is
    /// already the pick (#695): `exact` (the model's device argmax is the host's
    /// [`super::sampling::argmax`], [`crate::model::core::Arch::argmax_first_of_ties`]) and
    /// `t` not one of the masked `stop_tokens`. A scan of GLM's ~155K vocabulary cost ~3 ms of
    /// host time on an AC922.
    fn row<'r>(
        &self,
        (t, logits, kept): &'r mut Row,
        exact: bool,
        stop_tokens: &[u32],
    ) -> StepRow<'r> {
        let t = *t;
        if !kept.is_empty() {
            StepRow::Kept(kept, logits)
        } else if logits.is_empty() || (exact && self.device_pick(t, stop_tokens)) {
            StepRow::Argmax(t)
        } else {
            StepRow::Logits(logits, t)
        }
    }

    /// Whether device argmax `t` is what [`Self::advance`] would pick from the full row: greedy
    /// sampling with nothing else to apply (no grammar, no log probabilities) and, below
    /// `min_tokens`, `t` not a stop token (the masked row's argmax is then the row's).
    fn device_pick(&self, t: u32, stop_tokens: &[u32]) -> bool {
        self.sampler.is_greedy()
            && self.logprobs.is_none()
            && !self.constrained()
            && (self.generated >= self.min_tokens || !stop_tokens.contains(&t))
    }

    /// Whether a grammar decides the next token: then it needs its full logits row and does
    /// not draft (strict tools only inside a call).
    fn constrained(&self) -> bool {
        self.constraint.as_ref().is_some_and(Constraint::active)
    }

    /// Drafts stop at the token that opens a strict tool call, so the call's tokens are
    /// sampled under its grammar ([`cut_at_opener`]), and at the end of the reasoning before a
    /// required call.
    fn cut_at_trigger(&self, draft: &mut Draft) {
        if let Some(c) = &self.constraint {
            for t in [c.trigger(), c.reasoning_end()].into_iter().flatten() {
                cut_at_opener(draft, t);
            }
        }
    }

    /// Whether the reply still owes the call its request requires.
    fn owes_call(&self) -> bool {
        self.constraint.as_ref().is_some_and(Constraint::owes_call)
    }

    /// Whether the reply is inside its reasoning, for its tool calls' grammar (whose text is on
    /// the engine thread). One that owes a call goes by the reasoning's tokens too, so markup
    /// the text does not show cannot keep it there.
    fn inside_reasoning(&self) -> bool {
        self.text.inside_reasoning()
            && !(self.owes_call() && self.budget.as_ref().is_some_and(|b| !b.inside()))
    }

    /// The token a reply that owes a call takes instead of its end: the close of its
    /// reasoning, else the call's opener.
    fn instead_of_end(&mut self) -> Option<u32> {
        let inside = self.inside_reasoning();
        match &mut self.budget {
            Some(b) if inside => Some(b.close()),
            _ => self.constraint.as_ref().and_then(Constraint::trigger),
        }
    }

    /// Drafts end where the thinking budget replaces a token ([`think_budget::ThinkBudget::cut`]).
    fn cut_at_budget(&self, drafts: &mut Vec<u32>) {
        if let Some(b) = &self.budget {
            b.cut(drafts);
        }
    }

    /// Sends the scores `lps` of prompt tokens (ascending) that were not sent yet.
    fn send_prompt_logprobs(&mut self, mut lps: Vec<crate::engine::PromptTokenLogprob>) {
        lps.retain(|l| l.pos as usize > self.prompt_sent && l.pos < self.prompt_tokens);
        if let Some(l) = lps.last() {
            self.prompt_sent = l.pos as usize;
            let _ = self.out.send(TokenEvent::PromptLogprobs(lps));
        }
    }

    /// What a verify step must return for this sequence's `n` rows ([`verify_logits`]).
    fn verify_logits(&self, n: usize) -> Logits {
        verify_logits(self.logits_kind(), n, self.generated, self.min_tokens)
    }

    /// When the request arrived (queued, before admission).
    fn arrived(&self) -> Instant {
        self.admitted
            .checked_sub(std::time::Duration::from_secs_f64(self.queue_ms / 1e3))
            .unwrap_or(self.admitted)
    }

    fn cancelled(&self) -> bool {
        self.cancel.is_cancelled() || self.out.is_closed()
    }

    /// Picks the next token from `logits` and streams its text (through `outbox` when the text
    /// is away). Returns the token to feed back, or `None` once the sequence has finished (and
    /// sent `Finished`, or an `Error` for a poisoned row: [`nan_row`]). `n_past` is the sequence
    /// length so far, for the context limit.
    fn advance(
        &mut self,
        out: StepRow<'_>,
        n_past: usize,
        stop_tokens: &[u32],
        outbox: &mut stream::Outbox,
    ) -> Option<u32> {
        if self.cancelled() {
            self.finish(outbox, FinishReason::Cancelled, None);
            return None;
        }
        let picked = matches!(out, StepRow::Picked(..));
        // The thinking budget's close, in place of the model's token; none while a tool call's
        // grammar decides the token (a call opened inside the reasoning), whose tokens do not
        // count either.
        let in_call = self.constraint.as_ref().is_some_and(Constraint::in_call);
        if let Some(b) = &mut self.budget {
            b.pause(in_call);
        }
        let forced = self.budget.as_ref().and_then(|b| b.forced());
        let (token, raw) = match (out, forced) {
            (StepRow::Poisoned, _)
            | (StepRow::Argmax(NO_TOKEN), _)
            | (StepRow::Logits(_, NO_TOKEN), Some(_)) => {
                self.poison(outbox, n_past);
                return None;
            }
            (StepRow::Logits(logits, _), Some(t)) => {
                // The CPU's argmax names a token for a row of NaNs too.
                if best_token(logits).is_none() {
                    self.poison(outbox, n_past);
                    return None;
                }
                (t, self.logprobs.map(|_| logits.to_vec()))
            }
            (StepRow::Kept(ids, logits), forced) => {
                let token = match forced {
                    Some(t) => best_token(logits).map(|_| t),
                    None => self.sampler.sample_kept(ids, logits),
                };
                let Some(token) = token else {
                    self.poison(outbox, n_past);
                    return None;
                };
                (token, None)
            }
            (StepRow::Logits(logits, argmax), None) => {
                let raw = self.logprobs.map(|_| logits.to_vec());
                // Below `min_tokens` stop tokens cannot be produced: mask them before sampling.
                // `logits_kind` guarantees the full row whenever masking is needed.
                if self.generated < self.min_tokens {
                    for &t in stop_tokens {
                        if let Some(l) = logits.get_mut(t as usize) {
                            *l = f32::NEG_INFINITY;
                        }
                    }
                }
                if let Some(constraint) = &mut self.constraint
                    && constraint.active()
                    && !constraint.mask(logits)
                {
                    // The model's NaNs, not the grammar? What the mask left of the row tells.
                    if argmax == NO_TOKEN || logits.iter().any(|l| l.is_nan()) {
                        self.poison(outbox, n_past);
                        return None;
                    }
                    tracing::warn!("no token allowed by the grammar");
                    self.end(outbox, FinishReason::Stop, false);
                    return None;
                }
                let Some(token) = self.sampler.sample(logits) else {
                    self.poison(outbox, n_past);
                    return None;
                };
                (token, raw)
            }
            (StepRow::Argmax(token), forced) => (forced.unwrap_or(token), None),
            (StepRow::Picked(token, raw), forced) => (forced.unwrap_or(token), raw),
        };
        self.first.get_or_insert_with(Instant::now);
        // `tool_choice` requires a call that is still to come: the reply does not end here.
        let instead = (forced.is_none()
            && !self.ignore_eos
            && stop_tokens.contains(&token)
            && self.owes_call())
        .then(|| self.instead_of_end())
        .flatten();
        let forced = forced.or(instead);
        let token = instead.unwrap_or(token);
        // A sequence with a grammar keeps its text on the engine thread for this.
        let reasoning = self.constraint.is_some() && self.inside_reasoning();
        if let Some(constraint) = &mut self.constraint {
            match constraint.accept(token, reasoning) {
                Ok(false) => {}
                Ok(true) => {
                    self.end(outbox, FinishReason::Stop, false);
                    return None;
                }
                Err(e) => {
                    tracing::warn!(%e, "sampled token rejected by the grammar");
                    self.end(outbox, FinishReason::Stop, false);
                    return None;
                }
            }
        }
        if !self.ignore_eos && stop_tokens.contains(&token) {
            // Tool calls made turn the stop into `ToolCalls`.
            self.end(outbox, FinishReason::Stop, true);
            return None;
        }
        // `--stop-on-reasoning-close`: a close with no reasoning open ends the reply as an
        // end-of-turn token does (not a thinking budget's own close, nor below `min_tokens`).
        if !self.ignore_eos
            && forced.is_none()
            && self.generated >= self.min_tokens
            && self.reasoning_stop.as_ref().is_some_and(|r| r.ends(token))
        {
            self.end(outbox, FinishReason::Stop, true);
            return None;
        }
        if !picked {
            self.sampler.accept(token);
        }
        self.generated += 1;
        self.first_token.get_or_insert_with(Instant::now);
        let in_call = self.constraint.as_ref().is_some_and(Constraint::in_call);
        if let Some(b) = &mut self.budget {
            b.accept(token);
            // The pause follows the call from the token that opens or closes it, so the next
            // step's drafts are cut at the right limit (`cut_at_budget`, before the next
            // `advance`): drafts past it would reach the sampler's penalties and be dropped.
            b.pause(in_call);
        }
        if let Some(r) = &mut self.reasoning_stop {
            r.accept(token);
        }

        // Stop strings are not checked until `min_tokens` tokens exist, nor on the thinking
        // budget's close: its `\n\n` is the engine's text, not the model's. Nor on the whitespace
        // before a required call.
        let checking = self.generated >= self.min_tokens && forced.is_none() && !self.owes_call();
        if let Some(stop) = self.text.token(outbox, token, raw, checking) {
            self.finish(outbox, FinishReason::StopSequence, Some(stop));
            return None;
        }
        // The one call the request asked for is complete.
        if self.constraint.as_ref().is_some_and(Constraint::done) {
            self.end(outbox, FinishReason::Stop, true);
            return None;
        }
        // The fed-back token needs a cache slot: stop when the context is full. The same test
        // as a verify step's early commit makes ([`early_commit::may_end`]).
        if early_commit::at_limit(self.generated, self.max_tokens, n_past, self.max_ctx) {
            self.end(outbox, FinishReason::Length, false);
            return None;
        }
        // Once its reasoning is over (and its close written), a required call comes next.
        if self.owes_call() && self.budget.as_ref().and_then(|b| b.forced()).is_none() {
            let inside = self.inside_reasoning();
            if let Some(constraint) = &mut self.constraint {
                constraint.wait_for_call(inside);
            }
        }
        Some(token)
    }

    /// End of generation: what the parsers still hold, then `Finished` with `reason` (with
    /// `tools`, `ToolCalls` instead of `Stop` when the sequence called tools).
    fn end(&mut self, outbox: &mut stream::Outbox, reason: FinishReason, tools: bool) {
        self.close(outbox, true, reason, None, tools);
    }

    /// `Finished` with `reason`, without releasing what the parsers hold.
    fn finish(
        &mut self,
        outbox: &mut stream::Outbox,
        reason: FinishReason,
        stop_sequence: Option<String>,
    ) {
        self.close(outbox, false, reason, stop_sequence, false);
    }

    fn close(
        &mut self,
        outbox: &mut stream::Outbox,
        flush: bool,
        reason: FinishReason,
        stop_sequence: Option<String>,
        tools: bool,
    ) {
        let end = stream::End {
            flush,
            reason,
            stop_sequence,
            usage: self.usage(),
            tools,
        };
        self.text.end(outbox, end);
    }

    /// The sequence failed: an `Error` event ends its stream.
    fn fail(&mut self, outbox: &mut stream::Outbox, e: String) {
        self.text.fail(outbox, e);
    }

    /// `(prefill_ms, decode_ms)`: admission to the first token, then the first token to now.
    /// A sequence that never produced a token reports the whole span as prefill.
    fn timings(&self) -> (f64, f64) {
        let now = Instant::now();
        let ms = |a: Instant, b: Instant| b.duration_since(a).as_secs_f64() * 1e3;
        match self.first {
            Some(first) => (ms(self.admitted, first), ms(first, now)),
            None => (ms(self.admitted, now), 0.0),
        }
    }

    /// The usage `Finished` reports now.
    fn usage(&self) -> Usage {
        let (prefill_ms, decode_ms) = self.timings();
        Usage {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.generated,
            cached_tokens: self.cached,
            prefill_ms: Some(prefill_ms),
            decode_ms: Some(decode_ms),
            queue_ms: Some(self.queue_ms),
            spec: self.spec,
        }
    }
}

#[cfg(test)]
mod tests;
