//! The settings every rank of a model over machines (`--tp-rank`) must share (#1484). The ranks
//! exchange the layers' summed parts only: routers, norms, hyper-connection mixers and the sparse
//! attention's pool choice run on every rank from its own copy, so a rank on another kernel gets
//! other hidden states, and nothing says so. Rank 0 sends its values after its hello
//! ([`crate::node::Request::TpSettings`]) and the other ranks compare them with their own
//! ([`check`]).
//!
//! A flag whose text in `docs/serving.md` or `--help` says that it moves the output goes on one of
//! the two lists here, [`COMPARED`] or [`FREE`] (a test in `src/cli/serve/tests.rs` says so). The
//! ranks of one process (`--tp 2`) share the switches and one [`LmConfig`], so nothing is compared
//! there.

#[cfg(test)]
mod tests;

use std::hash::{Hash, Hasher};

use super::report::value_name;
use super::{DeviceChoice, LmConfig};
use crate::engine::switches::Switches;
use crate::model::core::{self, Model};
use crate::model::qwen4::{self, qsa_attn};
use crate::node::Setting;

/// A rank's value of a compared flag, and whether it was asked for (not the default).
type Value = (String, bool);

/// What a value is read from: the settings once the load has applied them, the loaded model,
/// whether its attention is paged and the layers its steps capture for a drafter.
pub struct Rank<'a> {
    pub cfg: &'a LmConfig,
    pub model: &'a Model,
    pub paged: bool,
    pub captures: &'a [usize],
}

/// A compared flag's name (the one that turns it away from the default) and its value.
pub type Compared = (&'static str, fn(&Rank<'_>) -> Value);

fn on(v: bool) -> String {
    if v { "on" } else { "off" }.into()
}

/// A switch that is off by default.
fn off_by_default(v: Option<bool>) -> Value {
    (on(v.unwrap_or(false)), v.is_some())
}

/// A switch that is on by default (its flag turns it off).
fn on_by_default(v: Option<bool>) -> Value {
    (on(v.unwrap_or(true)), v.is_some())
}

/// A plain flag.
fn flag(v: bool) -> Value {
    (on(v), v)
}

/// A flag with named values.
fn named<T: clap::ValueEnum + Default + PartialEq>(v: T) -> Value {
    (value_name(&v), v != T::default())
}

macro_rules! switches {
    ($f:ident: $($name:literal $field:ident),+ $(,)?) => {
        &[$(($name, |r| $f(r.cfg.switches.$field))),+]
    };
}

/// Switches that are off by default, by [`Switches`] field.
const OFF_BY_DEFAULT: &[Compared] = switches!(off_by_default:
    "--gated-norm" gated_norm,
    "--moe-combine" moe_combine,
    "--moe-low-bit" moe_low_bit,
    "--gdn-mma" gdn_mma,
    "--ada-prompt-kernels" ada_prompt,
    "--q-small-m-wide" q_small_m_wide,
    "--shexp-side" shexp_side,
    "--legion-router" legion_router,
    "--nvfp4-mmvq-glu" nvfp4_mmvq_glu,
    "--fp8-small-batch-gemv" fp8_small_batch_gemv,
    "--fp8-sliced-k" fp8_sliced_k,
    "--hopper-gemm" hopper_gemm,
    "--hopper-attn" hopper_attn,
    "--nvfp4-wide-mv" nvfp4_wide_mv,
    "--nvfp4-expert-rows-bf16" nvfp4_expert_rows_bf16,
    "--moe-pad-remap-tiered" moe_pad_remap_tiered,
    "--paged-verify-split" paged_verify_split,
    "--paged-verify-split-wmma" paged_verify_split_wmma,
    "--shexp-gate" shexp_gate,
    "--decode-fuse" decode_fuse,
    "--expert-mv-device" expert_mv_device,
    "--expert-mv-q4k-units" expert_mv_q4k_units,
    "--qsa-scores-tc" qsa_scores_tc,
    "--qsa-scores-mma" qsa_scores_mma,
    "--qsa-scores-f16" qsa_scores_f16,
    "--qsa-attn-chain" qsa_attn_chain,
    "--hc-mix-bf16" hc_mix_bf16,
    "--hc-mix-q8-inject" hc_mix_q8_inject,
    "--hc-fuse" hc_fuse,
    "--hc-streams-bf16" hc_streams_bf16,
    "--hc-bf16" hc_bf16,
    "--prompt-bf16-mixed" prompt_bf16_mixed,
    "--dense-int8-prompt" dense_int8_prompt,
    "--hc-mix-f16" hc_mix16,
    "--hc-mix-rebuild-bf16" hc_mix_rebuild_bf16,
    "--hc-inject-mv" hc_inject_mv,
    "--hc-norm-fma" hc_norm_fma,
    "--glm-expert-mv" glm_expert_mv,
    "--ds41-expert-mv" ds41_expert_mv,
    "--glm-decode-mv" glm_decode_mv,
    "--glm-mla-tc" glm_mla_tc,
    "--glm-expert-q8" glm_expert_q8,
);

/// Switches that are on by default, by [`Switches`] field.
const ON_BY_DEFAULT: &[Compared] = switches!(on_by_default:
    "--no-stable-fusions" stable_fusions,
    "--no-verify-invariant" verify_invariant,
    "--hc-mix-ggml" hc_mix,
    "--hc-post-norm-ggml" hc_post_norm,
);

/// The other flags: values, and what the load works out.
const VALUES: &[Compared] = &[
    ("--nvfp4-act", |r| named(r.cfg.nvfp4_act)),
    ("--fp8-act", |r| named(r.cfg.fp8_act)),
    ("--nvfp4-mm", |r| named(r.cfg.nvfp4_mm)),
    ("--nvfp4-a4", |r| named(r.cfg.nvfp4_a4)),
    ("--hf-fp8", |r| named(r.cfg.hf_fp8)),
    ("--dense-nvfp4", |r| flag(r.cfg.dense_nvfp4)),
    ("--dense-int8", |r| flag(r.cfg.dense_int8)),
    ("--weights-fp16", |r| named(r.cfg.fp16.mode)),
    ("--weights-fp16-gates", |r| flag(r.cfg.fp16.gates)),
    ("--hc-inject-f32", |r| flag(r.cfg.fp16.hc_inject_f32)),
    ("--glm-hc-f32", |r| flag(r.cfg.glm_hc_f32)),
    ("--glm-route-bias", |r| {
        (
            r.cfg.glm_route_bias.to_string(),
            r.cfg.glm_route_bias != 0.0,
        )
    }),
    ("--glm-prune", prune),
    ("--cache-type-k", |r| named(r.cfg.cache_types.k)),
    ("--cache-type-v", |r| named(r.cfg.cache_types.v)),
    ("--attention", |r| {
        let kind = if r.paged { "paged" } else { "gather" };
        (kind.into(), r.cfg.attention != core::Attention::Auto)
    }),
    ("--tu-attn-ffma", |r| flag(r.cfg.tu_attn_ffma)),
    ("--paged-quant-decode", |r| {
        // `--paged-quant-prefill` implies it.
        flag(r.cfg.paged_quant_decode || r.cfg.paged_quant_prefill)
    }),
    ("--paged-quant-prefill", |r| flag(r.cfg.paged_quant_prefill)),
    ("--moe-kernel", |r| {
        (
            value_name(&r.model.moe_kernel()),
            r.cfg.moe_kernel != core::MoeKernel::Auto,
        )
    }),
    ("--expert-mv", |r| {
        let kind = if r.cfg.expert_mv { "legion" } else { "ggml" };
        (kind.into(), !r.cfg.expert_mv)
    }),
    ("--hc-fp8-mma", |r| mixer_mma(r).0),
    ("--hc-fp8-mma-max", |r| mixer_mma(r).1),
    ("--hc-bf16-steps", |r| {
        let from = r.cfg.switches.hc_bf16_steps;
        (from.map_or("off".into(), |n| n.to_string()), from.is_some())
    }),
    ("--nvfp4-expert-mv-max", |r| {
        let given = r.cfg.switches.nvfp4_expert_mv_max.is_some();
        (crate::model::nvfp4_mm::expert_mv_max().to_string(), given)
    }),
    ("--nvfp4-expert-mv-split", |r| {
        let given = r.cfg.switches.nvfp4_expert_mv_split.is_some();
        (
            value_name(&crate::model::nvfp4_mm::expert_mv_split()),
            given,
        )
    }),
    ("--paged-verify-split-keys", |r| {
        let keys = r.cfg.switches.paged_verify_split_keys;
        (keys.map_or("off".into(), |k| k.to_string()), keys.is_some())
    }),
    ("--moe-pair-out", |r| {
        let given = r.cfg.switches.moe_pair_out.is_some();
        (
            value_name(&crate::model::moe_ffn::PairOut::configured()),
            given,
        )
    }),
    ("--expert-mv-vram", |r| {
        let mode = r.cfg.switches.expert_mv_vram;
        (mode.unwrap_or(0).to_string(), mode.is_some())
    }),
    ("--expert-mv-link-ctas", |r| {
        let given = r.cfg.switches.expert_mv_link_ctas.is_some();
        (core::expert_mv::link_ctas().to_string(), given)
    }),
    ("--q8-group", |r| {
        let kind = match core::q8_group::mode() {
            core::q8_group::Mode::Default => "default",
            core::q8_group::Mode::All => "on",
            core::q8_group::Mode::Off => "off",
        };
        (kind.into(), r.cfg.switches.q8_group.is_some())
    }),
    ("--dense-mv-wide-chain", |r| {
        let v = r.cfg.switches.dense_mv_wide_chain;
        (v.map_or("default".into(), on), v.is_some())
    }),
    ("--gdn-state", |r| {
        let v = r.cfg.switches.gdn_state_bf16;
        let kind = if v == Some(true) { "bf16" } else { "f32" };
        (kind.into(), v.is_some())
    }),
    // An MTP head of its own file: each rank computes its share of the head's layer. Else the
    // layers a drafter reads: the ranks' exchanges differ, and the first prompt hangs, where the
    // captures do (#1541).
    ("--spec-draft", |r| {
        let head = r.model.mtp_weights().is_some();
        let value = match (head, r.captures) {
            (true, _) => "an MTP head".into(),
            (_, []) => "reads no layers".into(),
            (_, layers) => format!("reads layers {layers:?}"),
        };
        (value, head || !r.captures.is_empty())
    }),
    ("--qsa-topk-ggml", |r| flag(r.cfg.qsa_topk_ggml)),
    ("--qsa-attn-half", |r| {
        let given = r.cfg.switches.qsa_attn_half.is_some();
        (value_name(&qsa_attn::attn_half()), given)
    }),
];

/// `--hc-fp8-mma` and `--hc-fp8-mma-max`, off where the model has no `--hc-fp8` copies to read.
fn mixer_mma(r: &Rank<'_>) -> (Value, Value) {
    let s: &Switches = &r.cfg.switches;
    let from = s.hc_fp8_mma.unwrap_or(0);
    if from == 0 || r.model.fp8_copies() & 4 == 0 {
        return (("off".into(), false), ("off".into(), false));
    }
    let to = s.hc_fp8_mma_max.unwrap_or(qwen4::hc_fp8::MMA_TOKENS);
    (
        (from.to_string(), true),
        (to.to_string(), s.hc_fp8_mma_max.is_some()),
    )
}

/// `--glm-prune`: the penalty and the list, by its length and a hash.
fn prune(r: &Rank<'_>) -> Value {
    let Some(p) = &r.cfg.glm_prune else {
        return ("off".into(), false);
    };
    let mut h = std::hash::DefaultHasher::new();
    p.pairs.hash(&mut h);
    let text = format!(
        "{} experts (list {:08x}) by {}",
        p.pairs.len(),
        h.finish() as u32,
        p.penalty
    );
    (text, true)
}

/// The flags every rank must share, in the order a mismatch names them.
pub const COMPARED: [&[Compared]; 3] = [VALUES, OFF_BY_DEFAULT, ON_BY_DEFAULT];

const CHUNKS: &str = "rank 0 cuts the steps and sends them";
const DRAFTS: &str = "rank 0 picks the drafts and their depth, every rank verifies the same tokens";
const FP8: &str = "compared by the hello (`check_tp_dense`), with what the loaded weights have";
const PAIR: &str = "`--tp 2` in one process only";

/// Flags that move the output but may differ between ranks, or are compared elsewhere, and why.
pub const FREE: &[(&str, &str)] = &[
    ("--dense-fp8", FP8),
    ("--dense-fp8-prompt", FP8),
    ("--hc-fp8", FP8),
    ("--head-fp8", FP8),
    ("--fp8-all", "short for other flags, each of them compared"),
    (
        "--prompt-step-grid",
        "compared by the hello's answer (`same_router_cell`)",
    ),
    ("--max-batch-tokens", CHUNKS),
    ("--compute-headroom", CHUNKS),
    ("--prefill-slots", CHUNKS),
    ("--prompt-fold-min", CHUNKS),
    ("--admit-gather-ms", CHUNKS),
    ("--long-micro-even", CHUNKS),
    ("--long-micro-taper", CHUNKS),
    ("--pipeline-auto", "a layer split only"),
    ("--auto-recover-memory", "refused with `--tp-rank`"),
    (
        "--mmproj-mode",
        "rank 0 alone runs the vision tower and sends its rows",
    ),
    (
        "--cpu-expert-share",
        "each rank's experts go into the exchanged sum, so every rank gets the same total; \
         `auto` measures each machine",
    ),
    ("--tp-overlap-sums", PAIR),
    ("--tp-sum-bf16", PAIR),
    (
        "--ple-ops",
        "on with or without the flag, kept for older scripts",
    ),
    ("--spec-block-window", DRAFTS),
    ("--spec-chain-stop", DRAFTS),
    ("--spec-draft-hold-take-ins", DRAFTS),
    ("--spec-draft-one-pass", DRAFTS),
    ("--spec-draft-shared-prior", DRAFTS),
    ("--spec-draft-short-block", DRAFTS),
    ("--spec-draft-repeat", "refused with more than one GPU"),
    ("--spec-draft-tree", "refused with more than one GPU"),
    ("--spec-draft-vocab-conv", DRAFTS),
    ("--spec-draft-vocab-list", DRAFTS),
    ("--spec-fast-climb", DRAFTS),
    ("--spec-fixed-from", DRAFTS),
    ("--spec-max-batch", DRAFTS),
    ("--spec-max-rows", DRAFTS),
    ("--spec-mtp-ngram", DRAFTS),
];

/// The compared entry that is no flag: kernels are picked by it.
const GPU: &str = "the GPU's compute capability";

/// This rank's values, for [`check`].
pub(super) fn of(rank: &Rank<'_>) -> Vec<Setting> {
    let cc = matches!(rank.cfg.device, DeviceChoice::Cuda)
        .then(|| crate::hw::per_device::cc(0))
        .flatten();
    let gpu = Setting {
        name: GPU.into(),
        value: cc.map_or("none".into(), |(major, minor)| format!("{major}.{minor}")),
        given: false,
    };
    COMPARED
        .iter()
        .flat_map(|list| list.iter())
        .map(|(name, value)| {
            let (value, given) = value(rank);
            Setting {
                name: (*name).into(),
                value,
                given,
            }
        })
        .chain([gpu])
        .collect()
}

/// A rank's check of rank 0's settings `theirs` against its own, `mine`: an error naming every
/// flag that differs and both values. A difference nobody asked for (both ranks at the default,
/// two kinds of GPU) is returned to be warned of.
pub(super) fn check(theirs: &[Setting], mine: &[Setting]) -> Result<Option<String>, String> {
    let names = |s: &[Setting]| s.iter().map(|s| s.name.clone()).collect::<Vec<_>>();
    if names(theirs) != names(mine) {
        return Err(
            "rank 0 compares other flags than this build: run the same legion on every rank".into(),
        );
    }
    let differ = |asked: bool| {
        (theirs.iter().zip(mine))
            .filter(|(t, m)| t.value != m.value && (t.given || m.given) == asked)
            .map(|(t, m)| format!("{} (rank 0: {}, this rank: {})", t.name, t.value, m.value))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let asked = differ(true);
    if !asked.is_empty() {
        return Err(format!(
            "the ranks run different kernels, so their hidden states would drift apart: {asked}. \
             Give every rank the same flags"
        ));
    }
    let auto = differ(false);
    Ok((!auto.is_empty()).then_some(auto))
}
