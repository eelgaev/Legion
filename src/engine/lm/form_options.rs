//! What each `legion serve` option needs of an imported model (`--form`, #1446): a hand-written
//! architecture says in the docs which options are for it, a form has no name to look up. The
//! options given that find nothing in the form to act on are named in the log once the model is
//! opened ([`idle`]), and none is ignored in silence: a test in `src/cli/serve/tests.rs` has every
//! option of `serve` here, so a new one needs its line.
//!
//! What a form cannot run with at all is refused before the load (`check_form` in
//! `src/engine/lm.rs`).

use super::LmConfig;
use crate::ggml::types;
use crate::gguf::GgufFile;
use crate::model::core::Hparams;
use crate::model::form::Form;
use crate::spec::SpecKind;

/// The parts of a form that options act on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Has {
    /// Whole layers around a delta rule, or the rule alone.
    pub delta: bool,
    /// Residual streams with mixers.
    pub streams: bool,
    /// Routed experts, and a shared one beside them.
    pub experts: bool,
    pub shared: bool,
    /// Attention to chosen groups of tokens.
    pub sparse: bool,
    /// Rows of a hashed table added to the streams.
    pub table: bool,
    /// Weights in NVFP4 and in FP8 (the files', or copies made at the load).
    pub nvfp4: bool,
    pub fp8: bool,
}

/// What an option needs to have an effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Need {
    /// Nothing of the model: the server, the steps, the caches, or kernels every model runs.
    Any,
    /// Says itself whether it found something (`copies` in `src/hf/form.rs`).
    Said,
    Delta,
    Streams,
    Experts,
    Shared,
    Sparse,
    Table,
    Nvfp4,
    Fp8,
    /// A drafter, which an imported model does not run with.
    Drafts,
    /// Several GPUs or machines working on one layer, which it does not run on.
    Ranks,
    /// Never has one, and why.
    Never(&'static str),
}

use Need::*;

const OTHER: Need = Never("for another architecture");
const GGUF: Need = Never("for weights of a GGUF file or a Basalt pack");

/// Options by the start of their names (without the dashes and a leading `no-`), for what
/// [`EXACT`] does not have. The first that fits counts.
const STARTS: &[(&str, Need)] = &[
    ("gdn", Delta),
    ("delta-prep", Delta),
    ("gated-norm", Delta),
    ("joined-prompt-z", Delta),
    ("dense-mv-ab", Delta),
    ("mvf-ab", Delta),
    ("gate-", Delta),
    ("hc-", Streams),
    ("qsa-", Sparse),
    ("ngram-", Table),
    ("ple-", Table),
    ("nvfp4-", Nvfp4),
    ("fp8-", Fp8),
    ("moe-", Experts),
    ("expert-ssd", OTHER),
    ("expert", Experts),
    ("router-", Experts),
    ("prefill-stag", Experts),
    ("prefill-keep", Experts),
    ("shexp-", Shared),
    ("shared-quant", GGUF),
    ("q8-", GGUF),
    ("q4k-", GGUF),
    ("q40-", GGUF),
    ("q-small", GGUF),
    ("tu-mmq", GGUF),
    ("spec", Drafts),
    ("mtp-", Drafts),
    ("draft-", Drafts),
    ("verify-", Drafts),
    ("commit-", Drafts),
    ("tp", Ranks),
    ("node-r", Ranks),
    ("node-p", Ranks),
    ("node-s", Ranks),
    ("meta-", Ranks),
    ("ssd-prefetch", OTHER),
    ("glm-", OTHER),
    ("ds41-", OTHER),
    ("nc-", OTHER),
    ("ring-", OTHER),
    ("swa-", OTHER),
    ("control-vector", Any),
    ("conv-", Any),
    ("kv-", Any),
    ("stage-graph", Any),
    ("prompt-", Any),
    ("prefix-", Any),
    ("long-", Any),
    ("pipeline-", Any),
    ("default-", Any),
    ("load-", Any),
    ("max-", Any),
    ("registry-", Any),
    ("hw-counters", Any),
];

/// Options that [`STARTS`] would put elsewhere, or not at all.
const EXACT: &[(&str, Need)] = &[
    ("ada-prompt-kernels", Any),
    ("prompt-bf16-mixed", Any),
    ("weights-fp16", Any),
    ("weights-fp16-gates", Experts),
    ("hc-inject-f32", Streams),
    ("hc-pack-bf16", GGUF),
    ("dense-fp8", Said),
    ("dense-int8", Said),
    ("head-fp8", Said),
    ("hc-fp8", Said),
    ("fp8-all", Said),
    ("dense-fp8-prompt", Fp8),
    ("dense-int8-prompt", Fp8),
    ("dense-nvfp4", Never("for GLM-5.3-Flash's copies")),
    (
        "hf-fp8",
        Never("an imported model keeps its FP8 weights as the files have them"),
    ),
    ("legion-router", Experts),
    ("stable-fusions", Experts),
    ("cpu-expert-share", Experts),
    ("cpu-expert-workers", Experts),
    ("cpu-expert-smt", Experts),
    ("host-experts", Experts),
    ("after-overlap", Experts),
    ("lend-audit", Experts),
    ("prefill-ring", Experts),
    ("prefill-learn", Experts),
    ("prefill-peer-stage", Experts),
    ("prefix-states-vram", Experts),
    ("short-prompt-tokens", Experts),
    ("short-image-tokens", Experts),
    ("decode-fuse", Streams),
    ("norm-rope", Sparse),
    ("kv-append", Sparse),
    ("joined-prompt-qkv", Any),
    ("joined-prompt-min-tokens", Any),
    ("audit-graph-inputs", Any),
    ("moe-pad-remap", Drafts),
    ("moe-pad-remap-tiered", Drafts),
    ("moe-pad-remap-probe", Drafts),
    ("moe-pad-skip", Drafts),
    ("moe-pad-skip-tiered", Drafts),
    ("moe-pad-skip-layout-only", Drafts),
    ("gdn-commit-runs", Drafts),
    ("gdn-commit-in-verify", Drafts),
    ("gdn-replay-smem", Drafts),
    ("gdn-replay-few", Drafts),
    ("gdn-pad-skip", Drafts),
    ("gdn-state-defer", Drafts),
    ("gdn-state-defer-rows", Drafts),
    ("gdn-state-defer-min-seqs", Drafts),
    ("gdn-ggml", Drafts),
    ("ple-early-reads", Drafts),
    ("nvfp4-once", Drafts),
    ("nvfp4-once-down", Drafts),
    ("paged-verify-split", Drafts),
    ("paged-verify-split-keys", Drafts),
    ("paged-verify-split-wmma", Drafts),
    ("commit-beside-draft", Drafts),
    ("pipeline-mtp-split", Drafts),
    ("head-mm", Drafts),
    ("verify-invariant", Drafts),
    ("spec", Any),
    ("spec-k", Any),
    ("pair-tp", Ranks),
    ("kv-slots", Ranks),
    ("kv-slot-stage-rows", Ranks),
    ("head-rope-fused", OTHER),
    ("gemma4-compact-global-kv", OTHER),
    ("relu-clamp-ggml", OTHER),
    ("bf16-pack", Any),
    ("hopper-pdl", Experts),
    ("dense-mmq-few", GGUF),
    ("expert-mmq", GGUF),
    ("expert-mmq-few", GGUF),
    ("expert-grouped", GGUF),
    ("expert-mv-q4k-units", GGUF),
    ("expert-mv-q4k-hold", GGUF),
    ("moe-low-bit", GGUF),
    ("hc-mix-q8-inject", GGUF),
    ("hc-up-mix-codes", GGUF),
    ("mock-step-ms", Never("for the mock engine")),
    ("chat-template-file", Any),
    // Kernels for the matmuls and the attention every model runs.
    ("hopper-gemm", Any),
    ("hopper-attn", Any),
    ("joined-matmuls", Any),
    ("dense-mv-ggml", Any),
    ("dense-mv-small", Any),
    ("dense-mv-f32", Any),
    ("dense-mv-split", Any),
    ("dense-mv-wide-chain", Any),
    ("cluster-select", Any),
    ("read-ahead", Any),
    ("node-fuse-ggml", Any),
    ("input-pack", Any),
    ("stage-launch-ahead", Any),
    ("attention", Any),
    ("paged-prefill-m884", Any),
    ("paged-prefill-qm", Any),
    ("paged-quant-decode", Any),
    ("paged-quant-prefill", Any),
    ("tu-attn-ffma", Any),
    ("cache-type-k", Any),
    ("cache-type-v", Any),
    // Where it runs and how steps are cut.
    ("device", Any),
    ("threads", Any),
    ("gpus", Any),
    ("layer-split", Any),
    ("split-batches", Any),
    ("split-last-extra", Any),
    ("numa", Any),
    ("mmap", Any),
    ("keep-load-cache", Any),
    ("ctx-size", Any),
    ("prefill-slots", Any),
    ("prefill-chunk", Any),
    ("prefill-even", Any),
    ("uma-free-gib", Any),
    ("compute-headroom", Any),
    ("keep-vram-free", Any),
    ("auto-recover-memory", Any),
    ("warmup-prompt", Any),
    ("warmup-shapes", Any),
    ("admit-gather-ms", Any),
    ("deterministic", Any),
    ("deterministic-gather-ms", Any),
    ("scheduling-policy", Any),
    ("itl-target", Any),
    ("ttft-target", Any),
    ("decode-floor", Any),
    ("grammar-threads", Any),
    ("stream-thread-seqs", Any),
    ("fair-share", Any),
    // The server and its answers.
    ("host", Any),
    ("port", Any),
    ("engine", Any),
    ("log-format", Any),
    ("color", Any),
    ("model", Any),
    ("hfmodel", Any),
    ("form", Any),
    ("model-name", Any),
    ("mmproj", Any),
    ("mmproj-mode", Any),
    ("undeclared-tool-calls", Any),
    ("tool-grammar", Any),
    ("stop-on-reasoning-close", Any),
    ("sampling-defaults", Any),
    ("served-model-name", Any),
    ("shutdown-timeout-secs", Any),
    ("tls-cert", Any),
    ("tls-key", Any),
    ("api-key", Any),
    ("admin-key", Any),
    ("cors", Any),
    ("webui", Any),
    ("stats-interval", Any),
    ("status-line", Any),
    ("tui", Any),
];

/// What `option` (with or without its dashes) needs; `None` for one this list does not know.
pub fn need(option: &str) -> Option<Need> {
    let name = option.trim_start_matches('-');
    let bare = name.strip_prefix("no-").unwrap_or(name);
    let exact = EXACT.iter().find(|(n, _)| *n == bare).map(|e| e.1);
    let start = || STARTS.iter().find(|(s, _)| bare.starts_with(s));
    exact.or_else(|| start().map(|s| s.1))
}

impl Has {
    pub fn of(gguf: &GgufFile, form: &Form) -> Self {
        let f = &form.fused;
        let all = gguf.tensors();
        let any = |ty| all.iter().any(|t| t.ggml_type == ty);
        Self {
            delta: !f.learns.is_empty() || !f.rules.is_empty(),
            streams: f.streams.is_some(),
            experts: f.kind.is_some(),
            shared: all.iter().any(|t| t.name.contains("_shexp.")),
            sparse: f.sparse.is_some(),
            table: f.memory.is_some(),
            nvfp4: any(types::NVFP4),
            fp8: any(types::I8),
        }
    }

    /// Why an option that needs `need` has nothing to act on; `None` where it has.
    fn lacks(&self, need: Need) -> Option<&'static str> {
        let (is, why) = match need {
            Any | Said => return None,
            Never(why) => (false, why),
            Delta => (self.delta, "no delta rule"),
            Streams => (self.streams, "no residual streams with mixers"),
            Experts => (self.experts, "no routed experts"),
            Shared => (self.shared, "no shared expert"),
            Sparse => (self.sparse, "no attention to chosen groups of tokens"),
            Table => (self.table, "no hashed table"),
            Nvfp4 => (self.nvfp4, "no NVFP4 weights"),
            Fp8 => (self.fp8, "no weights or copies in 8 bits"),
            Drafts => (false, "an imported model does not draft"),
            Ranks => (false, "an imported model runs whole layers on one GPU"),
        };
        (!is).then_some(why)
    }
}

/// Those of `given` (options as typed, `--name`) with nothing to act on in a model that has `has`,
/// each with the reason.
pub fn idle(given: &[String], has: &Has) -> Vec<String> {
    let why = |o: &String| match need(o) {
        Some(n) => has.lacks(n),
        None => Some("not known to act on an imported model"),
    };
    let all = given.iter();
    all.filter_map(|o| Some(format!("{o} ({})", why(o)?)))
        .collect()
}

/// Once an imported model's files are open and before its weights load: refuses drafts where the
/// model carries numbers from token to token, and names the options without effect.
pub(super) fn check(cfg: &LmConfig, gguf: &GgufFile) -> Result<(), String> {
    if cfg.form.is_none() {
        return Ok(());
    }
    let hp = Hparams::from_gguf(gguf).map_err(|e| e.to_string())?;
    let Some(form) = hp.arch.as_any().downcast_ref::<Form>() else {
        return Ok(());
    };
    if cfg.spec.kind != SpecKind::None && form.carries_any() {
        return Err(
            "--form does not run with --spec here: this model carries numbers from token to \
             token, and a draft that is not taken could not be undone"
                .into(),
        );
    }
    let idle = idle(&cfg.given, &Has::of(gguf, form));
    if !idle.is_empty() {
        tracing::warn!("without effect on this imported model: {}", idle.join(", "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_without_their_part_are_named() {
        let given: Vec<String> = [
            "--max-seqs",
            "--hc-bf16",
            "--no-gdn-ahead",
            "--shexp-side",
            "--dense-nvfp4",
            "--mtp-window",
            "--new-option",
        ]
        .map(String::from)
        .into();
        let has = Has {
            delta: true,
            ..Has::default()
        };
        let named = idle(&given, &has);
        let start = |s: &str| named.iter().any(|n| n.starts_with(s));
        assert_eq!(named.len(), 5, "{named:?}");
        assert!(!start("--max-seqs") && !start("--no-gdn-ahead"));
        assert!(start("--hc-bf16 (no residual streams"), "{named:?}");
        assert!(start("--new-option (not known"), "{named:?}");
        let all = Has {
            streams: true,
            shared: true,
            ..has
        };
        assert_eq!(idle(&given, &all).len(), 3);
        // The longer name decides.
        assert_eq!(need("--expert-ssd-readers"), Some(OTHER));
        assert_eq!(need("--expert-swaps"), Some(Experts));
    }
}
