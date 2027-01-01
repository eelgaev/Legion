//! The MTP head of a MoE model that does not fit in VRAM, whole in VRAM (#1543).
//!
//! On a gaming PC's one GPU ([`super::ssd_tier::host_tier_wanted`]) the model's routed experts sit
//! in host memory, or partly on the SSD, and the hot ones in the VRAM expert cache. The head's
//! layer has routed experts of its own (1.7 GiB on Qwen3.8-Flash-Next) and runs for every token,
//! so they load into VRAM with the rest of the head ([`super::layout::Layout::device_exps`]): no
//! cache slot, swap, host copy or read of the file after the load. Everything sized later (the KV
//! pool, the expert cache) is sized to the VRAM the head leaves. Where it leaves no useful
//! cache, the load goes on without drafting ([`without_drafting`]).

use super::LmConfig;
use crate::gguf::TensorInfo;

#[cfg(test)]
mod tests;

/// Where the load puts the MTP head's routed experts.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) enum HeadExperts {
    /// Where the model's own go (or there is no head, or none of its own experts).
    #[default]
    WithModel,
    /// In VRAM, whole.
    Vram,
    /// They do not fit there beside a useful expert cache: why, for the log.
    NoRoom(String),
}

/// The names of the head's routed-expert tensors: those of the blocks past the decoder's
/// `n_layer`, in the model's file or in the head's own.
pub(super) fn expert_names<'t>(
    tensors: impl IntoIterator<Item = &'t TensorInfo>,
    n_layer: usize,
) -> Vec<String> {
    tensors
        .into_iter()
        .filter(|t| {
            t.name.contains("_exps.")
                && super::layout::layer_of(&t.name).is_some_and(|il| il >= n_layer)
        })
        .map(|t| t.name.clone())
        .collect()
}

/// The VRAM of the one GPU before the load, in bytes.
#[derive(Debug, Clone, Copy)]
pub(super) struct Room {
    /// Free now, less `--keep-vram-free`.
    pub free: u64,
    /// Every weight the load puts there, the whole head included.
    pub weights: u64,
    /// The head's routed experts among them.
    pub head_experts: u64,
    /// `--compute-headroom`: the step buffers.
    pub steps: u64,
    /// The KV cache of one full context.
    pub kv: u64,
    /// `--expert-cache-gib`.
    pub cache: Option<u64>,
}

impl Room {
    /// What is left for the expert cache: the free VRAM less the weights, the step buffers and
    /// the KV cache, which takes at most half of it (as [`super::vram::CacheShare::Half`]).
    pub fn cache_left(&self) -> u64 {
        let left = self.free.saturating_sub(self.weights + self.steps);
        left - self.kv.min(left / 2)
    }

    /// The least expert cache worth having beside the head: the size asked for, else twice the
    /// head's experts, so that the head takes at most a third of the VRAM the experts get. (A
    /// rule of thumb, not measured: a 16 GB card keeps the head of Qwen3.8-Flash-Next, a 12 GB
    /// one does not.)
    pub fn cache_needed(&self) -> u64 {
        self.cache.unwrap_or(2 * self.head_experts)
    }

    /// Whether the head's experts go to VRAM.
    pub fn place(&self) -> HeadExperts {
        let (left, needed) = (self.cache_left(), self.cache_needed());
        if left >= needed {
            return HeadExperts::Vram;
        }
        let mib = |b: u64| b >> 20;
        HeadExperts::NoRoom(format!(
            "the MTP head's experts take {} MiB of VRAM, which leaves {} MiB for the model's \
             expert cache ({} MiB needed)",
            mib(self.head_experts),
            mib(left),
            mib(needed)
        ))
    }
}

/// Turns `--spec mtp` off in `cfg`, with the settings only its head reads.
pub(super) fn without_drafting(cfg: &mut LmConfig) {
    cfg.spec = crate::spec::SpecConfig::default();
    cfg.draft_vocab = 0;
    cfg.draft_vocab_list = None;
    cfg.draft_vocab_conv = 0;
    cfg.mtp_window = None;
}
