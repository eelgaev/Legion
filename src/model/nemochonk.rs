//! NemoChonk (`nemochonk` in GGUF: Mistral 5 Nano, NemoChonk-Nano-95B-A7B, co-trained by Mistral
//! AI and NVIDIA). A hybrid MoE over three hyper-connection streams:
//!
//! - **Streams**: the residual is `hyper_connection.count` (3) copies of the hidden state. Every
//!   sub-layer reads one weighted sum of them (`hc_*_read`, then its RMS norm) and writes its
//!   output back as `streams = mix · streams + write ⊗ out` (`hc_*_mix`, `hc_*_write`); the
//!   weights are static (learned vectors and a 3 × 3 matrix, not computed per token). The final
//!   norm reads `hc_head_read`'s sum.
//! - **Gated DeltaProduct layers** (most layers, no KV heads): q, k (`r` = 3 Householder keys
//!   per token), v (`r` values of 64 dims per head) through a causal conv of width 4 and SiLU,
//!   L2-normed q and k, a per-head decay (`softplus(alpha + dt_bias) · A`) and `r` betas. Each
//!   token is `r` delta-rule updates of a 128 × 128 state per head: the decay on the first, the
//!   query read on the last (llama.cpp runs them as `r` steps of the gated DeltaNet op, values
//!   padded to the state's 128 dims; so does this module). The output is gated by
//!   `silu(attn_gate · x)`, RMS-normed per head and projected out.
//! - **Attention layers** (every few layers): multi-query attention, 16 heads of 256 over one KV
//!   head, no positional encoding. A DSA lightning indexer (4 heads of 128, LayerNorm'd queries
//!   and keys) picks each token's `indexer.top_k` (2048) positions once the cache is longer than
//!   that; shorter caches attend densely, which is what the selection would pick.
//! - **FFN**: a few dense squared-ReLU MLPs at both ends; elsewhere a latent MoE (512 experts,
//!   10 used, sigmoid router with a selection bias, renormalized and scaled weights) whose
//!   experts run at the latent width (768) between `ffn_latent_down` and `ffn_latent_up`, an
//!   RMS norm of the experts' sum, and a squared-ReLU shared expert. The router and the latent
//!   projection read their own stream sum (`hc_moe_read`, `ffn_pre_exp_norm`), taken before the
//!   layer's attention; the shared expert reads the FFN's. Every squared ReLU is soft-clamped
//!   first: `relu(16 · tanh(x / 16))²`.
//!
//! The graph follows llama.cpp's `src/models/nemochonk.cpp` and `llm_graph_context`'s
//! `build_ffn` / `build_moe_ffn` / `build_top_k_mask` (MIT; NemoChonk support by Xuan-Son
//! Nguyen, ggml-org/llama.cpp#35028), op for op; weight matmuls go through
//! [`crate::model::core::Linear`]. The recurrent layers keep their conv history and states in
//! the core's recurrent slots ([`Recurrent::Kda`]'s `[128, 128, heads]` states), the attention
//! layers use the paged KV pool and an indexer key cache.
//!
//! Past the indexer's budget the paged path runs the sparse attention itself ([`sparse`]:
//! each query over the positions its indexer picks, read in place); the gather path (the CPU
//! oracle, `--attention gather`) masks a dense attention with the same selection, whose scores
//! grow with tokens times context, so its long contexts take smaller prompt steps
//! ([`prompt_step_cap`]).
//!
//! Pipeline stages hand each other the streams ([`Arch::residual_streams`]). The routed
//! experts take the expert cache with a stand-in gate ([`Arch::routed_gate`]).
//!
//! `--spec mtp` drafts with the MTP head (block `n_layer`) of a GGUF of its own ([`mtp`]). Its
//! verify steps leave the DeltaProduct layers' conv history and states as they were and store
//! each token's conv inputs, decay and betas; the commit replays the kept tokens from them
//! ([`Model::nemochonk_replay`], llama.cpp#35206's rollback), so the recurrent state after a
//! commit is the one plain decoding of the kept tokens leaves. Greedy text is not byte-identical
//! to plain decoding: a verify step sums its rows in another order than a one-token step, so
//! near-tied tokens can differ (#49, as Legion's other spec modes).
//!
//! `--tp 2` runs every layer on both GPUs of a pair, each with half of the heads and half of
//! every routed expert's rows ([`tp`]), one exchange a layer in small steps.
//!
//! `--spec dflash` reads TensorFold's DFlash 2 drafter (safetensors as shipped): its target
//! layers' taps are the next layer's normed read of the streams ([`Arch::capture_runs_in`]).
//!
//! Not yet: the vision tower, contexts past [`MAX_CTX`].

pub mod act;
pub mod check;
mod hc;
pub use hc::set_on as set_hc;
mod mtp;
mod ops;
pub use ops::set_on as set_ops;
pub use ops::set_router;
mod sparse;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod tiny;
mod tp;

use std::ops::Range;

use crate::ggml::{Context, Graph, Tensor, types};
use crate::gguf::GgufFile;
use crate::model::core::arch::same_as;
use crate::model::core::mtp::MtpGraph;
use crate::model::core::state::KvPool;
use crate::model::core::{
    Arch, ArchRef, AttnInputs, Group, GroupShape, Hparams, InputSink, Inputs, KV_BLOCK, Model,
    ModelError, Pass, Recurrent, Replay, SpecPool, StatePool, cols, concat_cols,
};
use crate::model::core::{fused, gdn};
use crate::model::qwen4::qsa_attn;
use crate::tp::{Check, Delta, Describe, Id, Layer, Role};

/// The GGUF architecture (llama.cpp's).
pub const ARCH: &str = "nemochonk";

/// The longest context served (the GGUF says 1M).
pub const MAX_CTX: u64 = 262_144;

/// Bytes a prompt step's dense attention scores (`[context, tokens, heads]`, F32) may take,
/// for [`prompt_step_cap`].
const STEP_SCORE_BYTES: usize = 4 << 30;

/// The most tokens a prompt step of a `ctx`-token context takes by default on the gather path,
/// where it is less than the serve default: a step's dense scores (`ctx × tokens × heads` F32)
/// within [`STEP_SCORE_BYTES`], a power of two of at least 256 tokens. `None` for another
/// architecture, a context within the indexer's budget, or a load whose steps page (`paged`:
/// the sparse attention's scores go in chunks, [`sparse::chunk_tokens`]).
pub fn prompt_step_cap(hp: &Hparams, ctx: usize, paged: bool) -> Option<usize> {
    let p = params(hp)?;
    if paged || ctx <= p.indexer.top_k {
        return None;
    }
    let per_token = ctx * hp.n_head as usize * 4;
    let fit = (STEP_SCORE_BYTES / per_token.max(1)).max(1);
    let pow2 = 1usize << (usize::BITS - 1 - fit.leading_zeros());
    Some(pow2.max(256))
}

/// Whether a load's steps past the indexer's budget page (the sparse kernels, whose scores go
/// in chunks) or gather, decided from its settings as `Model::paged_default` and
/// `NemoChonkParams::sparse_pages` decide per step: `--attention paged`, or in `auto` a CUDA
/// build whose KV pool sits on a GPU (`gpu_pool`, not `--device cpu`), of `types` both kernels
/// read, and attention heads they take. The `paged` argument of [`prompt_step_cap`].
pub fn steps_page(
    hp: &Hparams,
    attention: crate::model::core::Attention,
    gpu_pool: bool,
    types: crate::model::core::KvTypes,
    quant_prefill: bool,
) -> bool {
    use crate::model::core::{Attention, paged};
    let Some(p) = params(hp) else {
        return false;
    };
    match attention {
        Attention::Gather => false,
        Attention::Paged => true,
        Attention::Auto => {
            cfg!(feature = "cuda")
                && gpu_pool
                // F16 without asking the device (no CUDA call before the backend is made).
                && (types.is_f16() || paged::reads_types(types, quant_prefill))
                && (0..hp.n_layer).filter(|&il| hp.is_attention(il)).all(|il| {
                    let (d, n_kv) = hp.kv_dims(il);
                    paged::supported(d, hp.n_head, n_kv)
                })
                && qsa_attn::supported(hp.head_dim, hp.n_head, hp.n_head_kv)
                && qsa_attn::reads_types(types)
                && p.indexer.top_k <= qsa_attn::CUDA_MAX_TOP
        }
    }
}

/// What one main-pass layer's mixer is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    /// Gated DeltaProduct (recurrent).
    Gdp,
    /// Multi-query attention with the lightning indexer.
    Attention,
}

/// What follows a layer's mixer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ffn {
    /// Nothing (the mixer alone).
    None,
    /// A dense squared-ReLU MLP of this width.
    Dense(i64),
    /// The latent MoE with experts of this width, plus the shared expert.
    Moe(i64),
}

/// The Gated DeltaProduct layers' shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gdp {
    /// Heads (`ssm.group_count`).
    pub heads: i64,
    /// Key (and query, and state) dims per head (`ssm.state_size`).
    pub d_key: i64,
    /// Value dims per head (`ssm.inner_size / heads`).
    pub d_value: i64,
    /// Householder updates per token (llama.cpp's `ssm_householder_count`, 3).
    pub rank: i64,
    /// Conv kernel width.
    pub d_conv: i64,
    /// Lower clamp of the log decay (`ssm.decay_min`; 0: none).
    pub decay_min: f32,
}

impl Gdp {
    /// Channels of the conv: q, the `rank` keys and the `rank` values of every head.
    pub fn conv_channels(&self) -> i64 {
        self.heads * (self.d_key + self.rank * (self.d_key + self.d_value))
    }

    /// Per token, what a verify step stores for the commit ([`Arch::kda_replay_widths`]): the
    /// conv inputs as their q, keys and values parts, the decay per head and the betas.
    pub fn replay_widths(&self) -> [i64; 5] {
        let (h, r) = (self.heads, self.rank);
        [
            h * self.d_key,
            h * r * self.d_key,
            h * r * self.d_value,
            h,
            h * r,
        ]
    }
}

/// The DSA lightning indexer's shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Indexer {
    pub n_head: i64,
    pub head_dim: i64,
    /// Positions each token attends to once its cache is longer.
    pub top_k: usize,
}

/// The NemoChonk specifics of [`Hparams`] (its [`Hparams::arch`]).
#[derive(Debug, Clone, PartialEq)]
pub struct NemoChonkParams {
    /// Per main-pass layer.
    pub mixers: Vec<Mixer>,
    /// Per layer, the MTP head's (block `n_layer`) included.
    pub ffn: Vec<Ffn>,
    /// Hyper-connection streams.
    pub n_stream: i64,
    pub gdp: Gdp,
    pub indexer: Indexer,
    /// Width the routed experts run at (`moe_latent_size`).
    pub latent: i64,
    /// Renormalize the selected experts' weights to sum 1.
    pub weights_norm: bool,
    /// Multiplier of the routed experts' weights.
    pub weights_scale: f32,
    /// The router's selection bias is added to the logits, not to the sigmoid scores
    /// (`router_bias_space` `logit`).
    pub bias_on_logits: bool,
    /// The squared ReLUs' soft clamp (`relu(c · tanh(x / c))²`; llama.cpp's `relu_clamp`).
    pub relu_clamp: f32,
    /// Epsilon of the indexer's layer norms (`attention.layer_norm_epsilon`).
    pub norm_eps: f32,
    /// MTP layers after the main pass's.
    pub nextn: usize,
}

/// Reads a per-layer key that is either one number for every layer or an array.
fn per_layer(g: &GgufFile, key: &str, n: usize) -> Result<Vec<u64>, ModelError> {
    let v = g.get(key).ok_or_else(|| ModelError::Metadata(key.into()))?;
    match v.as_array() {
        Some(a) => {
            let out: Option<Vec<u64>> = a.iter().map(|x| x.as_u64()).collect();
            let out = out.ok_or_else(|| ModelError::Metadata(key.into()))?;
            if out.len() < n {
                return Err(ModelError::Metadata(key.into()));
            }
            Ok(out)
        }
        None => {
            let x = v.as_u64().ok_or_else(|| ModelError::Metadata(key.into()))?;
            Ok(vec![x; n])
        }
    }
}

/// [`Hparams`] of a `nemochonk` GGUF, with llama.cpp's checks
/// (`llama_model_nemochonk::load_arch_hparams`).
pub(crate) fn parse(g: &GgufFile) -> Result<Hparams, ModelError> {
    let key = |k: &str| format!("{ARCH}.{k}");
    let u = |k: &str| -> Result<u64, ModelError> {
        g.get_u64(&key(k))
            .ok_or_else(|| ModelError::Metadata(key(k)))
    };
    let f = |k: &str| -> Option<f32> { g.get(&key(k)).and_then(|v| v.as_f64()).map(|v| v as f32) };
    let bad =
        |what: &str| ModelError::Layout(format!("unsupported NemoChonk configuration: {what}"));
    let n_all = u("block_count")? as usize;
    let nextn = g.get_u64(&key("nextn_predict_layers")).unwrap_or(0) as usize;
    if nextn > 1 || nextn >= n_all {
        return Err(bad("layer count"));
    }
    let n_layer = n_all - nextn;
    let head_kv = per_layer(g, &key("attention.head_count_kv"), n_all)?;
    let n_ff = per_layer(g, &key("feed_forward_length"), n_all)?;
    let n_ff_exp = per_layer(g, &key("expert_feed_forward_length"), n_all)?;
    let n_head = u("attention.head_count")? as i64;
    let head_dim = u("attention.key_length")? as i64;
    if g.get_u64(&key("attention.value_length"))
        .is_some_and(|v| v as i64 != head_dim)
    {
        return Err(bad("value length"));
    }
    let mixers: Vec<Mixer> = (0..n_layer)
        .map(|il| match head_kv[il] {
            0 => Ok(Mixer::Gdp),
            1 => Ok(Mixer::Attention),
            _ => Err(bad("attention layers with more than one KV head")),
        })
        .collect::<Result<_, _>>()?;
    let ffn: Vec<Ffn> = (0..n_all)
        .map(|il| match (n_ff[il], n_ff_exp[il]) {
            (0, 0) => Ffn::None,
            (d, 0) => Ffn::Dense(d as i64),
            (0, e) => Ffn::Moe(e as i64),
            _ => Ffn::Dense(-1),
        })
        .collect();
    if ffn.contains(&Ffn::Dense(-1)) {
        return Err(bad("a layer with both a dense and a MoE FFN"));
    }
    // The MTP head is an attention and MoE layer.
    for il in n_layer..n_all {
        if head_kv[il] == 0 || !matches!(ffn[il], Ffn::Moe(_)) {
            return Err(bad("the MTP layer is not attention + MoE"));
        }
    }
    let gdp = Gdp {
        heads: u("ssm.group_count")? as i64,
        d_key: u("ssm.state_size")? as i64,
        d_value: 0,
        rank: 3,
        d_conv: u("ssm.conv_kernel")? as i64,
        decay_min: f("ssm.decay_min").unwrap_or(0.0),
    };
    let d_inner = u("ssm.inner_size")? as i64;
    let dt_rank = u("ssm.time_step_rank")? as i64;
    let gdp = Gdp {
        d_value: d_inner / gdp.heads.max(1),
        ..gdp
    };
    if gdp.d_key != 128
        || dt_rank != gdp.heads
        || gdp.heads == 0
        || gdp.heads > 256
        || d_inner != 64 * gdp.heads
        || gdp.d_conv != 4
    {
        return Err(bad("DeltaProduct layer shape"));
    }
    let n_stream = u("hyper_connection.count")? as i64;
    if n_stream != 3 {
        return Err(bad("hyper-connection streams"));
    }
    // 2: sigmoid (llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID).
    if u("expert_gating_func")? != 2 || u("expert_shared_count")? != 1 {
        return Err(bad("router"));
    }
    let bias_on_logits = match g
        .get(&key("router_bias_space"))
        .as_ref()
        .and_then(|v| v.as_str().map(str::to_owned))
    {
        Some(s) if s == "logit" => true,
        Some(s) if s == "score" => false,
        _ => return Err(ModelError::Metadata(key("router_bias_space"))),
    };
    let indexer = Indexer {
        n_head: u("attention.indexer.head_count")? as i64,
        head_dim: u("attention.indexer.key_length")? as i64,
        top_k: u("attention.indexer.top_k")? as usize,
    };
    if indexer.top_k == 0 || indexer.n_head == 0 || indexer.head_dim == 0 {
        return Err(bad("indexer"));
    }
    let n_vocab = g
        .tensor("token_embd.weight")
        .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?
        .shape
        .get(1)
        .map(|&n| n as i64)
        .ok_or_else(|| bad("token_embd.weight shape"))?;
    let rms_eps = f("attention.layer_norm_rms_epsilon")
        .ok_or_else(|| ModelError::Metadata(key("attention.layer_norm_rms_epsilon")))?;
    let norm_eps = f("attention.layer_norm_epsilon")
        .ok_or_else(|| ModelError::Metadata(key("attention.layer_norm_epsilon")))?;
    let n_expert = u("expert_count")? as i64;
    let n_expert_used = u("expert_used_count")? as i64;
    if n_expert_used == 0 || n_expert_used > n_expert {
        return Err(bad("expert counts"));
    }
    // The recurrent slots ([`crate::model::core::StatePool`]) size their conv history as
    // `ssm_d_inner + 2 · ssm_n_group · ssm_d_state` channels and, for KDA-kind layers, their
    // states as `[d, d, ssm_dt_rank]` with `d = ssm_d_inner / ssm_dt_rank`: the DeltaProduct's
    // 128-dim states per head (the values padded to the keys' size, as the op runs them), and
    // conv channels spelled through `ssm_n_group` (the shape's own numbers are in [`Gdp`]).
    let state_inner = gdp.d_key * gdp.heads;
    let rest = gdp.conv_channels() - state_inner;
    // In units of the keys' 128 dims, or of a power of two below for a rank's heads (`--tp`)
    // that do not make whole ones.
    let unit = std::iter::successors(Some(gdp.d_key), |u| (u % 2 == 0).then_some(u / 2))
        .find(|u| rest % (2 * u) == 0)
        .ok_or_else(|| bad("conv channels"))?;
    let native = u("context_length")?;
    static CAPPED: std::sync::Once = std::sync::Once::new();
    if native > MAX_CTX {
        CAPPED.call_once(|| tracing::info!(native, cap = MAX_CTX, "NemoChonk: context capped"));
    }
    Ok(Hparams {
        n_layer,
        n_embd: u("embedding_length")? as i64,
        n_head,
        n_head_kv: 1,
        head_dim,
        // No RoPE: the attention layers are position-free.
        n_rot: 0,
        rope_sections: [0; 4],
        rope_freq_base: f("rope.freq_base").unwrap_or(10_000.0),
        n_ctx_train: native.min(MAX_CTX) as i32,
        rms_eps,
        moe: true,
        n_expert,
        n_expert_used,
        // Unused: `mixers` says which layers are which.
        full_attention_interval: 1,
        ssm_d_conv: gdp.d_conv,
        ssm_d_state: unit,
        ssm_n_group: rest / (2 * unit),
        ssm_dt_rank: gdp.heads,
        ssm_d_inner: state_inner,
        n_vocab,
        arch: ArchRef::new(NemoChonkParams {
            mixers,
            ffn,
            n_stream,
            gdp,
            indexer,
            latent: u("moe_latent_size")? as i64,
            weights_norm: g
                .get(&key("expert_weights_norm"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            weights_scale: f("expert_weights_scale").unwrap_or(0.0),
            bias_on_logits,
            relu_clamp: 16.0,
            norm_eps,
            nextn,
        }),
    })
}

/// The NemoChonk hyperparameters of `hp`, if it is a NemoChonk model.
pub fn params(hp: &Hparams) -> Option<&NemoChonkParams> {
    hp.arch.as_any().downcast_ref::<NemoChonkParams>()
}

impl NemoChonkParams {
    /// Whether some group of `pass` selects: one that gathers its keys over a span longer than
    /// the indexer picks from (the selection then masks the attention), or a paged one that
    /// lists positions for the indexer ([`sparse::listed`]).
    fn sparse_step(&self, pass: &Pass<'_>) -> bool {
        pass.attn.iter().zip(pass.shape).any(|(a, sh)| match a {
            AttnInputs::Gather { .. } => sh.n_kv > self.indexer.top_k,
            AttnInputs::Paged { .. } => sh.n_pool > 0,
        })
    }

    /// Whether steps past the indexer's budget page ([`sparse`]): the sparse-attention kernels
    /// take the shape (one KV head of up to 16 query heads), the cache's types and the
    /// selection's size; a host pool (the CPU) runs the ops' CPU code, which takes any.
    fn sparse_pages(&self, m: &Model, kv: &KvPool) -> bool {
        let hp = &m.hp;
        kv.is_host()
            || (qsa_attn::supported(hp.head_dim, hp.n_head, hp.n_head_kv)
                && qsa_attn::reads_types(kv.types())
                && self.indexer.top_k <= qsa_attn::CUDA_MAX_TOP)
    }
}

impl NemoChonkParams {
    fn describe_routed(&self, hp: &Hparams, l: &mut Layer<'_, '_>, x: Id) -> Check<Option<Id>> {
        let Ffn::Moe(rows) = self.ffn[l.slot as usize] else {
            return Ok(None);
        };
        let mut weights = vec![
            "ffn_pre_exp_norm.weight",
            "ffn_gate_inp.weight",
            "exp_probs_b.bias",
            "ffn_latent_down.weight",
        ];
        if l.d.space == 0 {
            weights.push("hc_moe_read.weight");
        }
        let latent = self.latent as u64;
        let h = l.rows(&[x], &weights, latent, Role::Ffn)?;
        l.expert_rows(h, latent, rows as u64, hp.n_expert as u64)
            .map(Some)
    }
}

// Dense and shared weights stay whole for the pair's token split.
fn describe_ffn(l: &mut Layer<'_, '_>, e: u64, h: Id, routed: Option<Id>) -> Check<Id> {
    if let Some(sum) = routed {
        let sum = l.norm(sum, "ffn_routed_norm.weight")?;
        let weights = [
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
            "ffn_latent_up.weight",
        ];
        l.rows(&[h, sum], &weights, e, Role::Ffn)
    } else {
        l.rows(&[h], &["ffn_up.weight", "ffn_down.weight"], e, Role::Ffn)
    }
}

impl Arch for NemoChonkParams {
    fn describe(&self, hp: &Hparams, d: &mut Describe<'_>) -> Check<()> {
        let e = hp.n_embd as u64;
        let streams = e * self.n_stream as u64;
        let mut x = Layer::new(d, 0, 0, ARCH).input(streams)?;
        for (il, &mixer) in self.mixers.iter().enumerate() {
            let mut l = Layer::new(d, 0, il as u32, ARCH);
            let h = l.rows(
                &[x],
                &["hc_attn_read.weight", "attn_norm.weight"],
                e,
                Role::Norm,
            )?;
            let routed = self.describe_routed(hp, &mut l, x)?;
            let mixed = match mixer {
                Mixer::Gdp => {
                    let g = self.gdp;
                    let delta = Delta {
                        keys: g.heads as u64,
                        values: g.heads as u64,
                        key_width: g.d_key as u64,
                        value_width: g.d_value as u64,
                        conv: g.d_conv as u64,
                    };
                    l.delta_product(h, e, delta, g.rank as u64)?
                }
                Mixer::Attention => {
                    let index = [
                        "indexer.attn_k.weight",
                        "indexer.attn_q_b.weight",
                        "indexer.proj.weight",
                        "indexer.k_norm.weight",
                        "indexer.k_norm.bias",
                        "indexer.q_norm.weight",
                        "indexer.q_norm.bias",
                    ];
                    l.multi_query(h, e, hp.n_head as u64, hp.head_dim as u64, &index)?
                }
            };
            let mixed = l.steer(mixed)?;
            let update = ["hc_attn_mix.weight", "hc_attn_write.weight"];
            x = l.rows(&[x, mixed], &update, streams, Role::Add)?;
            if self.ffn[il] != Ffn::None {
                let h = l.rows(
                    &[x],
                    &["hc_ffn_read.weight", "ffn_norm.weight"],
                    e,
                    Role::Norm,
                )?;
                let out = describe_ffn(&mut l, e, h, routed)?;
                let out = l.steer(out)?;
                let update = ["hc_ffn_mix.weight", "hc_ffn_write.weight"];
                x = l.rows(&[x, out], &update, streams, Role::Add)?;
            }
        }
        Ok(())
    }

    fn describe_mtp(&self, hp: &Hparams, d: &mut Describe<'_>, file: u32) -> Check<()> {
        mtp::check_head(hp, d.file).map_err(|e| e.to_string())?;
        let head = parse(d.file).map_err(|e| e.to_string())?;
        if params(&head) != Some(self) || head.n_head != hp.n_head || head.head_dim != hp.head_dim {
            return Err("NemoChonk MTP head needs the target's layer shapes".into());
        }
        let e = hp.n_embd as u64;
        let mut l = Layer::new(d, file, hp.n_layer as u32, ARCH);
        let x = l.input(e)?;
        let input = [
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
            "nextn.eh_proj.weight",
        ];
        let x = l.rows(&[x], &input, e, Role::Head)?;
        let h = l.norm(x, "attn_norm.weight")?;
        let mixed = l.multi_query(h, e, hp.n_head as u64, hp.head_dim as u64, &[])?;
        let residual = l.add(x, mixed)?;
        let routed = self.describe_routed(hp, &mut l, x)?;
        let h = l.norm(residual, "ffn_norm.weight")?;
        let out = describe_ffn(&mut l, e, h, routed)?;
        let out = l.add(residual, out)?;
        l.norm(out, "nextn.shared_head_norm.weight")?;
        // Both files carry the counts for all layers, including the head.
        let mut counts = d.graph.dims.clone();
        for c in &mut counts {
            c.file = file;
        }
        d.graph.dims.extend(counts);
        Ok(())
    }

    // ssm_d_state is a storage unit for conv history and can change with the split.
    fn recurrent_key_width(&self, _hp: &Hparams) -> i64 {
        self.gdp.d_key
    }

    fn name(&self) -> &'static str {
        ARCH
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn same(&self, other: &dyn Arch) -> bool {
        same_as(self, other)
    }

    fn control_vectors(&self, _hp: &Hparams) -> bool {
        true
    }

    fn is_recurrent(&self, _hp: &Hparams, il: usize) -> bool {
        self.mixers.get(il) == Some(&Mixer::Gdp)
    }

    fn is_attention(&self, _hp: &Hparams, il: usize) -> bool {
        self.mixers.get(il).is_none_or(|&m| m == Mixer::Attention)
    }

    fn recurrent(&self) -> Recurrent {
        // `[128, 128, heads]` states run by this module's own ops.
        Recurrent::Kda
    }

    fn kda_replay_widths(&self, _hp: &Hparams) -> [i64; 5] {
        self.gdp.replay_widths()
    }

    fn spec_replay<'a>(
        &self,
        m: &'a Model,
        ctx: &'a Context,
        il: usize,
        r: Replay<'a>,
    ) -> Result<Vec<Tensor<'a>>, ModelError> {
        m.nemochonk_replay(ctx, il, r)
    }

    /// The conv and `rank` delta-rule steps of each kept token: ~40 tensors a layer and run.
    fn spec_replay_tensors(&self) -> usize {
        64
    }

    fn default_spec_k(&self) -> Option<usize> {
        // 2 V100s, 1 user (#1414): a fixed 2 decoded 90 tok/s, a fixed 3 72.
        Some(2)
    }

    fn mtp(&self) -> bool {
        true
    }

    fn mtp_head(&self, hp: &Hparams, gguf: &GgufFile) -> Result<ArchRef, ModelError> {
        mtp::check_head(hp, gguf)?;
        Ok(ArchRef::new(self.clone()))
    }

    /// unsloth's head file carries Q8_0 copies of the embeddings and the output head (1.6 GiB).
    fn mtp_head_skips(&self) -> &'static [&'static str] {
        &["token_embd.weight", "output.weight"]
    }

    fn build_mtp<'a>(
        &self,
        m: &'a Model,
        ctx: &'a Context,
        kv: &'a KvPool,
        rec: &'a StatePool,
        shape: &'a [GroupShape],
    ) -> Result<(Graph<'a>, MtpGraph<'a>), ModelError> {
        m.build_mtp_nemochonk(ctx, kv, rec, shape)
    }

    fn index_dim(&self) -> i64 {
        self.indexer.head_dim
    }

    fn indexed(&self, il: usize) -> bool {
        self.mixers.get(il) == Some(&Mixer::Attention)
    }

    /// Paged attention wherever the model's steps page: dense while a group's sequences see
    /// at most the indexer's budget of positions (exactly the selection's attention), the
    /// sparse kernels past it ([`Self::sparse_paged`]). Where those do not take the load, a
    /// step past the budget gathers its keys and masks them with the indexer's selection
    /// ([`Self::sparse_mask`]).
    fn paged_for(&self, m: &Model, kv: &KvPool, groups: &[Group<'_>]) -> bool {
        m.paged_default(kv)
            && (self.sparse_pages(m, kv)
                || groups.iter().all(|g| {
                    g.seqs
                        .iter()
                        .all(|s| s.n_past + s.tokens.len() <= self.indexer.top_k)
                }))
    }

    fn group_inputs_len(&self) -> usize {
        sparse::INPUTS
    }

    fn group_inputs<'a>(&self, ctx: &'a Context, g: &GroupShape, i: usize) -> Vec<Tensor<'a>> {
        sparse::Tables::new(ctx, g, i).list().to_vec()
    }

    /// The positions a group past the indexer's budget lists (one a pool), none within it.
    fn group_pools(&self, g: &Group<'_>) -> (usize, usize) {
        (sparse::listed(g, self.indexer.top_k), 0)
    }

    /// The position passes of the sparse prompt kernel ([`qsa_attn::attention_within`]'s
    /// span, as qwen4exp's).
    fn group_depth(&self, g: &Group<'_>) -> usize {
        if sparse::listed(g, self.indexer.top_k) == 0 {
            return 0;
        }
        crate::model::qwen4::pass_depth(g, qsa_attn::pass_positions())
    }

    fn fill_inputs(
        &self,
        _m: &Model,
        inputs: &Inputs<'_>,
        groups: &[Group<'_>],
        shape: &[GroupShape],
        _rec: &StatePool,
        kv: &KvPool,
        _spec: Option<&SpecPool>,
        sink: &mut dyn InputSink,
    ) {
        for ((g, sh), t) in groups.iter().zip(shape).zip(&inputs.group) {
            sparse::Tables::from_slice(t).fill(g, sh, kv, sink);
        }
    }

    fn sparse_keys(&self) -> Option<(usize, usize)> {
        Some((self.indexer.top_k, 1))
    }

    fn step_context_bytes(&self, _hp: &Hparams, ctx: usize, tokens: usize) -> usize {
        sparse::step_bytes(ctx, tokens, self.indexer.top_k)
    }

    fn layers<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        x: Tensor<'a>,
        capture: &[usize],
        layers: Range<usize>,
    ) -> Result<(Tensor<'a>, Vec<(usize, Tensor<'a>)>), ModelError> {
        // No RoPE reads the positions; keep them in the graph so the input gets memory.
        pass.graph.borrow_mut().expand(pass.pos);
        m.nemochonk_layers(pass, x, capture, layers)
    }

    /// A pipeline stage hands the next one the hyper-connection streams, `n_stream` copies
    /// of the hidden state per token.
    fn residual_streams(&self) -> i64 {
        self.n_stream
    }

    /// The MTP head reads and returns one row per token (the normed output), not the streams.
    fn mtp_streams(&self) -> i64 {
        1
    }

    /// The routed experts are up and down only (squared ReLU at the latent width).
    fn routed_gate(&self) -> bool {
        false
    }

    fn capture_normed(&self) -> bool {
        true
    }

    /// A capture of a layer before the last is what the next layer's attention reads: its
    /// normed read of the streams (a DFlash 2 drafter's `block_readout` taps), so it runs
    /// in the next layer.
    fn capture_runs_in(&self, il: usize, n_layer: usize) -> usize {
        if il + 1 < n_layer { il + 1 } else { il }
    }

    fn sparse_mask<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
        iq: Tensor<'a>,
        mask: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        m.nemochonk_mask(pass, il, gi, iq, mask)
    }

    fn sparse_paged<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
        iq: Tensor<'a>,
        qkv: [Tensor<'a>; 3],
        table: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        m.nemochonk_sparse(pass, il, gi, iq, qkv, table)
    }
}

impl Model {
    fn nemochonk(&self) -> &NemoChonkParams {
        params(&self.hp).expect("a NemoChonk model")
    }

    /// The main pass's `layers` over the embeddings `x`: the hyper-connection streams through
    /// every layer, then the head's read of them (before the final norm, which the core
    /// applies). A capture of the last layer is that read (normed by the core,
    /// [`Arch::capture_normed`]); a capture of another layer is the next layer's normed read
    /// of the streams (`attn_norm`, [`Arch::capture_runs_in`]). A pipeline stage after the first starts from the streams
    /// the one before handed over (`x`, `[n_stream · n_embd, n]`), and one before the last
    /// hands its streams on in that layout.
    #[allow(clippy::type_complexity)]
    fn nemochonk_layers<'a>(
        &'a self,
        pass: &Pass<'a>,
        x: Tensor<'a>,
        capture: &[usize],
        layers: Range<usize>,
    ) -> Result<(Tensor<'a>, Vec<(usize, Tensor<'a>)>), ModelError> {
        let ctx = pass.ctx;
        let hp = &self.hp;
        let p = self.nemochonk();
        let (e, n, hc) = (hp.n_embd, pass.n, p.n_stream);
        // [hc, e · n]: the streams of an element side by side (each token's `hc · e` values
        // in one column of the stage hand-over).
        let mut streams = if layers.start == 0 {
            ctx.repeat_4d(ctx.reshape_2d(x, 1, e * n), [hc, e * n, 1, 1])
        } else {
            ctx.reshape_2d(x, hc, e * n)
        };
        let read = |streams: Tensor<'a>, w: Tensor<'a>| -> Tensor<'a> {
            ctx.reshape_2d(ctx.mul_mat(w, streams), e, n)
        };
        let normed =
            |sum: Tensor<'a>, norm: Tensor<'a>| ctx.mul(ctx.rms_norm(sum, hp.rms_eps), norm);
        let write = |streams: Tensor<'a>, mix: Tensor<'a>, w: Tensor<'a>, out: Tensor<'a>| {
            let w = ctx.reshape_2d(w, 1, hc);
            let out = ctx.reshape_2d(out, 1, e * n);
            ctx.add(ctx.mul_mat(mix, streams), ctx.mul_mat(w, out))
        };
        // Small CUDA steps (`--no-nc-hc`: ggml's nodes): each stream update and the reads after
        // it in one op ([`hc`]); the reads of a layer's first sub-layer come from the previous
        // layer's last update (`pre`), except in a stage's first layer.
        let fuse = hc::takes(e, n);
        let first_reads = |il: usize| -> Result<Vec<hc::Read<'a>>, ModelError> {
            let w = |name: &str| self.lw(il, name);
            let mut reads = vec![hc::Read {
                w: w("hc_attn_read.weight")?,
                norm: Some(w("attn_norm.weight")?),
            }];
            if matches!(p.ffn[il], Ffn::Moe(_)) {
                reads.push(hc::Read {
                    w: w("hc_moe_read.weight")?,
                    norm: Some(w("ffn_pre_exp_norm.weight")?),
                });
            }
            Ok(reads)
        };
        let mut pre: Option<Vec<Tensor<'a>>> = None;
        let mut hidden = Vec::new();
        for il in layers.clone() {
            let w = |name: &str| self.lw(il, name);
            let moe = matches!(p.ffn[il], Ffn::Moe(_));
            let (cur, routed) = match pre.take() {
                Some(reads) => (reads[0], reads.get(1).copied()),
                None => {
                    let cur = normed(
                        read(streams, w("hc_attn_read.weight")?),
                        w("attn_norm.weight")?,
                    );
                    // The router's input, from the streams before this layer's attention.
                    let routed = if moe {
                        Some(normed(
                            read(streams, w("hc_moe_read.weight")?),
                            w("ffn_pre_exp_norm.weight")?,
                        ))
                    } else {
                        None
                    };
                    (cur, routed)
                }
            };
            pass.tap.tap("attn_norm", il, cur);
            pass.graph.borrow_mut().expand(cur);
            // A capture of the layer before is this layer's normed read of the streams
            // ([`Arch::capture_runs_in`]).
            if il > 0 && capture.contains(&(il - 1)) {
                hidden.push((il - 1, cur));
            }
            // Under `--tp`: this rank's part of the routed experts, before the mixer, so that
            // one exchange sums it with the mixer's ([`tp`]).
            let experts = match routed {
                Some(h) if self.tp_on() => Some(self.nemochonk_routed(pass, il, h, n)?),
                _ => None,
            };
            if let Some(x) = experts {
                pass.graph.borrow_mut().expand(x);
            }
            let out = match p.mixers[il] {
                Mixer::Gdp => self.nemochonk_gdp(pass, il, cur)?,
                Mixer::Attention => self.nemochonk_attention(pass, il, cur, true)?,
            };
            let (out, experts) = match experts {
                Some(x) => {
                    let (out, x) = self.nemochonk_sum_pair(ctx, out, x);
                    (out, Some(x))
                }
                None => (self.tp_sum(ctx, out), None),
            };
            let out = pass.sublayer_out(self, il, "attn", out);
            // The last update of this layer reads the next layer's inputs.
            let next_reads = if fuse && il + 1 < layers.end {
                first_reads(il + 1)?
            } else {
                Vec::new()
            };
            let mut last = (w("hc_attn_mix.weight")?, w("hc_attn_write.weight")?, out);
            if p.ffn[il] != Ffn::None {
                let cur = if fuse {
                    let (s, reads) = hc::update(
                        ctx,
                        streams,
                        last.0,
                        last.1,
                        last.2,
                        &[hc::Read {
                            w: w("hc_ffn_read.weight")?,
                            norm: Some(w("ffn_norm.weight")?),
                        }],
                        hp.rms_eps,
                        true,
                    );
                    streams = s;
                    reads[0]
                } else {
                    streams = write(streams, last.0, last.1, last.2);
                    normed(
                        read(streams, w("hc_ffn_read.weight")?),
                        w("ffn_norm.weight")?,
                    )
                };
                let out = match (experts, routed) {
                    (Some(sum), _) => self.nemochonk_moe_out(pass, il, cur, sum, n)?,
                    (None, Some(routed)) => {
                        let sum = self.nemochonk_routed(pass, il, routed, n)?;
                        self.nemochonk_moe_out(pass, il, cur, sum, n)?
                    }
                    (None, None) => self.nemochonk_by_tokens(ctx, n, &[cur], |x| {
                        self.nemochonk_relu_sqr(ctx, il, "ffn_up", "ffn_down", x[0])
                    })?,
                };
                let out = pass.sublayer_out(self, il, "ffn", out);
                last = (w("hc_ffn_mix.weight")?, w("hc_ffn_write.weight")?, out);
            }
            if fuse {
                let (s, reads) = hc::update(
                    ctx,
                    streams,
                    last.0,
                    last.1,
                    last.2,
                    &next_reads,
                    hp.rms_eps,
                    true,
                );
                streams = s;
                if !reads.is_empty() {
                    pre = Some(reads);
                }
            } else {
                streams = write(streams, last.0, last.1, last.2);
            }
            pass.tap.tap("l_out", il, streams);
            // Recorded passes: the mean of the streams too ([`Model::prompt_writes`]).
            if pass.tap.last.is_some() {
                let mean = ctx.scale(ctx.sum_rows(streams), 1.0 / hc as f32);
                pass.tap.sublayer("resid", il, ctx.reshape_2d(mean, e, n));
            }
        }
        if layers.end < hp.n_layer {
            let streams = if streams.is_contiguous() {
                streams
            } else {
                ctx.cont(streams)
            };
            return Ok((ctx.reshape_2d(streams, hc * e, n), hidden));
        }
        let out = read(streams, self.w("hc_head_read.weight")?);
        if capture.contains(&(hp.n_layer - 1)) {
            hidden.push((hp.n_layer - 1, out));
        }
        Ok((out, hidden))
    }

    /// `relu(c · tanh(x / c))²` (llama.cpp's `build_relu_clamp` then `sqr`): in the epilogue of
    /// the few-row MMQ making `x`, else one node ([`act`]), else ggml's five; the same bits each
    /// way. `x` is a matmul's output nothing else reads.
    fn nemochonk_act<'a>(&self, ctx: &'a Context, x: Tensor<'a>) -> Tensor<'a> {
        let c = self.nemochonk().relu_clamp;
        if act::takes(x) {
            if crate::model::core::mmq_few::fuse_relu_clamp_sqr(x, 1.0 / c, c) {
                return x;
            }
            return act::relu_clamp_sqr(ctx, x, 1.0 / c, c);
        }
        let x = if c > 0.0 {
            ctx.scale(ctx.tanh(ctx.scale(x, 1.0 / c)), c)
        } else {
            x
        };
        ctx.sqr(ctx.relu(x))
    }

    /// `down · act(up · h)` for layer `il`'s weights `<up>.weight` and `<down>.weight`.
    fn nemochonk_relu_sqr<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        up: &str,
        down: &str,
        h: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let act = self.nemochonk_act(ctx, self.lmm(ctx, il, &format!("{up}.weight"), h)?);
        self.lmm(ctx, il, &format!("{down}.weight"), act)
    }

    /// The routed half of the latent MoE (`build_moe` and `build_moe_ffn`) of `n` tokens: the
    /// router and the latent projection of `routed`, the experts at the latent width and their
    /// weighted sum ([`Self::nemochonk_moe_out`] takes it on). Under `--tp` this rank's part of
    /// it, to be summed over the ranks.
    fn nemochonk_routed<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        routed: Tensor<'a>,
        n: i64,
    ) -> Result<Tensor<'a>, ModelError> {
        let (ctx, tap) = (pass.ctx, &pass.tap);
        let hp = &self.hp;
        let p = self.nemochonk();
        let (n_expert, used) = (hp.n_expert, hp.n_expert_used);
        let logits = self.lmm(ctx, il, "ffn_gate_inp.weight", routed)?;
        let latent = self.lmm(ctx, il, "ffn_latent_down.weight", routed)?;
        tap.tap("ffn_moe_logits", il, logits);
        let bias = self.lw(il, "exp_probs_b.bias")?;
        let scale = (p.weights_scale != 0.0 && p.weights_scale != 1.0).then_some(p.weights_scale);
        // Weights below this sum are not scaled up further (llama.cpp's clamp).
        const NORM_MIN: f32 = 6.103_515_6e-5;
        let (selected, w) =
            if !p.bias_on_logits && ops::takes_router(n) && ops::router_fits(logits, bias, used) {
                let (ids, w) =
                    ops::router(ctx, logits, bias, used, p.weights_norm, NORM_MIN, scale);
                // The weights node writes the ids: before any other reader of them.
                pass.graph.borrow_mut().expand(w);
                (ids, w)
            } else {
                let probs = ctx.sigmoid(logits);
                let biased = if p.bias_on_logits { logits } else { probs };
                let selection = ctx.add(biased, bias);
                let selected = ctx.argsort_top_k(selection, used as i32);
                let mut w = ctx.get_rows(ctx.reshape_3d(probs, 1, n_expert, n), selected);
                if p.weights_norm {
                    let w2 = ctx.reshape_2d(w, used, n);
                    let sum = ctx.clamp(ctx.sum_rows(w2), NORM_MIN, f32::INFINITY);
                    w = ctx.reshape_3d(ctx.div(w2, sum), 1, used, n);
                }
                if let Some(s) = scale {
                    w = ctx.scale(w, s);
                }
                (selected, w)
            };
        tap.tap("ffn_moe_topk", il, selected);
        tap.tap("ffn_moe_weights", il, w);
        let width = latent.ne()[0];
        let xl = ctx.reshape_3d(latent, width, 1, n);
        let down = match self.expert_tier(il) {
            Some(t) => self.nemochonk_tiered(pass, il, &t, xl, selected, n),
            None => {
                let up = self.lmm_id(ctx, il, "ffn_up_exps.weight", xl, selected)?;
                let act = self.nemochonk_act(ctx, up);
                self.lmm_id(ctx, il, "ffn_down_exps.weight", act, selected)?
            }
        };
        // Decode-sized steps on CUDA: the weighted sum always rounded as ggml-cuda's fused
        // moe_weighted_reduction rounds it (the first product, then an FMA per expert). ggml
        // fuses the nodes below only where their buffers do not overlap, so which layers round
        // which way moved with any change to the graph, and greedy text with it (#1414).
        let sum = if used > 1 && ops::takes(n) && fused::moe_combine_takes(down, w) {
            fused::moe_combine(ctx, down, w)
        } else {
            let weighted = ctx.mul(down, w); // [width, used, n]
            pass.graph.borrow_mut().expand(weighted);
            let nb = weighted.nb();
            let views: Vec<Tensor<'a>> = (0..used as usize)
                .map(|e| ctx.view_2d(weighted, [width, n], nb[2], e * nb[1]))
                .collect();
            for v in &views {
                pass.graph.borrow_mut().expand(*v);
            }
            let mut sum = views[0];
            for v in &views[1..] {
                sum = ctx.add(sum, *v);
                pass.graph.borrow_mut().expand(sum);
            }
            if used == 1 {
                sum = ctx.cont(sum);
            }
            sum
        };
        Ok(sum)
    }

    /// The latent MoE from the routed experts' weighted `sum` ([`Self::nemochonk_routed`]) of
    /// `n` tokens: its RMS norm and its projection back up, plus the shared expert of `x`.
    fn nemochonk_moe_out<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        x: Tensor<'a>,
        sum: Tensor<'a>,
        n: i64,
    ) -> Result<Tensor<'a>, ModelError> {
        let ctx = pass.ctx;
        let sum = ctx.mul(
            ctx.rms_norm(sum, self.hp.rms_eps),
            self.lw(il, "ffn_routed_norm.weight")?,
        );
        pass.tap.tap("ffn_moe_out", il, sum);
        self.nemochonk_by_tokens(ctx, n, &[x, sum], |xs| {
            let shared =
                self.nemochonk_relu_sqr(ctx, il, "ffn_up_shexp", "ffn_down_shexp", xs[0])?;
            let up = self.lmm(ctx, il, "ffn_latent_up.weight", xs[1])?;
            Ok(ctx.add(shared, up))
        })
    }

    /// The routed experts `down(act(up · x))` (`[width, used, n]`) of `selected` over layer
    /// `il`'s expert cache ([`crate::residency::experts`]; the gate kind is the cache's
    /// stand-in, [`crate::residency::ResidencyConfig::gateless`]): cached experts from their
    /// VRAM slots and the others from host memory in place, or in a step big enough to stage,
    /// from the staged copies. The same products as the plain path's, over remapped ids.
    fn nemochonk_tiered<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        t: &crate::residency::experts::TieredLayer<'a>,
        x: Tensor<'a>,
        selected: Tensor<'a>,
        n: i64,
    ) -> Tensor<'a> {
        use crate::residency::experts::KINDS;
        let ctx = pass.ctx;
        let ids = t.remap(ctx, &pass.graph, selected, n);
        let name = |k: usize| format!("blk.{il}.{}.weight", KINDS[k]);
        let hinted = |k: usize, w: Tensor<'a>, res: Tensor<'a>| {
            let key = name(k);
            self.note_weight_copy(ctx, &key, w);
            self.linear.hint(ctx, &key, w, res);
            res
        };
        let staged = t.staged_routed(ctx, &pass.graph, x, Some(selected), n, |x, ws| {
            let up = hinted(0, ws[0], ctx.mul_mat_id(ws[0], x, ids));
            let act = self.nemochonk_act(ctx, up);
            hinted(2, ws[2], ctx.mul_mat_id(ws[2], act, ids))
        });
        staged.unwrap_or_else(|| {
            let up = hinted(0, t.weight(0), t.mul_mat_id(ctx, 0, x, ids));
            let act = self.nemochonk_act(ctx, up);
            hinted(2, t.weight(2), t.mul_mat_id(ctx, 2, act, ids))
        })
    }

    /// This step's K and V of attention layer `il` (one head each, no positions), written to
    /// the cache.
    fn nemochonk_write_kv<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
        kv: Option<(Tensor<'a>, Tensor<'a>)>,
    ) -> Result<(), ModelError> {
        let (ctx, tap, n) = (pass.ctx, &pass.tap, pass.n);
        let d = self.hp.head_dim;
        let (k, v) = match kv {
            Some(kv) => kv,
            None => (
                self.lmm(ctx, il, "attn_k.weight", h)?,
                self.lmm(ctx, il, "attn_v.weight", h)?,
            ),
        };
        let k = ctx.reshape_3d(k, d, 1, n);
        let v = ctx.reshape_3d(v, d, 1, n);
        tap.tap("Kcur", il, k);
        tap.tap("Vcur", il, v);
        pass.kv
            .write(ctx, &mut pass.graph.borrow_mut(), il, k, v, pass.cells);
        Ok(())
    }

    /// Multi-query attention without positions (`build_mqa`): this step's K, V and (`index`)
    /// indexer keys written to the caches, the attention dense or masked by the indexer's
    /// selection. The MTP head's (`index` false) attends densely: it keeps no indexer keys.
    fn nemochonk_attention<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
        index: bool,
    ) -> Result<Tensor<'a>, ModelError> {
        let (ctx, tap, n) = (pass.ctx, &pass.tap, pass.n);
        let hp = &self.hp;
        let p = self.nemochonk();
        let d = hp.head_dim;
        // Decode-sized steps (where q8_group takes them): Q, K, V and the indexer's keys in one
        // op over one quantization of `h`, ggml's mmvq bits ([`crate::model::core::q8_group`]).
        let grouped = if index {
            self.lmm_dense(
                ctx,
                il,
                &[
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "indexer.attn_k.weight",
                ],
                h,
            )
        } else {
            None
        };
        let q = match &grouped {
            Some(g) => g[0],
            None => self.lmm(ctx, il, "attn_q.weight", h)?,
        };
        let q = ctx.reshape_3d(q, d, hp.n_head, n);
        tap.tap("Qcur", il, q);
        self.nemochonk_write_kv(pass, il, h, grouped.as_ref().map(|g| (g[1], g[2])))?;
        if !index {
            let o = self.attend(pass, il, q, None)?;
            return self.lmm(ctx, il, "attn_output.weight", o);
        }
        // The indexer's keys of every step, for the steps that select.
        let layer_norm = |x: Tensor<'a>, name: &str| -> Result<Tensor<'a>, ModelError> {
            Ok(ctx.add(
                ctx.mul(
                    ctx.norm(x, p.norm_eps),
                    self.lw(il, &format!("{name}.weight"))?,
                ),
                self.lw(il, &format!("{name}.bias"))?,
            ))
        };
        let ik = match &grouped {
            Some(g) => g[3],
            None => self.lmm(ctx, il, "indexer.attn_k.weight", h)?,
        };
        let ik = layer_norm(ik, "indexer.k_norm")?;
        pass.kv
            .idx_write(ctx, &mut pass.graph.borrow_mut(), il, ik, pass.cells);
        let iq = if p.sparse_step(pass) {
            // The queries `[heads × dim, n]` and the head weights `[heads, n]`, one tensor.
            let q = self.lmm(
                ctx,
                il,
                "indexer.attn_q_b.weight",
                layer_norm(h, "indexer.q_norm")?,
            )?;
            let ix = p.indexer;
            let w = ctx.scale(
                self.lmm(ctx, il, "indexer.proj.weight", h)?,
                1.0 / ((ix.head_dim * ix.n_head) as f32).sqrt(),
            );
            Some(ctx.concat(q, w, 0))
        } else {
            None
        };
        let o = self.attend(pass, il, q, iq)?;
        let out = self.lmm(ctx, il, "attn_output.weight", o)?;
        tap.tap("attn_out", il, out);
        Ok(out)
    }

    /// The gather path's mask of group `gi` of attention layer `il` (`build_indexer_mask` and
    /// `build_top_k_mask`): where the group's span is longer than the indexer's budget, the
    /// lightning indexer's scores of its cached keys, their `top_k`, every other key masked.
    fn nemochonk_mask<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
        iq: Tensor<'a>,
        mask: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let ctx = pass.ctx;
        let ix = self.nemochonk().indexer;
        let (off, sh) = pass.groups().nth(gi).expect("group index");
        if sh.n_kv <= ix.top_k {
            return Ok(mask);
        }
        let AttnInputs::Gather { blocks, .. } = pass.attn[gi] else {
            unreachable!("a sparse mask of a gather group")
        };
        let (nt, ns) = (sh.n_tok as i64, sh.n_seqs as i64);
        let (ng, n_kv) = (nt * ns, sh.n_kv as i64);
        let (dim, heads) = (ix.head_dim, ix.n_head);
        let iq = cols(ctx, iq, off, ng);
        let row = iq.nb()[1];
        let q = ctx.cont(ctx.view_4d(
            iq,
            [dim, heads, nt, ns],
            [dim as usize * 4, row, row * nt as usize],
            0,
        ));
        let w = ctx.cont(ctx.view_4d(
            iq,
            [heads, nt, 1, ns],
            [row, row * nt as usize, row * nt as usize],
            (dim * heads) as usize * 4,
        ));
        let keys = self.nemochonk_keys(pass, il, blocks, n_kv, ns);
        let [_, mt, m2, m3] = mask.ne();
        debug_assert!(
            mt == nt && m2 == 1 && m3 == ns,
            "a gather mask [n_kv, n_tok, 1, n_seqs]"
        );
        let mask16 = if mask.ty() == types::F16 {
            mask
        } else {
            ctx.cast(mask, types::F16)
        };
        // The paged path's tie-break ([`sparse::Tables::bias`]): position × 1e-30, so that keys
        // scored exactly alike (every head's product rectified to 0) are picked latest first on
        // both paths; below any nonzero score's rounding step.
        let bias = ctx.scale(ctx.arange(0.0, n_kv as f32, 1.0), 1e-30);
        let scores = ctx.add(ctx.lightning_indexer(q, keys, w, mask16), bias);
        pass.tap.tap("indexer_score", il, scores);
        let top = ctx.top_k(scores, ix.top_k as i32);
        pass.tap.tap("indexer_top_k", il, top);
        // The keys of `top` unmasked in a row of -inf, plus the causal mask.
        let all = ctx.fill(mask, f32::NEG_INFINITY);
        let anb = all.nb();
        let all = ctx.view_4d(all, [1, n_kv, nt, ns], [anb[0], anb[1], anb[2]], 0);
        let k = ix.top_k as i64;
        let tnb = top.nb();
        let top = ctx.view_4d(
            top,
            [k, nt, ns, 1],
            [tnb[1], tnb[2], tnb[3] * ns as usize],
            0,
        );
        let zeros = ctx.fill(ctx.new_tensor(types::F32, &[1, k, nt, ns]), 0.0);
        let sel = ctx.set_rows(all, zeros, top);
        let snb = sel.nb();
        let sel = ctx.view_4d(sel, [n_kv, nt, 1, ns], [snb[2], snb[3], snb[3]], 0);
        Ok(ctx.add(sel, mask))
    }

    /// Layer `il`'s cached indexer keys over a gather group's spans (`blocks` as the K/V
    /// gather reads them): F16 `[dim, 1, n_kv, n_seqs]`.
    fn nemochonk_keys<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        blocks: Tensor<'a>,
        n_kv: i64,
        ns: i64,
    ) -> Tensor<'a> {
        let ctx = pass.ctx;
        let dim = self.nemochonk().indexer.head_dim;
        let t = pass.kv.idx_cache(il);
        let row = t.ne()[0];
        let cells = (pass.kv.n_blocks() * KV_BLOCK) as i64;
        let body = ctx.view_2d(t, [row, cells], t.nb()[1], 0);
        // As I32 pairs of F16, so get_rows copies the bits (as `KvPool::read`).
        let rows = if blocks.ne()[0] == n_kv * ns {
            ctx.get_rows(
                ctx.reinterpret(body, types::I32, [row / 2, cells, 1, 1]),
                blocks,
            )
        } else {
            let b = KV_BLOCK as i64;
            ctx.get_rows(
                ctx.reinterpret(body, types::I32, [row * b / 2, cells / b, 1, 1]),
                blocks,
            )
        };
        let f = ctx.reinterpret(rows, types::F16, [row, n_kv * ns, 1, 1]);
        let raw = ctx.view_2d(f, [dim, n_kv * ns], f.nb()[1], 0);
        ctx.reshape_4d(ctx.cont(raw), [dim, 1, n_kv, ns])
    }

    /// A Gated DeltaProduct layer (`build_gdp`): q, k, v through the conv with the slot's
    /// history, `rank` delta-rule steps per token from the slot's state, the gated, per-head
    /// RMS-normed output projected out.
    fn nemochonk_gdp<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let (ctx, tap, n) = (pass.ctx, &pass.tap, pass.n);
        let hp = &self.hp;
        let g = self.nemochonk().gdp;
        let (heads, v, r) = (g.heads, g.d_value, g.rank);
        let channels = g.conv_channels();
        // Decode-sized steps on a V100 or a GB10: the six projections of `h` in two q8_group ops
        // over one quantization of it (ggml's mmvq bits, [`crate::model::core::q8_group`]).
        let each = |names: &[&str]| -> Result<Vec<Tensor<'a>>, ModelError> {
            match self.lmm_dense(ctx, il, names, h) {
                Some(out) => Ok(out),
                None => names.iter().map(|w| self.lmm(ctx, il, w, h)).collect(),
            }
        };
        let proj = each(&[
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_gate.weight",
        ])?;
        let (q, k, vv, gate) = (proj[0], proj[1], proj[2], proj[3]);
        let ab = each(&["ssm_alpha.weight", "ssm_beta.weight"])?;
        let (alpha, beta) = (ab[0], ab[1]);
        let qkv = match adjacent_cols(ctx, &[q, k, vv]) {
            Some(qkv) => qkv,
            None => ctx.concat(ctx.concat(q, k, 0), vv, 0),
        };
        let beta = ctx.sigmoid(beta);
        let a = self
            .lw(il, "ssm_a.weight")
            .or_else(|_| self.lw(il, "ssm_a"))?;
        let dt = self.lw(il, "ssm_dt.bias")?;
        let mut decay = if ops::takes(n) && ops::decay_fits(alpha, dt, a) {
            ops::decay(ctx, alpha, dt, a)
        } else {
            ctx.mul(ctx.softplus(ctx.add(alpha, dt)), a)
        };
        if g.decay_min < 0.0 {
            decay = ctx.clamp(decay, g.decay_min, 0.0);
        }
        let mut outs = Vec::new();
        for (off, sh) in pass.groups() {
            let (nt, ns) = (sh.n_tok as i64, sh.n_seqs as i64);
            let ng = nt * ns;
            let x = ctx.reshape_3d(cols(ctx, qkv, off, ng), channels, nt, ns);
            let (gg, bg) = (cols(ctx, decay, off, ng), cols(ctx, beta, off, ng));
            // A verify group stores its inputs for the commit ([`Self::nemochonk_replay`]) and
            // leaves the conv history and the states as they were.
            if sh.verify {
                let spec = pass.spec.ok_or_else(|| {
                    ModelError::Unsupported("a verify step without replay buffers".into())
                })?;
                let st = spec.kda_views(ctx, il, sh.slot, nt, ns);
                let mut graph = pass.graph.borrow_mut();
                let xnb = x.nb();
                let mut at = 0;
                for (i, w) in g.replay_widths().into_iter().take(3).enumerate() {
                    let part = ctx.view_3d(x, [w, nt, ns], [xnb[1], xnb[2]], at * xnb[0]);
                    graph.expand(ctx.cpy(part, st[i]));
                    at += w as usize;
                }
                graph.expand(ctx.cpy(ctx.reshape_3d(gg, heads, nt, ns), st[3]));
                graph.expand(ctx.cpy(ctx.reshape_3d(bg, heads * r, nt, ns), st[4]));
            }
            let conv_state = pass.rec.conv_slots(ctx, il, sh.slot, sh.n_seqs);
            let state = pass.rec.ssm_slots(ctx, il, sh.slot, sh.n_seqs);
            let (o, mixed) = self.nemochonk_gdp_run(
                ctx,
                il,
                [x, gg, bg],
                [conv_state, state],
                !sh.verify,
                &mut |t| pass.graph.borrow_mut().expand(t),
            )?;
            tap.tap("conv_output_silu", il, mixed);
            outs.push(o);
        }
        let norm_w = self.lw(il, "ssm_norm.weight")?;
        // One group of a decode-sized step on CUDA: the gate and the norm from the delta
        // rule's output where it is, one op ([`ops::out`]), the same bits.
        let o = match outs[..] {
            [o] if ops::takes(n) && ops::out_fits(o, gate, norm_w) => {
                ops::out(ctx, o, gate, norm_w, hp.rms_eps)
            }
            _ => {
                let outs = outs
                    .into_iter()
                    .map(|o| ctx.cont_2d(o, v * heads, o.ne()[2]))
                    .collect();
                let o = concat_cols(ctx, outs);
                let o = ctx.mul(o, ctx.silu(gate));
                let o = ctx.rms_norm(ctx.reshape_3d(o, v, heads, n), hp.rms_eps);
                ctx.mul(ctx.reshape_2d(o, v * heads, n), norm_w)
            }
        };
        let out = self.lmm(ctx, il, "attn_output.weight", o)?;
        tap.tap("gdp_out", il, out);
        Ok(out)
    }

    /// The conv and the delta rule of DeltaProduct layer `il` over `x` (the conv inputs,
    /// `[channels, nt, ns]`), `decay` (`[heads, nt · ns]`) and `beta` (`[heads · rank, nt · ns]`)
    /// from the slots' conv history and states: each token's output (`[d_value, heads, nt ·
    /// ns]`, a strided view of the delta rule's result) and the conv's SiLU'd output. With `advance` the conv history and the states move
    /// past the tokens (nodes handed to `expand`, the history's first). A decode or prompt step
    /// and a commit's replay of the kept tokens run these same nodes, so the replay leaves the
    /// states of decoding those tokens one by one.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_run<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        [x, decay, beta]: [Tensor<'a>; 3],
        [conv_state, state]: [Tensor<'a>; 2],
        advance: bool,
        expand: &mut dyn FnMut(Tensor<'a>),
    ) -> Result<(Tensor<'a>, Tensor<'a>), ModelError> {
        let g = self.nemochonk().gdp;
        let (heads, d, v, r) = (g.heads, g.d_key, g.d_value, g.rank);
        let [_, nt, ns, _] = x.ne();
        let ng = nt * ns;
        let conv_w = self.lw(il, "ssm_conv1d.weight")?;
        let l2 =
            |x: Tensor<'a>| ctx.scale(ctx.rms_norm(x, 1e-6 / d as f32), 1.0 / (d as f32).sqrt());
        // {d_conv - 1 + nt, channels, ns}; the last d_conv - 1 columns are the next step's
        // history.
        // Decode-sized steps on CUDA: the conv and its SiLU over the rows where they are, and
        // the next history, as one op (the core's `conv_silu`: ggml's bits, without the
        // transpose and the concatenation).
        let mixed = if ops::takes(ng) {
            let (out, history) = fused::conv_silu(ctx, x, conv_state, conv_w);
            if advance {
                expand(ctx.cpy(history, conv_state));
            }
            out
        } else {
            let conv_x = ctx.concat(conv_state, ctx.cont(ctx.transpose(x)), 0);
            let cnb = conv_x.nb();
            let history = ctx.view_3d(
                conv_x,
                conv_state.ne()[..3].try_into().unwrap(),
                [cnb[1], cnb[2]],
                nt as usize * cnb[0],
            );
            if advance {
                expand(ctx.cpy(history, conv_state));
            }
            ctx.silu(ctx.ssm_conv(conv_x, conv_w))
        };
        let es = mixed.element_size();
        let tok = mixed.nb()[1];
        let part = |offset: i64, width: i64, steps: i64| {
            ctx.view_4d(
                mixed,
                [width, heads, steps, ng],
                [width as usize * es, (width * heads) as usize * es, tok],
                offset as usize * es,
            )
        };
        // The query on each token's last step, the decay on its first: in decode-sized steps on
        // CUDA one op ([`ops::prep`]), the same bits.
        let shape = ops::PrepShape { heads, d, dv: v, r };
        let flat = ctx.reshape_2d(mixed, mixed.ne()[0], ng);
        let (q, k, value, gg) = if ops::takes(ng) && ops::prep_fits(flat, decay, shape) {
            let [q, k, value, gg] = ops::prep(
                ctx,
                flat,
                decay,
                shape,
                1e-6 / d as f32,
                1.0 / (d as f32).sqrt(),
            );
            (q, k, value, gg)
        } else {
            let q = ctx.pad_ext(l2(part(0, d, 1)), [0, 0, (r - 1) as i32, 0], [0; 4]);
            let k = l2(part(heads * d, d, r));
            let value = ctx.pad(part(heads * d * (1 + r), v, r), [(d - v) as i32, 0, 0, 0]);
            let gg = ctx.reshape_3d(decay, heads, 1, ng);
            (q, k, value, ctx.pad(gg, [0, (r - 1) as i32, 0, 0]))
        };
        let steps = nt * r;
        let [q, k, value, gg, beta] = [
            ctx.reshape_4d(q, [d, heads, steps, ns]),
            ctx.reshape_4d(k, [d, heads, steps, ns]),
            ctx.reshape_4d(value, [d, heads, steps, ns]),
            ctx.reshape_4d(gg, [1, heads, steps, ns]),
            ctx.reshape_4d(beta, [1, heads, steps, ns]),
        ];
        let row = (d * heads) as usize * 4;
        let out = if advance && gdn::rows_in_place_fits(q, k, value, gg, beta, state) {
            // Steps of up to 63 delta-rule steps on a GPU: ggml's rows and bits, the final
            // states written over the slots by the op itself (no copy from its tail, #1414).
            let out = gdn::rows_in_place(ctx, q, k, value, gg, beta, state);
            expand(out);
            out
        } else {
            let out = ctx.gated_delta_net(q, k, value, gg, beta, state, 1);
            if advance {
                let sn = state.ne();
                let final_state = ctx.view_4d(
                    out,
                    sn,
                    [
                        sn[0] as usize * 4,
                        (sn[0] * sn[1]) as usize * 4,
                        (sn[0] * sn[1] * sn[2]) as usize * 4,
                    ],
                    row * (steps * ns) as usize,
                );
                expand(ctx.cpy(final_state, state));
            }
            out
        };
        // Each token's last step, its first `v` dims per head.
        let o = ctx.view_3d(
            out,
            [v, heads, ng],
            [d as usize * 4, r as usize * row],
            (r - 1) as usize * row,
        );
        Ok((o, mixed))
    }

    /// The commit of a verify step's kept tokens into DeltaProduct layer `il`
    /// ([`Arch::spec_replay`]): their stored conv inputs, decays and betas through
    /// [`Self::nemochonk_gdp_run`] from the slots' unchanged history and states. The rollback
    /// of llama.cpp's NemoChonk replay (ggml-org/llama.cpp#35206 by Georgi Gerganov, MIT): `rank`
    /// delta-rule steps per kept token, the values padded to the state's 128 dims.
    fn nemochonk_replay<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        r: Replay<'a>,
    ) -> Result<Vec<Tensor<'a>>, ModelError> {
        let g = self.nemochonk().gdp;
        let n = r.x[0].ne()[2];
        let rows = r.keep * n;
        let x = ctx.concat(ctx.concat(r.x[0], r.x[1], 0), r.x[2], 0);
        let decay = ctx.reshape_2d(ctx.cont(r.g), g.heads, rows);
        let beta = ctx.reshape_2d(ctx.cont(r.beta), g.heads * g.rank, rows);
        let mut nodes = Vec::new();
        self.nemochonk_gdp_run(ctx, il, [x, decay, beta], [r.conv, r.ssm], true, &mut |t| {
            nodes.push(t)
        })?;
        Ok(nodes)
    }
}

/// One-column F32 tensors `ts` laid out one after the other in one node (the grouped
/// projections of a one-token step) as one column: what concatenating them gives, without the
/// copy. `None` where they are not so laid out.
fn adjacent_cols<'a>(ctx: &'a Context, ts: &[Tensor<'a>]) -> Option<Tensor<'a>> {
    let first = *ts.first()?;
    // SAFETY: the raw tensors of live nodes of `ctx`; only their fields are read.
    let (src, start) = unsafe { ((*first.raw()).view_src, (*first.raw()).view_offs) };
    let mut at = start;
    for t in ts {
        let ne = t.ne();
        // SAFETY: as above.
        let (vs, offs) = unsafe { ((*t.raw()).view_src, (*t.raw()).view_offs) };
        if src.is_null()
            || vs != src
            || offs != at
            || t.ty() != types::F32
            || !t.is_contiguous()
            || ne[1..] != [1, 1, 1]
        {
            return None;
        }
        at += ne[0] as usize * 4;
    }
    let len = (at - start) / 4;
    Some(ctx.view_2d(first, [len as i64, 1], len * 4, 0))
}
