//! The exact fold floor (#1375): the fewest tokens of a prompt's last part past whole grid
//! cells that get the same bits in the cells' step as in a step of their own
//! (`--prompt-step-grid`'s fold, [`crate::engine::lm::grid`]). A prompt step's kernels switch
//! on its token count: a last part that alone runs on a small-step path gets other sums (and
//! can move the greedy output) when it joins the cells' step. From the largest of those
//! switches up, the part takes the big-step kernels alone too, so it folds with the same bits.
//!
//! The switches of a qwen4exp model with NVFP4 routed experts on Legion's W4A16 kernels:
//! - the routed experts' grouped mv kernel up to [`crate::model::nvfp4_mm::expert_mv_max`]
//!   pairs per expert (if the routing were even), the grouped GEMM above
//!   ([`experts_gemm_min`]: 1,056 tokens for 8 of 256 experts at 32 pairs);
//! - the joined BF16 GEMMs from [`super::joined::prompt_min_tokens`] (1,024);
//! - cuBLAS's BF16 GEMMs of the dense projections, which split `k` on short steps: on a GB10
//!   Qwen4-35B-A3B's shapes gave the same bits alone as beside 8,192 tokens from 1,000 tokens
//!   up (some differ at 512), so [`CUBLAS_MIN_TOKENS`];
//! - the gated DeltaNet and attention kernels at 64 tokens ([`super::gdn_mma::MIN_TOKENS`]);
//! - a DeltaNet layer's alpha and beta (BF16): in the NVFP4 checkpoints one GEMM with the `z`
//!   gate before them (4,160 rows, cuBLAS's big-shape floor); in a Basalt pack, whose `z` is
//!   int8 rows, a joined pair of 64 rows, which cuBLAS splits over `k` up to
//!   [`AB_PAIR_MIN_TOKENS`]; apart (`--joined-prompt-min-tokens 0`, or not stored back to
//!   back) 32-row GEMMs that split at every size checked, so no exact floor;
//! - opt-ins: `--nvfp4-expert-rows-bf16` past [`crate::model::nvfp4_mm::EXPERT_ROWS_BF16_MIN_N`],
//!   `--hc-bf16`'s hc down kernel from [`crate::model::qwen4::hc_down::MIN_TOKENS`] (2,048).
//!
//! Qwen4-35B-A3B NVFP4 on a GB10 (docs command + `--ngram-ram all`): last parts of 1,073 to
//! 1,919 tokens folded gave the same long-answer hashes as alone, parts of up to 1,015 did not.
//! Qwen4-35B-A3B's Basalt pack (NVFP4 experts, int8-row dense projections) on a GB10: last
//! parts of 1,546 and 1,919 tokens folded gave the same hashes as alone, 1,073 and 1,120 did
//! not (its 64-row alpha + beta GEMM), so its floor is [`AB_PAIR_MIN_TOKENS`].
//!
//! Other models, other expert kernels (GGUF, ggml's NVFP4, W4A4, the per-expert mv split) and
//! models over machines keep [`crate::engine::lm::grid::FOLD_MIN_TOKENS`]. A GGUF's dense
//! projections (Q8_0 in Qwen4-35B-A3B Q5_K_M and Qwen3.8-Flash-Next UD-Q4_K_XL) run on
//! ggml-cuda's MMQ, whose stream-k grid splits a tile's `k` over CTAs depending on the step's
//! token count. On a GB10 every Qwen4-35B-A3B Q5_K_M last part checked from 45 to 1,919
//! tokens moved the greedy output when folded, and so did 2,102 / 2,486 / 2,980 at the
//! default floor of 2,048 against no fold (Qwen3.8-Flash-Next UD-Q4_K_XL: 1,062 and 1,908
//! moved), so a GGUF has no exact floor to lower to. Dense models (Gemma 4 31B) never fold:
//! without MoE routers [`crate::model::core::Model::grid_router_miss`] keeps the fold off.

#[cfg(test)]
mod tests;

/// The fewest tokens from which cuBLAS's BF16 GEMMs of a prompt step's dense projections sum
/// each output over `k` the way they do in bigger steps (no split-K): the joined GEMMs'
/// default floor too ([`super::joined::PROMPT_MIN_TOKENS`]).
pub const CUBLAS_MIN_TOKENS: usize = 1024;

/// The kernel paths [`floor`] reads, as a loaded model and the serve switches set them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FoldPaths {
    /// The routed experts' stack (`n_expert`) and the experts a token uses (`n_used`).
    pub n_expert: i64,
    pub n_used: i64,
    /// The most pairs per used expert on the grouped mv kernel (`--nvfp4-expert-mv-max`).
    pub mv_max: i64,
    /// The fewest tokens of a step that reads joined BF16 GEMMs (`--joined-prompt-min-tokens`;
    /// 0: none).
    pub joined_min: usize,
    /// `--nvfp4-expert-rows-bf16`.
    pub rows_bf16: bool,
    /// `--hc-bf16`.
    pub hc_bf16: bool,
    /// The DeltaNet layers' alpha and beta run as a joined pair of their own in prompt steps
    /// (64 rows: a Basalt pack, whose `z` gate is int8 rows), not inside z's run.
    pub ab_pair: bool,
}

/// The fewest tokens from which cuBLAS's BF16 GEMM of a DeltaNet layer's joined alpha and
/// beta (64 rows of Qwen4-35B-A3B's 2,048) sums each output over `k` the way it does in
/// bigger steps: on a GB10, every size from 1,024 to 2,047 probed alone and beside 8,192
/// tokens, the outputs differed at 1,024-1,344 tokens and matched bit for bit from 1,345.
pub const AB_PAIR_MIN_TOKENS: usize = 1345;

/// The fewest tokens of a step whose routed-expert matmuls take the grouped GEMM: the
/// pairs per used expert (`tokens * n_used / n_expert`, rounded down, as the kernel choice
/// counts them) above `mv_max`. 0 experts: 0.
pub fn experts_gemm_min(mv_max: i64, n_expert: i64, n_used: i64) -> usize {
    if n_expert <= 0 || n_used <= 0 {
        return 0;
    }
    if mv_max < 1 {
        // Every step with a pair has at least one per used expert.
        return 1;
    }
    // per = pairs / n_expert > mv_max  <=>  pairs >= (mv_max + 1) * n_expert.
    let pairs = (mv_max + 1) * n_expert;
    (pairs as usize).div_ceil(n_used as usize)
}

/// The exact fold floor of [`FoldPaths`]: the largest token count at which one of its
/// kernels switches path.
pub fn floor(p: FoldPaths) -> usize {
    let experts = experts_gemm_min(p.mv_max, p.n_expert, p.n_used);
    let rows = if p.rows_bf16 {
        crate::model::nvfp4_mm::EXPERT_ROWS_BF16_MIN_N as usize + 1
    } else {
        0
    };
    let hc = if p.hc_bf16 {
        crate::model::qwen4::hc_down::MIN_TOKENS as usize
    } else {
        0
    };
    let ab = if p.ab_pair { AB_PAIR_MIN_TOKENS } else { 0 };
    [
        experts,
        p.joined_min,
        CUBLAS_MIN_TOKENS,
        super::gdn_mma::MIN_TOKENS as usize,
        rows,
        hc,
        ab,
    ]
    .into_iter()
    .max()
    .unwrap_or(0)
}
