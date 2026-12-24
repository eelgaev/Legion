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
//!   [`AB_PAIR_MIN_TOKENS`]: a step the fold made runs that pair's GEMM over its whole cells
//!   and over the last part apart ([`ab_pair_cut`]), the shapes of the unfolded steps, so the switch
//!   does not raise the floor; apart (`--joined-prompt-min-tokens 0`, or not stored back to
//!   back) 32-row GEMMs that split at every size checked, so no exact floor;
//! - opt-ins: `--nvfp4-expert-rows-bf16` past [`crate::model::nvfp4_mm::EXPERT_ROWS_BF16_MIN_N`],
//!   `--hc-bf16`'s hc down kernel from [`crate::model::qwen4::hc_down::MIN_TOKENS`] (2,048).
//!
//! Qwen4-35B-A3B NVFP4 on a GB10 (docs command + `--ngram-ram all`): last parts of 1,073 to
//! 1,919 tokens folded gave the same long-answer hashes as alone, parts of up to 1,015 did not.
//! Qwen4-35B-A3B's Basalt pack (NVFP4 experts, int8-row dense projections) on a GB10: last
//! parts of 1,546 and 1,919 tokens folded gave the same hashes as alone, 1,073 and 1,120 did
//! not (its 64-row alpha + beta GEMM in one piece); with [`ab_pair_cut`] its floor is the
//! experts' 1,056 too.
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
}

/// The fewest tokens from which cuBLAS's BF16 GEMM of a DeltaNet layer's joined alpha and
/// beta (64 rows of Qwen4-35B-A3B's 2,048) sums each output over `k` the way it does in
/// bigger steps: on a GB10, every size from 1,024 to 2,047 probed alone and beside 8,192
/// tokens, the outputs differed at 1,024-1,344 tokens and matched bit for bit from 1,345.
pub const AB_PAIR_MIN_TOKENS: usize = 1345;

/// Where a prompt step of `n` tokens cuts a DeltaNet layer's joined alpha + beta GEMM:
/// `fold_at` ([`step_fold`]: the engine folded the chunk's last part past its whole grid cells
/// into their step, the part starting there; 0: no fold), when that part holds at least
/// `joined_min` tokens (`--joined-prompt-min-tokens`: alone it runs the joined pair too) and
/// fewer than [`AB_PAIR_MIN_TOKENS`] (alone cuBLAS splits its `k`, beside the cells it would
/// not). The two GEMMs are those of the unfolded steps (the cells' step and the part's), the
/// same shapes, so the same bits. `None`: one GEMM, as before: every step the fold did not
/// make, also one of the same size cut otherwise (`--prefill-even`'s 5,248 tokens on a 4,096
/// grid run as one step alone, so one GEMM), a part outside that range, no joined pairs.
pub fn ab_pair_cut(n: usize, fold_at: usize, joined_min: usize) -> Option<usize> {
    if fold_at == 0 || fold_at >= n || joined_min == 0 {
        return None;
    }
    let part = n - fold_at;
    (part >= joined_min && part < AB_PAIR_MIN_TOKENS).then_some(fold_at)
}

/// The fold of a step of `shape` for [`ab_pair_cut`]: its one group's
/// [`super::GroupShape::fold_at`] where the step is that prompt chunk of one sequence alone
/// (the executor marks only such a step, [`super::Executor::set_prompt_fold`]); 0 otherwise.
pub(crate) fn step_fold(shape: &[super::GroupShape]) -> usize {
    match shape {
        [g] if g.n_seqs == 1 && !g.verify && g.fold_at < g.n_tok => g.fold_at,
        _ => 0,
    }
}

/// The fold of the graph being built ([`step_fold`]), for the layers' GEMMs that read it
/// ([`super::Model::lmm_joined_run`]); set per graph by [`Self::step`].
#[derive(Debug, Default)]
pub(crate) struct BuildFold(std::cell::Cell<usize>);

impl BuildFold {
    /// The fold of the graph being built; 0: none.
    pub(crate) fn get(&self) -> usize {
        self.0.get()
    }

    /// Graphs built until the guard drops take `fold_at`; then the one before it again.
    pub(crate) fn step(&self, fold_at: usize) -> BuildFoldGuard<'_> {
        BuildFoldGuard {
            cell: &self.0,
            prev: self.0.replace(fold_at),
        }
    }
}

/// See [`BuildFold::step`].
pub(crate) struct BuildFoldGuard<'a> {
    cell: &'a std::cell::Cell<usize>,
    prev: usize,
}

impl Drop for BuildFoldGuard<'_> {
    fn drop(&mut self) {
        self.cell.set(self.prev);
    }
}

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
    [
        experts,
        p.joined_min,
        CUBLAS_MIN_TOKENS,
        super::gdn_mma::MIN_TOKENS as usize,
        rows,
        hc,
    ]
    .into_iter()
    .max()
    .unwrap_or(0)
}
