//! One sequence's verify graphs built before the server takes requests (#1467, `legion serve
//! --verify-warmup`).
//!
//! A verify step's graph depends on its rows (the depth chosen and the drafts made) and on the
//! padded length of its sparse-attention listing. Each new pair is built, run kernel by kernel and
//! captured (~20-35 ms of host time on a machine with two L40S, the GPUs waiting), so a chat's first
//! seconds ran slower than the rest. Here the server's startup warmup runs real verify steps at every
//! depth ([`Combos`]) at a few context lengths ([`contexts`]), and one sequence's listing is padded to
//! [`POOL_PAD`] pools so that the graphs last ~8K tokens instead of 256. Real steps and not captures
//! alone: some kernels set up their scratch memory at their first launch, which a capture may not hold.
//!
//! Only which steps draft how deep during the warmup and the (masked) padding change: the same kernels
//! on the same rows, so the same output. The depth policy starts afresh after it, so the slow first
//! runs teach it nothing.

use crate::engine::VerifyWarmup;
use crate::spec::depth::DepthModel;

#[cfg(test)]
mod tests;

/// Pools one sequence's decode and verify steps list a multiple of (Flash-Next: 4 tokens a pool).
pub(super) const POOL_PAD: usize = 2048;

/// Steps the listing of several sequences' decode and verify steps is padded to last where the warmup
/// is on ([`crate::model::qwen4::set_step_pool_steps`]).
pub(super) const SEVERAL_PAD_STEPS: usize = 64;

/// Verify graphs of the kept ones left for what the warmup does not run (several sequences).
const SPARE_GRAPHS: usize = 4;

/// The (depth, drafts) pairs a lone sequence's rounds take during the warmup, in turn: the depth sets
/// the step's rows, the drafts the rows it reads. (0, 0) is a decode step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Combos {
    all: Vec<(usize, usize)>,
    at: usize,
}

impl Combos {
    /// Up to depth `k`, deepest first. A block drafter (`block`) always drafts the whole depth; an
    /// MTP head may stop early at any draft.
    pub(super) fn new(k: usize, block: bool) -> Self {
        let mut all = Vec::new();
        for depth in (1..=k).rev() {
            let least = if block { depth } else { 1 };
            all.extend((least..=depth).rev().map(|drafts| (depth, drafts)));
        }
        all.push((0, 0));
        Self { all, at: 0 }
    }

    /// Verify graphs a context length takes.
    pub(super) fn graphs(&self) -> usize {
        self.all.len() - 1
    }

    /// Keeps the first `n` pairs' worth of graphs (the full drafts of every depth first).
    fn cut(&mut self, n: usize) {
        self.all
            .sort_by_key(|&(depth, drafts)| (depth - drafts, std::cmp::Reverse(depth)));
        let decode = self.all.iter().position(|&c| c == (0, 0));
        let decode = self.all.remove(decode.expect("the decode step"));
        self.all.truncate(n);
        self.all.push(decode);
    }

    /// The next round's pair, and whether it starts the list again.
    pub(super) fn next(&mut self) -> ((usize, usize), bool) {
        let c = self.all[self.at];
        self.at = (self.at + 1) % self.all.len();
        (c, self.at == 0)
    }

    /// Output tokens for a request to run every pair once even if every draft is accepted.
    fn tokens(&self) -> u32 {
        let all: usize = self.all.iter().map(|&(_, drafts)| drafts + 1).sum();
        let deepest = self.all.iter().map(|&(depth, _)| depth).max().unwrap_or(0);
        (all + deepest + 2) as u32
    }
}

/// The prompt lengths the warmup drafts after: a short one, one past the `top_k` keys up to which a
/// token attends to every pool (its graphs differ), and one past the first [`POOL_PAD`] pools of `kpool`
/// tokens; those that leave room for `tokens` more in a context of `ctx`.
fn contexts(top_k: usize, kpool: usize, tokens: usize, ctx: usize) -> Vec<usize> {
    let mut out = vec![64];
    if kpool > 0 {
        out.extend([top_k + 64, POOL_PAD * kpool + 64]);
    }
    out.sort_unstable();
    out.dedup();
    out.retain(|n| n + tokens < ctx);
    out
}

/// What the warmup runs for drafts up to `k` deep and `kept` verify graphs kept: the pairs and the
/// server's requests. `None`: nothing to run.
pub(super) fn plan(
    k: usize,
    block: bool,
    kept: usize,
    (top_k, kpool): (usize, usize),
    ctx: usize,
) -> Option<(Combos, VerifyWarmup)> {
    if k == 0 || kept <= SPARE_GRAPHS {
        return None;
    }
    let mut combos = Combos::new(k, block);
    let most = kept - SPARE_GRAPHS;
    let lengths = contexts(top_k, kpool, combos.tokens() as usize, ctx);
    if lengths.is_empty() {
        return None;
    }
    // Every length with the graphs that fit; a head's early stops go first.
    combos.cut((most / lengths.len()).max(1));
    let tokens = combos.tokens();
    Some((
        combos,
        VerifyWarmup {
            prompts: lengths,
            tokens,
        },
    ))
}

/// The worker's side: the pairs while the warmup drafts, and a fresh depth policy for after it.
pub(super) struct WarmDepths {
    pub(super) combos: Combos,
    /// The round's pair, once drafted.
    pub(super) now: Option<(usize, usize)>,
    /// The warmup drafts now.
    pub(super) on: bool,
    pub(super) fresh: Box<dyn Fn() -> Option<DepthModel> + Send>,
}
