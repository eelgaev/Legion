//! `--kv-vmm` (#814): the stages' KV pools made again in a reserved virtual range of their GPU
//! (`crate::residency::kv_vmm`), each cache tensor backed by VRAM allocations of its own.
//! The same blocks, the same reads and writes: a layout for a later lend of a pool's unused
//! tail to the expert cache.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::{LoadError, cuda_index, layout};
use crate::engine::saved_states::SavedStates;
use crate::ggml::BufferType;
use crate::kv::radix::RadixCache;
use crate::kv::{BlockId, BlockPool};
use crate::model::core::{Executor, KV_BLOCK};
use crate::residency::kv_vmm::{UnmapTimes, held_pieces, lend_range};

#[cfg(test)]
mod tests;

/// Remakes `exec`'s KV pools (empty, before anything is cached) with each CUDA stage's in a
/// [`kv_vmm_buft`] buffer. Tensor parallelism (`tp`) keeps its own pools, as do stages off a
/// CUDA GPU. Whether every stage's pool is in one now (what a lend needs).
pub(super) fn apply(
    exec: &mut Executor,
    layout: &layout::Layout,
    tp: bool,
) -> Result<bool, LoadError> {
    if tp {
        tracing::warn!("--kv-vmm: tensor parallelism keeps its own KV pools; ignored");
        return Ok(false);
    }
    let bufts = layout
        .stages
        .iter()
        .map(|(d, _)| d.and_then(cuda_index).map(kv_vmm_buft).transpose())
        .collect::<Result<Vec<_>, String>>()
        .map_err(|e| LoadError::Device(format!("--kv-vmm: {e}")))?;
    if bufts.iter().all(Option::is_none) {
        tracing::warn!("--kv-vmm: no stage on a CUDA GPU; ignored");
        return Ok(false);
    }
    let all = bufts.iter().all(Option::is_some);
    let names: Vec<String> = bufts.iter().flatten().map(|b| b.name()).collect();
    exec.set_kv_bufts(bufts);
    let n_blocks = exec.kv_blocks();
    exec.resize_kv(n_blocks)
        .map_err(|e| LoadError::Device(format!("--kv-vmm: cannot remake the KV pools: {e}")))?;
    tracing::info!(
        buffer_types = ?names,
        chunk_mib = crate::residency::kv_vmm::KV_VMM_CHUNK >> 20,
        "KV pools in reserved virtual ranges (--kv-vmm)"
    );
    Ok(all)
}

/// The lend of the pools' tails to the expert cache (`--kv-vmm-keep`, #814): blocks
/// `keep..n_blocks` of every stage's pool have no memory behind them (the cache was sized
/// with it) until a sequence needs one of them. Then [`Self::grow`] maps them all (the caller
/// lends the expert cache first, which frees that VRAM; under the bounded host tier, #37, a
/// long prompt's lend maps only the pieces its blocks need, and the VRAM left goes to its
/// passes), and once none of them is in use
/// again [`Self::shrink`] gives their memory back (the caller then restores the cache).
/// The block allocator hands out blocks below `keep` first
/// ([`crate::kv::BlockPool::with_fast`]), so the pool grows only when those run out.
///
/// #1196 (automatic): blocks past `keep` that cached prefixes and finished sequences
/// still hold when the tail goes back need not be evicted: [`Self::shrink`] with a
/// [`HostPlan`] keeps the pieces holding them in host memory, mapped where they were (the
/// blocks keep their addresses and contents), and the next [`Self::grow`] copies them back
/// into VRAM. The expert cache gets the same VRAM back either way.
pub(super) struct KvLend {
    /// Blocks always mapped.
    pub(super) keep: usize,
    /// Where the tail ends: the pool's blocks, or those in VRAM before a KV host tier's.
    pub(super) n_blocks: usize,
    /// A KV host tier follows the tail: what is cached on the tail moves there when it goes back
    /// ([`super::Worker::kv_tail_to_tier`]), and no host pieces keep it (#1196).
    pub(super) tiered: bool,
    /// Whether the blocks past `keep` are mapped now.
    pub(super) grown: bool,
    /// Per stage's GPU, `(CUDA index, bytes)`: what the blocks past `keep` take when mapped;
    /// a restore of the expert cache leaves that much of its lent slots without VRAM while
    /// they are ([`Executor::restore_experts_leaving`]).
    pub(super) leave: Vec<(usize, u64)>,
    /// Per cache tensor (stage by stage, as [`Executor::kv_block_tensors`] lists them): its
    /// lent pieces.
    tails: Vec<Tail>,
    /// The most host bytes the pieces holding blocks in use may take while the tail is lent
    /// ([`default_host_budget`]; 0 where the GPUs cannot map host memory: they are evicted).
    pub(super) host_budget: usize,
    /// [`Self::host_budget`] counted in what the process's lends may keep together: its host
    /// pieces are one pool, for both ranks of a GPU pair (`--tp 2`) and every replica
    /// (`--tp-replicas`).
    share: HostShare,
    /// Host bytes the pieces of the last shrink kept (0 while grown).
    pub(super) host_held: usize,
    /// Whether the GPUs can map host memory into the pools: then a grow with no VRAM left
    /// for a piece backs it with host memory instead of failing (#1216).
    host_ok: bool,
    /// The bounded host tier (#37): a grow maps only the pieces the blocks asked for need,
    /// and a later one maps more ([`Self::grow`]); `leave` is then what is mapped in VRAM.
    /// Else every grow maps the whole tail, and `leave` is all of it.
    partial: bool,
    /// Blocks below this have memory behind them in every pool: `keep` while the tail is
    /// lent, `n_blocks` once all of it is mapped (the block pool hands out none past it,
    /// [`crate::kv::BlockPool::set_slow_limit`]).
    pub(super) mapped: usize,
    /// Per stage: its GPU's CUDA index, the bytes its whole tail takes, and those mapped in
    /// VRAM now.
    stages: Vec<(Option<usize>, usize, usize)>,
    /// Per stage: `--keep-vram-free` on its GPU (discrete GPUs only, else 0; #1399), which a
    /// grow never maps the tail into ([`grow_bounds`]).
    vram_reserve: Vec<usize>,
    /// [`Self::dry`]: the pools keep all their memory; a shrink overwrites what it would have
    /// unmapped, the blocks listed here, and a grow zeroes them as new memory is.
    dry: Option<Vec<usize>>,
}

/// The VRAM a grow of the tail leaves free for a long prompt's step: `long`, what the lend set
/// aside, or `idle`, where no lend was needed. Of `long` nothing where each step is `cut` to what is
/// free ([`super::Worker::fit_big_step`]): the tail comes first there, and the step takes the rest. A
/// prompt step that reads KV from host memory took 14 to 65 s instead of 4 on one L40S.
pub(super) fn tail_reserve(cut: bool, long: usize, idle: Option<usize>) -> usize {
    let long = if cut { 0 } else { long };
    long.max(idle.unwrap_or(0))
}

/// Before a grow that maps `need` ([`KvLend::vram_need`]) and leaves `reserve` free: where the free
/// VRAM (`free`) is short of that on some GPU, the kept prompt steps' buffers go, which the next
/// step allocates again at the size that then fits. The last step of a long prompt held 10 GB on
/// one L40S when a second one came, and 2 GB of its KV went to host memory. The bytes freed.
pub(super) fn clear_steps(
    exec: &mut Executor,
    need: &[(usize, usize, usize)],
    reserve: usize,
    free: impl Fn(usize) -> Option<usize>,
) -> Result<usize, String> {
    let short = (need.iter().filter(|x| x.1 > 0)).any(|&(device, n, floor)| {
        free(device).is_some_and(|f| f < n.saturating_add(floor).saturating_add(reserve))
    });
    if !short {
        return Ok(0);
    }
    exec.drop_prompt_steps().map_err(|e| e.to_string())
}

/// The first device of `need` (`(CUDA index, bytes to map, --keep-vram-free)`) whose free VRAM
/// (`free`; unknown: none) cannot take its bytes beside its reserve, with those bytes and its
/// free VRAM (#1399). `None`: every one can, or needs nothing.
pub(super) fn floor_short(
    need: &[(usize, usize, usize)],
    free: impl Fn(usize) -> Option<usize>,
) -> Option<(usize, usize, usize)> {
    need.iter()
        .filter(|x| x.1 > 0 && x.2 > 0)
        .find_map(|&(device, n, floor)| {
            let f = free(device).unwrap_or(0);
            (f < n.saturating_add(floor)).then_some((device, n, f))
        })
}

/// Maps `items` in order with `map`, which returns what it mapped and the pieces it backed new
/// (for `undo`). When one fails, `undo` takes back the new pieces of those before it, the
/// latest first, and the error is returned (#1399): no partial grow is left mapped.
pub(super) fn remap_all<T: Copy, R, F>(
    items: &[T],
    mut map: impl FnMut(T) -> Result<(R, F), String>,
    mut undo: impl FnMut(T, &F),
) -> Result<Vec<R>, String> {
    let mut done: Vec<(R, F)> = Vec::with_capacity(items.len());
    for &item in items {
        match map(item) {
            Ok(x) => done.push(x),
            Err(e) => {
                for (&item, (_, fresh)) in items.iter().zip(&done).rev() {
                    undo(item, fresh);
                }
                return Err(e);
            }
        }
    }
    Ok(done.into_iter().map(|(r, _)| r).collect())
}

/// How a grow of the KV pools' tail on a stage maps its pieces (#1399): `(host_below, floor)`
/// for [`remap`]. Where the GPUs can map host memory (`host_ok`), a piece takes VRAM only while
/// the step buffers' `step_reserve` and the stage's `--keep-vram-free` (`vram_reserve`) stay free,
/// else it goes to host memory (`Some(0)`, both 0: VRAM until it fails, as before). Elsewhere
/// there is no fallback: a piece that would take the reserve fails the grow instead (`floor`;
/// 0: as before).
pub(super) fn grow_bounds(
    host_ok: bool,
    step_reserve: usize,
    vram_reserve: usize,
) -> (Option<usize>, usize) {
    if host_ok {
        (Some(step_reserve.saturating_add(vram_reserve)), 0)
    } else {
        (None, vram_reserve)
    }
}

/// Blocks below which every cache tensor of `tails` has memory once each one's pieces that
/// start below `blocks` blocks (`block` rows each) are mapped: per tensor, up to its first
/// piece that starts at or past that, or all of its `n_blocks` blocks when none does. At
/// least `blocks` (at most `n_blocks`); `n_blocks` with no tensors.
pub(super) fn covered_blocks(
    tails: &[Tail],
    blocks: usize,
    block: usize,
    n_blocks: usize,
) -> usize {
    let blocks = blocks.min(n_blocks);
    (tails.iter())
        .filter(|t| t.row > 0 && block > 0)
        .map(|t| {
            let upto = blocks * block * t.row;
            (t.pieces.iter().find(|p| p.0 >= upto)).map_or(n_blocks, |p| p.0 / (block * t.row))
        })
        .min()
        .unwrap_or(n_blocks)
        .clamp(blocks, n_blocks)
}

/// A cache tensor's lent pieces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Tail {
    /// Its row's bytes.
    pub(super) row: usize,
    /// `(offset from its start, bytes)`, ascending: the pieces a lend gives back.
    pub(super) pieces: Vec<(usize, usize)>,
}

/// What a shrink keeps in host memory (#1196): per cache tensor, the offsets of its pieces
/// that hold a block in use, and their bytes over all tensors.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct HostPlan {
    pub(super) offsets: Vec<Vec<usize>>,
    pub(super) bytes: usize,
}

/// The host budget (#1196), chosen at load with no flag: an eighth of the host memory
/// `available` at load, at most the `lent` bytes (the pools' whole tails; all of them on an
/// AC922).
pub(super) fn default_host_budget(lent: usize, available: u64) -> usize {
    lent.min(usize::try_from(available / 8).unwrap_or(usize::MAX))
}

/// The host budgets of the process's lends, summed: the most bytes of host pieces it may hold.
static HOST_SHARES: AtomicUsize = AtomicUsize::new(0);

/// One lend's host budget in `total` ([`HOST_SHARES`]) for as long as the lend lives.
pub(super) struct HostShare {
    bytes: usize,
    total: &'static AtomicUsize,
}

impl HostShare {
    pub(super) fn new(bytes: usize, total: &'static AtomicUsize) -> Self {
        total.fetch_add(bytes, Ordering::Relaxed);
        Self { bytes, total }
    }

    /// The most bytes of host pieces the process may hold now.
    pub(super) fn cap(&self) -> usize {
        self.total.load(Ordering::Relaxed)
    }
}

impl Drop for HostShare {
    fn drop(&mut self) {
        self.total.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// Tokens of the KV pool that keep VRAM under the bounded host expert tier (#37): the rest
/// is lent to the VRAM expert cache until the sequences hold more than this together.
pub(super) const KEEP_TIER: usize = 8192;

/// A return of the tail that takes this long logs where the time went ([`KvLend::shrink`]).
const SLOW_SHRINK: Duration = Duration::from_secs(1);

/// How long the bounded host tier's mapped tail waits, after the last decoding sequence on
/// it, while a cached chat still holds a block of it, before it is lent again: the next turn
/// of a long chat maps nothing (mapping it again lends and restores the whole expert cache,
/// most of a second before the first token).
pub(super) const TIER_HOLD: Duration = Duration::from_secs(300);

/// The tokens of a KV host tier the lend does not go beside by default: all of a given one's, none
/// of an automatic one's (`grows`), which follows the lent tail ([`tail_end`]).
pub(super) fn given_tier(host_tokens: usize, grows: bool) -> usize {
    if grows { 0 } else { host_tokens }
}

/// Where the lent tail of a cache of `n_blocks` blocks ends, and whether a KV host tier follows
/// it: at the cache's end, or beside an automatic tier (`grows`) at that of its `hbm_blocks` in
/// VRAM. `None`, no lend: a given tier, or one on only one of a pair's ranks (`one_tier`), as both
/// ranks lend their tails, up to the same block, or neither.
pub(super) fn tail_end(
    hbm_blocks: usize,
    n_blocks: usize,
    grows: bool,
    one_tier: bool,
) -> Option<(usize, bool)> {
    let tiered = grows && hbm_blocks < n_blocks;
    (!one_tier && (tiered || hbm_blocks == n_blocks)).then_some((hbm_blocks, tiered))
}

/// Whether the KV pool's tail is lent to the expert cache with no flag for the bounded host
/// tier (`tier`: this load has one): `--kv-vmm` / `--no-kv-vmm` not given (`asked`), the VRAM
/// expert cache (`cache`) on one stage, no tensor parallelism or second machine (`shared`),
/// no KV host tier (`host_tokens`) but an automatic one that grows, which the caller leaves out.
pub(super) fn tier_default(
    tier: bool,
    asked: Option<bool>,
    cache: bool,
    stages: usize,
    shared: bool,
    host_tokens: usize,
) -> bool {
    tier && asked.is_none() && cache && stages == 1 && !shared && host_tokens == 0
}

/// Whether the bounded host tier's mapped tail stays mapped though no decoding sequence
/// holds a block of it: a cached chat does (`in_use`) and one decoded on it less than
/// [`TIER_HOLD`] ago (`idle`). Nothing cached on it: it is lent again at once.
pub(super) fn tier_holds(tier: bool, in_use: bool, idle: Duration) -> bool {
    tier && in_use && idle < TIER_HOLD
}

/// Whether the tail stays mapped beside a KV host tier (`tiered`) for the chats cached on it
/// (`in_use`): as long as none writes (`decoding`). A next turn then starts in VRAM (0.4 s with
/// 104K tokens, not 1.4 to 1.8), and a short chat takes the VRAM back with its first step.
pub(super) fn waits_on_tail(tiered: bool, in_use: bool, decoding: usize) -> bool {
    tiered && in_use && decoding == 0
}

/// The most blocks from `keep` to `all` that `fits` takes; it takes fewer wherever it takes more.
fn most_blocks(keep: usize, all: usize, fits: impl Fn(usize) -> bool) -> usize {
    let (mut low, mut high) = (keep, all);
    while low < high {
        let mid = (low + high).div_ceil(2);
        match fits(mid) {
            true => low = mid,
            false => high = mid - 1,
        }
    }
    low
}

/// Where a tail mapped in parts up to `mapped` ends next: at `ahead`, with blocks for the replies
/// past those `needed`, or at most at `cap`. `None`: not worth a lend, as it is there already or
/// the cap leaves fewer than [`super::KV_REOPEN_LEAST`] of the blocks needed.
pub(super) fn map_to(mapped: usize, needed: usize, ahead: usize, cap: usize) -> Option<usize> {
    let to = ahead.min(cap);
    let worth = to >= needed || to >= mapped + super::KV_REOPEN_LEAST;
    (to > mapped && worth).then_some(to)
}

/// Whether a prompt leaves the mapped tail to the expert cache beside a KV host tier: none of its
/// cached blocks is there (`own`), and the `want` blocks it takes fit the `keep` kept ones.
pub(super) fn leaves_tail(own: usize, want: usize, keep: usize) -> bool {
    own == 0 && want <= keep
}

/// Whether the bounded host tier's lend makes room for `need` more blocks by evicting cached
/// chats rather than mapping more of the KV pools' tail (#1232): once part of the tail is
/// mapped (`grown`), when the blocks only cached chats hold (`cached`) and the `allocatable`
/// ones cover `need`. Cached chats then keep the mapped tail but never make it grow: on a
/// 4090, batches of new 4K prompts each mapped more of it for the last batch's cached
/// replies, until all of it was (1.4 GB of the expert cache) and C=4 decode fell from ~300
/// to ~160-230 tok/s. When the tail must grow anyway (the sequences need more than the
/// cached chats free) or nothing is mapped yet, nothing is evicted, as before: reading a
/// chat again costs seconds.
pub(super) fn tier_evicts(grown: bool, need: usize, allocatable: usize, cached: usize) -> bool {
    grown && need <= allocatable.saturating_add(cached)
}

/// The blocks the running sequences will still take for the bounded host tier's lend: per
/// sequence `(need, held)`, the blocks its whole length needs (prompt and `max_tokens`) and
/// those it holds. More than the kept blocks free: the KV pool's tail is mapped when the
/// sequence is admitted, not in the middle of its reply (the expert cache is lent and
/// restored around the mapping, most of a second).
pub(super) fn tier_blocks_ahead(seqs: impl Iterator<Item = (usize, usize)>) -> usize {
    seqs.map(|(need, held)| need.saturating_sub(held)).sum()
}

/// Decode steps a run must count before it decides the next load's lend ([`tier_chats_long`]).
pub(super) const TIER_USE_STEPS: u64 = 512;

/// Whether a run's chats were long for the bounded host tier's lend: of its `steps` decode
/// steps, more than half ran with more KV blocks in use (cached chats included) than the lend
/// keeps (`long`). `None` under [`TIER_USE_STEPS`] steps: too few to tell.
pub(super) fn tier_chats_long(long: u64, steps: u64) -> Option<bool> {
    (steps >= TIER_USE_STEPS).then_some(long * 2 > steps)
}

/// The file beside the routing heat file `heat` whose presence says the last run's chats were
/// long ([`tier_chats_long`]): the next load does not lend the tail.
pub(super) fn tier_long_file(heat: &std::path::Path) -> std::path::PathBuf {
    heat.with_extension("long-chats")
}

/// Counts, for the bounded host tier, a run's decode steps and those with more KV blocks in
/// use than the lend keeps; when dropped (the engine stops), writes or removes
/// [`tier_long_file`] for the next load. With the tail mapped, whole layers of the expert
/// cache are without part of their slots (decode 8% slower than with no lend, measured), so a
/// machine whose chats are long loads without the lend, and with it again once they are not.
#[derive(Debug, Default)]
pub(super) struct TierUse {
    /// `None`: nothing counted or written (no bounded host tier, a flag decided).
    pub(super) file: Option<std::path::PathBuf>,
    /// The pool's blocks, and how many the lend keeps.
    pub(super) total: u32,
    pub(super) keep: u32,
    pub(super) steps: u64,
    pub(super) long: u64,
}

impl TierUse {
    /// A loop turn with `decoding` sequences decoding and `free` of the pool's blocks free.
    pub(super) fn note(&mut self, decoding: usize, free: u32) {
        if self.file.is_none() || decoding == 0 {
            return;
        }
        self.steps += 1;
        self.long += u64::from(self.total.saturating_sub(free) > self.keep);
    }
}

impl Drop for TierUse {
    fn drop(&mut self) {
        let Some(file) = &self.file else { return };
        let Some(long) = tier_chats_long(self.long, self.steps) else {
            return;
        };
        let done = if long {
            file.parent()
                .map_or(Ok(()), std::fs::create_dir_all)
                .and_then(|()| std::fs::write(file, b""))
        } else {
            match std::fs::remove_file(file) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
                _ => Ok(()),
            }
        };
        match done {
            Ok(()) => tracing::info!(
                steps = self.steps,
                long_steps = self.long,
                lend_next = !long,
                "host expert tier: whether the next load lends the KV pool's tail to the \
                 expert cache follows this run's chats (long: more KV tokens in use than \
                 the lend keeps)"
            ),
            Err(e) => tracing::warn!(error = %e, "could not note this run's chat lengths"),
        }
    }
}

/// The pieces of `tails` that hold a block of `held` (ascending ids): what a shrink keeps.
pub(super) fn host_plan(tails: &[Tail], held: &[u32]) -> HostPlan {
    let mut bytes = 0;
    let offsets = tails
        .iter()
        .map(|t| {
            held_pieces(&t.pieces, t.row, KV_BLOCK, held)
                .into_iter()
                .map(|i| {
                    bytes += t.pieces[i].1;
                    t.pieces[i].0
                })
                .collect()
        })
        .collect();
    HostPlan { offsets, bytes }
}

/// The host copy for a shrink within `budget` bytes (#1196): plans it (`plan`) and, while it
/// takes more, evicts a holder of a block past the kept ones (`evict`, least recently used
/// first) and plans again. `None` when nothing is left to evict and it still takes more (the
/// shrink then evicts every holder, as without host memory).
pub(super) fn fit_host<S>(
    budget: usize,
    s: &mut S,
    mut plan: impl FnMut(&mut S) -> HostPlan,
    mut evict: impl FnMut(&mut S) -> bool,
) -> Option<HostPlan> {
    loop {
        let p = plan(s);
        if p.bytes <= budget {
            return Some(p);
        }
        if !evict(s) {
            return None;
        }
    }
}

/// How many of `n` blocks to move to the tail before a shrink (#1451): all of them when their
/// host copy (`bytes` of the first so many, with what is there already) fits `budget`, else
/// half as many until it does.
pub(super) fn movable(mut n: usize, budget: usize, bytes: impl Fn(usize) -> usize) -> usize {
    while n > 0 && bytes(n) > budget {
        n /= 2;
    }
    n
}

/// One eviction for [`fit_host`]: drops a holder of a block from `first` on. The least
/// recently used radix entry holding one (or under one); else every saved state whose tail
/// block is one (a chat resumes from it only with its full blocks, which go first); else a
/// warm sequence (`warm`: the least recently finished one holding such a block; false when
/// none does). False when nothing held such a block.
pub(super) fn evict_tail_holder(
    pool: &mut BlockPool,
    radix: Option<&mut RadixCache>,
    saved: &mut SavedStates,
    first: u32,
    warm: impl FnOnce(&mut BlockPool) -> bool,
) -> bool {
    if radix.is_some_and(|r| r.evict_lru_from(pool, first)) {
        return true;
    }
    let tails = saved.drop_tails_from(BlockId(first));
    for &b in &tails {
        pool.decref(b);
    }
    !tails.is_empty() || warm(pool)
}

/// Sets every byte of `blocks` in the stages' pools to `value`.
fn dry_fill(exec: &Executor, blocks: &[usize], value: u8) {
    for t in exec.kv_block_tensors().into_iter().flatten() {
        let bytes = KV_BLOCK * t.nb()[1];
        for b in blocks {
            t.memset(b * bytes, bytes, value);
        }
    }
}

impl KvLend {
    /// The lend's bookkeeping alone, for tests without a GPU ([`super::LmConfig::kv_lend_dry`]):
    /// blocks `keep..n_blocks` stay in the pools' memory, but the block pool hands them out as
    /// under a real lend, and a shrink fills those no host piece keeps with NaNs, so a read of
    /// one shows. A piece is one block; every held block fits the host budget. `None` when
    /// `keep` covers the pool.
    pub(super) fn dry(exec: &Executor, keep: usize, n_blocks: usize, tiered: bool) -> Option<Self> {
        if keep >= n_blocks {
            return None;
        }
        let mut lend = Self {
            keep,
            n_blocks,
            tiered,
            grown: true,
            leave: Vec::new(),
            tails: vec![Tail {
                row: 1,
                pieces: (keep..n_blocks).map(|b| (b * KV_BLOCK, KV_BLOCK)).collect(),
            }],
            host_budget: usize::MAX,
            host_held: 0,
            host_ok: true,
            // As beside an automatic host tier.
            partial: tiered,
            mapped: n_blocks,
            stages: Vec::new(),
            vram_reserve: Vec::new(),
            // Its pools keep their memory: no host pieces.
            share: HostShare::new(0, &HOST_SHARES),
            dry: Some(Vec::new()),
        };
        lend.dry_unmap(exec, None);
        Some(lend)
    }

    /// [`Self::unmap`] of a [`Self::dry`] lend.
    fn dry_unmap(&mut self, exec: &Executor, host: Option<&HostPlan>) {
        self.grown = false;
        self.mapped = self.keep;
        let kept = host.and_then(|h| h.offsets.first()).map_or(&[][..], |o| o);
        let gone: Vec<usize> = (self.keep..self.n_blocks)
            .filter(|b| !kept.contains(&(b * KV_BLOCK)))
            .collect();
        dry_fill(exec, &gone, 0xff);
        self.dry = Some(gone);
    }

    /// Gives back the memory of every stage's blocks past `keep` (of `n_blocks`) at load,
    /// before the expert cache is sized. Per stage: the bytes given back. `None` when nothing
    /// would be (`keep` covers the pool, or the pools are not `--kv-vmm` ones).
    /// The host budget is [`default_host_budget`] (0 where the GPUs cannot map host memory
    /// into the pools).
    ///
    /// `partial` (the bounded host tier, #37): a sequence past `keep` maps only the pieces
    /// the blocks it needs are in ([`Self::grow`]).
    ///
    /// `tiered`: a KV host tier follows the `n_blocks` blocks ([`Self::tiered`]).
    pub(super) fn at_load(
        exec: &Executor,
        layout: &layout::Layout,
        keep: usize,
        (n_blocks, tiered): (usize, bool),
        partial: bool,
        keep_vram_free: usize,
    ) -> Result<Option<(Self, Vec<usize>)>, LoadError> {
        if keep >= n_blocks {
            return Ok(None);
        }
        let mut lend = Self {
            keep,
            n_blocks,
            tiered,
            grown: true,
            leave: Vec::new(),
            tails: Vec::new(),
            host_budget: 0,
            share: HostShare::new(0, &HOST_SHARES),
            host_held: 0,
            host_ok: false,
            partial,
            mapped: n_blocks,
            stages: Vec::new(),
            vram_reserve: (layout.stages.iter())
                .map(|(d, _)| d.map_or(0, |d| super::reserve_on(d.kind(), keep_vram_free)))
                .collect(),
            dry: None,
        };
        let (bytes, tails, _) = lend
            .unmap(exec, None)
            .map_err(|e| LoadError::Device(format!("--kv-vmm-keep: {e}")))?;
        if bytes.iter().sum::<usize>() == 0 {
            return Ok(None);
        }
        lend.tails = tails;
        let host_ok = exec.kv_block_tensors().into_iter().flatten().all(host_ok);
        let available = crate::residency::lookup_table::MemInfo::read().available;
        let host_budget = default_host_budget(bytes.iter().sum(), available);
        lend.host_budget = if host_ok && !tiered { host_budget } else { 0 };
        lend.share = HostShare::new(lend.host_budget, &HOST_SHARES);
        lend.host_ok = host_ok;
        if host_budget > 0 && !host_ok && !tiered {
            tracing::warn!(
                "the GPUs cannot map host memory into the KV pools; cached chats past the kept \
                 tokens are evicted when the tail goes back to the expert cache"
            );
        }
        lend.stages = (layout.stages.iter().zip(&bytes))
            .map(|((d, _), &b)| (d.and_then(cuda_index), b, 0))
            .collect();
        lend.leave = lend.leave_now();
        if tiered {
            tracing::info!(
                device_tokens = n_blocks * KV_BLOCK,
                vram_tokens = keep * KV_BLOCK,
                lent_mib = ?bytes.iter().map(|b| b >> 20).collect::<Vec<_>>(),
                "KV cache: of each GPU's device_tokens the first vram_tokens stay in VRAM; the rest \
                 (lent_mib a GPU) serves the expert cache until a sequence needs it; when it goes \
                 back, the chats cached on it move to the KV host tier"
            );
        } else if partial {
            tracing::info!(
                pool_tokens = n_blocks * KV_BLOCK,
                vram_tokens = keep * KV_BLOCK,
                lent_mib = ?bytes.iter().map(|b| b >> 20).collect::<Vec<_>>(),
                host_mib = lend.host_budget >> 20,
                "KV cache: each GPU's pool keeps its first vram_tokens in VRAM; the rest (lent_mib \
                 a GPU) serves the expert cache, and the sequences past vram_tokens take back \
                 only the 4 MiB pieces of it they need (the expert cache keeps the rest); when \
                 it goes back, the chats cached on it move to host memory (up to host_mib in \
                 all) and come back to VRAM when resumed"
            );
        } else {
            tracing::info!(
                pool_tokens = n_blocks * KV_BLOCK,
                vram_tokens = keep * KV_BLOCK,
                lent_mib = ?bytes.iter().map(|b| b >> 20).collect::<Vec<_>>(),
                host_mib = lend.host_budget >> 20,
                "KV cache: each GPU's pool keeps its first vram_tokens in VRAM; the rest (lent_mib \
                 a GPU) serves the expert cache until a sequence needs it; when it goes back, the \
                 chats cached on it move to host memory (up to host_mib in all) and come back to \
                 VRAM when resumed"
            );
        }
        Ok(Some((lend, bytes)))
    }

    /// What a restore of the expert cache leaves without VRAM for the tail while it is
    /// mapped: per stage's CUDA GPU, all of its tail, or (`partial`) what is mapped in VRAM.
    fn leave_now(&self) -> Vec<(usize, u64)> {
        (self.stages.iter())
            .filter_map(|&(cuda, all, vram)| {
                Some((cuda?, if self.partial { vram } else { all } as u64))
            })
            .filter(|&(_, b)| b > 0)
            .collect()
    }

    /// What two ranks that lend the same tail have in common: the blocks kept, and whether a grow
    /// may map part of the rest.
    pub(super) fn shape(&self) -> (usize, bool) {
        (self.keep, self.partial)
    }

    /// The blocks in system memory whose index keys still find VRAM beside the mapped tail: those
    /// its chats move to when it goes, and `more`.
    pub(super) fn key_blocks(&self, more: usize) -> usize {
        self.n_blocks - self.keep + more
    }

    /// Whether every block of the pools has memory behind it (no grow maps more).
    pub(super) fn full(&self) -> bool {
        self.grown && self.mapped >= self.n_blocks
    }

    /// The tail's VRAM bytes not mapped now while part of it is (`partial`): what the VRAM a
    /// lend leaves free has more than with all of it mapped. 0 while none of it is mapped.
    pub(super) fn unmapped_vram(&self) -> usize {
        if !self.partial || !self.grown {
            return 0;
        }
        (self.stages.iter())
            .map(|&(_, all, vram)| all.saturating_sub(vram))
            .sum()
    }

    /// The host copy a shrink would keep for blocks `held` (ascending, all past `keep`).
    pub(super) fn host_plan(&self, held: &[u32]) -> HostPlan {
        host_plan(&self.tails, held)
    }

    /// Unmaps every stage's blocks past `keep`, keeping `host`'s pieces in host memory. Per
    /// stage: the VRAM bytes given back; per tensor: its lent pieces; and where the time went.
    fn unmap(
        &mut self,
        exec: &Executor,
        host: Option<&HostPlan>,
    ) -> Result<(Vec<usize>, Vec<Tail>, UnmapTimes), String> {
        if self.dry.is_some() {
            self.dry_unmap(exec, host);
            return Ok((Vec::new(), Vec::new(), UnmapTimes::default()));
        }
        // Even if a piece fails: the next grow maps whatever is unmapped, and the block pool
        // hands out nothing past `keep` until then.
        self.grown = false;
        self.mapped = self.keep;
        for s in &mut self.stages {
            s.2 = 0;
        }
        let mut tails = Vec::new();
        let mut times = UnmapTimes::default();
        let mut k = 0;
        let mut bytes = Vec::new();
        for tensors in exec.kv_block_tensors() {
            let mut sum = 0;
            for t in tensors {
                let row = t.nb()[1];
                let (from, to) = lend_range(row, KV_BLOCK, self.keep, self.n_blocks);
                let keep = host
                    .and_then(|h| h.offsets.get(k))
                    .map_or(&[][..], |o| &o[..]);
                let (pieces, took) = unmap(t, from, to, keep, self.share.cap())?;
                times.add(&took);
                sum += pieces.iter().map(|p| p.1).sum::<usize>();
                tails.push(Tail { row, pieces });
                k += 1;
            }
            bytes.push(sum);
        }
        self.grown = false;
        self.leave = self.leave_now();
        Ok((bytes, tails, times))
    }

    /// The blocks a [`Self::grow`] asked for `blocks` maps up to.
    fn grow_to(&self, blocks: usize) -> usize {
        if self.partial {
            blocks.clamp(self.keep, self.n_blocks)
        } else {
            self.n_blocks
        }
    }

    /// Per CUDA device, the VRAM a [`Self::grow`] to `blocks` maps new and its
    /// `--keep-vram-free` ([`floor_short`]).
    fn vram_need(&self, exec: &Executor, blocks: usize) -> Vec<(usize, usize, usize)> {
        let blocks = self.grow_to(blocks);
        let mut need: Vec<(usize, usize, usize)> = Vec::new();
        for (s, tensors) in exec.kv_block_tensors().into_iter().enumerate() {
            let floor = self.vram_reserve.get(s).copied().unwrap_or(0);
            let Some(device) = self.stages.get(s).and_then(|st| st.0) else {
                continue;
            };
            let n = (tensors.into_iter())
                .map(|t| unbacked(t, upto(t, blocks, self.n_blocks)))
                .sum::<usize>();
            match need.iter_mut().find(|x| x.0 == device) {
                Some(x) => (x.1, x.2) = (x.1 + n, x.2.max(floor)),
                None => need.push((device, n, floor)),
            }
        }
        need
    }

    /// The blocks a [`Self::grow`] may map up to for the tail to take at most its `room` on each
    /// CUDA device ([`Executor::kv_tail_room`]).
    pub(super) fn blocks_within(&self, exec: &Executor, room: &[(usize, usize, usize)]) -> usize {
        let on = |d: usize| self.stages.iter().filter(move |s| s.0 == Some(d));
        let has = |d: usize| on(d).map(|s| s.2).sum::<usize>();
        // With the keys no more than the whole tail: a long prompt's steps have the rest.
        let all = |d: usize| on(d).map(|s| s.1).sum::<usize>();
        most_blocks(self.keep, self.n_blocks, |blocks| {
            (self.vram_need(exec, blocks).iter()).all(|&(d, n, _)| {
                (room.iter().find(|r| r.0 == d))
                    .is_none_or(|r| has(d) + n <= r.1.min(all(d).saturating_sub(r.2)))
            })
        })
    }

    /// Whether every GPU has the VRAM of a [`Self::grow`] to `blocks` free now, with `room` bytes
    /// and its `--keep-vram-free` still free after it: then the expert cache keeps all of its own.
    pub(super) fn fits_free(&self, exec: &Executor, blocks: usize, room: usize) -> bool {
        self.dry.is_none()
            && self.stages.iter().all(|s| s.0.is_some())
            && (self.vram_need(exec, blocks).iter())
                .all(|&(d, n, floor)| free_vram(d).is_some_and(|f| f >= n + floor + room))
    }

    /// [`clear_steps`] for a [`Self::grow`] to `blocks`, beside an automatic host tier.
    pub(super) fn make_way(
        &self,
        exec: &mut Executor,
        reserve: usize,
        blocks: usize,
    ) -> Result<(), String> {
        if !self.tiered || self.dry.is_some() {
            return Ok(());
        }
        let need = self.vram_need(exec, blocks);
        let freed = clear_steps(exec, &need, reserve, free_vram)?;
        if freed > 0 {
            tracing::debug!(
                mib = freed >> 20,
                "the last prompt steps' buffers freed for the KV pools' tail"
            );
        }
        Ok(())
    }

    /// Maps the blocks past `keep` again: zeroed, or with the bytes a shrink kept in host
    /// memory. Returns the bytes mapped into VRAM, of them those copied back from host
    /// memory, and the bytes left in (or mapped from) host memory because the GPU had no
    /// VRAM left for them (#1216: where the GPUs can map host memory, a piece goes there
    /// instead of failing the request; the blocks keep their address either way). No step
    /// may have been built over the blocks without memory yet. `reserve`: VRAM a piece must
    /// leave free to be mapped there rather than in host memory (a lent cache's long prompt
    /// step buffers); 0 maps as before wherever VRAM is not out. `--keep-vram-free` stays free
    /// beside it on discrete GPUs, or fails the grow where the GPUs cannot map host memory
    /// (#1399, [`grow_bounds`]).
    ///
    /// `blocks` (`partial`, #37): only the pieces that start below block `blocks` are mapped
    /// (those mapped before stay); [`Self::mapped`] is then the first block some tensor has
    /// no memory for. Called again with more, it maps more. Without `partial`, all of them.
    pub(super) fn grow(
        &mut self,
        exec: &Executor,
        reserve: usize,
        blocks: usize,
    ) -> Result<(usize, usize, usize), String> {
        let blocks = self.grow_to(blocks);
        if let Some(gone) = &mut self.dry {
            let (back, left) = gone.iter().partition(|&&b| b < blocks);
            *gone = left;
            dry_fill(exec, &Vec::from_iter(back), 0);
            (self.grown, self.mapped, self.host_held) = (true, blocks, 0);
            return Ok((0, 0, 0));
        }
        let n_blocks = self.n_blocks;
        let upto_of = |t: crate::ggml::Tensor<'_>| upto(t, blocks, n_blocks);
        // Where a grow has no host fallback, `--keep-vram-free` is checked for the whole grow
        // first (#1399): it fails before mapping anything rather than part way.
        if !self.host_ok && self.vram_reserve.iter().any(|&r| r > 0) {
            let need = self.vram_need(exec, blocks);
            if let Some((device, n, free)) = floor_short(&need, free_vram) {
                return Err(format!(
                    "no VRAM for the KV pools' tail beside --keep-vram-free on CUDA{device}: it \
                     needs {} MiB, {} MiB are free",
                    n >> 20,
                    free >> 20
                ));
            }
        }
        // Every tensor's pieces, stage by stage. A tensor that fails unmaps what the ones before
        // it mapped new in this grow (#1399), so a failed grow leaves no VRAM the lend does
        // not count; the bookkeeping below changes only once all of them are mapped.
        let mut items = Vec::new();
        for (s, tensors) in exec.kv_block_tensors().into_iter().enumerate() {
            let vram_reserve = self.vram_reserve.get(s).copied().unwrap_or(0);
            let (fallback, floor) = grow_bounds(self.host_ok, reserve, vram_reserve);
            items.extend(tensors.into_iter().map(|t| (s, t, fallback, floor)));
        }
        let done = remap_all(
            &items,
            |(_, t, fallback, floor)| remap(t, fallback, upto_of(t), floor),
            |(_, t, _, _), fresh| {
                if let Err(e) = undo(t, fresh) {
                    tracing::warn!(error = %e, "could not unmap a failed grow's KV pieces");
                }
            },
        )?;
        let (mut bytes, mut restored, mut host) = (0, 0, 0);
        for (&(s, ..), &(b, r, h)) in items.iter().zip(&done) {
            bytes += b;
            restored += r;
            host += h;
            if let Some(st) = self.stages.get_mut(s) {
                st.2 += b;
            }
        }
        self.mapped = if blocks >= self.n_blocks {
            self.n_blocks
        } else {
            covered_blocks(&self.tails, blocks, KV_BLOCK, self.n_blocks)
        };
        self.grown = true;
        self.host_held = 0;
        self.leave = self.leave_now();
        Ok((bytes, restored, host))
    }

    /// Counts none of the blocks past `keep` as mapped, whatever is: after a shrink that failed
    /// on this rank or another. The next [`Self::grow`] maps those that are not.
    pub(super) fn unsure(&mut self) {
        self.grown = false;
        self.mapped = self.keep;
        self.leave = self.leave_now();
    }

    /// Unmaps the blocks past `keep` again once no step runs: none of them may be in use but
    /// those in `host`'s pieces, which stay in host memory (#1196). Returns the VRAM bytes
    /// given back.
    pub(super) fn shrink(
        &mut self,
        exec: &mut Executor,
        host: Option<&HostPlan>,
    ) -> Result<usize, String> {
        let t = Instant::now();
        exec.quiesce().map_err(|e| e.to_string())?;
        let quiesce = t.elapsed();
        let (bytes, _, times) = self.unmap(exec, host)?;
        if t.elapsed() >= SLOW_SHRINK {
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            tracing::info!(
                devices = ?self.stages.iter().filter_map(|s| s.0).collect::<Vec<_>>(),
                ms = ms(t.elapsed()),
                steps_ms = ms(quiesce),
                gpu_ms = ms(times.gpu),
                pin_ms = ms(times.pin),
                pinned_mib = times.pinned >> 20,
                copy_ms = ms(times.copy),
                map_ms = ms(times.map),
                "a slow return of the KV pools' tail: the time went to the last steps and their \
                 expert cache work (steps_ms), to what the GPU still had queued (gpu_ms), to \
                 pinning new host memory (pin_ms), to copying the chats there (copy_ms) and to \
                 changing the mappings (map_ms)"
            );
        }
        self.host_held = host.map_or(0, |h| h.bytes);
        Ok(bytes.iter().sum())
    }
}

/// The bytes from cache tensor `t`'s start that `blocks` of `n_blocks` blocks take (all: no end).
fn upto(t: crate::ggml::Tensor<'_>, blocks: usize, n_blocks: usize) -> usize {
    if blocks >= n_blocks {
        usize::MAX
    } else {
        blocks * KV_BLOCK * t.nb()[1]
    }
}

#[cfg(feature = "cuda")]
fn unmap(
    t: crate::ggml::Tensor<'_>,
    from: usize,
    to: usize,
    host: &[usize],
    budget: usize,
) -> Result<(Vec<(usize, usize)>, UnmapTimes), String> {
    crate::residency::cuda::kv_vmm_unmap(t, from, to, host, budget)
}

#[cfg(not(feature = "cuda"))]
fn unmap(
    _: crate::ggml::Tensor<'_>,
    _: usize,
    _: usize,
    _: &[usize],
    _: usize,
) -> Result<(Vec<(usize, usize)>, UnmapTimes), String> {
    Ok(Default::default())
}

#[cfg(feature = "cuda")]
fn remap(
    t: crate::ggml::Tensor<'_>,
    host_below: Option<usize>,
    upto: usize,
    floor: usize,
) -> Result<((usize, usize, usize), Vec<usize>), String> {
    let r = crate::residency::cuda::kv_vmm_remap(t, host_below, upto, floor)?;
    Ok(((r.vram, r.restored, r.host), r.fresh))
}

#[cfg(feature = "cuda")]
fn undo(t: crate::ggml::Tensor<'_>, fresh: &[usize]) -> Result<(), String> {
    crate::residency::cuda::kv_vmm_undo(t, fresh)
}

#[cfg(not(feature = "cuda"))]
fn undo(_: crate::ggml::Tensor<'_>, _: &[usize]) -> Result<(), String> {
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn remap(
    _: crate::ggml::Tensor<'_>,
    _: Option<usize>,
    _: usize,
    _: usize,
) -> Result<((usize, usize, usize), Vec<usize>), String> {
    Ok(((0, 0, 0), Vec::new()))
}

#[cfg(feature = "cuda")]
fn host_ok(t: crate::ggml::Tensor<'_>) -> bool {
    crate::residency::cuda::kv_vmm_host_ok(t)
}

#[cfg(feature = "cuda")]
fn unbacked(t: crate::ggml::Tensor<'_>, upto: usize) -> usize {
    crate::residency::cuda::kv_vmm_unbacked(t, upto)
}

#[cfg(not(feature = "cuda"))]
fn unbacked(_: crate::ggml::Tensor<'_>, _: usize) -> usize {
    0
}

#[cfg(feature = "cuda")]
fn free_vram(device: usize) -> Option<usize> {
    crate::residency::cuda::free_vram(device).ok()
}

#[cfg(not(feature = "cuda"))]
fn free_vram(_: usize) -> Option<usize> {
    None
}

#[cfg(not(feature = "cuda"))]
fn host_ok(_: crate::ggml::Tensor<'_>) -> bool {
    false
}

#[cfg(feature = "cuda")]
fn kv_vmm_buft(device: usize) -> Result<BufferType, String> {
    crate::residency::cuda::kv_vmm_type(device)
}

#[cfg(not(feature = "cuda"))]
fn kv_vmm_buft(_: usize) -> Result<BufferType, String> {
    Err("needs CUDA".into())
}
