//! `--tp 2 --tp-per-gpu` (#691): tensor parallelism over the two GPUs of an NVLink pair as two
//! ranks of this process instead of one ggml meta device. Each GPU loads its share of the
//! model ([`crate::tp_net::shard::view`]) into an executor of its own, with its own kept
//! graphs, fused ops and CUDA graphs per step shape, as one GPU alone would; the layers'
//! partial sums meet through the pair's NVLink all-reduce ([`crate::model::core::pair::sum`]).
//! Rank 0 serves and leads ([`crate::model::core::TpLead::pair`]), rank 1 runs its steps on a
//! thread of its own: the ranks of tensor parallelism over machines ([`super::tp_node`]) with an
//! in-process link instead of the network.
//!
//! `--tp 2 --gpus 4` (#1438) does the same over two NVLink pairs, each with half of the layers: a rank has
//! one GPU of each pair, a layer split of two stages over its share ([`TpPairRank::gpus`]). The
//! layers' sums stay inside a pair, each with an all-reduce of its own ([`PairSum::with_later`]);
//! between the pairs only the residual is handed on, by each rank to its own next GPU.

use std::sync::{Arc, Mutex};

pub(super) mod pool;

use super::{DeviceChoice, LmConfig, LmEngine, LoadError};
use crate::model::core::pair::sum::{PairSum, SLOT_BYTES};
use crate::model::core::{Attention, Executor};
use crate::node::local::{LocalLink, LocalServe, local_link};
use crate::residency::whole::HalfStacks;

/// One rank of `--tp-per-gpu`, in its load's [`LmConfig::tp_pair`].
#[derive(Clone)]
pub struct TpPairRank {
    /// 0 (serves and leads) or 1.
    pub rank: usize,
    /// The GPU this rank loads on (its index among the GPUs); over two pairs, its first one.
    pub cuda: usize,
    /// The all-reduce both ranks' graphs sum through, with one part per GPU pair.
    pub sum: Arc<PairSum>,
    /// The first layer of every stage after the first, as the rank that planned first cut them.
    cuts: Arc<Mutex<Option<Vec<usize>>>>,
    /// The pair's group in the process's KV host tier plan (both ranks size from one budget,
    /// `super::host_tier::Ledger`).
    pub group: u64,
    /// `--tp-prefill experts`: where each rank's halves of the experts are.
    pub(super) halves: Halves,
    /// Where the ranks agree on their KV pools' size.
    pub(super) pool: pool::PoolSize,
    ends: Arc<Mutex<Ends>>,
    /// The n-gram table both ranks read, once one of them has opened it.
    pub(super) table: Arc<Mutex<Option<SharedTable>>>,
}

/// A lookup table in host memory and what the load says of it: one copy serves both ranks.
pub(super) type SharedTable = (
    Arc<crate::residency::lookup_table::LookupTable>,
    super::report::NgramPlacement,
);

/// Where each rank's halves of the routed experts are, told by each once it has loaded
/// (`--tp-prefill experts`, [`crate::residency::whole`]). They stay there as long as steps run: the
/// ranks stop between steps, rank 1 first (rank 0 joins its thread).
#[derive(Clone, Default)]
pub(super) struct Halves(Arc<Mutex<[Option<HalfStacks>; 2]>>);

impl Halves {
    /// Rank `rank`'s, for the other rank on CUDA device `peer`.
    pub fn tell(&self, exec: &Executor, rank: usize, peer: usize) -> Result<(), String> {
        let mine = exec.half_stacks(peer)?;
        self.0.lock().unwrap_or_else(|e| e.into_inner())[rank] = Some(mine);
        Ok(())
    }

    /// Makes `exec`, rank `rank`, compute whole experts in prompts from the other rank's halves.
    pub fn join(&self, exec: &mut Executor, rank: usize) -> Result<(), String> {
        let peer = self.0.lock().unwrap_or_else(|e| e.into_inner())[1 - rank].take();
        let peer = peer.ok_or("the other rank did not say where its experts are")?;
        exec.set_whole_experts(rank, peer, crate::residency::STAGE_MIN_TOKENS)?;
        tracing::info!(
            rank,
            "--tp-prefill experts: long prompts compute half of the experts whole on each GPU"
        );
        Ok(())
    }
}

/// The two ends of the ranks' control link, until each rank's load takes its own.
#[derive(Default)]
struct Ends {
    lead: Option<LocalLink>,
    serve: Option<LocalServe>,
    /// Rank 1's thread, which rank 0's lead joins when it stops (so rank 1 frees its GPU
    /// memory before the process exits).
    rank1: Option<std::thread::JoinHandle<()>>,
}

/// A rank's end of the control link: rank 0's link to rank 1 and rank 1's thread, or rank 1's
/// serving end.
pub(super) enum End {
    Lead(LocalLink, Option<std::thread::JoinHandle<()>>),
    Serve(LocalServe),
}

impl std::fmt::Debug for TpPairRank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TpPairRank")
            .field("rank", &self.rank)
            .field("cuda", &self.cuda)
            .finish_non_exhaustive()
    }
}

impl TpPairRank {
    /// This rank's GPUs, one of each pair in the order of the layers.
    pub fn gpus(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.sum.pairs()).map(|p| self.cuda + 2 * p)
    }

    /// The other rank's GPUs, in the same order.
    pub fn other_gpus(&self) -> impl Iterator<Item = usize> + '_ {
        let other = self.cuda - self.rank + (1 - self.rank);
        (0..self.sum.pairs()).map(move |p| other + 2 * p)
    }

    /// The layer split of both ranks: `mine`, or what the other rank planned before. A layer on
    /// different pairs would be summed with another one.
    pub(super) fn same_cuts(&self, mine: Vec<usize>) -> Vec<usize> {
        let mut cuts = self.cuts.lock().unwrap_or_else(|e| e.into_inner());
        cuts.get_or_insert(mine).clone()
    }

    /// The two ranks, over GPUs `first` and `first + 1` and, with a `sum` of several pairs, the
    /// pairs after them.
    pub fn pair(sum: Arc<PairSum>, first: usize) -> [Self; 2] {
        let (lead, serve) = local_link();
        let ends = Arc::new(Mutex::new(Ends {
            lead: Some(lead),
            serve: Some(serve),
            rank1: None,
        }));
        let halves = Halves::default();
        let pool = pool::PoolSize::default();
        let group = super::host_tier::new_group();
        let table = Arc::new(Mutex::new(None));
        let cuts = Arc::new(Mutex::new(None));
        [0, 1].map(|rank| Self {
            rank,
            cuda: first + rank,
            sum: sum.clone(),
            group,
            halves: halves.clone(),
            pool: pool.clone(),
            ends: ends.clone(),
            table: table.clone(),
            cuts: cuts.clone(),
        })
    }

    /// This rank's end of the control link; `None` once taken.
    pub(super) fn take_end(&self) -> Option<End> {
        let mut ends = self.ends.lock().unwrap_or_else(|e| e.into_inner());
        match self.rank {
            0 => Some(End::Lead(ends.lead.take()?, ends.rank1.take())),
            _ => ends.serve.take().map(End::Serve),
        }
    }

    /// Hands rank 1's thread to rank 0's end.
    fn set_rank1(&self, h: std::thread::JoinHandle<()>) {
        self.ends.lock().unwrap_or_else(|e| e.into_inner()).rank1 = Some(h);
    }
}

fn err(e: impl std::fmt::Display) -> LoadError {
    LoadError::Device(format!("--tp-per-gpu: {e}"))
}

/// What `--tp-per-gpu` needs of `cfg` (before anything loads).
pub(super) fn check(cfg: &LmConfig) -> Result<(), LoadError> {
    if cfg.tp != 2 {
        return Err(err(format!("needs --tp 2 (got --tp {})", cfg.tp)));
    }
    if cfg.tp_net.is_some() {
        return Err(err("not with --tp-rank (tensor parallelism over machines)"));
    }
    if cfg.node.is_some() {
        return Err(err("not with --node-rank"));
    }
    if two_pairs(cfg) {
        check_two_pairs(cfg)?;
    } else if cfg.gpus > 1 || !cfg.layer_split.is_empty() {
        return Err(err(
            "not with --gpus or --layer-split (one GPU per rank), but for --gpus 4 with \
             Qwen3.8-Flash-Next",
        ));
    }
    if cfg.pair_tp || cfg.glm_parallel_decode {
        return Err(err("not with --pair-tp or --glm-parallel-decode"));
    }
    // Its shares are the ones `--tp-rank` copies (#1183), tried on a GPU pair with
    // Qwen3.8-Flash-Next only (#1467).
    if let Some(flag) = super::fp8_copy_flag(cfg)
        && !flash_next_checkpoint(&cfg.model_path)
    {
        return Err(err(format!(
            "not with {flag} (one GPU per layer, or one machine per rank with --tp-rank)"
        )));
    }
    // Each rank sizes its cache as one GPU does, for the paged kernels' small compute buffers:
    // gather attention's grow with the prompt (an 8K prompt at --ctx-size 40960 ran out of
    // memory on 16 GB V100s).
    if cfg.device != DeviceChoice::Cpu && cfg.attention == Attention::Gather {
        return Err(err("not with --attention gather (the ranks page)"));
    }
    Ok(())
}

/// Whether `cfg` asks for two GPU pairs with half of the layers each (`--tp 2 --gpus 4`).
pub(super) fn two_pairs(cfg: &LmConfig) -> bool {
    cfg.tp == 2 && cfg.gpus == 4
}

/// What `--tp 2 --gpus 4` needs of `cfg`.
fn check_two_pairs(cfg: &LmConfig) -> Result<(), LoadError> {
    let no = |what: &str| Err(err(format!("--tp 2 --gpus 4: {what}")));
    if !is_arch(cfg, &["qwen4exp"]) {
        return no("for a Qwen3.8-Flash-Next GGUF only (leave --gpus out)");
    }
    if cfg.layer_split.len() > 1 {
        return no("--layer-split takes one layer here, the first one of GPUs 2 and 3");
    }
    if cfg.first_gpu > 0 {
        return no("not with --tp-replicas");
    }
    if cfg.pipeline_groups > 1 || cfg.pipeline_mtp_split {
        return no("not with --pipeline-groups or --pipeline-mtp-split yet");
    }
    if cfg.spec.enabled() && !super::drafts_with_mtp_head(&cfg.spec) {
        return no("drafts with --spec mtp only");
    }
    // Both take a stage's number for its GPU's, and lend a GPU that the other rank is using.
    if cfg.residency.stage_peer {
        return no("not with --prefill-peer-stage");
    }
    if crate::model::core::expert_mv::peer::forced() == Some(true) {
        return no("not with --expert-peer-fetch");
    }
    Ok(())
}

/// Whether `cfg` runs as two ranks without `--tp-per-gpu` asked for: `--tp 2` on a GGUF of an
/// architecture the meta device does not split, dense `qwen35` (Qwen3.8-27B, #1163), `nemochonk`
/// (#1439), `qwen4exp` (Qwen4-35B-A3B, #1443) and Muse Glimmer (#1437), or on a safetensors
/// checkpoint of Qwen3.8-Flash-Next (#1467) or Muse Glimmer.
pub(super) fn implied(cfg: &LmConfig) -> bool {
    cfg.tp == 2
        && cfg.tp_pair.is_none()
        && cfg.tp_net.is_none()
        && (is_arch(
            cfg,
            &[
                "qwen35",
                crate::model::nemochonk::ARCH,
                "qwen4exp",
                crate::model::muse::ARCH,
            ],
        ) || flash_next_checkpoint(&cfg.model_path)
            || muse_checkpoint(&cfg.model_path))
}

/// Whether `path` is a safetensors checkpoint of Qwen3.8-Flash-Next (`qwen4exp`).
pub fn flash_next_checkpoint(path: &std::path::Path) -> bool {
    path.join("config.json").is_file()
        && crate::gguf::GgufFile::open(path)
            .is_ok_and(|g| g.architecture().as_deref() == Some("qwen4exp"))
}

/// Whether `path` is a safetensors checkpoint of Muse Glimmer (Meta's NVFP4 package).
pub fn muse_checkpoint(path: &std::path::Path) -> bool {
    path.join("config.json").is_file()
        && crate::gguf::GgufFile::open(path)
            .is_ok_and(|g| g.architecture().as_deref() == Some(crate::model::muse::ARCH))
}

/// Why `cfg`'s `--tp` cannot run its model: more than two GPUs of an architecture that sums
/// over a pair only, NemoChonk, `qwen4exp` and Muse Glimmer (`None`: it can, or the model is another).
pub(super) fn pair_only_refused(cfg: &LmConfig) -> Option<String> {
    let of = |arch: &str| cfg.tp > 2 && is_arch(cfg, &[arch]);
    let name = if of(crate::model::nemochonk::ARCH) {
        "NemoChonk"
    } else if of("qwen4exp") {
        "qwen4exp (Qwen4-35B-A3B)"
    } else if of(crate::model::muse::ARCH) || cfg.tp > 2 && muse_checkpoint(&cfg.model_path) {
        "Muse Glimmer"
    } else {
        return None;
    };
    let more = if of("qwen4exp") {
        "; for four GPUs, two NVLink pairs with half of the layers each: --tp 2 --gpus 4"
    } else {
        ""
    };
    Some(format!(
        "--tp {}: {name} runs tensor parallel over two GPUs only (--tp 2){more}",
        cfg.tp
    ))
}

/// Why `cfg` cannot run the `--tp-prefill` it asks for (`None`: it can, or asks for none).
pub(super) fn prefill_refused(cfg: &LmConfig) -> Option<String> {
    use super::TpPrefill;
    use crate::residency::ExpertMode;
    let (how, arch, name) = match cfg.tp_prefill {
        TpPrefill::Rows => return None,
        TpPrefill::Experts => ("experts", crate::model::nemochonk::ARCH, "NemoChonk"),
        TpPrefill::Tokens => ("tokens", "qwen4exp", "Qwen4-35B-A3B"),
    };
    let what = if !is_arch(cfg, &[arch]) {
        format!("is for {name} only")
    } else if cfg.tp != 2 && cfg.tp_pair.is_none() {
        "needs --tp 2".into()
    } else if cfg.tp_prefill == TpPrefill::Experts
        && cfg.device != DeviceChoice::Cpu
        && cfg.residency.mode != ExpertMode::Cache
    {
        "needs --experts cache".into()
    } else {
        return None;
    };
    Some(format!("--tp-prefill {how} {what}"))
}

/// Why `--tp-prefill tokens` cannot run where the GPUs' sums go through host memory (`over_host`): the
/// kernel there makes whole sums only.
fn shares_refused(cfg: &LmConfig, over_host: bool) -> Option<String> {
    (over_host && cfg.tp_prefill == super::TpPrefill::Tokens).then(|| {
        "--tp-prefill tokens needs two GPUs with peer access (NVLink, or PCIe where the machine \
         allows it): leave it out"
            .into()
    })
}

/// Whether `cfg`'s model is a GGUF file of one of `archs`.
pub(super) fn is_arch(cfg: &LmConfig, archs: &[&str]) -> bool {
    cfg.model_path.is_file()
        && crate::gguf::GgufFile::open(&cfg.model_path).is_ok_and(|g| {
            g.architecture()
                .is_some_and(|a| archs.contains(&a.as_str()))
        })
}

/// How many GPUs share each layer in this process's load: `--tp`, or 2 for a rank of a pair or of
/// several machines, whose own `tp` is 1 ([`rank_configs`]).
pub(super) fn degree(cfg: &LmConfig) -> usize {
    let rank = cfg.tp_pair.is_some() || cfg.tp_net.is_some();
    cfg.tp.max(if rank { 2 } else { 1 })
}

/// Each rank's config: its share of `cfg`, one GPU (of each pair), the pairs' all-reduce. The sliding layers
/// in rings whatever the attention (the CPU gathers), as under the meta device.
pub(super) fn rank_configs(cfg: &LmConfig, sum: Arc<PairSum>, first: usize) -> [LmConfig; 2] {
    TpPairRank::pair(sum, first)
        .map(|r| LmConfig {
            tp: 1,
            tp_per_gpu: false,
            tp_pair: Some(r),
            gpus: if two_pairs(cfg) { 2 } else { cfg.gpus },
            // The rank's GPU is `r.cuda` (see `layout`), not a group's first.
            first_gpu: 0,
            ring_gather: true,
            ..cfg.clone()
        })
        .map(whole_prompts)
}

/// A rank's `cfg` for `--tp-prefill experts`: its expert cache stages whole experts, and every
/// prompt that borrows it is a long one (a short prompt's lend promises the steps of an unlent
/// cache).
fn whole_prompts(mut cfg: LmConfig) -> LmConfig {
    if cfg.tp_prefill == super::TpPrefill::Experts {
        cfg.residency.whole_prompts = true;
        cfg.long_prompts.short_min_tokens = Some(0);
        cfg.long_prompts.short_image_tokens = Some(0);
    }
    cfg
}

/// The all-reduces of `cfg`'s GPU pairs from GPU `first` on ([`pair_sum`]), as one.
fn pair_sums(cfg: &LmConfig, first: usize) -> Result<PairSum, LoadError> {
    let sum = pair_sum(cfg, first)?;
    if !two_pairs(cfg) {
        return Ok(sum);
    }
    let later = pair_sum(cfg, first + 2)?;
    if sum.over_host() || later.over_host() {
        return Err(err(
            "--tp 2 --gpus 4 needs peer access between GPUs 0 and 1 and between 2 and 3",
        ));
    }
    Ok(sum.with_later(vec![later]))
}

/// The all-reduce of the GPUs `first` and `first + 1`: over NVLink or PCIe peer access where they
/// have it, else through pinned host memory (#1467).
fn pair_sum(cfg: &LmConfig, first: usize) -> Result<PairSum, LoadError> {
    if cfg.device == DeviceChoice::Cpu {
        let cpu = crate::ggml::device_by_kind(crate::ggml::DeviceKind::Cpu)
            .ok_or_else(|| err("no CPU device"))?
            .buffer_type();
        return Ok(PairSum::new([cpu, cpu], cpu, SLOT_BYTES)?);
    }
    #[cfg(feature = "cuda")]
    {
        use crate::ggml::{DeviceKind, devices};
        let gpus: Vec<_> = devices()
            .into_iter()
            .filter(|d| d.kind() == DeviceKind::Gpu)
            .collect();
        if gpus.len() < first + 2 {
            return Err(err(format!(
                "GPUs {first} and {} asked for, {} found",
                first + 1,
                gpus.len()
            )));
        }
        let pair = [gpus[first], gpus[first + 1]];
        let ids = pair.map(super::cuda_index);
        let (Some(a), Some(b)) = (ids[0], ids[1]) else {
            return Err(err("the pair's GPUs are not CUDA devices"));
        };
        let status = pair[0]
            .host_buffer_type()
            .ok_or_else(|| err("no pinned host memory"))?;
        let own = pair.map(|d| d.buffer_type());
        use crate::model::core::pair::link::{can_access, enable_peers};
        if can_access(a, b) && can_access(b, a) {
            enable_peers(&[(a, b)]).map_err(err)?;
            Ok(PairSum::new(own, status, SLOT_BYTES)?)
        } else {
            Ok(PairSum::through_host(own, status, SLOT_BYTES)?)
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = first;
        Err(err("needs a CUDA build (or --device cpu)"))
    }
}

/// Opens a rank's n-gram table with `open`, or takes the one the pair's other rank opened: in
/// host memory one copy serves both (Flash-Next's is 48 GiB, #1467). A table read from the disk
/// has a small cache and read-ahead of its own per rank.
pub(super) fn one_table(
    pair: Option<&Mutex<Option<SharedTable>>>,
    model: &mut crate::model::core::Model,
    open: impl FnOnce(
        &mut crate::model::core::Model,
    ) -> Result<Option<super::report::NgramPlacement>, LoadError>,
) -> Result<Option<super::report::NgramPlacement>, LoadError> {
    let Some(pair) = pair else {
        return open(model);
    };
    // Held while the first rank reads the table, so the other waits for it.
    let mut shared = pair.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((table, placement)) = &*shared {
        model.set_ngram_table(table.clone());
        tracing::info!("n-gram table: shared with the other rank");
        return Ok(Some(placement.clone()));
    }
    let placement = open(model)?;
    if let (Some(p), Some(table)) = (&placement, model.ngram_table_shared())
        && !table.reads_disk()
    {
        *shared = Some((table, p.clone()));
    }
    Ok(placement)
}

/// On rank 1's thread: a panic there stops the sums, so that rank 0 fails its step at once
/// instead of waiting for them.
struct AbortOnPanic(Arc<PairSum>);

impl Drop for AbortOnPanic {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.abort("rank 1 panicked");
        }
    }
}

/// Loads `cfg` (`--tp 2 --tp-per-gpu`) as two ranks: rank 1 on a thread of its own, which
/// answers rank 0's steps until rank 0 stops; rank 0 here, returned as the engine.
pub(super) fn load(cfg: LmConfig) -> Result<LmEngine, LoadError> {
    check(&cfg)?;
    // A `--tp-replicas` replica's pair starts at its first GPU.
    let first = cfg.first_gpu;
    let sum = Arc::new(pair_sums(&cfg, first)?);
    if let Some(why) = shares_refused(&cfg, sum.over_host()) {
        return Err(LoadError::Device(why));
    }
    let over = if sum.over_host() {
        "pinned host memory (no peer access between the GPUs)"
    } else {
        "peer access"
    };
    let [cfg0, cfg1] = rank_configs(&cfg, sum, first);
    let rank0 = cfg0.tp_pair.clone().expect("rank 0");
    tracing::info!(
        rank0 = ?rank0.gpus().collect::<Vec<_>>(),
        rank1 = ?rank0.other_gpus().collect::<Vec<_>>(),
        slot_mib = SLOT_BYTES >> 20,
        over,
        "--tp-per-gpu: two ranks and their GPUs"
    );
    let guard = AbortOnPanic(rank0.sum.clone());
    let _loading = rank0.pool.loading(0);
    let loading1 = rank0.pool.loading(1);
    let rank1 = std::thread::Builder::new()
        .name("legion-tp-rank1".into())
        .spawn(move || {
            let guard = guard;
            let _loading = loading1;
            // Returns once rank 0 stops (or rank 1 cannot load: rank 0's load then fails at
            // its hello).
            if let Err(e) = LmEngine::load(cfg1) {
                if !guard.0.failed() && e.to_string().ends_with(super::tp_node::LEAD_STOPPED) {
                    tracing::info!("--tp-per-gpu: rank 1 stopped with rank 0");
                } else {
                    tracing::warn!(error = %e, "--tp-per-gpu: rank 1 stopped");
                }
            }
        })
        .map_err(err)?;
    rank0.set_rank1(rank1);
    LmEngine::load(cfg0)
}

#[cfg(test)]
mod tests;
