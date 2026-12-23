//! `--tp 2 --tp-per-gpu` (#691): tensor parallelism over an NVLink pair as two
//! ranks of this process instead of one ggml meta device. Each GPU loads its share of the
//! model ([`crate::tp_net::shard::view`]) into an executor of its own, with its own kept
//! graphs, fused ops and CUDA graphs per step shape, as one GPU alone would; the layers'
//! partial sums meet through the pair's NVLink all-reduce ([`crate::model::core::pair::sum`]).
//! Rank 0 serves and leads ([`crate::model::core::TpLead::pair`]), rank 1 runs its steps on a
//! thread of its own: the ranks of tensor parallelism over machines ([`super::tp_node`]) with an
//! in-process link instead of the network. Planned runs can have up to seven followers.

use std::sync::{Arc, Mutex};

use super::{DeviceChoice, LmConfig, LmEngine, LoadError};
use crate::model::core::Attention;
use crate::model::core::pair::sum::{MAX_RANKS, PairSum, SLOT_BYTES};
use crate::node::local::{LocalLink, LocalServe, local_link};

/// One rank of `--tp-per-gpu`, in its load's [`LmConfig::tp_pair`].
#[derive(Clone)]
pub struct TpPairRank {
    /// Rank 0 serves and leads.
    pub rank: usize,
    /// The GPU this rank loads on (its index among the GPUs).
    pub cuda: usize,
    /// The all-reduce both ranks' graphs sum through.
    pub sum: Arc<PairSum>,
    /// The pair's group in the process's KV host tier plan (both ranks size from one budget,
    /// `super::host_tier::Ledger`).
    pub group: u64,
    end: Arc<Mutex<Option<End>>>,
}

pub(super) enum End {
    Lead(Vec<LocalLink>, Vec<std::thread::JoinHandle<()>>),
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
    fn all(sum: Arc<PairSum>, first: usize) -> Vec<Self> {
        let group = super::host_tier::new_group();
        let make = |rank, end| Self {
            rank,
            cuda: first + rank,
            sum: sum.clone(),
            group,
            end: Arc::new(Mutex::new(Some(end))),
        };
        let mut links = Vec::new();
        let mut ranks = Vec::new();
        for r in 1..sum.ranks() {
            let (mut link, serve) = local_link();
            if sum.ranks() > 2 {
                link.bound_waits();
            }
            links.push(link);
            ranks.push(make(r, End::Serve(serve)));
        }
        ranks.insert(0, make(0, End::Lead(links, Vec::new())));
        ranks
    }

    pub(super) fn take_end(&self) -> Option<End> {
        self.end.lock().unwrap().take()
    }
}

fn err(e: impl std::fmt::Display) -> LoadError {
    LoadError::Device(format!("--tp-per-gpu: {e}"))
}

/// What `--tp-per-gpu` needs of `cfg` (before anything loads).
pub(super) fn check(cfg: &LmConfig) -> Result<(), LoadError> {
    if cfg.tp_plan.is_some() {
        if !(2..=MAX_RANKS).contains(&cfg.tp) {
            return Err(err("--tp-plan run needs --tp 2 through 8"));
        }
        // A zero depth can still pick a default later in the load.
        let spec = &cfg.spec;
        if cfg.tp > 2
            && !super::drafts_with_mtp_head(spec)
            && (spec.kind != crate::spec::SpecKind::None
                || spec.model_drafter.is_some()
                || spec.token_drafter.is_some())
        {
            return Err(err(
                "--tp-plan run above two ranks does not support this drafter. Use --spec none or --tp 2",
            ));
        }
    } else if cfg.tp != 2 {
        return Err(err(format!("needs --tp 2 (got --tp {})", cfg.tp)));
    }
    if cfg.tp_net.is_some() {
        return Err(err("not with --tp-rank (tensor parallelism over machines)"));
    }
    if cfg.node.is_some() {
        return Err(err("not with --node-rank"));
    }
    if cfg.gpus > 1 || !cfg.layer_split.is_empty() {
        return Err(err("not with --gpus or --layer-split (one GPU per rank)"));
    }
    if cfg.pair_tp || cfg.glm_parallel_decode {
        return Err(err("not with --pair-tp or --glm-parallel-decode"));
    }
    // Each rank loads with --tp 1, where `--dense-fp8`'s own check would pass. Its shares are
    // the ones `--tp-rank` copies (#1183), but untried on a GPU pair.
    if cfg.dense_fp8 {
        return Err(err(
            "not with --dense-fp8 (one GPU per layer, or one machine per rank with --tp-rank)",
        ));
    }
    // Each rank sizes its cache as one GPU does, for the paged kernels' small compute buffers:
    // gather attention's grow with the prompt (an 8K prompt at --ctx-size 40960 ran out of
    // memory on 16 GB V100s).
    if cfg.device != DeviceChoice::Cpu && cfg.attention == Attention::Gather {
        return Err(err("not with --attention gather (the ranks page)"));
    }
    Ok(())
}

/// Architectures that use local ranks automatically.
const RANK_ARCHS: [&str; 4] = [
    "qwen4exp",
    "qwen35",
    crate::model::muse::ARCH,
    crate::model::nemochonk::ARCH,
];

/// Whether `--tp` runs models of architecture `arch` as one rank per GPU.
pub(super) fn by_rank(arch: &str) -> bool {
    RANK_ARCHS.contains(&arch)
}

/// The startup message when the model selects local ranks itself.
pub(super) fn implied(cfg: &LmConfig) -> Option<&'static str> {
    if cfg.tp != 2 || cfg.tp_pair.is_some() || cfg.tp_net.is_some() {
        return None;
    }
    match rank_arch(cfg)?.as_str() {
        "qwen35" => Some("--tp 2 on a dense qwen35 model: one rank per GPU (as --tp-per-gpu)"),
        arch if by_rank(arch) => Some("--tp 2 on this model: one rank per GPU (as --tp-per-gpu)"),
        // The meta device has no place for a vector after the sum.
        "gemma4" if cfg.control_vector.is_some() => {
            Some("--tp 2 with --control-vector on Gemma 4: one rank per GPU (as --tp-per-gpu)")
        }
        _ => None,
    }
}

pub(super) fn pair_only_refused(cfg: &LmConfig) -> Option<String> {
    if cfg.tp <= 2 || !cfg.model_path.is_file() {
        return None;
    }
    let g = crate::gguf::GgufFile::open(&cfg.model_path).ok()?;
    let name = match g.architecture()?.as_str() {
        crate::model::nemochonk::ARCH => "NemoChonk",
        "qwen4exp" => "qwen4exp",
        _ => return None,
    };
    Some(format!(
        "--tp {}: {name} runs tensor parallel over two GPUs only (--tp 2)",
        cfg.tp
    ))
}

/// Whether `cfg`'s model is a GGUF file of one of `archs`.
pub(super) fn is_arch(cfg: &LmConfig, archs: &[&str]) -> bool {
    rank_arch(cfg).is_some_and(|a| archs.contains(&a.as_str()))
}

fn rank_arch(cfg: &LmConfig) -> Option<String> {
    if !cfg.model_path.is_file() {
        return None;
    }
    let g = crate::gguf::GgufFile::open(&cfg.model_path).ok()?;
    g.architecture().filter(|a| {
        a != "qwen4exp" || crate::model_file::detect(g.path()) == crate::model_file::Format::Gguf
    })
}

/// Each rank's config: its share of `cfg`, one GPU, the pair's all-reduce. The sliding layers
/// in rings whatever the attention (the CPU gathers), as under the meta device.
pub(super) fn rank_configs(cfg: &LmConfig, sum: Arc<PairSum>, first: usize) -> Vec<LmConfig> {
    let ranks = TpPairRank::all(sum, first);
    let config = |r| LmConfig {
        tp: 1,
        tp_per_gpu: false,
        tp_pair: Some(r),
        // The rank's GPU is `r.cuda` (see `layout`), not a group's first.
        first_gpu: 0,
        ring_gather: true,
        ..cfg.clone()
    };
    ranks.into_iter().map(config).collect()
}

fn memory(cfg: &LmConfig, first: usize) -> Result<PairSum, LoadError> {
    let n = cfg.tp;
    if cfg.device == DeviceChoice::Cpu {
        let cpu = crate::ggml::device_by_kind(crate::ggml::DeviceKind::Cpu)
            .ok_or_else(|| err("no CPU device"))?
            .buffer_type();
        let slot = if n == 2 { SLOT_BYTES } else { 256 << 10 };
        let links = vec![cpu; 2 * (n - 1)];
        return Ok(PairSum::group(&vec![cpu; n], &links, cpu, slot)?);
    }
    #[cfg(feature = "cuda")]
    {
        use crate::ggml::{DeviceKind, devices};
        let gpus: Vec<_> = devices()
            .into_iter()
            .filter(|d| d.kind() == DeviceKind::Gpu)
            .collect();
        let group = gpus
            .get(first..first.saturating_add(n))
            .ok_or_else(|| err(format!("need {n} GPUs from {first}, found {}", gpus.len())))?;
        let id = |d| super::cuda_index(d).ok_or_else(|| err("needs CUDA devices"));
        let status = group[0]
            .host_buffer_type()
            .ok_or_else(|| err("no pinned host memory"))?;
        let own: Vec<_> = group.iter().map(|d| d.buffer_type()).collect();
        let mut links = Vec::new();
        for r in 1..n {
            use crate::model::core::pair::link::{can_access, enable_peers};
            let (a, b) = (id(group[0])?, id(group[r])?);
            if cfg.tp_plan.is_some() && !(can_access(a, b) && can_access(b, a)) {
                links.extend([status; 2]);
            } else {
                enable_peers(&[(a, b)]).map_err(err)?;
                links.extend([own[0], own[r]]);
            }
        }
        Ok(PairSum::group(&own, &links, status, SLOT_BYTES)?)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = first;
        Err(err("needs a CUDA build (or --device cpu)"))
    }
}

pub(super) fn load(cfg: LmConfig) -> Result<LmEngine, LoadError> {
    check(&cfg)?;
    let sum = Arc::new(memory(&cfg, cfg.first_gpu)?);
    load_ranks(cfg, sum)
}

struct Follower(Arc<PairSum>);

impl Drop for Follower {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.abort();
        }
    }
}

fn load_ranks(cfg: LmConfig, sum: Arc<PairSum>) -> Result<LmEngine, LoadError> {
    let first = cfg.first_gpu;
    let mut ranks = rank_configs(&cfg, sum, first).into_iter();
    let cfg0 = ranks.next().unwrap();
    if cfg.tp > 2 || cfg.tp_plan.is_some() {
        tracing::info!(ranks = cfg.tp, first, "--tp-plan run: local ranks");
    } else {
        tracing::info!(
            gpus = ?[first, first + 1],
            slot_mib = SLOT_BYTES >> 20,
            "--tp-per-gpu: two ranks, one per GPU, summing over NVLink"
        );
    }
    let rank0 = cfg0.tp_pair.as_ref().unwrap();
    for (r, c) in (1..).zip(ranks) {
        let h = std::thread::Builder::new()
            .name(format!("legion-tp-rank{r}"))
            .spawn(move || {
                let _follower = Follower(c.tp_pair.as_ref().unwrap().sum.clone());
                if let Err(e) = LmEngine::load(c) {
                    tracing::warn!(error = %e, "--tp-per-gpu: rank {r} stopped");
                }
            })
            .map_err(err)?;
        if let Some(End::Lead(_, threads)) = rank0.end.lock().unwrap().as_mut() {
            threads.push(h);
        }
    }
    LmEngine::load(cfg0)
}

#[cfg(test)]
mod tests;
