//! `--tp N --tp-per-gpu` (#691): tensor parallelism over the two GPUs of an NVLink pair, or over
//! two pairs (`--tp 4`, #1437), as ranks of this process instead of one ggml meta device. Each GPU loads its share of the
//! model ([`crate::tp_net::shard::view`]) into an executor of its own, with its own kept
//! graphs, fused ops and CUDA graphs per step shape, as one GPU alone would; the layers'
//! partial sums meet through the GPUs' all-reduce ([`crate::model::core::pair::sum`]).
//! Rank 0 serves and leads ([`crate::model::core::TpLead::pair`]), the others run its steps on
//! threads of their own: the ranks of tensor parallelism over machines ([`super::tp_node`]) with an
//! in-process link instead of the network.

use std::sync::{Arc, Mutex};

use super::{DeviceChoice, LmConfig, LmEngine, LoadError};
use crate::ggml::BufferType;
use crate::model::core::Attention;
use crate::model::core::pair::sum::{PairSum, RankMemory, SLOT_BYTES};
use crate::node::local::{LocalLink, LocalServe, local_link};

/// One rank of `--tp-per-gpu`, in its load's [`LmConfig::tp_pair`].
#[derive(Clone)]
pub struct TpPairRank {
    /// 0 (serves and leads) up to `ranks`.
    pub rank: usize,
    pub ranks: usize,
    /// The GPU this rank loads on (its index among the GPUs).
    pub cuda: usize,
    /// The all-reduce the ranks' graphs sum through.
    pub sum: Arc<PairSum>,
    /// The ranks' group in the process's KV host tier plan (all of them size from one budget,
    /// `super::host_tier::Ledger`).
    pub group: u64,
    ends: Arc<Mutex<Ends>>,
}

/// The ends of rank 0's control links, until each rank's load takes its own.
#[derive(Default)]
struct Ends {
    /// To ranks 1.. in order.
    lead: Option<Vec<LocalLink>>,
    /// Of ranks 1.. in order.
    serve: Vec<Option<LocalServe>>,
    /// The other ranks' threads, which rank 0's lead joins when it stops (so they free their
    /// GPUs' memory before the process exits).
    threads: Vec<std::thread::JoinHandle<()>>,
}

/// A rank's end of the control links: rank 0's links and the other ranks' threads, or another
/// rank's serving end.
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
    /// The ranks of `sum`, over GPUs `first..`.
    pub fn all(sum: Arc<PairSum>, first: usize) -> Vec<Self> {
        let ranks = sum.ranks();
        let (lead, serve): (Vec<_>, Vec<_>) = (1..ranks)
            .map(|_| local_link())
            .map(|(l, s)| (l, Some(s)))
            .unzip();
        let ends = Arc::new(Mutex::new(Ends {
            lead: Some(lead),
            serve,
            threads: Vec::new(),
        }));
        let group = super::host_tier::new_group();
        (0..ranks)
            .map(|rank| Self {
                rank,
                ranks,
                cuda: first + rank,
                sum: sum.clone(),
                group,
                ends: ends.clone(),
            })
            .collect()
    }

    /// This rank's end of the control links; `None` once taken.
    pub(super) fn take_end(&self) -> Option<End> {
        let mut ends = self.ends.lock().unwrap_or_else(|e| e.into_inner());
        match self.rank {
            0 => Some(End::Lead(
                ends.lead.take()?,
                std::mem::take(&mut ends.threads),
            )),
            r => ends.serve.get_mut(r - 1)?.take().map(End::Serve),
        }
    }

    /// Hands another rank's thread to rank 0's end.
    fn add_thread(&self, h: std::thread::JoinHandle<()>) {
        let mut ends = self.ends.lock().unwrap_or_else(|e| e.into_inner());
        ends.threads.push(h);
    }
}

fn err(e: impl std::fmt::Display) -> LoadError {
    LoadError::Device(format!("--tp-per-gpu: {e}"))
}

/// What `--tp-per-gpu` needs of `cfg` (before anything loads).
pub(super) fn check(cfg: &LmConfig) -> Result<(), LoadError> {
    if !RANKS.contains(&cfg.tp) {
        return Err(err(format!("needs --tp 2 or --tp 4 (got --tp {})", cfg.tp)));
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

/// How many ranks a model splits over (an all-reduce round a doubling,
/// [`crate::model::core::pair::sum`]).
const RANKS: [usize; 2] = [2, 4];

/// The architectures `--tp` runs as one rank per GPU without `--tp-per-gpu` asked for: the
/// meta device does not split them. A dense `qwen35` (Qwen3.8-27B, #1163) and Muse Glimmer
/// (#1437).
const RANK_ARCHS: [&str; 2] = ["qwen35", crate::model::muse::ARCH];

/// Whether `--tp` runs models of architecture `arch` as one rank per GPU.
pub(super) fn by_rank(arch: &str) -> bool {
    RANK_ARCHS.contains(&arch)
}

/// Whether `cfg` runs as ranks without `--tp-per-gpu` asked for ([`RANK_ARCHS`]).
pub(super) fn implied(cfg: &LmConfig) -> bool {
    RANKS.contains(&cfg.tp)
        && cfg.tp_pair.is_none()
        && cfg.tp_net.is_none()
        && cfg.model_path.is_file()
        && crate::gguf::GgufFile::open(&cfg.model_path)
            .is_ok_and(|g| g.architecture().as_deref().is_some_and(by_rank))
}

/// Each rank's config: its share of `cfg`, one GPU, the ranks' all-reduce. The sliding layers
/// in rings whatever the attention (the CPU gathers), as under the meta device.
pub(super) fn rank_configs(cfg: &LmConfig, sum: Arc<PairSum>, first: usize) -> Vec<LmConfig> {
    (TpPairRank::all(sum, first).into_iter())
        .map(|r| LmConfig {
            tp: 1,
            tp_per_gpu: false,
            tp_pair: Some(r),
            // The rank's GPU is `r.cuda` (see `layout`), not a group's first.
            first_gpu: 0,
            ring_gather: true,
            ..cfg.clone()
        })
        .collect()
}

/// Each rank's memory for the all-reduce, and the host memory every GPU reaches for the error
/// word. A rank's inbox of a round is in its own VRAM where its partner shares its NUMA node (an
/// NVLink pair of an AC922, which writes there directly), else in pinned host memory: GPUs of
/// two sockets have no NVLink between them.
fn memory(cfg: &LmConfig, first: usize) -> Result<(Vec<RankMemory>, BufferType), LoadError> {
    let n = cfg.tp;
    let rounds = n.ilog2() as usize;
    if cfg.device == DeviceChoice::Cpu {
        let cpu = crate::ggml::device_by_kind(crate::ggml::DeviceKind::Cpu)
            .ok_or_else(|| err("no CPU device"))?
            .buffer_type();
        let ranks = (0..n).map(|_| RankMemory {
            own: cpu,
            inbox: vec![cpu; rounds],
        });
        return Ok((ranks.collect(), cpu));
    }
    #[cfg(feature = "cuda")]
    {
        use crate::ggml::{DeviceKind, devices};
        let gpus: Vec<_> = devices()
            .into_iter()
            .filter(|d| d.kind() == DeviceKind::Gpu)
            .collect();
        if gpus.len() < first + n {
            return Err(err(format!(
                "GPUs {first} to {} asked for, {} found",
                first + n - 1,
                gpus.len()
            )));
        }
        let gpus = &gpus[first..first + n];
        let ids: Vec<usize> = (gpus.iter())
            .map(|&d| super::cuda_index(d).ok_or_else(|| err("the GPUs are not CUDA devices")))
            .collect::<Result<_, _>>()?;
        let node = |r: usize| crate::residency::cuda::caps(ids[r]).map(|c| c.host_numa_id);
        let host = gpus[0]
            .host_buffer_type()
            .ok_or_else(|| err("no pinned host memory"))?;
        let near = |r: usize, k: usize| k == 0 || node(r) == node(r ^ (1 << k));
        if (0..n).step_by(2).any(|r| node(r) != node(r + 1)) {
            return Err(err(
                "each pair of GPUs (the first two, the next two) must share a NUMA node",
            ));
        }
        let pairs: Vec<(usize, usize)> = (0..n)
            .flat_map(|r| (0..rounds).map(move |k| (r, r ^ (1 << k), k)))
            .filter(|&(r, p, k)| r < p && near(r, k))
            .map(|(r, p, _)| (ids[r], ids[p]))
            .collect();
        crate::model::core::pair::link::enable_peers(&pairs).map_err(err)?;
        let ranks = (0..n).map(|r| RankMemory {
            own: gpus[r].buffer_type(),
            inbox: (0..rounds)
                .map(|k| {
                    if near(r, k) {
                        gpus[r].buffer_type()
                    } else {
                        host
                    }
                })
                .collect(),
        });
        Ok((ranks.collect(), host))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = first;
        Err(err("needs a CUDA build (or --device cpu)"))
    }
}

/// Loads `cfg` (`--tp N --tp-per-gpu`) as `N` ranks: the ranks above 0 on threads of their own,
/// which answer rank 0's steps until it stops; rank 0 here, returned as the engine.
pub(super) fn load(cfg: LmConfig) -> Result<LmEngine, LoadError> {
    check(&cfg)?;
    // A `--tp-replicas` replica's GPUs start at its first.
    let first = cfg.first_gpu;
    let (ranks, status) = memory(&cfg, first)?;
    let sum = Arc::new(PairSum::new(&ranks, status, SLOT_BYTES)?);
    let mut cfgs = rank_configs(&cfg, sum, first).into_iter();
    tracing::info!(
        gpus = ?(first..first + cfg.tp).collect::<Vec<_>>(),
        slot_mib = SLOT_BYTES >> 20,
        "--tp-per-gpu: one rank per GPU, summing in NVLink pairs first"
    );
    let cfg0 = cfgs.next().expect("rank 0");
    let rank0 = cfg0.tp_pair.clone().expect("rank 0");
    for (rank, c) in (1..).zip(cfgs) {
        let h = std::thread::Builder::new()
            .name(format!("legion-tp-rank{rank}"))
            .spawn(move || {
                // Returns once rank 0 stops (or this rank cannot load: rank 0's load then
                // fails at its hello).
                if let Err(e) = LmEngine::load(c) {
                    tracing::warn!(rank, error = %e, "--tp-per-gpu: a rank stopped");
                }
            })
            .map_err(err)?;
        rank0.add_thread(h);
    }
    LmEngine::load(cfg0)
}

#[cfg(test)]
mod tests;
