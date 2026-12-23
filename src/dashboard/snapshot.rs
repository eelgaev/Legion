//! The stats snapshot (`GET /v1/stats`, schema version [`VERSION`]): one JSON object with
//! everything the dashboard shows. Counters are cumulative (since the server started, or since
//! the hardware sampler started for the `gpus` counters), so a client turns two snapshots into
//! rates ([`Rates::between`]) and a missed snapshot loses nothing. Values a backend cannot
//! report are `null`, never a made-up number.

use serde::{Deserialize, Serialize};

/// The schema version; bumped when a field changes meaning or goes away (new fields do not).
pub const VERSION: u32 = 1;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub version: u32,
    /// Seconds since the server started.
    pub uptime_s: f64,
    /// Unix milliseconds when the snapshot was taken.
    pub time_ms: u64,
    pub header: Header,
    pub engine: EngineSnap,
    pub requests: Vec<RequestRow>,
    pub latency: Latency,
    /// The hardware sampler: whether it runs, and why not.
    pub hw: HwStatus,
    pub gpus: Vec<GpuSnap>,
    /// GPUs NVML sees on rank 0's host that the engine does not run on: the same tiles with
    /// their own counters and no Legion attribution. The web dims them under the engine's;
    /// the TUI leaves them out. Empty from a server that does not report them.
    #[serde(default)]
    pub host_gpus: Vec<GpuSnap>,
    /// Host RAM, one row per NUMA node where the host reports several, else one row for the
    /// whole machine: its size, what is free on it, and what Legion's load ledger pins there.
    /// Empty from a server that cannot read host memory.
    #[serde(default)]
    pub ram: Vec<RamNode>,
    /// The tensor-parallel exchange over the network (two machines), when there is one.
    pub network: Option<LinkSnap>,
    /// Tensor parallelism over machines (#1222): every rank's host and sampler, in rank order
    /// (empty otherwise). The other ranks' GPUs are in `gpus`, with their `rank`.
    #[serde(default)]
    pub ranks: Vec<RankSnap>,
    /// The engine's sequence slots (#1406): `--max-seqs` per engine, in `group` then `slot`
    /// order; empty from a server without them (then `requests` is all there is).
    #[serde(default)]
    pub slots: Vec<SlotSnap>,
}

/// One sequence slot: what holds it and its tokens.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SlotSnap {
    /// The engine it belongs to: the replica under `--tp-replicas`, else 0.
    pub group: u32,
    /// Its number within the group, 0 to `--max-seqs` - 1.
    pub slot: u32,
    /// `prefill`, `decode` (running), `warm` (finished, its cache kept for the next prompt
    /// sharing its tokens) or `free`.
    pub state: String,
    /// The request's number (the `requests` rows' `id`); a warm slot's is its last request's.
    /// `null` when free (or for a request the server did not number).
    pub request: Option<u64>,
    /// Tokens whose K/V the slot holds (of `header.ctx_size`).
    pub context_tokens: u32,
    /// The prompt's tokens and the tokens generated (a warm slot's last request's); `null`
    /// when free.
    pub prompt_tokens: Option<u32>,
    pub generated: Option<u32>,
    /// A running slot's request: its decode rate, time to first token and age, from its
    /// `requests` row (`null` before its first token, or when not running).
    pub tok_s: Option<f64>,
    pub ttft_ms: Option<u64>,
    /// Running: the request's age; warm: the time since it finished; `null` when free.
    pub age_ms: Option<u64>,
    /// The sliding-window ring and the KV-cache slot it holds, for models with them.
    pub ring: Option<u32>,
    pub kv_slot: Option<u32>,
}

/// One rank of tensor parallelism over machines.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RankSnap {
    pub rank: u32,
    /// Its host name (empty when it did not say).
    pub host: String,
    /// Its hardware sampler: whether it runs, and why not.
    pub hw: HwStatus,
}

/// What is served, and how.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Header {
    pub model: String,
    /// Read from the model's file or directory name (`Q4_K_XL`, `NVFP4`, ...), `null` when the
    /// name does not say.
    pub quant: Option<String>,
    pub gpus: u32,
    /// Tensor-parallel GPUs (0: not tensor parallel).
    pub tp: u32,
    /// Pipeline stages (one per GPU of a layer split).
    pub stages: u32,
    /// The devices the stages run on (`CUDA0: Tesla V100-SXM2-16GB`).
    pub devices: Vec<String>,
    pub ctx_size: u32,
    pub max_seqs: u32,
    /// `none`, `mtp`, `dflash`, `ngram`, ...
    pub spec: String,
    /// Max drafts per step (`--spec-k`), 0 without speculative decoding.
    pub spec_k: u32,
    /// The K and V types (`f16/f16`).
    pub kv_types: Option<String>,
    /// VRAM and host-tier KV capacity, in tokens.
    pub kv_device_tokens: u64,
    pub kv_host_tokens: u64,
    /// Where routed experts live (`device`, `host`, `cache`), `null` for dense models.
    pub expert_mode: Option<String>,
    /// `0.1.0 (abc1234, ggml 1a2b3c4, cuda on)`.
    pub version: String,
    /// The disk behind `--conv-disk` named on one line (`nvme0n1 Dell PM1725b ssd`), `None`
    /// where the tier is off or its directory has no block device under sysfs.
    #[serde(default)]
    pub conv_disk_desc: Option<String>,
    /// What Legion itself holds on each device, by part, in the `devices` order. The web
    /// splits each card's used VRAM with it; empty where the layout is unknown.
    #[serde(default)]
    pub vram_parts: Vec<VramParts>,
    /// Host memory the load pinned, per NUMA node (a `None` node: placed by first touch or
    /// the page cache, not bound). The web draws it against each node's totals.
    #[serde(default)]
    pub host_ledger: Vec<HostLedger>,
}

/// What Legion's VRAM on one device holds, in bytes. Every part the engine's own load
/// accounting knows; the web draws them as the segments of a card's used bar. A part the
/// stage does not have reads 0.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramParts {
    /// Loaded weights: converted tensors at their loaded size, the MTP head with the last stage.
    #[serde(default)]
    pub weights: u64,
    /// KV blocks plus the host tier's staging slots.
    #[serde(default)]
    pub kv: u64,
    /// Recurrent and speculative states, sliding-window rings.
    #[serde(default)]
    pub states: u64,
    /// Resident expert slots plus the staging long prompts borrow from them.
    #[serde(default)]
    pub experts: u64,
    /// The step compute buffers.
    #[serde(default)]
    pub compute: u64,
}

impl VramParts {
    /// All of it together: the bytes Legion holds on the device.
    pub fn total(&self) -> u64 {
        self.weights + self.kv + self.states + self.experts + self.compute
    }
}

/// The engine's counters ([`crate::engine::EngineStats`] plus the dashboard's own).
/// What Legion holds in host RAM, by use, in bytes: the load's own ledger (`report.host`),
/// mapped onto the five groups the panel draws. A group the load did not take reads 0.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RamParts {
    /// The pinned expert arena, plus experts mapped from the model file.
    pub experts: u64,
    /// The KV host tier's pinned blocks.
    pub kv: u64,
    /// Prefix caching's saved recurrent states.
    pub states: u64,
    /// Pinned weights every GPU reads, and other host weights.
    pub weights: u64,
    /// The pinned buffers a machine-to-machine tensor-parallel exchange sends from.
    pub tp: u64,
}

impl RamParts {
    pub fn total(&self) -> u64 {
        self.experts + self.kv + self.states + self.weights + self.tp
    }
}

/// The load ledger for one NUMA node (`None`: unbound).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostLedger {
    pub node: Option<u32>,
    pub parts: RamParts,
}

/// One host memory node as the panel draws it: the machine's own totals (sysfs per node,
/// `/proc/meminfo` for a single-node host) and Legion's share of them. `free` is `MemFree`
/// per node, `MemAvailable` for the whole host; `cache` (the page cache) reads 0 there,
/// because `MemAvailable` already counts it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RamNode {
    pub node: Option<u32>,
    pub total: u64,
    pub free: u64,
    pub cache: u64,
    pub legion: RamParts,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EngineSnap {
    pub running: u32,
    pub prefilling: u32,
    pub decoding: u32,
    pub waiting: u32,
    /// Age of the longest-waiting queued row (ms), `None` with an empty queue: the live half
    /// of what `recent requests` only shows after a row is done.
    #[serde(default)]
    pub waiting_oldest_ms: Option<f64>,
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub kv_blocks_used: u32,
    pub kv_blocks_total: u32,
    pub prefix_cache_hit_tokens: u64,
    pub expert_cache_hits: u64,
    pub expert_cache_misses: u64,
    pub expert_cache_slots: u32,
    pub expert_cache_layers: u32,
    /// The n-gram (or Engram) table's SSD tier: rows asked of its RAM row cache, those it held,
    /// and the rows its hot set pins now (`--ngram-ram SIZE`); 0 for the RAM tiers.
    #[serde(default)]
    pub ngram_rows: u64,
    #[serde(default)]
    pub ngram_cache_hits: u64,
    #[serde(default)]
    pub ngram_hot_rows: u64,
    /// Finished sequences kept warm for prefix caching (their slot, KV and ring stay; #1406);
    /// `null` from an engine without a slots view.
    #[serde(default)]
    pub warm: Option<u32>,
    /// The conversation cold tier (`--conv-disk`): what a revive gave back, and the tier's index
    /// against its cap. `None` when the tier is off; `/health` carries the same object.
    #[serde(default)]
    pub conv_tier: Option<ConvTierSnap>,
    pub spec: SpecSnap,
    /// Model bytes by kind of step (required traffic, not measured).
    pub prefill: PhaseBytes,
    pub decode: PhaseBytes,
    pub draft: PhaseBytes,
    /// Per pipeline stage (prefill + decode), when the layout has several.
    pub stages: Vec<PhaseBytes>,
    /// The engine thread's time per step by phase, cumulative while a dashboard is attached
    /// (empty for engines without it).
    pub step_phases: Vec<PhaseTime>,
    /// Steps counted in `step_phases`.
    pub steps: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpecSnap {
    pub drafted: u64,
    pub accepted: u64,
    pub steps: u64,
    /// The policy's mean draft depth in the last drafting step.
    pub mean_k: f64,
    /// Per draft position (0 = the first draft): `[drafted, accepted]`, counted while a
    /// dashboard is attached.
    pub by_position: Vec<[u64; 2]>,
}

/// One kind of step's model bytes (#391), cumulative.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PhaseBytes {
    /// Read from device memory (weights, resident experts, KV).
    pub device: u64,
    /// Over the host link (host experts read in place, staged copies, host-tier KV).
    pub link: u64,
    /// Of `link`, routed experts streamed or staged from the host.
    pub experts_streamed: u64,
    /// Of `link`, the KV host tier.
    pub kv_host: u64,
    pub seconds: f64,
    pub steps: u64,
}

impl PhaseBytes {
    pub fn add(&mut self, o: &PhaseBytes) {
        self.device += o.device;
        self.link += o.link;
        self.experts_streamed += o.experts_streamed;
        self.kv_host += o.kv_host;
        self.seconds += o.seconds;
        self.steps += o.steps;
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PhaseTime {
    pub name: String,
    pub us: u64,
}

/// One request the server is handling.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RequestRow {
    pub id: u64,
    /// `queued`, `prefill` or `decode`.
    pub state: String,
    /// `chat`, `completions`, `messages`, `responses` (or `other`).
    pub endpoint: String,
    /// `null` until the engine admitted the request.
    pub prompt_tokens: Option<u32>,
    /// Output events (text and reasoning pieces) so far.
    pub generated: u32,
    pub age_ms: u64,
    pub ttft_ms: Option<u64>,
    /// Generated over the time since the first output.
    pub tok_s: Option<f64>,
}

/// TTFT and inter-token latency over the last five minutes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Latency {
    pub ttft_p50_ms: Option<f64>,
    pub ttft_p95_ms: Option<f64>,
    pub ttft_samples: u64,
    pub itl_p50_ms: Option<f64>,
    pub itl_p95_ms: Option<f64>,
    pub itl_samples: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HwStatus {
    pub sampling: bool,
    /// Why there are no hardware counters (`NVML: ...`), when there are none.
    pub reason: Option<String>,
}

/// One GPU as NVML sees it, plus Legion's own traffic attributed to it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuSnap {
    /// NVML index (on its rank's machine).
    pub index: u32,
    /// The tensor-parallel rank whose machine has it (0: this server's own).
    #[serde(default)]
    pub rank: u32,
    pub name: String,
    /// The card's NUMA node (sysfs `numa_node`), where it answers: an AC922 numbers its two
    /// sockets 0 and 8, and a lane wants to know which cards share a socket with its memory.
    #[serde(default)]
    pub numa_node: Option<u32>,
    pub sm_busy_pct: Option<f64>,
    /// NVML memory utilization: the share of time device memory was read or written, not a
    /// share of its bandwidth.
    pub mem_busy_pct: Option<f64>,
    pub vram_used: Option<u64>,
    pub vram_total: Option<u64>,
    /// Legion's own allocation on this card, by part, `None` where the engine does not run on
    /// it or the layout says nothing.
    #[serde(default)]
    pub vram_parts: Option<VramParts>,
    pub power_w: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    /// One shared memory for the CPU and the GPU (GB10).
    pub unified: bool,
    /// The engine does not run on this card: it rides in `host_gpus` only, dimmed on the web.
    #[serde(default)]
    pub idle: bool,
    pub links: Vec<LinkSnap>,
    pub memory: MemorySnap,
    /// The hardware sampler's own clock (seconds since it started) when it last read this GPU:
    /// the measured link bytes were counted up to then, not up to `uptime_s`. `null` from a
    /// server before this field.
    #[serde(default)]
    pub sampled_s: Option<f64>,
}

impl GpuSnap {
    /// The GPU's key among every rank's: its rank and its NVML index.
    pub fn key(&self) -> u32 {
        (self.rank << 16) | self.index
    }

    /// `GPU0`, or `r1 GPU0` for another rank's.
    pub fn label(&self) -> String {
        if self.rank > 0 {
            format!("r{} GPU{}", self.rank, self.index)
        } else {
            format!("GPU{}", self.index)
        }
    }

    /// `G0`, or `r1G0` for another rank's.
    pub fn short_label(&self) -> String {
        if self.rank > 0 {
            format!("r{}G{}", self.rank, self.index)
        } else {
            format!("G{}", self.index)
        }
    }
}

/// Device-memory bandwidth: GPM's measured utilization and Legion's own bytes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MemorySnap {
    /// Peak bandwidth in GB/s (bus width x memory clock from NVML, or the known spec).
    pub peak_gb_s: Option<f64>,
    /// Where `peak_gb_s` comes from.
    pub peak_source: String,
    /// NVML GPM DRAM bandwidth utilization over the last sample, 0-100; `null` without GPM.
    pub gpm_dram_pct: Option<f64>,
    /// Legion's model bytes read from this device's memory, cumulative, and the step seconds.
    pub legion_bytes: u64,
    pub legion_seconds: f64,
}

/// What a link connects.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkKind {
    #[default]
    Pcie,
    /// NVLink to the host CPU (an AC922's POWER9).
    NvlinkCpu,
    /// NVLink to other GPUs (or an NVSwitch).
    NvlinkPeer,
    /// NVLink-C2C (Grace Hopper / Grace Blackwell, GB10).
    C2c,
    /// The tensor-parallel exchange between machines (TCP or RDMA).
    Network,
}

impl LinkKind {
    pub fn label(self) -> &'static str {
        match self {
            LinkKind::Pcie => "PCIe",
            LinkKind::NvlinkCpu => "NVLink CPU",
            LinkKind::NvlinkPeer => "NVLink peer",
            LinkKind::C2c => "C2C",
            LinkKind::Network => "TP net",
        }
    }
}

/// One link gauge's data: cumulative bytes each way, measured and Legion's own.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LinkSnap {
    pub kind: LinkKind,
    /// `PCIe 4.0 x16`, `3 links NVLink 2`, ...
    pub detail: String,
    /// Full scale per direction in GB/s, `null` when nothing tells.
    pub full_scale_gb_s: Option<f64>,
    /// Where the full scale comes from (`NVML max gen x width`, `known spec`, ...).
    pub scale_source: String,
    /// Measured bytes sent and received by the GPU (or the host for `network`), cumulative;
    /// `null` when no counter exists.
    pub tx_bytes: Option<f64>,
    pub rx_bytes: Option<f64>,
    /// Legion's own bytes over this link, cumulative (into the GPU / out of it).
    pub legion_rx_bytes: f64,
    pub legion_tx_bytes: f64,
}

/// The cold tier's row, one for `/health` and the dashboard: the producer is
/// [`crate::engine::lm::conv_tier::ConvTier::stats_snapshot`]. The counters are cumulative, so a
/// client turns two snapshots into rates like everywhere else; `held_bytes`, `cap_bytes` and
/// `state_cache_bytes` are gauges.
pub use crate::engine::lm::conv_tier::ConvTierSnap;

/// Rates between two snapshots.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rates {
    pub seconds: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    /// Draft tokens accepted per verify step, and tokens appended per verify step.
    pub accepted_per_step: Option<f64>,
    /// Tokens drafted per verify step.
    pub drafted_per_step: Option<f64>,
    pub expert_hit_rate: Option<f64>,
    /// Routed experts the steps read from the host (model bytes), GB per second of step time.
    pub expert_stream_gb_s: f64,
    pub prefix_hit_tok_s: f64,
    /// Per GPU, per link (same order as the snapshot): `(tx, rx, legion)` GB/s.
    pub links: Vec<Vec<LinkRate>>,
    pub network: Option<LinkRate>,
    /// Per GPU: measured and Legion's device-memory GB/s.
    pub memory: Vec<MemoryRate>,
    /// Per step phase, microseconds per step over the interval.
    pub step_us: Vec<(String, f64)>,
    /// The cold tier: disk reads per second a revive took back, and the host RAM its verified
    /// state cache holds now. `None` when the tier is off (or before its first snapshot pair).
    pub conv: Option<ConvRates>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ConvRates {
    /// Bytes per hydrate walk over the interval: what a revive actually got back, averaged over
    /// the walks that asked (the hit side of `chains_present` / `walks`).
    pub hydrate_bytes_per_walk: Option<f64>,
    /// Hydrated bytes per second.
    pub hydrate_gb_s: f64,
    /// State-cache hits per second over the disk reads they replaced.
    pub state_cache_hit_rate: Option<f64>,
    /// The gauge: host RAM the verified-state cache holds now, GiB.
    pub state_cache_gib: f64,
    /// The gauge: the index against its cap, 0-1+ (over 1 = trim is due).
    pub cap_frac: Option<f64>,
    /// Bytes the tier's disk read and wrote per second over the interval: the whole device's
    /// kernel counters (`/proc/diskstats`), so a neighbour writing the same disk shows up -
    /// which is the point, since the panel asks whether the tier's flush contends with the
    /// decode window.
    /// `None` while the disk has no good sample yet (no block device, no sysfs, or every
    /// counter read so far failed): the panel shows n/a rather than a rate over a false zero.
    pub disk_read_gb_s: Option<f64>,
    pub disk_write_gb_s: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LinkRate {
    pub tx_gb_s: Option<f64>,
    pub rx_gb_s: Option<f64>,
    /// Legion's own bytes both ways together, and each way: a GPU link's model bytes per
    /// second of step time, the TP exchange's frames per second.
    pub legion_gb_s: f64,
    pub legion_rx_gb_s: f64,
    pub legion_tx_gb_s: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MemoryRate {
    /// GPM DRAM utilization x peak.
    pub measured_gb_s: Option<f64>,
    /// Legion's device bytes over the step time.
    pub legion_gb_s: f64,
}

fn rate(now: f64, before: f64, seconds: f64) -> f64 {
    if seconds <= 0.0 {
        0.0
    } else {
        (now - before).max(0.0) / seconds
    }
}

/// A link's rates: the measured bytes over `seconds`, Legion's over `legion_seconds` (its bytes
/// are counted when a step ends, all at once, so they go over the time the steps took).
fn link_rate(
    cur: &LinkSnap,
    prev: Option<&LinkSnap>,
    seconds: f64,
    legion_seconds: f64,
) -> LinkRate {
    let gb = |now: Option<f64>, before: Option<f64>| match (now, before) {
        (Some(n), Some(b)) => Some(rate(n, b, seconds) / 1e9),
        // The first snapshot of a link: no rate yet.
        (Some(_), None) => Some(0.0),
        (None, _) => None,
    };
    let (ptx, prx, plrx, pltx) = prev.map_or((None, None, 0.0, 0.0), |p| {
        (p.tx_bytes, p.rx_bytes, p.legion_rx_bytes, p.legion_tx_bytes)
    });
    let (legion_rx, legion_tx) = if prev.is_some() {
        (
            rate(cur.legion_rx_bytes, plrx, legion_seconds) / 1e9,
            rate(cur.legion_tx_bytes, pltx, legion_seconds) / 1e9,
        )
    } else {
        (0.0, 0.0)
    };
    LinkRate {
        tx_gb_s: gb(cur.tx_bytes, ptx),
        rx_gb_s: gb(cur.rx_bytes, prx),
        legion_gb_s: legion_rx + legion_tx,
        legion_rx_gb_s: legion_rx,
        legion_tx_gb_s: legion_tx,
    }
}

impl Rates {
    /// The rates from `prev` to `cur` (`prev` older). Counters that went backwards (a restart
    /// or a sampler that started again) read 0.
    pub fn between(prev: &Snapshot, cur: &Snapshot) -> Rates {
        let seconds = (cur.uptime_s - prev.uptime_s).max(0.0);
        let (e, p) = (&cur.engine, &prev.engine);
        let prefill_tok_s = rate(e.prompt_tokens as f64, p.prompt_tokens as f64, seconds);
        let decode_tok_s = rate(
            e.generated_tokens as f64,
            p.generated_tokens as f64,
            seconds,
        );
        let d_steps = e.spec.steps.saturating_sub(p.spec.steps);
        let accepted_per_step = (d_steps > 0)
            .then(|| e.spec.accepted.saturating_sub(p.spec.accepted) as f64 / d_steps as f64);
        let drafted_per_step = (d_steps > 0)
            .then(|| e.spec.drafted.saturating_sub(p.spec.drafted) as f64 / d_steps as f64);
        let hits = e.expert_cache_hits.saturating_sub(p.expert_cache_hits);
        let misses = e.expert_cache_misses.saturating_sub(p.expert_cache_misses);
        let expert_hit_rate = (hits + misses > 0).then(|| hits as f64 / (hits + misses) as f64);
        let streamed = |s: &EngineSnap| {
            (s.prefill.experts_streamed + s.decode.experts_streamed + s.draft.experts_streamed)
                as f64
        };
        let step_s = |s: &EngineSnap| s.prefill.seconds + s.decode.seconds + s.draft.seconds;
        let expert_stream_gb_s = rate(streamed(e), streamed(p), step_s(e) - step_s(p)) / 1e9;
        let prefix_hit_tok_s = rate(
            e.prefix_cache_hit_tokens as f64,
            p.prefix_cache_hit_tokens as f64,
            seconds,
        );
        let links = cur
            .gpus
            .iter()
            .map(|g| {
                let pg = prev.gpus.iter().find(|x| x.key() == g.key());
                // The sampler runs on its own clock: between two snapshots it may have read the
                // counters twice or not at all.
                let sampled = match (g.sampled_s, pg.and_then(|pg| pg.sampled_s)) {
                    (Some(n), Some(b)) => n - b,
                    _ => seconds,
                };
                let stepped =
                    pg.map_or(0.0, |pg| g.memory.legion_seconds - pg.memory.legion_seconds);
                g.links
                    .iter()
                    .enumerate()
                    .map(|(i, l)| {
                        let pl = pg
                            .and_then(|pg| pg.links.get(i))
                            .filter(|pl| pl.kind == l.kind);
                        link_rate(l, pl, sampled, stepped)
                    })
                    .collect()
            })
            .collect();
        let network = cur
            .network
            .as_ref()
            .map(|n| link_rate(n, prev.network.as_ref(), seconds, seconds));
        let memory = cur
            .gpus
            .iter()
            .map(|g| {
                let pg = prev.gpus.iter().find(|x| x.key() == g.key());
                let m = &g.memory;
                let measured_gb_s = match (m.gpm_dram_pct, m.peak_gb_s) {
                    (Some(pct), Some(peak)) => Some(pct / 100.0 * peak),
                    _ => None,
                };
                let legion_gb_s = pg.map_or(0.0, |pg| {
                    let dt = m.legion_seconds - pg.memory.legion_seconds;
                    if dt > 0.0 {
                        m.legion_bytes.saturating_sub(pg.memory.legion_bytes) as f64 / dt / 1e9
                    } else {
                        0.0
                    }
                });
                MemoryRate {
                    measured_gb_s,
                    legion_gb_s,
                }
            })
            .collect();
        let d_phase_steps = e.steps.saturating_sub(p.steps);
        let step_us = e
            .step_phases
            .iter()
            .map(|ph| {
                let before = p
                    .step_phases
                    .iter()
                    .find(|x| x.name == ph.name)
                    .map_or(0, |x| x.us);
                let us = if d_phase_steps > 0 {
                    ph.us.saturating_sub(before) as f64 / d_phase_steps as f64
                } else {
                    0.0
                };
                (ph.name.clone(), us)
            })
            .collect();
        Rates {
            seconds,
            prefill_tok_s,
            decode_tok_s,
            accepted_per_step,
            drafted_per_step,
            expert_hit_rate,
            expert_stream_gb_s,
            prefix_hit_tok_s,
            links,
            network,
            memory,
            step_us,
            conv: e.conv_tier.map(|c| {
                // The first snapshot of the tier reports its gauges and zero rates, as a link
                // does: with no earlier tier to compare against, the current counters stand as
                // their own baseline, so a lifetime total never reads as one interval of traffic.
                let b = p.conv_tier.unwrap_or(c);
                let d_walks = c.walks.saturating_sub(b.walks);
                let d_hit = c.state_cache_hit.saturating_sub(b.state_cache_hit);
                let d_miss = c.state_cache_miss.saturating_sub(b.state_cache_miss);
                let d_bytes = c.bytes_hydrated.saturating_sub(b.bytes_hydrated);
                let d_dr = match (c.disk_read_bytes, b.disk_read_bytes) {
                    (Some(cur), Some(before)) => Some(cur.saturating_sub(before)),
                    (Some(cur), None) => Some(0), // the first good sample: its own baseline
                    _ => None,
                };
                let d_dw = match (c.disk_write_bytes, b.disk_write_bytes) {
                    (Some(cur), Some(before)) => Some(cur.saturating_sub(before)),
                    (Some(cur), None) => Some(0),
                    _ => None,
                };
                ConvRates {
                    disk_read_gb_s: d_dr.map(|d| rate(d as f64, 0.0, seconds) / 1e9),
                    disk_write_gb_s: d_dw.map(|d| rate(d as f64, 0.0, seconds) / 1e9),
                    hydrate_bytes_per_walk: (d_walks > 0).then(|| d_bytes as f64 / d_walks as f64),
                    hydrate_gb_s: rate(d_bytes as f64, 0.0, seconds) / 1e9,
                    state_cache_hit_rate: (d_hit + d_miss > 0)
                        .then(|| d_hit as f64 / (d_hit + d_miss) as f64),
                    state_cache_gib: c.state_cache_bytes as f64 / (1u64 << 30) as f64,
                    cap_frac: (c.cap_bytes > 0).then(|| c.held_bytes as f64 / c.cap_bytes as f64),
                }
            }),
        }
    }

    /// The rates to show at `cur`: [`Self::between`], and where nothing new was counted since
    /// `prev` the `last` ones (those shown at `prev`). A snapshot without a new sample has no
    /// link rate of its own, and one taken inside a long step has no step's bytes or times; both
    /// read 0 on their own, though the traffic and the step go on. Legion's figures drop to 0
    /// once nothing runs.
    pub fn after(last: Option<&Rates>, prev: &Snapshot, cur: &Snapshot) -> Rates {
        let mut r = Self::between(prev, cur);
        let Some(last) = last else { return r };
        let running = cur.engine.running > 0;
        for (gi, g) in cur.gpus.iter().enumerate() {
            let Some(pi) = prev.gpus.iter().position(|x| x.key() == g.key()) else {
                continue;
            };
            let pg = &prev.gpus[pi];
            let same_sample = g.sampled_s.is_some() && g.sampled_s == pg.sampled_s;
            let same_step = running && g.memory.legion_seconds == pg.memory.legion_seconds;
            let shown = last.links.get(pi).map_or(&[][..], |l| &l[..]);
            for (i, l) in r.links[gi].iter_mut().enumerate() {
                let Some(was) = shown.get(i) else { continue };
                if pg.links.get(i).map(|x| x.kind) != Some(g.links[i].kind) {
                    continue;
                }
                if same_sample {
                    (l.tx_gb_s, l.rx_gb_s) = (was.tx_gb_s, was.rx_gb_s);
                }
                if same_step {
                    l.legion_gb_s = was.legion_gb_s;
                    l.legion_rx_gb_s = was.legion_rx_gb_s;
                    l.legion_tx_gb_s = was.legion_tx_gb_s;
                }
            }
            if same_step && let Some(was) = last.memory.get(pi) {
                r.memory[gi].legion_gb_s = was.legion_gb_s;
            }
        }
        let (e, p) = (&cur.engine, &prev.engine);
        let model_steps = |e: &EngineSnap| e.prefill.steps + e.decode.steps + e.draft.steps;
        if running && model_steps(e) == model_steps(p) {
            r.expert_stream_gb_s = last.expert_stream_gb_s;
        }
        if running && e.spec.steps == p.spec.steps {
            r.accepted_per_step = last.accepted_per_step;
            r.drafted_per_step = last.drafted_per_step;
        }
        if e.steps == p.steps {
            r.step_us = last.step_us.clone();
        }
        r
    }
}

/// Quantization names a model's file or directory name carries, longest first.
const QUANTS: &[&str] = &[
    "UD-Q4_K_XL",
    "UD-Q2_K_XL",
    "UD-Q3_K_XL",
    "UD-Q5_K_XL",
    "UD-Q6_K_XL",
    "UD-Q8_K_XL",
    "Q4_K_XL",
    "Q2_K_XL",
    "Q3_K_XL",
    "Q5_K_XL",
    "Q6_K_XL",
    "Q8_K_XL",
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
    "Q5_K_S",
    "Q3_K_M",
    "Q3_K_S",
    "Q2_K",
    "Q6_K",
    "Q8_0",
    "Q4_0",
    "Q4_1",
    "Q5_0",
    "IQ1_S",
    "IQ1_M",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ2_M",
    "IQ3_XXS",
    "IQ3_S",
    "IQ3_M",
    "IQ4_XS",
    "IQ4_NL",
    "MXFP4",
    "NVFP4",
    "FP8",
    "BF16",
    "F16",
    "F32",
    "QAT",
    "AWQ",
    "GPTQ",
];

/// The name the header shows. A model loaded from the Hugging Face cache has its snapshot's
/// commit hash as its id (`.../models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/fc69...`):
/// then the repository's name; otherwise the id.
pub fn display_model(id: &str, path: Option<&str>) -> String {
    let hash = id.len() == 40 && id.bytes().all(|b| b.is_ascii_hexdigit());
    let repo = path.and_then(|p| {
        p.split('/')
            .rev()
            .find_map(|c| c.strip_prefix("models--"))
            .and_then(|r| r.rsplit("--").next())
            .filter(|r| !r.is_empty())
    });
    match repo {
        Some(r) if hash => r.to_string(),
        _ => id.to_string(),
    }
}

/// The quantization a model's path names (`Q4_K_XL`, `NVFP4`, `QAT Q4_0`), from its file
/// name and its directory's; `None` when neither says.
pub fn quant_from_name(path: &str) -> Option<String> {
    let parts: Vec<&str> = path.rsplit('/').filter(|p| !p.is_empty()).take(2).collect();
    let upper = parts.join(" ").to_ascii_uppercase();
    let bytes = upper.as_bytes();
    let boundary = |i: usize| i >= bytes.len() || !bytes[i].is_ascii_alphanumeric();
    let mut found: Vec<&str> = Vec::new();
    for q in QUANTS {
        let hit = upper
            .match_indices(q)
            .any(|(at, _)| (at == 0 || boundary(at - 1)) && boundary(at + q.len()));
        if hit && !found.iter().any(|f| f.contains(q)) {
            found.push(q);
        }
    }
    // QAT first: `QAT Q4_0`.
    found.sort_by_key(|q| *q != "QAT");
    (!found.is_empty()).then(|| found.join(" "))
}
