//! A big host lookup table read a few rows at a time: qwen4exp's per-layer n-gram embedding
//! (`per_layer_token_embd`, 26.8 GiB of 90-byte IQ4_NL rows, 16 rows per token), and hashed
//! n-gram memories like DeepSeek's Engram. The table is a row range of a model file, or several
//! ranges numbered on from one to the next ([`LookupTable::open_parts`]: Engram's per-layer
//! tables in one file, or a safetensors checkpoint's n-gram shards spread over several of its
//! files, each part in its own). Every step the CPU fetches the rows its tokens hash to; the model then
//! dequantizes them and adds them to the residual stream. The table never goes to VRAM: VRAM is for expert slots.
//!
//! Where the rows come from ([`TableIo`]):
//! - **ram:** the whole table faulted in and locked ([`super::resident`]) on one NUMA node.
//! - **mmap:** the file mapped as is: rows not in the page cache are disk reads in the step.
//!   Kept for A/B runs.
//! - **direct:** unbuffered `O_DIRECT` reads of the rows' 4 KiB pages, so the table never enters
//!   RAM or the page cache. A bounded RAM cache keeps rows already fetched (set-associative,
//!   round-robin within a set). With a RAM budget (`--ngram-ram SIZE`, [`RamBudget`]) the
//!   cache is that size and keeps the rows that recur instead: a share of every set pins the
//!   rows hit most so far (the hot set, counted per row as the cache serves, whatever a row
//!   index means: token n-grams or Engram hashes), and the rest replaces by CLOCK with a small
//!   use counter, so rows read once cannot push out rows read again. A pool of I/O threads keeps up to
//!   `--ngram-inflight` reads in flight, with each batch's pages deduplicated and sorted (a big one's: [`spread`]). Small
//!   batches (a decode step's or a draft's rows, up to `--ngram-aio-max` pages) go out as Linux
//!   AIO from the asking thread instead ([`aio`]): no thread to wake per read. With
//!   `--ngram-keep-awake-ms`, a helper thread keeps the SSD out of its power-saving states while
//!   fetches come and `--ngram-keep-awake-for` seconds longer ([`keep_awake`]). Under tensor parallelism over machines the other ranks
//!   need the same rows as rank 0; a rank whose copy of the file is slow to read (another
//!   machine's disk over NFS) asks rank 0 for the rows it misses instead ([`PeerRows`],
//!   [`LookupTable::set_peer`]), which reads them from its own disk
//!   ([`LookupTable::read_for_peer`]); the same bytes, and its own reads if rank 0 fails. That
//!   includes the small batches AIO takes (a decode or verify step's, a draft's read-ahead):
//!   over NFS their reads came back later than rank 0's answer.
//! - **auto:** ram when the table fits in available memory with a margin and may be locked;
//!   otherwise direct, with a RAM cache sized to what is free. On a GPU that shares the host's
//!   memory (GB10) always direct: the GPU's KV cache and buffers come later out of the same RAM
//!   (Strata keeps the table on the SSD there too). `--ngram-ram` overrides it: `all` is ram, a
//!   SIZE at least the table's is ram, a smaller one direct with that RAM budget.
//!
//! The API is split ([`LookupTable::issue`], then [`LookupTable::collect`]), so a caller can start
//! a step's reads as soon as its tokens are known and wait only when it needs the rows.
//!
//! Adapted from Strata-AC922's `--ple-io direct|mmap|ram` (MIT): `PleReader` in
//! `src/ngram/ple_reader.cpp` (issue/collect, page dedup, the set-associative row cache) and
//! `PleTable::open` in `src/kernels/ngram.cpp`.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use serde::Serialize;

use crate::hw::numa::{Topology, pin_current_thread};

mod aio;
mod keep_awake;

/// What the direct tier's fetches in this process waited for so far, for `--tp-profile`'s
/// per-step `ngram_laps`: an [`LookupTable::issue`] for the read-ahead still out
/// ([`LookupTable::prefetch`]), the rows it then missed, and a fetch's collect for its reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FetchWaits {
    pub ahead_ns: u64,
    pub missed: u64,
    pub collect_ns: u64,
}

/// [`FetchWaits`]' counters, in its fields' order.
static WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl FetchWaits {
    pub fn now() -> Self {
        let at = |i: usize| WAITS[i].load(Ordering::Relaxed);
        Self {
            ahead_ns: at(0),
            missed: at(1),
            collect_ns: at(2),
        }
    }

    /// The waits from `a` to `self`.
    pub fn since(&self, a: &Self) -> Self {
        Self {
            ahead_ns: self.ahead_ns.saturating_sub(a.ahead_ns),
            missed: self.missed.saturating_sub(a.missed),
            collect_ns: self.collect_ns.saturating_sub(a.collect_ns),
        }
    }
}

fn add_wait(i: usize, v: u64) {
    WAITS[i].fetch_add(v, Ordering::Relaxed);
}

/// Whether a direct tier with a peer asks it for the small batches AIO would take too (a
/// decode or verify step's rows, a draft's read-ahead). On two DGX Sparks the second rank's
/// copy of the table is the first's disk over NFS, whose 4 KiB direct reads take ~0.5 ms
/// against ~0.1 ms on the first rank's own disk, so those rows came last to the second rank's
/// verify steps (#1176). `LEGION_DEBUG_TP_ROWS_SMALL=0` keeps them on AIO here (A/B only).
fn small_to_peer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGION_DEBUG_TP_ROWS_SMALL").is_none_or(|v| v != "0"))
}

/// How a lookup table's rows are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TableIo {
    /// `ram` when the table fits in available memory with a margin and may be locked, else
    /// `direct`.
    #[default]
    Auto,
    /// The whole table faulted in and locked in RAM.
    Ram,
    /// The file mapped as is (page cache; for comparisons).
    Mmap,
    /// Unbuffered SSD reads, with a bounded RAM cache of rows already fetched.
    Direct,
}

/// How much of a table lives in RAM (`--ngram-ram`).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RamBudget {
    /// As [`TableIo`] decides (today's tiers, cache sizes and replacement).
    #[default]
    Auto,
    /// The whole table (the ram tier).
    All,
    /// This many bytes: the ram tier when the table fits in it, else direct with a RAM budget of
    /// exactly this.
    Bytes(u64),
    /// This share of MemAvailable at load, in percent (then as [`Self::Bytes`]).
    Percent(f64),
}

impl RamBudget {
    /// The budget in bytes (a percentage of `available`); `None` for `Auto` and `All`.
    pub fn bytes(&self, available: u64) -> Option<u64> {
        match *self {
            Self::Auto | Self::All => None,
            Self::Bytes(b) => Some(b),
            Self::Percent(p) => Some((available as f64 * p / 100.0) as u64),
        }
    }
}

impl std::fmt::Display for RamBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Auto => f.write_str("auto"),
            Self::All => f.write_str("all"),
            Self::Bytes(b) => f.write_str(&size(b)),
            Self::Percent(p) => write!(f, "{p}% of available memory"),
        }
    }
}

/// `b` bytes for people: GiB from 1 GiB up, else MiB.
fn size(b: u64) -> String {
    if b >= 1 << 30 {
        format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64)
    } else {
        format!("{:.1} MiB", b as f64 / (1u64 << 20) as f64)
    }
}

/// Parses `--ngram-ram`: `auto`, `all`, a size (a number, decimals allowed, with an optional
/// `K`/`M`/`G`/`T` suffix in binary units, `iB` optional; no suffix: GiB) or a percentage of
/// MemAvailable (`30%`). A size must be above 0.
pub fn parse_ram_budget(s: &str) -> Result<RamBudget, String> {
    let lower = s.trim().to_ascii_lowercase();
    match lower.as_str() {
        "auto" => return Ok(RamBudget::Auto),
        "all" => return Ok(RamBudget::All),
        _ => {}
    }
    let bad = || format!("{s:?}: want auto, all, a size such as 8G, 512M or 1.5 (GiB), or 30%");
    let number = |n: &str| {
        n.trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(bad)
    };
    if let Some(p) = lower.strip_suffix('%') {
        let p = number(p)?;
        if p <= 0.0 || p > 100.0 {
            return Err(format!("{s:?}: a percentage above 0 and at most 100"));
        }
        return Ok(RamBudget::Percent(p));
    }
    let body = lower.strip_suffix("ib").unwrap_or(&lower);
    let (n, shift) = match body.as_bytes().last() {
        Some(b'k') => (&body[..body.len() - 1], 10),
        Some(b'm') => (&body[..body.len() - 1], 20),
        Some(b'g') => (&body[..body.len() - 1], 30),
        Some(b't') => (&body[..body.len() - 1], 40),
        // `8iB` has no unit.
        _ if body.len() != lower.len() => return Err(bad()),
        _ => (body, 30),
    };
    let bytes = number(n)? * (1u64 << shift) as f64;
    if bytes < 1.0 {
        return Err(format!("{s:?}: the RAM budget must be above 0"));
    }
    Ok(RamBudget::Bytes(bytes as u64))
}

/// The `--ngram-io` and `--ngram-ram` pairs that contradict each other whatever the table's
/// size: `mmap` with `all` or a size, `direct` with `all`.
pub fn ram_conflict(io: TableIo, ram: RamBudget) -> Option<String> {
    match (io, ram) {
        (_, RamBudget::Auto) => None,
        (TableIo::Mmap, r) => Some(format!(
            "--ngram-io mmap reads through the page cache: it takes no --ngram-ram ({r})"
        )),
        (TableIo::Direct, RamBudget::All) => Some(
            "--ngram-io direct with --ngram-ram all: all is the ram tier (--ngram-io ram)".into(),
        ),
        _ => None,
    }
}

/// What `io` and `ram` ask of a table of `table` bytes with `mem` free now: the tier (`Auto`:
/// decided as without `--ngram-ram`) and, for direct with a size, its RAM budget in bytes.
/// Pairs that contradict each other are errors.
pub fn resolve_ram(
    io: TableIo,
    ram: RamBudget,
    table: u64,
    mem: &MemInfo,
) -> Result<(TableIo, Option<u64>), String> {
    if let Some(e) = ram_conflict(io, ram) {
        return Err(e);
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    match (ram, ram.bytes(mem.available)) {
        (RamBudget::Auto, _) => Ok((io, None)),
        (RamBudget::All, _) => Ok((TableIo::Ram, None)),
        (_, Some(0)) | (_, None) => Err(format!(
            "--ngram-ram {ram}: that is no memory ({:.1} GiB available)",
            gib(mem.available)
        )),
        (_, Some(b)) if b >= table => match io {
            TableIo::Direct => Ok((TableIo::Direct, Some(b))),
            _ => Ok((TableIo::Ram, None)),
        },
        (_, Some(b)) => match io {
            TableIo::Ram => Err(format!(
                "--ngram-io ram with --ngram-ram {ram} ({:.2} GiB): the table is {:.2} GiB; \
                 give a size at least that, all, or drop --ngram-io",
                gib(b),
                gib(table)
            )),
            _ => Ok((TableIo::Direct, Some(b))),
        },
    }
}

/// Where a table is: rows `0..n_rows` of `row_bytes` each, from byte `offset` of `path`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableFile {
    pub path: PathBuf,
    pub offset: u64,
    pub n_rows: u64,
    pub row_bytes: usize,
}

impl TableFile {
    pub fn bytes(&self) -> u64 {
        self.n_rows * self.row_bytes as u64
    }
}

/// How to open a table.
#[derive(Debug, Clone)]
pub struct TableOptions {
    pub io: TableIo,
    /// How much of the table lives in RAM (`--ngram-ram`); with a size it decides the tier with
    /// `io` ([`resolve_ram`]) and replaces `ram_cache_bytes`.
    pub ram: RamBudget,
    /// The direct tier's row cache in bytes (default: a quarter of the memory left free, at most
    /// 4 GiB).
    pub ram_cache_bytes: Option<u64>,
    /// The direct tier's reads in flight (I/O threads; default [`DEFAULT_INFLIGHT`]).
    pub inflight: usize,
    /// The direct tier's batches of at most this many page reads go out as Linux AIO instead of
    /// through the I/O threads ([`aio`]; default [`DEFAULT_AIO_MAX`]); 0: never.
    pub aio_max: usize,
    /// The direct tier reads a page whenever no read went out for this many ms, while fetches
    /// come ([`keep_awake`]); 0: never.
    pub keep_awake_ms: u64,
    /// With `keep_awake_ms`: how many seconds after the last fetch that goes on.
    pub keep_awake_s: u64,
    /// The NUMA node whose memory and CPUs the table uses (the rows' GPU's).
    pub node: Option<u32>,
    /// The GPU shares this memory (GB10): its KV cache and compute buffers are allocated after
    /// the table opens, out of the same RAM, so `auto` never takes the table whole.
    pub unified: bool,
}

impl Default for TableOptions {
    fn default() -> Self {
        Self {
            io: TableIo::default(),
            ram: RamBudget::Auto,
            ram_cache_bytes: None,
            inflight: 0,
            aio_max: DEFAULT_AIO_MAX,
            keep_awake_ms: 0,
            keep_awake_s: keep_awake::WINDOW_S,
            node: None,
            unified: false,
        }
    }
}

/// Reads in flight by default with `direct` (a SATA SSD's queue, NCQ, holds 32; NVMe takes
/// more). A prompt's first chunk reads its rows' pages while only the layers before the n-gram
/// layer run (#815): on the GB10, a fresh 8K prompt's first step took 158 ms longer with 16 and
/// 70 ms less with 256 than with 64 (+1.5% prefill tok/s at 8K; decode batches go out as AIO).
pub const DEFAULT_INFLIGHT: usize = 256;

/// Biggest batch (page reads) sent as AIO by default: a decode step's rows of a few sequences
/// (16 per token). Prompt chunks' gathers (thousands) stay on the I/O threads, which do not
/// hold up the caller for the submit.
pub const DEFAULT_AIO_MAX: usize = 128;

const PAGE: u64 = 4096;
/// Most threads of the RAM tiers' gather (rows spread over tens of GB).
const GATHER_THREADS: usize = 8;

/// Rows per gather thread of the mmap tier: rows not resident are page faults, which several
/// threads wait on at once.
const GATHER_ROWS_PER_THREAD: usize = 64;

/// Rows per gather thread of a locked ram tier: copies only (no faults). A decode step's rows
/// (16 a token) stay on the calling thread: on the GB10 the four threads of a 16-sequence step's
/// 256 rows took ~1.1 ms to start, pin and join, with the GPU waiting for the rows (#1375),
/// against ~20 us for the copies.
const GATHER_ROWS_PER_THREAD_LOCKED: usize = 4096;

/// Threads [`LookupTable::collect`] copies `rows` mapped rows on: one for a few, at most
/// [`GATHER_THREADS`]; `locked` when the ram tier locked the table (no page faults).
fn gather_threads(rows: usize, locked: bool) -> usize {
    let per = if locked {
        GATHER_ROWS_PER_THREAD_LOCKED
    } else {
        GATHER_ROWS_PER_THREAD
    };
    (rows / per).clamp(1, GATHER_THREADS)
}

/// What [`LookupTable::open`] picked, and why.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TableChoice {
    pub io: TableIo,
    pub reason: String,
    /// The direct tier's row cache, in bytes (with `--ngram-ram SIZE`: that budget).
    pub ram_cache_bytes: u64,
    /// The direct tier with a RAM budget: the most rows the hot set pins, and their bytes (0
    /// without a budget: today's round-robin cache).
    pub hot_rows: u64,
    pub hot_bytes: u64,
    /// The ram tier: the table is locked (not just faulted in).
    pub locked: bool,
    pub seconds: f64,
}

/// Counters of the direct tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct TableStats {
    /// Rows asked for (fetches and prefetches), and of them those the row cache served.
    pub rows: u64,
    pub cache_hits: u64,
    /// Rows the hot set pins now.
    pub hot_rows: u64,
    /// Page reads this rank made (with a peer: those after an ask of it failed).
    pub reads: u64,
    pub read_bytes: u64,
    /// Pages read only to keep the SSD awake ([`keep_awake`]).
    pub keep_awake_reads: u64,
    /// Rows (each once per batch) asked of the peer ([`PeerRows`]) instead of read.
    pub peer_rows: u64,
}

/// Another rank that reads the table's rows for this one ([`LookupTable::set_peer`]): under
/// tensor parallelism over machines, rank 0, from its own disk.
pub trait PeerRows: Send + Sync {
    /// Asks for `rows` (ascending, each once); `done` gets their bytes, row after row, or an
    /// error (then this rank reads them itself). `urgent`: a step waits for them.
    fn ask(&self, rows: Vec<u32>, urgent: bool, done: PeerDone);
}

/// What a [`PeerRows::ask`] calls with the rows' bytes, on any thread.
pub type PeerDone = Box<dyn FnOnce(io::Result<Vec<u8>>) + Send>;

impl TableStats {
    /// Rows the row cache did not hold.
    pub fn cache_misses(&self) -> u64 {
        self.rows.saturating_sub(self.cache_hits)
    }

    /// Hits over rows asked for; `None` before any.
    pub fn hit_rate(&self) -> Option<f64> {
        (self.rows > 0).then(|| self.cache_hits as f64 / self.rows as f64)
    }
}

/// A host lookup table (see the module docs).
pub struct LookupTable {
    /// Every part's rows, and their size.
    n_rows: u64,
    row_bytes: usize,
    parts: Parts,
    tier: Tier,
    choice: TableChoice,
    cpus: Vec<u32>,
    /// [`Self::refill`] brought the whole table in: a step's few rows are copied as a locked
    /// table's are, on the calling thread, not on threads started to wait for page faults.
    resident: std::sync::atomic::AtomicBool,
    /// [`Self::prefetch`]es not yet taken into the direct tier's cache.
    prefetched: Mutex<Vec<Arc<Ahead>>>,
    /// [`Self::prefetch_next`]es that the next [`Self::issue`] leaves for the one after.
    next: Mutex<Vec<Arc<Ahead>>>,
    /// Every read-ahead and peer's read not in the direct tier's cache yet, whoever waits for it
    /// now: another ask for its rows waits for it too instead of reading them again (#1456).
    /// Taken before `prefetched` and `next`, never while waiting for reads.
    flying: Mutex<Vec<Arc<Ahead>>>,
}

/// Rows being read into the direct tier's cache: a read-ahead, or a read for a peer.
struct Ahead {
    /// All rows asked for, also those cached or on their way already: ascending, each once.
    rows: Vec<u32>,
    state: Mutex<AheadState>,
    done: Condvar,
}

enum AheadState {
    /// Nobody waits for it yet: the first who needs its rows collects the ticket.
    Out(Ticket),
    /// Somebody collects it.
    Taken,
    /// Its rows are in the cache (or their read failed: whoever needs them reads them).
    Done,
}

impl Ahead {
    fn new(rows: Vec<u32>, state: AheadState) -> Arc<Self> {
        Arc::new(Self {
            rows,
            state: Mutex::new(state),
            done: Condvar::new(),
        })
    }

    /// Whether it holds at least half of `rows`, by a sample of every 8th: an ask for the same
    /// chunk's rows does, one of other text that shares a few common n-grams does not, and
    /// must not wait for it.
    fn holds_most(&self, rows: &[u32]) -> bool {
        let (asked, held) = rows.iter().step_by(8).fold((0, 0), |(a, h), r| {
            (a + 1, h + usize::from(self.rows.binary_search(r).is_ok()))
        });
        asked > 0 && 2 * held >= asked
    }

    fn set_done(&self) {
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = AheadState::Done;
        self.done.notify_all();
    }
}

enum Tier {
    /// ram and mmap: per file of the table ([`Parts::files`]) its parts' bytes, mapped (the map
    /// covers whole pages around them) with the file offset of the map's first byte.
    Mapped(Vec<(memmap2::Mmap, u64)>),
    Direct(Direct),
}

/// Where each row of a table is: per part its first row, file (an index into `files`), byte
/// offset and rows, the rows numbered on from one part to the next.
#[derive(Debug, Clone)]
struct Parts {
    row_bytes: u64,
    starts: Vec<(u64, usize, u64, u64)>,
    /// The parts' files, each once, in the order they first come.
    files: Vec<PathBuf>,
}

impl Parts {
    fn new(parts: &[TableFile]) -> Self {
        let mut first = 0;
        let mut files: Vec<PathBuf> = Vec::new();
        let starts = parts
            .iter()
            .map(|p| {
                let f = match files.iter().position(|f| *f == p.path) {
                    Some(f) => f,
                    None => {
                        files.push(p.path.clone());
                        files.len() - 1
                    }
                };
                let s = (first, f, p.offset, p.n_rows);
                first += p.n_rows;
                s
            })
            .collect();
        Self {
            row_bytes: parts.first().map_or(0, |p| p.row_bytes as u64),
            starts,
            files,
        }
    }

    /// The file (an index into [`Self::files`]) and byte offset of row `r`.
    fn at(&self, r: u32) -> (usize, u64) {
        let r = r as u64;
        let (first, file, offset, _) = match self.starts.as_slice() {
            [one] => *one,
            s => s[s.partition_point(|&(first, _, _, _)| first <= r) - 1],
        };
        (file, offset + (r - first) * self.row_bytes)
    }

    /// Each part's bytes: (file, byte offset, length).
    fn ranges(&self) -> impl Iterator<Item = (usize, u64, u64)> + '_ {
        self.starts
            .iter()
            .map(|&(_, file, offset, n)| (file, offset, n * self.row_bytes))
    }
}

/// A batch of rows being fetched ([`LookupTable::issue`]).
pub struct Ticket {
    rows: Vec<u32>,
    pending: Option<Arc<Pending>>,
    /// Rows the direct tier read from the file (not the cache): (index in `rows`, row).
    missed: Vec<(usize, u32)>,
    /// A [`LookupTable::prefetch`]: its rows are asked for later (their first hit is that ask).
    prefetch: bool,
}

impl LookupTable {
    /// Opens `file` with `opts`, deciding `auto` from the memory available now (call it after
    /// the experts' host memory is allocated) and placing RAM on `opts.node`.
    pub fn open(file: TableFile, opts: &TableOptions, topo: Option<&Topology>) -> io::Result<Self> {
        Self::open_parts(vec![file], opts, topo)
    }

    /// [`Self::open`] for a table in several row ranges (`parts`, all of one row size, each in
    /// its own file or the same one): row `r` of the table is row `r` of the first part, then of
    /// the next part on, and so on. One tier, row cache and set of I/O threads serve them all;
    /// `auto` decides on their total size.
    pub fn open_parts(
        parts: Vec<TableFile>,
        opts: &TableOptions,
        topo: Option<&Topology>,
    ) -> io::Result<Self> {
        let invalid = |what: String| io::Error::new(io::ErrorKind::InvalidInput, what);
        let Some(head) = parts.first() else {
            return Err(invalid("a lookup table of no rows".into()));
        };
        if let Some(p) = parts.iter().find(|p| p.row_bytes != head.row_bytes) {
            return Err(invalid(format!(
                "lookup table parts of other row sizes: {} ({} B rows) and {} ({} B)",
                head.path.display(),
                head.row_bytes,
                p.path.display(),
                p.row_bytes
            )));
        }
        let n_rows: u64 = parts.iter().map(|p| p.n_rows).sum();
        if n_rows > u32::MAX as u64 + 1 {
            return Err(invalid(format!("{n_rows} rows: rows are numbered by u32")));
        }
        let file = TableFile {
            path: head.path.clone(),
            offset: head.offset,
            n_rows,
            row_bytes: head.row_bytes,
        };
        let parts = Parts::new(&parts);
        let t = std::time::Instant::now();
        // The table node's helper CPUs: off CPU 0's core, within the process's own affinity (an
        // outer taskset holds; none of the node's: not pinned).
        let cpus: Vec<u32> = match (topo, opts.node) {
            (Some(topo), Some(id)) => crate::hw::numa::helper_cpus(topo, id),
            _ => Vec::new(),
        };
        let mem = MemInfo::read();
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let (asked, budget) =
            resolve_ram(opts.io, opts.ram, file.bytes(), &mem).map_err(invalid)?;
        let (io, reason) = match (asked, budget) {
            (_, Some(b)) => (
                TableIo::Direct,
                format!(
                    "--ngram-ram {}: a {} RAM budget for the {:.1} GiB table",
                    opts.ram,
                    size(b),
                    gib(file.bytes())
                ),
            ),
            (TableIo::Ram, None) if opts.ram != RamBudget::Auto => (
                TableIo::Ram,
                format!("--ngram-ram {}: the whole table", opts.ram),
            ),
            (TableIo::Auto, None) if opts.unified => (
                TableIo::Direct,
                "the GPU shares this memory: its KV cache and buffers are allocated after the table"
                    .to_string(),
            ),
            (TableIo::Auto, None) => {
                auto_choice(file.bytes(), &mem, memlock_allowed(file.bytes()))
            }
            (io, None) => (io, "asked for".to_string()),
        };
        let mut choice = TableChoice {
            io,
            reason,
            ram_cache_bytes: 0,
            hot_rows: 0,
            hot_bytes: 0,
            locked: false,
            seconds: 0.0,
        };
        let tier = match io {
            TableIo::Ram | TableIo::Mmap | TableIo::Auto => {
                let maps = map_parts(&parts)?;
                if io == TableIo::Ram {
                    let mut error = None;
                    choice.locked = true;
                    for (f, offset, len) in parts.ranges() {
                        let (map, base) = &maps[f];
                        let bytes = &map[(offset - base) as usize..][..len as usize];
                        let r = super::resident::make_resident(bytes, topo.zip(opts.node));
                        choice.locked &= r.locked;
                        error = error.or(r.lock_error);
                    }
                    if let Some(e) = error {
                        choice.reason += &format!("; not locked ({e}): its pages may be reclaimed");
                    }
                }
                Tier::Mapped(maps)
            }
            TableIo::Direct => {
                let cache = match budget {
                    // No more than holds every row.
                    Some(b) => CacheSpec::budget(
                        b.min(file.n_rows * (file.row_bytes as u64 + HOT_WAY_BYTES)),
                        old_policy(),
                    ),
                    None => CacheSpec::plain(opts.ram_cache_bytes.unwrap_or_else(|| {
                        let c = default_cache(&mem);
                        // Shared with the GPU: what the OS keeps free is all that is left.
                        if opts.unified {
                            c.min(UNIFIED_CACHE)
                        } else {
                            c
                        }
                    })),
                };
                choice.ram_cache_bytes = cache.bytes;
                if cache.budget && cache.replace == Replace::RoundRobin {
                    choice.reason += "; LEGION_DEBUG_NGRAM_OLD_POLICY: round-robin, no hot set";
                }
                if let Some(path) = parts.files.iter().find(|p| is_rotational(p) == Some(true)) {
                    tracing::warn!(
                        path = %path.display(),
                        "direct reads of a lookup table from a rotational disk: every step waits \
                         on seeks; use an SSD or --ngram-io ram"
                    );
                }
                let inflight = if opts.inflight == 0 {
                    DEFAULT_INFLIGHT
                } else {
                    opts.inflight
                };
                let keep_awake = (opts.keep_awake_ms > 0).then(|| {
                    let (file, start, len) = parts.ranges().next().unwrap_or_default();
                    KeepAwakeAt {
                        file,
                        start,
                        len,
                        interval: std::time::Duration::from_millis(opts.keep_awake_ms),
                        window: std::time::Duration::from_secs(opts.keep_awake_s),
                    }
                });
                match Direct::open(&parts, cache, inflight, opts.aio_max, keep_awake, &cpus) {
                    Ok(d) => {
                        let hot = d.cache.lock().unwrap_or_else(|e| e.into_inner()).hot_max();
                        choice.hot_rows = hot;
                        choice.hot_bytes = hot * file.row_bytes as u64;
                        Tier::Direct(d)
                    }
                    // `auto` chose direct: where the file cannot be read that way, map it.
                    Err(e) if opts.io == TableIo::Auto => {
                        tracing::warn!(
                            path = %file.path.display(),
                            error = %e,
                            "direct reads of the lookup table unavailable: mapping it instead"
                        );
                        choice.io = TableIo::Mmap;
                        choice.reason += &format!("; direct reads failed ({e}): mmap");
                        choice.ram_cache_bytes = 0;
                        Tier::Mapped(map_parts(&parts)?)
                    }
                    Err(e) => return Err(e),
                }
            }
        };
        choice.seconds = t.elapsed().as_secs_f64();
        Ok(Self {
            n_rows: file.n_rows,
            row_bytes: file.row_bytes,
            parts,
            tier,
            choice,
            cpus,
            resident: std::sync::atomic::AtomicBool::new(false),
            prefetched: Mutex::new(Vec::new()),
            next: Mutex::new(Vec::new()),
            flying: Mutex::new(Vec::new()),
        })
    }

    /// After the load (#1467): brings the pages of a ram-tier table that could not be locked back
    /// into memory and maps them all, where the kernel reclaimed them while the weights were read,
    /// or every step would read some of its rows from the disk with the GPU idle. `release` drops
    /// the model files' other page cache; it is called only when less memory is free than the pages
    /// need, so that the kernel need not choose what goes. `None`: nothing to do (another tier, a
    /// locked table). The same rows either way.
    pub fn refill(&self, release: impl FnOnce(&Self)) -> Option<Refill> {
        let Tier::Mapped(maps) = &self.tier else {
            return None;
        };
        if self.choice.io != TableIo::Ram || self.choice.locked {
            return None;
        }
        let t = std::time::Instant::now();
        let ranges: Vec<&[u8]> = (self.parts.ranges())
            .map(|(f, offset, len)| {
                let (map, base) = &maps[f];
                &map[(offset - base) as usize..][..len as usize]
            })
            .collect();
        let missing =
            |r: &[&[u8]]| -> Option<u64> { r.iter().map(|r| super::resident::missing(r)).sum() };
        let before = missing(&ranges);
        let need = before.unwrap_or(0);
        let mem = MemInfo::read();
        // Clean page cache counts as available: the table's own pages are in it already.
        if mem.available < need + margin(&mem) {
            return Some(Refill {
                missing_before: before,
                missing_after: before,
                released: false,
                skipped: true,
                seconds: t.elapsed().as_secs_f64(),
            });
        }
        let released = free_memory().is_some_and(|free| free < need + (1 << 30)) && need > 0;
        if released {
            release(self);
        }
        for r in &ranges {
            super::resident::populate(r, &self.cpus);
        }
        (self.resident).store(true, std::sync::atomic::Ordering::Relaxed);
        Some(Refill {
            missing_before: before,
            missing_after: missing(&ranges),
            released,
            skipped: false,
            seconds: t.elapsed().as_secs_f64(),
        })
    }

    /// Drops `path`'s page cache except the table's own pages (whole pages around its parts).
    pub fn release_others(&self, path: &std::path::Path) {
        let Ok(file) = File::open(path) else {
            return;
        };
        let len = file.metadata().map_or(0, |m| m.len());
        let canon = |p: &std::path::Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
        let this = canon(path);
        let mine: Vec<(u64, u64)> = (self.parts.ranges())
            .filter(|&(f, _, _)| canon(&self.parts.files[f]) == this)
            .map(|(_, offset, n)| (offset, offset + n))
            .collect();
        for (a, b) in others(len, mine) {
            use std::os::fd::AsRawFd;
            let _ = nix::fcntl::posix_fadvise(
                file.as_raw_fd(),
                a as i64,
                (b - a) as i64,
                nix::fcntl::PosixFadviseAdvice::POSIX_FADV_DONTNEED,
            );
        }
    }

    pub fn choice(&self) -> &TableChoice {
        &self.choice
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Whether rows are read from the disk by the store's own reads (the direct tier), so a
    /// step may want them late; the ram tier's rows are a copy from memory.
    pub fn reads_disk(&self) -> bool {
        matches!(self.tier, Tier::Direct(_))
    }

    /// Whether [`Self::prefetch`]es are out, which the next [`Self::issue`] waits for before it
    /// issues its own reads (the direct tier; [`Self::prefetch_next`]es do not count).
    pub fn prefetches_out(&self) -> bool {
        self.reads_disk()
            && !self
                .prefetched
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
    }

    pub fn n_rows(&self) -> u64 {
        self.n_rows
    }

    /// The direct tier's counters (zeros for the RAM tiers).
    pub fn stats(&self) -> TableStats {
        match &self.tier {
            Tier::Direct(d) => TableStats {
                keep_awake_reads: d.keep_awake.as_ref().map_or(0, |k| k.reads()),
                hot_rows: d.cache.lock().unwrap_or_else(|e| e.into_inner()).pinned,
                ..*d.stats.lock().unwrap_or_else(|e| e.into_inner())
            },
            Tier::Mapped(_) => TableStats::default(),
        }
    }

    /// Starts fetching `rows` (each below [`Self::n_rows`]). The direct tier serves rows it has
    /// cached at once and queues reads of the others' pages.
    pub fn issue(&self, rows: &[u32]) -> Ticket {
        assert!(
            rows.iter().all(|&r| (r as u64) < self.n_rows),
            "row outside the {}-row table",
            self.n_rows
        );
        match &self.tier {
            Tier::Mapped(_) => Ticket {
                rows: rows.to_vec(),
                pending: None,
                missed: Vec::new(),
                prefetch: false,
            },
            Tier::Direct(d) => {
                let t0 = Instant::now();
                self.take_prefetched(d);
                add_wait(0, t0.elapsed().as_nanos() as u64);
                let t = d.issue(&self.parts, rows, Ask::Fetch);
                add_wait(1, t.missed.len() as u64);
                t
            }
        }
    }

    /// From now on the direct tier asks `peer` for the rows it does not hold instead of
    /// reading them; its own reads only when an ask fails, and for batches small enough for
    /// AIO (a decode step's), which it reads sooner itself. Whether it took it: the RAM tiers
    /// read their own memory, and a direct tier takes one peer.
    pub fn set_peer(&self, peer: Arc<dyn PeerRows>) -> bool {
        match &self.tier {
            Tier::Direct(d) => d.peer.set(peer).is_ok(),
            Tier::Mapped(_) => false,
        }
    }

    /// `rows`' bytes for another rank ([`PeerRows`]), row after row: the cached ones and reads
    /// of the others, which the cache keeps as read ahead of this rank's own ask (that ask, not
    /// this one, counts for the hot set). `urgent`: its step waits for them, so its reads go
    /// before this rank's read-ahead. A read already out that holds most of them (the prompt's
    /// chunk this rank read ahead, the same chunk the other rank is at) is waited for first,
    /// also when this rank's step waits for it already, so its rows are not read twice.
    pub fn read_for_peer(&self, rows: &[u32], urgent: bool) -> io::Result<Vec<u8>> {
        if let Some(r) = rows.iter().find(|&&r| r as u64 >= self.n_rows) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("row {r} outside the {}-row table", self.n_rows),
            ));
        }
        match &self.tier {
            Tier::Mapped(_) => self.collect(Ticket {
                rows: rows.to_vec(),
                pending: None,
                missed: Vec::new(),
                prefetch: false,
            }),
            Tier::Direct(d) => {
                let mut flying = self.flying_without(d, rows, urgent);
                let t = d.issue(&self.parts, rows, Ask::Peer { urgent });
                // The whole ask, its cached rows too, so that the same chunk's read-ahead knows it.
                let mut all = rows.to_vec();
                all.sort_unstable();
                all.dedup();
                let ahead = Ahead::new(all, AheadState::Taken);
                flying.push(ahead.clone());
                drop(flying);
                let got = d.collect(t, self.row_bytes);
                self.landed(&ahead);
                got
            }
        }
    }

    /// Waits until no read out holds most of `rows` ([`Ahead::holds_most`]); the list of the
    /// reads out, locked, so that what the caller reads now can be put on it before another ask
    /// looks.
    fn flying_without(
        &self,
        d: &Direct,
        rows: &[u32],
        urgent: bool,
    ) -> std::sync::MutexGuard<'_, Vec<Arc<Ahead>>> {
        loop {
            let flying = self.flying.lock().unwrap_or_else(|e| e.into_inner());
            let waits =
                |a: &&Arc<Ahead>| (d.once || urgent && self.untaken(a)) && a.holds_most(rows);
            let Some(a) = flying.iter().find(waits).cloned() else {
                return flying;
            };
            drop(flying);
            self.settle(d, &a);
        }
    }

    /// Whether `a` is a [`Self::prefetch`] nobody waits for yet ([`read_twice`]).
    fn untaken(&self, a: &Arc<Ahead>) -> bool {
        let p = self.prefetched.lock().unwrap_or_else(|e| e.into_inner());
        p.iter().any(|b| Arc::ptr_eq(a, b))
            && matches!(
                *a.state.lock().unwrap_or_else(|e| e.into_inner()),
                AheadState::Out(_)
            )
    }

    /// Waits for `a`'s rows to be in the cache: collects its ticket, or waits for whoever does.
    fn settle(&self, d: &Direct, a: &Arc<Ahead>) {
        let mut st = a.state.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*st, AheadState::Out(_)) {
            let AheadState::Out(t) = std::mem::replace(&mut *st, AheadState::Taken) else {
                unreachable!("just matched");
            };
            drop(st);
            // A failed read-ahead only leaves rows uncached: their own read reports the error.
            let _ = d.collect(t, self.row_bytes);
            self.landed(a);
            return;
        }
        while !matches!(*st, AheadState::Done) {
            st = a.done.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// `a`'s rows are in the cache: nobody needs to wait for it any more.
    fn landed(&self, a: &Arc<Ahead>) {
        self.flying
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|f| !Arc::ptr_eq(f, a));
        a.set_done();
    }

    /// Starts reading rows a later [`Self::issue`] will ask for (the next prompt chunk's) into
    /// the direct tier's row cache, so that issue finds them there. A hint: the RAM tiers and a
    /// direct tier without a cache ignore it.
    pub fn prefetch(&self, rows: &[u32]) {
        self.prefetch_into(rows, &self.prefetched);
    }

    /// [`Self::prefetch`] of rows that the issue after the next one asks for (the next prompt
    /// chunk's, issued before the current chunk's step fills): the next issue does not wait
    /// for them, it leaves them for the one after. Waiting there held a Flash-Next prompt
    /// step's fill (with the GPU idle) for ~35 ms on about a third of the 4,096-token steps of
    /// a 123K prompt on a DGX Spark (GB10), the steps whose next chunk read from the SSD
    /// (#1183).
    pub fn prefetch_next(&self, rows: &[u32]) {
        self.prefetch_into(rows, &self.next);
    }

    fn prefetch_into(&self, rows: &[u32], into: &Mutex<Vec<Arc<Ahead>>>) {
        let Tier::Direct(d) = &self.tier else {
            return;
        };
        if d.cache.lock().unwrap_or_else(|e| e.into_inner()).sets == 0 {
            return;
        }
        let mut rows: Vec<u32> = rows
            .iter()
            .copied()
            .filter(|&r| (r as u64) < self.n_rows)
            .collect();
        rows.sort_unstable();
        rows.dedup();
        let mut flying = self.flying.lock().unwrap_or_else(|e| e.into_inner());
        // Rows a peer's read brings already: waited for with this read-ahead, not read again.
        let out: Vec<Arc<Ahead>> = flying
            .iter()
            .filter(|a| d.once && a.holds_most(&rows))
            .cloned()
            .collect();
        let left: Vec<u32> = rows
            .iter()
            .copied()
            .filter(|r| out.iter().all(|a| a.rows.binary_search(r).is_err()))
            .collect();
        let t = d.issue(&self.parts, &left, Ask::Prefetch);
        let a = Ahead::new(rows, AheadState::Out(t));
        flying.push(a.clone());
        let mut into = into.lock().unwrap_or_else(|e| e.into_inner());
        into.extend(out);
        into.push(a);
    }

    /// Waits for the [`Self::prefetch`]es still out and puts their rows in the cache, as the
    /// next [`Self::issue`] would (the [`Self::prefetch_next`]es stay out): for a caller whose
    /// thread would only wait otherwise, such as an MTP draft pass's on its GPU (#1375). Their
    /// AIO slots come free for the next prefetches, and the next fetch, which a step's input
    /// fill waits for with the GPU idle, finds them done. The same rows either way.
    pub fn settle_prefetched(&self) {
        let Tier::Direct(d) = &self.tier else {
            return;
        };
        let out = std::mem::take(&mut *self.prefetched.lock().unwrap_or_else(|e| e.into_inner()));
        for a in &out {
            self.settle(d, a);
        }
    }

    /// Waits for the prefetches still out and puts their rows in the cache; the
    /// [`Self::prefetch_next`]es become prefetches the next call waits for.
    fn take_prefetched(&self, d: &Direct) {
        let next = std::mem::take(&mut *self.next.lock().unwrap_or_else(|e| e.into_inner()));
        let out = std::mem::replace(
            &mut *self.prefetched.lock().unwrap_or_else(|e| e.into_inner()),
            next,
        );
        for a in &out {
            self.settle(d, a);
        }
    }

    /// Waits for `t`'s rows: their bytes, row after row (`rows.len() × row_bytes`).
    pub fn collect(&self, t: Ticket) -> io::Result<Vec<u8>> {
        let rb = self.row_bytes;
        match &self.tier {
            Tier::Mapped(maps) => {
                let parts = &self.parts;
                let mut out = vec![0u8; t.rows.len() * rb];
                // Rows not resident (mmap) are page faults: several threads wait on them at
                // once; for a few rows, or rows locked in RAM, starting threads costs more.
                let resident =
                    self.choice.locked || self.resident.load(std::sync::atomic::Ordering::Relaxed);
                let threads = gather_threads(t.rows.len(), resident);
                let per = t.rows.len().div_ceil(threads).max(1);
                let cpus = self.cpus.as_slice();
                let copy = |rows: &[u32], out: &mut [u8]| {
                    for (&r, dst) in rows.iter().zip(out.chunks_mut(rb)) {
                        let (f, at) = parts.at(r);
                        let (map, base) = &maps[f];
                        dst.copy_from_slice(&map[(at - base) as usize..][..rb]);
                    }
                };
                if threads == 1 {
                    // A few rows (a decode step's): on the calling thread (the engine's, on its
                    // GPU's node when the layout pins it); a new thread and its pin cost more
                    // than the copies.
                    copy(&t.rows, &mut out);
                } else {
                    // The table's node, off the engine thread's core (#250).
                    let pin = &crate::hw::host_core::off_host_core(cpus);
                    std::thread::scope(|scope| {
                        for (rows, out) in t.rows.chunks(per).zip(out.chunks_mut(per * rb)) {
                            scope.spawn(move || {
                                crate::hw::host_core::pin_helper(pin);
                                copy(rows, out);
                            });
                        }
                    });
                }
                Ok(out)
            }
            Tier::Direct(d) => d.collect(t, rb),
        }
    }

    /// `rows`' bytes straight into `out` (page-locked memory a GPU copies from next), from a table
    /// in memory: false (nothing written) for the direct tier. Written past the caches
    /// ([`stream_row`]): a GPU's copy of lines several cores had just written ran at 5.5 GB/s on an
    /// L40S's host (their caches answered it), of streamed ones at 24 (#1375). [`Self::fetch`]'s
    /// bytes.
    pub fn fetch_into(&self, rows: &[u32], out: &mut [u8]) -> bool {
        let Tier::Mapped(maps) = &self.tier else {
            return false;
        };
        let rb = self.row_bytes;
        assert_eq!(out.len(), rows.len() * rb, "the rows' bytes");
        let parts = &self.parts;
        let copy = |rows: &[u32], out: &mut [u8]| {
            for (&r, dst) in rows.iter().zip(out.chunks_mut(rb)) {
                let (f, at) = parts.at(r);
                let (map, base) = &maps[f];
                stream_row(dst, &map[(at - base) as usize..][..rb]);
            }
            stream_done();
        };
        let resident =
            self.choice.locked || self.resident.load(std::sync::atomic::Ordering::Relaxed);
        let threads = gather_threads(rows.len(), resident);
        if threads == 1 {
            copy(rows, out);
            return true;
        }
        let per = rows.len().div_ceil(threads).max(1);
        let pin = &crate::hw::host_core::off_host_core(self.cpus.as_slice());
        std::thread::scope(|scope| {
            for (rows, out) in rows.chunks(per).zip(out.chunks_mut(per * rb)) {
                scope.spawn(move || {
                    crate::hw::host_core::pin_helper(pin);
                    copy(rows, out);
                });
            }
        });
        true
    }

    /// [`Self::issue`] then [`Self::collect`].
    pub fn fetch(&self, rows: &[u32]) -> io::Result<Vec<u8>> {
        self.collect(self.issue(rows))
    }
}

/// `dst = src` with non-temporal stores where `dst` is 16-byte aligned: the bytes go to memory and
/// stay out of this core's caches. [`stream_done`] after the last one.
fn stream_row(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if (dst.as_ptr() as usize).is_multiple_of(16) && dst.len().is_multiple_of(16) {
        use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_stream_si128};
        for (d, s) in dst
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<16>().0)
        {
            // SAFETY: SSE2 is x86-64's baseline; 16 bytes each, `d` aligned as checked.
            unsafe {
                _mm_stream_si128(
                    d.as_mut_ptr().cast::<__m128i>(),
                    _mm_loadu_si128(s.as_ptr().cast::<__m128i>()),
                );
            }
        }
        return;
    }
    dst.copy_from_slice(src);
}

/// Orders this thread's [`stream_row`]s before anything it does next (a thread's end included).
fn stream_done() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE, x86-64's baseline.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
}

/// Per file of `parts` ([`Parts::files`]), maps the whole pages around its parts (from the
/// first one's start to the last one's end); returns each map and the file offset of its first
/// byte.
fn map_parts(parts: &Parts) -> io::Result<Vec<(memmap2::Mmap, u64)>> {
    (0..parts.files.len())
        .map(|i| {
            let f = File::open(&parts.files[i])?;
            let of_file = || parts.ranges().filter(move |&(file, _, _)| file == i);
            let lo = of_file().map(|(_, o, _)| o).min().unwrap_or(0);
            let hi = of_file().map(|(_, o, n)| o + n).max().unwrap_or(0);
            let start = lo - lo % PAGE;
            // SAFETY: a read-only private mapping of a model file nothing writes while it is
            // open.
            let map = unsafe {
                memmap2::MmapOptions::new()
                    .offset(start)
                    .len((hi - start) as usize)
                    .map(&f)?
            };
            Ok((map, start))
        })
        .collect()
}

/// What [`LookupTable::refill`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Refill {
    /// The table's bytes out of the page cache before and after (`None`: the kernel does not say).
    pub missing_before: Option<u64>,
    pub missing_after: Option<u64>,
    /// The model files' other page cache was dropped first.
    pub released: bool,
    /// Too little memory for them: left as they were.
    pub skipped: bool,
    pub seconds: f64,
}

/// The byte ranges of a file of `len` bytes outside `mine` (start, end), each cut inwards to whole
/// pages so that no page of `mine` is in them.
fn others(len: u64, mut mine: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    mine.sort_unstable();
    let mut out = Vec::new();
    let mut at = 0;
    for (a, b) in mine.into_iter().chain([(len, len)]) {
        let end = if a == len { len } else { a - a % PAGE };
        if end > at {
            out.push((at, end));
        }
        at = at.max(b.next_multiple_of(PAGE));
    }
    out
}

/// `/proc/meminfo`'s MemFree in bytes: memory nothing uses, not even as page cache.
fn free_memory() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let v = s.lines().find_map(|l| l.strip_prefix("MemFree:"))?;
    let kib: u64 = v.trim().trim_end_matches("kB").trim().parse().ok()?;
    Some(kib << 10)
}

/// The host memory this process may use, in bytes (zeros where unreadable): `/proc/meminfo`'s
/// totals, within the process's memory cgroup limit or cpuset ([`crate::hw::mem_limit`]).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MemInfo {
    pub total: u64,
    pub available: u64,
}

impl MemInfo {
    pub fn read() -> Self {
        Self::read_host().within(crate::hw::mem_limit::bound())
    }

    /// The machine's own: `/proc/meminfo` alone.
    pub fn read_host() -> Self {
        std::fs::read_to_string("/proc/meminfo")
            .map(|s| Self::parse(&s))
            .unwrap_or_default()
    }

    /// No more than `bound` lets the process use.
    pub fn within(self, bound: Option<crate::hw::mem_limit::Bound>) -> Self {
        match bound {
            None => self,
            Some(b) => {
                log_bound(&self, &b);
                Self {
                    total: self.total.min(b.limit),
                    available: self.available.min(b.headroom),
                }
            }
        }
    }

    fn parse(s: &str) -> Self {
        let kib = |key: &str| {
            s.lines()
                .find_map(|l| l.strip_prefix(key))
                .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
                .map_or(0, |v| v << 10)
        };
        Self {
            total: kib("MemTotal:"),
            available: kib("MemAvailable:"),
        }
    }
}

/// Says once that a cgroup limit or cpuset holds the host memory below the machine's.
fn log_bound(host: &MemInfo, b: &crate::hw::mem_limit::Bound) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if b.limit < host.total || b.headroom < host.available {
        ONCE.call_once(|| {
            let mib = |v: u64| v >> 20;
            tracing::info!(
                source = ?b.source,
                limit_mib = mib(b.limit),
                headroom_mib = mib(b.headroom),
                host_total_mib = mib(host.total),
                host_available_mib = mib(host.available),
                "host memory: sized within the process's limit, not the machine's"
            );
        });
    }
}

/// Memory kept free beside a table taken whole into RAM: 8 GiB or a tenth of RAM.
fn margin(mem: &MemInfo) -> u64 {
    (8u64 << 30).max(mem.total / 10)
}

/// `auto`: ram when `bytes` plus the margin fits in available memory and the table may be locked;
/// otherwise direct. Returns the choice and why.
fn auto_choice(bytes: u64, mem: &MemInfo, lockable: bool) -> (TableIo, String) {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let need = bytes + margin(mem);
    if mem.available < need {
        (
            TableIo::Direct,
            format!(
                "{:.1} GiB table + {:.1} GiB margin > {:.1} GiB available",
                gib(bytes),
                gib(margin(mem)),
                gib(mem.available)
            ),
        )
    } else if !lockable {
        // Faulted in, not locked: its pages may be reclaimed under memory pressure (then read
        // back from the file), but a step copies its rows from RAM instead of waiting on SSD
        // reads (as Strata's residency policy picks `--ple-io ram` without the lock, MIT).
        (
            TableIo::Ram,
            format!(
                "{:.1} GiB table + {:.1} GiB margin fit in {:.1} GiB available (not lockable: \
                 no CAP_IPC_LOCK, RLIMIT_MEMLOCK too low)",
                gib(bytes),
                gib(margin(mem)),
                gib(mem.available)
            ),
        )
    } else {
        (
            TableIo::Ram,
            format!(
                "{:.1} GiB table + {:.1} GiB margin fit in {:.1} GiB available",
                gib(bytes),
                gib(margin(mem)),
                gib(mem.available)
            ),
        )
    }
}

/// The direct tier's row cache by default at most, where the GPU shares the memory.
const UNIFIED_CACHE: u64 = 1 << 30;

/// The direct tier's row cache by default: a quarter of what the margin leaves, 64 MiB to 4 GiB.
fn default_cache(mem: &MemInfo) -> u64 {
    (mem.available.saturating_sub(margin(mem)) / 4).clamp(64 << 20, 4 << 30)
}

/// Whether this process may lock `bytes`: CAP_IPC_LOCK, or RLIMIT_MEMLOCK at least that.
fn memlock_allowed(bytes: u64) -> bool {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let cap = status
        .lines()
        .find_map(|l| l.strip_prefix("CapEff:"))
        .and_then(|v| u64::from_str_radix(v.trim(), 16).ok())
        .unwrap_or(0);
    const CAP_IPC_LOCK: u64 = 1 << 14;
    if cap & CAP_IPC_LOCK != 0 {
        return true;
    }
    let limits = std::fs::read_to_string("/proc/self/limits").unwrap_or_default();
    limits
        .lines()
        .find(|l| l.starts_with("Max locked memory"))
        .and_then(|l| l.split_whitespace().nth(3))
        .is_some_and(|soft| soft == "unlimited" || soft.parse::<u64>().is_ok_and(|b| b >= bytes))
}

/// Whether the disk holding `path` spins (sysfs `queue/rotational`); `None` when unknown.
fn is_rotational(path: &Path) -> Option<bool> {
    use std::os::unix::fs::MetadataExt;
    let dev = std::fs::metadata(path).ok()?.dev();
    let (major, minor) = (
        ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff),
        (dev & 0xff) | ((dev >> 12) & !0xff),
    );
    let base = PathBuf::from(format!("/sys/dev/block/{major}:{minor}"));
    // A partition's queue is its disk's.
    [
        base.join("queue/rotational"),
        base.join("../queue/rotational"),
    ]
    .iter()
    .find_map(|p| std::fs::read_to_string(p).ok())
    .map(|s| s.trim() == "1")
}

// ---------------------------------------------------------------------------------------------
// The direct tier.

/// Ways per set of the row cache.
const WAYS: usize = 8;
const EMPTY: u32 = u32::MAX;

/// Of a set's ways, the most the hot set pins: half the budget. On a simulated serving trace of
/// Qwen3.8-Flash-Next's n-gram rows (the real row hash over 4.45M tokens of docs and code,
/// 1000 requests of 500-30K prompt tokens plus 256-1000 generated, four users interleaved), with
/// budgets of 5-50% of the rows the trace touches, the hit rate was (round-robin / CLOCK / this):
/// 60.1/64.2/65.8% at 5%, 65.7/69.7/70.9% at 10%, 73.9/77.3/77.7% at 25%, 80.6/82.8/82.9% at
/// 50%. Pinning 6 of 8 gained ~0.4 point more on steady traffic but lost up to 0.2 against CLOCK
/// when the traffic moved to other documents half way; 2 of 8 gained half as much.
const HOT_WAYS: usize = 4;
/// Hits a row needs since it came in to join the hot set (1 pinned rows that recur once and
/// held up worse when the traffic moved; 4 gained less).
const HOT_MIN_HITS: u16 = 2;
/// The CLOCK use counter's top: a row hit this often survives this many sweeps of its set.
const USE_MAX: u8 = 3;
/// A way's flags in [`RowCache::meta`]: pinned (the hot set), and fresh (a prefetch's, not yet
/// asked for: its first hit is that ask and does not count).
const PINNED: u8 = 0x80;
const FRESH: u8 = 0x40;
const USE: u8 = 0x03;
/// What a way costs in a RAM budget besides its row: its key, flags and hit count.
const HOT_WAY_BYTES: u64 = 4 + 1 + 2;

/// How [`RowCache`] picks the row a new one replaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Replace {
    /// Round-robin within a set (Strata's): `auto` and `--ngram-io direct` without a size.
    RoundRobin,
    /// A RAM budget (`--ngram-ram SIZE`): up to [`HOT_WAYS`] ways of a set pin its rows hit
    /// most, the others replace by CLOCK.
    Hot,
}

/// The row cache's size and policy.
#[derive(Debug, Clone, Copy, PartialEq)]
struct CacheSpec {
    bytes: u64,
    /// `bytes` is a RAM budget: the rows and their bookkeeping fit in it.
    budget: bool,
    replace: Replace,
}

impl CacheSpec {
    /// Today's cache: `bytes` of rows, round-robin.
    fn plain(bytes: u64) -> Self {
        Self {
            bytes,
            budget: false,
            replace: Replace::RoundRobin,
        }
    }

    /// A RAM budget of `bytes`: the hot set and CLOCK, or (`old`, for A/B runs) round-robin over
    /// as many rows.
    fn budget(bytes: u64, old: bool) -> Self {
        Self {
            bytes,
            budget: true,
            replace: if old {
                Replace::RoundRobin
            } else {
                Replace::Hot
            },
        }
    }
}

/// `LEGION_DEBUG_NGRAM_OLD_POLICY=1`: a RAM budget's cache replaces round-robin, without a hot
/// set (old against new policy at one size; debug only).
fn old_policy() -> bool {
    std::env::var_os("LEGION_DEBUG_NGRAM_OLD_POLICY").is_some_and(|v| v == "1")
}

/// Rows already fetched: set-associative, bounded by construction (Strata's `RowCache`).
/// Without a budget round-robin within a set; with one ([`Replace::Hot`]) every hit counts for
/// its row, a row hit [`HOT_MIN_HITS`] times joins its set's hot ways (up to [`HOT_WAYS`],
/// taking the place of the hot row hit least when they are taken and it was hit more), and a
/// new row replaces by CLOCK among the other ways. Hot rows are never evicted: a row that loses
/// its hot place stays cached as a recently used one. Nothing here reads a row index as a
/// token: the counts are per row, whatever the row stands for.
struct RowCache {
    sets: usize,
    rb: usize,
    keys: Vec<u32>,
    data: Vec<u8>,
    /// Per set: the way round-robin replaces next, or CLOCK's hand.
    next: Vec<u8>,
    replace: Replace,
    /// [`Replace::Hot`], per way: [`PINNED`], [`FRESH`] and the use counter ([`USE`]).
    meta: Vec<u8>,
    /// [`Replace::Hot`], per way: its row's hits since it came in (saturating).
    hits: Vec<u16>,
    /// Rows pinned now.
    pinned: u64,
}

impl RowCache {
    fn new(spec: CacheSpec, rb: usize) -> Self {
        let sets = if spec.budget {
            (spec.bytes / (WAYS as u64 * (rb as u64 + HOT_WAY_BYTES) + 1)) as usize
        } else {
            (spec.bytes as usize / rb) / WAYS
        };
        let hot = spec.replace == Replace::Hot;
        Self {
            sets,
            rb,
            keys: vec![EMPTY; sets * WAYS],
            data: vec![0; sets * WAYS * rb],
            next: vec![0; sets],
            replace: spec.replace,
            meta: vec![0; if hot { sets * WAYS } else { 0 }],
            hits: vec![0; if hot { sets * WAYS } else { 0 }],
            pinned: 0,
        }
    }

    /// The most rows the hot set pins.
    fn hot_max(&self) -> u64 {
        match self.replace {
            Replace::Hot => (self.sets * HOT_WAYS) as u64,
            Replace::RoundRobin => 0,
        }
    }

    fn set_of(&self, row: u32) -> usize {
        let x = (row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((x ^ (x >> 29)) % self.sets as u64) as usize
    }

    /// The way holding `row`, as an index into `keys`.
    fn slot(&self, row: u32) -> Option<usize> {
        if self.sets == 0 {
            return None;
        }
        let s = self.set_of(row) * WAYS;
        (s..s + WAYS).find(|&i| self.keys[i] == row)
    }

    /// `row`'s bytes if cached. `ask`: a fetch's (counts for the replacement), not a prefetch's.
    fn get(&mut self, row: u32, ask: bool) -> Option<&[u8]> {
        let i = self.slot(row)?;
        if ask && self.replace == Replace::Hot {
            self.hit(i);
        }
        Some(&self.data[i * self.rb..][..self.rb])
    }

    /// Counts a hit of way `i`: its use counter and hits, and the hot set.
    fn hit(&mut self, i: usize) {
        let m = self.meta[i];
        if m & FRESH != 0 {
            // A prefetched row's first ask.
            self.meta[i] = m & !FRESH;
            return;
        }
        self.meta[i] = (m & !USE) | ((m & USE) + 1).min(USE_MAX);
        self.hits[i] = self.hits[i].saturating_add(1);
        if m & PINNED == 0 && self.hits[i] >= HOT_MIN_HITS {
            self.promote(i);
        }
    }

    /// Pins way `i` if its set has a hot way free, or in place of its hot way hit least when
    /// `i` was hit more; that row stays cached, as a recently used one.
    fn promote(&mut self, i: usize) {
        let s = i / WAYS * WAYS;
        let mut pinned = 0;
        let mut least: Option<usize> = None;
        for j in s..s + WAYS {
            if self.meta[j] & PINNED != 0 {
                pinned += 1;
                let lower = match least {
                    Some(l) => self.hits[j] < self.hits[l],
                    None => true,
                };
                if lower {
                    least = Some(j);
                }
            }
        }
        if pinned < HOT_WAYS {
            self.meta[i] |= PINNED;
            self.pinned += 1;
        } else if let Some(l) = least.filter(|&l| self.hits[i] > self.hits[l]) {
            self.meta[l] = (self.meta[l] & !(PINNED | USE)) | USE_MAX;
            self.meta[i] |= PINNED;
        }
    }

    /// The way of set `s` a new row takes: an empty one, else CLOCK over the ways not pinned
    /// (each sweep lowers their use counters; the first at 0 goes).
    fn victim(&mut self, s: usize) -> usize {
        let base = s * WAYS;
        if let Some(w) = (0..WAYS).find(|&w| self.keys[base + w] == EMPTY) {
            return w;
        }
        // Ends: at most HOT_WAYS < WAYS ways are pinned, and every pass lowers the others.
        let mut hand = self.next[s] as usize;
        loop {
            let (w, m) = (hand, self.meta[base + hand]);
            hand = (hand + 1) % WAYS;
            if m & PINNED != 0 {
                continue;
            }
            if m & USE == 0 {
                self.next[s] = hand as u8;
                return w;
            }
            self.meta[base + w] = m - 1;
        }
    }

    /// Caches `row`'s `bytes`; `prefetched`: read ahead of the fetch that will ask for it.
    fn insert(&mut self, row: u32, bytes: &[u8], prefetched: bool) {
        if self.sets == 0 || self.slot(row).is_some() {
            return;
        }
        let s = self.set_of(row);
        let w = match self.replace {
            Replace::RoundRobin => {
                let w = self.next[s] as usize;
                self.next[s] = ((w + 1) % WAYS) as u8;
                w
            }
            Replace::Hot => self.victim(s),
        };
        let i = s * WAYS + w;
        if self.replace == Replace::Hot {
            // `victim` never takes a pinned way.
            self.meta[i] = if prefetched { FRESH } else { 0 };
            self.hits[i] = 0;
        }
        self.keys[i] = row;
        self.data[i * self.rb..][..self.rb].copy_from_slice(bytes);
    }
}

/// A ticket's rows still to arrive.
struct Pending {
    state: Mutex<PendingState>,
    done: Condvar,
}

struct PendingState {
    jobs: usize,
    /// Of `jobs`, the reads in flight as AIO ([`aio::Aio::wait`] reaps them).
    aio_jobs: usize,
    /// The rows, one after another.
    out: Vec<u8>,
    row_bytes: usize,
    error: Option<String>,
}

/// One read: `len` bytes at the page-aligned `offset` of the table's file `file` (an index
/// into [`Parts::files`]), and where its rows go.
struct Job {
    file: usize,
    offset: u64,
    len: usize,
    /// (index in the ticket's rows, byte offset of the row in the read).
    uses: Vec<(usize, usize)>,
    pending: Arc<Pending>,
}

/// The I/O threads' reads. A fetch's (a step waits for them) go before the reads of
/// prefetches queued earlier: a prompt's next chunk is read ahead before the current chunk's
/// step fills, so in one queue that fill's own reads waited behind the whole next chunk's. Over
/// NFS, where 4 KiB reads at any depth come at ~108K/s (a second DGX Spark's table, #1176), a
/// cold first step's late rows went from ~520 to ~820 ms behind a read-ahead.
struct Queue {
    jobs: Mutex<Jobs>,
    ready: Condvar,
}

/// Up to this many new reads wake one I/O thread each, more wake them all (#1375).
const WAKE_ONE_MAX: usize = 16;

impl Queue {
    /// Queues `jobs` and wakes threads for them, after the lock is let go: one thread a read
    /// for a few reads ([`WAKE_ONE_MAX`]), every thread for more. Waking all of the
    /// [`DEFAULT_INFLIGHT`] threads for a draft's 16 pages held the asking thread ~0.2-0.3 ms
    /// in the futex call on a GB10 (and the woken threads then queued on `jobs`), with the GPU
    /// idle between two MTP passes (#1375). The same reads either way.
    fn push_and_wake(&self, jobs: Vec<Job>, urgent: bool, fifo: bool) {
        let n = jobs.len();
        if n == 0 {
            return;
        }
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(jobs, urgent, fifo);
        if n > WAKE_ONE_MAX {
            self.ready.notify_all();
        } else {
            for _ in 0..n {
                self.ready.notify_one();
            }
        }
    }
}

#[derive(Default)]
struct Jobs {
    /// Fetches' reads, in the order asked.
    urgent: VecDeque<Job>,
    /// Prefetches' reads, in the order asked.
    ahead: VecDeque<Job>,
    /// The table closed: the threads end.
    closed: bool,
}

impl Jobs {
    /// Queues `jobs`: a fetch's (`urgent`) after the fetches queued before, a prefetch's after
    /// everything. With `LEGION_DEBUG_NGRAM_FIFO=1` (`fifo`) every read goes in asking order.
    fn push(&mut self, jobs: Vec<Job>, urgent: bool, fifo: bool) {
        if urgent && !fifo {
            self.urgent.extend(jobs);
        } else {
            self.ahead.extend(jobs);
        }
    }

    /// The next read to go out: the oldest fetch's, else the oldest prefetch's.
    fn pop(&mut self) -> Option<Job> {
        self.urgent.pop_front().or_else(|| self.ahead.pop_front())
    }
}

/// `LEGION_DEBUG_NGRAM_TWICE=1`: another rank's ask waits only for a read-ahead this rank's step
/// does not wait for yet, and else reads the rows again, the way before #1456 (for A/B runs
/// only; the same bytes either way).
fn read_twice() -> bool {
    std::env::var_os("LEGION_DEBUG_NGRAM_TWICE").is_some_and(|v| v == "1")
}

/// `sorted` cut into `runs` stretches of one length (the last ones shorter or none), one item of
/// each in turn. Reads in flight together then lie all over the table instead of side by side:
/// on a DGX Spark's NVMe disk 97,000 random 4 KiB reads at depth 256 came at 310-540K/s in file
/// order and at 580-700K/s this way or shuffled (#1456).
fn spread<T>(sorted: Vec<T>, runs: usize) -> Vec<T> {
    let len = sorted.len().div_ceil(runs.max(1)).max(1);
    let mut items: Vec<(usize, T)> = sorted.into_iter().enumerate().collect();
    items.sort_by_key(|&(i, _)| i % len);
    items.into_iter().map(|(_, t)| t).collect()
}

/// `LEGION_DEBUG_NGRAM_FILE_ORDER=1`: big batches' reads go out in file order, the way before
/// #1456's [`spread`] (for A/B runs only; the same bytes either way).
fn file_order() -> bool {
    std::env::var_os("LEGION_DEBUG_NGRAM_FILE_ORDER").is_some_and(|v| v == "1")
}

/// `LEGION_DEBUG_NGRAM_FIFO=1`: the direct tier's I/O threads take every read in asking order,
/// prefetches' and fetches' alike (the old queue; for A/B runs only).
fn fifo_queue() -> bool {
    std::env::var_os("LEGION_DEBUG_NGRAM_FIFO").is_some_and(|v| v == "1")
}

struct Direct {
    cache: Mutex<RowCache>,
    queue: Arc<Queue>,
    workers: Vec<std::thread::JoinHandle<()>>,
    stats: Arc<Mutex<TableStats>>,
    /// Small batches' reads ([`aio`]); dropped after the workers, waiting for its reads.
    aio: Option<Box<aio::Aio>>,
    /// Batches of at most this many pages go to `aio`.
    aio_max: usize,
    keep_awake: Option<keep_awake::KeepAwake>,
    /// [`fifo_queue`], read at open.
    fifo: bool,
    /// Not [`read_twice`], read at open.
    once: bool,
    /// Big batches read all over the table at once ([`spread`]): on a disk known not to be
    /// rotational, and not with [`file_order`]. A disk of unknown kind keeps the file order.
    spread: bool,
    /// Asked for the rows the cache misses instead of reading them ([`LookupTable::set_peer`]).
    peer: std::sync::OnceLock<Arc<dyn PeerRows>>,
}

/// Who asks [`Direct::issue`] for rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ask {
    /// A step, which waits for them ([`LookupTable::issue`]).
    Fetch,
    /// A later fetch's read-ahead ([`LookupTable::prefetch`]).
    Prefetch,
    /// Another rank ([`LookupTable::read_for_peer`]); `urgent`: for one of its fetches.
    Peer { urgent: bool },
}

impl Ask {
    /// Its reads go before the read-ahead's.
    fn urgent(self) -> bool {
        matches!(self, Ask::Fetch | Ask::Peer { urgent: true })
    }
}

/// A [`PeerRows::ask`]'s rows: where they go, and the reads to make if it fails.
struct PeerAsk {
    /// The rows asked for, ascending.
    rows: Vec<u32>,
    /// (index in the ticket's rows, row): every miss of the ticket.
    missed: Vec<(usize, u32)>,
    pending: Arc<Pending>,
    /// The ticket's page reads, for this rank to make itself.
    jobs: Vec<Job>,
    queue: Arc<Queue>,
    /// The direct tier's counters: the reads made on an error count there.
    stats: Arc<Mutex<TableStats>>,
    /// This rank's keep-awake reads, which start once it reads the rows itself.
    keep_awake: Option<Arc<keep_awake::Shared>>,
    urgent: bool,
    fifo: bool,
}

impl PeerAsk {
    /// Puts the peer's rows `got` into the ticket; on an error (or a wrong length) queues the
    /// ticket's own reads instead.
    fn done(self, got: io::Result<Vec<u8>>) {
        let mut st = self.pending.state.lock().unwrap_or_else(|e| e.into_inner());
        let rb = st.row_bytes;
        let got = got.and_then(|b| {
            if b.len() == self.rows.len() * rb {
                Ok(b)
            } else {
                Err(io::Error::other(format!(
                    "{} bytes for {} rows of {rb} bytes",
                    b.len(),
                    self.rows.len()
                )))
            }
        });
        match got {
            Ok(bytes) => {
                for &(i, r) in &self.missed {
                    // Every miss is among the rows asked for.
                    let k = self.rows.binary_search(&r).expect("an asked row");
                    st.out[i * rb..][..rb].copy_from_slice(&bytes[k * rb..][..rb]);
                }
                st.jobs -= 1;
                if st.jobs == 0 {
                    self.pending.done.notify_all();
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, rows = self.rows.len(), "lookup table: the peer's rows failed, reading them here");
                {
                    // `issue` counted the rows as asked, not read: these reads count here.
                    let mut s = self.stats.lock().unwrap_or_else(|e| e.into_inner());
                    s.reads += self.jobs.len() as u64;
                    s.read_bytes += self.jobs.iter().map(|j| j.len as u64).sum::<u64>();
                }
                if let Some(k) = &self.keep_awake {
                    k.touch(!self.jobs.is_empty());
                }
                // The ask's job becomes the reads'.
                st.jobs = st.jobs - 1 + self.jobs.len();
                if st.jobs == 0 {
                    self.pending.done.notify_all();
                }
                drop(st);
                self.queue.push_and_wake(self.jobs, self.urgent, self.fifo);
            }
        }
    }
}

/// What [`keep_awake`] reads: a page of the bytes `start..start + len` of the table's file
/// `file`, every `interval`.
struct KeepAwakeAt {
    file: usize,
    start: u64,
    len: u64,
    interval: std::time::Duration,
    /// How long after the last fetch.
    window: std::time::Duration,
}

/// A page-aligned buffer for `O_DIRECT` reads.
struct Aligned {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl Aligned {
    fn new(len: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(len, PAGE as usize).expect("layout");
        // SAFETY: a non-zero size.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "out of memory");
        Self { ptr, layout }
    }

    fn slice(&mut self, len: usize) -> &mut [u8] {
        // SAFETY: `len` is within the allocation.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len.min(self.layout.size())) }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) }
    }
}

/// Opens `path` for unbuffered reads (`O_DIRECT`); where the filesystem refuses it (tmpfs),
/// buffered, with a warning. The flag: opened `O_DIRECT`.
fn open_direct(path: &Path) -> io::Result<(File, bool)> {
    let direct = nix::fcntl::OFlag::O_DIRECT.bits();
    match std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(direct)
        .open(path)
    {
        Ok(f) => Ok((f, true)),
        Err(e) if e.raw_os_error() == Some(nix::libc::EINVAL) => {
            tracing::warn!(
                path = %path.display(),
                "O_DIRECT refused by the filesystem: reading the lookup table through the page cache"
            );
            Ok((File::open(path)?, false))
        }
        Err(e) => Err(e),
    }
}

impl Direct {
    fn open(
        parts: &Parts,
        cache: CacheSpec,
        inflight: usize,
        aio_max: usize,
        keep_awake: Option<KeepAwakeAt>,
        cpus: &[u32],
    ) -> io::Result<Self> {
        assert!(
            parts.row_bytes <= PAGE,
            "rows longer than a page are not supported"
        );
        let mut files = Vec::with_capacity(parts.files.len());
        let mut direct = true;
        for path in &parts.files {
            let (f, d) = open_direct(path)?;
            files.push(Arc::new(f));
            direct &= d;
        }
        let files: Files = Arc::new(files);
        // Buffered AIO would read inside io_submit: only for O_DIRECT.
        let aio = (aio_max > 0 && direct)
            .then(|| aio::Aio::new(files.clone()))
            .flatten()
            .map(Box::new);
        let queue = Arc::new(Queue {
            jobs: Mutex::new(Jobs::default()),
            ready: Condvar::new(),
        });
        // Until the table exists, an error stops and joins the threads already started.
        let workers = IoWorkers::start(&queue, inflight.max(1), |i| {
            let (files, queue, cpus) = (files.clone(), queue.clone(), cpus.to_vec());
            std::thread::Builder::new()
                .name(format!("table-io-{i}"))
                .spawn(move || {
                    if !cpus.is_empty() {
                        let _ = pin_current_thread(&cpus);
                    }
                    io_worker(&files, &queue)
                })
        })?;
        let keep_awake = keep_awake
            .map(|k| {
                keep_awake::KeepAwake::start(
                    files[k.file].clone(),
                    k.start,
                    k.len,
                    k.interval,
                    k.window,
                    cpus,
                )
            })
            .transpose()?;
        // The cache's pages are first touched on the table's node.
        let rb = parts.row_bytes as usize;
        let cache = match cpus {
            [] => RowCache::new(cache, rb),
            cpus => {
                let cpus = cpus.to_vec();
                std::thread::spawn(move || {
                    let _ = pin_current_thread(&cpus);
                    RowCache::new(cache, rb)
                })
                .join()
                .map_err(|_| io::Error::other("row cache allocation failed"))?
            }
        };
        Ok(Self {
            cache: Mutex::new(cache),
            queue,
            workers: workers.keep(),
            stats: Arc::new(Mutex::new(TableStats::default())),
            aio,
            aio_max: aio_max.min(aio::DEPTH),
            keep_awake,
            fifo: fifo_queue(),
            once: !read_twice(),
            spread: !file_order() && parts.files.iter().all(|p| is_rotational(p) == Some(false)),
            peer: std::sync::OnceLock::new(),
        })
    }

    /// `ask`: who wants the rows. Only a fetch counts for the hot set: a prefetch's rows are
    /// asked for later ([`LookupTable::prefetch`]), and a peer's by this rank too.
    fn issue(&self, parts: &Parts, rows: &[u32], ask: Ask) -> Ticket {
        let prefetch = ask != Ask::Fetch;
        let rb = parts.row_bytes as usize;
        let mut out = vec![0u8; rows.len() * rb];
        let mut missed = Vec::new();
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (i, &r) in rows.iter().enumerate() {
                match cache.get(r, !prefetch) {
                    Some(b) => out[i * rb..][..rb].copy_from_slice(b),
                    None => missed.push((i, r)),
                }
            }
        }
        // One read per page run a row needs (two pages when it straddles a boundary), each page
        // read once per batch, in file order (file by file).
        // (file, page) -> (read length, (index in `rows`, byte offset of the row in the read)).
        type Uses = Vec<(usize, usize)>;
        let mut by_page: HashMap<(usize, u64), (usize, Uses)> = HashMap::new();
        for &(i, r) in &missed {
            let (file, at) = parts.at(r);
            let page = at - at % PAGE;
            let len = (at + rb as u64).next_multiple_of(PAGE) - page;
            let e = by_page.entry((file, page)).or_insert((0, Vec::new()));
            e.0 = e.0.max(len as usize);
            e.1.push((i, (at - page) as usize));
        }
        let mut pages: Vec<_> = by_page.into_iter().collect();
        pages.sort_unstable_by_key(|(p, _)| *p);
        if self.spread && pages.len() > self.workers.len() {
            pages = spread(pages, self.workers.len());
        }
        // A peer reads the misses (never for another peer: that rank asked this one), a batch
        // AIO takes (a decode step's few pages) too unless `small_to_peer` is off.
        let small = self.aio.is_some() && pages.len() <= self.aio_max && !small_to_peer();
        let peer = match ask {
            Ask::Peer { .. } => None,
            _ => self.peer.get().filter(|_| !pages.is_empty() && !small),
        };
        let asked: Vec<u32> = match peer {
            Some(_) => {
                let mut r: Vec<u32> = missed.iter().map(|&(_, r)| r).collect();
                r.sort_unstable();
                r.dedup();
                r
            }
            None => Vec::new(),
        };
        {
            let mut s = self.stats.lock().unwrap_or_else(|e| e.into_inner());
            s.rows += rows.len() as u64;
            s.cache_hits += (rows.len() - missed.len()) as u64;
            if peer.is_some() {
                s.peer_rows += asked.len() as u64;
            } else {
                s.reads += pages.len() as u64;
                s.read_bytes += pages.iter().map(|(_, (len, _))| *len as u64).sum::<u64>();
            }
        }
        // Not where another rank reads this one's rows: that rank's drive serves both (until an ask
        // fails, `PeerAsk::done`).
        if let Some(k) = self
            .keep_awake
            .as_ref()
            .filter(|_| self.peer.get().is_none())
        {
            k.touch(!pages.is_empty());
        }
        let aio = self
            .aio
            .as_ref()
            .filter(|_| pages.len() <= self.aio_max && peer.is_none());
        let pending = Arc::new(Pending {
            state: Mutex::new(PendingState {
                // A peer's ask is one job.
                jobs: if peer.is_some() { 1 } else { pages.len() },
                aio_jobs: if aio.is_some() { pages.len() } else { 0 },
                out,
                row_bytes: rb,
                error: None,
            }),
            done: Condvar::new(),
        });
        let jobs: Vec<Job> = pages
            .into_iter()
            .map(|((file, offset), (len, uses))| Job {
                file,
                offset,
                len,
                uses,
                pending: pending.clone(),
            })
            .collect();
        if let Some(peer) = peer {
            let a = PeerAsk {
                rows: asked.clone(),
                missed: missed.clone(),
                pending: pending.clone(),
                jobs,
                queue: self.queue.clone(),
                stats: self.stats.clone(),
                keep_awake: self.keep_awake.as_ref().map(|k| k.shared()),
                urgent: ask.urgent(),
                fifo: self.fifo,
            };
            peer.ask(asked, ask.urgent(), Box::new(move |got| a.done(got)));
            return Ticket {
                rows: rows.to_vec(),
                pending: Some(pending),
                missed,
                prefetch,
            };
        }
        // What AIO does not take (no free slots) goes to the threads.
        let jobs = match aio {
            Some(aio) => aio.submit(jobs),
            None => jobs,
        };
        self.queue.push_and_wake(jobs, ask.urgent(), self.fifo);
        Ticket {
            rows: rows.to_vec(),
            pending: Some(pending),
            missed,
            prefetch,
        }
    }

    fn collect(&self, t: Ticket, rb: usize) -> io::Result<Vec<u8>> {
        let pending = t.pending.expect("a direct ticket");
        let t0 = (!t.prefetch).then(Instant::now);
        let mut st = pending.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.jobs > 0 {
            match &self.aio {
                // Reads in flight as AIO: this thread reaps them (and any other ticket's).
                Some(aio) if st.aio_jobs > 0 => {
                    drop(st);
                    aio.wait(&pending);
                    st = pending.state.lock().unwrap_or_else(|e| e.into_inner());
                }
                _ => st = pending.done.wait(st).unwrap_or_else(|e| e.into_inner()),
            }
        }
        if let Some(t0) = t0 {
            add_wait(2, t0.elapsed().as_nanos() as u64);
        }
        if let Some(e) = st.error.take() {
            return Err(io::Error::other(e));
        }
        let out = std::mem::take(&mut st.out);
        drop(st);
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        for &(i, r) in &t.missed {
            cache.insert(r, &out[i * rb..][..rb], t.prefetch);
        }
        Ok(out)
    }
}

impl Drop for LookupTable {
    fn drop(&mut self) {
        if let Tier::Direct(_) = self.tier {
            let s = self.stats();
            tracing::info!(
                rows = s.rows,
                cache_hit_rate = s.cache_hits as f64 / s.rows.max(1) as f64,
                hot_rows = s.hot_rows,
                reads = s.reads,
                read_mib = s.read_bytes as f64 / (1u64 << 20) as f64,
                "lookup table direct reads"
            );
        }
    }
}

impl Drop for Direct {
    fn drop(&mut self) {
        close_workers(&self.queue, &mut self.workers);
    }
}

/// Closes `queue` and joins its I/O threads.
fn close_workers(queue: &Queue, workers: &mut Vec<std::thread::JoinHandle<()>>) {
    {
        let mut q = queue.jobs.lock().unwrap_or_else(|e| e.into_inner());
        q.closed = true;
    }
    queue.ready.notify_all();
    for w in workers.drain(..) {
        let _ = w.join();
    }
}

/// The I/O threads of a table being opened: dropped before [`Self::keep`] (an error later in
/// the open, or a thread that cannot start), they are closed and joined.
struct IoWorkers {
    queue: Arc<Queue>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl IoWorkers {
    /// `n` threads taking `queue`'s reads, thread `i` started by `spawn(i)`.
    fn start(
        queue: &Arc<Queue>,
        n: usize,
        mut spawn: impl FnMut(usize) -> io::Result<std::thread::JoinHandle<()>>,
    ) -> io::Result<Self> {
        let mut w = Self {
            queue: queue.clone(),
            threads: Vec::with_capacity(n),
        };
        for i in 0..n {
            w.threads.push(spawn(i)?);
        }
        Ok(w)
    }

    /// The threads, now the table's to close ([`Direct`]'s drop).
    fn keep(mut self) -> Vec<std::thread::JoinHandle<()>> {
        std::mem::take(&mut self.threads)
    }
}

impl Drop for IoWorkers {
    fn drop(&mut self) {
        if !self.threads.is_empty() {
            close_workers(&self.queue, &mut self.threads);
        }
    }
}

/// The direct tier's open files, by index in [`Parts::files`].
type Files = Arc<Vec<Arc<File>>>;

/// An I/O thread: takes reads off the queue until the table closes.
fn io_worker(files: &[Arc<File>], queue: &Queue) {
    let mut buf = Aligned::new(2 * PAGE as usize);
    loop {
        let job = {
            let mut q = queue.jobs.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(j) = q.pop() {
                    break j;
                }
                if q.closed {
                    return;
                }
                q = queue.ready.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let read = read_full(&files[job.file], buf.slice(job.len), job.offset);
        deliver(&job, read, buf.slice(job.len), false);
    }
}

/// Puts `job`'s rows from `data` (its read: `read` bytes of it, or the error) into its ticket and
/// counts the job done (an AIO one: also off `aio_jobs`).
fn deliver(job: &Job, read: io::Result<usize>, data: &[u8], aio: bool) {
    let mut st = job.pending.state.lock().unwrap_or_else(|e| e.into_inner());
    match read {
        Ok(n) => {
            let data = &data[..n.min(data.len())];
            let row_bytes = st.row_bytes;
            for &(i, at) in &job.uses {
                match data.get(at..at + row_bytes) {
                    Some(src) => st.out[i * row_bytes..][..row_bytes].copy_from_slice(src),
                    None => {
                        st.error.get_or_insert_with(|| {
                            format!("short read at byte {} of the table file", job.offset)
                        });
                    }
                }
            }
        }
        Err(e) => {
            st.error.get_or_insert_with(|| e.to_string());
        }
    }
    st.jobs -= 1;
    if aio {
        st.aio_jobs -= 1;
    }
    if st.jobs == 0 {
        job.pending.done.notify_all();
    }
}

/// `pread` until `buf` is full or the file ends; returns the bytes read.
fn read_full(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match file.read_at(&mut buf[n..], offset + n as u64) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

#[cfg(test)]
mod tests;
