//! The conversation cold tier: KV blocks and recurrent-state snapshots kept on NVMe so a
//! restart or an eviction costs a read instead of a prefill storm (docs/conv-tier.md).
//!
//! Entries are addressed by their token-chain hash: a block's `chain` is
//! `sha256(prompt[0..end])` over the little-endian token ids through the end of that block,
//! which fixes the block's contents (causal attention: the bytes are a function of the
//! prefix), names its file, and deduplicates: two sessions sharing a prompt share every
//! block of it, once on disk. `key` records `sha256(bytes)` for integrity and inspection.
//! State snapshots carry the chain of their save point (the shape of oMLX's `GDNCheckpointEntry`,
//! the recurrent-state checkpoint of its SSD cache).
//! Entries carry the compatibility signature (model digest, dims, quant, format), so an
//! entry only ever serves the model that wrote it, and a queued write lands in `pending/`
//! and is then linked into place, never over an existing file: keys are write-once, so a
//! superseded writer cannot replace a newer file. The size cap is global across models,
//! LRU-trimmed; the manifest restarts chains intact.
//!
//! The manifest is sharded by the chain's first byte (`manifest-<shard>.json`): a tier
//! holding hundreds of thousands of entries rewrites only the shards its flush touched.
//!
//! Blocks are gathered off the engine thread: `queue_blocks` hands the worker address
//! ranges, and the pool references the engine took at queue time are returned through
//! `drain_acks` once each block's file is on disk. A state's bytes are copied on the engine
//! thread (`bytes`): a saved slot is recycled on the next store.
//!
//! Because a queued dump reads live pool memory, the writer must be gone before the engine
//! frees the pools: [`ConvTier::close`] is the only thing that ends it (the thread holds the
//! `Arc<Inner>` that owns the sender, so the channel can never disconnect by itself), and
//! `impl Drop for Worker` calls it ahead of the field drops. An unjoined writer gathers out of
//! a freed arena: a SIGSEGV seconds after every stop and, worse, a blob whose bytes came from
//! memory already handed to the next tenant, hashed as if it were the block.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// The tier's own layout version; a manifest of another format is ignored, not merged.
/// FORMAT 3: state snapshots carry the slot's token history window (and hydrate is
/// keyed by chains).
/// FORMAT 4: entries carry the checkpoint's content fingerprint in their signature
/// (key hygiene, as oMLX does it: a re-quantized pack must never serve from the old tier). A
/// format-3 manifest is still read, and its entries trusted once and re-signed with
/// the live fingerprint on their way into the index (they were written by this very
/// pack; the next flush rewrites the shard as v4).
pub const FORMAT: u32 = 4;
/// The last layout version whose entries carry no `pack` and are migrated on read.
pub const FORMAT_LEGACY: u32 = 3;

/// `--conv-disk`: the tier's directory, global size cap and retention. `None` (unset) is
/// the whole feature off; every other default matches the design doc.
#[derive(Clone, Debug)]
pub struct ConvDiskCfg {
    pub dir: PathBuf,
    pub gib: f64,
    pub ttl_min: u64,
    /// Hydrate at load (`--conv-disk-restore`, on): with it off the tier only ever writes.
    pub restore: bool,
    /// Read and hash blobs with this many workers while hydrating (`--conv-disk-verify-threads`):
    /// one thread hashes a full conversation's blocks in ~46 s, and it is the engine thread.
    pub verify_threads: usize,
    /// Spaced prompt checkpoints land on disk every this many save points, plus the last four
    /// of the prompt and every turn end (`--conv-disk-state-stride`; 0: dump every point).
    /// A full-window conversation keeps 32 states at stride 1 and 10 at stride 8, and a revive
    /// walks back to the deepest kept boundary either way.
    pub state_stride: usize,
    /// The writer queue's byte ceiling (`--conv-disk-pending-gib`, like oMLX's bounded pending
    /// buffer): past it a dump steps aside - the blocks are acked back, the chain is left
    /// unclaimed, and a later completion or eviction queues it again. 0: no ceiling.
    pub pending_gib: f64,
    /// Host-RAM budget for the bytes of state sidecars already verified this boot
    /// (`--conv-state-cache-mib`): a revive of the same chain skips the disk read and the
    /// ~0.85 s hash, and integrity is not weakened - every cached byte passed verification once
    /// on this boot, and the sidecar is content-addressed, so (chain, key) names fixed bytes.
    /// 0 (default): the reads and hashes are exactly as today.
    pub state_cache_mib: u64,
}

impl ConvDiskCfg {
    /// The cap is global across models, as in oMLX: one number bounds the whole directory.
    pub fn cap_bytes(&self) -> u64 {
        (self.gib * (1u64 << 30) as f64) as u64
    }

    pub fn pending_max(&self) -> u64 {
        (self.pending_gib * (1u64 << 30) as f64) as u64
    }
}

/// [`trim`] ranks state sidecars before blocks once the sidecar pile holds this percent of
/// the cap. A production tier filled with 4657 sidecars (113 MiB each) under a 512 GiB wall
/// left 41 blocks named - and every revive walks blocks, never sidecars: the wall was spent
/// on the kind of entry the next read cannot use.
const STATE_PARTITION: u8 = 75;

/// What a block must agree with before it may serve a request: anything that changes the
/// bytes of a block (a re-quantized pack, a different pool layout, this format).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Signature {
    pub model: String,
    /// The checkpoint's content fingerprint ([`pack_fingerprint`]): a re-quantized or
    /// replaced pack changes it, and its old blocks stop matching. Format-3 entries
    /// carry the empty string, which the read path migrates (see [`FORMAT`]).
    #[serde(default)]
    pub pack: String,
    pub digest: String,
    pub quant: String,
    pub block_bytes: u64,
    pub block_tokens: u32,
}

/// One stored KV block: the token-chain address, the hash of its bytes, the tokens of its
/// span (for debug), the previous block's chain, and the last time a request matched or
/// wrote it (the LRU clock).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlockEntry {
    pub chain: String,
    pub key: String,
    pub prev: Option<String>,
    pub tokens: Vec<u32>,
    pub bytes: u64,
    pub sig: Signature,
    pub last_used_ms: u64,
    /// Revive sightings by the read path ([`ConvTier::touch`]): 0 probationary, 2+ protected
    /// (see [`trim`]). `serde(default)`: a manifest written before this field still loads, and
    /// an older binary ignores it, so no FORMAT bump.
    #[serde(default)]
    pub hits: u32,
}

/// A recurrent-state snapshot at a chain boundary (like oMLX's `GDNCheckpointEntry`): keyed by
/// the chain at that point, taken when the engine saves a state (`--prefix-cache-interval`
/// points and block-aligned prompt ends).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StateEntry {
    pub chain: String,
    pub key: String,
    pub tokens: u64,
    pub bytes: u64,
    pub sig: Signature,
    pub last_used_ms: u64,
    /// See [`BlockEntry::hits`].
    #[serde(default)]
    pub hits: u32,
}

/// One manifest shard, rewritten atomically when the tier adds or trims its entries.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Manifest {
    pub format: u32,
    pub blocks: Vec<BlockEntry>,
    pub states: Vec<StateEntry>,
}

/// What a startup scan found, for the load-time log line and `/health` later.
#[derive(Clone, Copy, Debug, Default)]
pub struct Scanned {
    pub blocks: usize,
    pub states: usize,
    /// The whole directory: this pack's entries plus [`Foreign`]'s. The cap is a wall around
    /// the directory (every model's entries in it), so this is what [`trim`] measures against.
    pub bytes: u64,
    /// The part of `bytes` written by another model or an older geometry.
    pub foreign_bytes: u64,
    pub missing: usize,
    pub foreign: usize,
    /// Entries whose blob is not the length this pool asks for: a killed writer can leave a
    /// truncated file that then gets indexed under the live signature, and the engine refuses
    /// to place it. Kept out of the map (a hydration miss, where the walk stops), counted, and
    /// its blob unlinked: a file no revive can use is dead weight the cap would never reclaim.
    pub stranded: usize,
    /// Format-3 entries trusted once and re-signed with the live pack fingerprint.
    pub migrated: usize,
}

/// Entries the live signature does not cover: another model's cache, or this pack's before a
/// KV geometry change (a block-size bump renames every chain, so the old set goes foreign at
/// once). They are ours to protect, not to forget. `flush()` rewrites a whole shard from what
/// this boot indexes, so an entry kept out of the map is un-indexed while its blob stays on
/// the fly - which is how the AC922 production tier reached 264 GiB against a 128 GiB cap.
/// Carried verbatim back into every shard they belong to, counted toward the cap, and first in
/// line when [`trim`] needs room.
#[derive(Default)]
pub struct Foreign {
    pub blocks: HashMap<String, BlockEntry>,
    pub states: HashMap<String, StateEntry>,
}

impl Foreign {
    pub fn bytes(&self) -> u64 {
        let b: u64 = self.blocks.values().map(|e| e.bytes).sum();
        let s: u64 = self.states.values().map(|e| e.bytes).sum();
        b + s
    }

    pub fn count(&self) -> usize {
        self.blocks.len() + self.states.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty() && self.states.is_empty()
    }
}

/// What the tier actually gave back (the counterpart of oMLX's `cache/stats.py`): realized reuse
/// must be a number, not an impression. Relaxed adds, all of them on the engine thread.
#[derive(Default)]
pub struct ConvStats {
    pub walks: AtomicU64,
    pub chains_present: AtomicU64,
    pub blobs_ok: AtomicU64,
    pub blobs_mismatch: AtomicU64,
    pub states_ok: AtomicU64,
    pub states_bad: AtomicU64,
    /// Plans handed back because memory resumed less than the plan assumed (a hole would
    /// stand in the table): the blocks went back and the next attempt re-planned.
    pub states_stale: AtomicU64,
    pub alloc_fails: AtomicU64,
    pub upload_fails: AtomicU64,
    pub revive_aborts: AtomicU64,
    pub tokens_hydrated: AtomicU64,
    pub bytes_hydrated: AtomicU64,
    /// Dumps that stepped aside at the writer queue's ceiling (`--conv-disk-pending-gib`).
    pub dumps_backpressured: AtomicU64,
    /// A blob we queued was already on disk under the same chain, so ours was dropped and the
    /// index kept the older bytes: the cost of sharing one tier directory across boots.
    pub index_conflicts: AtomicU64,
    /// Entries retired because their blob's bytes no longer matched the key the index held.
    pub blobs_repaired: AtomicU64,
    pub states_repaired: AtomicU64,
    /// A blob already on disk whose length this pool cannot place, met while indexing a dump
    /// someone left: never entered, so a revive walks past it instead of aborting on it.
    pub blobs_stranded: AtomicU64,
    /// `--conv-state-cache-mib`: sidecar reads answered from the verified cache, and the
    /// misses that had to read and hash. A zero budget still counts its misses - the off arm is
    /// the denominator - and can only ever report 0 hits.
    pub state_cache_hit: AtomicU64,
    pub state_cache_miss: AtomicU64,
    /// Bytes of verified sidecar the RAM state cache is holding right now. A gauge, not a counter:
    /// [`ConvTier::stats_snapshot`] fills it from the cache, so it reads 0 in this struct.
    pub state_cache_bytes: u64,
}

impl ConvStats {
    /// One hydrate walk over the chain: `present` block chains the tier had.
    pub fn note_walk(&self, present: u64) {
        self.walks.fetch_add(1, Ordering::Relaxed);
        self.chains_present.fetch_add(present, Ordering::Relaxed);
    }
    fn snapshot(&self) -> ConvTierSnap {
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        ConvTierSnap {
            walks: g(&self.walks),
            chains_present: g(&self.chains_present),
            blobs_ok: g(&self.blobs_ok),
            blobs_mismatch: g(&self.blobs_mismatch),
            states_ok: g(&self.states_ok),
            states_bad: g(&self.states_bad),
            states_stale: g(&self.states_stale),
            alloc_fails: g(&self.alloc_fails),
            upload_fails: g(&self.upload_fails),
            revive_aborts: g(&self.revive_aborts),
            tokens_hydrated: g(&self.tokens_hydrated),
            bytes_hydrated: g(&self.bytes_hydrated),
            dumps_backpressured: g(&self.dumps_backpressured),
            index_conflicts: g(&self.index_conflicts),
            blobs_repaired: g(&self.blobs_repaired),
            states_repaired: g(&self.states_repaired),
            blobs_stranded: g(&self.blobs_stranded),
            state_cache_hit: g(&self.state_cache_hit),
            state_cache_miss: g(&self.state_cache_miss),
            state_cache_bytes: 0,
            pending_bytes: 0,
            // Gauges filled by `ConvTier::stats_snapshot`, which owns the allocator view.
            held_bytes: 0,
            cap_bytes: 0,
            disk_read_bytes: None,
            disk_write_bytes: None,
        }
    }
}

/// `/health`'s and the dashboard's view of [`ConvStats`]: what a revive gave back, what the
/// index holds against its cap, and the failure side a slow revive shows up in. The snapshot
/// assembly copies it verbatim into [`legion::dashboard::snapshot::Snapshot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvTierSnap {
    pub walks: u64,
    pub chains_present: u64,
    pub blobs_ok: u64,
    pub blobs_mismatch: u64,
    pub states_ok: u64,
    pub states_bad: u64,
    pub states_stale: u64,
    pub alloc_fails: u64,
    pub upload_fails: u64,
    pub revive_aborts: u64,
    pub tokens_hydrated: u64,
    pub bytes_hydrated: u64,
    pub dumps_backpressured: u64,
    /// See [`ConvStats::index_conflicts`] / [`ConvStats::blobs_repaired`] /
    /// [`ConvStats::states_repaired`].
    pub index_conflicts: u64,
    pub blobs_repaired: u64,
    pub states_repaired: u64,
    /// See [`ConvStats::blobs_stranded`].
    pub blobs_stranded: u64,
    /// See [`ConvStats::state_cache_hit`] / [`ConvStats::state_cache_miss`].
    pub state_cache_hit: u64,
    pub state_cache_miss: u64,
    /// Host RAM the verified-state cache is holding now (see [`ConvDiskCfg::state_cache_mib`]): a budget is a
    /// promise about RAM, and a promise nobody reads is how a cache turns into a leak.
    pub state_cache_bytes: u64,
    /// Bytes in the writer queue right now (filled by `ConvTier::stats_snapshot`).
    pub pending_bytes: u64,
    /// Bytes the index holds now - this boot's entries plus the foreign ones [`trim`] still
    /// bounds. Over [`Self::cap_bytes`] the tier is about to drop least-recently-used entries;
    /// the production tier once reached 264 GiB against a 128 GiB cap while nothing read this.
    pub held_bytes: u64,
    /// The cap the held bytes are measured against (`--conv-disk-gib`).
    pub cap_bytes: u64,
    /// Cumulative bytes the whole disk behind `--conv-disk` has read and written since boot
    /// (`/proc/diskstats`, the kernel's own accounting: it counts every writer of the device,
    /// not only this tier). `None` until the first good sample: no block device, no sysfs, or
    /// every read so far failed - a rate over it only makes sense once a baseline exists.
    #[serde(default)]
    pub disk_read_bytes: Option<u64>,
    #[serde(default)]
    pub disk_write_bytes: Option<u64>,
}

/// Hash-keyed blobs shard by the chain's first byte: one flat directory of tens of
/// thousands of files does not scale (oMLX solved the same with hash subdirectories).
pub fn blob_path(dir: &Path, chain: &str) -> PathBuf {
    let shard = chain.get(..2).unwrap_or("00");
    dir.join("blocks").join(shard).join(format!("{chain}.bin"))
}

/// State sidecars, same sharding.
pub fn state_path(dir: &Path, chain: &str) -> PathBuf {
    let shard = chain.get(..2).unwrap_or("00");
    dir.join("states").join(shard).join(format!("{chain}.bin"))
}

/// A chain is a filesystem name: [`blob_path`], [`state_path`] and [`shard_of`] derive their
/// paths from it, and `trim` unlinks whatever those paths say. What this pool writes is
/// `block_chains`' SHA-256 hex, so anything else is corruption or an edited manifest, and it
/// is refused before a path is ever built from it: a `..` or `/` in a chain would aim an unlink
/// outside the cache, and a multi-byte prefix would panic the `..2` slice. The length bound is
/// the digest's own (a shorter hex string is what the unit fixtures name chains with, and the
/// property being checked - separators, traversal, dot-prefixed names - holds at any length).
fn chain_ok(chain: &str) -> bool {
    (2..=64).contains(&chain.len()) && chain.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The manifest shard holding a chain's entry: the same first-byte pair the paths shard by.
fn shard_of(chain: &str) -> String {
    chain.get(..2).unwrap_or("00").to_string()
}

fn shard_name(shard: &str) -> String {
    format!("manifest-{shard}.json")
}

/// Signature match, with the format-3 migration: an entry that carries no `pack` and
/// otherwise agrees with the live model was written by this pack before the fingerprint
/// existed - it enters the index re-signed (and the next shard flush makes that durable).
/// The trust is scoped to the legacy layout: a v4 manifest with a `pack`-less entry is
/// corruption (or a downgrade attack), not history, and stays foreign.
fn sig_matches(e: &Signature, live: &Signature, legacy_layout: bool) -> bool {
    e == live || (legacy_layout && e.pack.is_empty() && live_legacy_eq(e, live))
}

fn live_legacy_eq(e: &Signature, live: &Signature) -> bool {
    e.model == live.model
        && e.digest == live.digest
        && e.quant == live.quant
        && e.block_bytes == live.block_bytes
        && e.block_tokens == live.block_tokens
}

/// Read every manifest shard and count what is actually on the fly (a killed flusher can
/// leave an entry without a file: those drop out here rather than failing a request later).
///
/// Entries whose signature does not match this server's model stay out of the map the engine
/// reads from, but they are returned in [`Foreign`] so the writer can keep attesting them:
/// their model owns the bytes, and this boot must neither un-index them nor spend its cap on
/// them beyond the directory wall that [`trim`] enforces.
pub fn scan(
    cfg: &ConvDiskCfg,
    live: Option<&Signature>,
) -> (HashMap<String, BlockEntry>, Foreign, Scanned) {
    let mut blocks: HashMap<String, BlockEntry> = HashMap::new();
    let (mut st_keep, mut bytes, mut missing, mut foreign, mut stranded) =
        (0usize, 0u64, 0usize, 0usize, 0usize);
    let mut foreign_bytes = 0u64;
    let keep_foreign = live.is_some();
    let mut migrated = 0usize;
    let mut states: HashMap<String, StateEntry> = HashMap::new();
    let mut fblocks: HashMap<String, BlockEntry> = HashMap::new();
    let mut fstates: HashMap<String, StateEntry> = HashMap::new();
    let shards = fs_shards(&cfg.dir);
    for path in shards {
        let Ok(raw) = fs::read(&path) else { continue };
        let m = match serde_json::from_slice::<Manifest>(&raw) {
            Ok(m) if m.format == FORMAT || m.format == FORMAT_LEGACY => m,
            _ => continue,
        };
        let legacy = m.format == FORMAT_LEGACY;
        for e in m.blocks {
            if !chain_ok(&e.chain) || e.bytes == 0 || e.tokens.is_empty() {
                missing += 1;
                continue;
            }
            if live.is_some_and(|l| !sig_matches(&e.sig, l, legacy)) {
                foreign += 1;
                if keep_foreign && blob_path(&cfg.dir, &e.chain).exists() {
                    foreign_bytes += e.bytes;
                    fblocks.entry(e.chain.clone()).or_insert(e);
                }
                continue;
            }
            // Matching the signature is not enough: the pool asks for `live.block_bytes` per
            // block when it places one, so an entry of any other length can never be hydrated,
            // and `conv_hydrate_block` would refuse it mid-placement and abort the whole revive.
            // Stop it at the index instead, where a miss simply shortens the walk.
            if live.is_some_and(|l| e.bytes != l.block_bytes) {
                stranded += 1;
                // Un-indexing alone is not a neutral act: the bytes fall outside the ledger
                // `trim` measures, which is how a tier outgrows its cap with nobody able to
                // reclaim them. Retire the file with the record - but only when the file is
                // itself the wrong length, since a record that merely lies about a whole blob
                // leaves bytes the adopt path will re-sign and use. The scan runs ahead of
                // `take_writer`, so no thread of this boot writes behind it; a foreign entry
                // takes the `foreign` arm above, which deletes nothing.
                if let Some(l) = live {
                    let path = blob_path(&cfg.dir, &e.chain);
                    if !fs::metadata(&path).is_ok_and(|m| m.len() == l.block_bytes) {
                        let _ = fs::remove_file(&path);
                    }
                }
                continue;
            }
            if !blob_path(&cfg.dir, &e.chain).exists() {
                missing += 1;
                continue;
            }
            let mut e = e;
            if let Some(l) = live
                && e.sig != *l
            {
                e.sig = l.clone();
                migrated += 1;
            }
            bytes += e.bytes;
            blocks.insert(e.chain.clone(), e);
        }
        for s in m.states {
            let keep = chain_ok(&s.chain)
                && s.bytes > 0
                && live.is_none_or(|l| sig_matches(&s.sig, l, legacy))
                && state_path(&cfg.dir, &s.chain).exists();
            if keep {
                st_keep += 1;
                bytes += s.bytes;
                let mut s = s;
                if let Some(l) = live
                    && s.sig != *l
                {
                    s.sig = l.clone();
                    migrated += 1;
                }
                states.insert(s.chain.clone(), s);
            } else {
                missing += 1;
                if keep_foreign
                    && chain_ok(&s.chain)
                    && s.bytes > 0
                    && live.is_some_and(|l| !sig_matches(&s.sig, l, legacy))
                    && state_path(&cfg.dir, &s.chain).exists()
                {
                    // Not missing: somebody else's state, present and worth keeping named.
                    missing -= 1;
                    foreign += 1;
                    foreign_bytes += s.bytes;
                    fstates.entry(s.chain.clone()).or_insert(s);
                }
            }
        }
    }
    let found = blocks.len();
    (
        blocks,
        Foreign {
            blocks: fblocks,
            states: fstates,
        },
        Scanned {
            blocks: found,
            states: st_keep,
            bytes: bytes + foreign_bytes,
            foreign_bytes,
            missing,
            foreign,
            stranded,
            migrated,
        },
    )
}

fn fs_shards(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.file_name().is_some_and(|n| {
                let n = n.to_string_lossy();
                n.starts_with("manifest-") && n.ends_with(".json")
            }) {
                out.push(p);
            }
        }
    }
    out
}

/// `--conv-disk` given: make sure the tree exists and report what survived the last run.
/// The state cache reads it; hydration walks the returned map.
#[allow(clippy::too_many_arguments)]
pub fn boot(
    dir: &Path,
    gib: f64,
    ttl_min: u64,
    restore: bool,
    verify_threads: usize,
    state_stride: usize,
    pending_gib: f64,
    state_cache_mib: u64,
) -> Option<(ConvDiskCfg, Scanned)> {
    let cfg = ConvDiskCfg {
        dir: dir.to_path_buf(),
        gib,
        ttl_min,
        restore,
        verify_threads,
        state_stride,
        pending_gib,
        state_cache_mib,
    };
    for sub in ["blocks", "states", "pending"] {
        if let Err(e) = fs::create_dir_all(cfg.dir.join(sub)) {
            tracing::warn!("conv tier: {sub} under {}: {e}", cfg.dir.display());
            return None;
        }
    }
    // A killed writer leaves `pending/` littered: those files were never linked in and the
    // scan ignores the directory, so boot clears it (oMLX's startup scan does the same).
    if let Ok(rd) = fs::read_dir(cfg.dir.join("pending")) {
        let mut gone = 0usize;
        for e in rd.flatten() {
            if e.path().is_file() && fs::remove_file(e.path()).is_ok() {
                gone += 1;
            }
        }
        if gone > 0 {
            tracing::info!("conv tier: cleared {gone} interrupted pending writes");
        }
    }
    let st = scan(&cfg, None).2;
    tracing::info!(
        // Neither `foreign` nor `stranded` here: the opener runs before any pool exists, so both
        // counts would read 0 whatever the directory holds. The live line in `lm.rs`, printed
        // once the signature (and so the real `kv_block_bytes`) exists, is the one to act on.
        "conv tier: {} blocks {} states {:.1} GiB on disk ({} missing), restore {}",
        st.blocks,
        st.states,
        st.bytes as f64 / (1u64 << 30) as f64,
        st.missing,
        if cfg.restore { "on" } else { "off" },
    );
    Some((cfg, st))
}

/// Where a dumped slice lives: pinned host memory the worker may address directly, or one
/// device's VRAM, read out on the worker's own non-blocking stream.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Mem {
    Host,
    Dev(#[cfg_attr(not(feature = "cuda"), allow(dead_code))] u32),
}

/// A byte range of a live pool tensor: a bare address, so this and [`BlockJob`] are the
/// engine's own boundary and not crate API (`pub(crate)` throughout) - a caller outside this
/// module could name a range it does not own, and the worker would copy it. The contract the
/// engine keeps by construction: the pool outlives the tier (`Lm` owns the pools, the worker is
/// joined before they drop), and the block's pool reference is held from `queue_blocks` until
/// its id comes back from [`ConvTier::drain_acks`], so nothing frees a range mid-gather.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Slice {
    pub(crate) ptr: usize,
    pub(crate) len: usize,
    pub(crate) mem: Mem,
}

/// One prompt's finished blocks, in chain order, with the block ids whose pool references
/// the engine took at queue time (returned by [`ConvTier::drain_acks`] once written).
pub(crate) struct BlockJob {
    pub(crate) id: u32,
    pub(crate) slices: Vec<Slice>,
    pub(crate) tokens: Vec<u32>,
    pub(crate) chain: String,
    pub(crate) prev: Option<String>,
}

/// A saved state's bytes, copied on the engine thread (a saved slot is overwritten by the
/// next store), with the token count and chain of its save point.
pub(crate) struct StateJob {
    pub(crate) bytes: Vec<u8>,
    pub(crate) tokens: u64,
    pub(crate) chain: String,
}

enum Job {
    Blocks(Vec<BlockJob>),
    States(Vec<StateJob>),
    /// [`ConvTier::forget`]: what was queued before it is written by now.
    Forget(Vec<String>),
    /// Shutdown: land what is already queued, flush the shards, exit. [`ConvTier::close`]
    /// sends this and joins the writer, so nothing is gathered after the engine frees pools.
    Quit,
}

/// The state sidecars this boot has already verified, kept in host RAM.
///
/// A sidecar is content-addressed - the chain names it, the key is the hash of its bytes - so
/// once a `(chain, key)` pair has passed verification on this boot, its bytes are a fixed fact:
/// re-hashing them on the next revive buys nothing the integrity gate still has. The cache is
/// per-process, so it never claims to vouch for bytes a *later* boot reads: the gate stays
/// exactly one full verification per (chain, key) per boot, which is where it stands today.
///
/// Eviction is LRU against `--conv-state-cache-mib`; the hit path trades the ~0.85 s
/// read-and-hash for one memcpy (25-40 ms at 113 MiB, `docs/ac922-revive-state-cache.md`).
#[derive(Default)]
pub struct StateCache {
    budget: u64,
    bytes: u64,
    entries: std::collections::VecDeque<(String, String, Arc<Vec<u8>>)>,
}

impl StateCache {
    fn new(mib: u64) -> Self {
        StateCache {
            budget: mib.saturating_mul(1u64 << 20),
            ..Default::default()
        }
    }

    fn get(&mut self, chain: &str, key: &str) -> Option<Arc<Vec<u8>>> {
        let at = self
            .entries
            .iter()
            .position(|(c, k, _)| c == chain && k == key)?;
        let e = self.entries.remove(at)?;
        let bytes = Arc::clone(&e.2);
        self.entries.push_back(e);
        Some(bytes)
    }

    fn put(&mut self, chain: &str, key: &str, bytes: Arc<Vec<u8>>) {
        if self.budget == 0 || self.entries.iter().any(|(c, k, _)| c == chain && k == key) {
            return;
        }
        self.bytes += bytes.len() as u64;
        self.entries
            .push_back((chain.to_string(), key.to_string(), bytes));
        // Evict to the newest entry even when one sidecar exceeds the whole budget: a budget
        // below a single state is a small setting, not a second way to say off (0 is off).
        while self.bytes > self.budget && self.entries.len() > 1 {
            if let Some(old) = self.entries.pop_front() {
                self.bytes -= old.2.len() as u64;
            }
        }
    }

    fn drop_chain(&mut self, chain: &str) {
        if self.entries.iter().any(|(c, _, _)| c == chain) {
            self.entries.retain(|(c, _, _)| c != chain);
            self.bytes = self.entries.iter().map(|e| e.2.len() as u64).sum();
        }
    }
}

/// The tier, shared between the engine loop (queue, match, ack) and its writer thread.
#[derive(Clone)]
pub struct ConvTier {
    inner: Arc<Inner>,
}

struct Inner {
    cfg: ConvDiskCfg,
    sig: Signature,
    tx: Sender<Job>,
    /// Block chains already on disk or in the queue: `queue_blocks` skips them, which is
    /// the tier's dedup (two sessions, one shared prompt) and its idempotence.
    chains: Mutex<HashSet<String>>,
    state_chains: Mutex<HashSet<String>>,
    /// Entries, by chain; the writer thread owns updates, the engine reads for hydrate.
    blocks: Mutex<HashMap<String, BlockEntry>>,
    states: Mutex<HashMap<String, StateEntry>>,
    /// Another model's entries, carried through [`flush`] so a shard rewrite cannot un-index
    /// a blob this boot does not own, and measured by [`trim`] so the cap stays a wall around
    /// the directory rather than around this pack's share of it.
    foreign_blocks: Mutex<HashMap<String, BlockEntry>>,
    foreign_states: Mutex<HashMap<String, StateEntry>>,
    /// Blocks whose files are on disk: the engine gives their pool references back.
    acks: Mutex<Vec<u32>>,
    bytes: Mutex<u64>,
    /// Bytes in the writer queue (materialized or promised): the backpressure gauge
    /// against `pending_max()` (a bounded pending buffer, as oMLX has).
    pending: AtomicU64,
    /// Held for the tier's whole life: the exclusive `flock` that makes this boot the only
    /// writer of `cfg.dir`. See [`take_writer`].
    _lock: fs::File,
    /// [`ConvTier::close`]: the engine's pools are going away, so queue nothing else.
    closed: AtomicBool,
    /// [`ConvTier::stop_by`]: from then on the writer drops what is queued instead of writing it.
    stop_by: OnceLock<Instant>,
    /// Shards a repair retired an entry from, or a [`ConvTier::touch`] refreshed: the writer
    /// merges these into its own dirty set, so a hydrate-side change reaches the manifest without a second thread renaming a
    /// shard file the writer may be writing at the same moment.
    extra_dirty: Mutex<HashSet<String>>,
    /// The writer's handle, taken and joined by [`ConvTier::close`].
    join: Mutex<Option<std::thread::JoinHandle<()>>>,
    stats: ConvStats,
    /// The whole disk `cfg.dir` sits on, resolved once at start (sysfs walk; the directory
    /// does not move under a running server). `None` on a filesystem with no backing block
    /// device, where the diskshare gauges read 0.
    disk: Option<crate::hw::disk::Disk>,
    /// The last successful whole-disk sample (read, write), `None` until one exists: where a
    /// transient counter read fails, the snapshot repeats the last good sample instead of a 0,
    /// which the dashboard's window would otherwise charge as a lifetime of traffic arriving
    /// in one interval. With no good sample yet the snapshot says so (None) rather than
    /// publishing a false zero baseline.
    disk_last: Mutex<Option<(u64, u64)>>,
    /// Sidecar bytes verified on this boot (see [`StateCache`]).
    state_cache: Mutex<StateCache>,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

impl ConvTier {
    /// Bring the tier up: seed the index from the boot scan and start the writer thread.
    /// The thread only ends at [`ConvTier::close`], which joins it: dropping every handle
    /// cannot disconnect the channel, because the thread itself holds the `Arc<Inner>` that
    /// owns the sender.
    /// Returns `None` when another live engine owns the directory (see [`take_writer`]): the
    /// boot runs without the cold tier rather than corrupting the owner's index.
    pub fn start(
        cfg: ConvDiskCfg,
        scanned: HashMap<String, BlockEntry>,
        foreign: Foreign,
        sig: Signature,
    ) -> Option<ConvTier> {
        let lock = take_writer(&cfg.dir)?;
        let (tx, rx) = mpsc::channel();
        let total: u64 = scanned.values().map(|e| e.bytes).sum();
        let mut fblocks = foreign.blocks;
        let mut fstates = foreign.states;
        // Whatever the live signature does cover is ours, not theirs: an entry in both maps
        // would be attested twice by `flush` and counted twice against the cap.
        fblocks.retain(|c, _| !scanned.contains_key(c));
        let mut state_chains = HashSet::new();
        let mut states = HashMap::new();
        // Re-read the state sidecars the boot scan counted (few of them).
        for path in fs_shards(&cfg.dir) {
            let Ok(raw) = fs::read(&path) else { continue };
            let m = match serde_json::from_slice::<Manifest>(&raw) {
                Ok(m) if m.format == FORMAT || m.format == FORMAT_LEGACY => m,
                _ => continue,
            };
            let legacy = m.format == FORMAT_LEGACY;
            for s in m.states {
                if chain_ok(&s.chain)
                    && s.bytes > 0
                    && sig_matches(&s.sig, &sig, legacy)
                    && state_path(&cfg.dir, &s.chain).exists()
                {
                    let mut s = s;
                    if s.sig != sig {
                        s.sig = sig.clone();
                    }
                    state_chains.insert(s.chain.clone());
                    states.insert(s.chain.clone(), s);
                }
            }
        }
        fstates.retain(|c, _| !states.contains_key(c));
        // Our state sidecars belong to the wall as much as our blocks do: `trim` compares
        // `bytes` to `cap_bytes()`, so leaving them out let the directory settle a full state
        // tier above `--conv-disk-gib` and stay there (measured: 512 nominal against 744 on
        // disk, 196 GiB of it invisible to every trim pass).
        let total = total.saturating_add(states.values().map(|s| s.bytes).sum::<u64>());
        let fb: u64 = fblocks.values().map(|e| e.bytes).sum();
        let fs: u64 = fstates.values().map(|e| e.bytes).sum();
        let chains: HashSet<String> = scanned.keys().cloned().collect();
        let state_cache = StateCache::new(cfg.state_cache_mib);
        let disk_dev = crate::hw::disk::device_of(&cfg.dir, std::path::Path::new("/sys"));
        let inner = Arc::new(Inner {
            cfg,
            sig,
            tx,
            chains: Mutex::new(chains),
            state_chains: Mutex::new(state_chains),
            blocks: Mutex::new(scanned),
            states: Mutex::new(states),
            foreign_blocks: Mutex::new(fblocks),
            foreign_states: Mutex::new(fstates),
            acks: Mutex::new(Vec::new()),
            // The cap is the directory: this pack's bytes plus what the neighbours left named.
            bytes: Mutex::new(total + fb + fs),
            pending: AtomicU64::new(0),
            _lock: lock,
            closed: AtomicBool::new(false),
            stop_by: OnceLock::new(),
            extra_dirty: Mutex::new(HashSet::new()),
            join: Mutex::new(None),
            stats: ConvStats::default(),
            disk: disk_dev,
            disk_last: Mutex::new(None),
            state_cache: Mutex::new(state_cache),
        });
        let me = inner.clone();
        let join = std::thread::Builder::new()
            .name("conv-tier".into())
            .spawn(move || writer(me, rx))
            .expect("spawn conv-tier");
        *inner.join.lock().unwrap() = Some(join);
        Some(ConvTier { inner })
    }

    pub fn sig(&self) -> &Signature {
        &self.inner.sig
    }

    pub fn cfg(&self) -> &ConvDiskCfg {
        &self.inner.cfg
    }

    pub fn stats(&self) -> &ConvStats {
        &self.inner.stats
    }

    pub fn stats_snapshot(&self) -> ConvTierSnap {
        let mut s = self.inner.stats.snapshot();
        s.pending_bytes = self.inner.pending.load(Ordering::Relaxed);
        s.state_cache_bytes = self.inner.state_cache.lock().unwrap().bytes;
        s.held_bytes = *self.inner.bytes.lock().unwrap();
        s.cap_bytes = self.inner.cfg.cap_bytes();
        if let Some(d) = &self.inner.disk {
            // One guard across the whole sample: two overlapping snapshots must not store
            // their baselines out of order, which would make the next good read charge the
            // crossed gap as fresh interval traffic.
            let mut last = self.inner.disk_last.lock().unwrap();
            match crate::hw::disk::counters_of(d, std::path::Path::new("/proc")) {
                Some(c) => {
                    s.disk_read_bytes = Some(c.read_bytes());
                    s.disk_write_bytes = Some(c.write_bytes());
                    *last = Some((c.read_bytes(), c.write_bytes()));
                }
                // A failed read repeats the last good sample; nothing moved in the gap. With
                // no good sample yet the snapshot stays None, so the first read establishes a
                // baseline instead of charging its lifetime total as one interval.
                None => {
                    s.disk_read_bytes = last.map(|(r, _)| r);
                    s.disk_write_bytes = last.map(|(_, w)| w);
                }
            }
        }
        s
    }

    /// How to say the tier's disk on one line (`nvme0n1 Dell PM1725b ssd`), `None` where the
    /// tier's directory has no block device under sysfs. The header carries it so the panel
    /// names the media the tier's bytes go to.
    pub fn disk_desc(&self) -> Option<String> {
        let d = self.inner.disk.as_ref()?;
        let media = match d.rotational {
            Some(true) => "hdd",
            Some(false) => "ssd",
            None => "disk",
        };
        let name = &d.name;
        Some(match &d.model {
            Some(m) => format!("{name} {m} {media}"),
            None => format!("{name} {media}"),
        })
    }

    /// Queue a prompt's finished blocks. Chains already stored or queued are skipped (the
    /// ids of blocks skipped this way are acked immediately: their references were taken
    /// for the queue and nothing else is pending on them).
    pub(crate) fn queue_blocks(&self, mut jobs: Vec<BlockJob>) {
        if self.inner.closed.load(Ordering::Relaxed) {
            // [`ConvTier::close`] has run: the pools these addresses live in are on their way
            // out. Hand the references back and dump nothing.
            let mut acks = self.inner.acks.lock().unwrap();
            for j in &jobs {
                acks.push(j.id);
            }
            return;
        }
        {
            let mut chains = self.inner.chains.lock().unwrap();
            jobs.retain(|j| {
                if chains.contains(&j.chain) {
                    self.inner.acks.lock().unwrap().push(j.id);
                    false
                } else {
                    chains.insert(j.chain.clone());
                    true
                }
            });
        }
        if jobs.is_empty() {
            return;
        }
        // Backpressure (a capped pending buffer, as oMLX has): past the ceiling this dump steps
        // aside whole - ids ack straight back, chains stay unclaimed, and a later prompt
        // completion or eviction queues the blocks again. The engine thread never waits.
        let n: u64 = jobs
            .iter()
            .flat_map(|j| j.slices.iter().map(|s| s.len as u64))
            .sum();
        let cap = self.inner.cfg.pending_max();
        let pending = self.inner.pending.fetch_add(n, Ordering::Relaxed) + n;
        if cap > 0 && pending > cap {
            self.inner.pending.fetch_sub(n, Ordering::Relaxed);
            self.inner
                .stats
                .dumps_backpressured
                .fetch_add(jobs.len() as u64, Ordering::Relaxed);
            let mut chains = self.inner.chains.lock().unwrap();
            let mut acks = self.inner.acks.lock().unwrap();
            for j in &jobs {
                chains.remove(&j.chain);
                acks.push(j.id);
            }
            return;
        }
        if self.inner.tx.send(Job::Blocks(jobs)).is_err() {
            self.inner.pending.fetch_sub(n, Ordering::Relaxed);
            tracing::warn!("conv tier: writer gone, block dumps dropped");
        }
    }

    pub(crate) fn queue_state(&self, job: StateJob) {
        if self.inner.closed.load(Ordering::Relaxed) {
            return;
        }
        {
            let mut chains = self.inner.state_chains.lock().unwrap();
            if chains.contains(&job.chain) {
                return;
            }
            chains.insert(job.chain.clone());
        }
        let n = job.bytes.len() as u64;
        let cap = self.inner.cfg.pending_max();
        let pending = self.inner.pending.fetch_add(n, Ordering::Relaxed) + n;
        if cap > 0 && pending > cap {
            self.inner.pending.fetch_sub(n, Ordering::Relaxed);
            self.inner.state_chains.lock().unwrap().remove(&job.chain);
            self.inner
                .stats
                .dumps_backpressured
                .fetch_add(1, Ordering::Relaxed);
            return;
        }
        if self.inner.tx.send(Job::States(vec![job])).is_err() {
            self.inner.pending.fetch_sub(n, Ordering::Relaxed);
        }
    }

    /// The ids whose files are on disk (or dropped): the engine decrefs their blocks.
    pub fn drain_acks(&self) -> Vec<u32> {
        std::mem::take(&mut *self.inner.acks.lock().unwrap())
    }

    /// The process is stopping: at `by` the writer drops what it has not written yet, so that
    /// [`ConvTier::close`] does not wait for a long queue on a slow disk. The file it is writing
    /// then is finished and the index saved, so a stuck disk can hold the exit longer: a second
    /// stop signal ends it. The first call counts.
    pub fn stop_by(&self, by: Instant) {
        let _ = self.inner.stop_by.set(by);
    }

    /// End the writer thread and wait for it: what is already queued is gathered and
    /// flushed first (until [`ConvTier::stop_by`], if set), so every read of pool memory
    /// happens while the engine still owns it.
    /// Call this before the pools drop - `impl Drop for Worker` does, ahead of the field
    /// drops - and not from the writer itself. Idempotent.
    pub fn close(&self) {
        if self.inner.closed.swap(true, Ordering::SeqCst) {
            return;
        }
        let pending = self.inner.pending.load(Ordering::Relaxed);
        if pending > 0 && !self.inner.late() {
            let limit = self.inner.stop_by.get().map_or(String::new(), |by| {
                let left = by.saturating_duration_since(Instant::now());
                format!(
                    " for at most {} s (--shutdown-timeout-secs), another stop signal ends it at once",
                    left.as_secs_f64().ceil()
                )
            });
            tracing::info!(
                "conv tier: writing the last {} MiB of conversations to disk{limit}",
                pending >> 20
            );
        }
        let _ = self.inner.tx.send(Job::Quit);
        if let Some(handle) = self.inner.join.lock().unwrap().take() {
            // Bounded by `stop_by` (but for one file and the index), without one by the pending
            // cap: only the queue is left.
            let _ = handle.join();
        }
    }

    /// The entry serving `chain`, if the tier has one whose blob is on disk.
    pub fn block(&self, chain: &str) -> Option<BlockEntry> {
        let e = self.inner.blocks.lock().unwrap().get(chain).cloned();
        e.filter(|_| blob_path(&self.inner.cfg.dir, chain).exists())
    }

    /// Whether the chain is stored or already queued: the engine skips building the
    /// slices of blocks the tier would drop at `queue_blocks` anyway.
    pub fn have(&self, chain: &str) -> bool {
        self.inner.chains.lock().unwrap().contains(chain)
    }

    /// Whether a state for the chain is stored or already queued: the engine skips copying a
    /// state off the GPUs that [`ConvTier::queue_state`] would drop anyway.
    pub fn have_state(&self, chain: &str) -> bool {
        self.inner.state_chains.lock().unwrap().contains(chain)
    }

    pub fn state(&self, chain: &str) -> Option<StateEntry> {
        let e = self.inner.states.lock().unwrap().get(chain).cloned();
        e.filter(|_| state_path(&self.inner.cfg.dir, chain).exists())
    }

    /// A match or a hydrate touched these chains: move them to the LRU head and count the
    /// sighting toward protection (see [`BlockEntry::hits`], [`trim`]). The shards they
    /// live in go dirty, so the refreshed clock reaches the manifest at the writer's next flush
    /// (or at shutdown) instead of dying with the boot: a revive-only run writes no blocks of
    /// its own, and without this its restart would evict by the old write times.
    pub fn touch(&self, chains: &[String]) {
        let now = now_ms();
        let mut shards: HashSet<String> = HashSet::new();
        let mut b = self.inner.blocks.lock().unwrap();
        for c in chains {
            if let Some(e) = b.get_mut(c) {
                e.last_used_ms = now;
                e.hits = e.hits.saturating_add(1).min(3);
                shards.insert(shard_of(c));
            }
        }
        drop(b);
        let mut s = self.inner.states.lock().unwrap();
        for c in chains {
            if let Some(e) = s.get_mut(c) {
                e.last_used_ms = now;
                e.hits = e.hits.saturating_add(1).min(3);
                shards.insert(shard_of(c));
            }
        }
        drop(s);
        if !shards.is_empty() {
            self.inner.extra_dirty.lock().unwrap().extend(shards);
        }
    }

    /// Retire a block the index attests wrongly (its blob is not those bytes), and free the
    /// chain so the next prompt ending here re-dumps it under a key the file really holds.
    /// The read refused it already; leaving it named makes every future revive pay that read
    /// to be told no again.
    pub fn repair_block(&self, chain: &str) {
        if self.inner.retire_block(chain) {
            self.inner
                .stats
                .blobs_repaired
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// [`Self::repair_block`] for a state sidecar: the `revive aborted` path's other half.
    pub fn repair_state(&self, chain: &str) {
        if self.inner.retire_state(chain) {
            self.inner
                .stats
                .states_repaired
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Drops the blocks and states of `chains`, stored or still queued: a sequence whose cache
    /// may be bad (#1496). Those queued go once the writer has passed them.
    pub fn forget(&self, chains: Vec<String>) {
        for c in &chains {
            self.inner.retire_block(c);
            self.inner.retire_state(c);
        }
        if !chains.is_empty() {
            let _ = self.inner.tx.send(Job::Forget(chains));
        }
    }

    /// The bytes of a sidecar verified earlier on this boot. A hit skips the read and the
    /// ~0.85 s hash. Every read is counted, including the ones a zero budget declines: the
    /// control arm needs its denominator, or `hit = miss = 0` reads as a boot that never
    /// revived anything instead of a cache that was off.
    pub fn state_cached(&self, chain: &str, key: &str) -> Option<Vec<u8>> {
        if self.inner.cfg.state_cache_mib == 0 {
            self.inner
                .stats
                .state_cache_miss
                .fetch_add(1, Ordering::Relaxed);
            return None;
        }
        match self.inner.state_cache.lock().unwrap().get(chain, key) {
            Some(b) => {
                self.inner
                    .stats
                    .state_cache_hit
                    .fetch_add(1, Ordering::Relaxed);
                Some(Arc::unwrap_or_clone(b))
            }
            None => {
                self.inner
                    .stats
                    .state_cache_miss
                    .fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Holds bytes that just passed verification. Never called with unverified bytes: the
    /// one call site gates it on `read_state_verified` returning `Some`.
    pub fn state_remember(&self, chain: &str, key: &str, bytes: &[u8]) {
        if self.inner.cfg.state_cache_mib == 0 {
            return;
        }
        // Freshness gate: a reader can still be hashing bytes `trim` has already retired, and
        // putting them back would evict a live entry with bytes no plan can name any more.
        // Admit them only while the index still holds this generation.
        if !self
            .inner
            .states
            .lock()
            .unwrap()
            .get(chain)
            .is_some_and(|e| e.key == key)
        {
            return;
        }
        self.inner
            .state_cache
            .lock()
            .unwrap()
            .put(chain, key, Arc::new(bytes.to_vec()));
    }
}

/// Read `job`'s slices into one buffer: host ranges by direct copy, device ranges on the
/// worker's non-blocking stream (the engine's streams never wait on us, and its writes to
/// a dumped block were ordered before queueing: logits had been read for that step).
#[cfg_attr(not(feature = "cuda"), allow(unused_variables, unused_mut))]
fn gather(slices: &[Slice], streams: &mut HashMap<u32, *mut std::ffi::c_void>) -> Option<Vec<u8>> {
    let total: usize = slices.iter().map(|s| s.len).sum();
    let mut out = vec![0u8; total];
    let mut at = 0usize;
    let mut used: Vec<u32> = Vec::new();
    // A failure is recorded, not returned. An async copy started on one device is still
    // running when the call to another fails, and a pageable D2H is not guaranteed complete on
    // return: dropping the destination (and acknowledging the source references) before it
    // settles is a write into freed memory. So every branch falls through to the synchronize
    // loop below, and `out` only drops after it.
    let mut failed = false;
    for s in slices {
        let dst = out.as_mut_ptr().cast::<u8>().wrapping_add(at);
        match s.mem {
            Mem::Host => unsafe {
                std::ptr::copy_nonoverlapping(s.ptr as *const u8, dst, s.len);
            },
            #[cfg(feature = "cuda")]
            Mem::Dev(d) => {
                let Some(stream) = device_stream(d, streams) else {
                    tracing::warn!("conv tier: no stream for device {d}");
                    failed = true;
                    break;
                };
                unsafe {
                    cuda::cudaSetDevice(d as std::os::raw::c_int);
                    let e = cuda::cudaMemcpyAsync(
                        dst.cast(),
                        s.ptr as *const std::ffi::c_void,
                        s.len,
                        cuda::D2H,
                        stream,
                    );
                    if e != 0 {
                        tracing::warn!("conv tier: d2h error {e}");
                        failed = true;
                        break;
                    }
                }
                if !used.contains(&d) {
                    used.push(d);
                }
            }
            #[cfg(not(feature = "cuda"))]
            Mem::Dev(_) => {
                failed = true;
                break;
            }
        }
        at += s.len;
    }
    #[cfg(feature = "cuda")]
    for d in used {
        if let Some(s) = streams.get(&d) {
            unsafe {
                cuda::cudaSetDevice(d as std::ffi::c_int);
                let e = cuda::cudaStreamSynchronize(*s);
                if e != 0 {
                    tracing::warn!("conv tier: stream sync {e}");
                    // Keep settling the rest: a sync that reports an error does not say the
                    // other devices' copies are done.
                    failed = true;
                }
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = &used;
    if failed {
        return None;
    }
    Some(out)
}

#[cfg(feature = "cuda")]
fn device_stream(
    d: u32,
    streams: &mut HashMap<u32, *mut std::ffi::c_void>,
) -> Option<*mut std::ffi::c_void> {
    if let Some(s) = streams.get(&d) {
        return Some(*s);
    }
    let mut s: *mut std::ffi::c_void = std::ptr::null_mut();
    unsafe {
        cuda::cudaSetDevice(d as std::os::raw::c_int);
        // cudaStreamNonBlocking = 1: never serializes with the engine's work.
        if cuda::cudaStreamCreateWithFlags(&mut s, 1) != 0 {
            tracing::warn!("conv tier: no stream on device {d}");
            return None;
        }
    }
    streams.insert(d, s);
    Some(s)
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::{c_int, c_uint, c_void};

    pub const D2H: c_int = 4;

    unsafe extern "C" {
        pub fn cudaSetDevice(d: c_int) -> c_int;
        pub fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            n: usize,
            kind: c_int,
            s: *mut c_void,
        ) -> c_int;
        pub fn cudaStreamCreateWithFlags(s: *mut *mut c_void, flags: c_uint) -> c_int;
        pub fn cudaStreamSynchronize(s: *mut c_void) -> c_int;
    }
}

/// Link a freshly written file into place, never over an existing one: a superseded writer
/// cannot replace a newer file.
/// The older file wins, so `Already` means our bytes lost: the index must then keep
/// describing what is on disk, not what we just gave up on.
enum Linked {
    Ours,
    Already,
}

/// `replace`: the file at `to` is attested by a foreign entry (another model, pack, plan or
/// `--deterministic` step settings; chains are token addresses, so those collide), and its
/// bytes are not ours to sign. Ours go over it (an atomic rename) and become the chain's.
fn link_once(tmp: &Path, to: &Path, replace: bool) -> std::io::Result<Linked> {
    let Some(p) = to.parent() else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "blob path has no parent directory",
        ));
    };
    fs::create_dir_all(p)?;
    if !replace && to.exists() {
        let _ = fs::remove_file(tmp);
        return Ok(Linked::Already);
    }
    // The durability order oMLX uses (`_fsync_parent_dir`): the manifest may name a file only
    // once the bytes and the directory entry are both on the platter.
    sync_file(tmp);
    fs::rename(tmp, to)?;
    sync_dir(p);
    Ok(Linked::Ours)
}

fn sync_file(path: &Path) {
    if let Ok(f) = fs::File::open(path) {
        let _ = f.sync_all();
    }
}

/// Claim the tier directory for this process: one exclusive `flock` on `writer.lock`, held for
/// as long as the tier lives. Without it two engines can own one index - `legion-lane.sh
/// restart` is `stop; sleep 5; start`, and a graceful stop is still draining its last request
/// while the next boot has already scanned and is queueing into the same files. Blobs are
/// write-once, but the manifest is renamed over, so the second flush leaves the index
/// attesting a key the first writer's bytes do not hold: `state sidecar verification failed`,
/// permanently, for every chain that collided (10 of 35 in the production tier).
/// `None` means somebody else is writing here: run with the cold tier off, not with two indexes.
fn take_writer(dir: &Path) -> Option<fs::File> {
    if let Err(e) = fs::create_dir_all(dir) {
        tracing::warn!("conv tier: {dir:?}: {e}: off for this boot");
        return None;
    }
    let path = dir.join("writer.lock");
    let file = match fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&path)
    {
        Ok(f) => f,
        Err(e) => {
            tracing::warn!("conv tier: {path:?}: {e}: off for this boot");
            return None;
        }
    };
    // Wait rather than fall over: the usual holder is the boot this one is restarting, still
    // draining its last request. Boot takes minutes, so a bounded wait here is free.
    for attempt in 0..10 {
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            return Some(file);
        }
        if attempt == 0 {
            tracing::info!("conv tier: {path:?} is held, waiting for the other engine to leave");
        }
        std::thread::sleep(Duration::from_millis(3_000));
    }
    tracing::warn!("conv tier: {path:?} is still held after 30 s, cold tier off for this boot");
    None
}

fn sync_dir(dir: &Path) {
    if let Ok(d) = fs::File::open(dir) {
        let _ = d.sync_all();
    }
}

/// What the writer had queued and did not write ([`ConvTier::stop_by`]).
#[derive(Default)]
struct Dropped {
    blocks: usize,
    states: usize,
    bytes: u64,
}

impl Inner {
    /// Whether [`ConvTier::stop_by`]'s time has come.
    fn late(&self) -> bool {
        self.stop_by.get().is_some_and(|by| Instant::now() >= *by)
    }
}

impl Inner {
    /// Drops a block's entry, its claim on the chain and its file. Whether there was an entry.
    fn retire_block(&self, chain: &str) -> bool {
        let e = self.blocks.lock().unwrap().remove(chain);
        self.chains.lock().unwrap().remove(chain);
        let Some(e) = e else { return false };
        let _ = fs::remove_file(blob_path(&self.cfg.dir, chain));
        self.retired(chain, e.bytes);
        true
    }

    /// [`Self::retire_block`] for a state.
    fn retire_state(&self, chain: &str) -> bool {
        let e = self.states.lock().unwrap().remove(chain);
        self.state_chains.lock().unwrap().remove(chain);
        self.state_cache.lock().unwrap().drop_chain(chain);
        let Some(e) = e else { return false };
        let _ = fs::remove_file(state_path(&self.cfg.dir, chain));
        self.retired(chain, e.bytes);
        true
    }

    fn retired(&self, chain: &str, bytes: u64) {
        let mut b = self.bytes.lock().unwrap();
        *b = b.saturating_sub(bytes);
        drop(b);
        self.extra_dirty.lock().unwrap().insert(shard_of(chain));
    }
}

fn writer(inner: Arc<Inner>, rx: mpsc::Receiver<Job>) {
    let mut streams: HashMap<u32, *mut std::ffi::c_void> = HashMap::new();
    let mut dirty: HashSet<String> = HashSet::new();
    let mut last_flush = Instant::now();
    let mut last_said = Instant::now();
    let mut dropped = Dropped::default();
    let mut done = |n: u64| {
        let left = inner.pending.fetch_sub(n, Ordering::Relaxed) - n;
        if !inner.closed.load(Ordering::Relaxed) {
            last_said = Instant::now();
        } else if last_said.elapsed() >= Duration::from_secs(5) && !inner.late() {
            last_said = Instant::now();
            tracing::info!("conv tier: {} MiB left to write", left >> 20);
        }
    };
    loop {
        let retired = std::mem::take(&mut *inner.extra_dirty.lock().unwrap());
        if !retired.is_empty() {
            dirty.extend(retired);
        }
        let first = match rx.recv_timeout(Duration::from_millis(1000)) {
            Ok(j) => j,
            Err(RecvTimeoutError::Disconnected) => break,
            Err(_) => {
                if last_flush.elapsed() > Duration::from_secs(5) && !dirty.is_empty() {
                    flush(&inner, &mut dirty);
                    last_flush = Instant::now();
                }
                continue;
            }
        };
        let mut batch = vec![first];
        batch.extend(rx.try_iter());
        let mut quit = false;
        for job in batch {
            match job {
                Job::Blocks(jobs) => {
                    for j in jobs {
                        let n: u64 = j.slices.iter().map(|s| s.len as u64).sum();
                        if inner.late() {
                            dropped.blocks += 1;
                            dropped.bytes += n;
                            inner.chains.lock().unwrap().remove(&j.chain);
                            inner.acks.lock().unwrap().push(j.id);
                        } else {
                            dump_block(&inner, &mut streams, j, &mut dirty);
                        }
                        done(n);
                    }
                }
                Job::States(jobs) => {
                    for j in jobs {
                        let n = j.bytes.len() as u64;
                        if inner.late() {
                            dropped.states += 1;
                            dropped.bytes += n;
                            inner.state_chains.lock().unwrap().remove(&j.chain);
                        } else {
                            dump_state(&inner, j, &mut dirty);
                        }
                        done(n);
                    }
                }
                Job::Forget(chains) => {
                    for c in &chains {
                        inner.retire_block(c);
                        inner.retire_state(c);
                    }
                }
                // Nothing is queued behind it: `closed` is set before `Quit` is sent.
                Job::Quit => quit = true,
            }
        }
        if quit {
            break;
        }
        trim(&inner, &mut dirty);
        if !dirty.is_empty() && last_flush.elapsed() > Duration::from_secs(2) {
            flush(&inner, &mut dirty);
            last_flush = Instant::now();
        }
    }
    // Shards a touch or a repair marked since the loop's last pass: the final flush is the
    // only one left to carry them.
    dirty.extend(std::mem::take(&mut *inner.extra_dirty.lock().unwrap()));
    flush(&inner, &mut dirty);
    if dropped.bytes > 0 {
        tracing::warn!(
            "conv tier: out of time, {} MiB not written ({} blocks, {} states); what is on disk \
             stays usable, the rest is computed again when its conversation returns",
            dropped.bytes >> 20,
            dropped.blocks,
            dropped.states
        );
    }
    #[cfg(feature = "cuda")]
    for (_, s) in streams {
        unsafe {
            cuda::cudaStreamSynchronize(s);
        }
    }
}

fn dump_block(
    inner: &Inner,
    streams: &mut HashMap<u32, *mut std::ffi::c_void>,
    j: BlockJob,
    dirty: &mut HashSet<String>,
) {
    let ack = |inner: &Inner| inner.acks.lock().unwrap().push(j.id);
    let Some(bytes) = gather(&j.slices, streams) else {
        inner.chains.lock().unwrap().remove(&j.chain);
        return ack(inner);
    };
    let key = sha256_hex(&bytes);
    let dir = &inner.cfg.dir;
    let tmp = dir.join("pending").join(format!("{}.bin", j.chain));
    let to = blob_path(dir, &j.chain);
    // A foreign entry names this file: adopting it would sign another plan's (or model's)
    // bytes with our signature, so a later revive would return them. Replace it instead.
    let replace = inner.foreign_blocks.lock().unwrap().contains_key(&j.chain);
    let linked = match fs::write(&tmp, &bytes).and_then(|_| link_once(&tmp, &to, replace)) {
        Ok(l) => l,
        Err(_) => {
            tracing::warn!("conv tier: block write failed");
            inner.chains.lock().unwrap().remove(&j.chain);
            return ack(inner);
        }
    };
    let n = bytes.len() as u64;
    match linked {
        Linked::Ours => {
            let entry = BlockEntry {
                chain: j.chain.clone(),
                key,
                prev: j.prev,
                tokens: j.tokens,
                bytes: n,
                sig: inner.sig.clone(),
                last_used_ms: now_ms(),
                hits: 0,
            };
            inner.blocks.lock().unwrap().insert(j.chain.clone(), entry);
            *inner.bytes.lock().unwrap() += n;
            dirty.insert(j.chain[..2].to_string());
            forget_foreign(inner, &j.chain, false);
        }
        // An earlier boot - typically the one `restart` is still draining while this one is
        // already scanning the same directory - owns these bytes. The manifest may not be
        // left attesting a key the blob does not hold, so index the file, not our buffer.
        Linked::Already => {
            inner.stats.index_conflicts.fetch_add(1, Ordering::Relaxed);
            let mut b = inner.blocks.lock().unwrap();
            if let Some(e) = b.get_mut(&j.chain) {
                e.last_used_ms = now_ms();
            } else if let Some(e) = adopt_block(inner, &j, &to) {
                let got = e.bytes;
                b.insert(j.chain.clone(), e);
                *inner.bytes.lock().unwrap() += got;
                dirty.insert(j.chain[..2].to_string());
                forget_foreign(inner, &j.chain, false);
            } else {
                // An incompatible conflict, not a lost race: the file on disk is a length this
                // pool can never place, so `adopt_block` refused to sign it and our bytes went
                // unpublished. Hold the claim and the chain is stranded for the whole boot -
                // `have()` answers for it while `block()` cannot serve it, so every later dump
                // is skipped and no revive can ever store it. Release it so the next prompt
                // completion retries: the conflict clears the moment the path frees (a shard
                // rewrite dropping the record, `trim` retiring the entry that names it), and a
                // retry then costs one gather against a chain this boot cannot serve anyway.
                // Do not unlink the loser here: the same directory can be draining an earlier
                // boot that still owns the file, and `scan` only ever names what a manifest
                // attests, so deleting on this side would break the other side's revives.
                drop(b);
                inner.chains.lock().unwrap().remove(&j.chain);
            }
        }
    }
    ack(inner);
}

fn dump_state(inner: &Inner, j: StateJob, dirty: &mut HashSet<String>) {
    let key = sha256_hex(&j.bytes);
    let dir = &inner.cfg.dir;
    let tmp = dir.join("pending").join(format!("s-{}.bin", j.chain));
    let to = state_path(dir, &j.chain);
    // As in `dump_block`: a foreign state's file is replaced, never adopted.
    let replace = inner.foreign_states.lock().unwrap().contains_key(&j.chain);
    let linked = match fs::write(&tmp, &j.bytes).and_then(|_| link_once(&tmp, &to, replace)) {
        Ok(l) => l,
        Err(_) => {
            tracing::warn!("conv tier: state write failed");
            inner.state_chains.lock().unwrap().remove(&j.chain);
            return;
        }
    };
    match linked {
        Linked::Ours => {
            let n = j.bytes.len() as u64;
            let entry = StateEntry {
                chain: j.chain.clone(),
                key,
                tokens: j.tokens,
                bytes: n,
                sig: inner.sig.clone(),
                last_used_ms: now_ms(),
                hits: 0,
            };
            inner.states.lock().unwrap().insert(j.chain.clone(), entry);
            *inner.bytes.lock().unwrap() += n;
            dirty.insert(j.chain[..2].to_string());
            forget_foreign(inner, &j.chain, true);
        }
        // Recurrent states are the case this was written for: the same chain genuinely can
        // carry two different bodies (a sequential cold pass and a concurrent revive put
        // different bytes behind the same token prefix), so a second writer here is normal -
        // and the first writer's file is the one the index must describe.
        Linked::Already => {
            inner.stats.index_conflicts.fetch_add(1, Ordering::Relaxed);
            let mut s = inner.states.lock().unwrap();
            if let Some(e) = s.get_mut(&j.chain) {
                e.last_used_ms = now_ms();
            } else if let Some(e) = adopt_state(inner, &j, &to) {
                let got = e.bytes;
                s.insert(j.chain.clone(), e);
                *inner.bytes.lock().unwrap() += got;
                dirty.insert(j.chain[..2].to_string());
                forget_foreign(inner, &j.chain, true);
            } else {
                // Same contract as the block arm: the file could not be read at all, so this
                // dump published nothing. Free the chain to be queued again rather than leave
                // it claimed and unnamed.
                drop(s);
                inner.state_chains.lock().unwrap().remove(&j.chain);
            }
        }
    }
}

/// Index a blob this boot did not write: its key is the hash of its own bytes, so reading
/// them is the only honest way to name them. `None` when the file cannot be read at all,
/// which leaves the chain unindexed (hydrate then treats it as gone instead of serving it).
fn adopt_block(inner: &Inner, j: &BlockJob, path: &Path) -> Option<BlockEntry> {
    let raw = fs::read(path).ok()?;
    // The file on disk is somebody's, but not necessarily a block this pool can place: a
    // truncated write still hashes to its own bytes, so it would pass every later check except
    // the placement itself. Refuse it here, at the moment we would have signed it.
    if raw.len() as u64 != inner.sig.block_bytes {
        inner.stats.blobs_stranded.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    Some(BlockEntry {
        chain: j.chain.clone(),
        key: sha256_hex(&raw),
        prev: j.prev.clone(),
        tokens: j.tokens.clone(),
        bytes: raw.len() as u64,
        sig: inner.sig.clone(),
        last_used_ms: now_ms(),
        hits: 0,
    })
}

fn adopt_state(inner: &Inner, j: &StateJob, path: &Path) -> Option<StateEntry> {
    let raw = fs::read(path).ok()?;
    Some(StateEntry {
        chain: j.chain.clone(),
        key: sha256_hex(&raw),
        tokens: j.tokens,
        bytes: raw.len() as u64,
        sig: inner.sig.clone(),
        last_used_ms: now_ms(),
        hits: 0,
    })
}

/// A chain this boot indexes is no longer a neighbour's. Drop the shadow entry the moment we
/// own one, so the cap counts those bytes once and `flush` writes a single row for the chain.
fn forget_foreign(inner: &Inner, chain: &str, state: bool) {
    if state {
        if let Some(e) = inner.foreign_states.lock().unwrap().remove(chain) {
            *inner.bytes.lock().unwrap() -= e.bytes;
        }
    } else if let Some(e) = inner.foreign_blocks.lock().unwrap().remove(chain) {
        *inner.bytes.lock().unwrap() -= e.bytes;
    }
}

/// The cap is the hard wall, and the wall is served with a segmented-LRU ranking:
/// foreign entries first, then entries a revive has never read (probationary) oldest-clock
/// first, then entries it has read twice or more (protected) - and protected entries join the
/// cull only once they crowd the tier past 75% of its own bytes, or the wall still stands
/// above the cap after the probationary segment is gone. Once state sidecars hold >=
/// [`STATE_PARTITION`]% of the cap they queue ahead of blocks at the segment head, and a dead
/// block cascades its chain descendants. `--conv-disk-ttl-min` ages entries out on the same pass.
///
/// A neighbour's entries are candidates too - the wall bounds the directory, not this pack's
/// share of it - and their blobs are unlinked like ours, which is what stops a geometry change
/// from leaving hundreds of gigabytes named by nobody.
fn trim(inner: &Inner, dirty: &mut HashSet<String>) {
    fn unlink_block(inner: &Inner, k: &str, foreign: bool, dirty: &mut HashSet<String>) {
        let e = if foreign {
            inner.foreign_blocks.lock().unwrap().remove(k)
        } else {
            let e = inner.blocks.lock().unwrap().remove(k);
            inner.chains.lock().unwrap().remove(k);
            e
        };
        if let Some(e) = e {
            *inner.bytes.lock().unwrap() -= e.bytes;
            let _ = fs::remove_file(blob_path(&inner.cfg.dir, &e.chain));
            dirty.insert(k[..2].to_string());
        }
    }
    fn unlink_state(inner: &Inner, k: &str, foreign: bool, dirty: &mut HashSet<String>) {
        let e = if foreign {
            inner.foreign_states.lock().unwrap().remove(k)
        } else {
            let e = inner.states.lock().unwrap().remove(k);
            inner.state_chains.lock().unwrap().remove(k);
            e
        };
        if let Some(e) = e {
            *inner.bytes.lock().unwrap() -= e.bytes;
            let _ = fs::remove_file(state_path(&inner.cfg.dir, &e.chain));
            // The chain is gone from the tier, so its verified bytes leave the RAM cache -
            // a revive that no longer has an index entry never consults it either, but holding
            // 113 MiB for an address this boot can no longer name is exactly the leak the
            // budget exists to avoid.
            inner.state_cache.lock().unwrap().drop_chain(k);
            dirty.insert(k[..2].to_string());
        }
    }

    // Breadth-first reclaim of retired blocks' descendants: the revive walk stops at its
    // first miss, so a live block behind a retired ancestor can never be read again - it is
    // quota named by nobody, and it dies with its parent. A child already gone from the index
    // (a read repair retired it between the map build and this pass) still descends the walk:
    // its own children hang off it and would otherwise strand. `dead` counts freed unlinks.
    fn cascade(
        inner: &Inner,
        children: &HashMap<String, Vec<String>>,
        roots: impl Iterator<Item = String>,
        mut held: u64,
        dirty: &mut HashSet<String>,
        dead: &mut usize,
    ) -> u64 {
        // A cyclic `prev` manifest (corrupt, or hand-edited) would otherwise requeue every
        // kid forever: an unlink of an already-gone chain frees nothing, so no held-based
        // exit is reached. Each chain is visited at most once; a kid enqueued once still
        // descends the walk even when its own unlink reclaims no bytes.
        let mut visited: HashSet<String> = HashSet::new();
        let mut queue: std::collections::VecDeque<String> = std::collections::VecDeque::new();
        for r in roots {
            if visited.insert(r.clone()) {
                queue.push_back(r);
            }
        }
        while let Some(p) = queue.pop_front() {
            for kid in children.get(&p).cloned().unwrap_or_default() {
                if !visited.insert(kid.clone()) {
                    continue;
                }
                let before = held;
                unlink_block(inner, &kid, false, dirty);
                held = *inner.bytes.lock().unwrap();
                if held < before {
                    *dead += 1;
                }
                queue.push_back(kid);
            }
        }
        held
    }

    // (rank, clock, chain, state, foreign, bytes): rank 0 foreign, 1 probationary, 2 protected.
    type Cand = (u8, u64, String, bool, bool, u64);
    let cap = inner.cfg.cap_bytes();
    let ttl = inner.cfg.ttl_min;
    let age_ms = if ttl > 0 {
        Some(ttl.saturating_mul(60_000))
    } else {
        None
    };
    let held_now = *inner.bytes.lock().unwrap();
    let over = held_now > cap;
    if !over && age_ms.is_none() {
        return;
    }
    let now = now_ms();
    let mut children: HashMap<String, Vec<String>> = HashMap::new();
    let mut own: Vec<Cand> = Vec::new();
    let mut foreign: Vec<Cand> = Vec::new();
    let mut own_bytes = 0u64;
    let mut prot_bytes = 0u64;
    let mut state_bytes = 0u64;
    {
        let b = inner.blocks.lock().unwrap();
        for (k, e) in b.iter() {
            let rank = if e.hits >= 2 { 2u8 } else { 1u8 };
            own_bytes += e.bytes;
            prot_bytes += if rank == 2 { e.bytes } else { 0 };
            own.push((rank, e.last_used_ms, k.clone(), false, false, e.bytes));
            if let Some(p) = &e.prev {
                children.entry(p.clone()).or_default().push(k.clone());
            }
        }
    }
    {
        let s = inner.states.lock().unwrap();
        for (k, e) in s.iter() {
            let rank = if e.hits >= 2 { 2u8 } else { 1u8 };
            own_bytes += e.bytes;
            prot_bytes += if rank == 2 { e.bytes } else { 0 };
            state_bytes += e.bytes;
            own.push((rank, e.last_used_ms, k.clone(), true, false, e.bytes));
        }
    }
    {
        let fb = inner.foreign_blocks.lock().unwrap();
        for (k, e) in fb.iter() {
            foreign.push((0, e.last_used_ms, k.clone(), false, true, e.bytes));
        }
    }
    {
        let fst = inner.foreign_states.lock().unwrap();
        for (k, e) in fst.iter() {
            state_bytes += e.bytes;
            foreign.push((0, e.last_used_ms, k.clone(), true, true, e.bytes));
        }
    }
    let states_first =
        cap > 0 && (state_bytes as u128 * 100) >= (cap as u128 * STATE_PARTITION as u128);
    let protect_over =
        own_bytes > 0 && prot_bytes.saturating_mul(100) >= own_bytes.saturating_mul(75);
    // One queue: foreign (never ours, the wall covers them), then every probationary entry by
    // clock, then the protected tail. The state gauge breaks clock ties at the head only.
    let mut order: Vec<Cand> = Vec::with_capacity(own.len() + foreign.len());
    order.extend(foreign);
    order.extend(own);
    order.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then(if a.3 == b.3 {
                std::cmp::Ordering::Equal
            } else if a.3 == states_first {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            })
            .then(a.1.cmp(&b.1))
    });
    let mut held = held_now;
    let mut dead = 0usize;
    // A block whose parent the index no longer names - retired by a read repair before or
    // during this pass, so no victim's cascade reaches it - can never be revived: the walk
    // stops at its first miss. Sweep those chains before the capacity work: their bytes are
    // dead weight either way, and reclaiming them first can settle the cap debt without
    // evicting a live session (their descendants cascade along). A parent claimed for a
    // dump - in the queued-chain set or in pending/ - is in flight, not a loss: leave the
    // child for the pass that owns it.
    let stranded: Vec<String> = {
        let b = inner.blocks.lock().unwrap();
        let fb = inner.foreign_blocks.lock().unwrap();
        let qc = inner.chains.lock().unwrap();
        b.iter()
            .filter(|(_, e)| {
                e.prev.as_ref().is_some_and(|p| {
                    !b.contains_key(p)
                        && !fb.contains_key(p)
                        && !qc.contains(p)
                        && !inner
                            .cfg
                            .dir
                            .join("pending")
                            .join(format!("{p}.bin"))
                            .exists()
                })
            })
            .map(|(k, _)| k.clone())
            .collect()
    };
    for chain in stranded {
        let before = held;
        unlink_block(inner, &chain, false, dirty);
        held = *inner.bytes.lock().unwrap();
        if held < before {
            dead += 1;
        }
        held = cascade(
            inner,
            &children,
            std::iter::once(chain),
            held,
            dirty,
            &mut dead,
        );
    }
    for (rank, clock, chain, state, is_foreign, _bytes) in order.iter() {
        let age_out = age_ms.is_some_and(|a| now.saturating_sub(*clock) >= a);
        let cap_need = over && held > cap && (*rank < 2 || protect_over);
        if !age_out && !cap_need {
            continue;
        }
        let before = held;
        if *state {
            unlink_state(inner, chain, *is_foreign, dirty);
        } else {
            unlink_block(inner, chain, *is_foreign, dirty);
        }
        held = *inner.bytes.lock().unwrap();
        if held < before {
            dead += 1;
            // Reclaim the dead chain's descendants before the next capacity decision: the
            // cascade frees more than the block alone, and deferring it past the cap check
            // makes the loop evict unrelated sessions to settle a debt the cascade would pay.
            if !*state && !*is_foreign {
                held = cascade(
                    inner,
                    &children,
                    std::iter::once(chain.clone()),
                    held,
                    dirty,
                    &mut dead,
                );
            }
        }
    }
    // The hard wall stays hard: if shielding the resident set left the directory over cap,
    // finish the job oldest-first among what is left (the probationary segment is gone by
    // now, so this walks the protected tail).
    if over && held > cap {
        for (rank, _clock, chain, state, is_foreign, _bytes) in order.iter() {
            if held <= cap {
                break;
            }
            if *rank < 2 {
                continue;
            }
            let before = held;
            if *state {
                unlink_state(inner, chain, *is_foreign, dirty);
            } else {
                unlink_block(inner, chain, *is_foreign, dirty);
            }
            held = *inner.bytes.lock().unwrap();
            if held < before {
                dead += 1;
                if !*state && !*is_foreign {
                    held = cascade(
                        inner,
                        &children,
                        std::iter::once(chain.clone()),
                        held,
                        dirty,
                        &mut dead,
                    );
                }
            }
        }
    }
    if dead > 0 {
        tracing::info!(
            "conv tier: trim evicted {dead} entries held_gib={:.1} free_mib={:.0} states_first={states_first} protect_over={protect_over}",
            held as f64 / (1u64 << 30) as f64,
            cap.saturating_sub(held) as f64 / (1u64 << 20) as f64,
        );
    }
}

/// Rewrite each dirty shard atomically (tmp + rename), grouping both entry kinds by chain. The
/// directory is synced once, after the last rename: a crash before that leaves some shards in
/// their previous version, and up to 256 syncs are seconds of a stop on a slow disk.
fn flush(inner: &Inner, dirty: &mut HashSet<String>) {
    if dirty.is_empty() {
        return;
    }
    let shards = dirty.clone();
    dirty.clear();
    for shard in shards {
        // A shard is rewritten whole, so whatever this boot indexes is only half of it: the
        // neighbouring model's entries have to ride along or their blobs end up un-attested
        // and unreachable (the AC922 orphan leak). Ours wins on a chain collision.
        let mut blocks: Vec<BlockEntry> = Vec::new();
        let mut states: Vec<StateEntry> = Vec::new();
        let mut owned: HashSet<String> = HashSet::new();
        {
            let b = inner.blocks.lock().unwrap();
            for e in b.values().filter(|e| e.chain.starts_with(&shard)) {
                owned.insert(e.chain.clone());
                blocks.push(e.clone());
            }
        }
        {
            let s = inner.states.lock().unwrap();
            for e in s.values().filter(|e| e.chain.starts_with(&shard)) {
                owned.insert(e.chain.clone());
                states.push(e.clone());
            }
        }
        {
            let fb = inner.foreign_blocks.lock().unwrap();
            blocks.extend(
                fb.values()
                    .filter(|e| e.chain.starts_with(&shard) && !owned.contains(&e.chain))
                    .cloned(),
            );
        }
        {
            let fs = inner.foreign_states.lock().unwrap();
            states.extend(
                fs.values()
                    .filter(|e| e.chain.starts_with(&shard) && !owned.contains(&e.chain))
                    .cloned(),
            );
        }
        let m = Manifest {
            format: FORMAT,
            blocks,
            states,
        };
        let to = inner.cfg.dir.join(shard_name(&shard));
        let tmp = inner.cfg.dir.join(format!(".tmp-{}", shard_name(&shard)));
        let json = match serde_json::to_vec(&m) {
            Ok(j) => j,
            Err(_) => continue,
        };
        if fs::write(&tmp, &json)
            .and_then(|_| {
                let f = fs::File::open(&tmp)?;
                f.sync_all()?;
                drop(f);
                fs::rename(&tmp, &to)
            })
            .is_err()
        {
            tracing::warn!("conv tier: manifest write failed");
        }
    }
    sync_dir(&inner.cfg.dir);
}

/// Chain addresses: `sha256` of the little-endian token ids through each whole block's end,
/// one snapshot per block a prompt of `tokens` length would have. Cheap enough to run on
/// the engine thread per prompt (`4 bytes × tokens` hashed once, streamed).
pub fn block_chains(tokens: &[u32], block: usize) -> Vec<String> {
    block_chains_salted(&[], tokens, block)
}

/// [`block_chains`] with `salt` hashed ahead of the tokens ([`det_salt`]); an empty salt gives
/// exactly [`block_chains`]' addresses.
pub fn block_chains_salted(salt: &[u8], tokens: &[u32], block: usize) -> Vec<String> {
    let mut h = Sha256::new();
    h.update(salt);
    let mut out = Vec::with_capacity(tokens.len() / block);
    for chunk in tokens.chunks(block) {
        let mut le = Vec::with_capacity(chunk.len() * 4);
        for t in chunk {
            le.extend_from_slice(&t.to_le_bytes());
        }
        h.update(&le);
        if chunk.len() == block {
            out.push(sha256_hex_fin(&h));
        }
    }
    out
}

/// The chain of one exact prefix: the address of a state saved after `tokens`.
pub fn chain_of(tokens: &[u32]) -> String {
    chain_of_salted(&[], tokens)
}

/// [`chain_of`] with `salt` hashed ahead of the tokens ([`det_salt`]): the same address as the
/// last of [`block_chains_salted`] for a whole-block prefix.
pub fn chain_of_salted(salt: &[u8], tokens: &[u32]) -> String {
    let mut le = Vec::with_capacity(tokens.len() * 4);
    for t in tokens {
        le.extend_from_slice(&t.to_le_bytes());
    }
    let mut h = Sha256::new();
    h.update(salt);
    h.update(&le);
    h.finish_hex()
}

/// The chains' salt under `--deterministic` (empty without): the prompt's whole length.
///
/// Why: a revive gives the cold run's bits only if the blocks and the state it reads were
/// computed in the steps a cold run of this prompt takes. A lone prompt's steps are a function
/// of its length and the step settings (which the signature carries, [`det_tag`]), not of its
/// tokens: the lent cut ([`lent_cut`]), the pipelined micro-chunks and the host expert tier's
/// passes all follow the length. Two prompts that share a prefix but not a length can split
/// that prefix into other steps, so one's blocks are not the other's cold bits. Salted with the
/// length, a prompt revives only what a prompt of its own length wrote; since `--deterministic`
/// gives a request the same bytes whatever ran before, those are its own cold bytes. Without
/// `--deterministic` the addresses stay unsalted, as before: prefixes are shared across lengths.
pub fn det_salt(deterministic: bool, prompt_len: usize) -> Vec<u8> {
    if !deterministic {
        return Vec::new();
    }
    let mut salt = b"legion-det-len\0".to_vec();
    salt.extend_from_slice(&(prompt_len as u64).to_le_bytes());
    salt
}

/// The signature's cache types. TurboQuant rows name what their stored scale is (LEG-1538: fitted
/// to the rounded values, `fit`): rows with the plain norm of before, which read a little short,
/// stay foreign.
pub(crate) fn quant_tag(types: crate::model::core::KvTypes) -> String {
    let scale = if types.has_tq() { " fit" } else { "" };
    format!("{types:?}{scale}")
}

/// The signature digest's part under `--deterministic` ([`Signature::digest`]): `-det` and a
/// short hash of the step settings (`plan`, the engine's resolved prompt-step sizes, grid,
/// pipelining and long-prompt settings). Blocks written without `--deterministic` (other graph
/// memory plans, so possibly other bits, and unsalted addresses) or under other step settings
/// are foreign to such a boot. Empty without `--deterministic`: the digest is as before.
pub fn det_tag(deterministic: bool, plan: &str) -> String {
    if deterministic {
        format!("-det{}", &sha256_hex(plan.as_bytes())[..12])
    } else {
        String::new()
    }
}

/// Under `--deterministic`, whether a prompt step left its prompts' blocks and states fit for the
/// tier: the step ran the lone-prompt plan (no decoding rows, one prompt, as a cold run of a
/// request alone in its wave does). A step shared with other rows cuts and sums its prompts
/// otherwise, so what it computed (and every later block of those prompts, which attends to
/// it) is not a lone cold run's bits. Always true without `--deterministic`.
pub fn det_step_fit(deterministic: bool, decoding: usize, prefilling: usize) -> bool {
    !deterministic || (decoding == 0 && prefilling == 1)
}

/// The count of leading whole blocks whose chains `accept` takes, with the same
/// streaming hash as [`Self::block_chains`], and those chains in the same order.
/// The walk stops at the first block the tier does not have, so an unknown prompt
/// costs one hash update per block only while the run holds.
///
/// Returning the addresses is not a convenience: the caller needs them, and hashing
/// the run a second time to get them (`block_chains` over `prompt[..m * block]`)
/// doubled the cost of every hydrate walk on the engine thread.
pub fn chain_run(
    tokens: &[u32],
    block: usize,
    accept: impl FnMut(&str) -> bool,
) -> (usize, Vec<String>) {
    chain_run_salted(&[], tokens, block, accept)
}

/// [`chain_run`] over [`block_chains_salted`]' addresses.
pub fn chain_run_salted(
    salt: &[u8],
    tokens: &[u32],
    block: usize,
    mut accept: impl FnMut(&str) -> bool,
) -> (usize, Vec<String>) {
    let mut h = Sha256::new();
    h.update(salt);
    let mut chains = Vec::new();
    for chunk in tokens.chunks(block) {
        if chunk.len() != block {
            break;
        }
        let mut le = Vec::with_capacity(chunk.len() * 4);
        for t in chunk {
            le.extend_from_slice(&t.to_le_bytes());
        }
        h.update(&le);
        let chain = sha256_hex_fin(&h);
        if !accept(&chain) {
            break;
        }
        chains.push(chain);
    }
    let n = chains.len();
    (n, chains)
}

/// The checkpoint's content fingerprint: oMLX's key hygiene (format/seed/dims in the
/// key, never a false hit) taken one step further: per model file - a split GGUF's
/// shards or every shard in a directory - `sha256(name || size || mtime || head ||
/// tail)`, the file digests then hashed in path order into one hex. A full hash of a
/// ~70 GiB pack per boot is not affordable; a re-quantized or replaced pack is: the
/// GGUF metadata header it rewrites sits in the head, and its data moves the tail.
pub fn pack_fingerprint(path: &Path) -> String {
    let mut files: Vec<PathBuf> = Vec::new();
    if path.is_dir() {
        if let Ok(rd) = fs::read_dir(path) {
            for e in rd.flatten() {
                let p = e.path();
                let ext = p
                    .extension()
                    .map(|x| x.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                if (ext == "gguf" || ext == "safetensors") && p.is_file() {
                    files.push(p);
                }
            }
        }
    } else if path.is_file() {
        files.push(path.to_path_buf());
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if let Some(stem) = shard_stem(&name)
            && let Some(dir) = path.parent()
            && let Ok(rd) = fs::read_dir(dir)
        {
            for e in rd.flatten() {
                let p = e.path();
                let n = p
                    .file_name()
                    .map(|x| x.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if n != name && p.is_file() && shard_stem(&n).as_deref() == Some(stem.as_str()) {
                    files.push(p);
                }
            }
        }
    }
    files.sort();
    let mut outer = Sha256::new();
    for f in &files {
        let name = f
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let md = f.metadata().ok();
        let size = md.as_ref().map_or(0, |m| m.len());
        let mtime = md
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        let mut h = Sha256::new();
        h.update(name.as_bytes());
        h.update(&size.to_le_bytes());
        h.update(&mtime.to_le_bytes());
        h.update(&sample(f, size, false));
        h.update(&sample(f, size, true));
        outer.update(sha256_hex_fin(&h).as_bytes());
    }
    sha256_hex_fin(&outer)
}

/// `model-00001-of-00004.gguf` -> `model` (`None` when the name is not a split shard's).
fn shard_stem(name: &str) -> Option<String> {
    let (head, ext) = name.rsplit_once('.')?;
    if ext != "gguf" && ext != "safetensors" {
        return None;
    }
    let (a, b) = head.rsplit_once("-of-")?;
    if b.is_empty() || !b.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let (stem, i) = a.rsplit_once('-')?;
    if stem.is_empty() || i.is_empty() || !i.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(stem.to_string())
}

/// One edge sample of a model file: at most 64 KiB of its head or tail.
fn sample(path: &Path, size: u64, tail: bool) -> Vec<u8> {
    let want = size.min(1 << 16) as usize;
    if want == 0 {
        return Vec::new();
    }
    let mut f = match fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return Vec::new(),
    };
    let mut buf = vec![0u8; want];
    use std::io::{Read, Seek, SeekFrom};
    let from = if tail {
        size.saturating_sub(want as u64)
    } else {
        0
    };
    if f.seek(SeekFrom::Start(from)).is_err() {
        return Vec::new();
    }
    match f.read(buf.as_mut_slice()) {
        Ok(0) => Vec::new(),
        Ok(n) => {
            buf.truncate(n);
            buf
        }
        Err(_) => Vec::new(),
    }
}

/// A blob's bytes, only if they hash to `key`: the chain is the *address*, and the
/// key check is what makes a stale, corrupted or other-model blob a miss rather
/// than poisoned KV. Reads on the engine thread during placement.
pub fn read_verified(dir: &Path, chain: &str, key: &str, want_bytes: u64) -> Option<Vec<u8>> {
    let bytes = fs::read(blob_path(dir, chain)).ok()?;
    if bytes.len() as u64 != want_bytes || sha256_hex(&bytes) != key {
        return None;
    }
    Some(bytes)
}

/// The same check for a state sidecar.
pub fn read_state_verified(dir: &Path, chain: &str, key: &str, want_bytes: u64) -> Option<Vec<u8>> {
    let bytes = fs::read(state_path(dir, chain)).ok()?;
    if bytes.len() as u64 != want_bytes || sha256_hex(&bytes) != key {
        return None;
    }
    Some(bytes)
}

/// The first 12 hex characters of a chain or key: enough to tell one revive from another in a
/// log, not enough to be an address anyone can use, and it never carries model text.
fn ident(s: &str) -> &str {
    match s.char_indices().nth(12) {
        Some((n, _)) => &s[..n],
        None => s,
    }
}

/// Hydrate verifies in windows of at most this many blocks: the window bounds the transient
/// RAM (512 blocks of ~1 MiB) and the engine thread still uploads in order, window by window.
pub const VERIFY_WINDOW: usize = 512;

/// A window's blobs, each read and hashed by a worker pool, returned in the order of `items`:
/// per blob the same verdict as [`read_verified`], with the engine thread waiting on the pool
/// instead of doing the hashing itself. Workers touch only the filesystem and pure hashing;
/// a `None` at position i means the run stops at i exactly as the serial loop would.
pub fn read_verified_window(
    dir: &Path,
    items: &[(&str, String, u64)],
    threads: usize,
) -> Vec<Option<Vec<u8>>> {
    let mut out: Vec<Option<Vec<u8>>> = items.iter().map(|_| None).collect();
    if items.is_empty() {
        return out;
    }
    let threads = threads.clamp(1, items.len());
    let chunk = items.len().div_ceil(threads);
    std::thread::scope(|scope| {
        for (group, part) in out.chunks_mut(chunk).zip(items.chunks(chunk)) {
            scope.spawn(move || {
                for (slot, (chain, key, want)) in group.iter_mut().zip(part) {
                    *slot = read_verified(dir, chain, key, *want);
                }
            });
        }
    });
    out
}

/// What one conversation's hydrate needs, decided by walking the index: the run's end,
/// the deepest boundary with a length-matched state, and the blobs in between, chain-ordered.
/// `plan` is the same walk `place()` ran inline before: a task takes it once, the engine
/// re-plans when there is no task yet.
#[derive(Clone, Debug)]
pub struct HydratePlan {
    /// The block the resume stands on: blobs start at `chains[start_pre]` in `block_chains`.
    pub start: usize,
    /// The chain run found on disk, capped by the prompt (for the walk counter and logs).
    pub m: usize,
    /// The chains to hydrate, ascending: `block_chains(prompt[..m*block])[start..j]`.
    pub chains: Vec<String>,
    /// The boundary state: (chain of the resume point, key, bytes); `None`: stateless model.
    pub state: Option<(String, String, u64)>,
}

/// Where a hydrate plan's walk stopped failing, so the engine can bump the same counters
/// the inline path did (state reads and blob reads have different ledgers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HydrateFault {
    /// The state's bytes mismatched or vanished between plan and read.
    State,
    /// A blob's sha mismatched after it was indexed.
    Blob,
    /// A blob or state the plan named was no longer there (a trim race): not a fault of
    /// integrity, the extension just aborts.
    Gone,
}

/// One step's consumption from a running [`HydrateTask`] ([`HydrateTask::take`]).
pub struct HydrateDelivery {
    /// Verified blobs, chain-ordered (possibly empty while the producer is behind).
    pub blobs: Vec<Vec<u8>>,
    /// The state's bytes, delivered exactly once, after the last blob.
    pub state: Option<Vec<u8>>,
    /// Every blob and the state have been delivered: the engine may extend its table.
    pub done: bool,
    /// The plan died (a trim race or an integrity failure): abort, bump the fault's counter.
    pub failed: Option<HydrateFault>,
}

/// The token count a revive may resume at a multiple of, so that its prompt steps are the
/// ones a cold run of the same prompt takes: on a prompt-step grid (`--prompt-step-grid`, the
/// DGX Spark default) its cell, whose tokens get the same bits whatever other whole cells share
/// their step; otherwise the prompt step (`--prefill-chunk` within `--max-batch-tokens`), whose
/// steps a resume at one of its multiples repeats. Rounded up to whole KV blocks (the least
/// common multiple).
pub fn revive_unit(grid: usize, step: usize, block: usize) -> usize {
    let u = if grid > 0 { grid } else { step }.max(1);
    let gcd = |mut a: usize, mut b: usize| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    u / gcd(u, block) * block
}

/// Whether the tier snapshots a prompt's state where a prompt step just ended, at `n_past` of
/// `prompt_len` tokens: inside the prompt, at a multiple of the revive `unit`, and with the
/// prompt's rest fitting in one more step as big as the one that just ran (`ran` tokens of
/// this prompt) or the default prompt step (`step`). The step that ran is what counts: a lone
/// prompt over several stages runs pipelined steps of up to `pipeline_prompt` tokens, past
/// `--prefill-chunk` (a 6,000-token prompt as 4,096 + 1,904 with 512-token chunks), and with
/// only the default step to go by its one step end inside the prompt had no snapshot. Every
/// step end is a point a resume repeats the cold run's steps from; the rest-fits rule only
/// keeps the copies to the last step or two of a prompt.
pub fn snapshot_due(
    n_past: usize,
    prompt_len: usize,
    ran: usize,
    step: usize,
    unit: usize,
) -> bool {
    n_past < prompt_len
        && n_past.is_multiple_of(unit.max(1))
        && prompt_len - n_past <= ran.max(step)
}

/// Where the tier ends a lone long prompt's big step (an expert cache lent to it): at the last
/// multiple of the revive `unit` that leaves at least `min_rest` tokens (the lend threshold,
/// `--long-prompt-tokens`), when the step from `n_past` would hold the whole rest and that
/// rest fits in the step before it ([`snapshot_due`]). `None`: no cut.
///
/// Why: such a prompt is read in one step (up to `--long-alone-tokens`), so it had no step end
/// inside it and the tier no state to revive from. A Qwen4-35B-A3B on two V100s with the
/// expert cache read a 28,811-token prompt as one step: blocks went to disk, states never,
/// and every revive was a cold prefill. Cut at 26,624, the snapshot lands there; a revive
/// resumes at it and reads the last 2,187 tokens as one lent step, as the cold run did, so it
/// gives the cold run's bits. The rest stays at least `min_rest` so the resumed rest borrows
/// the cache again (an unlent rest would run other steps). Only with the tier on: a cold run
/// with the tier off keeps its one step.
pub fn lent_cut(n_past: usize, prompt_len: usize, unit: usize, min_rest: usize) -> Option<usize> {
    let unit = unit.max(1);
    let cut = prompt_len.checked_sub(min_rest.max(1))? / unit * unit;
    (cut > n_past && prompt_len - cut <= cut - n_past).then_some(cut)
}

/// A lone lent prompt's step cap with the tier on: `max_batch` cut to end at [`lent_cut`].
/// `--prefill-even` keeps `max_batch`: its equal steps resize the cut step (a 28,811-token
/// prompt cut at 26,624 ran as 14,464 + 7,232 + 3,584 + 3,531 with prefix saves off), so no
/// step ended at a unit multiple, no state was saved, and the prompt paid three more expert
/// passes for nothing. A revive under `--prefill-even` is not exact anyway (docs/conv-tier.md).
pub fn lent_cap(
    max_batch: usize,
    n_past: usize,
    prompt_len: usize,
    unit: usize,
    min_rest: usize,
    prefill_even: bool,
) -> usize {
    if prefill_even {
        return max_batch;
    }
    lent_cut(n_past, prompt_len, unit, min_rest)
        .map_or(max_batch, |cut| max_batch.min(cut - n_past))
}

/// The step plan's part of the block digest ([`Signature::digest`]): `-lc<min_rest>` when a
/// lone lent prompt's big step is cut at [`lent_cut`] (lending on, `--long-prompt-tokens`
/// `min_rest`, no `--prefill-even`). A step's token count can change its values, so blocks the
/// old one-step plan wrote (with no state beside them) must not pair with a state the cut plan
/// saves: under this tag they are foreign, and the cut plan writes its own. Empty when no lend
/// can happen (`min_rest` 0 or `usize::MAX`) or under `--prefill-even`: the plan is as before.
pub fn plan_tag(min_rest: usize, prefill_even: bool) -> String {
    if prefill_even || min_rest == 0 || min_rest == usize::MAX {
        String::new()
    } else {
        format!("-lc{min_rest}")
    }
}

/// Where a revive of blocks `start..m` (on disk past what memory resumes) ends: the deepest
/// block `j` in `start + 1..=m` that sits at a multiple of `unit` tokens and has what the
/// resume needs (`usable(j)`: a saved state after `j` blocks, or always for a model without
/// recurrent state); `start` when none does.
///
/// Why the alignment: a resume runs the prompt's rest as fresh prompt steps, and a step's sums
/// depend on how many tokens it holds. A cold run of a 28,811-token prompt on a DGX Spark
/// (prefix caching off) computes its last 139 tokens in one step after the grid cell that ends
/// at 28,672; resumed at the block boundary 28,800, the last 11 tokens would run as a step of
/// their own. Resumed at 28,672, the revive runs the same steps as the cold run, and gives its
/// bits. The RAM prefix cache gets the same exactness the other way round: its save points end
/// the cold run's steps (an anchor cuts its chunk), so every point it resumes at was a step's
/// end; with prefix caching on, a revive at 28,672 still meets that anchor at 28,800.
pub fn revive_point(
    start: usize,
    m: usize,
    block: usize,
    unit: usize,
    mut usable: impl FnMut(usize) -> bool,
) -> usize {
    (start + 1..=m)
        .rev()
        .find(|&i| (i * block).is_multiple_of(unit.max(1)) && usable(i))
        .unwrap_or(start)
}

/// The read+verify part of a hydrate, run ahead of the engine: a producer thread reads
/// and sha-verifies the plan's windows while the engine keeps stepping, and each `place()`
/// attempt uploads what is ready, up to its budget. Cross-conversation hydrations overlap
/// each other and the decode windows: before this, a burst of revive-heavy requests paid
/// every session's full verify+upload serially on the engine thread, and every other stream
/// waited for it.
/// Pool blocks uploaded between steps are parked in the task, so a `Wait` retry loses
/// nothing; when the job dies the engine sweeps the parked blocks back (abort + take_ids).
pub struct HydrateTask {
    plan: HydratePlan,
    dir: PathBuf,
    threads: usize,
    /// Verified windows the engine has not taken: bounds the transient RAM at
    /// `cap * VERIFY_WINDOW * block_bytes` per task (2 x 512 x ~1.2 MiB ~ 1.2 GiB).
    cap: usize,
    inner: Mutex<HydrateInner>,
    room: std::sync::Condvar,
}

struct HydrateInner {
    windows: std::collections::VecDeque<Vec<Vec<u8>>>,
    produced: usize,
    taken: usize,
    state: Option<Vec<u8>>,
    done: bool,
    failed: Option<HydrateFault>,
    aborted: bool,
    /// Pool blocks the engine parked after uploading them, pending the table's extension.
    ids: Vec<u32>,
}

impl HydrateTask {
    /// The walk shared by `place()` (re-plan) and [`Self::start`] (one-shot): `None` when
    /// there is nothing to hydrate (misaligned resume, no chain run, no state match). The run
    /// ends at a multiple of `unit` tokens ([`revive_point`]).
    pub fn plan(
        tier: &ConvTier,
        prompt: &[u32],
        resumed: usize,
        block: usize,
        unit: usize,
        state_size: Option<u64>,
        salt: &[u8],
    ) -> Option<HydratePlan> {
        let len = prompt.len();
        let start = resumed / block;
        let cap = (len - 1) / block;
        if !resumed.is_multiple_of(block) || start >= cap {
            return None;
        }
        let (n, mut chains) = chain_run_salted(salt, prompt, block, |c| tier.block(c).is_some());
        let m = n.min(cap).max(start);
        chains.truncate(m);
        tier.stats().note_walk(m as u64);
        if m <= start {
            return None;
        }
        let j = revive_point(start, m, block, unit, |i| match state_size {
            None => true,
            Some(size) => tier.state(&chains[i - 1]).is_some_and(|e| e.bytes == size),
        });
        if j <= start {
            return None;
        }
        let state = match &state_size {
            None => None,
            Some(size) => tier
                .state(&chains[j - 1])
                .map(|e| (chains[j - 1].clone(), e.key, *size)),
        };
        Some(HydratePlan {
            start,
            m,
            chains: chains[start..j].to_vec(),
            state,
        })
    }

    /// Spawn the producer thread for one plan. `tier` is cloned (it is an `Arc` shell):
    /// the thread needs the index (a plan can race a trim between entries) and the directory.
    pub fn start(tier: &ConvTier, plan: HydratePlan) -> Arc<Self> {
        let task = Arc::new(Self {
            dir: tier.cfg().dir.clone(),
            threads: tier.cfg().verify_threads,
            cap: 2,
            plan,
            inner: Mutex::new(HydrateInner {
                windows: std::collections::VecDeque::new(),
                produced: 0,
                taken: 0,
                state: None,
                done: false,
                failed: None,
                aborted: false,
                ids: Vec::new(),
            }),
            room: std::sync::Condvar::new(),
        });
        let producer = Arc::clone(&task);
        let tier = tier.clone();
        std::thread::spawn(move || producer.produce(&tier));
        task
    }

    fn produce(self: Arc<Self>, tier: &ConvTier) {
        let fail = |t: &Self, f: HydrateFault| {
            let mut i = t.inner.lock().unwrap();
            i.failed = Some(f);
            i.done = true;
            t.room.notify_all();
        };
        // The state sidecar is a full recurrent-state dump (118 MiB on this box), and it is
        // verified by the same one-thread hash that gates every revive (on an AC922 that hash,
        // not the disk, is a revive's fixed cost). It and
        // the block windows are independent reads whose verdicts only meet at the plan's end,
        // so they overlap: the wall becomes the larger of the two instead of their sum.
        // A window pushed before a failed sidecar is discarded by `failed`, which `take`
        // returns ahead of anything else, so the overlap cannot order a partial state.
        let state_job = self.plan.state.clone();
        let mut at = 0usize;
        let mut block_fault = None;
        let mut sidecar_fault = None;
        std::thread::scope(|scope| {
            let sidecar = state_job.as_ref().map(|(chain, key, bytes)| {
                let dir = &self.dir;
                let (chain, key, bytes) = (chain.clone(), key.clone(), *bytes);
                // The verified-state cache first. On a miss the verdict comes from
                // `read_state_verified` unchanged, and success fills the cache.
                scope.spawn(move || match tier.state_cached(&chain, &key) {
                    Some(b) => {
                        tracing::debug!(
                            "conv tier: state cache hit chain={} key={}",
                            ident(&chain),
                            ident(&key)
                        );
                        Some(b)
                    }
                    None => {
                        // Timed, so the A/B has a per-event cost and not only a queue_ms band:
                        // the counters say how often the cache answered, this says what a miss
                        // actually cost and which (chain, key) it was.
                        let t0 = std::time::Instant::now();
                        let r = read_state_verified(dir, &chain, &key, bytes);
                        tracing::debug!(
                            "conv tier: state read {} chain={} key={} in {} ms",
                            if r.is_some() { "ok" } else { "MISMATCH" },
                            ident(&chain),
                            ident(&key),
                            t0.elapsed().as_millis()
                        );
                        r.inspect(|b| tier.state_remember(&chain, &key, b))
                    }
                })
            });
            'windows: while at < self.plan.chains.len() {
                let end = (at + VERIFY_WINDOW).min(self.plan.chains.len());
                let mut items: Vec<(&str, String, u64)> = Vec::with_capacity(end - at);
                for chain in &self.plan.chains[at..end] {
                    match tier.block(chain) {
                        Some(e) => items.push((chain.as_str(), e.key, e.bytes)),
                        None => {
                            block_fault = Some(HydrateFault::Gone);
                            break 'windows;
                        }
                    }
                }
                let got = read_verified_window(&self.dir, &items, self.threads);
                let mut blobs = Vec::with_capacity(end - at);
                for (i, g) in got.into_iter().enumerate() {
                    match g {
                        Some(b) => blobs.push(b),
                        None => {
                            // Same contract as the state side: a blob that is not its own key
                            // is retired, not left to fail every future revive.
                            tier.repair_block(items[i].0);
                            block_fault = Some(HydrateFault::Blob);
                            break 'windows;
                        }
                    }
                }
                let mut i = self.inner.lock().unwrap();
                while i.windows.len() >= self.cap && !i.aborted && i.failed.is_none() {
                    i = self.room.wait(i).unwrap();
                }
                if i.aborted || i.failed.is_some() {
                    return;
                }
                i.produced += blobs.len();
                i.windows.push_back(blobs);
                drop(i);
                at = end;
            }
            // Join the sidecar before any verdict: the retirement of a named-but-wrong
            // sidecar is what keeps a poisoned state from costing every later revive, and
            // the pre-overlap order had the sidecar's verdict first, so it keeps it.
            if let (Some(handle), Some((chain, pkey, _))) = (sidecar, state_job.as_ref()) {
                match handle.join() {
                    Ok(Some(b)) => self.inner.lock().unwrap().state = Some(b),
                    Ok(None) => {
                        // One read of the index: two would let a dump land between them and
                        // turn "gone" into "superseded" on a chain we never verified.
                        let indexed = tier.state(chain);
                        if indexed.is_none() {
                            sidecar_fault = Some(HydrateFault::Gone);
                        } else {
                            // `repair_state` unlinks the chain's file, so it may only run on the
                            // generation this plan verified. A dump that published a new key for
                            // the same chain while this read was open leaves a replacement the
                            // old verdict says nothing about: retire what we checked, not what
                            // is there now, and let the replacement serve the next revive.
                            if indexed.is_some_and(|e| e.key == *pkey) {
                                tracing::warn!(
                                    "conv tier: revive aborted, state sidecar verification failed for {chain}"
                                );
                                tier.repair_state(chain);
                                sidecar_fault = Some(HydrateFault::State);
                            } else {
                                tracing::debug!(
                                    "conv tier: state sidecar superseded chain={} planned={}",
                                    ident(chain),
                                    ident(pkey)
                                );
                                sidecar_fault = Some(HydrateFault::Gone);
                            }
                        }
                    }
                    // The reader's own failure is `scope`'s to re-raise; nothing here can
                    // turn it into a verdict, and a lost sidecar is a lost revive either way.
                    Err(_) => sidecar_fault = Some(HydrateFault::Gone),
                }
            }
            if let Some(f) = sidecar_fault.or(block_fault) {
                fail(&self, f);
                return;
            }
            let mut i = self.inner.lock().unwrap();
            i.done = true;
            self.room.notify_all();
        });
    }

    /// Take up to `budget` verified blobs, chain-ordered, plus the state when this drains
    /// the plan. Never blocks: an empty take just means the producer is behind.
    pub fn take(&self, budget: usize) -> HydrateDelivery {
        let mut i = self.inner.lock().unwrap();
        if let Some(f) = i.failed {
            return HydrateDelivery {
                blobs: Vec::new(),
                state: None,
                done: false,
                failed: Some(f),
            };
        }
        let mut blobs: Vec<Vec<u8>> = Vec::new();
        while blobs.len() < budget {
            match i.windows.front_mut() {
                Some(w) if !w.is_empty() => {
                    blobs.push(w.remove(0));
                    i.taken += 1;
                }
                Some(_) => {
                    i.windows.pop_front();
                }
                None => break,
            }
        }
        let done = i.done && i.windows.is_empty() && i.taken == i.produced;
        let state = if done { i.state.take() } else { None };
        self.room.notify_all();
        HydrateDelivery {
            blobs,
            state,
            done,
            failed: None,
        }
    }

    pub fn plan_ref(&self) -> &HydratePlan {
        &self.plan
    }

    /// Park this step's uploaded pool blocks so a `Wait` retry resumes from them.
    pub fn park_ids(&self, ids: &[u32]) {
        self.inner.lock().unwrap().ids.extend_from_slice(ids);
    }

    /// The engine's or the sweep's: the parked blocks leave the task for good.
    pub fn take_ids(&self) -> Vec<u32> {
        std::mem::take(&mut self.inner.lock().unwrap().ids)
    }

    /// Stop the producer (a dying job, or a plan aborted mid-drain).
    pub fn abort(&self) {
        let mut i = self.inner.lock().unwrap();
        i.aborted = true;
        self.room.notify_all();
    }
}

/// SHA-256, self-contained (FIPS 180-4): the tier's only hash, for addresses and integrity.
#[derive(Clone)]
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total: u64,
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total: 0,
        }
    }

    fn compress(&mut self, block: &[u8]) {
        // The cold tier's per-revive constant is this function hashing a 118 MiB state
        // sidecar on one thread: on an AC922 the wall is the schedule's, not the disk's.
        // Two things were measured there before adopting it, both bit-identical to the
        // 64-word form (a 1219-case diff plus `sha256sum` on real sidecars):
        // a rolling 16-word schedule, and its rounds expanded by literal index so POWER9
        // keeps that schedule in registers. On a live sidecar: 135 MB/s -> 224 MB/s; the
        // same schedule in a `for i in 0..64` loop reaches only 175 MB/s, because a runtime
        // slot index pushes the 16 words to the stack.
        let mut w = [0u32; 16];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        #[inline(always)]
        fn sigma0(x: u32) -> u32 {
            x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
        }
        #[inline(always)]
        fn sigma1(x: u32) -> u32 {
            x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        macro_rules! round {
            ($i:literal) => {{
                // Slot `$i & 15` still holds `w[i-16]` when the round starts; the words the
                // expansion reads are the live slots `+1` (= w[i-15]), `+9` (= w[i-7]) and
                // `+14` (= w[i-2]) mod 16. Rounds 0..16 are the message words themselves, so
                // the guard below folds away for them.
                if $i >= 16 {
                    let j = $i & 15;
                    let s0 = sigma0(w[($i + 1) & 15]);
                    let s1 = sigma1(w[($i + 14) & 15]);
                    w[j] = w[j]
                        .wrapping_add(s1)
                        .wrapping_add(w[($i + 9) & 15])
                        .wrapping_add(s0);
                }
                let big1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = h
                    .wrapping_add(big1)
                    .wrapping_add(ch)
                    .wrapping_add(K[$i])
                    .wrapping_add(w[$i & 15]);
                let big0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                h = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(big0).wrapping_add(maj);
            }};
        }
        round!(0);
        round!(1);
        round!(2);
        round!(3);
        round!(4);
        round!(5);
        round!(6);
        round!(7);
        round!(8);
        round!(9);
        round!(10);
        round!(11);
        round!(12);
        round!(13);
        round!(14);
        round!(15);
        round!(16);
        round!(17);
        round!(18);
        round!(19);
        round!(20);
        round!(21);
        round!(22);
        round!(23);
        round!(24);
        round!(25);
        round!(26);
        round!(27);
        round!(28);
        round!(29);
        round!(30);
        round!(31);
        round!(32);
        round!(33);
        round!(34);
        round!(35);
        round!(36);
        round!(37);
        round!(38);
        round!(39);
        round!(40);
        round!(41);
        round!(42);
        round!(43);
        round!(44);
        round!(45);
        round!(46);
        round!(47);
        round!(48);
        round!(49);
        round!(50);
        round!(51);
        round!(52);
        round!(53);
        round!(54);
        round!(55);
        round!(56);
        round!(57);
        round!(58);
        round!(59);
        round!(60);
        round!(61);
        round!(62);
        round!(63);
        for (x, v) in self.h.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *x = x.wrapping_add(v);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let buf = self.buf;
                self.compress(&buf);
                self.buf_len = 0;
            }
        }
        let full = data.len() / 64 * 64;
        for block in data[..full].as_chunks::<64>().0 {
            self.compress(block);
        }
        let rest = &data[full..];
        self.buf[..rest.len()].copy_from_slice(rest);
        // Add, never overwrite: when a small tail exhausted `data` inside the partial-block
        // branch above, `buf_len` already counts those bytes (a plain `=` here dropped them,
        // and `pad` then hashed over them: `sha256(b"abc")` ignored `abc`). Inputs that
        // enter aligned (the chain's 256 B block updates, whole-block blob keys) never
        // took the broken path, which is why the on-disk tier is self-consistent today.
        self.buf_len += rest.len();
    }

    pub fn finish(mut self) -> [u8; 32] {
        self.pad();
        self.h
            .iter()
            .flat_map(|x| x.to_be_bytes())
            .collect::<Vec<u8>>()
            .try_into()
            .unwrap()
    }

    fn pad(&mut self) {
        let bits = self.total * 8;
        self.update(&[0x80]);
        while self.buf_len != 56 {
            if self.buf_len > 56 {
                let buf = self.buf;
                self.compress(&buf);
                self.buf = [0u8; 64];
                self.buf_len = 0;
            } else {
                self.buf[self.buf_len] = 0;
                self.buf_len += 1;
            }
        }
        // The length field must not re-enter `update` (it would re-pad): append raw.
        self.buf[56..].copy_from_slice(&bits.to_be_bytes());
        let buf = self.buf;
        self.compress(&buf);
    }
}

fn sha256_hex_fin(h: &Sha256) -> String {
    h.clone().finish_hex()
}

impl Sha256 {
    fn finish_hex(self) -> String {
        self.finish().iter().map(|b| format!("{b:02x}")).collect()
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finish_hex()
}

#[cfg(test)]
mod tests;
