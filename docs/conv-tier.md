# The conversation cold tier (`--conv-disk`)

Whole prompt KV blocks and block-aligned recurrent states of a conversation land on NVMe behind the
engine, content-addressed, so a session that no longer fits in host RAM comes back without being
recomputed - after an eviction, or after a restart. The tier is **opt-in and off by default**: without
`--conv-disk` the engine behaves exactly as before, and no directory is created.

It answers the AC922 shape: a 262,144-token window on four V100s costs ~5.2 GiB of KV plus state per
conversation, so a lane holds a handful of them and recomputes the rest. Prompt processing for a full
window is ~85 s of engine time, which is what a parked conversation used to pay to get back.

## Mechanism

- **Identity.** A block's key is a chain hash over its token prefix (`chain_of`, `block_chains`), so two
  conversations sharing a prefix share blobs, and a key never needs a session id. Blobs live in
  `blocks/NN/<chain>.bin` and states in `states/NN/<chain>.bin`, sharded by the chain's first byte;
  `manifest-*.json` shards attest them.
- **Writing.** Every completed prompt block and every block-aligned saved state is queued at the step
  boundary by a writer thread, write-once through `pending/` and a hard link (never over an existing
  file), with the file synced before the link and the directory after it. The pool holds a reference
  until the writer acks it, so a dumped block cannot be recycled under the write. Crashes and
  evictions lose at most the in-flight tail.
- **Reading.** At `place()`, past whatever the radix tree and the host tiers already resume, the walk
  runs up the on-disk chain and cuts back to the deepest boundary that holds a byte-length-matched state
  (stateless models need none) and sits at a multiple of the revive unit (below). Every blob is
  sha256-verified at read: a mismatch, a missing file, or a trim race aborts the extension and falls back
  to the plain memory resume - nothing poisoned.
- **A revive gives the cold run's bits.** A resume runs the prompt's rest as fresh prompt steps, and a
  step's sums depend on how many tokens it holds, so the walk only stops where a cold run of the prompt
  ends a step anyway: a multiple of the prompt-step grid's cell (`--prompt-step-grid`, 4,096 tokens on a
  DGX Spark by default, whose cells get the same bits whatever shares their step), or of the prompt step
  (`--prefill-chunk` within `--max-batch-tokens`) without a grid. A 28,811-token prompt revives at
  28,672 and runs its last 139 tokens as the cold run does, not at 28,800 with the last 11 alone. The
  states it needs are the tier's own: at the end of each prompt step that ends on the unit with the rest
  of the prompt fitting in one more step (at most two per prompt), read from the running sequence, so
  they need no saved-state slot (the tier revives with `--prefix-cache-states 0` too) and they never cut
  a step. Prefix caching's block-aligned saves still go to disk when they sit on the unit. Packed
  pool keys (qwen4exp's sparse-attention indexer, `cache_pkey`) are dumped from `kpool - 1` rows into
  the block, where the block's own first pool key starts: a block's last key runs into the next
  block's rows. The startup warmup neither revives nor dumps.
- **Hydration in the background.** A revival job gets a `HydrateTask`: a producer thread reads and hashes the chain
  run ahead of the engine, and each `place()` attempt uploads what is ready, up to
  `--conv-disk-hydrate-budget` blocks per step, then waits for the rest. Disk and hashing therefore
  overlap the decode windows of every other stream instead of stopping them.
- **Uploading in runs.** A revival's blocks go up as *runs*: `KvPool::set_blocks` gathers a run
  of consecutive blocks into ONE queued copy per cache tensor (`write_bytes_parts_at`). One synchronize
  per block was a flat 0.82 ms and 1.27 GB/s on any ring size - 12-13 s of a four-row storm's revive
  wall, all of it one thread's serial loop, and that thread is the decode thread.
- **Staging threads.** `--conv-disk-hydrate-fan` gives every stage its own staging thread for
  a revive instead of the engine thread walking the stages in sequence: 67.8 GB of one ladder's
  revival bytes moved at 4.65 GB/s - one POWER9 core memcpy'ing 256 MiB at a time - while the stages'
  jobs are already independent (disjoint source ranges, pinned rings, KV pools, backends), so four
  stages is ~4x. The last stage keeps the calling thread because the MTP head's pool rides its ring.
  Default off: the serial path is the same code the arms measured, byte for byte.
- **Verifying once is enough.** State sidecars that verified on this boot can be held in RAM
  (`--conv-state-cache-mib`), so the next revive of the same chain pays one memcpy instead of the
  disk read and the ~0.85 s hash. Per-process by design: the first verification of every (chain, key)
  still runs, so the integrity gate keeps its verdicts.
- **A hydrating row does not end the wave.** `place()` answers Wait for two different
  things: short of blocks ends the admission pass, as before; merely the producer still reading does
  not - the row is carried past *for the rest of that wave* (by wave number, not a clock) and the
  rest of the queue still enters. Before this a burst of revivals hydrated exactly one row at a
  time: four full-window rows advanced 4.3 s apart, 16.6 s of a 35.2 s wall went before the fourth
  row entered, and `--conv-disk-hydrate-tasks 4` asked for four and never got one more than one.
- **Retention.** One `flock` per directory keeps a single writer; `--conv-disk-gib` is a global LRU wall
  and `--conv-disk-ttl-min` an age limit (`0`: age alone never evicts). Entries the boot cannot attest -
  another model's, a re-quantized pack's - are counted, carried through shard rewrites, and reclaimed by
  the same wall instead of leaking. A bad entry is retired and re-dumped (`blobs_repaired`).
- **Key hygiene.** `FORMAT = 4`: a signature carries the model, the per-cell KV digest, the quant
  types, the block size and a **pack fingerprint** (name, size, mtime and the first and last 64 KiB of
  every GGUF shard, sha256-aggregated). A re-exported pack at the same path is therefore foreign rather
  than silently wrong. v3 manifests that otherwise agree are re-signed once on the way in, so a live tier
  survives the upgrade at zero recompute.
  What it does not cover: an in-place edit that leaves the name, the length, the mtime and both sampled
  edges alone - a hand-patched middle tensor, or a copy that preserved timestamps - keeps the fingerprint,
  and the next boot revives states computed against the old bytes. A whole-file hash is not on the table
  (a ~70 GiB pack per boot, on the engine's start path, for a failure mode nobody has hit); the guards that
  are, are the ones already in use: write a re-quantized or edited pack to a new path, or delete the
  tier's directory after editing one in place.
- **State retention.** Spaced checkpoints are thinned on the way out (`--conv-disk-state-stride`):
  every anchor, the last four spaced points of a prompt, one per stride older. The walk already cuts back
  to the deepest boundary holding a state, so thinning costs at most one stride of re-prefill and never a
  miss. Storage-level deltas and compression are dead on this model - 231 adjacent boundary states share
  11.4% of bytes, and whole-file lzma saves ~6% - which is why the lever is policy, not format.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--conv-disk <DIR>` | off | turn the tier on, and where it lives |
| `--conv-disk-gib <G>` | 100 | the whole directory's byte wall (LRU) |
| `--conv-disk-ttl-min <MIN>` | 0 | age limit; 0 = age alone never evicts |
| `--conv-disk-no-restore` | off | index and dump, never hydrate (A/B bisection) |
| `--conv-disk-verify-threads <N>` | 8 | hydrate read and sha workers |
| `--conv-disk-state-stride <N>` | 8 | spaced state thinning |
| `--conv-disk-hydrate-budget <N>` | 256 | pool blocks one `place()` uploads before waiting |
| `--conv-disk-hydrate-tasks <N>` | 4 | concurrent hydrations; over-cap jobs place on memory alone |
| `--conv-disk-pending-gib <G>` | 64 | write-side backpressure; 0 = unbounded |
| `--conv-disk-hydrate-fan` | off | one staging thread per pipeline stage for a revive's uploads |
| `--conv-state-cache-mib <M>` | 0 | hold verified state sidecars in RAM; one state is ~113 MiB on this model, so 2048 caches ~18 |

The tier needs the radix block cache and addressable host tiers: KV slots, rings, or a tensor-parallel
tier keep it off, with a line in the log saying so.

The pinned buffer one stage uploads through is a fixed 32 MiB per pass.

## Numbers (IBM AC922: POWER9, 4x V100-SXM2 32 GB, NVLink 2, 512 GB DDR)

| Cut | Before | After | Numeric effect |
|---|---|---|---|
| revive a parked full-window (262K) conversation | ~85 s of prompt processing | 2-5 s restore | answers bit-identical to the cold reference |
| hydrate verification | ~52 s on the engine thread | ~16 s with 8 workers | every blob's verdict unchanged, bit-identical |
| thin spaced states (2-card dev) | 135.5 s cold | 9.1 s revive | bit-identical; 32 states -> ~10, ~2.6 GiB saved per session |
| background hydration: burst of 4 full-window revives (2-card) | 102.6 s wall | 66.0 s wall (-35.7%) | `budget = 0` (one-shot upload) still gives 79.0 s |
| uploading in runs: a revival's upload, per block | 0.82 ms and 1.27 GB/s, one synchronize each (12-13 s of a four-row storm) | one queued copy per run of blocks | the bytes and their order are unchanged |
| same, staging threads (`--conv-disk-hydrate-fan`) | 4.65 GB/s flat on any ring: one core, four stages in a row | one thread per stage over disjoint pools/rings/backends, ~4x | off by default; the serial path is byte for byte what the arms measured |
| verified-state cache: second revive of a chain | the disk read and ~0.85 s of sha per state | one memcpy per cached sidecar | first verification per (chain, key) still runs; verdicts unchanged |
| DGX Spark (GB10), Qwen4-35B-A3B Q5_K_M, `--prefix-cache-states 0`: revive a 28,811-token prompt after a restart | 7.55 s to the first token cold | 0.54 s | bit-identical text and logprobs (also a 9,003-token prompt: 2.55 s -> 0.47 s, and with prefix caching on) |

Capacity: ~5.2 GiB per full-window conversation (blocks ~3.7 GiB plus the thinned states), so a 200 GiB
cap holds roughly 30 of them; the production lane sits at 36 GiB steady state after the orphan-blob cleanup. The
boot line reports what the index attests and what the directory holds, because those are not the same
number:

```
conv tier: live 24590 blocks 54 states 35.1 GiB (0 missing, 158688 foreign entries 229.5 GiB
held to the cap, 0 stranded, 368 v3 migrated), restore on
```

## Counters

`/health` carries a `conv_tier` object (`null` with the tier off): realized reuse (`walks`,
`chains_present`, `tokens_hydrated`, `bytes_hydrated`, `state_cache_hit`) plus the failure side
(`blobs_mismatch`, `blobs_stranded`, `states_bad`, `states_stale`, `alloc_fails`, `upload_fails`,
`revive_aborts`, `dumps_backpressured`, `index_conflicts`, `blobs_repaired`, `states_repaired`,
`pending_bytes`) and `state_cache_bytes` - the RAM the verified-state cache actually holds, because a budget
nobody measures is how a cache becomes a leak. A revive that hydrates nothing looks slow rather than
broken, so read these before blaming the disk; per event the log names the costs: the boot line
counts foreign entries both *missing* and *stranded* (referenced by a manifest but unreachable),
and a hydrate upload line carries blocks, MiB, the total milliseconds and `take_ms` - the wait on
the producer split from the copy itself, so an A/B reads per event rather than from a wall alone.

## Tooling

`tools/convtier_gc.py <DIR>` lists blobs no manifest can reach - the residue of a KV geometry change or
of an old second writer - and reclaims them with `--apply`, dry-run by default.

## Known limits

- Exactness holds for a prompt that runs alone in its steps, as the cold reference does: decode rows or
  other prompts sharing a step cut it elsewhere, cold or revived (docs/serving.md, Deterministic output).
  Under `--prefill-even` the steps follow the prompt's length, and a revive is not bit-exact.

- The writer sustains ~71 MiB/s of async flush, which steals host bandwidth: on a deep window it shows up
  as decode jitter. `--conv-disk-pending-gib` bounds the pile-up; an over-budget revive order yields the
  window instead of dumping forever.
- The tier trades against the resident and VRAM budgets it hydrates into. The caps are per machine, not
  portable: start from the defaults (8 workers, a 256-block budget) and move one at a time.
- Citing a number here needs the same boot: at least three repeats, drop the first, take the median.
  Across boots anything under ~4 ms is not measurable.
- Greedy answers between two identical concurrent bursts are not repeatable (that is the decode-window
  composition issue, not the tier). The correctness gate is a C=1 revive against its cold reference.
- A revive needs the model, tokenizer and KV geometry to match: a signature mismatch is a miss, not a
  fallback, and the entries stay on disk for the model that owns them.

## Reproducing

```
# IBM AC922, four V100-SXM2 32 GB, one lane, a 262,144-token window
legion serve <4-card lane shape> --ctx-size 262144 \
    --conv-disk /data/cache/conv-tier --conv-disk-gib 200 --conv-disk-ttl-min 0
```

Park a conversation (or restart the engine with the directory intact), then send the same prompt again:
the log line is `conv tier: hydrated blocks=<N> tokens=<M>`, and the answer's sha256 must equal the cold
baseline's. `--conv-disk-no-restore` on the same directory gives the A/B arm.

## Tests

`cargo test --features cuda --lib conv_tier` covers the chain hashing, the v3 migration and the pack
gate, missing and foreign accounting at scan, a foreign entry riding a shard rewrite to the cap, a late
writer keeping the on-disk index, and `chain_run` agreeing with the walk. The spill group
(`cargo test --features cuda --lib spill`) covers the host-side block store the tier reads through.

The December tail adds its own arms: the rolling schedule pinned to FIPS-shaped vectors (the harness
that lied once gets a test the spec can check), a stranded blob the pool cannot place dropping from
the scan, the cap ledger seeding with both sides, the off arm keeping its denominator (a read a zero
budget declines is still a miss), and the verified-state sidecar cache being LRU while accounting the RAM it holds.
