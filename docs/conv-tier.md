# The conversation cold tier (`--conv-disk`)

The conversation cold tier keeps a conversation's prompt KV blocks and recurrent states on local
disk (NVMe), so the conversation comes back with a read instead of a prefill. That covers an
eviction from GPU and host memory, and a restart of the server. It is off by default. Without
`--conv-disk` the engine runs exactly as before and creates no directory.

The feature is by Steven ([@ccckblaze](https://github.com/ccckblaze), #291): the on-disk format,
the writer, the verified and backgrounded hydration, retention, key hygiene and the counters. Our
follow-ups made a revive give the cold run's bits (#550, #552) and made the tier work with
`--deterministic` (see [What we added](#what-we-added)). Some ideas come from oMLX's SSD cache: key
hygiene, a bounded pending buffer, and a state checkpoint that sits beside the KV blocks.

## When to use it

Use it when conversations come back after they have left memory and their prompts are long:

- A long context (tens to hundreds of thousands of tokens) on GPUs that hold only a few such
  conversations. A 262,144-token window costs minutes of prompt processing on V100s, and the
  revive costs seconds.
- Restarts: the tier survives a restart, so a restarted server picks up the conversations it had.
- Repeated long prompts after the RAM prefix cache has evicted them (a retry, a regenerate, an
  evaluation rerun).

It gains nothing for short prompts, or for conversations that stay in the RAM prefix cache anyway.

## Usage

```
legion serve --model <model> ... --conv-disk <DIR>
```

Point `<DIR>` at a local NVMe file system with room for the cap (`--conv-disk-gib`, 100 GiB by
default). One server owns a directory at a time. Send a long prompt, stop or restart the server,
and send the same conversation again. The log then shows `conv tier: hydrated blocks=<N>
tokens=<M>`, and the response's `cached_tokens` counts the revived tokens.

| Flag | Default | What it does |
|---|---|---|
| `--conv-disk <DIR>` | off | turns the tier on, in this directory |
| `--conv-disk-gib <G>` | 100 | size cap for the whole directory, all models together; least recently used entries go first |
| `--conv-disk-ttl-min <MIN>` | 0 | drop entries not used for this many minutes; 0: only the cap evicts |
| `--conv-disk-no-restore` | off | write to the tier but never revive from it (for A/B runs) |
| `--conv-disk-verify-threads <N>` | 8 | threads that read and sha256-check blobs during a revive |
| `--conv-disk-state-stride <N>` | 8 | keep one spaced prefix-cache state in N on disk (plus the last four, and every turn end); 0 keeps all |
| `--conv-disk-hydrate-budget <N>` | 256 | KV blocks one admission attempt uploads before it hands the step back; 0 uploads the whole revive at once |
| `--conv-disk-hydrate-tasks <N>` | 4 | conversations reviving at the same time; each holds up to ~1.2 GiB of host RAM while it waits |
| `--conv-disk-pending-gib <G>` | 64 | most bytes waiting for the writer; past it, dumps are skipped and retried later; 0: no limit |
| `--conv-disk-hydrate-fan` | off | one copy thread per pipeline stage during a revive (several GPUs); same bytes |
| `--conv-state-cache-mib <M>` | 0 | keep states already verified on this boot in RAM, so the next revive of the same point skips the disk read and the hash |

The server's `/health` has a `conv_tier` object (`null` with the tier off). See [Counters](#counters).

## Supported models and hardware

- **Models.** Models that keep their KV cache in the paged block pool with the radix prefix cache:
  attention-only models (blocks only) and hybrid models with recurrent layers, such as Qwen3.5+,
  Qwen3.8-Flash-Next and Qwen4-35B-A3B (blocks plus a recurrent state at the revive point).
  Prompts with images get no state on the tier, so a hybrid model does not revive them.
- **Not supported, tier off with a log line:** sliding-window rings or per-sequence KV slots (Gemma
  4 in its usual setups), `--tp` with one rank per GPU or machine, a tensor-parallel host KV tier,
  and a model split across machines (the tier would only hold the leader's part).
- **Hardware.** CUDA builds. Measured on a DGX Spark (GB10) and on IBM AC922s (POWER9, V100-SXM2
  16 GB, NVLink 2) with two and four GPUs.

## How it works

- **Addresses.** A block's address is the sha256 of the token ids from the start of the prompt
  through the end of that block. The address fixes the block's contents (causal attention), so two
  conversations that share a prompt prefix share its blocks on disk, and no address needs a session
  id. A state's address is the address of the prefix it was saved after.
- **Writing.** When a prompt finishes, its whole blocks are queued for a writer thread. Each blob is
  written once: to `pending/`, synced, hard-linked into place (never over an existing file), and the
  directory is synced. The pool keeps a reference to a queued block until the writer is done with
  it, so the block cannot be reused under the write. A crash loses at most what was still queued.
- **Stopping.** After the last request the server keeps writing the queue until
  `--shutdown-timeout-secs` (30 by default, counted from the stop signal) is over. Then it drops
  what is left, saves the index and exits; what was written is there at the next start, and a
  dropped part is computed again when its conversation returns. The log says how much is waiting
  and how much was dropped. Saving the index comes on top of the limit, a few seconds on a slow
  disk, so give a service manager's or `timeout -k`'s own limit some more than that. On a slow
  disk, raise the limit to keep more. A second stop signal, a second or more after the first, ends
  the process at once: it can also lose files written shortly before, whose index entry was not
  saved yet.
- **States.** For a hybrid model the tier copies the running sequence's recurrent state at the end
  of a prompt step, when that step ends on the revive unit (below) and the rest of the prompt fits in
  one more step: at most two states per prompt, read straight from the sequence. They need no
  prefix-cache slot, so the tier also works with `--prefix-cache-states 0`. Prefix caching's own
  saved states also go to disk when they sit on the revive unit (thinned by
  `--conv-disk-state-stride`).
- **Reviving.** When a prompt is admitted, the tier walks the on-disk chain past what memory already
  resumes and stops at the deepest point that is a multiple of the revive unit and, for a hybrid
  model, has a state of the right size. A producer thread reads and sha256-checks the blobs ahead of
  the engine; each admission attempt uploads up to `--conv-disk-hydrate-budget` blocks and lets the
  other conversations' steps run while the rest is read. Blocks go up as runs of consecutive blocks,
  one copy per cache tensor. A row that waits for its reads does not stop the other new requests from
  being admitted.
- **Integrity.** Every blob and state is checked against its sha256 when read. A mismatch, a missing
  file or an entry trimmed during the read aborts the revive, and the prompt runs from what memory
  holds. A bad entry is removed and written again (`blobs_repaired`, `states_repaired`).
- **The startup warmup** neither revives from the tier nor writes to it.

## Exactness

A revive gives the same bits as a cold prefill of the same prompt, under these conditions.

- **The revive unit.** A step's sums depend on how many tokens it holds, so a revive only resumes
  where a cold run ends a step anyway: on a multiple of the prompt-step grid's cell
  (`--prompt-step-grid`, 4,096 tokens by default on a DGX Spark, where a cell gets the same bits
  whatever else shares its step), or of the prompt step (`--prefill-chunk` within
  `--max-batch-tokens`) without a grid. A 28,811-token prompt on a Spark revives at 28,672 and runs
  its last 139 tokens as the cold run does.
- **The 512 cut (several GPUs with `--experts cache`).** A long prompt that borrows the expert cache
  runs as one big step (up to `--long-alone-tokens`), which has no step end inside it, so there
  would be no state to revive from. With the tier on, that step ends at the last multiple of the
  revive unit (512 tokens on an AC922 by default) that leaves at least `--long-prompt-tokens`
  tokens: a 28,811-token prompt runs as 26,624 + 2,187, and a revive resumes at 26,624 and runs the
  second step the same way. The cost is one more expert pass on a cold long prompt, only with the
  tier on: +0.3 s at 28.8K and +0.6 s at 9K and 6K on two V100s. Without `--conv-disk` the big step
  is as before.
- **Digests and foreign blocks.** Each entry carries a signature: the model, a pack fingerprint, the
  KV cell layout, the quant types and the block size. Its digest also names the step plan where that
  changes the bits: `-pk<k>` for packed pool keys (qwen4exp's sparse-attention indexer, whose last
  pool key runs into the next block), `-lc<n>` for the 512 cut, and `-det<hash>` under
  `--deterministic`. Entries with another signature are foreign: never revived, still counted
  toward the cap, and removed by it. Addresses are token chains, so a foreign entry can sit where
  this boot writes the same prompt; the writer then replaces that file with its own bytes and
  takes the chain over, it never signs the old bytes as its own.
- **Alone in its steps.** Exactness holds for a prompt that runs alone in its steps, as the cold
  reference does. Decode rows or other prompts in the same step change its sums, cold or revived.
  The same goes for what the tier wrote: blocks computed next to other requests are not a lone cold
  run's bits.
- **`--prefill-even`.** Its equal steps follow the prompt's length and do not end on the unit, so a
  revive is not exact, and the 512 cut is skipped. With `--deterministic` the pair is refused.
- **A longer prompt over the same prefix.** Without `--deterministic`, a chat's next turn revives
  from what the previous turn wrote. That gives the cold run's bits when both prompts split the
  shared part into the same steps: on a prompt-step grid, or with fixed-size steps. It does not
  across the 512 cut, whose position follows the prompt's length: a 40,000-token prompt's cold run
  computes its first 37,888 tokens in one step, while a revive from a 28,811-token prompt's state
  resumes at 26,624.

### With `--deterministic`

`--deterministic` promises the same bytes for the same request whatever the server served before,
and the tier's contents are part of that history. With `--conv-disk` it adds these rules, so a
revive gives exactly the bytes of a cold run under `--deterministic`:

- Addresses are salted with the prompt's length. A lone prompt's steps depend on its length and the
  step settings, not on its tokens, so a revive reads only what a prompt of its own length wrote.
- The signature digest gets `-det` and a hash of the step settings (step and chunk sizes, the grid,
  pipelining and long-prompt settings). Entries written without `--deterministic` (other graph
  memory plans) or under other step settings are foreign.
- The tier revives only a request that is alone in its wave (nothing decoding, prefilling or
  waiting beside it), and writes only blocks and states of prompts whose steps all ran alone.
- `--prefill-even` is refused (unless `--conv-disk-no-restore`).

What it costs: a chat's next, longer turn never revives under `--deterministic` and is prefilled
cold. Prompts of different lengths keep their own copies of a shared prefix on disk. Requests sent
together in one wave are neither revived nor written. A retry, a regenerate, an evaluation rerun
and a resend after a restart do revive.

## Disk layout and sizing

```
<DIR>/writer.lock              one server per directory (flock); a second one runs without the tier
<DIR>/manifest-<NN>.json       the index, one shard per first byte of the address
<DIR>/blocks/<NN>/<chain>.bin  one KV block (64 tokens, all layers and caches)
<DIR>/states/<NN>/<chain>.bin  one recurrent state
<DIR>/pending/                 writes in flight
```

A conversation takes its prompt's whole blocks plus its states. A block is the KV bytes of 64
tokens over all layers; a state is the model's recurrent state (about 113 MiB on the model below).
On Steven's AC922 lane (Qwen3.8-Flash-Next class model, q8_0 KV cache, four V100s) a full
262,144-token window was 4,092 blocks (5.03 GiB) plus 32 states (3.53 GiB) with prefix caching's
spaced states, about 8.6 GiB; the default stride takes that to about 6.5 GiB, so a 200 GiB cap
holds about 30 such conversations. With prefix caching off the tier keeps at most two states per
prompt.

## Eviction and retention

- `--conv-disk-gib` is one least-recently-used wall over the whole directory, all models together.
  A revive touches the entries it reads, and that recency is saved with the manifest, so it
  survives a restart.
- `--conv-disk-ttl-min` also drops entries not used for that long (0: never by age).
- Foreign entries (another model, another pack, another step plan) are counted at boot, kept
  through manifest rewrites, and removed by the same wall, so they cannot leak.
- The boot line reports what the index attests and what the directory holds:

```
conv tier: live 24590 blocks 54 states 35.1 GiB (0 missing, 158688 foreign entries 229.5 GiB
held to the cap, 0 stranded, 368 v3 migrated), restore on
```

- `tools/convtier_gc.py <DIR>` lists blobs that no manifest reaches (left by a KV layout change or
  an old second writer) and removes them with `--apply`. It is a dry run by default.

## Failure modes and safety

- **Integrity:** sha256 on every read; a bad or missing entry falls back to recomputing, never to
  wrong output.
- **Model identity:** the pack fingerprint covers the name, size and mtime of every GGUF shard and
  its first and last 64 KiB. A re-quantized or re-exported pack at the same path is therefore
  foreign, not silently wrong. Not covered: an in-place edit that keeps the name, the length, the
  mtime and both sampled ends (a hand-patched middle tensor, or a copy that kept the timestamps).
  Write edited packs to a new path, or delete the tier's directory after editing a pack in place.
  Format-3 manifests from before the fingerprint are re-signed once on read.
- **Two servers on one directory:** the second one logs a warning and runs without the tier.
- **Slow disk:** the writer's queue is bounded by `--conv-disk-pending-gib`; past it, dumps are
  skipped and a later completion writes them.
- **Crash:** entries in `pending/` are dropped at the next boot; everything linked is whole.

## Measured

Revives below are bit-identical to the cold run of the same prompt (text and top-5 logprobs, greedy,
thinking off) unless noted. TTFT is the time to the first token.

DGX Spark (GB10), Qwen4-35B-A3B Q5_K_M GGUF, #550, server restarted between cold and revive:

```
legion serve --model <Qwen4-35B-A3B-Q5_K_M.gguf> --device cuda --max-seqs 16 --ctx-size 131072 \
    --prefix-cache-states 0 --conv-disk <DIR>
```

| prompt | cold TTFT | revived at | revive TTFT |
|--|--|--|--|
| 28,811 tokens | 7.54 s | 28,672 | 0.52 s |
| 9,003 tokens | 2.56 s | 8,192 | 0.48 s |

Also exact with prefix caching on. Without `--conv-disk`, the same hashes as main.

AC922 with two V100-SXM2 16 GB, Qwen4-35B-A3B Q4_K_M GGUF, #552:

```
legion serve --model <Qwen4-35B-A3B-Q4_K_M.gguf> --device cuda --gpus 2 --experts cache \
    --max-seqs 16 --ctx-size 262144 --qsa-attn-chain --qsa-scores-tc --ple-ops --long-dataflow \
    --long-dataflow-peer --long-pipeline-micro 3072 --weights-fp16 load --weights-fp16-gates \
    --hc-fuse --prefix-cache-states 0 --conv-disk <DIR>
```

| prompt | cold TTFT, tier off | cold TTFT, tier on (512 cut) | revived at | revive TTFT |
|--|--|--|--|--|
| 28,811 tokens | 4.32 s | 4.67 s | 26,624 | 1.19 s |
| 9,003 tokens | 1.55 s | 2.15 s | 6,656 | 0.99 s |
| 6,046 tokens | 1.15 s | 1.71 s | 3,584 | 1.02 s |

Steven's AC922 lane (POWER9, V100-SXM2 16 GB, a lane on four of them, NVLink 2), Q4_K_XL with MTP
and a q8_0 KV cache, measured on #291 before our changes:

| case | cold | revive |
|--|--|--|
| a parked 261,917-token window, one user | 133.2-231.1 s of prompt processing | 14.9-16.9 s, 4 of 4 bit-identical |
| 131K, four GPUs, two boots per arm | 119.8-186.6 s (`--conv-disk-no-restore`: 159.8-160.3 s) | 10.0-16.5 s |
| thinned states, `--conv-disk-state-stride 8`, two GPUs | 135.5 s | 9.1 s, bit-identical |
| four 131K revives at once, two GPUs | 102.6 s wall with the checks on the engine thread | 66.0 s (79.0 s with `--conv-disk-hydrate-budget 0`) |

Moving the sha256 checks to 8 threads took the same four 262K revives from 51.2-53.2 s to
14.9-16.9 s, and the engine's queue time from ~46 s to 9.1-10.4 s.

## Counters

`/health` → `conv_tier`: `walks`, `chains_present`, `tokens_hydrated`, `bytes_hydrated`,
`state_cache_hit`, `state_cache_bytes`, and on the failure side `blobs_mismatch`, `blobs_stranded`,
`states_bad`, `states_stale`, `alloc_fails`, `upload_fails`, `revive_aborts`,
`dumps_backpressured`, `index_conflicts`, `blobs_repaired`, `states_repaired`, `pending_bytes`. A
revive that reads nothing looks slow, not broken: check these first. Each revive's log line gives
the blocks, MiB, total milliseconds and `take_ms` (time spent waiting for the reader).

## Limitations

- Exactness needs the conditions in [Exactness](#exactness). Two identical requests sent at the same
  time are not repeatable either way: that is how shared steps work, not the tier.
- The writer flushes about 71 MiB/s in the background. On a long context it takes host bandwidth
  and can show as decode jitter. `--conv-disk-pending-gib` bounds what piles up.
- A revive needs room in the KV pool. With prefix caching on, a second long revive right after
  another one has been seen to fail its allocation and fall back to a cold prefill (right bits, no
  gain).
- The caps (threads, budget, hydrating tasks) depend on the machine. Start from the defaults and
  change one at a time.
- `--prefill-even` revives are not exact; with `--deterministic` the pair is refused.

## What we added

On top of Steven's tier:

- #547: brought up to main; `.mailmap` credits all of Steven's commit identities to him.
- #550: a revive gives the cold run's bits: packed pool keys dumped from the right row, revives only
  on the revive unit, the tier's own step-end states (so it works with `--prefix-cache-states 0`),
  no warmup revives; `--conv-disk-hydrate-fan` became a flag; comments and help in plain words.
- #552: the 512 cut for a lone long prompt that borrows the expert cache on several GPUs.
- `--deterministic` with `--conv-disk`: length-salted addresses, the `-det` digest, revives and
  writes only for prompts that run alone, and `--prefill-even` refused with the pair.

## Tests

`cargo test --lib conv_tier` covers the chain hashing and its salt, the v3 migration and the pack
gate, missing and foreign accounting, a foreign entry riding a shard rewrite to the cap, a late
writer keeping the index, a foreign file replaced rather than adopted, a revive's touch reaching
the manifest, the revive unit and point, the step-end snapshots, the 512 cut, the plan
tags, and a `--deterministic` revive running the cold run's steps. `cargo test --lib spill` covers
the host-side block store the tier reads through.
