---
title: The conversation tier: long conversations come back from NVMe/SSD in about a second
time: 2026-12-22T15:00Z
description: Legion now keeps conversations on local NVMe/SSD (--conv-disk). A conversation that left memory, or a server that restarted, comes back with a read instead of a prefill, with the same output bits. A 28.8K-token prompt goes from 7.5 s to 0.5 s on a DGX Spark. The tier was started by Steven.
prs: 548, 550, 552, 560, 575
tags: dgx-spark, ac922, v100, sm70, sm120, kv
general: true
draft: true
---
DRAFT.

Legion has a new memory tier, and it's a big one: **your NVMe/SSD drive**.

Long conversations used to be fragile. Once a conversation's KV cache left the GPU, or the server restarted, the
next message paid for the whole prompt again, and on older GPUs that's minutes for a long context. Now Legion keeps
conversations on local disk and brings them back with a read. A 28.8K-token conversation that took 7.5 seconds to
start answering now takes half a second, and the reply has exactly the same bits.

## Thank you, Steven

The conversation tier was started by **Steven ([@ccckblaze](https://github.com/ccckblaze))**. In
[#548](https://github.com/eelgaev/Legion/pull/548) he built the whole foundation:
- the on-disk format;
- the background writer;
- the verified, backgrounded revive;
- retention and the size cap;
- key hygiene;
- the counters.

Today his segmented-LRU eviction landed too ([#575](https://github.com/eelgaev/Legion/pull/575)), with his commits
and his name on them. Thanks, Steven, this one's yours.

We added the exactness work on top. [#550](https://github.com/eelgaev/Legion/pull/550) and
[#552](https://github.com/eelgaev/Legion/pull/552) make a revive give exactly the cold run's bits, on one GPU and on
a two-GPU pipeline, and [#560](https://github.com/eelgaev/Legion/pull/560) makes it work under `--deterministic`. A
few ideas come from oMLX's SSD cache: key hygiene, a bounded write buffer, and a state checkpoint kept next to the
KV blocks.

## How it works

- **Writing.** When a prompt finishes, Legion queues its KV blocks (64 tokens each, all layers) for a writer
  thread, which saves them in the background while the conversation goes on. For hybrid models with recurrent
  layers it also saves the recurrent state at the revive point.
- **Addresses.** Every block is filed under the sha256 of the tokens from the start of the prompt through that
  block. Conversations that share a prefix (the same system prompt, the same document) share those blocks on disk,
  with no session ids needed.
- **Reviving.** When a conversation comes back, Legion walks its chain on disk past whatever memory still holds,
  reads the blocks, checks each one against its sha256, and uploads them to the GPU in runs. Other conversations
  keep running meanwhile.
- **Restarts.** The tier lives in a directory, so it survives a restart: a restarted server picks up the
  conversations it had.
- **Safety.** A missing or corrupt file never gives a wrong answer. The revive stops, the prompt is computed the
  normal way, and the bad entry is rewritten. Entries from another model, quant or step plan are never revived.

## How to use it

Add one flag, pointing at a local NVMe/SSD directory:

```
legion serve --model <model> ... --conv-disk /ssd/legion-conv
```

That's it. Send a long prompt, restart the server (or let the conversation fall out of memory), and send the
conversation again. The log shows `conv tier: hydrated blocks=<N> tokens=<M>`, and the response's `cached_tokens`
counts what came back from disk. The knobs you're most likely to touch:

| Flag | Default | What it does |
|--|--|--|
| `--conv-disk <DIR>` | off | turns the tier on, in this directory |
| `--conv-disk-gib <G>` | 100 | size cap for the directory; least recently used conversations go first |
| `--conv-disk-ttl-min <MIN>` | 0 (off) | also drop conversations not used for this many minutes |
| `--conv-disk-hydrate-tasks <N>` | 4 | conversations reviving at once |
| `--conv-state-cache-mib <M>` | 0 | keep recently verified states in RAM, so a repeat revive skips the disk |

`/health` has a `conv_tier` object with its counters: what was revived, bytes read, and anything that went wrong.
The full guide, with every flag, is [docs/conv-tier.md](https://github.com/eelgaev/Legion/blob/main/docs/conv-tier.md).

## What you get

```chart
title: DGX Spark: time to first token, cold prefill vs --conv-disk revive
note: Seconds to the first token. Greedy, thinking off. Revive = the same prompt after a server restart. Same text and top-5 logprobs both ways.
series: cold | revived from NVMe/SSD
28,811-token document | seconds | 7.54 | 0.52
9,003-token prompt | seconds | 2.56 | 0.48
hardware: DGX Spark (GB10) 128GB, local NVMe SSD
cli Legion: legion serve --model <model> \
  --device cuda --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0 \
  --conv-disk <DIR>
```

```chart
title: 2x V100 16GB: time to first token, cold prefill vs --conv-disk revive
note: Seconds to the first token. Two-stage pipeline. Revive = the same prompt after a server restart. Same text and top-5 logprobs both ways.
series: cold | revived from NVMe/SSD
28.8K-token document | seconds | 4.67 | 1.19
9K-token prompt | seconds | 2.15 | 0.99
6K-token prompt | seconds | 1.71 | 1.02
hardware: IBM AC922, 2x V100 16GB (SXM2, NVLink 2.0), POWER9, local NVMe SSD
cli Legion: legion serve --model <model> \
  --device cuda --gpus 2 --experts cache --max-seqs 16 --ctx-size 262144 \
  --qsa-attn-chain --qsa-scores-tc --ple-ops --long-dataflow --long-dataflow-peer \
  --long-pipeline-micro 3072 --weights-fp16 load --weights-fp16-gates --hc-fuse \
  --prefix-cache-states 0 --conv-disk <DIR>
```

That's 14.5x on the Spark at 28.8K, and the gain grows with the prompt: a full 262K-token window costs minutes to
prefill on V100s and seconds to revive. On the V100s the read, the hash check and the copy into both GPUs are a
bigger share of a prefill that is already short at these sizes, so the ratio is smaller there.

It shines for:
- long contexts on GPUs that hold only a few of them at once;
- restarts and upgrades, where conversations simply carry on;
- retries, regenerations and evaluation reruns of long prompts after the RAM prefix cache has dropped them.

## What it costs

- **Disk.** A conversation takes its prompt's KV blocks plus its recurrent states. On a four-V100 AC922 with a
  q8_0 KV cache, a full 262,144-token window came to about 6.5 GiB with the default settings, so a 200 GiB cap
  holds about 30 of them. The default cap is 100 GiB, and the least recently used conversations go first.
- **Writes.** Saving runs in a background thread after the prompt finishes, so replies aren't held up. If the disk
  falls behind, at most `--conv-disk-pending-gib` (64 GiB) waits in line. Past that, writes are skipped and
  retried later instead of blocking anything.
- **Host memory.** Each reviving conversation holds up to about 1.2 GiB of RAM while it waits for its upload, and
  four can revive at once by default.
- **CPU.** Eight threads read and hash-check blobs during a revive (`--conv-disk-verify-threads`).
- **One extra step on a two-GPU pipeline.** There, a long prompt normally runs as one big step with nowhere to
  resume from. With the tier on, that step is cut at a 512-token boundary so there's a state to revive from. That
  costs +0.3 s on a cold 28.8K prompt, and +0.6 s at 9K and 6K. Without `--conv-disk` nothing changes.
- **Under `--deterministic`** only exact repeats revive: a retry, a regenerate, a rerun, a resend after a restart.
  A chat's next, longer turn is computed cold, so its bytes never depend on what the server saw before.

Off by default, it costs nothing: without `--conv-disk` Legion runs exactly as before and creates no directory.

## Not yet

These turn the tier off with a log line:
- models with sliding-window KV rings or per-sequence KV slots;
- a tensor-parallel host KV tier;
- models split across machines.

Prompts with images aren't revived on hybrid models, and short prompts gain nothing, since they were already fast.
