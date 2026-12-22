---
title: Qwen4-35B-A3B-Uncensored-AD Q5_K_M and Q4_K_M: long conversations come back from NVMe in about a second
time: 2026-12-22T15:00Z
description: Legion can now keep a conversation's prompt KV and recurrent state on local NVMe (--conv-disk), so a conversation that left memory, or a restarted server, comes back with a read instead of a prefill. A 28.8K-token prompt: 7.5 s to 0.5 s on a DGX Spark, 4.7 s to 1.2 s on two V100s, with the same output bits. The tier was started by Steven.
prs: 548, 550, 552, 560, 575
tags: dgx-spark, ac922, v100, sm70, sm120, qwen4-35b-a3b, kv
draft: true
---
DRAFT.

The conversation tier was started by **Steven ([@ccckblaze](https://github.com/ccckblaze))**. He wrote
the on-disk format, the background writer, the verified hydration, retention, key hygiene and the counters, in
[#548](https://github.com/eelgaev/Legion/pull/548). Today his segmented-LRU eviction landed too
([#575](https://github.com/eelgaev/Legion/pull/575)). Thanks, Steven! A few ideas come from oMLX's SSD cache: key
hygiene, a bounded pending buffer, and a state checkpoint kept next to the KV blocks.

## What it does

A long conversation is expensive to bring back. Once its KV blocks leave the GPU and the RAM prefix cache, or
the server restarts, the next turn has to run the whole prompt again. On two V100s a 262,144-token window
takes minutes.

With `--conv-disk <DIR>`, Legion writes each conversation's prompt KV blocks to local NVMe in the background. For
hybrid models such as Qwen4-35B-A3B it also writes the recurrent state at the revive point. When the conversation
comes back, Legion reads the blocks, checks their sha256, uploads them and continues from there. The response's
`cached_tokens` counts what came back from disk. The tier survives restarts, has a size cap (`--conv-disk-gib`,
100 GiB by default) and is off by default. Without the flag nothing changes and no directory is made.

Our part was making a revive give **exactly the cold run's bits**:
- [#550](https://github.com/eelgaev/Legion/pull/550) fixed packed indexer keys that ran past a block, and
  aligned the revive point to the prompt-step grid.
- [#552](https://github.com/eelgaev/Legion/pull/552) made the long-prompt step on a two-GPU pipeline leave a
  state to revive from.
- [#560](https://github.com/eelgaev/Legion/pull/560) made it work with `--deterministic`.

In every test below, the revived reply has the same text and the same top-5 log probabilities as the cold one.

## Time to first token, cold vs revived

```chart
title: Qwen4-35B-A3B-Uncensored-AD Q5_K_M, DGX Spark: first token, cold prefill vs --conv-disk revive
note: Seconds to the first token, lower is better. Greedy, thinking off. Revive = same prompt after a server restart. Same text and top-5 logprobs both ways.
series: cold | revived from NVMe
28,811-token document | seconds | 7.54 | 0.52
9,003-token prompt | seconds | 2.56 | 0.48
hardware: DGX Spark (GB10) 128GB, local NVMe
cli Legion: legion serve --model Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf \
  --device cuda --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0 \
  --conv-disk <DIR>
```

```chart
title: Qwen4-35B-A3B-Uncensored-AD Q4_K_M, 2x V100 16GB: first token, cold prefill vs --conv-disk revive
note: Seconds to the first token, lower is better. Two-stage pipeline, experts cached in GPU memory. Revive = same prompt after a server restart. Same text and top-5 logprobs both ways.
series: cold | revived from NVMe
28.8K-token document | seconds | 4.67 | 1.19
9K-token prompt | seconds | 2.15 | 0.99
6K-token prompt | seconds | 1.71 | 1.02
hardware: IBM AC922, 2x V100 16GB (SXM2, NVLink 2.0), POWER9, local NVMe
cli Legion: legion serve --model Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf \
  --device cuda --gpus 2 --experts cache --max-seqs 16 --ctx-size 262144 \
  --qsa-attn-chain --qsa-scores-tc --ple-ops --long-dataflow --long-dataflow-peer \
  --long-pipeline-micro 3072 --weights-fp16 load --weights-fp16-gates --hc-fuse \
  --prefix-cache-states 0 --conv-disk <DIR>
```

The Spark revives the 28.8K document 14.5x faster. On the V100s the gain is smaller, because what is left of a
revive there (the read, the hash check and the copy into both GPUs) is a larger share of a cold prefill that's
already quick at this size. The longer the prompt, the bigger the gain: a full 262K window costs minutes cold and
seconds revived.

## When it helps

- Long contexts on GPUs that hold only a few of them at once.
- Server restarts: conversations pick up where they were.
- Retries, regenerations and evaluation reruns of long prompts after the RAM prefix cache has dropped them.

It doesn't help short prompts. Models with sliding-window KV rings, such as Gemma 4, don't use it yet; the tier
turns itself off for them with a log line. The user guide, with every flag, is
[docs/conv-tier.md](https://github.com/eelgaev/Legion/blob/main/docs/conv-tier.md).
