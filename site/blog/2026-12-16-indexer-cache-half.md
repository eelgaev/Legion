---
title: Qwen4-35B-A3B: 10% fewer KV bytes per token
time: 2026-12-16T09:23Z
description: The sparse-attention indexer cache no longer keeps a half nobody reads: 2,560 bytes less per context token on Qwen4-35B-A3B, 2.5 GiB less at a 1M context, same output and speed.
prs: none
tags: dgx-spark, sm120, qwen4-35b-a3b
old-chart-notes: true
---
Qwen4's sparse attention keeps an indexer cache next to K and V: per cell, the token's raw 128-wide indexer key and, laid out as in llama.cpp, a second half for the key of the pool that ends there. Since the pool keys moved to a packed cache of their own (earlier in #1378, for the GPU's address translation at long context), that second half was still allocated but never read: 256 bytes per cell in each of the 10 indexed layers. The indexer cache now holds the raw keys alone. On by default, nothing to turn on.

<div class="stats">
<div class="stat"><b>-9.8%</b><span>KV bytes per context token, 26,240 → 23,680</span></div>
<div class="stat"><b>-2.5 GiB</b><span>KV pool at a 1M-token context, 25.6 → 23.1 GiB</span></div>
<div class="stat"><b>0</b><span>output bits changed: chats, deterministic runs at depth 0 / 1.5K / 4K, 8K and 32K answers cold and warm from the prefix cache, MTP deterministic at 4 users</span></div>
</div>

## What it costs

Nothing measurable. The raw keys are written with the same rounding, and every reader goes through the same views, so the text is the same bit for bit. One DGX Spark, the docs command, two servers a side (ABBA):

```chart
max: row
title: Qwen4-35B-A3B NVFP4 (RadixArk safetensors), one DGX Spark, docs command
note: mean of two servers per side; 1 user: tok/s over 3 greedy chats; 16 users: total tok/s; prefill: prompt tok/s.
series: before | now
KV pool | 1M context, GiB | 25.6 | 23.1 (-2.5 GiB)
1 user | no drafting | 38.9 @98.6 | 39.4
16 users | | 248.7 | 249.2
32K prefill | | 5,040 | 5,042
```

The KV pool is sized from `--ctx-size`, so the docs command (131,072 context, 16 sequences) simply uses 0.63 GiB less. The same memory now holds 10.8% more context tokens.
