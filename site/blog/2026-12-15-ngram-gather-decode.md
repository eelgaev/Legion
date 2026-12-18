---
title: Qwen4-35B-A3B: 16-user decode stops waiting on n-gram threads
time: 2026-12-15T17:16Z
description: A locked n-gram table now copies a decode step's rows on the engine thread, and verify steps' qkv matmuls take a wide chain: 16 users +1.7% without drafting, +1.2% with MTP on one DGX Spark, same output.
prs: 836
tags: dgx-spark, sm120, qwen4-35b-a3b
old-chart-notes: true
---
With 16 users on Qwen4-35B-A3B, the GPU sat idle for about 1.2 ms before every decode step. The time went into copying the step's per-layer n-gram rows out of the table that `--ngram-ram all` locks in RAM: 256 rows got split over four fresh threads that had to start, pin and join each step. Those copies take about 20 us on one thread. A locked table now keeps decode and verify steps on the engine thread, the same way the embedding's dequantize already did since #823. The MTP verify steps' biggest BF16 matmul (the DeltaNet qkv and attention q projections, 2,048 x 8,192) also moved onto Legion's wide chain kernel. That kernel sums in cuBLAS's order for this shape, so it gives the same bits. Nothing to turn on.

<div class="stats">
<div class="stat"><b>1,152 → 47 us</b><span>host fill before each 16-user decode step (1,085 → 91 us with MTP)</span></div>
<div class="stat"><b>+1.7% / +1.2%</b><span>16 users without drafting / with MTP</span></div>
<div class="stat"><b>0</b><span>output bits changed: chats, deterministic runs at depth 0 / 1.5K / 4K, long 8K / 32K answers, and MTP deterministic runs at 4 and 16 users hash the same</span></div>
</div>

## Where a 16-user step goes

nsys on one DGX Spark, steady no-drafting decode steps: 55.7 ms of GPU work in a 57.7 ms step. The routed experts take 22 ms. The DeltaNet recurrence takes 9 ms, because its F32 states are read and written whole every step. The BF16 projections and the LM head take about 6, 4.4 and 3.2 ms and already stream at about 210-240 GB/s, close to what a GB10 sustains. At 4 users the step is 34.2 ms of GPU in 34.7 ms of wall time, so there was no host gap to win there.

The wide chain kernel is the dense BF16 multi-row path from [#836](https://github.com/eelgaev/Legion/pull/836). Its table of shapes that match cuBLAS bit for bit only listed Qwen3.8-Flash-Next's shapes. A probe over 17-48 tokens found that the 35B-A3B's `[2048, 8192]` matmuls take 0.53-0.63x of cuBLAS's time. Its z and out projections also match cuBLAS's bits, but they don't run any faster, so they stay on cuBLAS.

```chart
title: Qwen4-35B-A3B NVFP4 (RadixArk safetensors), one DGX Spark, docs command
note: total tok/s, 256 tokens per request, mean of 4-6 rounds over 2-3 servers per side.
series: before | now
16 users | no drafting | 268.9 | 273.5 (+1.7%)
16 users | \--spec mtp | 315.4 | 319.3 (+1.2%)
4 users | \--spec mtp | 147.5 | 148.6 (+0.7%)
```

Without drafting, 4 users stay at about 113 tok/s. That step is limited by weight and state bandwidth, not by the host.
