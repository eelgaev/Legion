---
title: Sparse prompt attention over 8 tokens at once
time: 2026-12-14T20:36Z
description: --qsa-attn-half union: 8 neighbouring tokens read the union of their selected keys once. 8K prefill 3-5% faster on a DGX Spark, KL at the step-size noise floor.
prs: none
tags: dgx-spark, sm120, qwen4-35b-a3b
general: true
old-chart-notes: true
---
Qwen4's sparse attention picks about 2,000 keys for every prompt token, and neighbouring tokens pick mostly the same ones. Legion's GB10 prompt kernel read each token's keys on its own, so a shared key row came in from memory up to 8 times for 8 tokens. `--qsa-attn-half union` makes each block of 8 neighbouring tokens walk the union of their selections instead: every key row is read once and runs through all 64 query rows (8 tokens x 8 heads). This is the idea of Basalt's `union_attn` ([jesdga95/basalt](https://github.com/jesdga95/basalt), MIT, by Jesus Gulfo). Prefill on a DGX Spark is 3-5% faster at 8K, and the output stays within rounding of the exact kernel. It's opt-in.

<div class="stats">
<div class="stat"><b>+3..5%</b><span>8K prefill, Qwen4-35B-A3B NVFP4, one Spark</span></div>
<div class="stat"><b>0.57x</b><span>attention kernel time, 8K, neighbour-sharing selections</span></div>
<div class="stat"><b>0.0071</b><span>KL vs exact, the same as changing the prompt step size</span></div>
</div>

## How to use it

Add `--qsa-attn-half union` to `legion serve`. It applies to qwen4exp prompt steps on a GB10 (compute capability 12.x) with an F16 cache, head size 256 and up to 8 query heads per kv head. Steps deep enough for the position passes (`--qsa-attn-pass`, past 32K by default) keep the old kernel with F16 q and p (`qp`): deep in a prompt neighbours share fewer keys, and without the passes the union walk lost about 2% at 123K. Decode and verify steps and other GPUs don't change.

## How it works

A CTA takes 8 tokens and one kv head. The union of their selections is merged inside the kernel, one chunk of 32 keys at a time, two chunks ahead of the attention. Each warp keeps a cursor into one token's sorted list, and binary searches over the 8 lists' next 32 entries give every key its place in the union and the set of tokens that picked it. A token's rows see minus infinity for keys it didn't pick, so its softmax still runs over its own selection. Only the chunk boundaries move, which changes the rounding of the sums. K and V are double buffered and copied a chunk ahead. q and the softmax weights are one F16 value each, with F32 accumulators.

```chart
max: 6100
title: Qwen4-35B-A3B NVFP4 (RadixArk safetensors), one DGX Spark
note: Prefill tok/s, docs command plus the NVFP4 prefill flags; mean of 2-3 servers per binary, alternated. Before: the exact kernel (default); after: `--qsa-attn-half union`.
series: before | after
8K prompt | 8,273 tokens | 5,311 | 5,480 (+3.2%)
8K prompt + reply | 8,237 tokens, 128-token reply | 5,671 | 5,978 (+5.4%)
32K prompt | 32,730 tokens | 5,958 | 6,041 (+1.4%)
123K prompt | 122,966 tokens | 5,363 | 5,455 (+1.7%)
```

With the docs command alone (no prefill flags) an 8K prompt went 3,964 → 4,184 tok/s (+5.5%) and 32K 4,693 → 4,762 (+1.5%), one server each.

## What it costs

The output isn't bit-identical to the exact kernel. Teacher-forced over 43 documents (22,016 scored positions), KL from the exact kernel's distribution is 0.0071 \[0.0048, 0.0096], and running the exact kernel in 2,048-token steps instead of 4,096 gives 0.0075 \[0.0051, 0.0101]. So it's the same size as a step-size change. Perplexity is 2.3775 vs 2.3777. On the kernel microbench the gain depends on how much neighbours share: 0.57x the exact kernel's time at 8K and 0.63x at 32K when they share most keys, but 1.1-1.6x when every token picks unrelated keys. Real prompts sit in between, which is why the prefill gain is a few percent and not 40%. Turning the flag off gives the same greedy text as before.
