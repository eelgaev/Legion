---
title: Qwen4-35B-A3B NVFP4: the mixer's down matmul reads its streams in longer pieces
time: 2026-12-15T11:16Z
description: The hyper-connection down matmul of prompt steps fetches each token's streams 128 bytes at a time instead of 64 on main too: same bits, 0.83x GEMM time, +0.5-1.7% prefill of the RadixArk checkpoint on one DGX Spark.
prs: 442
tags: dgx-spark, sm120, qwen4-35b-a3b
old-chart-notes: true
---
With `--hc-bf16`, every hyper-connection mixer of a prompt step multiplies the normed BF16 streams (8,192 values a token on Qwen4-35B-A3B) by its 256-row down matrix in one Legion kernel that rebuilds the normed values as it reads them. That kernel now fetches each token's streams in stages of two k steps (128 contiguous bytes a token row, three stages in flight) and keeps the weights in a ring of their own. It's the same change as the Basalt pack stack's [#442](https://github.com/eelgaev/Legion/pull/442), brought to main, where RadixArk's safetensors checkpoint takes the same kernel. Same products in the same order, so the same bits; nothing to turn on.

<div class="stats">
<div class="stat"><b>79 → 65 ms</b><span>the down GEMM's GPU time in an 8K prompt (156 calls, 0.83x)</span></div>
<div class="stat"><b>+0.5 to +1.1%</b><span>prefill with the docs' prefill flags; +0.9 to +1.7% with <code>--qsa-attn-half union</code></span></div>
<div class="stat"><b>0</b><span>output bits changed: chats, deterministic runs at depth 0 / 1.5K / 4K and the long 8K / 32K answers hash as before</span></div>
</div>

## Who gets it

Prompt steps of 2,048+ tokens with BF16 streams between the mixers, so `--hc-bf16` (in the docs' prefill flags and the fast command of the Qwen4-35B-A3B NVFP4 page). The command as shipped keeps F32 streams and cuBLAS for this product and is unchanged. Decode never takes this path.

```chart
title: Qwen4-35B-A3B NVFP4 (RadixArk safetensors), one DGX Spark, the docs' prefill flags
note: prefill tok/s, one request each, mean of three servers per side (ABBA over two sessions).
series: before | now
8K | 8,253 tokens | 4,959 | 4,984 (+0.5%)
32K | 32,730 tokens | 6,022 | 6,070 (+0.8%)
123K | 122,966 tokens | 5,644 | 5,684 (+0.7%)
```

```chart
title: The same, plus `--qsa-attn-half union`
note: prefill tok/s, one request each, one server per side.
series: before | now
8K | 8,253 tokens | 5,117 | 5,204 (+1.7%)
32K | 32,730 tokens | 6,095 | 6,182 (+1.4%)
123K | 122,966 tokens | 5,713 | 5,765 (+0.9%)
```

Small: the down GEMM is about 6% of an 8K prompt's GPU time here. vLLM's numbers for this checkpoint on a GB10 are 4,606 / 4,859 / 5,324 tok/s at 8K / 32K / 123K, so with the prefill flags Legion is ahead at all three lengths; as shipped (4,065 / 4,773 / 4,526 in the same runs) it still isn't.
