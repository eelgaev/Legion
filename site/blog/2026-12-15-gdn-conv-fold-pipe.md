---
title: Qwen4-35B-A3B NVFP4: the DeltaNet conv folded in, the prompt kernel split in two
time: 2026-12-15T12:36Z
description: The Basalt-pack GDN prompt work (conv fold + gdn_pipe) now runs on the RadixArk NVFP4 checkpoint too: GDN time per 8K prompt 174 to 111 ms, prefill 3-5% faster on one DGX Spark, same output.
prs: 421, 444
tags: dgx-spark, sm120, qwen3.8-flash-next, qwen4-35b-a3b
old-chart-notes: true
---
Two Gated DeltaNet changes that so far only ran on Basalt packs now run on the RadixArk Qwen4-35B-A3B NVFP4 checkpoint (and its GGUF) on a DGX Spark: the causal conv happens inside the delta rule's kernel, and that kernel is split into chunk producers and per-head consumers. The GDN layers of an 8K prompt take 111 ms instead of 174, prefill goes up 3-5%, and the output is byte-identical.

## What changed

Before, a prompt step ran the conv as its own kernel (`conv_silu`, about 69 ms of GPU time per 8K prompt), writing every qkv row back out, and then `gdn_ahead` read those rows again for the delta rule (83 ms). Now the delta rule's kernel reads the projection's raw rows with the 3 inputs before each chunk and makes the conv, its SiLU and the q/k norms itself, with the same expressions in the same order. On top of that, `gdn_pipe` puts the GPU's idle SMs to work: one CTA per value head runs the recurrence and the gated norm, and the other SMs prepare each chunk (conv, norms, decays, Gram, inverse) a few chunks ahead and hand it over through a ring in L2. It's a cooperative launch, so if a device can't keep the whole grid resident it falls back to the single kernel.

Both were already in the Basalt pack stack, but there they were gated on the pack's int8 `ssm_out`. This change makes them depend on the GDN layer's shapes instead (compute capability 12.x, 128-wide heads, one prompt group, and value heads that leave at least 8 SMs idle), so the BF16 RadixArk path gets them as well. Qwen3.8-Flash-Next's 48 value heads fill a GB10's 48 SMs, so it keeps the old kernels. It's on by default. `--no-gdn-conv-fold` and `--no-gdn-pipe` turn them off for comparisons.

```chart
max: 6400
widths: whole
title: Qwen4-35B-A3B NVFP4 (RadixArk), one DGX Spark
note: Prefill tok/s, one request each, mean of 3 servers per side (as shipped: 2; 123K after: 1), before = main, after = this change. Chats, det C=1 at depth 0/1.5K/4K and long 8K/32K answers: every hash identical. Decode unchanged (35-37 tok/s both).
series: before | after
8K | docs prefill flags | 4,873 | 5,090 (+4.5%)
32K | docs prefill flags | 5,991 | 6,273 (+4.7%)
123K | docs prefill flags | 5,612 | 5,861 (+4.4%)
8K | as shipped | 4,070 | 4,185 (+2.8%)
32K | as shipped | 4,763 | 4,976 (+4.5%)
123K | as shipped | 4,530 | 4,702 (+3.8%)
```

Per op (nsys, one 8,253-token prompt, docs prefill flags): GDN 174 → 111 ms out of 1,401 → 1,341 ms of GPU time. The conv's 69 ms is gone; `gdn_pipe` takes 90 ms where `gdn_ahead` took 83.

## Credit

The conv fold and the prepare/chunk split come from [Basalt](https://github.com/jesdga95/basalt)'s `gdn_prompt.cu` (MIT), which itself adapts Infernix (Apache-2.0). Legion first ported them for Basalt packs ([#421](https://github.com/eelgaev/Legion/pull/421), [#444](https://github.com/eelgaev/Legion/pull/444)); this carries the same kernels to main.
