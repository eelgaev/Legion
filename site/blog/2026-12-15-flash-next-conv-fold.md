---
title: Qwen3.8-Flash-Next: the DeltaNet conv folded in on one DGX Spark
time: 2026-12-15T13:56Z
description: The conv fold that Qwen4-35B-A3B got in #449 now runs on Qwen3.8-Flash-Next too: GDN time per 8K prompt 210 to 156 ms, prefill about 2% faster on one DGX Spark, same output.
prs: 449
tags: dgx-spark, sm120, qwen3.8-flash-next, qwen4-35b-a3b
old-chart-notes: true
---
The conv fold that Qwen4-35B-A3B got in [#449](https://github.com/eelgaev/Legion/pull/449) now runs on Qwen3.8-Flash-Next too. Its Gated DeltaNet layers take 156 ms per 8K prompt instead of 210, prefill goes up about 2%, and the output is byte-identical.

## What changed

\#449 moved the causal conv of a GDN layer into the delta rule's prompt kernel (the idea comes from Basalt's `gdn_prepare_kernel`, itself adapted from Infernix), but only where the value heads leave at least 8 SMs idle. Flash-Next has 48 value heads, one CTA each, on a GB10's 48 SMs, so it kept the separate `conv_silu` pass. The reasoning was that the separate pass keeps every SM busy, and one early A/B looked 3% slower with the fold. Measured again with nsys and in a microbench, the fold wins there as well: a 4,096-token layer step drops from 3.0 ms (conv pass, then the delta rule) to 2.1 ms. So the gate is gone and every MoE GDN layer on compute capability 12.x folds the conv. The split `gdn_pipe` kernel still needs spare SMs for its producers, so Flash-Next runs the single folded kernel.

The folded kernel also reads its conv taps differently. They now sit column-major in shared memory (the checkpoint's own layout), so a column's 4 taps come in as one 16-byte load instead of four. Same values, same order, same bits; the 4,096-token step goes from 2.12 to 2.00 ms. `--no-gdn-conv-fold` still turns the fold off for comparisons.

```chart
max: 2300
widths: whole
title: Qwen3.8-Flash-Next UD-Q4_K_XL, one DGX Spark
note: Prefill tok/s, one request each, mean of 2 servers per side (ABBA), docs command without drafting. Before = #449 (main's kernels for this model), after = this change. GDN per 8K prompt (nsys) 210 → 156 ms. Chats, long 8K/32K answers and det C=1 at depth 0/1.5K/4K: every hash identical. Decode unchanged (29 tok/s both).
series: before | after
8K | 8,242 tokens | 2,102 | 2,150 (+2.3%)
8K' | 8,262 tokens | 2,188 | 2,236 (+2.2%)
32K | 32,719 tokens | 2,178 | 2,213 (+1.6%)
123K | 122,955 tokens, each server from cold | 2,122 | 2,161 (+1.9%)
```

What it costs: nothing at run time. The fold is exact, so a model that already ran it (Qwen4-35B-A3B on `gdn_pipe`) is untouched: same kernels, same hashes, same prefill. In my runs I also tried to speed up `gdn_pipe`'s producers for Qwen4-35B-A3B (L2 prefetch of the next items' rows, one token pair per warp in the conv). The prefetch made it slower and the remap was within noise, so neither is in.
