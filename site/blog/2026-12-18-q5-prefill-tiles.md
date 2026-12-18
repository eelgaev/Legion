---
title: Qwen4-35B-A3B Q5_K_M: up to 8% faster long-prompt prefill, same output
page-title: Qwen4-35B-A3B Q5_K_M: up to 8% faster long-prompt prefill
time: 2026-12-18T21:31Z
description: On a DGX Spark, Qwen4-35B-A3B Q5_K_M prefills 16K and 32K prompts 6-8% faster by running ggml's Q8_0 tiles in L2-sized column groups. Same output bit for bit.
prs: 507, 510, 512
tags: dgx-spark, sm120, qwen4-35b-a3b
---
On a DGX Spark, Qwen4-35B-A3B Q5_K_M prefills 16K and 32K prompts 6-8% faster. The Q8_0 projections were reading input from memory too often during large prompt steps. The fix changes the order the tiles run in. The output is bit-for-bit identical.

## What was slow

The dense projections in this GGUF use Q8_0 and run on the ggml MMQ kernel during prompt steps. MMQ splits the output into 128 x 128 tiles. Each tile gets a block of threads. These blocks are ordered so that neighbors share a weight row tile and move across column tiles. This means each weight row tile reads the full quantized input once.

This is fine if the input fits in the GPU L2 cache, which is 24 MB on the GB10. A 4,096-token step with a 4096-value input is about 19 MB. But a 6,198-token step is 28.6 MB. At that point, the input must be read from DRAM for each of the 16 row tiles. nsys traces of main showed that 2048 x 4096 output projections took 62% more time per token at 6,198 tokens than at 4,096. The 8192 x 2048 projections took 57% more at 12,280 tokens. Long prompts spend most of their time in these big steps, so this was a bottleneck.

## The fix: same tiles, different order

Legion already uses a single quantized input shared across several projections. Legion now launches the tiles itself, with ggml's tile code for the full K range. Column tiles go in groups whose input fits in 10 MiB. Blocks in a group process columns one row tile at a time. This keeps the group input in L2 and streams the weights once per group. This is a standard grouped tile order for GEMMs. Triton's matmul tutorial calls it grouped ordering, and CUTLASS uses threadblock swizzles for the same effect.

Every tile is computed exactly as ggml does it. The tile, K order, and sums are the same. The new launch is only used where ggml would also run each tile on one block, so the output does not change. Greedy answers from 4.2K to 32.7K tokens and chat checks have the same hashes on main and the PR. This is on by default for the GB10 after the merge. Use `--q8-mmq-wide-ggml` to go back to the ggml launch. See [#507](https://github.com/eelgaev/Legion/pull/507).

```chart
title: Qwen4-35B-A3B Q5_K_M GGUF, one DGX Spark
note: Prefill tok/s by prompt length, mean of two runs each (ABBA). Decode: 3 chats x 384 tokens, one user, mean of two runs each.
series: before (main) | after (#507)
8K prompt | 8,205 tokens | 3,253 | 3,247 (-0.2%)
10K prompt | 10,294 tokens | 3,342 | 3,394 (+1.6%)
16K prompt | 16,376 tokens | 3,223 | 3,424 (+6.2%)
32K prompt | 32,730 tokens | 3,161 | 3,410 (+7.9%)
hardware: DGX Spark (GB10) 128GB
cli Legion, before and after: legion serve --model Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf \
  --device cuda --max-seqs 16 --ctx-size 131072 \
  --ngram-ram all --prefix-cache-states 0
```

```chart
title: Decode, same runs
note: tok/s, one user. Decode steps do not use the new path. The small gap is due to heat between runs (the first PR run started at 58 C).
series: before (main) | after (#507)
1 user | 3 chats x 384 tokens | 56.9 | 56.3 (-1.1%)
hardware: DGX Spark (GB10) 128GB
cli Legion, before and after: legion serve --model Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf \
  --device cuda --max-seqs 16 --ctx-size 131072 \
  --ngram-ram all --prefix-cache-states 0
```

Qwen3.8-Flash-Next UD-Q4_K_XL GGUF on the same Spark saw a smaller gain. Prefill went from 2,134 to 2,189 tok/s at 8K (+2.6%) and from 2,288 to 2,349 at 32K (+2.7%). Deterministic MTP checks, long answers, and chats all match main.

## What it costs

There is no extra memory cost. The input is the same one created by shared quantization. Steps where the input fits in one group (up to about 4.5K tokens for a 2048-value input) run as they did before. The two projections in the hyper-connection mixer did not have a pre-quantized input, so they still use the ggml order. Two follow-up PRs fix this. [#510](https://github.com/eelgaev/Legion/pull/510) quantizes the mixer input once for both projections and uses grouped order for the down projection, adding 5-6% to prefill. [#512](https://github.com/eelgaev/Legion/pull/512) has the norm write those quantized blocks directly, adding another 3.6-4.3% on top of #510. Both maintain bit-exact output. They are stacked on [#507](https://github.com/eelgaev/Legion/pull/507) and are still under review.
