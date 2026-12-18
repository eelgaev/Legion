---
title: Qwen4-35B-A3B: a faster exact indexer, +3.9% prefill at 123K
time: 2026-12-14T22:56Z
description: The QSA indexer's exact scores read half as much shared memory per product, and its top 512 now comes from candidates the scores kernel keeps instead of a second pass over every score: same bits, +3.9% prefill at 123K on one DGX Spark.
prs: none
tags: dgx-spark, sm120, ampere, qwen4-35b-a3b
old-chart-notes: true
---
Qwen4-35B-A3B's sparse attention picks each token's 512 best pools with a lightning indexer: a score for every (token, pool) pair, then a top-k and a select. Legion computes those scores bit for bit as ggml does (an FP32 FMA chain per head over the 128 dims), so the picks never drift. Two changes make that exact indexer faster on Ampere and newer GPUs: the scores kernel reads about half as much shared memory per product, and at long context the top-k reads a short list of candidates the scores kernel keeps instead of every score. Same bits, nothing to turn on.

<div class="stats">
<div class="stat"><b>0.78x</b><span>indexer time (scores + top-k) per 4,096-token call at 30,720 pools (123K)</span></div>
<div class="stat"><b>+3.9%</b><span>prefill at 123K (+0.8% at 32K)</span></div>
<div class="stat"><b>0</b><span>picks, scores or output bits changed: chats, long prompts and depth runs hash as before</span></div>
</div>

## Fewer shared-memory reads in the scores

On a DGX Spark the exact scores kernel was held back by shared-memory reads, not by its FMAs. The old kernel gave each thread 4 tokens x 4 pools, with two token groups per warp, so every query value it read from shared memory fed only 8 products. The new one gives a warp 4 tokens and 128 pools: each query read is one broadcast float4 (4 dims) for 16 products, and each key read is 4 F16 dims of one pool, 8 bytes a lane from padded, conflict-free rows. Queries and keys stream 16 dims at a time through a two-stage cp.async ring. Every (token, pool, head) is still the same FMA chain over the dims in order, then the same head sum, mask and bias, so the scores are the old kernel's to the bit (`legion qsa-bench --scores-prompt` checks them against ggml's chain). Volta and Turing keep the old kernel. Per 4,096-token call the scores went from 2.26 to 1.86 ms at 8,192 pools (32K of context) and from 8.8 to 7.2 ms at 30,720 pools (123K). For comparison, [Basalt](https://github.com/jesdga95/basalt) (MIT) scores its blocks on BF16 tensor cores, which is faster but doesn't keep these bits; its indexer was the yardstick here.

## The top-k from candidates

At long context the top-k was a second pass over all the scores: at 123K, half a gigabyte per 4,096-token chunk read back from memory, about a third of the indexer's time. Now, before the scores, a small pass scores 512-1,024 evenly spread pools of every row and takes a threshold guess from them (roughly the score that about twice 512 pools of the row should beat). The scores kernel then writes the scores as before, and also appends every entry at or above the guess to the row's candidates. If at least 512 and at most 2,048 entries made it, the candidates contain every entry at or above the row's 512th best score, so the same radix select over them finds the same threshold, and two bitmaps over the pool indexes put the picks out in the same order with the same tie rule (above the threshold in index order, then the lowest indexes at it). A row whose guess missed just reads its full row of scores like before; nothing depends on the guess being right, only the speed. Same idea as the sample-threshold top-k Legion already uses for very wide rows, moved into the scores kernel.

It is on from 8,192 listed pools (32K of context); below that the full-row top-k is cheap and the sample costs more than it saves. `legion serve --qsa-topk-unfused` keeps the two passes, for comparisons. `legion qsa-bench --score-topk` times both and checks picks, scores and selections against each other and the picks against the CPU rule, with tied scores and clustered tops. Scores + top-k per 4,096-token call: 3.05 to 2.61 ms at 8,192 pools, 5.74 to 4.97 ms at 16,384 and 11.2 to 8.75 ms at 30,720. The select after the top-k also skips its sort when the picks already come as two ascending runs (the top-k's order on a prompt step).

```chart
title: Qwen4-35B-A3B NVFP4 (RadixArk safetensors), one DGX Spark
note: prefill tok/s, the docs' prefill flags, one request each, mean of five interleaved runs per side.
series: before | now
8K | 8,210 tokens | 6,312 | 6,306 (-0.1%)
32K | 32,708 tokens | 6,959 | 7,017 (+0.8%)
123K | 122,498 tokens | 6,283 | 6,527 (+3.9%)
```

The gain grows with the context because the indexer's work does: the 8K prompts are within run-to-run noise, and only the last chunk of a 32K prompt reaches 8,192 pools. Decode is unchanged (62-63 tok/s both). The next step would be not writing the scores at all, which needs the select to get each pick's score from the candidates.
