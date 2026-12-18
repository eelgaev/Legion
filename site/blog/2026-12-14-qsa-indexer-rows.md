---
title: Qwen4-35B-A3B: the indexer stops writing its scores
time: 2026-12-15T00:56Z
description: When the scores kernel's candidates hold a row's top 512, Legion no longer writes that row's scores (about half a gigabyte per 4K chunk at 123K), and the select gets liveness from the candidates: same bits, indexer + select 9% faster per call at 123K, +0.5% prefill.
prs: none
tags: dgx-spark, sm120, qwen4-35b-a3b
old-chart-notes: true
---
Since the [last indexer change](2026-12-14-qsa-indexer-exact-faster.html), the top 512 pools of a prompt token come from candidates the scores kernel keeps, not from a second pass over every score. The scores themselves were still written, though: at 123K that is about half a gigabyte per 4,096-token chunk, kept only for the select after the top-k and for the rows whose candidates missed. Now rows whose candidates hold their top 512 are never written at all. Same bits, nothing to turn on.

<div class="stats">
<div class="stat"><b>0.91x</b><span>indexer + select time per 4,096-token call at 30,720 pools (123K)</span></div>
<div class="stat"><b>+0.5%</b><span>prefill at 123K (8K and 32K within noise)</span></div>
<div class="stat"><b>0</b><span>picks, selections or output bits changed: chats, long prompts and depth runs hash as before</span></div>
</div>

## What the scores were still for

After the top-k, the select turns each token's picked pools into positions. It read one score per pick, only to drop picks scoring -inf (pools the token can't see, when it sees fewer than 512). And a row whose threshold guess missed (fewer than 512 or more than 2,048 entries reached it) took its top-k from the whole row. So every row got written in full, and the select did 512 scattered reads per token on top.

## What changed

- The candidate pass of the scores kernel writes only the candidates (key and pool index), not the row.
- The top-k from candidates knows every pick's key, which is the score's bits in sortable order. If every pick is live it marks the row as such, and the select skips the score reads for that token. If any pick is dead, it writes those picks' scores back from their keys (the key-to-float map is one to one, so they're the same bits) and the select reads them as before.
- Rows whose guess missed are listed after the candidate pass and scored again by the same kernel: the same FMA chain per (token, pool, head), so the same bits, packed 32 listed rows to a tile instead of 32 neighbours. On real prompts this is rare; it costs time only where it happens.
- With the select's reads gone, the fused path now pays off from 5,120 listed pools (about 20K of context) instead of 8,192.

`legion qsa-bench --score-topk 6144,8192,30720 --tokens 4096` checks picks, selections and every score the select reads against the two-pass path, and the picks against the CPU rule, on noise, tied, clustered and long-context data: no bit differs. Per 4,096-token call with every token deep in its context, scores + top-k + select went from 11.9 ms (two passes) and about 9.5 ms (the candidate top-k with the rows written) to 8.6 ms at 30,720 pools, and from 2.57 to 2.14 ms at 6,144 pools. The select alone went from about 0.75 to 0.3 ms.

```chart
title: Qwen4-35B-A3B NVFP4 (RadixArk safetensors), one DGX Spark
note: prefill tok/s, the docs' prefill flags, one request each, mean of five interleaved runs per side.
series: before | now
8K | 8,210 tokens | 6,323 | 6,327 (+0.1%)
32K | 32,708 tokens | 7,038 | 7,026 (-0.2%)
123K | 122,498 tokens | 6,508 | 6,542 (+0.5%)
```

A small step: the indexer is a modest share of a 123K prompt, and the scores kernel's FMAs, not its writes, are most of the indexer. 8K and 32K are within run-to-run noise. Decode is unchanged (62-64 tok/s both), and the chats, the 32-token replies after 8K, 32K and 123K prompts and the depth 0 / 1,536 / 4,096 runs all hash the same as before.
