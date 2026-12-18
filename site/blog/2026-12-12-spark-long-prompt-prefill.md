---
title: Bigger prompt steps on a Spark, same output
time: 2026-12-12T19:16Z
description: Qwen4-35B-A3B on one DGX Spark now prefills a long prompt in 16K steps that give byte-identical output to 4K steps: +2.9% at 32K, +2.8% at 123K, nothing slower.
prs: 406
tags: dgx-spark, sm120, qwen4-35b-a3b
general: true
old-chart-notes: true
---
On one DGX Spark, Legion now prefills a long prompt for Qwen4-35B-A3B (and other qwen4exp MoE models) in 16K-token steps instead of 4K ones. Each routed expert is read once per 16K tokens instead of once per 4K, so long prompts get a bit faster: +2.9% at 32K and +2.8% at 123K. Greedy output stays byte-identical to the 4K steps, and short prompts and decode don't move. It's the new default, so there's nothing to turn on.

<div class="stats">
<div class="stat"><b>+2.9%</b><span>prefill, 32K prompt, Qwen4-35B-A3B NVFP4 on one DGX Spark</span></div>
<div class="stat"><b>+2.8%</b><span>prefill, 123K prompt, the same</span></div>
<div class="stat"><b>0</b><span>changed bits: chats, long replies and concurrent runs hash as before</span></div>
</div>

## Why bigger steps weren't free before

Changing the step size usually moves the output a little. The MoE router's logits come from a cuBLAS matmul, and cuBLAS picks its algorithm by the number of tokens, so a 16K step gives slightly different router bits than four 4K steps. Legion already had `--prompt-step-grid`, which cuts prompts only at multiples of a grid so the other kernels keep their bits. Now the router matmul also runs once per grid cell, so each 4K cell of a 16K step makes exactly the call a 4K step would. That's what makes the big steps exact ([#406](https://github.com/eelgaev/Legion/pull/406)).

## The catch at 8K

The first version lost 4.5% at 8K. Qwen4-35B-A3B has a 19 GiB n-gram embedding table (FP8, one table that one of its layers adds in) that Legion reads from the file row by row, and the read-ahead for a new prompt was sized by the step. With 16K steps, an 8K prompt's first step waited for all 8K tokens' rows, while 4K steps start after 4K of them and read the rest while the GPU works. Now a prompt's first step is one 4K cell and its read-ahead only covers that cell. After that come 16K steps, read ahead a whole step at a time. The cuts still fall on the 4K grid, so the bits don't change.

The big steps are only for a prompt alone in its step. When a prompt shares a step with other users' decode rows or other prompts, the step stays at 4K, just like before, so busy servers batch exactly as they always did.

```chart
title: Qwen4-35B-A3B NVFP4, one DGX Spark (GB10): prefill
note: tok/s to the first token, the run-docs command as shipped, 4K steps vs 16K steps on the 4K grid, mean of an ABBA pair each.
series: 4K steps | 16K steps on the 4K grid
2K prompt | | 3,197 | 3,196 (0.0%)
8K prompt | | 4,071 | 4,065 (-0.1%)
32K prompt | | 4,393 | 4,521 (+2.9%)
123K prompt | | 4,274 | 4,396 (+2.8%)
```

Decode stays flat: 35.6 vs 35.5 tok/s for one user, 106.1 vs 106.5 for 4 users and 260.6 vs 260.8 for 16. The test chats, the 2K/8K/32K/123K replies, and the 4- and 16-user runs with `--deterministic` (including a long prompt arriving while 4 users decode) all hash identical to before.

## What it costs

Memory. The three kept prompt-step graphs take 5.0 GiB each instead of 1.5 GiB, so about 10 GiB more of the Spark's unified memory. The KV pool stays the same (262,144 tokens with the run-docs command). It only kicks in for a qwen4exp MoE model alone on one integrated GPU, and only if you didn't set `--max-batch-tokens`, `--prefill-chunk` or `--prompt-step-grid` yourself. Set any of them and you get your own steps back.
