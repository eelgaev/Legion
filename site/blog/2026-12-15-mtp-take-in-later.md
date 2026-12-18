---
title: Qwen4-35B-A3B MTP: the head's prompt take-in moves past the first token
time: 2026-12-15T23:56Z
description: With --spec mtp the MTP head took in every earlier prompt chunk before the next chunk ran, ~2.5 us a token inside the time to the first token. Those passes now run after it: MTP prefill +1.8% at 8K, +0.9% at 123K, same bits.
prs: none
tags: dgx-spark, sm120, qwen4-35b-a3b
old-chart-notes: true
---
With `--spec mtp`, prefill on a DGX Spark (GB10) ran a bit slower than without drafting: 4,556 / 4,901 / 4,610 tok/s at 8K / 32K / 123K against 4,657 / 4,963 / 4,680. An nsys trace showed where it went, and the fix moves that work after the first token. Same passes, same order, same bits.

## What the MTP head costs a prompt

After each prompt chunk, the MTP head takes the chunk in: it runs over the chunk's last hidden rows in 1,024-row pieces and writes its own K/V, which the first drafts read. With `--mtp-take-in-now` (the GB10 default) that happens right after the chunk's step, before the next chunk starts. On Qwen4-35B-A3B NVFP4 each piece takes ~2.5 ms: the eh_proj GEMM ~1 ms, a row copy ~0.3 ms, the input mix, RMS norm, quantize and the hyper-connection mixer ~0.25 ms each. That is ~2.5 us a token, so ~10 ms for a 4,096-token chunk plus ~1 ms of host gap, and ~0.25 s across a 123K prompt. Every chunk but the last paid it inside the time to the first token. The main model's kernels were the same with and without MTP.

## The fix

When a step runs one prompt's chunk alone, its rows now go into a stash on the device (one copy on the stage's stream). The chunk's take-in waits until the prompt's first token is out, and then all the stashed take-ins run in order, before the head's first drafts. Any other step runs them first, so nothing else touches the head between a chunk and its take-in. The pieces are the same size and see the same rows, so the drafts and the output are byte-identical to main. A prompt that ends at its first token skips them entirely, unless the prefix cache or warm sequences could reuse its blocks. The stash is allocated while the first chunk computes. It takes at most an eighth of free memory, never leaves less than 4 GiB free, and goes back as soon as the take-ins have run. It is on by default on integrated GPUs, and `--no-mtp-take-in-later` turns it off.

The work doesn't disappear for requests that generate text. It moves from the time to the first token to the first few decode steps, and the time to the last token stays about the same. What gets faster is the first token, which is what the prefill numbers measure.

```chart
max: 5000
title: Qwen4-35B-A3B NVFP4, --spec mtp, one DGX Spark (GB10)
note: Prefill tok/s, server prefill time, means of 2 servers per side (ABBA). Without drafting: 4,736 / 5,018 / 4,703.
series: before | after
8K | 8,253 tokens | 4,614 | 4,698 (+1.8%)
32K | 32,730 tokens | 4,969 | 4,992 (+0.5%)
123K | 122,966 tokens | 4,656 | 4,696 (+0.8%)
```

That closes most of the gap to running without drafting: 46 / 63 / 259 ms a prompt at 8K / 32K / 123K before, 14 / 33 / 37 ms now. I haven't broken down the rest yet.
