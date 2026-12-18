---
title: Gemma 4 31B on two V100s: the fast small kernels by default
time: 2026-12-16T07:36Z
description: The split argmax and the fused norms for Gemma 4 under --tp are now on by default, and each MTP draft pass reads its outputs back with one wait: one user 6% faster with no flags, same output.
prs: none
tags: ac922, v100, sm70, gemma4
old-chart-notes: true
---
The [split argmax](2026-12-15-gemma-meta-ops.html) and the [fused norm kernels](2026-12-15-gemma-meta-norms.html) for Gemma 4 on the tensor-parallel device were opt-in until now, so a plain `--tp 2` launch didn't get them. They're on by default for Gemma 4 now, and each MTP draft pass also reads its outputs back with a single wait. One user decodes 6% faster with no extra flags, and the output is byte-identical.

## Where a step's time went

A one-user step on two V100s (MTP k=3, ~2.9 tokens a step) is one verify pass of the 31B model, the MTP head's take-in pass and two draft passes, about 26 ms in all. The kept graphs already cover this: after the first few requests no verify or draft graph gets rebuilt at one user, only each new prompt's graph. So the time left outside the big matvecs was in small kernels (ggml's one-block argmax over 262,144 logits, 50-90 us each, and the norms after every all-reduce) and in the gaps between the passes, where both GPUs sit idle while the host reads the picks back.

## What changed

**Defaults.** For Gemma 4 under `--tp`, the greedy picks and the post-norms (with the pre-norm that follows them) now run as Legion's kernels without asking. Both keep ggml's bits, so outputs don't move. `--no-meta-argmax --no-meta-norm-add` bring back ggml's kernels for comparisons; other models aren't touched.

**Pass reads.** A draft pass returned three outputs (the pick, its probability and the next residual) through three synchronous reads, each a copy plus a wait. They're now queued behind the pass on each GPU's stream, with one wait for all of them. The head also skips writing its cache-cell inputs, which it never reads (it uses the main model's cache). That's about 60 us less per pass boundary.

```chart
title: Gemma 4 31B QAT UD-Q4_K_XL, AC922 2x V100, --tp 2 + MTP k=3
note: tok/s total, fixed prompts at temperature 0 with --deterministic, the production flags with no opt-ins; before: the previous build. Every text hash identical.
series: before | after
1 user | per request 112.1 → 118.9 | 96.2 | 102.2 (+6.2%)
1 user at 1.5K | per request 98.7 → 104.2 | 61.7 | 63.5 (+2.9%)
4 users | | 166.2 | 171.5 (+3.2%)
16 users | 4 sequences, queued | 180.1 | 187.2 (+3.9%)
```

The three greedy chats went from 110.2 to 116.3 tok/s with the same text. Prompt steps over 64 tokens keep ggml's kernels, so prefill stays where it was (8K 1,015 / 1,010 tok/s, 32K 828 / 819, one request each). What's left in a step sits mostly in ggml's meta device: each subgraph and each NCCL all-reduce launched one by one inside the verify pass, about 1 ms a step.
