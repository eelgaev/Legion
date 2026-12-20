---
title: Gemma 4 31B QAT UD-Q4_K_XL on two V100s: the MTP draft model's norms fused too
time: 2026-12-20T11:23Z
description: The norm-pair kernel now also covers Gemma 4's MTP assistant and the final norm before the LM head. Decode is 0.4-0.8% faster on an AC922 with 2 V100s, bit for bit the same output.
prs: 446
tags: ac922, v100, sm70, gemma4
---
The [norm-pair kernel](2026-12-15-gemma-meta-norms.html) covered the big model's layers. The small MTP assistant that
drafts the next tokens still ran plain ggml norms, and so did the final norm before the LM head.
[#446](https://github.com/eelgaev/Legion/pull/446) puts both through the same kernel. Same output, a small gain.

## Where the launches were

Each decode step on Gemma 4 31B with MTP runs the assistant three times (one draft token each), one row at a time.
Every assistant layer ends like a big-model layer: post-norm, residual add, layer scale, then the norm that reads the
new residual. That's four small ggml kernels per layer, around 4.6 us each, about 2,000 launches a second. Now it's two
fused kernels per layer, and the assistant's final norm rides along with its last layer.

The big model's last layer gets the same thing: its post-FFN kernel also makes the final output norm that the LM head
and the MTP capture read, instead of a separate rms_norm + mul. Each block sums the squares in ggml's order, so every
bit matches.

```chart
title: Gemma 4 31B QAT UD-Q4_K_XL + MTP k=3, AC922 with 2 V100s, --tp 2
note: Fixed prompts at temperature 0 with --deterministic, median of 5 rounds. Per-request tok/s at 1 and 4 users, total at 16 (queued on 4 sequences). Before = the norm-pair kernel in the big model only (#443). Every text hash identical.
series: before | #446
1 user | decode | 118.6 | 119.3 (+0.6%)
4 users | decode | 52.7 | 52.9 (+0.4%)
16 users | decode | 185.1 | 186.6 (+0.8%)
8K | prefill | 1010 | 999
32K | prefill | 825 | 824
hardware: IBM AC922, 2x V100-SXM2 16GB (sm_70)
cli Legion: legion serve --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf --device cuda --tp 2 \
  --max-seqs 4 --prefix-cache-states 0 --deterministic \
  --spec mtp --spec-draft mtp-gemma-4-31B-it.gguf --spec-k 3
```

Small, but every one of the five 1-user rounds came out above every round before it. Prefill doesn't change: prompt
steps over 64 rows keep ggml's kernels. Like the rest of the norm fusion it's on by default for Gemma 4 under `--tp`
(`--no-meta-norm-add` keeps ggml's norms, for comparisons).
