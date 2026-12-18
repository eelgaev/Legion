---
title: Qwen4-35B-A3B NVFP4: what changed, in a few words
time: 2026-12-31T12:00Z
description: One sentence for the post lists, the feed and link previews, with the headline number.
prs: 1
tags: dgx-spark, sm120, qwen4-35b-a3b
draft: true
---
The first paragraph is the lede: what changed and why it matters, with the pull request,
[#1](https://github.com/eelgaev/Legion/pull/1).

## A section

Text with `--flags` in backticks, **bold**, *italic* and [links](https://github.com/eelgaev/Legion).

- a list item
- another one

| prompt | before | after |
|---|---|---|
| 8K | 3,253 | 3,247 |

```chart
title: Qwen4-35B-A3B NVFP4, one DGX Spark
note: Decode tok/s; what was compared, how many runs.
series: before | after
1 user | decode | 50.0 | 100.0 (+100%)
4 users | decode, per user | 40.0 | 60.0 (+50%)
hardware: DGX Spark (GB10) 128GB
cli Legion: legion serve --model Qwen4-35B-A3B-NVFP4 \
  --max-seqs 16 --ctx-size 131072
```
