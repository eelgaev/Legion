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

The chart kinds (see site/README.md): lines over a few steps, ranked small multiples and a heatmap.

```chart
kind: lines
title: The finding, in one sentence: B holds up as prompts grow, A drops
note: Decode tok/s per prompt length; hover a point for the run counts.
ghost: before, at the previous commit
partial: the 32K run of A stopped early
unit: tok/s
x: 8K | 16K | 32K
y: 0 | auto
series: a | Engine A | Engine A, the full name for tooltips
series: b | Engine B | Engine B, the full name for tooltips | 3
a | 52.1; 3 runs | 44.0; 3 runs; was 40.2 | 31.5; 1 run; partial
b | 50.3; 3 runs | 49.8; 3 runs | 48.9; 3 runs
hardware: DGX Spark (GB10) 128GB
cli-fold: #cli Serve commands
cli Legion: legion serve --model Qwen4-35B-A3B-NVFP4 \
  --max-seqs 16 --ctx-size 131072
```

```chart
kind: ranked
title: The finding: B leads both panels
unit: %
ghost: before, at the previous commit
series: a | Engine A
series: b | Engine B | | 3
panel: Task 1 | % | 0 | 100
a | 80; 16/20; was 75 15/20
b | 95; 19/20
panel: Task 2 score | none | 1 | 5
a | 3.9
b | 4.2
hardware: DGX Spark (GB10) 128GB
cli-ref: #cli the serve commands under the first chart
```

```chart
kind: heatmap
title: The finding: A misses only on task 3
note: Percent correct; darker is better.
columns: Task 1 | Task 2 | Task 3 || Writing
scale: 50 | 100
scale Writing: 1 | 5
series: a | Engine A
series: b | Engine B | | 3
a | 100; 20/20 | 95; 19/20 | 60; 12/20; was 55 11/20 | 3.9
b | 100; 20/20 | 100; 20/20 | 90; 9/10; partial | 4.2
hardware: DGX Spark (GB10) 128GB
cli-ref: #cli the serve commands under the first chart
```
