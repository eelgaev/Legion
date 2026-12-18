---
title: Gemma 4 31B: graph setup hidden behind the prompt
time: 2026-12-13T06:36Z
description: On two V100s, the ~45 ms of per-request graph setup now runs while the prompt computes: short replies +5-14%, same output.
prs: 408
tags: ac922, v100, sm70, gemma4
old-chart-notes: true
---
Gemma 4 31B on an AC922 with two V100s (tensor parallel, MTP) paid ~45 ms of host-only graph setup on every request, with both GPUs idle. That setup now runs while the prompt step computes: the first verify step of a reply drops from 40-100 ms to ~25-30 ms, short replies get 5-14% faster, and the output is byte-identical.

## Where the 45 ms came from

With tensor parallelism, ggml's meta backend keeps per-GPU copies of every graph's tensors in two rotating containers. `--meta-co-init` files the step's graphs (verify, decode and the MTP head's passes) together so they alternate without setup. But a new request's prompt graph lands in the other container and drops them, so either the prompt step or the first verify step had to set them all up again: ~20K tensors at ~2.3 us each.

## What changed

The prompt graph is now set up alone and launched without waiting. While the GPUs work on the prompt, the host sets the step's graphs up again, then re-files the prompt graph next to them so its outputs can be read, and only then waits. Same graphs, same tensors and memory, so same output: the `--deterministic` chat hashes match the previous build. No new flag; it's part of `--meta-co-init` ([#408](https://github.com/eelgaev/Legion/pull/408)).

```chart
widths: whole
title: Gemma 4 31B QAT UD-Q4_K_XL, AC922 (2x V100), 1 user
note: tok/s over 8 requests, temperature 0, MTP k=3; before = main, after = #408.
series: before | after
Short replies | 32 tokens, production | 64.9 | 73.8 (+13.7%)
Short replies | 32 tokens, --deterministic | 72.6 | 76.3 (+5.0%)
Chats | 256 tokens, production | 96.0 | 97.0 (+1.0%)
Chats | 256 tokens, --deterministic | 101.6 | 102.7 (+1.1%)
```

The overlap isn't completely free: on very short prompts the host work runs a little past the prompt's GPU time, so time to first token goes up by 4-12 ms while the first verify step loses ~20 ms. Four users and a 5.7K-token prefill come out the same as before.
