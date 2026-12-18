---
title: Gemma 4 31B on two V100s: one kernel per norm pair
time: 2026-12-15T07:56Z
description: The pre-norms of Gemma 4 31B's decode steps now ride along in the post-norm kernel on the tensor-parallel device: three ggml launches become one, one user 2.4% faster again, same output.
prs: none
tags: ac922, v100, sm70, gemma4
old-chart-notes: true
---
Earlier today Gemma 4 31B's post-norms on two V100s became [Legion kernels spread over several blocks](2026-12-15-gemma-meta-ops.html). Right behind each of them sat another norm that ggml still ran on one block a row: the FFN's pre-norm, and the next layer's attention pre-norm behind the layer scale. Those now run inside the same kernel. One user decodes 2.4% faster again, with byte-identical output.

## Three launches into one

After the FFN's all-reduce a layer ended with three ggml-cuda kernels on 4-row verify steps: the post-norm and residual add (already ours), a broadcast multiply by the layer scale (3.1 us), and the next layer's rms_norm (6.6 us, four blocks on an 80-SM GPU). The post-attention side had the same shape without the scale. That's 120 norms a step.

The new kernel does all of it per row. Each block computes the whole new residual row, keeps it in registers (eight columns a thread), and sums its squares over the same threads and columns that ggml's norm block would, with the same warp reductions. So every block gets ggml's scale for the second norm too, and writes its slice of both the residual and the normed row. In a microbench on one V100, 4 rows: 8.0 us for the three kernels down to 4.8 us, and every output bit matches ggml's chain.

The blocks a row depend on the row count: the register-heavy blocks fit one per SM, so 6 a row for decode, down to 1 a row at 32 rows and up. The split argmax got the same treatment: 64 blocks a row for one or two rows, 32 from four rows on (4-row verify ~8.5 to ~7.6 us).

```chart
max: 190
title: Gemma 4 31B QAT UD-Q4_K_XL, AC922 2x V100, --tp 2 + MTP
note: tok/s total, fixed prompts at temperature 0 with --deterministic, both with --meta-argmax --meta-norm-add; before: the post-norm kernel alone. Every text hash identical.
series: before | after
1 user | per request 115.5 → 118.6 | 99.5 | 101.9 (+2.4%)
4 users | | 168.9 | 172.1 (+1.9%)
16 users | 4 sequences, queued | 183.9 | 186.1 (+1.2%)
```

Prefill is unchanged (8K 1,006 / 1,012 tok/s, 32K 838 / 826, run to run spread): prompt steps keep ggml's kernels. Still opt-in: `legion serve --meta-argmax --meta-norm-add`.
