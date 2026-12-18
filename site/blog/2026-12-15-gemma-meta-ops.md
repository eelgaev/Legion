---
title: Gemma 4 31B on two V100s: the small kernels spread out
time: 2026-12-15T03:16Z
description: The greedy pick and the post-norms of Gemma 4 31B's decode steps now run as Legion kernels on the tensor-parallel device: argmax 50-90 us to 7-10 us, the norms 7.4 to 3.3 us, one user 3% faster, same output.
prs: none
tags: ac922, v100, sm70, gemma4
old-chart-notes: true
---
Gemma 4 31B on an AC922 with two V100s runs tensor parallel through ggml's meta device, where every op was a ggml-cuda kernel. Two of them used only a few of the GPU's 80 SMs on a decode step: the greedy pick over the 262,144-token vocabulary and the norms right after each all-reduce. Both now run as Legion kernels that spread each row over many blocks, with the same bits: one user decodes 3% faster, with byte-identical output.

## Legion ops on the meta device

The meta device hands each GPU its piece of every subgraph (the nodes between two all-reduces) and that GPU's ggml-cuda backend runs it. ggml-cuda can't run our ops, so they never appeared in tensor-parallel graphs. Now, when a model asks for them, each GPU backend's graph compute goes through a small wrapper: a piece with Legion ops runs as ggml-cuda segments around the ops' kernels, in order on the GPU's stream, and every segment keeps the piece's graph id so ggml-cuda still replays its captured CUDA graphs. No ggml changes.

## The two kernels

**Argmax.** ggml's argmax runs one block a row: ~50 us for a 4-row verify step and ~90 us in each MTP draft pass, about 0.3 ms of a 27 ms step. Legion's split argmax (each row over up to 64 blocks, then joined in order with ggml's tie rule) does the same picks in 7-10 us.

**Post-norm and residual add.** The post-attention and post-FFN norms come right after the all-reduces, as ggml's fused rms_norm + mul + add, one block a row: 7.4 us for 4 rows, 120 times a step. The new kernel spreads every row over six blocks. Each block sums the whole row exactly the way ggml's block does (the same threads over the same columns, the same warp reductions), so all of them get the same scale, and then writes its own slice: 3.3 us, the same bits. Since the norm is the first node of its piece, it costs one extra launch and no extra graph launch.

```chart
title: Gemma 4 31B QAT UD-Q4_K_XL, AC922 2x V100, --tp 2 + MTP
note: tok/s total, fixed prompts at temperature 0 with --deterministic; main vs --meta-argmax --meta-norm-add. Every text hash identical.
series: before | after
1 user | per request 112.1 → 115.7 | 96.7 | 99.5 (+2.9%)
1 user at 1.5K | per request 99.0 → 104.5 | 61.7 | 63.1 (+2.3%)
4 users | | 166.7 | 168.4 (+1.0%)
16 users | 4 sequences, queued | 181.1 | 184.4 (+1.8%)
```

Prefill is unchanged (8K ~1,055 tok/s, 32K ~860 either way): prompt steps keep ggml's kernels. Both are opt-in for now: `legion serve --meta-argmax --meta-norm-add`.
