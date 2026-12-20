---
title: Gemma 4 31B QAT UD-Q4_K_XL on two V100s: Q/K/V and gate/up as one launch, decode up to 6.5% faster
time: 2026-12-19T16:52Z
description: Under --tp 2, Gemma 4's Q4_0 Q, K and V matvecs (and the FFN's gate and up) now run as one quantize and one launch per GPU. Decode is 3.1-6.5% faster on an AC922 with 2 V100s, bit for bit the same output.
prs: 527
tags: ac922, v100, sm70, gemma4
---
Decode on Gemma 4 31B under `--tp 2` spent a lot of launches on the small projections. Q, K and V read the same normed
input, but ggml quantizes that input to Q8_1 and runs a separate Q4_0 matvec for each of them, and the same goes for the
FFN's gate and up. [#527](https://github.com/eelgaev/Legion/pull/527) runs them as one quantize and one launch per GPU.
On an AC922 with 2 V100s, decode is 3.8% faster for one user and 6.5% faster at 16, and the output is bit-identical.

## Why it's worth it

A V100 does one quantize plus one matvec over the whole group in 45.5 us at 4 columns, against 61.8 us the separate way. On a
decode or verify step that's a handful of rows, these small launches are a real share of the step, and every layer has two such groups.

## What changed

- `--meta-group-mv`, on by default for Gemma 4: on the tensor-parallel device, each GPU's compute hook spots
  consecutive `mul_mat` nodes with Q4_0 weights that read the same F32 input of 1-8 columns and runs them as one
  `quantize_q8_1` and one new `mv_q40` launch.
- `mv_q40` is ggml's own `mul_mat_vec_q<Q4_0, N>` body (same warps, rows per block, `vec_dot_q4_0_q8_1` and
  reductions), looping over the group's weights. Every output is summed in the same order as ggml's, so it's the same
  bits.
- Left to ggml: one-column runs that ggml fuses with the GLU, bias or scale after them, ggml's small-K variant,
  anything that isn't compute capability 7.x, and weights with precision or hint marks.
- Gemma 4 now builds Q, K and V back to back when this is on (the KV write used to put K and V before Q), only for
  steps of up to 8 tokens.
- The Q8_1 scratch is a static device array with a slot per stream, so nothing gets allocated at run time. With no free
  slot, ggml just runs the nodes as before.

Grouping projections that share an input is an old trick; the point here is doing it without touching ggml's numerics.
`--no-meta-group-mv` turns it off.

## Numbers

```chart
title: Gemma 4 31B QAT UD-Q4_K_XL + MTP k=3, AC922 with 2 V100s, --tp 2
note: Standard bench suite, main vs #527. Decode tok/s (total at 4 and 16 users; 16 users queue on the 4 sequences). Prefill: prompt tokens over the time to the first token, one request each.
series: main | #527
1 user | decode | 78.3 | 81.3 (+3.8%)
4 users | decode | 129.8 | 133.8 (+3.1%)
16 users | decode | 119.9 | 127.7 (+6.5%)
8K | prefill | 1056 | 1048 (-0.8%)
32K | prefill | 849 | 851 (+0.2%)
hardware: IBM AC922, 2x V100-SXM2 16GB (sm_70)
cli Legion: legion serve --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf --device cuda --tp 2 \
  --max-seqs 4 --ctx-size 40960 --prefix-cache-states 0 \
  --spec mtp --spec-draft mtp-gemma-4-31B-it.gguf --spec-k 3
```

Prefill doesn't touch this path (big batches go to MMQ), so those two rows are the same within the noise.

With `--deterministic` (1, 2 and 4 users, two rounds each), per request: 1 user 105.2 to 107.4 tok/s, 2 users 76.7 to
78.1, 4 users 50.5 to 49.8. All 48 requests have the same text and the same logprob hash as main, and the greedy chats
hash the same in both runs.

## Coming next

This only covers the tensor-parallel device. The plain CUDA paths (`--tp-per-gpu`, and the `--gpus 2` layer split) still
run one matvec per weight. [#529](https://github.com/eelgaev/Legion/pull/529), still open, brings the same grouping to the
`--gpus 2` split. There each GPU runs whole layers, so the saved launches are a smaller share of a step: +2-3% at 2 or more
users and flat for one, again with the same bits.
