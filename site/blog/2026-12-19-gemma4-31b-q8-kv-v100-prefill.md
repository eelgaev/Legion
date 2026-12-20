---
title: Gemma 4 31B QAT UD-Q4_K_XL, q8_0 KV cache on V100: up to 49% faster long-prompt prefill
time: 2026-12-19T12:57Z
description: Fixing a register spill in the Volta prompt-attention kernel over a q8_0 KV cache takes a 123K-token prompt from 375 to 560 tok/s on two V100s.
prs: 533, 528, 534
tags: ac922, v100, sm70, gemma4, kv
---
On a V100 with a q8_0 KV cache, Gemma 4 31B's prompt attention is now much closer to what it gets from an F16 cache.
[#533](https://github.com/eelgaev/Legion/pull/533) makes a 32K prompt 22% faster and a 123K prompt 49% faster on an AC922 with
2 GPUs, and the output stays bit for bit the same.

## What was wrong

[#528](https://github.com/eelgaev/Legion/pull/528) taught the Volta `mma.sync m8n8k4` prompt kernel to read q8_0 / q4_0 caches
in place. It loads the next 128-dim chunk of K or V into registers while the current chunk is being computed, then dequantizes
it into shared memory. Gemma 4's global layers have 512-wide heads, and the kernel keeps each thread's slice of the output in
registers: that's 128 registers before anything else. On top of that, the quantized prefetch held four 8-value pieces a thread,
five registers each, plus their types, offsets and a mask. The compiler ran out of its 255 registers and spilled 128 bytes a
thread to local memory. The F16 version spills only 40.

## The fix

- Each thread now prefetches one whole q8_0 / q4_0 block (32 values, one scale) of one key per chunk, as aligned 4-byte words:
  9 words for q8_0, 5 for q4_0. That's down from 20 registers to 9, and it also means fewer, wider loads.
- The dequant runs in half2. Each quant goes through a byte permute into an F16 integer and gets the bias subtracted exactly,
  then it's multiplied by the scale in F16. That's the same single rounding of `d * q` as before, so the shared-memory tile
  holds the same bits and the output doesn't change.

At head size 512 the spill goes from 128 bytes to 8 (0 with Gemma's compact cache). The idea of dequantizing K/V tiles on the
way into shared memory comes from llama.cpp's flash-attention kernels.

## Numbers

AC922 with 2 V100s, Gemma 4 31B QAT UD-Q4_K_XL with its MTP head, temperature 0. #528's kernel vs this PR:

| | before | after | F16 cache |
|---|---|---|---|
| prefill 8K tok/s | 1,063 | 1,151 | 1,180 |
| prefill 32K | 783 | 959 | 1,020 |
| prefill 123K | 375 | 560 | - |
| 1-user decode (det) tok/s | 65.1 | 68.8 | 72.6 |

```chart
title: Gemma 4 31B QAT UD-Q4_K_XL, q8_0 KV cache, AC922 with 2 V100s
note: Prompt tok/s to the first token, and 1-user decode tok/s; one run each; before = #528, after = #533.
series: before | after
8K | prefill | 1063 | 1151 (+8%)
32K | prefill | 783 | 959 (+22%)
123K | prefill | 375 | 560 (+49%)
1 user | decode | 65.1 | 68.8 (+6%)
hardware: IBM AC922, 2x V100-SXM2 16GB (sm_70)
cli Legion: legion serve --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf --gpus 2 \
  --spec mtp --spec-draft mtp-gemma-4-31B-it.gguf --spec-k 3 --ctx-size 131072 \
  --cache-type-k q8_0 --cache-type-v q8_0 --paged-quant-prefill --paged-prefill-m884
```

Prompt outputs at 8K, 32K and 123K, plus the greedy text and logprob hashes, match #528 exactly. VRAM is unchanged.

## Turning it on

It's still opt-in. On a V100 with a q8_0 or q4_0 cache, add `--paged-quant-prefill --paged-prefill-m884`. The default kernels
haven't changed. Greedy text over this kernel differs from the default WMMA kernel's, because it sums in a different order.

## Update: the default staged kernel too

[#534](https://github.com/eelgaev/Legion/pull/534) (merged since) does the same for the kernel you get with
`--paged-quant-prefill` alone, without `--paged-prefill-m884`: the staged WMMA kernel. It fetched its q8_0 / q4_0 tiles
as 8-value pieces with 2-byte loads and dequantized them in F32. Now each thread fetches one whole block as aligned
4-byte words and dequantizes it in half2, with the same block loader as the m8n8k4 kernel above, so the bits don't change.
With a q8_0 cache it's now faster than an F16 cache at every length:

| q8_0 cache | before (#533) | after (#534) | F16 cache |
|---|---|---|---|
| prefill 8K tok/s | 965 | 1,027 | 992 |
| prefill 32K | 671 | 751 | 696 |
| prefill 123K | 304 | 362 | 318 |
| 1-user decode (det) tok/s | 64.1 | 67.3 | - |

Same AC922 and model, but a different command from the tables above (`--max-seqs 4 --deterministic`, the staged kernel),
so compare within this table: `legion serve --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf --gpus 2 --max-seqs 4 --spec mtp
--spec-draft mtp-gemma-4-31B-it.gguf --spec-k 3 --spec-gate-cost-model off --spec-max-rows 63 --prefix-cache-states 0 --deterministic
--ctx-size 131072 --cache-type-k q8_0 --cache-type-v q8_0 --paged-quant-prefill`. The prompt outputs and the greedy
text and logprob hashes match #533's exactly.
