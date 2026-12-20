---
title: Qwen3.8-Flash-Next NVFP4: Steven's NVFP4 experts on the fused expert GEMM (--nvfp4-fused)
time: 2026-12-20T20:41Z
description: Steven (ccckblaze) taught Legion's fused expert GEMM to take NVFP4 expert stacks with their scales, so V100s, which have no FP4 tensor cores, get one fused op per stack for NVFP4 experts. It's opt-in with --nvfp4-fused: off is bit-identical, on keeps KL under 0.001 and the task score at 93% on nvidia's Qwen3.8-Flash-Next NVFP4.
prs: 308, 484, 483
tags: dgx-spark, sm120, ac922, v100, sm70, qwen3.8-flash-next
draft: true
---
This one is all [Steven (@ccckblaze)](https://github.com/ccckblaze)'s work. In
[#308](https://github.com/eelgaev/Legion/pull/308) he taught Legion's fused expert GEMM to take NVFP4 expert stacks with
their per-expert scales, building on his VRAM scale pool from [#314](https://github.com/eelgaev/Legion/pull/314).
[#484](https://github.com/eelgaev/Legion/pull/484) turned his env var into a flag, and
[#483](https://github.com/eelgaev/Legion/pull/483) brought it all to main. It landed as a merge, not a squash, so his
commit is on main under his name.

## What his kernel does

The fused expert GEMM (`src/cuda/moe_gemm.cu`) is a five-stage pipeline whose `Piece` stage expands weight blocks into
fp16 tiles for the `m8n8k4` MMA. Steven's changes:

- **The NVFP4 piece.** It expands 36-byte NVFP4 blocks (E2M1 codes plus an FP8 scale) into those fp16 tiles, and the
  epilogues multiply each kind's row (gate, up, down) by its expert scalar. Without the scale pool the kernel is
  byte-for-byte the old op.
- **The E2M1 fold.** He replaced the per-code four-branch assembly with a fold of the code x scale product, so the
  expansion is table work. It's a rewrite of the same numbers, and he proves it on the CPU with
  `tools/nvfp4_e2m1_fold_exact.rs`: all 16 codes x 256 scale bit patterns give equal numbers, and 2^18 random 36-byte
  blocks give bitwise-equal outputs.

This matters most on V100s. sm_70 has no FP4 MMA, so the path dequantizes to fp16 and uses the fp16 tensor cores. In his
words it buys fused-op structure, one op per stack instead of `mul_mat_id` products, not FP4 arithmetic. On his AC922
with V100s and a Qwen3.8-Flash-Next NVFP4 GGUF, he measured roughly double the NVFP4 prefill and C=4 total against the
`mul_mat_id` route. I haven't redone that NVFP4 A/B on my AC922 yet: there's no Flash-Next NVFP4 checkpoint on it (no
disk for it right now). The GLM-5.3-Flash NVFP4 path doesn't take the fused arm either.

## Flag off: the same bits

With `--nvfp4-fused` off, scaled stacks go the old way, and that checks out bit for bit:

- One DGX Spark, nvidia's Qwen3.8-Flash-Next-NVFP4 safetensors with the tiered expert pool forced (4 GiB, ~30 of 512
  experts per layer, so experts really stream): main and the branch with the flag off give the same hashes everywhere,
  det at 1 and 4 users, at 1.5K and 4K deep, and the 3 chats.
- After the last rebase and review fixes, again: 8 of 8 det requests the same text and logprobs, the chats the same,
  19.9 tok/s both.
- Two V100s of my AC922 on a Q4_K GGUF (Flash-Next UD-Q4_K_XL + MTP): identical with the flag off and on, because
  unscaled stacks never reach the new code.

| AC922, 2x V100, UD-Q4_K_XL + MTP | main | flag off | `--nvfp4-fused` |
|---|---|---|---|
| det, 1 user / 4 users tok/s | 64.7 / 57.0 | 64.7 / 57.0 | 64.7 / 57.0 |
| 3 chats tok/s | 75.3 | 75.3 | 75.3 |
| prefill 8K / 32K tok/s | 2,406 / 3,780 | 2,401 / 3,771 | 2,394 / 3,775 |
| hashes (det at 0 / 1.5K / 4K deep, chats) | | same | same |

Command (all three, `--nvfp4-fused` added for the last):
`legion serve --model Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf --device cuda --gpus 2 --experts cache
--max-seqs 16 --ctx-size 131072 --prefix-cache-states 0 --spec mtp --spec-draft mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
--spec-k 2 --deterministic`

## Flag on: very close, not bitwise

On the Spark with the flag on, everything matched the flag-off run except one of three 4K-deep requests, which flipped
on a near tie about 120 tokens in ("The hierarchy begins with..." against "The hierarchy consists of..."). The fold is
exact by itself, but the fused path on full 4096-token prompt steps doesn't give `mul_mat_id`'s bits.

```chart
title: Qwen3.8-Flash-Next NVFP4 (nvidia safetensors), one DGX Spark, tiered expert pool
note: tok/s, temperature 0, --deterministic, one session, the branch binary with and without the flag. det = 128 tokens a request; 4 users = total; chats = 3 x 384 tokens; prefill one prompt per size. The flag-off 32K number looks like an outlier: main, on the same expert code, got 2,248.
series: flag off | --nvfp4-fused
max: row
1 user | det | 18.3 | 18.3
4 users | det, total | 51.7 | 51.6
1 user, 1.5K deep | det | 15.7 | 15.9
1 user, 4K deep | det | 13.5 | 13.5
3 chats | 384 tokens | 19.5 | 19.5
8K | prefill | 1986 | 1998
32K | prefill | 1984 | 2317
hardware: DGX Spark (GB10) 128GB
cli Legion, flag off: legion serve --model Qwen3.8-Flash-Next-NVFP4 --device cuda --prefix-cache-states 0 \
  --deterministic --max-seqs 4 --ctx-size 40960 --kv-cache-tokens 40960 --max-batch-tokens 4096 \
  --experts cache --expert-cache-gib 4 --nvfp4-cache --nvfp4-stage
cli Legion, flag on: legion serve --model Qwen3.8-Flash-Next-NVFP4 --device cuda --prefix-cache-states 0 \
  --deterministic --max-seqs 4 --ctx-size 40960 --kv-cache-tokens 40960 --max-batch-tokens 4096 \
  --experts cache --expert-cache-gib 4 --nvfp4-cache --nvfp4-stage --nvfp4-fused
```

On the Spark it's a wash for speed. So how far does it move the output? Same serve flags, same binary run twice, flag
off as the reference, 40 fixed prompts (8 under 1K tokens, 32 of 1.1-8K) with top-20 logprobs plus 100 exact-answer
tasks:

| flag off vs `--nvfp4-fused` | n | top-1 agree | KL mean | KL p95 |
|---|---|---|---|---|
| first token, all | 35 | 100% | 0.00064 | 0.00294 |
| first token, under 1K tokens | 7 | 100% | 0 | 0 |
| first token, 1K and up | 28 | 100% | 0.00080 | 0.00294 |
| decode positions (shared prefix) | 1,578 | 100% | 0.00086 | 0.00407 |

- Tasks: 93% against 93%, and all 100 replies identical.
- 20 of 35 64-token continuations are identical; the rest part around token 45 on average.
- One flip the table hides: on a 4.3K-token prompt, flag off picks ` b` with EOS second, 0.8 nats behind, and flag on
  stops with EOS right away. So it's really 35 of 36 first tokens.

KL under 0.001 and the same task score, which is what you'd expect from a GEMM path that isn't bitwise.

## Opt-in

Legion's defaults keep greedy output byte-identical, so it stays behind `--nvfp4-fused` (off by default). It applies to
tiered NVFP4 expert stacks, like the `--experts cache --nvfp4-cache --nvfp4-stage` setup in the chart: add
`--nvfp4-fused` to that command.

Thanks, Steven.
