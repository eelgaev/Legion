---
title: NemoChonk-Nano-95B-A7B UD-Q4_K_XL (Mistral 5 Nano) on Legion: DGX Spark and 2x V100
time: 2026-12-21T20:00Z
description: Mistral and NVIDIA's NemoChonk Nano runs on Legion five days after release, on one DGX Spark and on two 16 GB V100s with MoE streaming; faster prefill than llama.cpp; TBD: smarts verdict vs Qwen4-35B-A3B.
prs: 556, 558, 557, 559, 561, 562, 563
tags: dgx-spark, ac922, v100, sm120, sm70, nemochonk, qwen4-35b-a3b
draft: true
---
NemoChonk-Nano-95B-A7B, the preview of Mistral 5 Nano, came out on 2026-12-16. Five days later it runs on
Legion: on one DGX Spark, and on two 16 GB V100s in an AC922 by streaming its experts from host memory. Prefill
is faster than llama.cpp at every length. TBD: one sentence with the smarts verdict against the Qwen4-35B-A3B we
run every day. The latest vLLM, 0.35, doesn't support it yet.

## What NemoChonk is

NemoChonk is a model family from Mistral, and Nano is its small member, published as Mistral 5 Nano Preview.
Mistral says it is the first model they pretrained together with NVIDIA, through the Nemotron Coalition, and it
shows: it mixes a Nemotron-style hybrid body with Mistral's tokenizer and chat format.

- **95.2B parameters, 6.7B active per token**, shipped in MXFP4. 1M-token context (Legion caps it at 262K for now).
- **Three hyper-connection streams** instead of one residual: every layer reads a mix of the three and writes
  back into all of them.
- **Gated DeltaProduct layers** for most of the depth: a recurrent delta rule with three Householder steps per
  token, so most layers keep a fixed-size state instead of a growing KV cache.
- **Eight attention layers** (multi-query, no positions) with a DeepSeek-style **lightning indexer** that picks
  each token's 2,048 best earlier positions; attention past that budget is sparse.
- **A latent MoE**: 512 experts, 10 per token, running at a 768-wide latent with squared-ReLU, plus a shared expert.
- **An MTP head** in a file of its own, for speculative decoding.
- Mistral's chat format: `[THINK]` reasoning, `[TOOL_CALLS]` tool calls, and reasoning effort low / high / max.
- About 50 languages, Hebrew included. License: Mistral 5 Ecosystem Open-Weight.

The graph follows llama.cpp's NemoChonk support by Xuan-Son Nguyen
([ggml-org/llama.cpp#35028](https://github.com/ggml-org/llama.cpp/pull/35028)), the MTP head its
[#35052](https://github.com/ggml-org/llama.cpp/pull/35052) and the recurrent-state rollback for speculative
decoding its [#35206](https://github.com/ggml-org/llama.cpp/pull/35206).

## Is it smarter than Qwen4-35B-A3B?

Mistral's model card says it is. We checked ourselves with 60 fresh questions with checkable answers (math,
logic, coding graded by hidden unit tests, facts, exact-format instructions, Hebrew, a fact buried in about 28K
tokens), plus 16 harder math and coding questions, two samples each, both models at high reasoning effort on
Legion. The Qwen4 we serve every day is AtomicChat's Uncensored-AD finetune; RadixArk's NVFP4 build is the stock
model.

| Category | NemoChonk UD-Q4_K_XL | Qwen4-35B-A3B Uncensored-AD Q5_K_M | Qwen4-35B-A3B NVFP4 (RadixArk) |
|--|--:|--:|--:|
| Math | 24/24 | 22/24 | TBD |
| Logic | 19/19 TBD(20) | 17/20 | TBD |
| Coding | 15/15 TBD(20) | 20/20 | TBD |
| Knowledge | 8/8 TBD(16) | 16/16 | TBD |
| Instruction following | 8/8 TBD(16) | 15/16 | TBD |
| Hebrew | 5/5 TBD(12) | 12/12 | TBD |
| Long context (~28K tokens) | 12/12 | 12/12 | TBD |
| Hard math | TBD | 20/20 | TBD |
| Hard coding | TBD | 7/12 | TBD |
| **All** | **TBD** | **141/152 (92.8%)** | **TBD** |

Qwen4 lost most of its points to answers that never came: three spent all 12K tokens thinking (an
adjacent-peg Tower of Hanoi twice), and three came back empty. NemoChonk had none of those, and its answers were
shorter (a median 100 tokens to Qwen4's 257).

TBD: the writing section (blind-graded English and Hebrew writing, with Gemma 4 31B as the reference) and 2-3
side-by-side excerpts.

## Speed on one DGX Spark

TBD chart from the final numbers (decode 1/4/16 users, prefill 4.2K/16.8K/260K), every engine with and without
drafting. Today's numbers, UD-Q4_K_XL on both engines:

| Engine | Drafting | 1 user | 4 users | 16 users | Prefill 4.2K | 16.8K | 260K |
|--|--|--:|--:|--:|--:|--:|--:|
| Legion | none | 33.9 | 85.1 | 131.7 | **1,149** | **1,164** | **981** |
| Legion | MTP | 40.6 | 85.1 | 123.3 | TBD | TBD | TBD |
| llama.cpp 6a72ead81 | none | 36.2 | 90.9 | 165.6 | 1,076 | 1,084 | 693 |
| llama.cpp | MTP | TBD | TBD | TBD | TBD | TBD | TBD |
| vLLM 0.35 | — | not supported | not supported | not supported | not supported | not supported | not supported ¹ |

¹ The latest vLLM, 0.35, doesn't support NemoChonk, five days after its release.

The model's tokenizer turns the standard 8K and 32K benchmark prompts into 4.2K and 16.8K tokens. Prefill is
measured from the server's prefill time of a one-token request.

## Speed on two 16 GB V100s (AC922)

NemoChonk's 53 GB of weights don't fit in two 16 GB V100s, so Legion keeps the routed experts in host memory
and caches the hottest ones in each GPU's free VRAM; misses are read in place over NVLink. On two GPUs the
cache holds about 22 GB of experts with a 93-95% hit rate.

| Engine | Setup | 1 user | 4 users | 16 users | Prefill 4.2K | 16.8K | 260K |
|--|--|--:|--:|--:|--:|--:|--:|
| Legion | 1 GPU, experts from host, no cache | 28.0 | 40.1 | 39.6 | 672 | 690 | 633 |
| Legion | 2 GPUs, expert cache | 42.7 | 80.2 | 75.2 | 1,140 | 1,597 | 1,697 |
| Legion | 2 GPUs, + kernels + MTP / DFlash2 | TBD | TBD | TBD | TBD | TBD | TBD |
| llama.cpp | 2 GPUs, experts on CPU | TBD | TBD | TBD | TBD | TBD | TBD |
| vLLM 0.35 | — | not supported | not supported | not supported | not supported | not supported | not supported ¹ |

## What it took

| PR | What it does |
|--|--|
| [#556](https://github.com/eelgaev/Legion/pull/556) | NemoChonk support: the `nemochonk` module (hyper-connection streams, DeltaProduct layers, the indexer, the latent MoE), Mistral's chat format and tool calls, reasoning effort, the tokenizer's digit split, `legion gguf check` |
| [#558](https://github.com/eelgaev/Legion/pull/558) | Paged sparse attention past the indexer's 2,048 picks, so the 260K prompt finishes (981 tok/s vs llama.cpp's 693) |
| [#557](https://github.com/eelgaev/Legion/pull/557) | MTP drafting from the separate head file, with the recurrent-state rollback: +19% at 1 user on the Spark |
| [#559](https://github.com/eelgaev/Legion/pull/559) | The expert cache for experts without a gate weight, and NemoChonk over two GPUs on the AC922 |
| [#561](https://github.com/eelgaev/Legion/pull/561) | One op for the hyper-connection mixing on small steps, and MTP on the two-GPU expert-cache setup |
| [#562](https://github.com/eelgaev/Legion/pull/562) | DeltaProduct states advanced in place, without the state copy (about 5% of a 16-user step) |
| [#563](https://github.com/eelgaev/Legion/pull/563) | Few-row MMQ for the routed experts at 2-24 rows (`--expert-mmq-few`), after llama.cpp's few-row MMQ |
| TBD | DFlash2 with TensorFold's drafter ([TensorFold/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2)) |
| TBD | MXFP4 expert kernels for V100 |

## What's next

TBD: the remaining 16-user decode gap on the Spark, vision (the mmproj), and contexts past 262K.
