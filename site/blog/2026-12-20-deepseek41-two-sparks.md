---
title: DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS on two DGX Sparks: TP, a decode matvec and DSpark, up to 38 tok/s for one user
time: 2026-12-20T19:23Z
description: unsloth's DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS now runs split across two DGX Sparks. One user decodes at 17.7 tok/s plain (llama.cpp b12062 over RPC: 14.6-16.8), 22.5 with --ds41-expert-mv and 30.1-38.2 with its DSpark drafter, and the memory plan now reports the ~177K context that really fits instead of 206K that ran out of memory.
prs: 539, 540, 542, 543, 544, 545
tags: dgx-spark, sm120
draft: true
---
DeepSeek-V4.1-Flash is too big for one Spark even at 2 bits: unsloth's UD-IQ2_XXS of the 1214 checkpoint is ~154 GiB
without its Engram table, and the table is another 126 GiB. So it goes across two DGX Sparks over the QSFP
link. Six PRs: [#539](https://github.com/eelgaev/Legion/pull/539) loads the 1214 GGUFs,
[#540](https://github.com/eelgaev/Legion/pull/540) splits the model over the two machines,
[#542](https://github.com/eelgaev/Legion/pull/542) runs decode experts through the expert matvec,
[#543](https://github.com/eelgaev/Legion/pull/543) and [#544](https://github.com/eelgaev/Legion/pull/544) add the
model's DSpark drafter, and [#545](https://github.com/eelgaev/Legion/pull/545) fixes the long-context memory plan.

<div class="stats">
<div class="stat"><b>17.7 → 22.5 → 31.7 / 38.2 / 30.1</b><span>tok/s, 1 user, 3 chats: TP, + expert matvec, + DSpark</span></div>
<div class="stat"><b>14.6 / 16.8 / 16.8</b><span>llama.cpp b12062 over RPC, same chats</span></div>
<div class="stat"><b>38.1 → 55.0</b><span>tok/s total at 4 users with the expert matvec</span></div>
</div>

No vLLM or SGLang rows here: neither can run this GGUF.

## Loading the 1214 GGUFs

The 1214 files store the Engram the way llama.cpp's converter writes it now: one shared `per_layer_token_embd.weight`
table, the hash parameters as `ple.*` / `engram.token_map` metadata, and `engram_kv` / `engram_gate`. #539 opens that
layout as the older one at the same bytes (each Engram layer's table is its byte range of the shared table), so the
lookup table over the SSD didn't need to change. The UD-IQ2_XXS also has IQ1_S gate/up experts on 10 layers, so the
fused expert GEMM got an IQ1_S piece, using ggml's CUDA dequantizer math. `legion gguf check` on all 6 files: the 1010
tensors the graph reads check out.

## Two Sparks

With #540, `--tp-rank` / `--tp-peers` work for deepseek41:

- Attention is split by heads. The q down-projection, the latent, the compressors, the indexer and the Engram are
  mirrored, so both ranks cache the same latents and pick the same positions.
- Routed experts are split whole, half per rank. The 2304 expert width doesn't split into whole 256-value blocks for the
  IQ2/IQ3/Q2_K down projections, so splitting by width wasn't an option.
- The shared expert is split by width where its blocks allow (Q8_0). On the Q5_K/Q6_K layers it's whole on alternating
  ranks. The first version kept it on rank 0, and rank 0 computed 55-59 ms a step while rank 1 did 49 and waited.
  Balanced, it's 51.4 / 52.1 ms.

Load takes about 3 minutes, 80.6 GB of weights per rank, every expert resident. Rank 1 doesn't need its own copy of the
Engram table: it asks rank 0 for the rows it misses.

```chart
title: DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS, two DGX Sparks, 1 user
note: tok/s, one round, the same requests on both engines: 3 greedy chats of 384 tokens, then one prompt each of 2K, 4K and 7K tokens. ctx 8192, 1 sequence. Legion with the balanced shared expert (#540 final).
series: llama.cpp b12062 RPC | Legion TP
max: row
chat 1 | decode | 14.6 | 17.7 (+21%)
chat 2 | decode | 16.8 | 17.7 (+5%)
chat 3 | decode | 16.8 | 17.6 (+5%)
2K | prefill | 395 | 542 (+37%)
4K | prefill | 566 | 614 (+8%)
7K | prefill | 675 | 608 (-10%)
hardware: 2x DGX Spark (GB10) 128GB, one QSFP link, RDMA
cli Legion: legion serve --model DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf --device cuda \
  --ctx-size 8192 --max-seqs 1 --tp-profile 1 --tp-rank 0 --tp-peers <rank0>:7619,<rank1>:7619
cli llama.cpp, rank 1: ggml-rpc-server -H <rank1> -p 50052
cli llama.cpp, rank 0: llama-server -m DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf --rpc <rank1>:50052 -ngl 99 \
  --lazy-mode on -fa on -c 8192 -np 1 --jinja
```

Rank 1 runs the same Legion command with `--tp-rank 1`. The greedy replies of all three chats start the same on both
engines (the first ~150 characters). llama.cpp still wins at 7K, where Legion's prefill stays flat around 550-600 tok/s;
that's next.

## Decode experts through the matvec

An nsys trace of rank 0 showed where a decode step went: the routed experts ran through the fused MoE GEMM tiles, ~16 ms
for about 1 GB of expert bytes, which is ~4 ms worth of bandwidth on a GB10. Our expert matvec streams each chosen
expert once, but it had no IQ1_S / IQ2_XS dot products. #542 adds them (ggml's `vec_dot_iq1_s_q8_1` and
`vec_dot_iq2_xs_q8_1`, MIT), lets the launch take IQ rows that are only 2-byte aligned (2304-value down rows are 594-882
bytes), and runs gate+up with DeepSeek's clamped SwiGLU in one launch. Under TP each rank skips the other rank's experts.

```chart
title: DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS, two DGX Sparks, --ds41-expert-mv
note: tok/s, same binary, the flag is the only difference. 1 user = 3 chats of 384 tokens (all three gave the same speed); 4 users = total; prefill one prompt per size. ctx 16384, 4 sequences.
series: default (fused GEMM) | --ds41-expert-mv
max: row
1 user | decode | 17.7 | 22.5 (+27%)
4 users | decode, total | 38.1 | 55.0 (+44%)
2K | prefill | 542 | 537
4K | prefill | 1067 | 1064
7K | prefill | 1255 | 1260
hardware: 2x DGX Spark (GB10) 128GB, one QSFP link, RDMA
cli Legion, default: legion serve --model DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf --device cuda \
  --ctx-size 16384 --max-seqs 4 --tp-rank 0 --tp-peers <rank0>:7619,<rank1>:7619
cli Legion, matvec: legion serve --model DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf --device cuda \
  --ctx-size 16384 --max-seqs 4 --tp-rank 0 --tp-peers <rank0>:7619,<rank1>:7619 \
  --ds41-expert-mv
```

Prefill doesn't move, since only steps of 8 tokens or fewer take the matvec. (These prefill numbers are higher than in
the first chart; that was an earlier build at ctx 8192 with 1 sequence, so compare within a chart.)

It's opt-in because it isn't bit-identical: the matvec quantizes activations to Q8_1 like ggml's mmvq, the fused op
uses F16 tiles. Against the default on 40 prompts and 100 tasks: first token top-1 100% (KL mean 0.00014), 2,117
shared-prefix positions top-1 100% (KL mean 0.00102, p95 0.00467), 27 of 40 continuations identical over 64 tokens, and
tasks 61% vs 61% with 98% of replies the same.

## DSpark

The 1214 checkpoint comes with a DSpark drafter, and unsloth ships it as `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`
(3 DeepSeek-V4.1 blocks, MXFP4 experts). Legion's drafter in #543 is a port of llama.cpp's `graph_dsv41`
(`src/models/dspark.cpp`, MIT): the target's captured stream means go through `fc` into one latent ring per block, the
block runs `[last token, masks]` through the 3 blocks, and the target's head plus the Markov chain make the drafts. The
expert matvec got an MXFP4 dot product for its experts (ggml's `vec_dot_mxfp4_q8_1`, MIT). It drafts on rank 0.

The first version guessed the first draft right only 16-36% of the time, against llama.cpp's 70% on the same prompts.
The raw stream means run 30-77 RMS a value with outlier dims, and our GEMM kernels round `x` to F16. Since `fc` is
followed by an RMS norm anyway, norming each take-in row first gives the same keys up to rounding, and the first draft
is right 75-80% of the time now.

Two defaults for this drafter: it only drafts while one sequence decodes (`--spec-max-batch` 2), because a verify step
for 2+ sequences is too wide for the matvec and 4 users fell from 55.6 to 23.9 tok/s with drafting. And #544 makes it
draft a fixed 3 at every step below that gate. Drafting by acceptance alone gave only 1-2 drafts at an acceptance of
0.70-0.75, so one user got just 23.9 / 27.3 / 21.3.

```chart
title: DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS + DSpark, two DGX Sparks
note: tok/s, same binary, one afternoon. 1 user = 3 greedy chats of 384 tokens and a 256-token det request; 4 users = total over 256-token det requests (no drafting at 4 users, by the gate); prefill one prompt per size. ctx 14336, 4 sequences, --ds41-expert-mv on both. Chat texts and the det text + logprob hashes are the same with and without drafting.
series: no drafting | --spec dspark
max: row
chat 1 | 1 user | 22.4 | 31.7 (+42%)
chat 2 | 1 user | 22.4 | 38.2 (+71%)
chat 3 | 1 user | 22.4 | 30.1 (+34%)
det | 1 user | 22.1 | 30.4 (+38%)
det | 4 users, total | 55.9 | 55.2
2K | prefill | 535 | 535
4K | prefill | 1059 | 1054
hardware: 2x DGX Spark (GB10) 128GB, one QSFP link, RDMA
cli Legion, no drafting: legion serve --model DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf --device cuda \
  --ctx-size 14336 --max-seqs 4 --ds41-expert-mv --tp-rank 0 --tp-peers <rank0>:7619,<rank1>:7619
cli Legion, DSpark: legion serve --model DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf --device cuda \
  --ctx-size 14336 --max-seqs 4 --ds41-expert-mv --tp-rank 0 --tp-peers <rank0>:7619,<rank1>:7619 \
  --spec dspark --spec-draft dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
```

llama.cpp master (80d05b1e) runs the same drafter too, so here's that against Legion: llama.cpp with `--spec-draft-n-max 3`, Legion with its default fixed 3.
These are two different sessions (llama.cpp at `-c 16384`, one sequence), and the llama.cpp run had no prefill leg, so
there's no prefill to show next to it.

```chart
title: DSpark on DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS, two DGX Sparks, 1 user
note: tok/s, 3 greedy chats of 384 tokens and one 256-token det request. Legion as in the chart above (ctx 14336, 4 sequences). llama.cpp's first draft was right 70% of the time (from /metrics), Legion's 75-80% (debug log, #543 runs).
series: llama.cpp master 80d05b1e RPC | Legion
max: row
chat 1 | decode | 18.5 | 31.7 (+71%)
chat 2 | decode | 21.6 | 38.2 (+77%)
chat 3 | decode | 21.5 | 30.1 (+40%)
det | decode | 20.8 | 30.4 (+46%)
hardware: 2x DGX Spark (GB10) 128GB, one QSFP link, RDMA
cli Legion: legion serve --model DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf --device cuda \
  --ctx-size 14336 --max-seqs 4 --ds41-expert-mv --tp-rank 0 --tp-peers <rank0>:7619,<rank1>:7619 \
  --spec dspark --spec-draft dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
cli llama.cpp, rank 1: ggml-rpc-server -H <rank1> -p 50052
cli llama.cpp, rank 0: llama-server -m DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf --rpc <rank1>:50052 -ngl 99 \
  --lazy-mode on -fa on -c 16384 -np 1 --jinja --metrics --spec-type draft-dspark \
  -md dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf -ngld 99 -devd CUDA0 --spec-draft-n-max 3
```

With `--deterministic` (which drafts a fixed 4 and ignores the gate) one user gets 29.5-30.1 tok/s with exactly the
no-drafting text and logprobs.

## Context that really fits

The GGUF says 1,048,576 tokens, and Legion caps that at 262,144. That doesn't fit on two GB10s, and the fit said there
was room for 206,336. There wasn't: at 204,800 each prompt step's buffer was 10,952 MiB, because the indexer's scores
and candidate mask are `[ctx, 4096]` F32, 3.2 GiB each. The fit had charged 1,736 MiB per buffer, only 2 of the 3 could
be reserved, and 437 s into a 204,287-token prompt the host ran out of memory.

The fix in #545 makes the candidate mask one entry per block of 8 positions (same mask, 8x smaller), computes the indexer scores in
query chunks of at most 256 MiB (each query's row only depends on that query, so the bits don't change), and has the fit
charge those parts for every kept prompt graph. On a GPU that shares host memory, a prompt buffer that can't be
reserved is now a load error instead of a warning.

| `--ctx-size 262144` | before | #545 |
|---|---|---|
| room reported | 206,336 | 179,904 rank 0 / 177,088 rank 1 |
| prompt buffer at the end of the context | 10,952 MiB at 204,800, 2 of 3 reserved | 2,068 MiB at 175,168, 3 of 3 reserved |
| long prompt | host out of memory at 437 s (204,287 tokens) | MemAvailable flat at 19 GiB for 6 min (174,655 tokens) |

The long run was at 175,168, the smaller rank's room before a review fix moved both numbers a little. It didn't finish:
after 6 minutes the second Spark hit my 85 C watchdog. But memory can't grow later in the prompt anymore, since all three
buffers are reserved at load at the size of the last step. At ctx 32768 nothing changes: prefill 2K / 4K 541 / 1,098
before and 544 / 1,093 after, decode 17.6 on both, and the same chat texts and greedy hashes after 1K, 2K and 24.6K
prompt tokens (the 24.6K one goes through the chunked scores).

Still open: an 8K prompt at ctx 175,168 runs at 570 tok/s against about 1,100 at ctx 32768, because the indexer work
grows with `--ctx-size`.

## Running it

Both ranks run the same command; rank 1 gets `--tp-rank 1`:

```sh
legion serve --model DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf --device cuda \
  --ctx-size 14336 --max-seqs 4 --ds41-expert-mv \
  --tp-rank 0 --tp-peers <rank0>:7619,<rank1>:7619 \
  --spec dspark --spec-draft dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
```

Credit where it's due: the GGUFs and the drafter GGUF are unsloth's, the Engram layout is llama.cpp's converter's, the
DSpark graph is a port of llama.cpp's, and the IQ1_S, IQ2_XS and MXFP4 dot products are ggml's.
