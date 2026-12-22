---
title: "Gemma 4 31B QAT UD-Q4_K_XL on 2x V100: tensor parallelism now 19% faster for one user, by default"
time: 2026-12-22T13:00Z
description: With --tp, Legion now keeps its step graphs ready instead of rebuilding them every token. On two 16 GB V100s Gemma 4 31B with MTP drafting runs chats 19% faster, by default. Same output with --deterministic; prefill unchanged. Legion now leads llama.cpp at 1, 4 and 16 users.
prs: 572, 573
tags: ac922, v100, sm70, gemma4
draft: true
---
DRAFT. Publish after the default-on PR merges (add its number to `prs:`).

Gemma 4 31B QAT on two V100s was our one model where a single user was still slower than llama.cpp on some chats.
That turned out to be host bookkeeping, not the GPUs. With tensor parallelism (`--tp`), every step graph is spread
over both GPUs through ggml's meta device, and each graph needs thousands of small per-GPU tensor records built on
the CPU before it runs. Gemma's verify step and its MTP draft passes share the cache and the weights, so Legion used
to rebuild those records before every run, with both GPUs idle. `--meta-co-init`, until now opt-in, tracks when
ggml really drops them and rebuilds the step's graphs together, so they then alternate with no rebuild at all.
**It is now the default for every `--tp` run**; `--no-meta-co-init` turns it off.

Before, every switch to a 4-token verify step cost about 44 ms, so the MTP drafter never went past depth 2. Now a
4-token step takes 22.1 ms against 20.6 ms for 3 tokens, and drafting runs one deeper.

It stayed opt-in because it aborted at 16 users (`ggml_new_object: not enough space`): the host tier's meta buffers
ran out of room for tensor views when up to 32 graphs were set up at once.
[#572](https://github.com/eelgaev/Legion/pull/572) gives those buffers 8x the room; it is metadata only.
[#573](https://github.com/eelgaev/Legion/pull/573) also stops probing a shallower draft depth over and over once it
has measured far slower, worth another 2-3% for one user.

## Before and after

```chart
title: Gemma 4 31B QAT UD-Q4_K_XL, 2x V100 16GB: graphs rebuilt every step vs kept ready
note: Decode and prefill tok/s, mean of two runs each, fresh server per run, alternating builds (bin/bench). Chats: median of 3 chats x 384 tokens.
series: before (--no-meta-co-init) | now (default)
chats, 1 user | decode | 101.3 | 120.5 (+19%)
1 user | decode | 84.4 | 93.5 (+11%)
4 users | decode, total | 141.0 | 142.1 (+1%)
16 users | decode, total | 151.1 | 155.1 (+3%)
8K prompt | prefill | 1,049 | 1,043 (-1%)
32K prompt | prefill | 830 | 829
hardware: IBM AC922, 2x V100 16GB (SXM2, NVLink 2.0), POWER9
cli Legion, before: legion serve --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf \
  --device cuda --tp 2 --max-seqs 16 --ctx-size 262144 --prefix-cache-states 0 \
  --spec mtp --spec-draft mtp-gemma-4-31B-it.gguf --spec-k 3 \
  --spec-gate-cost-model off --spec-max-rows 63 --no-meta-co-init
cli Legion, now: legion serve --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf \
  --device cuda --tp 2 --max-seqs 16 --ctx-size 262144 --prefix-cache-states 0 \
  --spec mtp --spec-draft mtp-gemma-4-31B-it.gguf --spec-k 3 \
  --spec-gate-cost-model off --spec-max-rows 63
```

A full 260K-token prompt did not reach its first token within one 20-minute session on either build. Both had read
the same 212,100 tokens when the session ended, so it does not slow long prefill either.

With `--deterministic` the output is the same either way: the same graphs run with the same tensors and memory.
Without `--deterministic`, the draft depth adapts to timing, so greedy text moves somewhat, as it does on any change
that alters step times.

## Against llama.cpp

```chart
title: Gemma 4 31B QAT UD-Q4_K_XL, 2x V100 16GB: llama.cpp vs Legion
note: Both with MTP drafting. 1 user: sum of tok/s over 8 deterministic chats, one at a time, 256 tokens. 4 and 16 users: decode per round, middle of the measured range. Prefill: 8K prompt, middle of the range.
series: llama.cpp b12062 | Legion
1 user, 8 chats | decode, sum | 748 | 953 (+27%)
story chat | decode | 76.0 | 95.4 (+26%)
code chat | decode | 103.2 | 140.3 (+36%)
4 users | decode, per round | 131.5 | 184.0 (+40%)
16 users | decode, per round | 194.5 | 256.5 (+32%)
8K prompt | prefill | 731 | 1,084 (+48%)
hardware: IBM AC922, 2x V100 16GB (SXM2, NVLink 2.0), POWER9
cli llama.cpp: GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_P2P=1 GGML_CUDA_REGISTER_HOST=1 GGML_OP_OFFLOAD_MIN_BATCH=1 GGML_CUDA_GRAPH_OPT=1 \
  llama-server -m gemma-4-31B-it-qat-UD-Q4_K_XL.gguf --jinja \
  -ngl 99 --keep -1 -fa on -np 16 -kvu --no-cache-prompt -c 262144 --numa numactl --poll 0 \
  -t 8 -tb 40 -Cr 80-159 --cpu-strict 1 --prio 2 --load-mode none \
  -ctk f16 -ctv q8_0 -sm tensor -fit off -ub 2048 -b 2048 \
  -md mtp-gemma-4-31B-it.gguf --spec-type draft-mtp --spec-draft-n-max 3
cli Legion: legion serve --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf \
  --device cuda --tp 2 --max-seqs 16 --ctx-size 262144 --prefix-cache-states 0 \
  --spec mtp --spec-draft mtp-gemma-4-31B-it.gguf --spec-k 3 \
  --spec-gate-cost-model off --spec-max-rows 63
```

The llama.cpp chats ran with its `--jinja` default, which turns thinking on for the chat prompts, while Legion's
default leaves it off, so those two chat cells compare different texts. The story and code chats, and the 4- and
16-user rounds, use the same setting on both.

## What did not help

The first guess was acceptance. On the story chat Legion accepted 2.2-2.3 tokens per step against llama.cpp's 2.36.
`--spec-p-min 0` changed nothing, though: the confidence floor is about 0.1 and nearly every draft is made. Step
time was the real cost, and keeping the graphs ready fixes it.
