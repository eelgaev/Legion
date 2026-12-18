---
title: Legion beats Basalt on Basalt's own Qwen4 pack
time: 2026-12-18T10:12Z
description: On one DGX Spark, Legion now prefills Basalt's Qwen4-35B-A3B pack faster than Basalt 0.7.3 at 8K, 32K and 123K tokens.
prs: 475, 476, 477, 489, 486, 492, 485, 488
tags: dgx-spark, sm120, qwen4-35b-a3b
---
Legion can load Basalt's single-file pack of Qwen4-35B-A3B as stored ([#475](https://github.com/eelgaev/Legion/pull/475), [#476](https://github.com/eelgaev/Legion/pull/476), [#477](https://github.com/eelgaev/Legion/pull/477)). It was faster than Basalt at decode but slower on long prompts. Now, with a new opt-in flag for the sparse-attention indexer and an existing router flag, Legion prefills that pack faster than Basalt 0.7.3 at 8K, 32K and 123K tokens, in every same-session run on one DGX Spark.

## Where the time went

Qwen4's sparse attention uses an indexer. For every prompt token, it scores pools of earlier keys and keeps the best ones. At 123K tokens, this scoring took 1.24 s of an 18.4 s prompt. Legion used plain FP32 multiply-adds, bit for bit what ggml does. The GB10 was already near its FP32 peak. I needed to use the tensor cores.

Basalt computes these block scores in BF16. [#489](https://github.com/eelgaev/Legion/pull/489) adds `--qsa-scores-f16` to do the same. Each query row is scaled by a power of two and rounded to F16 once. Then it is multiplied by the cache's F16 keys on mma.m16n8k16 with F32 sums. The pass that collects top-k candidates now runs in the same kernel. At 32K, the scores kernel dropped from 95 ms to 58 ms. A 123K prompt now finishes 0.6-0.8 s faster.

Before that, [#486](https://github.com/eelgaev/Legion/pull/486) started gathering n-gram rows for the next prompt step while the current step runs. This gives the same output and 1-2% more prefill speed. F16 scores alone won 8K and 123K, but 32K was close. Then [#492](https://github.com/eelgaev/Legion/pull/492) made the MoE router faster without changing a bit: on the GB10 it replays cuBLAS's own TF32 summation order in one launch per step. That pushed 32K over the line too.

```chart
title: Qwen4-35B-A3B, Basalt's pack, one DGX Spark
note: prefill tok/s, one request each, same session; Basalt 0.7.3 vs Legion with the run doc's command (#492 code).
series: Basalt 0.7.3 | Legion
8K | 8,253 tokens | 7,071 | 7,284 (+3.0%)
32K | 32,730 tokens | 7,228 | 7,273 (+0.6%)
123K | 122,217 tokens | 6,719 | 6,934 (+3.2%)
hardware: DGX Spark (GB10) 128GB
cli Legion: legion serve --model Qwen4-35B-A3B-NVFP4.basalt \
  --chat-template-file RadixArk/Qwen4-35B-A3B-NVFP4/tokenizer-compat/chat_template.jinja \
  --device cuda --port 8574 --host 127.0.0.1 --max-seqs 16 --ctx-size 131072 \
  --prefix-cache-states 0 --nvfp4-a4 experts --nvfp4-expert-rows-bf16 \
  --nvfp4-a4-expert-stationary --nvfp4-a4-gateup-stationary --hc-bf16 \
  --qsa-attn-half union --prompt-fold-min 1 --ngram-ram all --qsa-scores-f16
cli Basalt: basalt serve Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-context 131072 \
  --ple-io ram --vision dynamic --max-running 16 --port 8574 --host 127.0.0.1 \
  --health-loading 503 --request-lines --spec 0
```

I ran three separate sessions. Legion was faster at every length in all three: 8K by 2.4-5.0%, 32K by 0.6-2.0%, and 123K by 2.8-3.6%. 32K is the thin one. With the same command, decode is 60.6-60.7 tok/s for one user (Basalt 56.7) and 142-143 tok/s across 4 users (Basalt 103-104).

## Decode and many users

Decode was already faster in Legion. In a separate head-to-head on the other Spark (both engines in the same sessions), without a drafter, Legion did 61 tok/s for one user against Basalt's 57, 145 vs 104 for 4 users, and 301 vs 209 for 16 users. With the best drafter for each engine, Legion is still ahead at 4 and 16 users (180 vs 170, 351 vs 339).

```chart
title: Decode without a drafter, Basalt's pack, one DGX Spark
note: decode tok/s, same sessions, mean of two servers per engine, Legion main 1bc3c3ab; 1 user = mean of 9 tasks (256 tokens each), 4 and 16 users = total.
series: Basalt 0.7.3 | Legion
1 user | 9 tasks | 56.9 | 60.9 (+7%)
4 users | total | 104.1 | 145.0 (+39%)
16 users | total | 209.3 | 301.3 (+44%)
hardware: DGX Spark (GB10) 128GB
cli Legion: legion serve --model Qwen4-35B-A3B-NVFP4.basalt \
  --chat-template-file RadixArk/Qwen4-35B-A3B-NVFP4/tokenizer-compat/chat_template.jinja \
  --device cuda --port 8571 --host 127.0.0.1 --max-seqs 16 --ctx-size 131072 \
  --prefix-cache-states 0
cli Basalt: basalt serve Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-context 131072 \
  --ple-io ram --vision dynamic --max-running 16 --port 8571 --host 127.0.0.1 \
  --health-loading 503 --request-lines --spec 0
```

Basalt still leads for one user with a drafter by 1-25% depending on the task. Its drafts are deeper and its verify step is cheaper. [#485](https://github.com/eelgaev/Legion/pull/485) and [#488](https://github.com/eelgaev/Legion/pull/488) port Basalt's draft vocabulary and draft window. This moved the counting task from 176 to 250 tok/s (Basalt 280). The verify step is next.

## How to turn it on

The pack's run doc (docs/run/spark/qwen4-35b-a3b-nvfp4-1x.md, "Prefill against Basalt") has the full command. It is the pack command plus the NVFP4 prefill flags and `--qsa-attn-half union --prompt-fold-min 1 --ngram-ram all --qsa-scores-f16`.

## What it costs

These flags change the output, so they are opt-in. Compared to the default command, the first token after a prompt matches 85.0% of the time (mean KL 0.16 nats). Decode positions on a shared prefix match 100% (KL 0.022). A 100-question task set scores 92% vs 91%. The three chat replies are byte-identical to the default command's. `--ngram-ram all` keeps the n-gram table in RAM, using 10.7 GiB that the KV pool on a GB10 does not get. Basalt also runs its n-gram table from RAM (`--ple-io ram`).

The F16 scores idea comes from Basalt's indexer (jesdga95/basalt, MIT, by Jesus Gulfo). The union attention behind `--qsa-attn-half union` also comes from Basalt.
