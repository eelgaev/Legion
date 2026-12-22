---
title: Smartness, December 2026: unsloth NemoChonk-Nano UD-Q4_K_XL, Qwen4-35B-A3B (unsloth UD-Q4_K_XL, RadixArk NVFP4, AtomicChat Q5_K_M) and unsloth Muse Glimmer 1.5 UD-Q4_K_XL at their highest reasoning
time: 2026-12-22T12:00Z
description: December 2026 smartness test on Legion. Six configurations of four local models, 70 questions in 8 categories plus 10 harder ones, two samples each. NemoChonk-Nano at reasoning high is the only one with every answer right; at max it thinks so long it runs out of tokens on the hardest questions.
prs: 571
tags: dgx-spark, nemochonk, qwen4-35b-a3b, muse
draft: true
---
DRAFT. A third, olympiad-level set (Y01-Y10) is still being answered and goes in before publishing; Muse Glimmer 1.5
NVFP4 joins when Legion loads Meta's safetensors.

This is our December 2026 smartness check: the models we run on Legion, each at the highest reasoning level its own
chat template accepts, plus NemoChonk-Nano once more at `high`. Every model answers the same 70 questions in eight
categories and 10 harder ones, two samples per question. Grading is automatic: final-answer matching for math, logic
and knowledge, hidden unit tests for code, format checkers for instruction following. Writing is graded blind by
hand. Hebrew and Gemma 4 sit this round out.

**The short version:** on the main set everyone is at 96-100%, so it barely separates them. The harder set does:
NemoChonk-Nano at `high` and Muse Glimmer 1.5 get all 20, Qwen4-35B-A3B NVFP4 19. NemoChonk at `max` gets only 15,
because on three questions it was still thinking when it hit the 32,768-token limit. More reasoning is not always
better.

## The models

| Model | Weights | Reasoning level sent | Sampling (vendor's thinking-mode recommendation) |
|--|--|--|--|
| NemoChonk-Nano-95B-A7B Preview (Mistral 5 Nano) | [unsloth UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | `max` and `high` (two rows) | temp 1.0, top_p 1.0, min_p 0.005 |
| Qwen4-35B-A3B | [unsloth UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `xhigh` | temp 1.0, top_p 0.95, top_k 20 |
| Qwen4-35B-A3B | [RadixArk NVFP4 safetensors](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `xhigh` | same |
| Qwen4-35B-A3B-Uncensored-AD (AtomicChat finetune) | [AtomicChat Q5_K_M GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | `xhigh` | same |
| Muse Glimmer 1.5 30B | [unsloth UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `xhigh` | temp 1.0, top_p 0.95, top_k 64 |

The level is read from each model's chat template with the same probe llama.cpp uses, which Legion now reports in
`/v1/models` and `/props` ([#571](https://github.com/eelgaev/Legion/pull/571)). Before the run, every model got a
deliberately invalid level and every template raised an error, so the level really reached the template.
Every request allowed 32,768 tokens. An answer cut by our own GPU session limit (not by the model) was rerun with
the same settings until it finished; the as-run scores are in the table at the end.

## Overall

```chart
title: Smartness, December 2026: main set
note: Correct answers out of 140 (70 questions x 2 samples), highest reasoning level per model.
max: 100
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL | reasoning high | 100% (140/140)
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL | reasoning max | 99.3% (139/140)
unsloth Qwen4-35B-A3B UD-Q4_K_XL | reasoning xhigh | 99.3% (139/140)
unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL | reasoning xhigh | 99.3% (139/140)
AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M | reasoning xhigh | 97.9% (137/140)
RadixArk Qwen4-35B-A3B NVFP4 | reasoning xhigh | 96.4% (135/140)
hardware: DGX Spark (GB10) 128GB; NemoChonk on 2x V100 16GB and one DGX Spark; Muse's long answers on an RTX 4090 24GB (same Legion build and request body everywhere)
cli Legion, NemoChonk: legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 65536 --prefix-cache-states 0
cli Legion, Qwen4-35B-A3B: legion serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Muse Glimmer 1.5: legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

```chart
title: Smartness, December 2026: the harder set
note: Correct answers out of 20 (10 harder questions x 2 samples): 4 math, 3 code with hidden tests, 2 logic puzzles, 1 long-context task.
max: 100
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL | reasoning high | 100% (20/20)
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL | reasoning max | 75% (15/20)
unsloth Qwen4-35B-A3B UD-Q4_K_XL | reasoning xhigh | 80% (16/20)
unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL | reasoning xhigh | 100% (20/20)
AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M | reasoning xhigh | 70% (14/20)
RadixArk Qwen4-35B-A3B NVFP4 | reasoning xhigh | 95% (19/20)
hardware: DGX Spark (GB10) 128GB; NemoChonk on 2x V100 16GB and one DGX Spark; Muse's long answers on an RTX 4090 24GB (same Legion build and request body everywhere)
cli Legion, NemoChonk: legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 65536 --prefix-cache-states 0
cli Legion, Qwen4-35B-A3B: legion serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Muse Glimmer 1.5: legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

## By category

All six are perfect on coding, knowledge, long context and hard math. The differences:
- **Hard coding** separates them most: both NemoChonk rows 12/12, Qwen4 UD-Q4_K_XL and Muse 11, the AtomicChat
  finetune 10, Qwen4 NVFP4 9. Two Qwen4 checkpoints wrote the same bug in one task (a missing `nonlocal`).
- **Instruction following:** NemoChonk at `max` reversed "Legion" as "noigel", losing the capital; NVFP4 slipped
  once on a lipogram.
- **Logic** cost NVFP4 one answer, and **math** cost the AtomicChat finetune one.


```chart
title: Math, December 2026
note: Percent correct, 12 questions x 2 samples.
max: 100
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (high) |  | 100% (24/24)
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (max) |  | 100% (24/24)
unsloth Qwen4-35B-A3B UD-Q4_K_XL |  | 100% (24/24)
unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL |  | 100% (24/24)
AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M |  | 95.8% (23/24)
RadixArk Qwen4-35B-A3B NVFP4 |  | 100% (24/24)
hardware: DGX Spark (GB10) 128GB; NemoChonk on 2x V100 16GB and one DGX Spark; Muse's long answers on an RTX 4090 24GB (same Legion build and request body everywhere)
cli Legion, NemoChonk: legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 65536 --prefix-cache-states 0
cli Legion, Qwen4-35B-A3B: legion serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Muse Glimmer 1.5: legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

```chart
title: Hard math, December 2026
note: Percent correct, 10 questions x 2 samples.
max: 100
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (high) |  | 100% (20/20)
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (max) |  | 100% (20/20)
unsloth Qwen4-35B-A3B UD-Q4_K_XL |  | 100% (20/20)
unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL |  | 100% (20/20)
AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M |  | 100% (20/20)
RadixArk Qwen4-35B-A3B NVFP4 |  | 100% (20/20)
hardware: DGX Spark (GB10) 128GB; NemoChonk on 2x V100 16GB and one DGX Spark; Muse's long answers on an RTX 4090 24GB (same Legion build and request body everywhere)
cli Legion, NemoChonk: legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 65536 --prefix-cache-states 0
cli Legion, Qwen4-35B-A3B: legion serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Muse Glimmer 1.5: legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

```chart
title: Logic, December 2026
note: Percent correct, 10 questions x 2 samples.
max: 100
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (high) |  | 100% (20/20)
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (max) |  | 100% (20/20)
unsloth Qwen4-35B-A3B UD-Q4_K_XL |  | 100% (20/20)
unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL |  | 100% (20/20)
AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M |  | 100% (20/20)
RadixArk Qwen4-35B-A3B NVFP4 |  | 95% (19/20)
hardware: DGX Spark (GB10) 128GB; NemoChonk on 2x V100 16GB and one DGX Spark; Muse's long answers on an RTX 4090 24GB (same Legion build and request body everywhere)
cli Legion, NemoChonk: legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 65536 --prefix-cache-states 0
cli Legion, Qwen4-35B-A3B: legion serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Muse Glimmer 1.5: legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

```chart
title: Coding, December 2026
note: Percent correct, 10 questions, hidden unit tests x 2 samples.
max: 100
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (high) |  | 100% (20/20)
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (max) |  | 100% (20/20)
unsloth Qwen4-35B-A3B UD-Q4_K_XL |  | 100% (20/20)
unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL |  | 100% (20/20)
AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M |  | 100% (20/20)
RadixArk Qwen4-35B-A3B NVFP4 |  | 100% (20/20)
hardware: DGX Spark (GB10) 128GB; NemoChonk on 2x V100 16GB and one DGX Spark; Muse's long answers on an RTX 4090 24GB (same Legion build and request body everywhere)
cli Legion, NemoChonk: legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 65536 --prefix-cache-states 0
cli Legion, Qwen4-35B-A3B: legion serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Muse Glimmer 1.5: legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

```chart
title: Hard coding, December 2026
note: Percent correct, 6 questions, hidden unit tests x 2 samples.
max: 100
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (high) |  | 100% (12/12)
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (max) |  | 100% (12/12)
unsloth Qwen4-35B-A3B UD-Q4_K_XL |  | 91.7% (11/12)
unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL |  | 91.7% (11/12)
AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M |  | 83.3% (10/12)
RadixArk Qwen4-35B-A3B NVFP4 |  | 75% (9/12)
hardware: DGX Spark (GB10) 128GB; NemoChonk on 2x V100 16GB and one DGX Spark; Muse's long answers on an RTX 4090 24GB (same Legion build and request body everywhere)
cli Legion, NemoChonk: legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 65536 --prefix-cache-states 0
cli Legion, Qwen4-35B-A3B: legion serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Muse Glimmer 1.5: legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

```chart
title: Knowledge, December 2026
note: Percent correct, 8 questions x 2 samples.
max: 100
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (high) |  | 100% (16/16)
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (max) |  | 100% (16/16)
unsloth Qwen4-35B-A3B UD-Q4_K_XL |  | 100% (16/16)
unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL |  | 100% (16/16)
AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M |  | 100% (16/16)
RadixArk Qwen4-35B-A3B NVFP4 |  | 100% (16/16)
hardware: DGX Spark (GB10) 128GB; NemoChonk on 2x V100 16GB and one DGX Spark; Muse's long answers on an RTX 4090 24GB (same Legion build and request body everywhere)
cli Legion, NemoChonk: legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 65536 --prefix-cache-states 0
cli Legion, Qwen4-35B-A3B: legion serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Muse Glimmer 1.5: legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

```chart
title: Instruction following, December 2026
note: Percent correct, 8 questions, format checkers x 2 samples.
max: 100
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (high) |  | 100% (16/16)
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (max) |  | 93.8% (15/16)
unsloth Qwen4-35B-A3B UD-Q4_K_XL |  | 100% (16/16)
unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL |  | 100% (16/16)
AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M |  | 100% (16/16)
RadixArk Qwen4-35B-A3B NVFP4 |  | 93.8% (15/16)
hardware: DGX Spark (GB10) 128GB; NemoChonk on 2x V100 16GB and one DGX Spark; Muse's long answers on an RTX 4090 24GB (same Legion build and request body everywhere)
cli Legion, NemoChonk: legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 65536 --prefix-cache-states 0
cli Legion, Qwen4-35B-A3B: legion serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Muse Glimmer 1.5: legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

```chart
title: Long context, December 2026
note: Percent correct, 6 questions, ~28K-token prompts x 2 samples.
max: 100
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (high) |  | 100% (12/12)
unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (max) |  | 100% (12/12)
unsloth Qwen4-35B-A3B UD-Q4_K_XL |  | 100% (12/12)
unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL |  | 100% (12/12)
AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M |  | 100% (12/12)
RadixArk Qwen4-35B-A3B NVFP4 |  | 100% (12/12)
hardware: DGX Spark (GB10) 128GB; NemoChonk on 2x V100 16GB and one DGX Spark; Muse's long answers on an RTX 4090 24GB (same Legion build and request body everywhere)
cli Legion, NemoChonk: legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 65536 --prefix-cache-states 0
cli Legion, Qwen4-35B-A3B: legion serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Muse Glimmer 1.5: legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```


## How long they think

| | unsloth NemoChonk high | unsloth NemoChonk max | unsloth Qwen4 UD-Q4_K_XL | unsloth Muse UD-Q4_K_XL | AtomicChat Qwen4-AD Q5_K_M | RadixArk Qwen4 NVFP4 |
|--|--:|--:|--:|--:|--:|--:|
| harder set: thinking tokens, median | 3,743 | 10,071 | 1,807 | 5,080 | 2,603 | 3,559 |
| harder set: answers that hit 32,768 tokens | 0 | 5 | 2 | 0 | 2 | 1 |

At `max`, NemoChonk thinks almost three times longer than at `high` on the harder questions, and on X03, X06 and X07
it was still thinking when the budget ran out. At `high` it solved all three. Muse thinks longer than the Qwen4
models and never ran out.

## Writing

Graded blind, 1-5: NemoChonk `max` 4.08, Qwen4 UD-Q4_K_XL and the AtomicChat finetune 4.00, NemoChonk `high` 3.92,
Muse 3.75, Qwen4 NVFP4 3.67. Close enough that one grader's taste matters as much as the model.

## As-run scores

Main set before reruns of answers our session limit cut: Muse 133, Qwen4 NVFP4 134 (139 and 135 after); every
other row unchanged.

TODO before publishing: Y set (olympiad level) table and chart; Muse NVFP4 row if its loader lands; Gemma rewrite.
