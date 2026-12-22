---
title: How smart are quantized versions of NemoChonk-Nano-95B-A7B, Qwen4-35B-A3B and Muse Glimmer 1.5?
time: 2026-12-22T12:00Z
description: Six quantized checkpoints served by Legion, each at its chat template's highest reasoning level, on 70 questions in 8 categories, 10 harder ones, 10 hardest ones and 6 writing prompts. NemoChonk-Nano at reasoning high gets every main and X answer right; Muse Glimmer 1.5 leads the hardest set; at max NemoChonk thinks so long it runs out of tokens.
prs: 571
tags: dgx-spark, ac922, rtx-4090, nemochonk, qwen4-35b-a3b, muse
draft: true
---
We took the quantized checkpoints we actually run on Legion and asked how much they get right at their highest
reasoning level: unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (at `max` and again at `high`), three Qwen4-35B-A3B
checkpoints (unsloth UD-Q4_K_XL, RadixArk NVFP4 and the AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M finetune) and
unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL. Each one answers 70 questions in eight categories, 10 harder ones (the X set)
and 10 hardest ones (the Y set), two samples per question, plus 6 writing prompts.

**The short version:** the main set barely separates them (96-100%). The harder sets do. NemoChonk-Nano at `high` gets
all 140 main answers and all 20 X answers right; Muse Glimmer 1.5 leads the Y set with 19/20. The Qwen4-35B-A3B
checkpoints drop to 12-14/20 on Y. NemoChonk at `max` is worse than at `high` on X (15 vs 20), because on three
questions it was still thinking when it hit the 32,768-token limit. More reasoning is not always better.

## Scores

| Model | Reasoning | Main set (140) | X set (20) | Y set (20) | Writing (1-5) |
|--|--|--:|--:|--:|--:|
| unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL | `high` | **100% (140)** | **20** | 18 | 3.92 |
| unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL | `max` | 99.3% (139) | 15 | 17/18 (partial) | **4.08** |
| unsloth Qwen4-35B-A3B UD-Q4_K_XL | `xhigh` | 99.3% (139) | 16 | 14 [9] | 4.00 |
| RadixArk Qwen4-35B-A3B NVFP4 | `xhigh` | 96.4% (135) [134] | 19 | 12 [9] | 3.67 |
| AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M | `xhigh` | 97.9% (137) | 14 [13] | 14 [9] | 4.00 |
| unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL | `xhigh` | 99.3% (139) [133] | **20** [19] | **19** [18] | 3.75 |

Numbers in brackets are as-run, before the session-cap reruns (see the notes below). The NemoChonk `max` Y row is
partial: Y10 did not run before the machine went back to other work, so it is 17 of 18 answered. A Muse Glimmer 1.5
NVFP4 row ([meta-models safetensors](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)) comes in an
update: Legion's loader for it is not on main yet.

## Main set by category

Correct answers out of 2 samples per question:

| Model | Math (24) | Logic (20) | Coding (20) | Knowledge (16) | Instructions (16) | Long context (12) | Hard math (20) | Hard coding (12) |
|--|--:|--:|--:|--:|--:|--:|--:|--:|
| unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL, `high` | 24 | 20 | 20 | 16 | 16 | 12 | 20 | 12 |
| unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL, `max` | 24 | 20 | 20 | 16 | 15 | 12 | 20 | 12 |
| unsloth Qwen4-35B-A3B UD-Q4_K_XL, `xhigh` | 24 | 20 | 20 | 16 | 16 | 12 | 20 | 11 |
| RadixArk Qwen4-35B-A3B NVFP4, `xhigh` | 24 | 19 | 20 | 16 | 15 | 12 | 20 | 9 |
| AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M, `xhigh` | 23 | 20 | 20 | 16 | 16 | 12 | 20 | 10 |
| unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL, `xhigh` | 24 | 20 | 20 | 16 | 16 | 12 | 20 | 11 |

Long context means prompts of about 28K tokens. Hard coding separates the main set most. Every miss was checked by
hand, and all are real errors:
- NemoChonk `max` reversed "Legion" as "noigel", losing the capital.
- RadixArk NVFP4 failed hidden tests on three hard-coding tasks, answered 15 where 13 is right on one logic puzzle,
  and used an "e" in a lipogram.
- The AtomicChat finetune wrote 6,720.25 for 6,620.25 in one math answer, crashed on one hard-coding task and failed
  4 of 6 tests on another.
- The AtomicChat finetune and unsloth UD-Q4_K_XL both crashed on the same hard-coding task with the same bug, a
  missing `nonlocal`.
- Muse's one miss is an answer our session cap cut twice (see the notes).

## The harder sets

**X set** (4 math, 3 code with hidden tests, 2 logic puzzles, 1 long-context task) came out easier than planned.
NemoChonk `high` and Muse get all 20, RadixArk NVFP4 19. NemoChonk `max` loses five answers to the token limit (one
math question and two code tasks), which `high` solves. A Markov-chain expectation question stays unsolved within
32K tokens for unsloth UD-Q4_K_XL and the AtomicChat finetune.

**Y set** was built to be harder: lattice paths, a die-roll expectation, counting points on a quadratic form, distinct
palindromic subsequences, edges on every shortest path, a regex engine without `re`, a 16-clue zebra puzzle, a 5 x 5
Futoshiki and a 25K-token ledger. Muse gets 19/20, NemoChonk `high` 18/20 and `max` 17 of the 18 it answered. The
Qwen4-35B-A3B checkpoints drop to 12-14: wrong zebra answers (RadixArk NVFP4 and unsloth UD-Q4_K_XL, both samples),
the ledger total (NVFP4 and the AtomicChat finetune), failed hidden tests on the code tasks, and a few runs out of
tokens.

| Thinking tokens, median | NemoChonk `high` | NemoChonk `max` | Qwen4 UD-Q4_K_XL | Qwen4 NVFP4 | Qwen4 AtomicChat Q5_K_M | Muse UD-Q4_K_XL |
|--|--:|--:|--:|--:|--:|--:|
| main set | 348 | 756 | 246 | 258 | 249 | 826 |
| X set | 3,743 | 10,071 | 1,807 | 3,559 | 2,603 | 5,080 |
| Y set | 6,474 | 17,283 | 11,412 | 7,614 | 7,958 | 7,946 |
| X + Y answers that hit 32,768 tokens | 0 | 5 | 4 | 2 | 5 | 0 |

At `max`, NemoChonk thinks almost three times longer than at `high` on X and runs out on X03, X06 and X07, which
`high` solves. Muse thinks longer than the Qwen4 checkpoints and never ran out.

## Writing

Six English prompts (fiction, description, a 3-turn chat and others), sample 1 of each, graded 1-5 blind: model
names hidden and letters shuffled per prompt. NemoChonk `max` 4.08, unsloth Qwen4 UD-Q4_K_XL and the AtomicChat
finetune 4.00, NemoChonk `high` 3.92, Muse 3.75, RadixArk NVFP4 3.67. The spread is small enough that the grader's
taste matters about as much as the model.

## How each model was served

Every request sends `max_tokens` 32,768, streams, and carries the model's highest reasoning level both as
`reasoning_effort` and in `chat_template_kwargs`, plus the vendor's thinking-mode sampling:

| Model | Weights | Request body |
|--|--|--|
| NemoChonk-Nano-95B-A7B Preview, `high` | [unsloth UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | `{"reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": "high"}, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005}` |
| NemoChonk-Nano-95B-A7B Preview, `max` | same | the same with `"max"` |
| Qwen4-35B-A3B, `xhigh` | [unsloth UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `{"reasoning_effort": "xhigh", "chat_template_kwargs": {"reasoning_effort": "xhigh"}, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}` |
| Qwen4-35B-A3B, `xhigh` | [RadixArk NVFP4 safetensors](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | same |
| Qwen4-35B-A3B-Uncensored-AD, `xhigh` | [AtomicChat Q5_K_M GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | same |
| Muse Glimmer 1.5 30B, `xhigh` | [unsloth UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `{"reasoning_effort": "xhigh", "chat_template_kwargs": {"reasoning_effort": "xhigh"}, "temperature": 1.0, "top_p": 0.95, "top_k": 64}` |

The levels are read from each model's own chat template, with the probe Legion now reports in `/v1/models` and
`/props` ([#571](https://github.com/eelgaev/Legion/pull/571)). Before the run, every model got a deliberately invalid
level and every template raised an error, so the level really reaches the template.

The serve commands, one per row, with the machine each ran on. All use the same Legion main build, no drafting. The
two NemoChonk rows share their server; they differ only in the reasoning level each request sends. Where a row
moved between machines (to finish in time), both commands are listed; sampling is per request, so the machine
changes only the speed.

**unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL, `high`**: AC922, 2x V100-SXM2-16GB, all answers.

```sh
CUDA_VISIBLE_DEVICES=0,1 numactl --cpunodebind=0 --membind=0 legion serve \
  --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --device cuda --gpus 2 --experts cache --max-seqs 16 --ctx-size 65536
```

**unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL, `max`**: the same AC922 server as `high` for most answers; one DGX Spark
(GB10, 128 GB) for the first 50 main-set answers and part of the Y set:

```sh
legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --device cuda --max-seqs 16 --ctx-size 65536 --prefix-cache-states 0
```

**unsloth Qwen4-35B-A3B UD-Q4_K_XL, `xhigh`**: one DGX Spark (GB10, 128 GB); the Y-set session-cap reruns on the AC922,
2x V100-SXM2-16GB:

```sh
# DGX Spark
legion serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --device cuda --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
# AC922, 2x V100 (Y reruns)
CUDA_VISIBLE_DEVICES=0,1 numactl --cpunodebind=0 --membind=0 legion serve \
  --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --device cuda --gpus 2 --experts cache --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

**RadixArk Qwen4-35B-A3B NVFP4, `xhigh`**: DGX Spark (GB10, 128 GB), all answers:

```sh
legion serve --model Qwen4-35B-A3B-NVFP4 \
  --device cuda --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

**AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M, `xhigh`**: DGX Spark (GB10, 128 GB); the Y-set session-cap reruns on
the AC922, 2x V100-SXM2-16GB:

```sh
# DGX Spark
legion serve --model Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf \
  --device cuda --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
# AC922, 2x V100 (Y reruns)
CUDA_VISIBLE_DEVICES=0,1 numactl --cpunodebind=0 --membind=0 legion serve \
  --model Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf \
  --device cuda --gpus 2 --experts cache --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

**unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL, `xhigh`**: main set on DGX Spark (GB10, 128 GB); X and Y sets and every
session-cap rerun on an RTX 4090 24GB, with the same command:

```sh
legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --device cuda --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

Up to 16 requests were in flight per server (12 when two servers shared a Spark, fewer for the long reruns).

## Notes on the run

- **Session-cap reruns.** Our GPU sessions on a Spark last at most 20 minutes. An answer still thinking when its
  session ended twice was cut by us, not by the model, so each one was rerun alone at low concurrency with the same
  body, and the rerun counts. The bracketed numbers in the score table are the as-run scores. One Muse hard-coding
  answer was still cut after 24K thinking tokens in the rerun window and stays a miss. Muse's 3-turn writing reply
  was empty as-run; after its rerun all six replies to that prompt were regraded blind together.
- **NemoChonk `max` runs out of tokens.** Its 5 X misses are all answers still thinking at 32,768 tokens; they are
  counted as wrong, the same as for every other model.
- **Partial Y row.** NemoChonk `max` answered Y01-Y09 (18 of 20); one of those is a session cap too.
- **A grader fix.** Answers written as `\frac{198}{4165}` were first marked wrong. The grader now normalizes LaTeX
  fractions, which gave RadixArk NVFP4 and the AtomicChat finetune one more hard-math answer each.
- **Two samples per question.** Gaps of 3-5 answers on the main set are within noise.
