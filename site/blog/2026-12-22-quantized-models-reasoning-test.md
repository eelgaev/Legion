---
title: How smart are quantized versions of NemoChonk-Nano-95B-A7B, Qwen4-35B-A3B and Muse Glimmer 1.5?
time: 2026-12-22T15:29Z
description: Seven quantized checkpoints served by Legion, each at its chat template's highest reasoning level, on 70 questions in 8 categories, 10 harder ones, 10 hardest ones and 6 writing prompts. NemoChonk-Nano at reasoning high gets every main and X answer right; Muse Glimmer 1.5 leads the hardest set; at max NemoChonk thinks so long it runs out of tokens.
prs: 571
tags: dgx-spark, ac922, rtx-4090, nemochonk, qwen4-35b-a3b, muse
---
We took the quantized checkpoints we actually run on Legion and asked how much they get right at their highest
reasoning level: unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (at `max` and again at `high`), three Qwen4-35B-A3B
checkpoints (unsloth UD-Q4_K_XL, RadixArk NVFP4 and the AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M finetune) and
Muse Glimmer 1.5 30B (unsloth UD-Q4_K_XL and meta-models NVFP4). Each one answers 70 questions in eight categories, 10 harder ones (the X set)
and 10 hardest ones (the Y set), two samples per question, plus 6 writing prompts.

```chart
kind: lines
title: Qwen4 checkpoints drop off on the harder sets; NemoChonk high and Muse hold
note: Share of correct answers per set: main set out of 140, X and Y out of 20 (two samples per question). Hover a point for the counts.
note: Short names: NemoChonk = unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL at `high` or `max`; Qwen4 = Qwen4-35B-A3B at `xhigh` (unsloth UD-Q4_K_XL, RadixArk NVFP4, AtomicChat Uncensored-AD Q5_K_M); Muse Glimmer 1.5 = unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL at `xhigh`, and NVFP4 = the meta-models NVFP4 checkpoint of the same model.
note: Muse Glimmer 1.5 NVFP4: all 9 of its misses (1 main, 3 X, 5 Y) are answers our 20-minute session cap cut, not wrong answers; they were not rerun. Without them it is 139/139, 17/17 and 15/15: every answer it finished is right, in line with the GGUF.
ghost: as-run, before the session-cap reruns
partial: not every answer finished (NemoChonk max: Y10 not run; Muse Glimmer 1.5 NVFP4: 3 X and 5 Y answers cut by our session cap, counted as wrong)
unit: %
x: Main set | X set | Y set
y: 40 | 100
y-label: correct answers
series: nch | NemoChonk high | unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (high)
series: ncm | NemoChonk max | unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (max)
series: qud | Qwen4 UD-Q4_K_XL | unsloth Qwen4-35B-A3B UD-Q4_K_XL (xhigh)
series: qnv | Qwen4 NVFP4 | RadixArk Qwen4-35B-A3B NVFP4 (xhigh)
series: qac | Qwen4 AtomicChat | AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M (xhigh)
series: muse | Muse Glimmer 1.5 | unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL (xhigh) | 7
series: mnv | Muse Glimmer 1.5 NVFP4 | meta-models Muse Glimmer 1.5 30B NVFP4 (xhigh) | 6
nch | 100; 140/140 | 100; 20/20 | 90; 18/20
ncm | 99.3; 139/140 | 75; 15/20 | 94; 17/18; partial
qud | 99.3; 139/140 | 80; 16/20 | 70; 14/20; was 45 9/20
qnv | 96.4; 135/140; was 95.7 134/140 | 95; 19/20 | 60; 12/20; was 45 9/20
qac | 97.9; 137/140 | 70; 14/20; was 65 13/20 | 70; 14/20; was 45 9/20
muse | 99.3; 139/140; was 95.0 133/140 | 100; 20/20; was 95 19/20 | 95; 19/20; was 90 18/20
mnv | 99.3; 139/140, 1 cut by the session cap | 85; 17/20, 3 cut by the session cap; partial | 75; 15/20, 5 cut by the session cap; partial
hardware: the scores do not depend on the machine (sampling is set per request). Rows ran on DGX Spark (GB10, 128 GB), IBM AC922 (2x V100-SXM2-16GB) and RTX 4090 24GB; the machine of each row is in the serve commands.
cli-fold: #serve Serve commands, one per row
cli Legion, NemoChonk high (AC922, 2x V100-SXM2-16GB, all answers): CUDA_VISIBLE_DEVICES=0,1 numactl --cpunodebind=0 --membind=0 legion serve \
  --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --device cuda --gpus 2 --experts cache --max-seqs 16 --ctx-size 65536
cli Legion, NemoChonk max (the same AC922 server as high for most answers; DGX Spark for the first 50 main-set answers and part of Y): legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --device cuda --max-seqs 16 --ctx-size 65536 --prefix-cache-states 0
cli Legion, Qwen4 UD-Q4_K_XL (DGX Spark): legion serve --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --device cuda --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Qwen4 UD-Q4_K_XL (AC922, 2x V100-SXM2-16GB, the Y-set session-cap reruns): CUDA_VISIBLE_DEVICES=0,1 numactl --cpunodebind=0 --membind=0 legion serve \
  --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --device cuda --gpus 2 --experts cache --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Qwen4 NVFP4 (DGX Spark, all answers): legion serve --model Qwen4-35B-A3B-NVFP4 \
  --device cuda --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Qwen4 AtomicChat (DGX Spark): legion serve --model Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf \
  --device cuda --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Qwen4 AtomicChat (AC922, 2x V100-SXM2-16GB, the Y-set session-cap reruns): CUDA_VISIBLE_DEVICES=0,1 numactl --cpunodebind=0 --membind=0 legion serve \
  --model Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf \
  --device cuda --gpus 2 --experts cache --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Muse UD-Q4_K_XL (main set on DGX Spark; X, Y and every session-cap rerun on RTX 4090 24GB, same command): legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --device cuda --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
cli Legion, Muse Glimmer 1.5 NVFP4 (DGX Spark; the PR #574 branch build 8b8dd9f9, as the loader is not on main yet): legion serve --model Muse-Glimmer-1.5-30B-NVFP4 \
  --device cuda --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0
```

**The short version:** the main set barely separates them (96-100%). The harder sets do. NemoChonk-Nano at `high` gets
all 140 main answers and all 20 X answers right; Muse Glimmer 1.5 leads the Y set with 19/20. The Qwen4-35B-A3B
checkpoints drop to 12-14/20 on Y. NemoChonk at `max` is worse than at `high` on X (15 vs 20), because on three
questions it was still thinking when it hit the 32,768-token limit. More reasoning is not always better. Muse Glimmer 1.5
NVFP4 scores 17/20 on X and 15/20 on Y, but all its misses are answers our session cap cut: every answer it finished
is right.

## Scores per set

```chart
kind: ranked
title: Per set, the main set is a near tie; X and Y spread the field, and writing stays within half a point
note: Each panel sorted by score. X and Y are out of 20; writing is the mean blind grade (1-5) over 6 prompts.
note: Muse Glimmer 1.5 NVFP4's writing was graded later in its own blind set, with the GGUF's six replies mixed in as anchors: they scored 3.92 there against 3.75 in the main grading, so its 4.08 reads about 0.2 high next to the others.
ghost: as-run, before the session-cap reruns (writing: the first blind grading, before Muse's empty reply was rerun)
partial: not every answer finished (NemoChonk max: Y10 not run; Muse Glimmer 1.5 NVFP4: 3 X and 5 Y answers cut by our session cap, counted as wrong)
unit: %
series: nch | NemoChonk high | unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (high)
series: ncm | NemoChonk max | unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (max)
series: qud | Qwen4 UD-Q4_K_XL | unsloth Qwen4-35B-A3B UD-Q4_K_XL (xhigh)
series: qnv | Qwen4 NVFP4 | RadixArk Qwen4-35B-A3B NVFP4 (xhigh)
series: qac | Qwen4 AtomicChat | AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M (xhigh)
series: muse | Muse Glimmer 1.5 | unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL (xhigh) | 7
series: mnv | Muse Glimmer 1.5 NVFP4 | meta-models Muse Glimmer 1.5 30B NVFP4 (xhigh) | 6
panel: Main set | % | 0 | 100
nch | 100; 140/140
ncm | 99.3; 139/140
qud | 99.3; 139/140
qnv | 96.4; 135/140; was 95.7 134/140
qac | 97.9; 137/140
muse | 99.3; 139/140; was 95.0 133/140
mnv | 99.3; 139/140, 1 cut
panel: X set | % | 0 | 100
nch | 100; 20/20
ncm | 75; 15/20
qud | 80; 16/20
qnv | 95; 19/20
qac | 70; 14/20; was 65 13/20
muse | 100; 20/20; was 95 19/20
mnv | 85; 17/20, 3 cut; partial
panel: Y set | % | 0 | 100
nch | 90; 18/20
ncm | 94; 17/18; partial
qud | 70; 14/20; was 45 9/20
qnv | 60; 12/20; was 45 9/20
qac | 70; 14/20; was 45 9/20
muse | 95; 19/20; was 90 18/20
mnv | 75; 15/20, 5 cut; partial
panel: Writing | none | 1 | 5
nch | 3.92; was 4.00
ncm | 4.08; was 4.00
qud | 4.00; was 4.08
qnv | 3.67; was 3.67
qac | 4.00; was 4.00
muse | 3.75; was 3.42
mnv | 4.08; own blind set
hardware: the scores do not depend on the machine (sampling is set per request). Rows ran on DGX Spark (GB10, 128 GB), IBM AC922 (2x V100-SXM2-16GB) and RTX 4090 24GB; the machine of each row is in the serve commands.
cli-ref: #serve Serve commands, one per row (under the first chart)
```

Hollow points and ghost bars are the as-run scores, before the session-cap reruns (see the notes below). The NemoChonk `max` Y row is
partial: Y10 did not run before the machine went back to other work, so it is 17 of 18 answered. The Muse Glimmer 1.5
NVFP4 row ([meta-models safetensors](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)) ran on a
branch build, since Legion's loader for it is not on main yet. Its 9 misses are all answers our session cap cut,
which were not rerun; every answer it finished is right.

## Main set by category

```chart
kind: heatmap
title: By category: hard coding is the one main-set category that splits them, before X and Y do
note: Percent correct per category of the main set (two samples per question), then the X and Y sets; writing is the mean blind grade, 1-5. Darker is better; hover a cell for the counts. Muse Glimmer 1.5 NVFP4's misses are all session-cap cuts, and its writing grade comes from a later blind set (see the scores per set).
partial: not every answer finished (NemoChonk max: Y10 not run; Muse Glimmer 1.5 NVFP4: 3 X and 5 Y answers cut by our session cap, counted as wrong)
columns: Math | Logic | Coding | Knowl&shy;edge | Instruc&shy;tions | Long context | Hard math | Hard coding || X set | Y set || Writing
scale: 50 | 100
scale Writing: 1 | 5
series: nch | NemoChonk high | unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (high)
series: ncm | NemoChonk max | unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (max)
series: qud | Qwen4 UD-Q4_K_XL | unsloth Qwen4-35B-A3B UD-Q4_K_XL (xhigh)
series: qnv | Qwen4 NVFP4 | RadixArk Qwen4-35B-A3B NVFP4 (xhigh)
series: qac | Qwen4 AtomicChat | AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M (xhigh)
series: muse | Muse Glimmer 1.5 | unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL (xhigh) | 7
series: mnv | Muse Glimmer 1.5 NVFP4 | meta-models Muse Glimmer 1.5 30B NVFP4 (xhigh) | 6
nch | 100; 24/24 | 100; 20/20 | 100; 20/20 | 100; 16/16 | 100; 16/16 | 100; 12/12 | 100; 20/20 | 100; 12/12 | 100; 20/20 | 90; 18/20 | 3.92
ncm | 100; 24/24 | 100; 20/20 | 100; 20/20 | 100; 16/16 | 94; 15/16 | 100; 12/12 | 100; 20/20 | 100; 12/12 | 75; 15/20 | 94; 17/18; partial | 4.08
qud | 100; 24/24 | 100; 20/20 | 100; 20/20 | 100; 16/16 | 100; 16/16 | 100; 12/12 | 100; 20/20 | 92; 11/12 | 80; 16/20 | 70; 14/20; was 45 9/20 | 4.00
qnv | 100; 24/24 | 95; 19/20; was 90 18/20 | 100; 20/20 | 100; 16/16 | 94; 15/16 | 100; 12/12 | 100; 20/20 | 75; 9/12 | 95; 19/20 | 60; 12/20; was 45 9/20 | 3.67
qac | 96; 23/24 | 100; 20/20 | 100; 20/20 | 100; 16/16 | 100; 16/16 | 100; 12/12 | 100; 20/20 | 83; 10/12 | 70; 14/20; was 65 13/20 | 70; 14/20; was 45 9/20 | 4.00
muse | 100; 24/24 | 100; 20/20; was 95 19/20 | 100; 20/20 | 100; 16/16 | 100; 16/16 | 100; 12/12 | 100; 20/20; was 90 18/20 | 92; 11/12; was 67 8/12 | 100; 20/20; was 95 19/20 | 95; 19/20; was 90 18/20 | 3.75; was 3.42
mnv | 100; 24/24 | 100; 20/20 | 100; 20/20 | 100; 16/16 | 100; 16/16 | 100; 12/12 | 100; 20/20 | 92; 11/12, 1 cut | 85; 17/20, 3 cut; partial | 75; 15/20, 5 cut; partial | 4.08; own blind set, anchors 3.92 vs 3.75
hardware: the scores do not depend on the machine (sampling is set per request). Rows ran on DGX Spark (GB10, 128 GB), IBM AC922 (2x V100-SXM2-16GB) and RTX 4090 24GB; the machine of each row is in the serve commands.
cli-ref: #serve Serve commands, one per row (under the first chart)
```

Long context means prompts of about 28K tokens. Hard coding separates the main set most. Every miss was checked by
hand, and all are real errors:
- NemoChonk `max` reversed "Legion" as "noigel", losing the capital.
- RadixArk NVFP4 failed hidden tests on three hard-coding tasks, answered 15 where 13 is right on one logic puzzle,
  and used an "e" in a lipogram.
- The AtomicChat finetune wrote 6,720.25 for 6,620.25 in one math answer, crashed on one hard-coding task and failed
  4 of 6 tests on another.
- The AtomicChat finetune and unsloth UD-Q4_K_XL both crashed on the same hard-coding task with the same bug, a
  missing `nonlocal`.
- Muse's one miss is an answer our session cap cut twice (see the notes); the NVFP4 checkpoint's one miss is the
  same task, cut by the session cap too.

## The harder sets

**X set** (4 math, 3 code with hidden tests, 2 logic puzzles, 1 long-context task) came out easier than planned.
NemoChonk `high` and Muse get all 20, RadixArk NVFP4 19, Muse NVFP4 17 (its 3 misses are session-cap cuts). NemoChonk `max` loses five answers to the token limit (one
math question and two code tasks), which `high` solves. A Markov-chain expectation question stays unsolved within
32K tokens for unsloth UD-Q4_K_XL and the AtomicChat finetune.

**Y set** was built to be harder: lattice paths, a die-roll expectation, counting points on a quadratic form, distinct
palindromic subsequences, edges on every shortest path, a regex engine without `re`, a 16-clue zebra puzzle, a 5 x 5
Futoshiki and a 25K-token ledger. Muse gets 19/20, NemoChonk `high` 18/20 and `max` 17 of the 18 it answered. Muse NVFP4 gets 15/20; its 5 misses
are session-cap cuts. The
Qwen4-35B-A3B checkpoints drop to 12-14: wrong zebra answers (RadixArk NVFP4 and unsloth UD-Q4_K_XL, both samples),
the ledger total (NVFP4 and the AtomicChat finetune), failed hidden tests on the code tasks, and a few runs out of
tokens.

```chart
kind: ranked
title: Thinking length: NemoChonk max thinks almost three times longer than high on X, and runs out
note: Median thinking tokens per answer. The limit is 32,768 tokens; answers that hit it count as wrong.
unit: none
series: nch | NemoChonk high | unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (high)
series: ncm | NemoChonk max | unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (max)
series: qud | Qwen4 UD-Q4_K_XL | unsloth Qwen4-35B-A3B UD-Q4_K_XL (xhigh)
series: qnv | Qwen4 NVFP4 | RadixArk Qwen4-35B-A3B NVFP4 (xhigh)
series: qac | Qwen4 AtomicChat | AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M (xhigh)
series: muse | Muse Glimmer 1.5 | unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL (xhigh) | 7
series: mnv | Muse Glimmer 1.5 NVFP4 | meta-models Muse Glimmer 1.5 30B NVFP4 (xhigh) | 6
panel: Main set
nch | 348
ncm | 756
qud | 246
qnv | 258
qac | 249
muse | 826
mnv | 828
panel: X set
nch | 3,743
ncm | 10,071; 5 at the limit
qud | 1,807; 2 at the limit
qnv | 3,559; 1 at the limit
qac | 2,603; 2 at the limit
muse | 5,080
mnv | 4,464; 3 cut
panel: Y set
nch | 6,474
ncm | 17,283
qud | 11,412; 2 at the limit
qnv | 7,614; 1 at the limit
qac | 7,958; 3 at the limit
muse | 7,946
mnv | 8,410; 5 cut
hardware: the scores do not depend on the machine (sampling is set per request). Rows ran on DGX Spark (GB10, 128 GB), IBM AC922 (2x V100-SXM2-16GB) and RTX 4090 24GB; the machine of each row is in the serve commands.
cli-ref: #serve Serve commands, one per row (under the first chart)
```

At `max`, NemoChonk thinks almost three times longer than at `high` on X and runs out on X03, X06 and X07, which
`high` solves. Muse thinks longer than the Qwen4 checkpoints and never ran out; its NVFP4 checkpoint thinks about as
long as the GGUF.

## Writing

Six English prompts (fiction, description, a 3-turn chat and others), sample 1 of each, graded 1-5 blind: model
names hidden and letters shuffled per prompt. NemoChonk `max` 4.08, unsloth Qwen4 UD-Q4_K_XL and the AtomicChat
finetune 4.00, NemoChonk `high` 3.92, Muse 3.75, RadixArk NVFP4 3.67. Muse NVFP4 was graded later, in a blind set of
its six replies mixed with the GGUF's as anchors: 4.08, with the anchors at 3.92 there against 3.75 before, so read it
as about level with the GGUF. The spread is small enough that the grader's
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
| Muse Glimmer 1.5 30B, `xhigh` | [meta-models NVFP4 safetensors](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | same |

The levels are read from each model's own chat template, with the probe Legion now reports in `/v1/models` and
`/props` ([#571](https://github.com/eelgaev/Legion/pull/571)). Before the run, every model got a deliberately invalid
level and every template raised an error, so the level really reaches the template.

The serve commands, one per row with the machine each ran on, are in [Serve commands, one per row](#serve) under
the first chart. All use the same Legion main build, no drafting, except Muse Glimmer 1.5 NVFP4: its loader is not
on main yet, so it ran on the build of the PR #574 branch (8b8dd9f9). The two NemoChonk rows share their server; they
differ only in the reasoning level each request sends. Where a row moved between machines (to finish in time), both
commands are listed; sampling is per request, so the machine changes only the speed:
- unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL, `high`: AC922, 2x V100-SXM2-16GB, all answers.
- unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL, `max`: the same AC922 server as `high` for most answers; one DGX Spark
  (GB10, 128 GB) for the first 50 main-set answers and part of the Y set.
- unsloth Qwen4-35B-A3B UD-Q4_K_XL, `xhigh`: one DGX Spark (GB10, 128 GB); the Y-set session-cap reruns on the AC922.
- RadixArk Qwen4-35B-A3B NVFP4, `xhigh`: DGX Spark (GB10, 128 GB), all answers.
- AtomicChat Qwen4-35B-A3B-Uncensored-AD Q5_K_M, `xhigh`: DGX Spark (GB10, 128 GB); the Y-set session-cap reruns on
  the AC922.
- unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL, `xhigh`: main set on DGX Spark (GB10, 128 GB); X and Y sets and every
  session-cap rerun on an RTX 4090 24GB, with the same command.
- meta-models Muse Glimmer 1.5 30B NVFP4, `xhigh`: DGX Spark (GB10, 128 GB), all answers.

Up to 16 requests were in flight per server (12 when two servers shared a Spark, fewer for the long reruns).

## Notes on the run

- **Session-cap reruns.** Our GPU sessions on a Spark last at most 20 minutes. An answer still thinking when its
  session ended twice was cut by us, not by the model, so each one was rerun alone at low concurrency with the same
  body, and the rerun counts. The hollow points and ghost bars in the charts are the as-run scores. One Muse hard-coding
  answer was still cut after 24K thinking tokens in the rerun window and stays a miss. Muse's 3-turn writing reply
  was empty as-run; after its rerun all six replies to that prompt were regraded blind together.
- **NemoChonk `max` runs out of tokens.** Its 5 X misses are all answers still thinking at 32,768 tokens; they are
  counted as wrong, the same as for every other model.
- **Muse NVFP4 cuts.** Its 9 session-cap answers (HC06, X03, X04, X06 and Y05 once each, Y02 and Y10 twice) were not
  rerun alone like the other rows' were, by our call, so they count as wrong.
- **Partial Y row.** NemoChonk `max` answered Y01-Y09 (18 of 20); one of those is a session cap too.
- **A grader fix.** Answers written as `\frac{198}{4165}` were first marked wrong. The grader now normalizes LaTeX
  fractions, which gave RadixArk NVFP4 and the AtomicChat finetune one more hard-math answer each.
- **Two samples per question.** Gaps of 3-5 answers on the main set are within noise.
