---
title: NemoChonk-Nano-95B-A7B UD-Q4_K_XL (Mistral 5 Nano) on Legion: DGX Spark and 2x V100
time: 2026-12-21T16:10Z
description: Mistral and NVIDIA's NemoChonk Nano runs on Legion five days after release, on one DGX Spark and on two 16 GB V100s with MoE streaming; 1.7-2x llama.cpp's decode on the V100s; and in our own test smarter than Qwen4-35B-A3B, with far better Hebrew.
prs: 556, 558, 557, 559, 561, 562, 563, 564
tags: dgx-spark, ac922, v100, sm120, sm70, nemochonk, qwen4-35b-a3b
---
NemoChonk-Nano-95B-A7B, the preview of Mistral 5 Nano, came out on 2026-12-16. Five days later it runs on
Legion: on one DGX Spark, and on two 16 GB V100s in an AC922 by streaming its experts from host memory. On the two V100s it decodes
1.7-2x faster than llama.cpp; on the Spark it prefills faster at every length and has the fastest single user
with MTP, while llama.cpp still leads at 16 users. In our own test it answered 151 of 152 questions right, ahead of both
Qwen4-35B-A3B checkpoints we have (148 and 141), and its Hebrew is far better. The latest vLLM, 0.35, doesn't support it yet.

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

Mistral's model card says it is. We checked ourselves: 60 fresh questions with checkable answers (math, logic,
coding graded by hidden unit tests, facts, exact-format instructions, Hebrew, a fact buried in about 28.5K
tokens), plus 16 harder math and coding questions. Each got two samples, every model at high reasoning effort with
its own default sampling, on Legion on DGX Sparks. The checkpoints, each loaded as shipped:

- **NemoChonk-Nano-95B-A7B**: unsloth's UD-Q4_K_XL GGUF,
  [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF).
- **Qwen4-35B-A3B Uncensored-AD Q5_K_M**: AtomicChat's uncensored finetune, the one we serve every day,
  [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF).
- **Qwen4-35B-A3B NVFP4**: RadixArk's NVFP4 quantization of the stock model,
  [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4).

| Category | NemoChonk UD-Q4_K_XL | Qwen4-35B-A3B Uncensored-AD Q5_K_M | Qwen4-35B-A3B NVFP4 (RadixArk) |
|--|--:|--:|--:|
| Math | 24/24 | 22/24 | 23/24 |
| Logic | 20/20 | 17/20 | 20/20 |
| Coding | 20/20 | 20/20 | 20/20 |
| Knowledge | 16/16 | 16/16 | 16/16 |
| Instruction following | 16/16 | 15/16 | 15/16 |
| Hebrew, correctness | 12/12 | 12/12 | 12/12 |
| Long context (~28.5K tokens) | 12/12 | 12/12 | 12/12 |
| Hard math | 20/20 | 20/20 | 19/20 |
| Hard coding | 11/12 | 7/12 | 11/12 |
| **All** | **151/152 (99.3%)** | **141/152 (92.8%)** | **148/152 (97.4%)** |
| Median thinking tokens | 352 | 232 | 242 |
| Median seconds per answer (10 in flight, one Spark) | 66 | 40 | 30 |

NemoChonk is a little ahead of stock Qwen4 and clearly ahead of the finetune, but it thinks longer to get
there: a median 900 thinking tokens on logic against about 420, and 2,928 on hard coding against 290-540. The
finetune lost most of its points on hard coding and logic; twice it spent all 12K tokens on an adjacent-peg Tower
of Hanoi and never answered, which NemoChonk solved in 2.9-5.7K tokens. Every coding miss, on all three, was a
real bug in the model's code (NemoChonk and the NVFP4 each forgot a `nonlocal` once).

### Sample questions

Every question ends with "finish with a last line `ANSWER: <your answer>`" (or asks for one Python function, run
against hidden tests), so grading is a script, not an opinion. A few of them, with how many of the two samples
each model got right:

| Question | NemoChonk | Qwen4 Uncensored-AD | Qwen4 NVFP4 |
|--|:-:|:-:|:-:|
| **Math.** Pipe A fills an empty tank in 6 hours, pipe B in 9, and drain C empties a full tank in 12. All three open on an empty tank; after 2 hours B is closed, A and C stay open. How many minutes after the start is the tank full? (560) | 2/2 | 0/2 | 1/2 |
| **Logic.** Tower of Hanoi with five disks, but a move may only go to an adjacent peg (Left↔Middle, Middle↔Right, never Left↔Right). Minimum number of moves from Left to Right? (242) | 2/2 | 0/2 ¹ | 2/2 |
| **Instructions.** Explain why cities grow near rivers in exactly two paragraphs, the first exactly one sentence; use "river" exactly 3 times and "rivers" never. | 2/2 | 1/2 | 1/2 |
| **Hard coding.** `word_wrap_cost(words, width)`: lay out words into lines of at most `width`; every line but the last costs (width − length)²; return the minimum total cost. | 2/2 | 0/2 | 2/2 |
| **Hard coding.** `calc(expr)`: evaluate `+ - * /` with parentheses, unary minus (`-(2+3)`, `4*-2`, `--3`), spaces, integer division toward zero. | 1/2 ² | 2/2 | 1/2 ² |
| **Hard math.** The sum of ⌊k²/7⌋ for k = 1…100. (48,307) | 2/2 | 2/2 | 1/2 |
| **Long context.** A 337-day ship's log, about 28.5K tokens; one line in the middle says where the spare propeller key went. "In which locker was the spare propeller key stowed?" | 2/2 | 2/2 | 2/2 |
| **Hebrew.** "כתוב במילים, בעברית תקנית, את המספר 347 … (לשון נקבה)" — write 347 in words, feminine (שלוש מאות ארבעים ושבע). | 2/2 | 2/2 | 2/2 |

¹ Both samples spent the whole 12K-token budget thinking and never answered.
² The same bug in both: a missing `nonlocal pos` in a recursive-descent parser. This is NemoChonk's only miss of
the 152.

### Hebrew

All three got the Hebrew facts right, but the language itself is another story. Graded blind from 1 to 5:

| | NemoChonk | Qwen4 Uncensored-AD | Qwen4 NVFP4 |
|--|--:|--:|--:|
| Language quality | **4.96** | 3.17 | 3.50 |
| Answers with Chinese or English mixed in | **0/12** | 3/12 | 3/12 |

Both Qwen4s dropped Chinese characters (`二十`, `适用于`) or whole English sentences into Hebrew answers.

### Writing

Eight writing prompts (rewrites, a story opening, a three-turn chat, two in Hebrew), graded blind from 1 to 5,
with Gemma 4 31B as the reference:

| | NemoChonk | Qwen4 Uncensored-AD | Gemma 4 31B |
|--|--:|--:|--:|
| English (6) | 3.92 | **4.50** | 3.83 |
| Hebrew (2) | **4.25** | 1.75 | 3.00 |
| All 8 | **4.00** | 3.81 | 3.62 |

- **Story opening.** NemoChonk had the best hook: "The letter was dated March 17, 2076—and signed in her own
  handwriting." Gemma 4 went for stock phrasing ("The envelope was bone-dry… Elara found it wedged between two
  jagged teeth of basalt").
- **A WhatsApp message cancelling plans, in Hebrew, from a woman.** NemoChonk's was natural, with the right
  feminine forms ("אני ממש מצטערת… אני פנויה ביום שני או רביעי"). Gemma 4 gave three options in masculine forms.
  The Qwen4 finetune's Hebrew was broken.
- **Three-turn chat.** Here the Qwen4 finetune sounded the most human ("Yarn is functionally a cat wand");
  NemoChonk was helpful but listy.

## Speed on one DGX Spark

UD-Q4_K_XL on both engines, total tok/s over all users, prefill from the server's prompt time:

| Engine | Drafting | 1 user | 4 users | 16 users | Prefill 4.2K | 16.8K | 260K |
|--|--|--:|--:|--:|--:|--:|--:|
| Legion | none | 33.9 | 85.8 | 140.4 | **1,143** | **1,157** | **977** |
| Legion, `--expert-mmq-few` | none | 34.3 | 89.6 | 145.8 | **1,146** | **1,161** | — |
| Legion | MTP | **40.6** | 85.1 | 123.3 | 1,050 | 915 | — |
| llama.cpp 6a72ead81 | none | 36.2 | 90.9 | **165.6** | 1,076 | 1,084 | 693 |
| llama.cpp 6a72ead81 | MTP | 39.9 | **97.9** | 143.4 | 1,045 | 1,040 | 633 |
| vLLM 0.35 | — | not supported | not supported | not supported | not supported | not supported | not supported ¹ |

¹ The latest vLLM, 0.35, doesn't support NemoChonk, five days after its release.

On the Spark Legion wins prefill at every length (+41% at 260K) and with MTP has the fastest single user, but
llama.cpp is still ahead at 4 users with drafting and at 16 users without. Most of that gap is one thing:
llama.cpp runs the dense Q8_0 matmuls of 2-24 rows through its few-row MMQ kernel, and Legion only does that for
the experts so far (`--expert-mmq-few`, opt-in because its rounding differs from the default path). Both MTPs
use the same unsloth Q8_0 head; llama.cpp's accepted 39% of drafted tokens at its default depth of 3.

The model's tokenizer turns the standard 8K and 32K benchmark prompts into 4.2K and 16.8K tokens.

## Speed on two 16 GB V100s (AC922)

NemoChonk's 53 GB of weights don't fit in two 16 GB V100s, so Legion keeps the routed experts in host memory
and caches the hottest ones in each GPU's free VRAM; misses are read in place over NVLink. On two GPUs the
cache holds about 22 GB of experts with a 93-95% hit rate. llama.cpp gets the same two GPUs and its default
`--fit`, which puts the experts that don't fit on the CPU.

| Engine | Setup | 1 user | 4 users | 16 users | Prefill 4.2K | 16.8K | 260K |
|--|--|--:|--:|--:|--:|--:|--:|
| Legion | 2 GPUs, expert cache | 42.7 | **80.2** | **75.2** | 1,140 | **1,597** | **1,697** |
| Legion | + MTP | **47.2** ² | 72.1 | 47.3 | 1,169 | ~1,310 | 1,658 |
| Legion | + DFlash 2 (TensorFold drafter) | 52-61 ³ | 57.4 | 61.6 | 1,194 | 1,663 | 1,538 |
| llama.cpp 6a72ead81 | 2 GPUs, experts on CPU | 25.3 | 40.9 | 45.1 | **1,196** | 1,259 | 691 |
| llama.cpp 6a72ead81 | + MTP | 17.9 | 21.1 | 58.7 | 1,092 | 1,162 | 597 |
| vLLM 0.35 | — | not supported | not supported | not supported | not supported | not supported | not supported ¹ |

² The standard client's single-user round; on three 384-token chats MTP decodes 65-75 tok/s against 55-57 plain.
³ The three single-user chats of the standard run.

Here Legion decodes 1.7-2x faster than llama.cpp and prefills 2.5x faster at 260K. Drafting pays only for one
user so far: at 4 and 16 users both MTP and DFlash 2 lose to plain decoding, so neither is a default yet.
llama.cpp's MTP is slower than plain at 1 and 4 users, because verifying drafts touches more of the experts it
keeps on the CPU.

Hardware: DGX Spark (GB10) 128 GB; IBM AC922 with 4x V100-SXM2-16GB (two used), POWER9, NVLink 2.0. Legion's
commands are in [docs/run/spark/nemochonk-nano-95b-a7b-1x.md](https://github.com/eelgaev/Legion/blob/main/docs/run/spark/nemochonk-nano-95b-a7b-1x.md);
on the AC922 it is the same `legion serve` with `--gpus 2 --experts cache`. llama.cpp ran
`llama-server -m <UD-Q4_K_XL> -fa on -np 16 -c 262144 -kvu` (plus `--spec-type draft-mtp -md <mtp Q8_0>` for MTP;
on the AC922 also `--lazy-mode on -ub 2048`).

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
| [#564](https://github.com/eelgaev/Legion/pull/564) | DFlash2 with TensorFold's drafter ([TensorFold/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2)) |

## What's next: performance updates incoming

This is where NemoChonk stands five days in; faster numbers are coming in the next days:

- **16 users on the Spark**: the dense matmuls are moving onto the few-row kernel, with the norms fused into
  their quantize, the two things llama.cpp's profile says it still does better.
- **Drafting at 4 and more users**: MTP and DFlash 2 pay off for one user today; they should stop costing at
  4-16 users.
- **80 tok/s for one user on two V100s**: fusing the many small ops that are about half of a decode step there.

Then vision (the mmproj) and contexts past 262K.
