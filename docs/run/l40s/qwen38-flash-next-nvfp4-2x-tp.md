# Qwen3.8-Flash-Next NVFP4: 2x NVIDIA L40S

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

Two L40S 48 GB in one virtual machine (Xeon Gold 6448Y, 56 threads, 126 GB of RAM), without peer access between the cards, so
`--tp 2` sums through pinned host memory. `--model` is the downloaded snapshot of `nvidia/Qwen3.8-Flash-Next-NVFP4`.
Measured 2026-12-24 next to vLLM 0.35.0, whose commands are in [other engines](../other-engines.md#qwen38-flash-next).

**Replies and long prompts are fastest with two different commands**, so the README has a row for each. How fast the
`--tp 2` command reads long prompts hasn't been measured on these cards yet.

## Replies: `--tp 2` with MTP

```sh
legion serve \
  --model nvidia/Qwen3.8-Flash-Next-NVFP4 \
  --port 8090 \
  --device cuda \
  --tp 2 \
  --max-seqs 16 \
  --ctx-size 33280 \
  --kv-cache-tokens 65536 \
  --prefix-cache-states 0 \
  --no-mmproj \
  --fp8-all \
  --spec mtp \
  --spec-draft-vocab 65536 \
  --spec-gate-cost-model off
```

`--spec-gate-cost-model off` keeps MTP drafting with 8 and more users; by default it stops there.

`--fp8-all` reads 8-bit copies of the 16-bit weights. It moves the text: KL 0.018 against the weights as shipped, where a mere
change of kernels gives 0.007 (32 texts, measured on a DGX Spark). On 80 test questions the 8-bit weights got as many right as the shipped ones,
74 (also on a Spark, with an earlier set of kernels). vLLM's recipe runs parts of the model in FP8 too.

On such a pair MTP drafts up to 4 tokens and uses small copies of the head by itself. The runs below set that by hand, before
it became the default: `--spec-k 4 --spec-draft-lm-head q4 --spec-draft-head-type q8_0`.

## Replies: `--tp 2` with DFlash 2

The same with [Inco AI's DFlash 2 drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) instead of `--spec mtp`:

```sh
  --spec dflash \
  --spec-draft incoai/Qwen3.8-Flash-Next-DFlash2
```

The measured runs had a few more drafter flags, which will be added here.

## Long prompts: layer split

```sh
legion serve \
  --model nvidia/Qwen3.8-Flash-Next-NVFP4 \
  --port 8090 \
  --device cuda \
  --gpus 2 \
  --max-seqs 16 \
  --ctx-size 33280 \
  --kv-cache-tokens 65536 \
  --prefix-cache-states 0 \
  --no-mmproj \
  --dense-fp8 --dense-fp8-prompt --hc-fp8 --head-fp8 \
  --pipeline-auto \
  --ada-prompt-kernels \
  --nvfp4-ada-prefetch \
  --hc-bf16 \
  --hc-moe-fold \
  --nvfp4-expert-rows-bf16
```

`--pipeline-auto` lets the second card work on one piece of the prompt while the first one computes the next. A chat that
comes in during a 32K prompt gets its first token after about 0.5 s, 0.27 s without the flag.

## Every run

Replies in tok/s, 256 tokens each, the deterministic client. "Same session" means both engines took turns.

| | Legion | vLLM 0.35.0 | |
|---|---|---|---|
| 1 user, DFlash 2, median prompt | 173.3 172.7 163.2 | 169.6 155.8 167.4 | same session |
| 1 user, DFlash 2, over all 8 prompts | 178.7 179.0 169.1 | 165.6 162.0 171.9 | same session |
| 1 user, MTP, median prompt | 165.2 167.1 166.1 | 143 | other sessions |
| 1 user, no drafter | 108.6 | 82 | other sessions |
| 4 users, DFlash 2 | 309.4 312.5 311.4 | 322.7 311.8 326.4 | other sessions |
| 4 users, MTP | 330.5 342.1 330.7 | 327.7 | other sessions |
| 16 users, DFlash 2 / no drafter | 595.8 599.7 555.0 | 590.9 595.0 578.6 | same session |
| 16 users, MTP | 621.7 602.0 613.2 | 319.0 | other sessions |

- **4 users is a tie.** At 4 users some Legion starts keep drafting a single token instead of two.
- At 16 users vLLM is fastest without a drafter, Legion with MTP.
- MTP at 1 user ran at a fixed depth of 4 (`--spec-fixed`).

One prompt at a time, tok/s, median of three texts and two starts, both engines in one session:

| | Legion | vLLM 0.35.0 |
|---|--:|--:|
| 7.9K tokens | 10,415 | 8,962 |
| 31.8K tokens | 12,467 | 8,892 |

The runs are from branches that have been merged since. On `main` in one build they are still to be repeated.
