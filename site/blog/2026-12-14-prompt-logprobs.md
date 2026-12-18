---
title: Prompt log probabilities: perplexity and KL from the serving path
time: 2026-12-14T12:36Z
description: /v1/completions can now score a prompt's own tokens, so quantization and kernel changes get a perplexity and per-position KL check over thousands of positions.
prs: 422
tags: dgx-spark, sm120, qwen4-35b-a3b
general: true
old-chart-notes: true
---
A non-streaming `/v1/completions` request can now ask for `prompt_logprobs`: for each of the prompt's last tokens Legion returns its log probability and the most likely tokens at that position. Feed in a long reference text and you get perplexity and a per-position KL against another build or setting, computed by the same prompt steps that serve real requests. The first use settled a question the first-token check couldn't: how much quality the Basalt pack's per-token int8 activations give up.

<div class="stats">
<div class="stat"><b>22,016</b><span>scored positions, 43 documents of 3.5K-16K tokens</span></div>
<div class="stat"><b>-23%</b><span>KL with per-group int8 activation scales (CI excludes 0)</span></div>
<div class="stat"><b>&lt;0.2%</b><span>perplexity difference between any two settings</span></div>
</div>

## How to use it

Add `"prompt_logprobs": 100, "prompt_logprobs_last": 512` to a completion request (up to 256 alternatives and the last 1,024 tokens; each scored position is a full logits row on the GPU). The choice comes back with `prompt_logprobs`: positions, token ids, their log probabilities and the top `[id, logprob]` pairs. The field name follows vLLM's. Requests without it run exactly as before. Inside, the prompt chunks that hold scored rows return those rows instead of none; the chunks, kernels and bits are the ones serving uses, so what you measure is what users get.

## Basalt pack: per-token vs per-group int8 activations

Basalt's pack stores the dense projections as int8 rows, and Legion's prompt GEMMs quantize the activations to int8 too: one scale per token by default (Basalt's recipe), or one per 32/64/128 values with `--i8-act-group` ([#422](https://github.com/eelgaev/Legion/pull/422), ~3% slower prefill at 64). Comparing the first token of 23 prompts couldn't separate them: a change of summation order alone moved that number threefold. With this API I scored the last 512 tokens of 43 documents (prose, Python, CMake manuals, changelogs, forum threads) on one DGX Spark and compared every setting with F32 activations on the same int8 weights.

```chart
title: Qwen4-35B-A3B Basalt pack, one DGX Spark
note: Mean KL per position against F32 activations (nats, lower is closer), 22,016 positions.
per token | the pack default | 0.0133 | -
groups of 32 | \--i8-act-group 32 | - | 0.0103
groups of 64 | \--i8-act-group 64 | - | 0.0103
groups of 128 | \--i8-act-group 128 | - | 0.0109
Q8_0 path | how main reads the pack | - | 0.0100
per token, 2K steps | control: only the step cuts differ | 0.0140 | -
RadixArk NVFP4 | another quantization | 0.0428 | -
```

Per-group scales cut the KL by 0.003 nats (95% CI 0.002-0.004, bootstrap over the documents) and land where the Q8_0 path main uses today is. But perplexity can't tell any of them apart: 2.3715 with F32 activations, 2.373-2.376 for every setting, all within the confidence interval. The control run puts the KL in proportion: the same per-token setting cut into 2,048-token instead of 4,096-token steps moves the distribution by 0.014 nats against the 4,096-token run, more than the gap to F32 activations. Most of what a KL like this measures is the MoE router flipping near-tied experts on any rounding change. So the pack keeps per-token scales by default, and `--i8-act-group 64` stays the opt-in for Q8_0-level KL.

The KL here is over each position's top 100 tokens plus one bucket for the rest, the same kind of check as llama.cpp's `llama-perplexity --kl-divergence`, done over the serving API.
