---
title: Legion reads Basalt's packs
time: 2026-12-14T01:13Z
description: Legion now loads Basalt's single-file .basalt pack of Qwen4-35B-A3B as stored: 56 tok/s for one user on a DGX Spark, 47% above the NVFP4 safetensors.
prs: 413
tags: dgx-spark, sm120, qwen4-35b-a3b
general: true
old-chart-notes: true
---
[Basalt](https://github.com/jesdga95/basalt) is Jesús Gulfo's MIT-licensed engine for Qwen4-35B-A3B on the GB10, and it ships the model as one file, a `.basalt` pack with its own quantization. Legion can now take that file as `--model` and read it as it is stored: no conversion step, no dequantized copy. On one DGX Spark it decodes one user at 56 tok/s, 47% above the RadixArk NVFP4 safetensors.

<div class="stats">
<div class="stat"><b>56.2</b><span>tok/s, 1 user, Basalt pack (safetensors: 38.2)</span></div>
<div class="stat"><b>140.5</b><span>tok/s total, 4 users (safetensors: 113.1)</span></div>
<div class="stat"><b>18 s</b><span>load, 20.1 GiB of weights</span></div>
</div>

## What's in a pack

A pack is a 64 KiB header and a list of named sections, each at a 2 MiB boundary. Basalt quantizes Qwen's BF16 checkpoint itself: the experts are NVFP4 in ggml's block layout with a per-expert scale, the attention, DeltaNet and shared-expert projections and the output head are int8 rows with one FP32 scale each, the hyper-connection mixers are FP8 rows, the n-gram table is IQ4_NL, and a JSON section carries the GGUF metadata and tokenizer. Legion maps each part onto a kernel it already has: the experts and the small tensors are read in place, the int8 rows become `Q8_0` blocks (the same codes, the row scale rounded to F16, at most 0.06% off), the FP8 mixers BF16. The reader sits beside the GGUF and safetensors loaders, behind one format check, so other packed formats can slot in the same way.

```chart
max: row
title: Qwen4-35B-A3B, one DGX Spark
note: tok/s; the same Legion build and command, `--model` RadixArk's NVFP4 safetensors vs Basalt's pack.
series: safetensors | Basalt pack
1 user | mean of 3 chats | 38.2 @67.8 | 56.2 (+47%)
4 users | total | 113.1 | 140.5 (+24%)
```

Decode is faster because the dense weights and head are 8-bit instead of BF16. Prefill is a little slower: 4,209 vs 4,413 tok/s at 8K, 4,019 vs 4,642 at 32K.

## Same model, different quantization

The pack and RadixArk's checkpoint are two quantizations of the same model, so they don't give the same text. Over 23 prompts the first token's top choice agrees 83% of the time (mean KL 0.17 nats over the top 20), and 96.6% of the decode positions agree (mean KL 0.03). The tokenizers give the same prompts, the answers are clean, and with thinking on the reasoning comes back split from the answer. The pack has no Jinja chat template, so `--chat-template-file` passes RadixArk's. The pack's own MTP layer, DFlash drafter and vision tower aren't read yet. Thanks to Basalt for the format and for publishing the pack ([#413](https://github.com/eelgaev/Legion/pull/413)).
