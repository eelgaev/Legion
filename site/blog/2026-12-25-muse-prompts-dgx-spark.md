---
title: Muse Glimmer 1.5 30B (UD-Q4_K_XL) on one DGX Spark: long prompts now read 50% faster, 25% ahead of llama.cpp
page-title: Muse Glimmer 1.5 30B reads prompts 50% faster on a DGX Spark
time: 2026-12-25T17:03Z
description: Legion used to read long prompts slower than llama.cpp with Muse Glimmer 1.5 30B on a DGX Spark. A new Q4_K matmul for prompts turns that around: 1,346 tok/s at 8K instead of 897, with exactly the same output bits as ggml.
prs: 705
tags: dgx-spark, muse
---
Muse Glimmer 1.5 30B is a dense model, so every token goes through all of its weights. On a DGX Spark that makes long prompts slow, and Legion was slower at them than llama.cpp. [#705](https://github.com/eelgaev/Legion/pull/705) fixes that: same GGUF, same output, 50% more speed. It's on main now.

**About these numbers:** the GPU clock of our Spark is capped at 2,200 MHz to keep it cool. Both engines ran with the cap, so they compare fairly with each other, but not with numbers from an uncapped Spark. The reading numbers are single runs from 25 December, and llama.cpp ran in its own sessions. On 28 December we ran both engines again side by side, two starts each: the reading numbers came out the same within 0.3%, and the writing table below is from that day.

## The numbers

```chart
kind: ranked
title: Reading a prompt: from behind llama.cpp to 25% ahead
note: Prefill tok/s, Muse Glimmer 1.5 30B UD-Q4_K_XL with its DFlash 2 drafter, one prompt at a time, nothing cached. GPU clock capped at 2,200 MHz. One run per bar.
unit: none
order: as written
series: old | Legion before | | 8
series: lcpp | llama.cpp | | 3
series: new | Legion with #705 | | 1
panel: 8,360 tokens | none | 0 | 1500
old | 897
lcpp | 1058
new | 1346
panel: 32,960 tokens | none | 0 | 1500
old | 867
lcpp | 1039
new | 1303
hardware: DGX Spark (GB10) 128GB, GPU clock capped at 2,200 MHz
cli-fold: #cli Serve commands
cli Legion: legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --device cuda \
  --max-seqs 16 --ctx-size 131072 --prefix-cache-states 0 \
  --spec dflash --spec-draft dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
cli llama.cpp: llama-server -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --jinja -ngl 99 -fa on \
  -np 16 -kvu --no-cache-prompt -c 131072 \
  -md dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-type draft-dflash2 --spec-draft-n-max 7
```

For the 32,960-token prompt that is about 25 seconds of waiting instead of 38. llama.cpp takes about 32.

## What was slow

We first suspected the drafter, but it only costs 1-2% while reading. About 78% of the time went into one thing: multiplying the prompt with the Q4_K weights.

- **The kernel waits a lot.** ggml's kernel loads a piece of the weights, waits for it, multiplies, and loads the next piece.
- **Big steps make it worse.** Legion reads 4,096 tokens at a time. The quantized input is then 30 to 92 MB, and the GPU's L2 cache has 24 MB, so the same data comes from memory again and again.

Reading in smaller steps wasn't enough. At 512 tokens a step, llama.cpp's default, Legion was still 11-13% behind.

We worked these reasons out from timings, not from hardware counters.

## What #705 changes

- **It loads ahead.** The next weights are already on their way while the current ones are multiplied. That is most of the gain.
- **It works through a small part of the input at a time,** so big steps no longer cost extra.
- **It merges steps of the feed-forward block.** Two matmuls, the SwiGLU between them and the next quantization run as one kernel. llama.cpp also fuses the matmuls with the SwiGLU.
- **It quantizes each input once** and uses it for everything that reads it.

## Same bits as ggml

It's faster without rounding anything differently. We compared the results with ggml's for every weight shape and step size the server uses, and every bit was the same. Two long prompts also gave the same reply with the new kernel on and off.

That's why it's on by default. `--q4k-mm-ggml` switches back.

## What it doesn't do

The new kernel only speeds up reading. Writing got faster since then through other PRs, mainly [#699](https://github.com/eelgaev/Legion/pull/699), [#708](https://github.com/eelgaev/Legion/pull/708) and [#717](https://github.com/eelgaev/Legion/pull/717). In tok/s:

| | Legion, 25 December | Legion, 28 December | llama.cpp, 28 December |
|---|--:|--:|--:|
| 1 user, code | 39.0 | 48.0 | 45.5 |
| 1 user, prose | 29.9 | 32.6 | 35.6 |
| 4 users, total | 93.6 | 98.4 | 94.3 |
| 16 users, total | 149.0 | 234.2 | 184.5 |

llama.cpp is still ahead at prose with one user: its rounds take 80 ms, ours 92. Our lead at code comes mostly from one of the four prompts, so don't read too much into it.

The kernel started with Muse. On a DGX Spark it now reads prompts for other models with Q4_K or Q5_K weights too. Other GPUs work as before.
