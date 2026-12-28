---
title: Image support that doesn't slow down long chats: the image model now waits in RAM, for every model
page-title: Image support without slower long chats
time: 2026-12-28T21:56Z
description: The new --mmproj-mode keeps the image model in RAM until it is needed, for every model with image support. In our test with Gemma 4 31B, image support had cut a 38K-token chat from 94 to 46 tok/s without anyone sending an image.
prs: 742
general: true
tags: ac922, v100, sm70, gemma4, kv
---
We turned on image support for Gemma 4 31B, and long chats dropped to half their speed. Nobody had sent an image yet.

The image model (the "mmproj" file) was sitting in GPU memory, waiting. So was extra buffer space for the largest image Gemma can take. Together they pushed the chat history out of GPU memory and into RAM, where every step had to read it over the link again.

Most chats never see an image. GPU memory should go to what every request uses, not to what might be used once a day. That's what [#742](https://github.com/eelgaev/Legion/pull/742) changes: the image model now waits in RAM, and `--mmproj-mode` lets you pick how it gets used.

This works for every model with image support in Legion. The numbers here are from Gemma 4 31B, where we noticed the problem and where it was worst.

## What it cost

```chart
kind: ranked
title: Writing speed as a chat gets longer, no image sent
note: tok/s, Gemma 4 31B QAT UD-Q4_K_XL with its MTP drafter, 1 user, greedy, 300 tokens. The same Legion build with and without --mmproj, before this change.
unit: none
order: as written
series: old | --mmproj | | 8
series: new | text only | | 1
panel: 341 tokens | none | 0 | 130
old | 114
new | 119
panel: 8.4K tokens | none | 0 | 130
old | 78
new | 104
panel: 17K tokens | none | 0 | 130
old | 64
new | 101
panel: 38K tokens | none | 0 | 130
old | 46
new | 94
hardware: IBM AC922, 2x Tesla V100 SXM2 16 GB
cli-fold: #cli Serve command
cli Legion: legion serve --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf --mmproj mmproj-F16.gguf \
  --device cuda --tp 2 --max-seqs 4 --ctx-size 262144 \
  --spec mtp --spec-draft mtp-gemma-4-31B-it.gguf --spec-k 3 \
  --spec-gate-cost-model off --spec-max-rows 63 --meta-co-init
```

A short chat barely notices. At 38K tokens, a 300-token answer took about 3 seconds longer.

Two things took the space:

- **The image model:** about 1.1 GB on one GPU. That's room for about 27,000 tokens of chat history on that GPU.
- **Gemma's bigger buffers:** Gemma reads an image in one go, up to 1,120 tokens at once. Its sliding-window buffers had to be big enough for that, which cost another 1 GB on each GPU with four chats.

Without images, about 45,000 tokens of history fit in GPU memory. With images on, none did. Part of that was our own bug: once memory got tight, Legion moved all of the history to RAM instead of keeping what still fit.

## The four modes

| `--mmproj-mode` | The image model lives in | Who reads the image | Use it when |
|---|---|---|---|
| `swap` (default) | RAM, copied to the GPU for an image, then removed | GPU | You send an image now and then |
| `ram` | RAM, always | GPU, reading each part over the link once per image | The link is fast, like NVLink on an AC922 |
| `cpu` | RAM, always | CPU | The GPU has no room at all, and slow images are fine |
| `vram` | GPU memory, always | GPU | Most requests have an image |

`swap`, `ram` and `vram` give exactly the same results. `cpu` rounds a little differently, so an answer about an image can differ slightly. Text answers are the same in all four.

The buffers are fixed in every mode. They're back to the size text needs, and Legion only finds extra room while it reads an image. If the GPU is full, the chat history lends some space and gets it back afterwards.

On a DGX Spark the CPU and GPU share one memory, so `swap`, `ram` and `vram` all do the same thing there.

## What each mode costs

```chart
kind: ranked
title: Writing speed with image support on, no image sent
note: tok/s, Gemma 4 31B QAT UD-Q4_K_XL with its MTP drafter, 1 user, greedy, 300 tokens. A new server for each mode.
unit: none
order: as written
series: text | text only | | 3
series: ram | ram | | 1
series: swap | swap | | 2
series: cpu | cpu | | 4
series: vram | vram | | 8
panel: 341 tokens | none | 0 | 130
text | 119
ram | 119
swap | 119
cpu | 119
vram | 117
panel: 8.4K tokens | none | 0 | 130
text | 104
ram | 105
swap | 105
cpu | 105
vram | 79
panel: 17K tokens | none | 0 | 130
text | 101
ram | 101
swap | 101
cpu | 101
vram | 64
panel: 38K tokens | none | 0 | 130
text | 94
ram | 95
swap | 95
cpu | 94
vram | 42
hardware: IBM AC922, 2x Tesla V100 SXM2 16 GB
cli-fold: #cli Serve command
cli Legion: legion serve --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf --mmproj mmproj-F16.gguf --mmproj-mode ram \
  --device cuda --tp 2 --max-seqs 4 --ctx-size 262144 \
  --spec mtp --spec-draft mtp-gemma-4-31B-it.gguf --spec-k 3 \
  --spec-gate-cost-model off --spec-max-rows 63 --meta-co-init
```

With the image model in RAM, turning on image support costs nothing.

Sending an image, from request to answer:

| | `ram` | `swap` | `vram` | `cpu` |
|---|--:|--:|--:|--:|
| Small image, first after the start | 0.6 s | 0.6 s | 0.5 s | 33 s |
| Small image, a new one | 0.4 s | 0.4 s | 0.4 s | 33 s |
| Largest image, first after the start | 3.9 s | 3.9 s | 4.0 s | didn't finish |
| Largest image, a new one | 3.9 s | 4.0 s | 4.0 s | – |

A small image is 80 tokens here, the largest 1,120.

And how much chat history stays in GPU memory:

| Mode | Chat history in GPU memory |
|---|--:|
| text only | 45,056 tokens |
| `ram` | 45,056 tokens |
| `swap` | 45,056 tokens |
| `cpu` | 45,056 tokens |
| `vram` | 0 |

On this machine `ram` and `swap` are equally fast, thanks to NVLink. Keeping the image model in GPU memory saves about 0.1 seconds on the first image, and nothing we could measure after that. `cpu` works, but it's very slow here.

## Is RAM the right place?

If images are rare, yes. The history that got pushed out cost about 3 seconds on one long answer. So we were paying seconds on every long answer to save a tenth of a second on an image that mostly never came.

It's the wrong trade in a few cases:

- **Most of your requests have images.** Use `vram`.
- **Your whole chat history fits in GPU memory anyway.** Then there's little to win.
- **Your link is slow.** On an older PCIe card, each image costs more. We haven't measured that yet.

## How llama.cpp and vLLM do it

| | Legion | llama.cpp | vLLM |
|---|---|---|---|
| In GPU memory all the time | `vram` | default | default |
| In RAM, copied when needed | `swap`, default | – | – |
| In RAM, read by the GPU | `ram` | – | `--cpu-offload-gb` with `--cpu-offload-params` |
| Read by the CPU | `cpu` | `--no-mmproj-offload` | – |

This is from reading the code: llama.cpp b12062 and vLLM 0.35.

**llama.cpp** works out at startup how much memory the image model could need, and keeps that free, unless you turn its automatic fitting off, as we do here. It also limits an image to what fits in one processing step (`-ub`, 512 tokens by default). That avoids Gemma's bigger buffers, but large images lose detail. With `-ub 2048`, which we use on this machine, it reads the full image.

**vLLM** can already read model weights from RAM, and you can point that at the image model, so `ram` isn't a new idea. We wanted it as one simple setting. vLLM also tries out test images at startup to see how much memory they need, and sets that aside.

```chart
kind: ranked
title: Writing speed with image support on, no image sent
note: tok/s, Gemma 4 31B QAT UD-Q4_K_XL with its MTP drafter, 1 user, greedy, 300 tokens. llama.cpp b12062.
unit: none
order: as written
series: legion | Legion, ram | | 1
series: llama | llama.cpp | | 8
panel: 341 tokens | none | 0 | 130
legion | 119
llama | 105
panel: 8.4K tokens | none | 0 | 130
legion | 105
llama | 76
panel: 17K tokens | none | 0 | 130
legion | 101
llama | 79
panel: 38K tokens | none | 0 | 130
legion | 95
llama | 56
hardware: IBM AC922, 2x Tesla V100 SXM2 16 GB
cli-fold: #cli Serve command
cli Legion: legion serve --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf --mmproj mmproj-F16.gguf --mmproj-mode ram \
  --device cuda --tp 2 --max-seqs 4 --ctx-size 262144 \
  --spec mtp --spec-draft mtp-gemma-4-31B-it.gguf --spec-k 3 \
  --spec-gate-cost-model off --spec-max-rows 63 --meta-co-init
cli llama.cpp: llama-server -m gemma-4-31B-it-qat-UD-Q4_K_XL.gguf --mmproj mmproj-F16.gguf \
  -md mtp-gemma-4-31B-it.gguf --spec-type draft-mtp --spec-draft-n-max 3 \
  -ngl 99 -sm tensor -np 4 -kvu -c 262144 -fa on -ctk f16 -ctv q8_0 -ub 2048 -b 2048
```

Images are closer. llama.cpp is a bit faster at large ones once it's warm:

| Request to answer, thinking off | Legion, `ram` | llama.cpp |
|---|--:|--:|
| Small image, first after the start | 0.6 s | 2.8 s |
| Small image, a new one | 0.4 s | 0.6 s |
| Largest image, first after the start | 3.9 s | 3.9 s |
| Largest image, a new one | 3.9 s | 3.6 s |
| Three of the largest at once | 11.6 s | 10.4 s |

llama.cpp doesn't lose speed when image support is on: its text-only numbers are the same.

The two setups aren't identical: llama.cpp's four chats share one context of 262,144 tokens, while Legion gives each chat its own. llama.cpp's `--no-mmproj-offload` crashed on these V100s, so there's no number for it.

There are no vLLM numbers here, because we haven't run vLLM on this machine.

## Try it

```sh
legion serve \
  --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf \
  --mmproj mmproj-F16.gguf \
  --mmproj-mode ram \
  --device cuda --tp 2
```

Leave `--mmproj-mode` out and you get `swap`. The bigger buffers were only a problem with the larger Gemma 4 models. Other models get back the space their image model took.
