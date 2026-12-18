---
title: A night of gains: 38 → 62 tok/s for one user on one Spark
page-title: A night of gains: 38 to 62 tok/s for one user on one Spark
kind: release notes
time: 2026-12-12T17:56Z
description: FP8 copies for NVFP4 checkpoints, a fast opt-in set for Qwen4-35B-A3B on a DGX Spark, grouped expert matmuls on the V100, Gemma 4 31B MTP on the AC922 and the RTX 4090 at full speed.
prs: 388, 390, 397, 396, 387, 391, 392, 400, 393, 398, 389, 394, 399
tags: dgx-spark, ac922, v100, sm70, sm120, sm89, rtx-4090, gemma4, qwen4-35b-a3b
general: true
old-chart-notes: true
---
One night of work on Legion, the night of 11-12 December: FP8 copies of the BF16 weights that NVFP4 checkpoints still read every step, a fast opt-in set for Qwen4-35B-A3B on a DGX Spark, grouped expert matmuls for short prompts on the V100, cheaper draft-depth switches for Gemma 4 31B on the AC922, and the RTX 4090 back to full speed. Every default kept its greedy output byte-identical; the big Spark gains are opt-in flags with a measured quality cost.

<div class="stats">
<div class="stat"><b>+62%</b><span>1 user, Qwen4-35B-A3B NVFP4 on one DGX Spark, fast set</span></div>
<div class="stat"><b>+44-46%</b><span>prefill at 8K and 32K, the same</span></div>
<div class="stat"><b>−36-44%</b><span>time to first token, 0.4-2K prompts, AC922 2x V100</span></div>
<div class="stat"><b>+11%</b><span>1 user, Gemma 4 31B with MTP, AC922 2x V100</span></div>
</div>

## FP8 copies for an NVFP4 checkpoint (`--head-fp8`, `--hc-fp8`)

An NVFP4 checkpoint quantizes the routed experts, but everything else stays BF16: attention, the DeltaNet layers, the shared expert, the hyper-connection mixers and the output head. With one user and 3B active parameters, those BF16 bytes are most of what a decode step reads on a GB10. Legion already had `--dense-fp8`, which makes FP8 copies of the dense projections at load (one scale per row). Two new flags extend it:

- `--head-fp8` ([#388](https://github.com/eelgaev/Legion/pull/388)): an FP8 copy of the BF16 output head for the steps that read the dense copies. With `--dense-fp8 --dense-fp8-prompt`, one user goes from 38.4 to 58.7 tok/s (+53%), 4 users from 113.4 to 143.4 (+26%), and prefill gains 6-13%.
- `--hc-fp8` ([#390](https://github.com/eelgaev/Legion/pull/390)): FP8 copies of the hyper-connection mixers' down and up matrices, for steps of 1-8 tokens. On top of the previous flags: one user 58.0 → 62.3 tok/s (+7.3%), 4 users +4%.

Against the checkpoint as shipped, these four flags cost a mean KL of 0.051 nats at the first token and 0.018 at decode positions (top-1 agreement 92.5% and 100%), and scored 91% on 100 exact-answer tasks (87% as shipped).

## The fast set for Qwen4-35B-A3B NVFP4

Together with the existing prompt-step opt-ins (W4A4 routed experts on the FP4 tensor cores, BF16 hyper-connection streams, BF16 expert rows and the stationary W4A4 GEMMs) the FP8 copies make one command, now in the [run docs](https://github.com/eelgaev/Legion/blob/main/docs/run/spark/qwen4-35b-a3b-nvfp4-1x.md#legion-fast-opt-in-output-moving) ([#397](https://github.com/eelgaev/Legion/pull/397)):

```
  --dense-fp8 --dense-fp8-prompt --head-fp8 --hc-fp8 \
  --hc-bf16 --nvfp4-a4 experts --nvfp4-expert-rows-bf16 \
  --nvfp4-a4-expert-stationary --nvfp4-a4-gateup-stationary
```

```chart
title: Qwen4-35B-A3B NVFP4, one DGX Spark: decode
note: tok/s; as shipped vs the fast set, no drafting, one server per row, the same client.
series: as shipped | fast set
1 user | no drafting, mean of 3 chats | 38.5 | 62.4 (+62%)
4 users | total | 113.2 | 147.8 (+31%)
16 users | total | 273.5 | 290.4 (+6%)
```

```chart
title: Qwen4-35B-A3B NVFP4, one DGX Spark: prefill
note: tok/s to the first token, one prompt each; the same servers.
series: as shipped | fast set
8K prompt | | 4,465 | 6,500 (+46%)
32K prompt | | 4,593 | 6,633 (+44%)
123K prompt | | 4,279 | 5,781 (+35%)
```

With drafting on top, the fast set reaches 79-96 tok/s on the three chats with the checkpoint's MTP head and 79.6-104.3 with RadixArk's DFlash 2 drafter, and 336.9 tok/s at 16 users with MTP. The price: a first-token KL of 0.094 and 0.030 at decode positions, with 88% on the tasks (87% as shipped). Most of the prefill gain, and most of that first-token KL, comes from the W4A4 prompt experts. These are opt-in, so the README rows keep the checkpoint as shipped.

Two exact changes helped the long prompts too. The sparse-attention indexer's prompt passes are now sized by the real depth of the step ([#396](https://github.com/eelgaev/Legion/pull/396)): 123K prefill with the fast set goes from 5,807 to 6,033 tok/s (+3.8%), same bits, and the default gains 0.3-1.2%.

## RTX 4090: a lost fused path, found again

An earlier change to the combine-and-norm step had quietly moved Qwen4-35B-A3B's Q8_0 hyper-connection mixers off Legion's own matvec kernels (1,787 kernels per step instead of about 1,210). [#387](https://github.com/eelgaev/Legion/pull/387) puts them back: the fused kernel now also writes the Q8_1 copy the next matvec reads. Then [#391](https://github.com/eelgaev/Legion/pull/391) fused the MoE tail and its gate into one launch and prefetches the mixer's up weight into L2 on sm_89. Both are bit-exact.

```chart
title: Qwen4-35B-A3B Q5_K_M, one RTX 4090, experts in RAM
note: tok/s, one user, three chats.
series: before | after
1 user, no drafting | \#387 + #391 | 142 | 155.5 (+10%)
1 user, MTP | the docs command | 194 | 205.2 (+6%)
```

The README row for this PC is now 176-224 tok/s for one user with MTP, and prefill 7,482 tok/s at 8K and 7,764 at 32K (was 6,778 and 7,210). On the GB10 the same fix gives the Q5_K_M GGUF +2-3%, and the Spark run command now caps MTP at one draft per step (`--spec-k 1`, [#392](https://github.com/eelgaev/Legion/pull/392)), which this model prefers there:

```chart
title: Qwen4-35B-A3B Q5_K_M GGUF, one DGX Spark, MTP
note: tok/s.
series: before | after
Chats, MTP | \#387 + #392 | 65.2 | 68.7 (+5%)
4 users, MTP | \#392 | 134.8 | 142.3 (+6%)
16 users, MTP | \#392 | 278.7 | 287.2 (+3%)
```

Also exact: the MTP replay windows are now stored at the verify step's own width ([#400](https://github.com/eelgaev/Legion/pull/400)), which takes 2.3% off a 16-user step at the default depth cap of 8.

## AC922: grouped expert matmuls for short prompts (`--expert-grouped`)

On the V100, a prompt step of a few hundred to two thousand tokens launched one expert matmul at a time. The new opt-in `--expert-grouped` ([#393](https://github.com/eelgaev/Legion/pull/393), [#398](https://github.com/eelgaev/Legion/pull/398)) runs each layer's experts as one grouped op with the same per-expert bits, on layers whose experts all sit in VRAM. Same replies, same decode speed, much sooner first token:

```chart
title: Qwen4-35B-A3B Q4_K_M, AC922 with 2x V100
note: Time to first token in seconds, lower is better.
series: default | `--expert-grouped`
364-token prompt | | 0.96 s | 0.61 s (−36%)
956-token prompt | | 1.54 s | 0.90 s (−42%)
1,553-token prompt | | 2.10 s | 1.21 s (−42%)
1,976-token prompt | | 2.50 s | 1.40 s (−44%)
```

## AC922: Gemma 4 31B with MTP under `--meta-co-init`

Gemma 4 31B runs tensor parallel over two V100s with its MTP head. Three exact changes:

- [#389](https://github.com/eelgaev/Legion/pull/389) (default): graph inputs on the meta backend are queued on each GPU's stream instead of a copy and a synchronize per input, so the ~15 inputs of a verify step no longer leave the GPUs idle. +2.1% at one user.
- [#394](https://github.com/eelgaev/Legion/pull/394): with `--meta-co-init` the verify step and the MTP passes alternate without re-initializing their graphs, but the depth policy priced the first steps after a switch as if every step paid it, and drafted shallower. It now prices steady steps: mean accepted length 2.41 → 2.79.
- [#399](https://github.com/eelgaev/Legion/pull/399): one sequence's verify graphs stay filed together, so a depth change finds the next graph ready. +2.5% per request at one user and +2.4-5% at four over #394.

```chart
title: Gemma 4 31B QAT UD-Q4_K_XL + MTP, AC922 with 2x V100
note: tok/s; main without the flag vs these changes with `--meta-co-init`.
series: before | after
1 user | total, #394 + co-init | 85.2 | 94.3 (+11%)
4 users | total, #394 + co-init | 135.1 | 146.1 (+8%)
Chats | \#394 + #399 + co-init | 89.6 | 101.9 (+14%)
1 user, default | \#389 alone | 85 | 86.8 (+2%)
```

`--meta-co-init` costs no prefill (8K: 1,047 vs 1,048 tok/s; 32K: 840 vs 849), and the `--deterministic` hashes are identical with and without it.

## What did not make it

- **Faster expert kernels on the 4090.** A fused gate/up + down kernel was exact but 3-4% slower, L2 prefetch of the down experts gave under 1%, and a faster router hides behind the shared-expert stream. The expert matvecs are memory bound.
- **Lending prompts from 1K tokens on the V100.** It would take a 1,553-token prompt from 1.21 to 0.66 s, but it changes the reply text, so it stays out.
- **W8A8 and W4A8 prompt GEMMs on the GB10.** Neither beat the fast set on speed and quality at once: the grouped GEMMs are bound by their activation reads.

<p class="muted small">All requests at temperature 0 with prefix caching off. The Spark fast-set numbers are one
server per row against the as-shipped rows measured with the same client the day before; the other comparisons
are servers of both builds run back to back on the same machine. How each kind of number is measured is in the
<a href="https://github.com/eelgaev/Legion/blob/main/docs/run/README.md">run docs</a>. Machines: an AC922 (2x V100 SXM2
16 GB, POWER9), a DGX Spark (GB10) and an RTX 4090 PC (Ryzen 9 7950X3D).</p>
