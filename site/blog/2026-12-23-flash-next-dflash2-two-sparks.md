---
title: Qwen3.8-Flash-Next NVFP4 on two DGX Sparks: Legion now runs DFlash 2, and vLLM is still ahead in most cells
time: 2026-12-23T11:41Z
description: Legion runs Inco AI's DFlash 2 drafter for Qwen3.8-Flash-Next NVFP4 on one or two DGX Sparks. One user on code goes from 66.5 to 120.3 tok/s, or 142.5 with 8-bit copies; WeCodePixels' vLLM recipe does 158.7 on the same two machines.
prs: 601
tags: dgx-spark, sm120, qwen3.8-flash-next
---
Legion now runs [Inco AI's DFlash 2 drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) for Qwen3.8-Flash-Next NVFP4, on one DGX Spark or two ([#601](https://github.com/eelgaev/Legion/pull/601)). On two Sparks, one user writing code gets 120.3 tok/s, compared to 66.5 with our documented MTP command. We also ran [WeCodePixels' vLLM recipe](https://github.com/WeCodePixels/qwen38-flash-next-dual-spark), which uses the same drafter, on the same two Sparks. vLLM reaches 158.7 tok/s there. Our fastest setting is ahead in 2 of the 12 cells we measured, and vLLM in the other 10.

A drafter is a small model that proposes the next few tokens, and the big model then checks them all in one step. DFlash 2 proposes a whole block in one pass. Qwen3.8-Flash-Next also has a drafter of its own, the MTP head, which proposes one token at a time.

## One user

```chart
kind: ranked
title: One user: DFlash 2 passes our MTP command, vLLM stays ahead of both
note: Decode tok/s, greedy. Prose and code are the vLLM recipe's own test: thinking off, 400 tokens per request, median of 3 rounds. The fixed prompts are our 8 test prompts, half of them with thinking, median request.
note: One server start per Legion row, two for vLLM, so a few percent is noise. The MTP value on the fixed prompts is from 2026-12-11, everything else from 2026-12-23.
unit: none
order: as written
series: p | Legion, no drafting | | 8
series: m | Legion, MTP | Legion, MTP, 2 drafts fixed (the documented command) | 4
series: a | Legion, MTP adaptive | Legion, MTP, Legion chooses the depth | 3
series: d | Legion, DFlash 2 | | 1
series: f | Legion, DFlash 2 + 8-bit | Legion, DFlash 2 with 8-bit copies of the weights | 5
series: v | vLLM 0.35 recipe | WeCodePixels' vLLM 0.35.0 recipe, DFlash 2 | 2
panel: Prose | none | 0 | 160
p | 29.6
m | 57.7
a | 68.5
d | 70.4
f | 85.7
v | 93.4
panel: Code | none | 0 | 160
p | 29.7
m | 66.5
a | 107.8
d | 120.3
f | 142.5
v | 158.7
panel: Fixed prompts | none | 0 | 160
p | 29.5
m | 53.5
a | 61.5
d | 55.9
f | 73.7
v | 77.2
hardware: 2x DGX Spark (GB10) 128GB, one QSFP cable
cli-fold: #cli Serve commands, one per row
cli Legion, DFlash 2: legion serve --model Qwen3.8-Flash-Next-NVFP4 --device cuda \
  --max-seqs 16 --ctx-size 262144 --kv-cache-tokens 262144 --prefix-cache-states 0 \
  --max-batch-tokens 4608 --prefill-even --warmup-prompt 13824 \
  --tp-wire bf16 --tp-seq-par 1024 --tp-profile 1 --gdn-mma \
  --spec dflash --spec-draft Qwen3.8-Flash-Next-DFlash2 \
  --spec-draft-weights q8_0 --spec-draft-lm-head q4 \
  --spec-gate-cost-model off --tp-draft-split \
  --tp-moe-ep --prefill-slots 16 --tp-rails 2 --tp-head-split \
  --tp-commit-in-verify-min-seqs 8 \
  --tp-rank 0 --tp-peers <rank0>:7677,<rank1>:7677
cli Legion, DFlash 2 + 8-bit: legion serve --model Qwen3.8-Flash-Next-NVFP4 --device cuda \
  --max-seqs 16 --ctx-size 262144 --kv-cache-tokens 262144 --prefix-cache-states 0 \
  --max-batch-tokens 4608 --prefill-even --warmup-prompt 13824 \
  --tp-wire bf16 --tp-seq-par 1024 --tp-profile 1 --gdn-mma \
  --spec dflash --spec-draft Qwen3.8-Flash-Next-DFlash2 \
  --spec-draft-weights q8_0 --spec-draft-lm-head q4 \
  --spec-gate-cost-model off --tp-draft-split \
  --tp-moe-ep --prefill-slots 16 --tp-rails 2 --tp-head-split \
  --tp-commit-in-verify-min-seqs 8 \
  --dense-fp8 --dense-fp8-prompt --hc-fp8 --head-fp8 \
  --fp8-small-batch-gemv --fp8-sliced-k --nvfp4-mm legion \
  --tp-rank 0 --tp-peers <rank0>:7677,<rank1>:7677
cli Legion, MTP: legion serve --model Qwen3.8-Flash-Next-NVFP4 --device cuda \
  --max-seqs 16 --ctx-size 262144 --kv-cache-tokens 262144 --prefix-cache-states 0 \
  --max-batch-tokens 4608 --prefill-even --warmup-prompt 13824 \
  --tp-wire bf16 --tp-seq-par 1024 --tp-profile 1 --gdn-mma \
  --spec mtp --spec-draft-vocab 65536 --spec-k 2 --spec-fixed \
  --tp-mtp-chain --tp-mtp-local-rows \
  --tp-moe-ep --prefill-slots 16 --tp-rails 2 --tp-head-split \
  --tp-commit-in-verify-min-seqs 8 \
  --tp-rank 0 --tp-peers <rank0>:7677,<rank1>:7677
cli Legion, MTP adaptive: legion serve --model Qwen3.8-Flash-Next-NVFP4 --device cuda \
  --max-seqs 16 --ctx-size 262144 --kv-cache-tokens 262144 --prefix-cache-states 0 \
  --max-batch-tokens 4608 --prefill-even --warmup-prompt 13824 \
  --tp-wire bf16 --tp-seq-par 1024 --tp-profile 1 --gdn-mma \
  --spec mtp --spec-draft-vocab 65536 --spec-gate-cost-model off \
  --tp-mtp-chain --tp-mtp-local-rows \
  --tp-moe-ep --prefill-slots 16 --tp-rails 2 --tp-head-split \
  --tp-commit-in-verify-min-seqs 8 \
  --tp-rank 0 --tp-peers <rank0>:7677,<rank1>:7677
cli Legion, no drafting: legion serve --model Qwen3.8-Flash-Next-NVFP4 --device cuda \
  --max-seqs 16 --ctx-size 262144 --kv-cache-tokens 262144 --prefix-cache-states 0 \
  --max-batch-tokens 4608 --prefill-even --warmup-prompt 13824 \
  --tp-wire bf16 --tp-seq-par 1024 --tp-profile 1 --gdn-mma \
  --tp-moe-ep --prefill-slots 16 --tp-rails 2 --tp-head-split \
  --tp-commit-in-verify-min-seqs 8 \
  --tp-rank 0 --tp-peers <rank0>:7677,<rank1>:7677
cli vLLM 0.35.0, the recipe: vllm serve Qwen3.8-Flash-Next-NVFP4-FP8dense \
  --max-model-len 262144 --max-num-seqs 16 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.80 --kv-cache-dtype auto \
  --load-format safetensors --safetensors-load-strategy lazy --enable-chunked-prefill --no-enable-prefix-caching \
  --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --chat-template chat-template.jinja --mm-encoder-tp-mode data \
  --enable-expert-parallel --all2all-backend allgather_reducescatter \
  --speculative-config '{"method": "dflash", "model": "Qwen3.8-Flash-Next-DFlash2", "num_speculative_tokens": 6, "draft_lm_head_quantization": "nvfp4"}' \
  --quantization-config '{"targets": {"re:.*_hyper_connection\\.input_mix_weight_(up|down_block_inject)$": "fp8_per_channel"}}' \
  --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --distributed-executor-backend mp --tensor-parallel-size 2 --nnodes 2 --node-rank 0 \
  --master-addr <rank0> --master-port 29501
```

With the checkpoint's own weights, DFlash 2 beats the documented MTP command on every prose and code cell, most of all on code. It doesn't win everywhere, though. On our fixed prompts, MTP with a free choice of depth is faster (61.5 against 55.9 tok/s).

vLLM is 9% faster than our fastest setting on prose, 11% on code and 5% on the fixed prompts.

## Four and sixteen users

```chart
kind: ranked
title: Four and sixteen users: vLLM leads on prose and code, Legion on the fixed prompts at 16
note: Decode tok/s, all users together. Same tests as above; the fixed prompts are the total here, and MTP's are from 2026-12-11. No bar means we didn't run it.
unit: none
order: as written
series: p | Legion, no drafting | | 8
series: m | Legion, MTP | Legion, MTP, 2 drafts fixed (the documented command) | 4
series: a | Legion, MTP adaptive | Legion, MTP, Legion chooses the depth | 3
series: d | Legion, DFlash 2 | | 1
series: f | Legion, DFlash 2 + 8-bit | Legion, DFlash 2 with 8-bit copies of the weights | 5
series: v | vLLM 0.35 recipe | WeCodePixels' vLLM 0.35.0 recipe, DFlash 2 | 2
panel: Prose, 4 users | none | 0 | 300
p | 88.8
m | 149.7
a | 149.2
d | 152.7
f | 169.9
v | 175.4
panel: Code, 4 users | none | 0 | 300
m | 170.8
a | 198.0
d | 249.4
f | 275.3
v | 299.9
panel: Fixed prompts, 4 users | none | 0 | 300
p | 85.3
m | 125.4
d | 126.3
f | 134.5
v | 141.7
panel: Prose, 16 users | none | 0 | 600
p | 236.5
m | 336.4
a | 352.6
d | 363.4
f | 347.4
v | 386.5
panel: Code, 16 users | none | 0 | 600
m | 344.6
a | 413.6
d | 482.1
f | 498.7
v | 584.2
panel: Fixed prompts, 16 users | none | 0 | 600
p | 216.5
m | 265.3
d | 264.8
f | 280.8
v | 252.7
hardware: 2x DGX Spark (GB10) 128GB, one QSFP cable
cli-ref: #cli the serve commands under the first chart
```

At 16 users vLLM is 11% ahead on prose and 17% on code. Legion is 11% ahead on the fixed prompts there. The 8-bit copies don't always help us either: on prose at 16 users they are slower than the weights as shipped (347.4 against 363.4 tok/s).

## Reading the prompt

```chart
kind: ranked
title: Prefill: vLLM's better start wins at 8K and 32K, at 254K the two are about level
note: Prefill tok/s to the first token, one request per size, after a warm-up. MTP at 254K was skipped because a machine ran hot; adaptive MTP wasn't run.
unit: none
order: as written
ghost: vLLM's second server start
series: p | Legion, no drafting | | 8
series: m | Legion, MTP | Legion, MTP, 2 drafts fixed (the documented command) | 4
series: d | Legion, DFlash 2 | | 1
series: f | Legion, DFlash 2 + 8-bit | Legion, DFlash 2 with 8-bit copies of the weights | 5
series: v | vLLM 0.35 recipe | WeCodePixels' vLLM 0.35.0 recipe, DFlash 2 | 2
panel: 8K tokens | none | 0 | 4800
p | 3,742
m | 3,890
d | 3,914
f | 3,820
v | 4,508; ; was 2,708
panel: 32K tokens | none | 0 | 4800
p | 3,516
m | 3,933
d | 3,955
f | 3,841
v | 4,699; ; was 2,913
panel: 254K tokens | none | 0 | 4800
p | 3,470
d | 3,658
f | 3,528
v | 3,463; ; was 3,033
hardware: 2x DGX Spark (GB10) 128GB, one QSFP cable
cli-ref: #cli the serve commands under the first chart
```

vLLM's prefill changed a lot between its two starts. The first gave 4,508 / 4,699 / 3,463 tok/s at 8K / 32K / 254K, the second 2,708 / 2,913 / 3,033, with the same command and about the same decode speed. We don't know why. The bars and the count of cells use the better start. Against the second one, Legion would be ahead at all three lengths. On the 254K prompt our 2% lead over vLLM's better start is one request each, so call it a tie.

## A free gain for MTP

Our documented MTP command always drafts two tokens. If Legion may choose the depth itself, from the step times it measures, it goes deeper where the text is easy to predict:

```chart
title: MTP on two Sparks: always 2 drafts, or Legion chooses
note: Decode tok/s, total at 4 and 16 users. Same tests as above, one server start each. The "2 drafts" value on the fixed prompts is from 2026-12-11.
max: row
series: 2 drafts, fixed | Legion chooses
1 user | prose | 57.7 | 68.5 (+19%)
1 user | code | 66.5 | 107.8 (+62%)
1 user | fixed prompts | 53.5 | 61.5 (+15%)
4 users | prose | 149.7 | 149.2 (0%)
4 users | code | 170.8 | 198.0 (+16%)
16 users | prose | 336.4 | 352.6 (+5%)
16 users | code | 344.6 | 413.6 (+20%)
hardware: 2x DGX Spark (GB10) 128GB, one QSFP cable
cli Legion, MTP: legion serve --model Qwen3.8-Flash-Next-NVFP4 --device cuda \
  --max-seqs 16 --ctx-size 262144 --kv-cache-tokens 262144 --prefix-cache-states 0 \
  --max-batch-tokens 4608 --prefill-even --warmup-prompt 13824 \
  --tp-wire bf16 --tp-seq-par 1024 --tp-profile 1 --gdn-mma \
  --spec mtp --spec-draft-vocab 65536 --spec-k 2 --spec-fixed \
  --tp-mtp-chain --tp-mtp-local-rows \
  --tp-moe-ep --prefill-slots 16 --tp-rails 2 --tp-head-split \
  --tp-commit-in-verify-min-seqs 8 \
  --tp-rank 0 --tp-peers <rank0>:7677,<rank1>:7677
cli Legion, MTP adaptive: legion serve --model Qwen3.8-Flash-Next-NVFP4 --device cuda \
  --max-seqs 16 --ctx-size 262144 --kv-cache-tokens 262144 --prefix-cache-states 0 \
  --max-batch-tokens 4608 --prefill-even --warmup-prompt 13824 \
  --tp-wire bf16 --tp-seq-par 1024 --tp-profile 1 --gdn-mma \
  --spec mtp --spec-draft-vocab 65536 --spec-gate-cost-model off \
  --tp-mtp-chain --tp-mtp-local-rows \
  --tp-moe-ep --prefill-slots 16 --tp-rails 2 --tp-head-split \
  --tp-commit-in-verify-min-seqs 8 \
  --tp-rank 0 --tp-peers <rank0>:7677,<rank1>:7677
```

It needs no extra files and no 8-bit copies, and every draft is still checked by the full model. In the command, `--spec-gate-cost-model off` takes the place of `--spec-k 2 --spec-fixed`. We haven't measured prefill with it.

## What was missing

- **What the drafter reads.** Inco's drafter looks at the big model's state after a few chosen layers, averaged over its four residual streams. Legion only knew the variant that RadixArk's Qwen4-35B-A3B drafter uses, which is the input of the next layer. Now it picks the right one from the drafter's config. Inco's own SGLang patch and [vllm#66787](https://github.com/vllm-project/vllm/pull/66787) by mercant1982, which the vLLM recipe uses, read the same place.
- **Drafting on two machines.** Both Sparks now share the drafter's work. That saves about 2 ms per round for one user.
- **Faster 8-bit kernels.** The kernel for the hyper-connection mixers takes 43 instead of 71 microseconds at 7 rows, with the same bits as before.

On a single Spark, DFlash 2 isn't worth it yet. In one run each on the fixed prompts it did 38.6 / 81.5 / 161.4 tok/s at 1 / 4 / 16 users, and MTP with a free depth did 38.6 / 88.7 / 175.9.

## The 8-bit copies

The fastest Legion rows read 8-bit copies of weights that the checkpoint stores in BF16: the dense projections, the hyper-connection mixers and the output head. The vLLM recipe also runs 8-bit dense projections and mixers, so that row is the fairer comparison with it. The copies change the output, so they are off by default.

**We don't know yet whether they make the answers worse.** That test is still running, and we'll add the result here. Until then, treat the 8-bit rows as a speed result only.

The plain DFlash 2 rows use smaller copies too, but only for drafting: the drafter in 8 bits, and a 4-bit copy of the output head to score the drafts. The big model's own weights stay as shipped there.

## What is left

For one user on code, a round of drafting and checking takes Legion 47 ms and brings 6.8 tokens. From vLLM's speed we get about 40 ms for 6.3 tokens. In our profile the biggest part is the routed experts, followed by the dense projections, and then the mixers, which each Spark has to run in full. After that comes waiting for the Spark that has more experts to finish. vLLM was not profiled, so this shows where Legion's time goes, not a measured difference.

## How to run it

DFlash 2 for this model isn't in Legion's main branch yet: [#601](https://github.com/eelgaev/Legion/pull/601) is in review, so build that branch to try it. The MTP commands work on main today.

The full commands are under the first chart, for the first Spark; the second runs the same with `--tp-rank 1`. Each Spark needs the model and the drafter (1.2 GB). We turned prefix caching off for the test, so leave out `--prefix-cache-states 0` for normal use. Images with the drafter and sampling above temperature 0 aren't tested yet.

Our vLLM setup differs from the recipe in two ways: prefix caching is off, and its RDMA sums are pinned to one of the port's two network devices, because only that one has an address here. The recipe reproduces well. Its authors report 97 / 185 / 393 tok/s on prose and 159 / 326 / 588 on code at 1 / 4 / 16 users, and we got 93 / 175 / 387 and 159 / 300 / 584.

Thanks to Inco AI for the drafter, to WeCodePixels for the recipe, to MiaAI-Lab, whose [own recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks) it builds on and whose [sparkDash](https://github.com/MiaAI-Lab/sparkDash) test the prose and code numbers use, and to the vLLM project and the authors of the patches in the recipe: mercant1982, kirillbilchenko, yeh-sudo and peakcrosser7.
