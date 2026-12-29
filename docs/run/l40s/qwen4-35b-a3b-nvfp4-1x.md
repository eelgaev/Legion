# Qwen4-35B-A3B NVFP4 (RadixArk): 1x NVIDIA L40S

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

One L40S 48 GB in a virtual machine (Xeon Gold 6448Y, 56 threads, 126 GB of RAM). `--model` is the downloaded snapshot of
`RadixArk/Qwen4-35B-A3B-NVFP4`. Measured 2026-12-27 next to vLLM 0.36.0, both engines in turns in one session, two starts
each (#1375).

**One command reads and writes faster than vLLM in every measured cell.** Its flags round more than the default command does;
[how much](#what-the-flags-do-to-the-output) is below.

## Legion

```sh
legion serve \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 131072 \
  --kv-cache-tokens 524288 \
  --prefix-cache-states 0 \
  --no-mmproj \
  --ada-prompt-kernels --nvfp4-ada-prefetch \
  --hc-bf16 --hc-moe-fold --hc-fp8 --hc-fp8-mma=3 --head-fp8 \
  --nvfp4-expert-rows-bf16 --shexp-side \
  --dense-int8 --dense-int8-prompt \
  --qsa-attn-half union --qsa-scores-f16 --qsa-pool-pad-steps 64 \
  --gdn-state bf16 --prompt-bf16-mixed \
  --prompt-fold-min 1 --max-batch-tokens 8192 --prefill-chunk 8192 --prompt-step-grid 4096 \
  --prefill-slots 16 --admit-gather-ms 1 --prompt-buffer-reserve
```

## Legion, DFlash 2

The same with `--kv-cache-tokens 294912`, which leaves room for the drafter, and:

```sh
  --spec dflash \
  --spec-draft RadixArk/Qwen4-35B-A3B-Dflash2 \
  --spec-draft-weights q8_0 \
  --spec-draft-vocab-list builtin --spec-draft-vocab-conv on \
  --spec-block-window on \
  --spec-gate-cost-model off \
  --spec-draft-batched-attn \
  --spec-fixed-from 8
```

That pool holds 16 users with 8K prompts, not 16 with 32K.

## vLLM 0.36.0

```sh
vllm serve RadixArk/Qwen4-35B-A3B-NVFP4 --trust-remote-code \
  --max-model-len 131072 --max-num-seqs 16 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.92 --no-enable-prefix-caching \
  --limit-mm-per-prompt.image 0 --limit-mm-per-prompt.video 0 --skip-mm-profiling \
  --reasoning-parser qwen4
```

With drafts: `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`. It refuses DFlash 2 for this model.

## Every run, no drafter

tok/s, each engine's two starts. Reading is all prompts' tokens over the time until the last one is read; writing is the sum
over the users while all of them write. "Gap" compares the medians, the last column Legion's worse start with vLLM's better one.
vLLM was warmed up first. Not measured without drafts: 4 users with 8K prompts next to vLLM.

The tables are from the build before a rounding fix in the int8 prompt kernel. The build with it read as fast in one start: 17,759 /
18,341 / 18,389 tok/s with 1 / 4 / 16 users at 2K, 19,140 / 17,860 / 17,667 at 8K, 17,979 / 16,832 / 16,641 at 32K, 16,916 at 123K.

| | Legion | vLLM 0.36.0 | gap (median) | worst Legion / best vLLM |
|---|--:|--:|--:|--:|
| reading, 1 user, 2K | 17734 / 17710 | 16952 / 16913 | +4.7% | +4.5% |
| reading, 4 users, 2K | 18188 / 18171 | 16586 / 16607 | +9.5% | +9.4% |
| reading, 16 users, 2K | 18251 / 18205 | 16261 / 16251 | +12.1% | +12.0% |
| reading, 1 user, 8K | 18875 / 18818 | 16080 / 16090 | +17.2% | +17.0% |
| reading, 16 users, 8K | 17526 / 17459 | 15382 / 15378 | +13.7% | +13.5% |
| reading, 1 user, 32K | 17906 / 17820 | 15567 / 15552 | +14.8% | +14.5% |
| reading, 4 users, 32K | 16776 / 16715 | 15184 / 15175 | +10.3% | +10.1% |
| reading, 16 users, 32K | 16594 / 16590 | 15012 / 15009 | +10.5% | +10.5% |
| reading, 1 user, 123K | 17037 / 16984 | 15087 / 15147 | +12.5% | +12.1% |
| writing, 1 user | 155.2 / 155.1 | 103.9 / 104.4 | +49.0% | +48.6% |
| writing, 4 users | 377.0 / 377.6 | 321.6 / 322.1 | +17.2% | +17.0% |
| writing, 16 users | 853.3 / 873.4 | 779.7 / 775.0 | +11.1% | +9.4% |
| writing after 2K, 4 users | 361.2 / 360.9 | 327.0 / 327.5 | +10.3% | +10.2% |
| writing after 2K, 16 users | 804.7 / 800.7 | 746.7 / 755.8 | +6.8% | +5.9% |
| writing after 8K, 16 users | 786.0 / 781.2 | 739.2 / 740.2 | +5.9% | +5.5% |
| writing after 32K, 4 users | 347.3 / 348.0 | 322.5 / 322.9 | +7.7% | +7.6% |
| writing after 32K, 16 users | 754.4 / 753.4 | 725.8 / 723.4 | +4.0% | +3.8% |

## Every run, with drafts

Legion with DFlash 2, vLLM with MTP, replies of 384 tokens. "chat" is the median of 8 prompts, one at a time.

| | Legion | vLLM 0.36.0 | gap (median) | worst Legion / best vLLM |
|---|--:|--:|--:|--:|
| reading, 1 user, 2K | 17484 / 17314 | 16560 / 16565 | +5.1% | +4.5% |
| reading, 4 users, 2K | 17892 / 17859 | 16416 / 16419 | +8.9% | +8.8% |
| reading, 16 users, 2K | 17190 / 17160 | 15891 / 15887 | +8.1% | +8.0% |
| reading, 1 user, 8K | 18584 / 18600 | 15651 / 15716 | +18.5% | +18.2% |
| reading, 4 users, 8K | 17006 / 17219 | 15078 / 15205 | +13.0% | +11.8% |
| reading, 16 users, 8K | 16690 / 16756 | 14697 / 14734 | +13.6% | +13.3% |
| reading, 1 user, 32K | 17564 / 17604 | 14946 / 14985 | +17.5% | +17.2% |
| reading, 4 users, 32K | 16339 / 16403 | 14592 / 14644 | +12.0% | +11.6% |
| writing, 1 user | 282.6 / 284.6 | 182.4 / 187.5 | +53.3% | +50.7% |
| writing, 4 users | 551.5 / 550.7 | 486.2 / 482.1 | +13.8% | +13.3% |
| writing, 16 users | 1277.7 / 1283.6 | 1097.0 / 1099.8 | +16.6% | +16.2% |
| writing after 2K, 4 users | 509.9 / 500.3 | 468.5 / 469.6 | +7.7% | +6.5% |
| writing after 2K, 16 users | 1420.7 / 1423.4 | 1196.2 / 1175.6 | +19.9% | +18.8% |
| writing after 8K, 4 users | 510.8 / 484.1 | 459.1 / 479.4 | +6.0% | +1.0% |
| writing after 8K, 16 users | 1420.0 / 1352.0 | 1162.9 / 1175.0 | +18.6% | +15.1% |
| writing after 32K, 4 users | 496.1 / 497.9 | 459.4 / 461.4 | +7.9% | +7.5% |

Not measured with drafts: 16 users with 32K prompts, and 123K prompts.

## What the flags do to the output

Mean KL against the default command (the weights as shipped), next to vLLM's own distance from it:

| | this command | vLLM 0.36.0 |
|---|--:|--:|
| short texts, read as prompts | 0.0164 | 0.0227 |
| long texts, read as prompts | 0.0117 | 0.0148 |
| replies, 132 prompts | 0.0174 ± 0.0015 | 0.0206 ± 0.0021 |
| replies, 132 prompts, DFlash 2 | 0.0151 ± 0.0017 | — |

The two rows for replies are from builds without `--qsa-pool-pad-steps 64`, which keeps the output. No answers were scored on test
questions.

These keep the output too: `--nvfp4-ada-prefetch`, `--hc-moe-fold`, `--prompt-buffer-reserve`. The others move it.
