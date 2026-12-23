# Tensor parallelism

With tensor parallelism, several GPUs work on every layer at the same time: each holds a share of the layer's
attention heads and FFN rows, and they add their results after the attention and after the FFN. With a layer split
(`--gpus N`) each GPU holds whole layers, so one user's token goes through the GPUs one after the other.

| You have | Flag |
|---|---|
| GPUs in one machine | `--tp 2` |
| Two pairs of GPUs in one machine | `--tp 2 --tp-replicas 2`: one copy of the model per pair |
| Several machines with one GPU each | `--tp-rank` and `--tp-peers` |

## Which models

| Model | One machine (`--tp`) | Several machines (`--tp-rank`) | Drafting with `--tp` |
|---|---|---|---|
| Gemma 4 31B | yes | yes | MTP |
| Qwen3.8-27B and other dense Qwen3.5+ GGUFs | yes, 2 GPUs | yes | MTP |
| Qwen3.8-Flash-Next | GGUF, 2 GPUs | yes | MTP |
| GLM-5.3-Flash | no | yes | - |
| DeepSeek-V4.1-Flash | no | yes | - |
| Qwen4-35B-A3B | GGUF, 2 GPUs | not tested | MTP |
| NemoChonk-Nano-95B-A7B | yes, 2 GPUs | no | MTP, DFlash |
| Muse Glimmer 1.5 30B | yes, 2 GPUs | no | DFlash 2 |
| Small Gemma 4 (E2B, E4B) and the 26B MoE | no | no | - |

Over several machines the drafters are MTP, DFlash and DSpark. A model that isn't supported stops at load with an
error; use `--gpus N` for it.

## One machine

```sh
legion serve --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf --device cuda --tp 2
```

- **Use GPUs with a fast link between them.** On an AC922 that is one NVLink pair, GPUs 0,1 or 2,3
  (`CUDA_VISIBLE_DEVICES=2,3`).
- **`--tp-replicas 2`** runs a second copy on the other pair, in the same server. It helps with many users; one user
  is as fast as with one copy.
- **Not together with** `--gpus`, `--layer-split`, or a drafter model (`--spec draft`, `eagle3`, `dflash`, `dspark`).
  Muse Glimmer does take its DFlash 2 drafter.
  NemoChonk takes `dflash`, which then runs on the first GPU.
- **`--tp-per-gpu`** runs each GPU as a rank of its own. Dense Qwen3.5+, Muse Glimmer,
  NemoChonk and qwen4exp always do. Gemma 4 offers both modes.
- Qwen4-35B-A3B and Qwen3.8-Flash-Next use one pair without replicas. Each rank keeps the
  n-gram table on the host and can cache its own expert rows. The sums can change rounding.

Two V100 SXM2 16 GB on one NVLink pair, one user, with a drafter (MTP; DFlash 2 for Muse):

| Model | Layer split | `--tp 2` |
|---|--:|--:|
| Qwen3.8-27B UD-Q4_K_XL | 69 tok/s | 92 tok/s |
| Muse Glimmer 1.5 30B UD-Q4_K_XL | 54-56 tok/s | [80 tok/s](run/ac922/muse-glimmer-15-ud-q4-k-xl-2x.md) |

[NemoChonk-Nano-95B-A7B](run/ac922/nemochonk-nano-95b-a7b-2x.md) UD-Q4_K_XL on one pair, no drafting:

| | Layer split | `--tp 2` |
|---|--:|--:|
| 1 user | 62 tok/s | 72 tok/s |
| 16 users | 200 tok/s | 241 tok/s |
| Prefill, 7.2K prompt | 1,310 tok/s | 1,288 tok/s |
| Prefill, 242K prompt | 1,763 tok/s | 1,197 tok/s |

Keep the layer split for it when prompts are long.

Gemma 4 31B on two pairs, 16 users, no drafting: 111 tok/s with one copy, 228 with `--tp-replicas 2`.

## A planned split (experimental)

`--tp-plan` works out the cuts from the model's own description, for any of the models below:

- **`--tp-plan check`** prints what each GPU gets, the bytes and the sums, and exits. It reads headers only.
- **`--tp-plan run`** serves from that plan. Every graph is checked before it runs: a part that is never summed, or
  summed twice, stops the request with an error.

| Model | GPUs in one machine | Several machines |
|---|---|---|
| Dense Qwen3.5+, Muse Glimmer, Gemma 4 31B and 26B MoE (GGUF) | 2 to 8, where the heads divide | 2 to 8 |
| NemoChonk, Qwen4-35B-A3B, Qwen3.8-Flash-Next (GGUF) | 2 | 2 |
| Qwen3.8-27B NVFP4, Qwen3.8-Flash-Next NVFP4 (safetensors) | 2 | 2 |

Give every machine the same plan mode, files and binary. MTP drafts at any count, DFlash with two GPUs only. The faster
network options (`--tp-moe-ep`, `--tp-seq-par`, `--tp-overlap`, `--tp-head-split`, `--tp-draft-split`) don't combine with a plan.

## Several machines

Start one server per machine, with the same model and flags and its own rank. Rank 0 answers requests:

Machine 0:

```sh
legion serve --model M --device cuda --tp-rank 0 --tp-peers IP0:PORT,IP1:PORT
```

Machine 1:

```sh
legion serve --model M --device cuda --tp-rank 1 --tp-peers IP0:PORT,IP1:PORT
```

RDMA is used when both ends have it (`--tp-transport`). Tested commands for two DGX Sparks:

- [Qwen3.8-Flash-Next NVFP4](run/spark/qwen38-flash-next-nvfp4-2x-tp.md) and
  [UD-Q4_K_XL](run/spark/qwen38-flash-next-ud-q4-k-xl-2x-tp.md)
- [Qwen3.8-27B NVFP4](run/spark/qwen38-27b-nvfp4-2x-tp.md)
- [Gemma 4 31B NVFP4](run/spark/gemma-4-31b-nvfp4-2x-tp.md) and
  [QAT UD-Q4_K_XL](run/spark/gemma-4-31b-qat-ud-q4-k-xl-2x-tp.md)

## Good to know

- **It helps dense models most.** In a MoE model a token reads few weights, so the exchanges between the GPUs can eat
  what the split saves.
- **Greedy text can differ in places** from a layer split: the partial results are added in another order.
- Every `--tp*` flag is explained in `legion serve --help`.
