# Tensor parallelism

With tensor parallelism, several GPUs work on every layer at the same time: each holds a share of the layer's
attention heads and FFN rows, and they add their results after the attention and after the FFN. With a layer split
(`--gpus N`) each GPU holds whole layers, so one user's token goes through the GPUs one after the other.

| You have | Flag |
|---|---|
| GPUs in one machine | `--tp 2` |
| Two pairs of GPUs in one machine | `--tp 2 --tp-replicas 2`: one copy of the model per pair |
| Two pairs and a Qwen3.8-Flash-Next GGUF | `--tp 2 --gpus 4`: half of the layers per pair |
| Several machines with one GPU each | `--tp-rank` and `--tp-peers` |

## Which models

| Model | One machine (`--tp`) | Several machines (`--tp-rank`) | Drafting with `--tp` |
|---|---|---|---|
| Gemma 4 31B | yes | yes | MTP |
| Qwen3.8-27B and other dense Qwen3.5+ GGUFs | yes, 2 GPUs | yes | MTP |
| Qwen3.8-Flash-Next | not tested | yes | - |
| GLM-5.3-Flash | no | yes | - |
| DeepSeek-V4.1-Flash | no | yes | - |
| Qwen4-35B-A3B | yes, 2 GPUs | not tested | MTP |
| NemoChonk-Nano-95B-A7B | yes, 2 GPUs | no | MTP, DFlash |
| Muse Glimmer 1.5 30B | yes, 2 GPUs | no | DFlash |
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
- **`--tp 2 --gpus 4`** (a Qwen3.8-Flash-Next GGUF) is for a model that doesn't fit one pair. GPUs 0,1 have the
  first half of the layers, 2,3 the second, and the GPUs of a pair share every layer of theirs. Nothing is
  summed between the pairs. It takes `--spec mtp`, prefix caching, `--control-vector`, `--tp-prefill tokens` and one
  `--layer-split`, but not `--pipeline-groups`. On four V100 SXM2 16 GB with MTP one user gets 107 tok/s against 89
  on the plain layer split. From about 16 users on, the layer split with `--pipeline-groups 4` writes more (254-261
  against 147 tok/s), and it reads long prompts faster (123K: 7,900 against 6,000 tok/s).
- **Otherwise not together with** `--gpus`, `--layer-split`, or a drafter model (`--spec draft`, `eagle3`, `dflash`, `dspark`).
  NemoChonk takes `dflash`, which then runs on the first GPU, and Muse Glimmer takes it split over both.
- **`--tp-per-gpu`** runs each GPU as a rank of its own. Dense Qwen3.5+ models, NemoChonk,
  Qwen4-35B-A3B and Muse Glimmer always do; for Gemma 4 it's a choice.

Two V100 SXM2 16 GB on one NVLink pair, one user, with a drafter (MTP; DFlash 2 for Muse):

| Model | Layer split | `--tp 2` |
|---|--:|--:|
| Qwen3.8-27B UD-Q4_K_XL | 69 tok/s | 92 tok/s |
| Muse Glimmer 1.5 30B UD-Q4_K_XL | 52 tok/s | [78 tok/s](run/ac922/muse-glimmer-15-ud-q4-k-xl-2x.md) |
| Qwen4-35B-A3B Q4_K_M, `--experts cache` | 114 tok/s | 134 tok/s |

Qwen4-35B-A3B gains with more users too (4 users 205 to 237 tok/s, 16 users 241 to 293), but reads prompts
slower than the layer split. [`--tp-prefill tokens`](#long-prompts---tp-prefill-tokens) makes up most of that.

[NemoChonk-Nano-95B-A7B](run/ac922/nemochonk-nano-95b-a7b-2x.md) UD-Q4_K_XL on one pair, no drafting:

| | Layer split | `--tp 2` |
|---|--:|--:|
| 1 user | 62 tok/s | 72 tok/s |
| 16 users | 200 tok/s | 241 tok/s |
| Prefill, 7.2K prompt | 1,310 tok/s | 1,288 tok/s |
| Prefill, 242K prompt | 1,763 tok/s | 1,197 tok/s |

Long prompts are slower with `--tp 2`. `--tp-prefill` helps there: `experts` for NemoChonk, `tokens` for Qwen4-35B-A3B.
The other one of the two stops at load with an error that names the right model.

### Long prompts: `--tp-prefill experts`

With `--tp 2`, each GPU computes half of every routed expert. In a prompt step most of an expert's cost is the same for
half of it as for all of it, so both GPUs pay it for every expert. With `--tp-prefill experts` they share the experts
out in long prompts: each GPU computes half of the experts, whole. Everything else of a layer is split as before, and
decoding doesn't change.

```sh
legion serve \
  --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --port 8090 \
  --device cuda \
  --tp 2 \
  --tp-prefill experts \
  --experts cache \
  --max-seqs 16 \
  --ctx-size 262144
```

- **Models:** NemoChonk-Nano-95B-A7B with MXFP4 experts (UD-Q4_K_XL), with `--tp 2` and `--experts cache`. Anything
  else stops at load with an error.
- **When it switches:** a prompt with at least 512 tokens still to read (`--long-prompt-tokens`) borrows the expert
  cache. While it does, every step of 128 or more tokens (`--prefill-stage-min-tokens`) computes whole experts, for the
  requests that are decoding in the same step too. Smaller steps, shorter prompts and plain decoding run as without the
  argument.
- **Nothing is handed over** between prompt and reply: KV cache and recurrent states are the ones of `--tp 2`. Prefix
  caching, `--spec mtp` and `--control-vector` work.
- **Memory:** no extra host memory, and no expert cache slots while decoding. While a long prompt is read, the cache
  keeps fewer experts, because the copy buffers have room for both halves of an expert.
- **Replies can differ** from `--tp 2` without it: the prompt's sums are rounded in another order. That's why it's off
  by default.

NemoChonk UD-Q4_K_XL on one pair of V100 SXM2 16 GB, no drafting, tok/s:

| | Layer split | `--tp 2` | `--tp 2 --tp-prefill experts` |
|---|--:|--:|--:|
| Prefill, 8K prompt | 1,314 | 1,304 | 2,064 |
| Prefill, 33K prompt | 1,720 | 1,320 | 2,108 |
| Prefill, 242K prompt | 1,683 | 1,187 | 1,797 |
| Decode, 1 user | 62.6 | 74.4 | 72.8 |
| Decode, 4 users | 174.1 | 196.5 | 192.2 |
| Decode, 16 users | 193.8 | 227.5 | 216.8 |

### Long prompts: `--tp-prefill tokens`

Qwen4-35B-A3B loses its prompt speed elsewhere. With `--tp 2`, some work can't be split by heads or rows, so both GPUs do
all of it: the hyper-connection mixers around every block, and the scores that pick what the sparse attention reads. With
`--tp-prefill tokens` each GPU does that work for half of a prompt step's tokens, and they exchange the results over
NVLink.

```sh
legion serve \
  --model Qwen4-35B-A3B-Q4_K_M.gguf \
  --port 8090 \
  --device cuda \
  --tp 2 \
  --tp-prefill tokens \
  --experts cache \
  --max-seqs 16 \
  --ctx-size 262144
```

- **Models:** Qwen4-35B-A3B with `--tp 2`, on two GPUs with peer access. Anything else stops at load with an error.
- **When it switches:** in every step of 256 or more tokens, for the requests that are decoding in it too. Smaller steps
  run as without the argument.
- **Nothing is handed over** between prompt and reply, and it takes no extra memory. Prefix caching, `--spec mtp` and
  `--control-vector` work.
- **Replies can differ** from `--tp 2` without it: some kernels round differently when a step has fewer columns. That's
  why it's off by default.

Qwen4-35B-A3B Q4_K_M on one pair of V100 SXM2 16 GB, no drafting, tok/s:

| | Layer split | `--tp 2` | `--tp 2 --tp-prefill tokens` |
|---|--:|--:|--:|
| Prefill, 8K prompt | 5,527 | 5,011 | 5,674 |
| Prefill, 32K prompt | 6,471 | 5,232 | 6,025 |
| Prefill, 250K prompt | 6,688 | 4,765 | 5,719 |
| Decode, 1 user | 84 | 104 | 104 |
| Decode, 4 users | 204 | 261 | 261 |

Gemma 4 31B on two pairs, 16 users, no drafting: 111 tok/s with one copy, 228 with `--tp-replicas 2`.

Qwen4-35B-A3B on two pairs with `--tp-replicas 2 --tp-prefill tokens`, 16 users: 757 tok/s without drafting, 730 with
`--spec mtp`. Two 32K prompts at once: 11,800 and 11,500 tok/s. That is what two separate servers, one per pair, do.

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

At startup rank 0 sends the flags that pick the kernels to the other ranks. If one differs, nothing starts and the error
names the flag and both values. Flags only rank 0 acts on, like `--max-batch-tokens`, aren't compared. Two kinds of GPU that pick different kernels by themselves only log a warning.

RDMA is used when both ends have it (`--tp-transport`). For two DGX Sparks, [set up the cable](dgx-spark-cable.md) first.
Tested commands:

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
