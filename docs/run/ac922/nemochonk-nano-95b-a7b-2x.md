# NemoChonk-Nano-95B-A7B-Preview UD-Q4_K_XL: IBM AC922 2x V100 SXM2 16 GB

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

The model and its files are described on the [DGX Spark page](../spark/nemochonk-nano-95b-a7b-1x.md). Two GPUs of
one NVLink pair, the layers split between them (`--gpus 2`), the process bound to their NUMA node; the experts
stay in host memory and the GPUs cache the ones in use (`--experts cache`).

```sh
legion serve \
  --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --port 8090 \
  --device cuda \
  --gpus 2 \
  --experts cache \
  --max-seqs 16 \
  --ctx-size 65536 \
  --prefix-cache-states 0
```

One round of the standard client (2026-12-21): 1 user 55.6-56.4 tok/s (the three chats; 42.8 for llama-benchy's
random tokens), 4 users 80.6, 16 users 74.1; prefill 1,143 / 1,608 / 1,722 tok/s at 4,222 / 16,826 / 260,064
tokens (the last at `--ctx-size 262144`). Prefill is the prompt's tokens over the request's time: the
benchmark's one-token answer is a control token the stream does not show, so it has no first-token time.

## Tensor parallelism (`--tp 2`)

Both GPUs work on every layer instead of half the layers each ([how it works](../../tensor-parallelism.md)). Same
command with `--tp 2` in place of `--gpus 2`:

```sh
legion serve \
  --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --port 8090 \
  --device cuda \
  --tp 2 \
  --experts cache \
  --max-seqs 16 \
  --ctx-size 65536 \
  --prefix-cache-states 0
```

One round each (2026-12-23), tok/s:

| | `--gpus 2` | `--tp 2` |
|---|--:|--:|
| 1 user | 62.0 | 72.0 |
| 4 users | 174.0 | 200.1 |
| 16 users | 200.3 | 240.8 |
| 1 user, MTP | 77.6 | 84.5 |
| 4 users, MTP | 165.7 | 191.3 |
| 16 users, MTP | 185.2 | 223.4 |
| 1 user behind an 11K prompt | 62.0 | 69.9 |
| 4 users behind ~10K prompts | 149.3 | 177.1 |
| prefill, 1.6K prompt | 630 | 1,023 |
| prefill, 7.2K prompt | 1,310 | 1,288 |
| prefill, 33K prompt | 1,783 | 1,357 |
| prefill, 242K prompt (`--ctx-size 262144`) | 1,763 | 1,197 |

Use `--tp 2` for chats and many users with prompts up to about 8K tokens. For long prompts keep `--gpus 2`: a 242K
prompt reads in 137 s there and in 202 s with `--tp 2`. On a V100 most of a routed expert's cost in a prompt step is
launching its kernels, which doesn't shrink when each GPU computes half of its rows.
[`--tp-prefill experts`](../../tensor-parallelism.md#long-prompts---tp-prefill-experts) shares the experts out whole in
long prompts instead.

The MTP rows add `--spec mtp --spec-draft mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`. A
[control vector](../../serving.md#control-vectors) works with `--tp 2`, with or without drafting. DFlash 2 (below) works with
`--tp 2` too, but it's slower than no drafting there: 58.2 / 95.0 / 119.1 tok/s at 1 / 4 / 16 users.

## Images

Add `--mmproj mmproj-F16.gguf --mmproj-mode ram` (the file in the same Hugging Face repo) and requests may carry
images, also with `--tp 2`, drafting and a control vector. With `ram` the vision tower's weights stay in host
memory, read over NVLink, and with `--tp 2` the expert cache keeps the size it has without a tower.

## DFlash 2

TensorFold's drafter ([DGX Spark page](../spark/nemochonk-nano-95b-a7b-1x.md#dflash-2)), with Q8_0 copies of its
matrices: on the V100 its BF16 matrices make a draft pass take about as long as a decode step.

```sh
legion serve \
  --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --port 8090 \
  --device cuda \
  --gpus 2 \
  --experts cache \
  --max-seqs 16 \
  --ctx-size 65536 \
  --prefix-cache-states 0 \
  --spec dflash \
  --spec-draft NemoChonk-Nano-95B-A7B-DFlash2 \
  --spec-draft-weights q8_0 \
  --spec-k 3 \
  --keep-vram-free 2G
```

Same client (2026-12-21): 1 user 52.3-61.0 tok/s (40.3 for llama-benchy), 4 users 57.4, 16 users 61.6; prefill
1,194 / 1,663 / 1,538 tok/s. 1.81 tokens per verify step over the run. Six greedy chats at `reasoning_effort` low
and `--deterministic` (2 chat, 2 code, 2 Hebrew): 56.1 tok/s (45.4-69.7), 1.90 tokens per verify step; with
`--max-seqs 4 --ctx-size 16384`, which leaves the expert cache more VRAM, 62.9 tok/s (53.1-77.7; 56.3 without
drafting), 2.02 tokens per step (chat 1.85 / 2.03, code 2.21 / 1.95, Hebrew 1.65 / 2.45).

`--keep-vram-free 2G` leaves room for the drafter's draft passes over 16 sequences: the expert cache does not
count them yet, and without it the first 16-user round runs out of VRAM. A verify step of four rows costs about
1.5 decode steps here, so at about two tokens a step drafting gains little at one user and loses at 4 and 16.

## What each flag does

- `--gpus` (`2`): Splits the layers over this many GPUs, one pipeline stage each.
- `--tp` (`2`): Both GPUs run every layer, each with half of the heads and half of every routed expert's rows.
- `--experts` (`cache`): The routed experts stay in host memory; each GPU keeps the ones in use in VRAM.
- `--max-seqs` (`16`): How many requests are decoded at once (continuous batching). Set to the highest concurrency the benchmark uses.
- `--ctx-size` (`65536`): Maximum tokens per sequence (prompt plus output).
- `--prefix-cache-states` (`0`): Saved recurrent states for prefix caching; `0` turns prefix caching off. Measurement only, so repeated benchmark prompts are not answered from the cache. Drop it for normal use.
- `--mmproj`, `--mmproj-mode` (`ram`): The vision tower, and where its weights are kept.
- `--spec dflash`, `--spec-draft`: Speculative decoding with the DFlash 2 drafter's directory.
- `--spec-draft-weights` (`q8_0`): Q8_0 copies of the drafter's matrices.
- `--spec-k` (`3`): The most tokens drafted per verify step.
- `--keep-vram-free` (`2G`): VRAM left out of the expert cache on each GPU.
