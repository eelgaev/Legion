# Muse Glimmer 1.5 30B UD-Q4_K_XL: IBM AC922 2x V100 SXM2 16 GB

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

The model and its files are described on the [DGX Spark page](../spark/muse-glimmer-1x.md). Two GPUs of one NVLink
pair, tensor parallel: each GPU runs half of every layer's heads and FFN rows. The process is bound to the GPUs'
NUMA node. With the model's DFlash 2 drafter, split over the two GPUs too:

```sh
legion serve \
  --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --port 8090 \
  --device cuda \
  --tp 2 \
  --max-seqs 4 \
  --ctx-size 131072 \
  --prefix-cache-states 0 \
  --spec dflash \
  --spec-draft dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --spec-draft-weights q8_0 \
  --paged-verify-split-wmma
```

`--prefix-cache-states 0` is for the benchmark only (it repeats prompts); leave it out for normal use.

| | Decode, 1 user | 4 users | 16 users | ~10K-token chat | Prefill 4.4K | 17K | 260K |
|---|--:|--:|--:|--:|--:|--:|--:|
| `--tp 2`, DFlash 2 | 60-104 | 136-140 | 240-273 | 57 / 73 / 68 | 1,553 | 1,391 | 486 |
| `--tp 2`, no drafter | 55.5-56.5 | 134 | 305 | 48 | 1,480 | 1,341 | not measured |
| `--gpus 2`, DFlash 2 | 41-62 | 99-103 | 231 | 44 / 57 / 50 | 1,426 | 1,320 | 444 |
| `--gpus 2`, no drafter | 40 | 102 | 239 | 35 | 1,502 | 1,390 | not measured |

tok/s; the DFlash 2 rows 2026-12-24, their 260K prefills and the rows without a drafter 2026-12-23. 1 user is the range over 8 prompts (greedy, 256 tokens), 4 and 16 users are totals; the 16-user
runs had `--max-seqs 16`. The ~10K-token chat is three prompts behind one document. The 260K prefill ran with
`--ctx-size 262144`. With 16 users drafting costs more than it saves; for that load leave the drafter out.

- The kernels' sums are taken over two halves, so greedy text differs from the layer split's at near ties: one
  user's 8 test replies all did with `--deterministic`, first after 18-826 characters. Scored on the same texts the
  two agree: KL 0.00016 on average over 2,758 positions, 0.05 at most.
- `--paged-verify-split-wmma` spreads a verify step's attention over the whole GPU. Without it each of a few blocks
  walks the whole context, and at ~5K tokens a 2-row step took 52 ms under `--tp 2`; with it 23 ms at ~10K. The
  attention's bits are the same. On the layer split it costs a few percent with 4 short chats.
- With 4 sequences the server caps a verify step at 63 rows (`--spec-max-rows`, in the startup log): from 64 a V100
  runs the output head over an F16 copy of it, and the 2.5 GiB for that copy would push the sliding-window caches
  into host memory.
- Prefill is about the layer split's: each GPU does half the work, but every layer's sums cross NVLink twice.
- `--spec dspark`, `eagle3` and `draft` are refused under `--tp`; so are `--gpus` and `--layer-split`.
- A [control vector](../../serving.md#control-vectors) works with `--tp 2`, with or without the drafter.

## What each flag does

- `--tp` (`2`): Tensor parallelism over this many GPUs of one machine. For Muse Glimmer each GPU is a rank of its
  own in one process (what `--tp-per-gpu` asks for on Gemma 4).
- `--max-seqs` (`4`): How many requests are decoded at once.
- `--ctx-size` (`131072`): Maximum tokens per sequence (prompt plus output).
- `--spec` (`dflash`), `--spec-draft`: The DFlash 2 drafter from the model's Hugging Face repo. It drafts blocks of
  up to 15 tokens; the depth policy verifies as many as pay on this machine, or none.
- `--spec-draft-weights` (`q8_0`): Q8_0 copies of the drafter's BF16 matrices. A V100 has no BF16 matmul, so as
  stored they are converted to F32 on every draft pass (1.6 ms of its ~5 ms on the GPU).
- `--paged-verify-split-wmma`: See above. V100 and Turing only.
