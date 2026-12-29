# Gemma 4 31B QAT UD-Q4_K_XL: IBM AC922 2x V100 SXM2 16 GB

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

Two GPUs of one NVLink pair, the process bound to their NUMA node. MTP k=3:

```sh
legion serve \
  --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf \
  --port 8090 \
  --device cuda \
  --tp 2 \
  --max-seqs 16 \
  --ctx-size 262144 \
  --prefix-cache-states 0 \
  --spec mtp \
  --spec-draft mtp-gemma-4-31B-it.gguf \
  --spec-k 3 \
  --spec-gate-cost-model off \
  --spec-max-rows 63
```

Without a drafter, per-GPU executors:

```sh
legion serve \
  --model gemma-4-31B-it-qat-UD-Q4_K_XL.gguf \
  --port 8090 \
  --device cuda \
  --tp 2 \
  --max-seqs 4 \
  --ctx-size 262144 \
  --prefix-cache-states 0 \
  --tp-per-gpu
```

The README row is the MTP command.

- `--mmproj mmproj-F16.gguf --mmproj-mode ram` (the file in the same Hugging Face repo) lets requests carry images.
  The tower's weights stay in host memory and the first GPU reads them over NVLink, so the chats' history keeps its
  VRAM and text runs at its text-only speed. From request to answer an image of 80 tokens takes 0.6 s, the largest
  (1,120 tokens) 3.9 s, and 0.4 s and 1.1 s when it is sent again. A large image deep in a long
  chat, or read together with other prompts, borrows VRAM from the chats' history and gives it back after its prompt.

- The greedy picks and the norms of steps of up to 64 rows (decode, verify, short prompts) run as Legion kernels
  that spread each row over many blocks, instead of ggml's one block a row: each post-norm with its residual add
  and the pre-norm (or final norm) that follows it in one kernel, in the MTP assistant's draft passes too. Same
  output; on by default for Gemma 4 under `--tp`. `--no-meta-argmax --no-meta-norm-add` keep ggml's kernels.

- In steps of up to 8 rows each GPU runs a layer's Q, K and V projections (and the FFN's gate and up) as one
  launch over one quantization of their shared input, instead of a quantize and a matvec for each. Every
  output is computed as ggml's matvec computes it, so the same output; on by default for Gemma 4 under `--tp`.
  From 2 rows (MTP verify steps) the launch reads its quantized input in a lane order, one 16-byte load per
  column and block instead of four 4-byte ones: ggml's input loads, not the weights, bound a V100 there.
  `--no-meta-group-mv` keeps ggml's launches. A `--gpus 2` layer split does the same (the FFN's gate and up
  from 2 rows); `--no-q8-group` keeps ggml's launches there. The per-GPU executors (`--tp-per-gpu`) keep
  ggml's launches.

- `--max-seqs 16 --ctx-size 262144` gives each of the 16 sequences its own context of up to 262,144 tokens.
  That is 4,194,304 tokens of KV cache in all.
- The cache lives in a KV host tier in pinned memory on the GPUs' NUMA node, backed as the sequences grow.
  Part of the sliding-window rings is in host memory too. The layers the MTP assistant reads in every draft pass
  keep all their rings in VRAM; the other layers keep their first rings there, and a new sequence takes the lowest
  free ring, so the first users read their sliding-window keys from VRAM.
- With `--max-seqs 4` the four slots don't fit in VRAM either, but the VRAM left past the rings does hold
  about 49K tokens (`shared_device_tokens` in the startup log). The slots share it in 4096-token chunks,
  the running sequence first: one user at 32K reads its whole context from VRAM, at 64K three quarters of it.
  A finished (warm) sequence's chunks move to the host tier when a running one needs them.
- llama.cpp's `-np 16 -kvu -c 262144` (see [other engines](../other-engines.md)) is 262,144 tokens in all, shared by its 16 slots.
- Prompt steps copy each sequence's host-tier keys and values into GPU memory once per layer before attention.
  The compute buffers hold the copy of contexts up to `prompt_copy_tokens` in the startup log. A longer prompt
  borrows the rest from the VRAM the chats' history shares, as its context grows, and gives it back after its
  last step (`the chats' history lent GPU memory` in the log). What is not given is read in place.
  `--kv-slot-stage-rows 0` turns the copy off.
- `--spec-gate-cost-model off --spec-max-rows 63` keep MTP drafting at 8 or more users with verify steps of at most 63 rows:
  16 users draft up to 2 tokens each, 12 or fewer up to 3. At 64 rows a V100 runs the quantized matmuls and the LM head
  as cuBLAS F16 GEMMs over F16 copies. Without the two flags drafting stops at 8 users: 16 users decoded 194.8 instead
  of 247.2, 4 users 137.7 instead of 141.1, 1 user and prefill the same. Greedy text at 8 or more users moves with them.
- With `--deterministic` or `--spec-fixed`, all 16 sequences draft, so a verify step asks the LM head for 64 rows.
  A V100 multiplies those over an F16 copy of the head, made 16,384 vocabulary rows (168 MiB) at a time.

With `--max-seqs 4 --ctx-size 40960` prefill was 8K 1,064 / 32K 734.

- Under `--tp` the step's kept graphs on the meta device are initialized again only when their per-device
  tensors are really gone, and then together, so the verify step and the MTP draft passes alternate without
  host work with both GPUs idle (`--meta-co-init`, on by default under `--tp`; `--no-meta-co-init` turns it
  off). `--deterministic` output is the same; without it the cheaper steps change the adaptive draft depth,
  so greedy text moves. 2026-12-22, this command with and without it, two server pairs: chats (3 x 384 tokens)
  101.1 / 101.4 -> 120.4 / 120.6 (+19%); llama-benchy C=1 86.9 / 81.9 -> 89.9 / 97.1, C=4 145.5 / 136.5 ->
  143.6 / 140.5, C=16 150.3 / 151.8 -> 153.5 / 156.7; prefill 8K 1,034-1,063 -> 1,035-1,053, 32K 817-841 ->
  817-847; with `--deterministic`, deterministic client C=4 170.1 -> 176.8, C=16 167.6 -> 168.6, the same
  text and logprobs on all 48 requests. A full-context prompt (260,096 tokens) gave no first token within
  1,080 s on either (~212K tokens done by then).

MTP row: decode from the deterministic client, C=1/4/16, 2 rounds (2026-11-05, before `--meta-co-init` was
the default). The 1-user cell is the range of per-request speeds over both rounds. Prefill: one request per
size; 8K and 32K are the median of four requests over two server runs (2026-12-22), 123K is from 2026-11-05. `--tp-per-gpu`: llama-benchy C=1/4/16 (C=16 queues on the 4
sequences), 3 runs.

## What each flag does

- `--tp` (`2`): Tensor parallelism over this many GPUs in one process: every layer's heads and FFN rows are split, with one all-reduce after attention and one after the FFN. For dense models such as Gemma 4 31B.
- `--max-seqs` (`16`; `4` with `--tp-per-gpu`): How many requests are decoded at once (continuous batching). Set to the highest concurrency the benchmark uses.
- `--ctx-size` (`262144`): Maximum tokens per sequence (prompt plus output). The model's full native context (also the default when the flag is left out). With 16 sequences each one gets a slot of this size, mostly in the KV host tier, backed only as it fills.
- `--prefix-cache-states` (`0`): Saved recurrent states for prefix caching; `0` turns prefix caching off. Measurement only, so repeated benchmark prompts are not answered from the cache. Drop it for normal use.
- `--spec` (`mtp`): Speculative decoding drafter. `mtp` uses the model's own multi-token-prediction head to draft tokens that one verify step then checks, which raises decode speed without changing greedy output.
- `--spec-draft` (`mtp-gemma-4-31B-it.gguf`): The MTP head's weights, for models whose main GGUF does not include it (the `mtp-*.gguf` file in the same Hugging Face repo).
- `--spec-k` (`3`): Maximum draft tokens per sequence and step. The depth policy drafts fewer when drafts do not pay off.
- `--spec-gate-cost-model` (`off`): Past `--spec-max-batch` (8 sequences) the MTP head keeps drafting and its cost model picks the depth, instead of drafting stopping there. Output-moving at 8 or more users.
- `--spec-max-rows` (`63`): The most rows a verify step takes (each sequence's token and its drafts); the depth is lowered at large batches to stay within it. 63 keeps V100 steps below ggml's 64-row cuBLAS path. Output-moving where it lowers the depth.
- `--tp-per-gpu`: With `--tp 2`: runs each GPU as its own rank (own executor, launch thread and CUDA graphs per step shape) instead of one ggml device spanning both; the partial sums are added over NVLink. Faster at higher concurrency.
