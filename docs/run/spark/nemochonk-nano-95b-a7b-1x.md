# NemoChonk-Nano-95B-A7B-Preview UD-Q4_K_XL: 1x DGX Spark

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

NemoChonk-Nano-95B-A7B-Preview ("Mistral 5 Nano", `nemochonk`) is a 95B MoE with about 7B active: 40 layers over
three hyper-connection streams, most of them Gated DeltaProduct (recurrent) layers, eight multi-query attention
layers without positions and with a DSA lightning indexer (each token attends to its 2,048 best positions), and a
latent MoE (512 experts, 10 used, plus a shared expert). `--model` is the first of the two
`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-0000N-of-00002.gguf` files from
`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` on Hugging Face (the second is found next to it).

```sh
legion serve \
  --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 65536 \
  --prefix-cache-states 0
```

One round of the standard client (2026-12-21): 1 user 33.9 tok/s, 4 users 85.1, 16 users 131.7; prefill 1,149 /
1,164 / 981 tok/s at 4,222 / 16,826 / 260,064 tokens (the benchmark's 8K, 32K and full-context prompts, the last
at `--ctx-size 262144`; this tokenizer makes about half as many tokens of them).

Without `--ctx-size` the context is 262,144 tokens (the GGUF says 1M); a larger `--ctx-size` is not tested. Up to
the indexer's 2,048 positions every step runs dense paged attention; past them each token attends only to the
2,048 positions its indexer picks, read in place from the KV pool. `--attention gather` instead runs dense
attention with the indexer's top-k mask (the same result, more work), in prompt steps small enough that its
scores fit.

llama.cpp (master `6a72ead81`, 2026-12-20), same file:

```sh
llama-server \
  -m NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --port 8090 \
  --jinja \
  -ngl 99 \
  -fa on \
  -np 16 \
  -c 262144 \
  -kvu
```

Same client: 1 user 36.2 tok/s, 4 users 90.9, 16 users 165.6; prefill 1,076 / 1,084 / 693 tok/s at 4,222 /
16,826 / 260,064 tokens.

## Chat

The chat template is the model's own (the GGUF's `tokenizer.chat_template`, Mistral's `[INST]` format). The model
reasons in `[THINK] ... [/THINK]` first; Legion returns it as `reasoning_content`, the answer as `content` and
`[TOOL_CALLS]NAME[ARGS]{...}` calls as `tool_calls`, streamed or not. How much it reasons is the template's
`reasoning_effort`: `low`, `high` (the template's default) or `max`. A request's `reasoning_effort` goes there;
any other level is a 400. The template has no off, so for `none` Legion sends `low` and closes the reasoning as soon
as it opens ([Thinking off](../../api.md#thinking-off)).

```json
{"messages": [...], "reasoning_effort": "low"}
```

Images: add `--mmproj mmproj-F16.gguf` (the file in the same Hugging Face repo).

## MTP

The model's MTP head ships as a file of its own in the same repository, `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`
(block 40: one attention layer and one MoE layer). `--spec-draft` loads it next to the model; it drafts from the
target's own embeddings and output head, so the file's copies of them are not loaded.

```sh
legion serve \
  --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 65536 \
  --prefix-cache-states 0 \
  --spec mtp \
  --spec-draft mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
```

One round of the standard client (2026-12-21): 1 user 40.6 tok/s (34.2 without MTP), 4 users 85.1, 16 users
123.3 (the adaptive draft depth drafts little there, as fast as without MTP); prefill 1,050 / 915 tok/s at 4,222 /
16,826 tokens, the same. Drafts accepted: 2.2 tokens per verify step at a fixed `--spec-k 3`.

The head attends to every position (no indexer). Like every speculative mode, greedy text matches plain decoding
token for token only as far as a verify step's sums match a one-token step's; the texts part after some tens of
tokens.

## DFlash 2

TensorFold's DFlash 2 drafter for this model,
[`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2)
(BF16 safetensors, five layers, Mistral 5 Ecosystem Open-Weight licence), loads as shipped: `--spec-draft` is its
directory. It reads the target's hidden state after layers 0, 10, 19, 29 and 39 and drafts a block of 16 from the
target's own embeddings and output head.

```sh
legion serve \
  --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 65536 \
  --prefix-cache-states 0 \
  --spec dflash \
  --spec-draft NemoChonk-Nano-95B-A7B-DFlash2 \
  --spec-k 4
```

Six greedy chats at `reasoning_effort` low and `--deterministic` (2026-12-21): 37.1 tok/s at 1 user (29.8-47.3; 33.3
without drafting), 2.11 tokens per verify step (chat 1.84 / 2.21, code 2.21 / 2.09, Hebrew 1.65 / 2.65). Without
`--spec-k` the GB10's default depth drafts the whole block and is slower than no drafting (22 tok/s): most of a
16-token block is rejected.

The drafter's taps are its `block_readout` mode: the hidden state of a layer is what the next layer's attention
reads, its normed read of the three streams. Reading the streams' plain mean, or the output head's read of them,
accepts fewer drafts (2.00 and 1.87).

## What each flag does

- `--max-seqs` (`16`): How many requests are decoded at once (continuous batching). Set to the highest concurrency the benchmark uses.
- `--ctx-size` (`65536`): Maximum tokens per sequence (prompt plus output).
- `--prefix-cache-states` (`0`): Saved recurrent states for prefix caching; `0` turns prefix caching off. Measurement only, so repeated benchmark prompts are not answered from the cache. Drop it for normal use.
- `--spec mtp`, `--spec-draft`: Speculative decoding with the MTP head file.
- `--spec dflash`, `--spec-draft`: Speculative decoding with the DFlash 2 drafter's directory.
- `--spec-k` (`4`): The most tokens drafted per verify step.
- `-fa on`, `-np 16`, `-c 262144`, `-kvu` (llama.cpp): flash attention, 16 sequences sharing one unified 262,144-token cache.
