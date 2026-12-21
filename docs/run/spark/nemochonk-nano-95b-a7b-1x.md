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

One round of the standard client (2026-12-21): 1 user 34.2 tok/s, 4 users 83.8, 16 users 124.2; prefill 1,044 /
921 tok/s at 4,222 / 16,826 tokens (the benchmark's 8K and 32K prompts; this tokenizer makes about half as many
tokens of them). The full-context prompt (260K tokens, `--ctx-size 262144`) did not finish in 18 minutes.

Without `--ctx-size` the context is 262,144 tokens (the GGUF says 1M); a larger `--ctx-size` is not tested. Up to the indexer's 2,048 positions every step runs
the paged attention kernels; a step with a longer sequence gathers its keys and runs dense attention with the
indexer's top-k mask (the same result as the sparse attention, more work), in prompt steps small enough that
its scores fit (1,024 tokens at `--ctx-size 65536`, 256 at 262144; `--max-batch-tokens` chooses).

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
OpenAI's other levels map to the nearest (`none` and `minimal` to `low`, `medium` to `high`, `xhigh` to `max`).

```json
{"messages": [...], "reasoning_effort": "low"}
```

Not yet: images (`mmproj-F16.gguf`).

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

## What each flag does

- `--max-seqs` (`16`): How many requests are decoded at once (continuous batching). Set to the highest concurrency the benchmark uses.
- `--ctx-size` (`65536`): Maximum tokens per sequence (prompt plus output). Longer contexts take smaller prompt steps (see above).
- `--prefix-cache-states` (`0`): Saved recurrent states for prefix caching; `0` turns prefix caching off. Measurement only, so repeated benchmark prompts are not answered from the cache. Drop it for normal use.
- `--spec mtp`, `--spec-draft`: Speculative decoding with the MTP head file.
- `-fa on`, `-np 16`, `-c 262144`, `-kvu` (llama.cpp): flash attention, 16 sequences sharing one unified 262,144-token cache.
