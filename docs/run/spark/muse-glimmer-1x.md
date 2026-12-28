# Muse Glimmer 1.5 30B UD-Q4_K_XL: 1x DGX Spark

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

Muse Glimmer 1.5 30B (`muse-glimmer`) is a dense 28B model: 52 layers, three sliding-window (2048, RoPE) layers to
one global (NoPE) layer, 2 KV heads, QK norms and a sigmoid gate on the attention output, trained to 1,048,576 tokens
of context. `--model` is `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` from `unsloth/Muse-Glimmer-1.5-30B-GGUF` on Hugging
Face. It has the same graph, tensors and vocabulary as Muse Glimmer 30B (1.0), which runs with the same commands
(its `Muse-Glimmer-30B-UD-Q4_K_XL.gguf` and `dflash-kquant.gguf` from `unsloth/Muse-Glimmer-30B-GGUF`).

```sh
legion serve \
  --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 131072 \
  --prefix-cache-states 0
```

Deterministic client, 128 tokens per request, 2 rounds (2026-12-21): 1 user 13.3 tok/s on every prompt, 4 users 49.0, 16 users 137.5 (decode per request 10.8 tok/s; the 1.5 template's longer system prompt, ~180 tokens a request against 1.0's ~80, puts more prefill inside the round at 16 users). Prefill
938 / 895 / 661 tok/s at 8,562 / 33,768 / 260,064 tokens. Muse's tokenizer makes about half as many tokens as Qwen's from the
benchmark's prompt text, so the 8K / 32K prompts were sized to give Muse 8K / 32K-class token counts (the counts
above are the server's own); the full-context prompt is fitted to 260,096 tokens with the server's tokenizer and runs
with `--ctx-size 262144`. Muse Glimmer 30B (1.0) on the same Spark and client: 1 user 13.1 tok/s, 4 users 49.6, 16 users 150.5 (one round), prefill 941 / 906 tok/s at 8,466 / 33,672 tokens.

## With DFlash 2

`--spec-draft` is `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` from the same Hugging Face repo (the model's DFlash 2
drafter: 5 layers, blocks of 16, convolutions and a candidate selector):

```sh
legion serve \
  --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 131072 \
  --prefix-cache-states 0 \
  --spec dflash \
  --spec-draft dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
```

Deterministic client, same requests (2026-12-21): 1 user 30.0 (chat-explain) to 61.1 tok/s, 38.1 median, mean accepted length 4.0 (1.0's DFlash drafter: 2.5); 4 users 94.3 (49.0 without drafting); 16 users 136.2 (137.5). Prefill 934 / 900 / 666 tok/s at the same sizes,
the same as without it. That run's build stopped drafting at 11 decoding sequences, which is why its 16 users match the
run without drafting. DFlash 2's depth follows measured costs (the depth policy), not acceptance, and it now goes on
drafting at any number of users, with short draft passes from 11 on; `--spec-gate-cost-model on` or a `--spec-max-batch` of
your own stops it as before. `--spec-gated-depth` (default 2 here) is for 1.0's DFlash drafter only and does nothing
for this one (see [docs/serving.md](../../serving.md)). Greedy text can differ from the run without drafting at near ties, since the verify steps
run the batched matmuls; `--deterministic` fixes the draft depth, and with it the text repeats run to run.

## Chat

The chat template is the model's own (the GGUF's `tokenizer.chat_template`). The model writes its reasoning to
itself first and then answers the user; Legion returns the reasoning as `reasoning_content`, the answer as
`content` and tool calls as `tool_calls`, streamed or not. Before a tool call the model may write a short update for
the user (a message to `commentary`); it comes back in `content`. The model always reasons; how much is set by
`reasoning_effort`: `low`, `medium`, `high` or `xhigh` (the template's default). `none` and `minimal` are sent as
`low`, `max` as `xhigh`. The same variable in `chat_template_kwargs` wins:

```json
{"messages": [...], "reasoning_effort": "low"}
```

`enable_thinking` does not change this template's output. Muse Glimmer 30B (1.0) takes `reasoning_strength`
(`low` or `high`) instead; Legion maps `reasoning_effort` to it.

## What each flag does

- `--max-seqs` (`16`): How many requests are decoded at once (continuous batching). Set to the highest concurrency the benchmark uses.
- `--ctx-size` (`131072`): Maximum tokens per sequence (prompt plus output); up to the model's 1,048,576. The KV cache is shared, so short requests do not reserve it; the sliding-window layers keep only their 2048-token rings.
- `--prefix-cache-states` (`0`): Saved states for prefix caching (here the sliding-window rings); `0` turns prefix caching off. Measurement only, so repeated benchmark prompts are not answered from the cache. Drop it for normal use.
- `--spec` (`dflash`, DFlash command): Speculative decoding drafter. `dflash` drafts a block of tokens in one pass of a small block-diffusion model that reads the target's hidden states; one verify step then checks them. DFlash 2 drafters are recognized from the GGUF.
- `--spec-draft` (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, DFlash command): The drafter: the DFlash 2 model shipped in the same Hugging Face repo as the target.
