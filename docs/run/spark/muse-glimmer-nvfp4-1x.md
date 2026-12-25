# Muse Glimmer 1.5 30B NVFP4 (Meta): 1x DGX Spark

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

`--model` is the downloaded snapshot of `meta-models/Muse-Glimmer-1.5-30B-NVFP4`, read as shipped (ModelOpt
`MIXED_PRECISION`): the MLPs NVFP4 with static activation scales (W4A4), attention, embeddings and head NVFP4
weights with BF16 activations (W4A16), norms BF16. Legion opens it as the same `muse-glimmer` model the GGUF runs
(see [the UD-Q4_K_XL page](muse-glimmer-1x.md) for the architecture and the chat behaviour, which are the same).
The vision tower in the package is not loaded yet.

```sh
legion serve \
  --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 131072 \
  --prefix-cache-states 0
```

Deterministic client, 128 tokens per request, 2 rounds (2026-12-22): 1 user 14.8 tok/s on every prompt, 4 users 52.2, 16 users
167.0 (the GGUF: 13.3 / 49.0 / 137.5). Prefill 1,229 / 1,167 / 810 tok/s at 8,562 / 33,768 / 260,064 tokens (the GGUF:
938 / 895 / 661), the prompts sized as on the GGUF page; the full-context prompt runs with `--ctx-size 262144`.

## With DFlash 2

The GGUF repo's DFlash 2 drafter works with this target too: it has no embeddings or head of its own and reads the
target's (here the NVFP4 ones).

```sh
legion serve \
  --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 131072 \
  --prefix-cache-states 0 \
  --spec dflash \
  --spec-draft dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
```

Deterministic client, same requests (2026-12-22): 1 user 39.4 (chat-explain) to 74.8 tok/s, 51.1 median, mean accepted
length 4.4 (the GGUF target: 30-61, 38.1 median); 4 users 99.6 (52.2 without drafting); 16 users 164.4 (167.0: the
`--spec-max-batch` gate stops drafting there; `--spec-gate-cost-model off --spec-draft-short-block on` lifts it). Prefill 1,228 / 1,171 tok/s at 8,562 / 33,768
tokens, the same as without it.
The full-context request: 808 tok/s at 260,064 tokens (810 without drafting).

## Output against the GGUF

Same build, same Spark, the benchmark's quality suite with the UD-Q4_K_XL GGUF as the reference (2026-12-22): the
first-token distributions agree on top-1 for 92.5% of 40 prompts (KL 0.076 mean); over the 394 positions before the
two greedy continuations part, top-1 agrees everywhere and KL is 0.016 mean, 0.091 p95. 23 of 40 continuations are
identical for 64 tokens.

## What each flag does

The same flags as the [UD-Q4_K_XL page](muse-glimmer-1x.md#what-each-flag-does).
