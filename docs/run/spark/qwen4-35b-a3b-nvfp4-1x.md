# Qwen4-35B-A3B NVFP4 (RadixArk): 1x DGX Spark

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md).

`--model` is the downloaded snapshot of `RadixArk/Qwen4-35B-A3B-NVFP4` (routed experts NVFP4, the per-layer n-gram
table FP8, the rest BF16, an MTP head with BF16 experts), read as shipped. The n-gram table is read from the file, not
copied to the GPU. Use the current snapshot (2026-12-07 or later, with Qwen's MTP update): one downloaded before then
carries the first MTP head, and the MTP rows below are much slower with it.

## Legion, no drafting

```sh
legion serve \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 131072 \
  --prefix-cache-states 0
```

### Images

The checkpoint ships its vision tower (`model.visual.*`, BF16), and the command above loads it: requests may carry
images, and `/v1/models` lists `vision`. `--no-mmproj` leaves it out. The tower runs on the GPU (2026-12-09): a
1024 × 768 image (768 image tokens, an 816-token request) encodes in 0.36 s and its first token comes 0.64 s after
the request; sent again, its rows come from a cache (TTFT 0.26 s). Smaller images encode in 0.05-0.16 s (TTFT
0.18-0.35 s). With thinking on, the reasoning and the answer come back split. Text-only requests give the same
output as with `--no-mmproj` (the same 8K-prompt reply).

## Legion, MTP

The same command plus the checkpoint's own MTP head and four drafting flags (the README row; the flags are opt-in,
see below):

```sh
  --spec mtp \
  --spec-draft-vocab-list builtin --spec-draft-vocab-conv on --spec-pad-longest on --spec-chain-stop on
```

The draft depth follows the measured step times (up to 8 drafts on a GB10). Adding `--deterministic --spec-k 3`
fixes it at 3, so the text repeats run to run; it is slower at 1 and 4 users (see below).

Opt-in: `--spec-draft-vocab-list builtin` makes the head draft over a list of 24,000 tokens (Basalt's Qwen4 MTP
draft vocabulary) instead of all 248,320, from a 4-bit copy of those rows: a draft pass takes 0.8 ms instead of 2.0 ms.
One Spark, 2026-12-14, the client of the measurements below, main vs the flag (medians of 3-6 servers): 3 chats
(mean) 67.1 -> 71.1 tok/s, structured / code / prose prompts 85.2 / 75.0 / 55.9 -> 92.2 / 80.2 / 60.0 (+6-8%);
4 users 146.0 -> 148.3, 16 users 316.4 -> 314.4 (2 servers each), prefill unchanged. A token outside the list is never drafted (acceptance drops a little on
names), and the drafts' probabilities are over the list's tokens, so the drafted text differs from main's even with
`--deterministic`; with a fixed width (`--spec-fixed --spec-k 8 --spec-p-min 0`) the text matched main's in every
reply checked. Adding `--spec-draft-vocab 32768` or `65536` (the list plus the vocabulary's first tokens) measured
the same.

The MTP head: Qwen updated it on 2026-12-07 (RadixArk synced it the same day); the first head's drafts fall off
after the third, the updated one keeps going. Current snapshots carry it; re-download if yours predates it. An older
snapshot can also take the updated head from another file with `--spec-draft` (a current RadixArk or Qwen
snapshot, the head-only `eelgaev/Qwen4-35B-A3B-MTP-1207`, or a Basalt pack). With it, the four flags of the
command above pay:

One Spark, 2026-12-19, 1 user unless noted (tok/s, median of 1-3 servers):

| | count / json | lru / ipv4 | cache / story | 3 chats | 4 / 16 users |
|--|--|--|--|--|--|
| first head | 93.5 / 74.7 | 71.2 / 76.2 | 59.0 / 55.1 | 66.5 / 71.4 / 67.9 | 149.2 / 319.2 |
| first head + the four flags | 94.7 / 80.4 | 78.9 / 88.9 | 65.8 / 56.5 | 64.7 / 76.0 / 67.5 | 148.9 / 316.4 |
| 12-07 head | 125.7 / 111.9 | 91.3 / 100.8 | 65.9 / 51.6 | 68.5 / 92.2 / 80.5 | 148.6 / 325.9 |
| **12-07 head + the four flags** | **207.2 / 122.6** | **97.3 / 124.5** | 72.8 / 56.4 | 72.8 / 119.0 / 83.7 | 155.8 / 320.4 |

Prefill is the same (8K: 4,592 / 4,596 tok/s). Every token is still verified by the model: at a fixed width
(`--spec-fixed --spec-k 3 --spec-p-min 0`) the text is the same with either head (9 replies checked).

A smaller copy of the head-only one: `legion st mtp-nvfp4 Qwen4-35B-A3B-MTP-1207 OUT_DIR` writes it with only the
routed experts in NVFP4, as this checkpoint keeps its own layers' (everything else stays BF16), 0.56 GB instead of
1.72; with `--spec-draft OUT_DIR` the load reports 22.71 GiB of weights instead of 23.79. One Spark, 2026-12-19, this
checkpoint at its first revision, two servers each, `--spec mtp` with the four flags above:

| `--spec-draft` | count / json | lru / ipv4 | cache / story | 3 chats | 4 users | 16 users |
|--|--|--|--|--|--:|--:|
| the BF16 head | 200.4 / 114.1 | 101.5 / 116.1 | 71.1 / 51.7 | 71.3 / 102.7 / 79.3 | 142.8 | 304.1 |
| its NVFP4 copy | 198.9 / 111.8 | 94.3 / 111.2 | 68.7 / 52.2 | 69.6 / 107.3 / 81.2 | 139.6 | 313.4 |

At the fixed width the text is the same with either (all 9 replies checked) and the speed too (within 2%).

## Legion, DFlash 2

The first command plus RadixArk's DFlash 2 drafter, `RadixArk/Qwen4-35B-A3B-Dflash2` (the downloaded snapshot, BF16
safetensors as shipped), quantized to Q8_0 at load, drafting over the MTP draft list:

```sh
  --spec dflash \
  --spec-draft RadixArk/Qwen4-35B-A3B-Dflash2 \
  --spec-draft-weights q8_0 \
  --spec-draft-vocab-list builtin --spec-draft-vocab-conv on --spec-block-window on
```

One Spark, 2026-12-19, the client of the measurements below: with `--spec-draft-weights q8_0` alone, 60.9 / 113.8 /
85.1 tok/s on the 3 chats, 143.2 at 4 users and 297.0 at 16 (2 servers); with the vocabulary flags too, 67.2 / 116.1 /
84.8, 143.7 and 301.1 (3 servers), and counting goes 186 -> 208 tok/s. The Q8_0 drafter is what the Basalt pack
ships (the same tensors); against the BF16 drafter as stored it is 2-4% faster (2026-12-19, same text).

## Legion, fast (opt-in, output-moving)

Any of the commands above plus 8-bit copies of the BF16 weights and the 4-bit prompt-step paths:

```sh
  --dense-fp8 --dense-fp8-prompt --head-fp8 --hc-fp8 \
  --hc-bf16 --nvfp4-a4 experts --nvfp4-expert-rows-bf16 \
  --nvfp4-a4-expert-stationary --nvfp4-a4-gateup-stationary
```

Not in the README rows (those keep the commands as shipped). One Spark, 2026-12-12, one server per row, the client
of the measurements below (without `--ngram-ram all`; the as-shipped rows from that client the day before are 38.5 /
38.7 / 38.3, 113.2, 273.5, 4,465 / 4,593 / 4,279 without drafting):

| | 3 chats | 4 users | 16 users | 8K | 32K | 123K |
|--|--|--:|--:|--:|--:|--:|
| fast, no drafting | 62.9 / 62.1 / 62.1 | 147.8 | 290.4 | 6,500 | 6,633 | 5,781 |
| fast, `--spec mtp` | 79.0 / 96.0 / 85.9 | 154.6 | 336.9 | 6,417 | 6,577 | 5,713 |
| fast, `--spec dflash` | 79.6 / 104.3 / 83.7 | 151.1 | 305.6 | 6,417 | 6,651 | 5,789 |

Against the same commands as shipped: 1 user +62% without drafting, prefill +44-47% at 8K and 32K and +35-36% at
123K on all three.
`--qsa-scores-mma` on top: 6,549 / 6,710 / 5,927 (+1% / +1% / +2.5%).

### Faster prompts, close to the weights as shipped

These five flags read prompts faster and round much less than the W4A4 prompt experts (`--nvfp4-a4 experts`) of the
commands above and below. Add them to the first command (tested without drafting, one Spark):

```sh
  --ngram-ram all \
  --hc-bf16 --nvfp4-expert-rows-bf16 \
  --qsa-attn-half union --qsa-scores-f16 \
  --prompt-fold-min 1
```

- The five are the ones after `--ngram-ram all`. That one keeps the output (the n-gram table is held in RAM), they move it.
- Together they have a KL divergence of 0.0093 nats from the weights as shipped, with the same first choice for 97.1%
  of the tokens (43 texts of up to 15.6K tokens, 22,016 positions). Reading the same prompts in steps of 2,048 tokens,
  without any of the flags, already gives 0.0077 and 97.3%. The loss does not change measurably.
- Writing speed stays the same.
- `--qsa-scores-f16` only pays at very long prompts (123K tokens), and `--prompt-fold-min 1` only when a prompt ends less
  than 1,056 tokens past a multiple of 4,096.

### Optional: faster writing as well

An extra step you can opt in to. It makes writing faster, but it also changes the text a little, so leave it out if you
want the text as the prompt flags alone write it. Add these on top of the flags above, for any number of users, with or
without a drafter:

```sh
  --dense-int8 --head-fp8 --hc-fp8 --hc-fp8-mma=3 \
  --shexp-side --gdn-state bf16 --prompt-bf16-mixed
```

- These flags change what is written. Token by token they have a KL divergence of 0.020 to 0.021 nats from the weights as
  shipped, with the same first choice for 95% of the tokens (32 texts, 12,744 positions, steps of 1, 4 and 16 users). Writing
  for 4 or 16 users at once instead of one, without any of the flags, already gives 0.013 to 0.014 and 96%. The loss rises by
  at most 0.005 nats a token.
- No drop in quality showed up in 100 questions with one right answer, tool calls, continued chats or a control vector.
- `--dense-int8` gives the most for a few users, `--gdn-state bf16` the most for 16. Leaving out `--hc-fp8 --hc-fp8-mma=3`
  lowers the KL divergence to 0.017 to 0.018 and costs some writing speed.
- `--prompt-bf16-mixed` only acts when a prompt arrives while others are writing. Its own effect on the text wasn't measured.
- Not tested with images. The KL divergence was measured without a drafter.

### Prefill against vLLM

The fastest prompt command on this checkpoint keeps its BF16 dense weights. Every flag after `--prefix-cache-states
0` is opt-in. `--ngram-ram all` (the same rows, held in RAM), `--nvfp4-a4-expert-stationary` and
`--nvfp4-a4-gateup-stationary` (the same sums in the same order) keep the output; the others move it:

```sh
legion serve \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 131072 \
  --prefix-cache-states 0 \
  --ngram-ram all \
  --nvfp4-a4 experts --nvfp4-expert-rows-bf16 --nvfp4-a4-expert-stationary --nvfp4-a4-gateup-stationary \
  --hc-bf16 \
  --qsa-attn-half union \
  --prompt-fold-min 1 \
  --qsa-scores-f16
```

These are the flags of the Basalt pack's prefill command below without `--legion-router`. Since #1402 the default
command also gathers the next prompt step's n-gram rows while a step computes (with the table in memory, as
`--ngram-ram all` keeps it) and runs the router's 4,096-token cells as one TF32 launch with cuBLAS's bits; both keep
the output byte-identical (the 8K and 32K long answers hash the same as before).

Against the first command (exact; `bench/client.py quality`, as above): first-token top-1 85.0%, mean KL 0.103
(p95 0.30); decode positions 100% / 0.017; tasks 87% vs 87%. `--qsa-scores-f16` is the indexer change of the
#1402 rows: 123K +4.7-5.7% over the same flags without it, 32K +1.7%, 8K +0.5%. Against vLLM 0.35 in the same
sessions (table below) the command is 16-17% above vLLM's prefill at 8K and 32K and 20% above at 123K (vLLM warm).
The default command is 12-21% below vLLM at 8K and 32K and 10% below at 123K.

One Spark (GB10), the checkpoint read over NFS, 2026-12-18, two sessions with the arms in opposite orders, a server
each, prefill tok/s (one request each, after a 2K warm-up); "before" is the binary before #1402:

| command | 8K | 32K | 123K |
|--|--:|--:|--:|
| the first command + `--ngram-ram all`, before | 4,588 / 4,639 | 4,957 / 4,943 | 4,706 / 4,682 |
| the first command + `--ngram-ram all` | 4,655 / 4,650 | 5,000 / 5,004 | 4,735 / 4,750 |
| the command above without `--qsa-scores-f16`, before | 6,543 / 6,587 | - (stopped at 85 C) / 6,544 | 6,029 / 6,098 |
| the command above | **6,582 / 6,623** | **6,658 / 6,655** | **6,370 / 6,386** |

The same commands against vLLM 0.35.0rc1 in the same sessions, on the other Spark (checkpoint on local disk,
2026-12-18, two sessions with the arms in opposite orders; 123K warm = a second 123K prompt at the end of each arm,
vLLM's first 123K pays kernel compiles):

| command | 8K | 32K | 123K | 123K warm | decode 1 user | 4 users total |
|--|--:|--:|--:|--:|--:|--:|
| the first command + `--ngram-ram all` | 4,619 / 4,759 | 5,072 / 5,090 | 4,810 / 4,799 | 4,796 | 38.5 / 38.7 | 112 / 113.5 |
| the command above | **6,765 / 6,797** | **6,763 / 6,778** | **6,448 / 6,472** | **6,393** | 38.5 / 38.5 | 112.7 / 112.7 |
| vLLM 0.35.0rc1 (the vLLM command below) | 5,836 / 5,817 | 5,818 / 5,800 | 3,553 / 4,857 | 5,331 | 40.3 / 40.1 | 119.5 / 118.9 |

Quality against the checkpoint as shipped (`bench/client.py quality`: 40 prompts of 0.3-8K tokens, 64 greedy tokens
each with the top 20 log-probabilities, KL in nats over those; 100 exact-answer tasks, 87% as shipped):

| | first token: top-1 / mean KL | decode positions: top-1 / mean KL | tasks |
|--|--|--|--:|
| `--dense-fp8 --dense-fp8-prompt --head-fp8 --hc-fp8` (#390's run) | 92.5% / 0.051 | 100% / 0.018 | 91% |
| + `--hc-bf16 --nvfp4-expert-rows-bf16` | 92.5% / 0.057 | 100% / 0.020 | 89% |
| the fast command (+ the W4A4 experts) | 90.0% / 0.094 | 100% / 0.030 | 88% |
| the fast command + `--qsa-scores-mma` | 92.5% / 0.094 | 100% / 0.030 | 88% |

The first token comes from a prompt step, the decode positions from decode steps over the prompt step's cache. The
W4A4 prompt experts (`--nvfp4-a4 experts`, the two `-stationary` flags need it) are most of the prefill gain and most
of the first token's KL: without them (the second row) prefill is 6,043 / 6,175 / 5,402.

## Legion, BF16 DeltaNet states (opt-in, output-moving)

Any of the commands above plus:

```sh
  --gdn-state bf16
```

The DeltaNet layers' recurrent states are kept in BF16 between steps instead of F32 (the same idea as vLLM's
`mamba_ssm_cache_dtype`, which keeps them in the model's dtype). The kernels still compute in F32 and round the
state to BF16 when they store it: a decode step per token, an MTP commit after its kept tokens (the verify rows run
the window in F32 from the stored state), a prompt step once at its end. A decode step's delta rule reads and
writes half the bytes: at 16 users its kernel time per step went from 8.4 ms to 4.1 ms (55.3 -> 51.0 ms of GPU work a
step), and the MTP verify steps' from 9.5 to 5.6 ms. The states of the 16 decode and 4 prompt slots take 0.65 GiB
instead of 1.23 GiB.

One Spark, 2026-12-15, the client of the measurements below, two servers per side (ABBA), the same binary:

| | 3 chats | 4 users | 16 users | 1,972-token prefill |
|--|--|--:|--:|--:|
| no drafting, F32 states | 38.6 / 38.6 / 38.8 | 113.2 | 273.3 | 4,533 |
| no drafting, `--gdn-state bf16` | 38.6 / 38.9 / 39.2 | 117.0 | 296.2 | 4,520 |
| `--spec mtp`, F32 states | 62.0 / 73.9 / 69.2 | 151.4 | 320.0 | 4,481 |
| `--spec mtp`, `--gdn-state bf16` | 63.1 / 73.4 / 65.8 | 149.7 | 341.3 | 4,462 |

16 users +8.4% without drafting (vLLM's row: 283.1) and +6.7% with MTP; 4 users +3.4% without drafting, flat with
MTP; 1 user and prefill unchanged. Quality, teacher-forced against the F32 states over the 43-document corpus of
the int8 study (22,016 scored positions, top 100): in 4,096-token prompt steps KL 0.0049 nats [0.0030, 0.0068], below
what cutting the same prompts into 2,048-token steps moves with F32 states (0.0075 [0.0051, 0.0101]); with the
prompts read one token a step (every token rounds the state, as decode does; 26 short documents, 9,984 positions)
KL 0.017 [0.012, 0.022], top-1 agreement 95.9%. Perplexity does not move in either case (2.3777 -> 2.3760, 3.778 ->
3.772; the paired NLL differences' CIs include 0). A 30K-token prompt with a passphrase in the middle: both find
it and summarize the first document correctly.

## Legion, Basalt's pack

`--model` can also be Basalt's single-file pack of this model, `Qwen4-35B-A3B-NVFP4.basalt` from
`jesdga/Qwen4-35B-A3B-Basalt` (Basalt, github.com/jesdga95/basalt, MIT), read as stored. It is Basalt's own
quantization of Qwen's BF16 checkpoint, not RadixArk's: calibrated NVFP4 experts, the dense projections and head as
int8 rows, the hyper-connection mixers as FP8 rows, the n-gram table IQ4_NL. The pack ships no Jinja chat template
(Basalt renders Qwen4 chats with its own encoder), so pass the RadixArk checkpoint's compatibility template, the one
the safetensors command reads:

```sh
legion serve \
  --model Qwen4-35B-A3B-NVFP4.basalt \
  --chat-template-file RadixArk/Qwen4-35B-A3B-NVFP4/tokenizer-compat/chat_template.jinja \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 131072 \
  --prefix-cache-states 0
```

How each part is read: the NVFP4 experts in place (with their per-expert scales); the int8 dense projections in
place, on Legion's int8 kernels (prompt steps: W8A8 tensor-core GEMMs with each token's activations quantized to
int8, as Basalt runs them; decode: a GEMV over F32 activations), each row's FP32 scale applied in the epilogue; the
head as `Q8_0` (the codes as stored, each row's scale rounded to F16, at most 0.06% on this pack); the FP8 mixer
matrices as BF16 for prompt steps and as stored for decode and verify steps (the same values rebuilt in registers,
the same bits); the rest in place. The load takes 18 s and 20.1 GiB (the safetensors checkpoint: 18 s, 22.2 GiB).

The pack's own drafters load too: `--spec mtp` reads its MTP layer (the dense part as `Q8_0`, the 2-bit experts
repacked as `Q2_0` without loss), and `--spec dflash` without `--spec-draft` reads its DFlash 2 drafter. Its
restricted draft vocabulary and its vision tower are not read.

One Spark, 2026-12-14, one server each, the same client as the measurements below (the first two rows from #413's
binary, the rest from this one):

| `--model` | 3 chats | 4 users | 2K | 8K | 32K |
|--|--|--:|--:|--:|--:|
| RadixArk safetensors | 37.8 / 38.3 / 38.6 | 113.1 | | 4,413 | 4,642 |
| Basalt pack, dense as `Q8_0` (#413) | 55.9 / 55.8 / 55.9 | 140.3 | 4,157 | 4,365 | 4,101 |
| Basalt pack | 56.1 / 56.0 / 55.9 | 137.6 | 4,428 | 4,530 | 4,756 |
| Basalt pack, the prefill flags below | 55.1 / 57.2 / 57.1 | 138.3 | 4,775 | 5,537 | 5,981 |
| Basalt pack, the prefill flags below (#1392: the DeltaNet norm in the delta rule) | 56.0 / 56.0 / 55.9 | | 4,604 | 5,451 | 6,203 |
| Basalt pack, the prefill flags below (#1392: the conv in the delta rule, the n-gram fill) | 56.6 / 56.6 / 56.3 | | 4,760 | 5,715 | 6,459 |
| Basalt pack, the prefill flags below + `--prompt-fold-min 1` | 56.8 / 56.9 / 56.7 | | 4,782 | 5,928 | 6,420 |
| Basalt pack (#1392: the mixers from their FP8 rows at decode; 2026-12-15) | 60.2 / 60.1 / 60.0 | 142.7 | | | |
| Basalt pack (#1392: the final and MTP mixers too, the inject matvec in the mixer op) | 61.0 / 61.9 / 61.5 | 143.2 | | | |
| Basalt pack, `--spec mtp` | 72.4 / 97.6 / 82.1 | 157.8 | | | |
| Basalt pack, `--spec dflash` (the pack's drafter) | 72.5 / 110.7 / 93.4 | 150.3 | | | |
| Basalt pack, `--spec dflash --spec-draft RadixArk/Qwen4-35B-A3B-Dflash2` (#413) | 70.1 / 120.5 / 77.3 | 148.4 | | 4,190 | 4,054 |

The prefill flags are `--nvfp4-a4 experts --nvfp4-expert-rows-bf16 --nvfp4-a4-expert-stationary
--nvfp4-a4-gateup-stationary --hc-bf16`, the same set as the safetensors section. Structured, code and prose
answers (2 prompts each, 256 tokens): `--spec mtp` 109.8 / 99.8 / 67.9, the pack's DFlash 2 147.2 / 113.7 / 64.8.
16 users: 285-294 without drafts, 332-342 with `--spec mtp`, 314-335 with the pack's DFlash 2.

The pack's MTP head drafts deep enough that a wide window with a stop pays, as Basalt drafts it: add
`--spec-draft-vocab-list builtin --spec-pad-longest on --spec-chain-stop on` to `--spec mtp`. Each step may draft up
to 8 tokens and stops where the chance of the whole chain being accepted through the next draft (the product of the
head's measured acceptance at its confidence for each draft) no longer pays for that draft; the verify step is only as
wide as the drafts. One user, 256 tokens a prompt (count / json / lru / ipv4 / cache / story, then the 3 chats'
mean), one Spark, 2026-12-14, a server per row and run (4 runs of the list alone, 3 with the stop):

| `--spec mtp` + | count | json | lru | ipv4 | cache | story | chats |
|--|--:|--:|--:|--:|--:|--:|--:|
| the list | 182-213 | 118-121 | 114-116 | 138-144 | 86-90 | 65-67 | 98-101 |
| the list, `--spec-pad-longest on` | 228 | 121 | 101 | 145 | 66 | 54 | 88 |
| the list, `--spec-pad-longest on --spec-chain-stop on` | 227-228 | 120-122 | 112-113 | 139-153 | 79-87 | 66-72 | 103-106 |
| the list, `--spec-pad-longest on --spec-chain-stop on --spec-draft-vocab-conv on` | 224-227 | 132-136 | 114-120 | 146-154 | 79-83 | 68-72 | 104-107 |
| Basalt v0.7.3, `--drafter mtp --suffix-draft 0` | 245-250 | 177 | 137 | 177 | 98 | 76 | 116 |

4 users: 166-175 tok/s with or without the stop (Basalt 154-159). `--spec-fast-climb on` lets one request's depth
climb after two steps whose drafts were all accepted (count 212-214 in every server instead of 182 or 213, the rest
unchanged); with `--spec-pad-longest on` it does nothing (the depth is the cap there). Without the list the chain stop
is mixed (count 163 vs 136, lru 94 vs 98, cache 70 vs 74), so keep it with the list.

The pack's DFlash 2 drafter takes the same list (#1394): add `--spec-draft-vocab-list builtin
--spec-draft-vocab-conv on` to `--spec dflash`. Its head then scores the list's 24,000 rows and, per request, the last
256 tokens of its conversation the list lacks, instead of all 248,320 rows (Basalt's DFlash 2 does the same over its
pack's draft vocabulary). With `--deterministic --spec-k 7` every answer is the same text as without the list. One
user, 256 tokens a prompt, then the 3 chats, 4 and 16 users (tok/s), one Spark, 2026-12-18, the mean of two servers:

| `--spec dflash` + | count | json | lru | ipv4 | cache | story | chats | 4 users | 16 users |
|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| nothing | 176.3 | 141.2 | 121.5 | 158.3 | 75.7 | 62.2 | 71.1 / 123.3 / 104.0 | 159.1 | 317.2 |
| the list + `--spec-draft-vocab-conv on` | 185.6 | 140.6 | 123.5 | 166.6 | 80.0 | 63.0 | 84.0 / 126.4 / 100.6 | 161.7 | 319.4 |
| Basalt v0.7.3, DFlash 2 (its default) | 280.5 | 171.0 | 154.2 | 205.9 | 97.2 | 75.6 | 91.5 / 152.8 / 99.0 | 168.1 | 338.7 |

The rest of the gap to Basalt is the depth: with `--spec-fixed --spec-k 7` (always the whole block) count reaches 253,
but story drops to 55 and 4 / 16 users to 143 / 279, so the adaptive depth stays the default.

Opt-in: `--nvfp4-once-down` runs the routed experts' down projection of verify steps on Legion's ring kernel (each
expert's rows streamed once into shared memory) instead of ggml's MMVQ, with MMVQ's bits. One Spark, 2026-12-18,
`--spec dflash` + the list as above with `--deterministic --spec-k 7` (8-row verify steps): the down takes 92.6 instead
of 100 us a layer and the step 27.19 instead of 27.29 ms (json; lru 27.76 vs 28.10); two servers each, count / json /
lru / ipv4 / cache / story 246.5 / 140.2 / 119.9 / 165.8 / 78.3 / 53.3 tok/s vs 244.1 / 137.9 / 119.0 / 163.5 / 77.2 /
53.0, the 3 chats the same (78-79 / 138-139 / 98-100), every text the same. Without the fixed width (one server each)
the classes and the 4 and 16 users measured the same within the run-to-run spread (4 users 148-158 vs 151-159, 16 users
306-315 vs 308-316).

`--spec-draft-vocab-conv on` keeps the tokens a conversation used that the list lacks draftable, as Basalt's context
rows do: each sequence's head pass also scores the last 256 distinct such tokens of its prompt and answer. 7.8% of the
json answer's tokens are outside the list; with the flag the head's first json draft is accepted 76% of the time
instead of 71%, and json decodes 134 tok/s instead of 122 (4 servers vs 5, the rows above), lru +4%, chats +3%, count,
ipv4 and prose within 1-3%, 4 users -1% (167 vs 169). A draft pass costs 0.03 ms more (1,024 rows: 0.06 ms, the same
json gain).

The int8 prompt GEMMs take prefill 4-16% above `Q8_0`. On a pack, the DeltaNet output norm and gate run inside the
delta rule kernel, and its F32 rows go straight to the int8 quantization. That gives the same bits and about 4% more
prefill: in one session against the binary before it, 8K 5,451 vs 5,248, 32K 6,203 vs 5,960, 123K 5,655 vs 5,418.
Basalt v0.7.3 on the same box: 6,608 / 5,506 / 4,993 (128K). Basalt's 32K and 128K include its n-gram table reads
from the SSD. The rest of a prompt step (the hyper-connection mixes, the experts, the sparse attention) costs
what it did with `Q8_0`. Rounding each token's activations to int8 with one scale moves the
first token further from unrounded activations than `Q8_0`'s 32-value blocks do (23 prompts, against the same
weights with F32 activations: top-1 96% vs 100%, mean KL 0.034 vs 0.025; 8 prompts of 2-8K tokens: 62% vs 88%,
KL 0.11 vs 0.06); the decode positions agree as closely (98.2% vs 98.1%).

A prompt step's fill no longer waits for the chunk's n-gram rows read ahead from the SSD; the step's first layers run
meanwhile (the same bits; 8K 5,590 -> 5,715 in one session, 32K and 123K within noise). `--prompt-fold-min 1`
(output-moving, opt-in) runs a short last part of a prompt in the step before it: 8,253 tokens as 4,096 + 4,157 instead of
4,096 + 4,096 + 61, 8K 5,928 (6,241 for a second 8K prompt, Basalt's 6,608 is one request of its own fixture), 32K and
123K unchanged; it changes the last 61 tokens' bits, so the 8K long answer's text differs.

### Prefill against Basalt

The fastest prompt command on the pack (every flag after `--prefix-cache-states 0` is opt-in; `--nvfp4-a4
experts`, `--nvfp4-expert-rows-bf16`, `--hc-bf16`, `--qsa-attn-half union`, `--prompt-fold-min 1` and
`--qsa-scores-f16` move the output, while `--nvfp4-a4-expert-stationary`,
`--nvfp4-a4-gateup-stationary` and `--ngram-ram all` keep the bits of the flags before them):

```sh
legion serve \
  --model Qwen4-35B-A3B-NVFP4.basalt \
  --chat-template-file RadixArk/Qwen4-35B-A3B-NVFP4/tokenizer-compat/chat_template.jinja \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 131072 \
  --prefix-cache-states 0 \
  --nvfp4-a4 experts --nvfp4-expert-rows-bf16 --nvfp4-a4-expert-stationary --nvfp4-a4-gateup-stationary \
  --hc-bf16 \
  --qsa-attn-half union \
  --prompt-fold-min 1 \
  --ngram-ram all \
  --qsa-scores-f16
```

On top of the prefill flags: `--qsa-attn-half union` keeps the sparse attention's softmax weights in F16 and has
each block of 8 neighbouring tokens read the union of their selected keys once (Basalt's union_attn idea),
`--prompt-fold-min 1` is the fold above, `--ngram-ram all` keeps the n-gram table in RAM (10.7 GiB, as Basalt's
`--ple-io ram`; it only pays when the pack sits on slow storage), `--qsa-scores-f16` takes the indexer's pool scores
as one F16 tensor-core product each (Basalt takes its block scores in BF16; the scores kernel 1.6x faster at 32K,
123K prefill 0.6-0.8 s shorter). The MoE router stays exact: cuBLAS's TF32 bits from one launch per step (#1402,
on by default).

One Spark (GB10), the pack read over NFS, 2026-12-18, Basalt v0.7.3 `serve --kv int8 --max-context 131072 --ple-io
ram --vision dynamic --max-running 16 --spec 0` on the same pack, the same client, a server each, three sessions
(prefill tok/s, one request each, after a 2K warm-up):

| session | engine | 8K | 32K | 123K |
|--|--|--:|--:|--:|
| 1 | Basalt 0.7.3 | 7,071 | 7,228 | 6,719 |
| 1 | Legion, the command above | **7,241** | **7,270** | **6,932** |
| 2 | Basalt 0.7.3 | 7,033 | 7,267 | 6,753 |
| 2 | Legion, the command above | **7,254** | **7,325** | **6,942** |
| 3 | Basalt 0.7.3 | 6,926 | 7,184 | 6,712 |
| 3 | Legion, the command above | **7,218** | **7,327** | **6,954** |

With the command above: 3 chats 60.6-60.8 tok/s, 4 users 143 (Basalt 56.7-56.8 and 103-104 in earlier sessions).
Against the docs command (exact; 40 prompts up to 8K tokens, then 64 greedy tokens): first-token top-1 85.0%, mean
KL 0.16 (p95 0.56); decode positions 100% / 0.022; tasks 92% vs 91% (100 questions). The 3 chats keep the docs
command's text. Adding `--legion-router` (Legion's fixed-order router kernel instead of cuBLAS's TF32 bits, moves the
output) gave 7,278-7,344 / 7,323-7,350 / 6,953-6,961 in three earlier sessions against Basalt's
6,999-7,113 / 7,247-7,266 / 6,742-6,786; it is no longer needed to win.

Against the safetensors checkpoint (#413's binary; 23 prompts, the first token's top 20 log-probabilities, then 64
greedy tokens):
first-token top-1 agreement 83% (mean KL 0.17 nats), decode positions 96.6% (mean KL 0.03); both tokenizers give the
same prompt token counts. The two are different quantizations of the same model, so the text differs (both answer
cleanly); a chat with thinking on returns the reasoning and the answer split.

## Long context

The first command with `--ctx-size 1048576` (the model's native context). One 1M context and the 16 sequences share
the KV pool (25 GiB at 1,048,576 tokens); the load takes 17-20 s.

## vLLM

vLLM 0.34.0 does not have this checkpoint's architecture, so the vLLM rows use a nightly,
0.35.0rc1.dev329+gca91696c6 (torch 2.14.0, flashinfer-python 0.7.6.post1), with CUDA 13.0:

```sh
CUTE_DSL_ARCH=sm_121a FLASHINFER_DISABLE_VERSION_CHECK=1 \
vllm serve RadixArk/Qwen4-35B-A3B-NVFP4 --port 8090 --trust-remote-code \
  --max-model-len 131072 --max-num-seqs 16 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.7 --no-enable-prefix-caching \
  --limit-mm-per-prompt.image 0 --limit-mm-per-prompt.video 0 --skip-mm-profiling \
  --reasoning-parser qwen4
```

MTP: add `--speculative-config.method mtp --speculative-config.num_speculative_tokens 2`. Long context:
`--max-model-len 1048576`. `--gpu-memory-utilization 0.85` left only 15 GiB of the GB10's memory to the host, so the
runs use 0.7. vLLM rejects a Jinja `--chat-template` for this model (every request answered 400), so none is given.

## The measurements

The client is smaller than the deterministic client of the other models' rows, and both engines got the same
requests: temperature 0, thinking off (`chat_template_kwargs {"enable_thinking": false}`), OpenAI streaming chat API.

- **1 user:** three greedy chats, 384 tokens each, decode tok/s per chat (the tokens after the first over the time
  after the first).
- **4 and 16 users:** C essays of 256 tokens at once, two rounds with different topics; the total is the mean of the
  two rounds' tokens over wall time.
- **Prefill:** one request each of 8,253, 32,730 and 122,217 tokens, 1 token out, prompt tokens over the time to the
  first token, after a 2K warm-up request.
- **Long context:** text from four public-domain novels with a passphrase inserted at 40-60% depth and a question
  about it at the end, 256 tokens out; prefill as above, decode the 255 tokens after the first.

Rerun 2026-12-19 (the README rows): the current RadixArk snapshot (2026-12-07, Qwen's updated MTP head) on the test
box's own disk, Legion main `3a589340` (three servers of each command, the median per cell) and vLLM 0.35.0rc1 (two
servers each, the same snapshot; its 123K cell is the second 123K request, since the first pays Triton/CuTeDSL
compiles). Structured / code / prose are two 256-token prompts each (count / json, lru / ipv4, cache / story).

| | 3 chats | 4 users | 16 users | 8K | 32K | 123K | count / json | lru / ipv4 | cache / story |
|--|--|--:|--:|--:|--:|--:|--|--|--|
| no drafting | 38.9 / 39.0 / 39.2 | 113.6 | 273.4 | 4,651 | 5,049 | 4,749 | 38.8 / 38.6 | 38.7 / 38.6 | 38.7 / 39.0 |
| MTP + the four flags | 72.7 / 108.5 / 80.9 | 154.1 | 320.0 | 4,627 | 5,008 | 4,741 | 206.2 / 122.2 | 106.0 / 118.2 | 69.6 / 56.0 |
| DFlash 2 command | 67.2 / 116.1 / 84.8 | 143.7 | 301.1 | 4,630 | 4,990 | 4,746 | 208.4 / 126.8 | 102.8 / 124.2 | 67.4 / 50.7 |
| vLLM, no drafting | 40.3 / 40.5 / 40.5 | 119.2 | 281.6 | 5,786 | 5,800 | 5,320 | 40.4 / 40.5 | 40.5 / 40.5 | 40.4 / 40.3 |
| vLLM, MTP n=2 | 57.5 / 70.5 / 60.3 | 136.0 | 319.9 | 5,740 | 5,654 | 5,078 | 77.3 / 70.7 | 68.3 / 73.8 | 55.0 / 49.3 |

Mean accepted length (prompt classes / chats / 4 users / 16 users): MTP 3.6-3.7 / 3.2-3.4 / 1.9-2.0 / 1.9, DFlash 2
3.5 / 3.1-3.3 / 2.0 / 1.9, vLLM MTP 2.0-3.0. vLLM's prefill is 19-36% above its 2026-12-06 cells at 8K and 32K (same
version, a different session).

Rerun 2026-12-15 on main `1e65d154` (the README rows, after the GDN conv fold, the hc down pipeline and the
16-user decode changes): three servers of each Legion command, the median per cell, each with `--ngram-ram all`
because the test box reads the model over NFS. Text without drafting is the same as on 2026-12-11.

| | 3 chats | 4 users | 16 users | 8K | 32K | 123K | accepted length, 1 / 4 / 16 users |
|--|--|--:|--:|--:|--:|--:|--|
| no drafting | 38.4 / 38.3 / 38.4 | 113.2 | 273.4 | 4,657 | 4,963 | 4,680 | |
| `--spec mtp` | 62.4 / 72.3 / 70.1 | 150.7 | 323.7 | 4,556 | 4,901 | 4,610 | 2.4 / 2.0 / 1.7-1.9 |
| `--spec dflash` | 62.2 / 112.3 / 83.8 | 141.9 | 306.0 | 4,619 | 4,944 | 4,642 | 3.3 / 2.0-2.1 / 2.1 |

Rerun 2026-12-11: three servers of each Legion command, the median per cell, each with
`--ngram-ram all` because the test box reads the model over NFS (with the n-gram table read from the file there, 1 user
is 7% slower). Text without drafting is the same as on 2026-12-09.

| | 3 chats | 4 users | 16 users | 8K | 32K | 123K | accepted length, 1 / 4 / 16 users |
|--|--|--:|--:|--:|--:|--:|--|
| no drafting | 38.2 / 38.5 / 38.2 | 112.6 | 266.8 | 4,525 | 4,603 | 4,264 | |
| `--spec mtp` | 57.1 / 70.0 / 65.9 | 144.6 | 299.4 | 4,397 | 4,504 | 4,181 | 2.3 / 1.9-2.0 / 1.8-2.0 |
| `--spec dflash` | 61.8 / 105.6 / 80.1 | 139.6 | 298.1 | 4,437 | 4,549 | 4,229 | 3.2-3.3 / 2.0-2.1 / 2.0-2.1 |

The older runs below are kept for the settings the rerun did not cover.

No drafting: Legion (2026-12-09) 37.2 / 37.5 / 37.1 tok/s on the three chats, 113.3 total at 4 users, 264.0 at 16;
prefill 4,272 / 4,455 / 4,067. vLLM (2026-12-06) 39.5 / 40.8 / 40.8, 120.3, 283.1; prefill 4,606 / 4,859 / 5,324. Both
answer the chats cleanly; the texts differ after 26-221 characters (the NVFP4 kernels round differently).

MTP: Legion 2026-12-09, two servers of each command, decode and prefill from the same run; the vLLM row is from
2026-12-06 (above):

| | 3 chats | 4 users | 16 users | 8K | 32K | 123K | accepted length, 1 / 4 / 16 users |
|--|--|--:|--:|--:|--:|--:|--|
| `--spec mtp` | 56.6-56.7 / 67.4-68.6 / 63.3-63.4 | 131.3 / 133.6 | 261.2 / 263.6 | 4,068 / 4,086 | 4,370 / 4,374 | 3,982 / 3,998 | 2.3 / 2.0 / no drafts |
| `--spec mtp --deterministic --spec-k 3` | 54.9 / 62.7-62.9 / 60.8-61.3 | 130.7 / 130.8 | 269.4 / 269.6 | 3,751 / 3,753 | 4,274 / 4,275 | 3,969 / 3,973 | 2.3 / 2.0 / 2.0 |
| vLLM, 2 draft tokens | 54.3 / 65.8 / 60.4 | 132.1 | 310.7 | 4,771 | 4,161 | 4,685 | about 2.0 |

- On 2026-12-09, with 8 or more sequences decoding, the adaptive depth stopped drafting, so 16 users ran at the speed
  without it. On one GB10 it now keeps drafting there (#1374): 323.7 in the 2026-12-15 rerun above.
- The head's prompt take-in costs 1-4% of prefill. `--deterministic` adds its ~200 ms admission hold to every first
  token, which is most of its lower 8K number.
- Greedy text with drafting differs from the text without it. With the adaptive depth it also differs from run to
  run; with `--deterministic` it repeats. A chat with thinking on and a tool splits the reasoning and returns the
  tool call.

DFlash 2 (2026-12-09, the adaptive depth, #1373; one session, ABBA, the mean of two servers per build): 60.6 / 112.6 /
84.9 tok/s on the same chats, 139.2 total at 4 users, 198.6 at 8, 287.6 at 16; prefill 4,231 / 4,424 / 4,042 (the
drafter takes in the prompt as it runs). The same session before #1373 (#323's build): 58.0 / 102.6 / 75.1, 129.8 at
4 users, 167.1 at 8, 242.8 at 16; prefill 4,222 / 4,420 / 4,035. For a qwen4exp target on one GB10 the drafter scores
with a 4-bit copy of the BF16 output head, keeps drafting past 8 users where the depth policy finds it pays, holds its
take-ins back while nothing is drafted and starts new users from the drafter's recent depths. Mean accepted length 3.3
on the chats (up to 7 drafts a step), 2.0-2.1 at 4 to 16 users. The chats' text is the same before and after #1373
with the adaptive depth, and differs from the text without drafting after 200-250 characters. Before #1373 (#323's
build, an earlier session), `--deterministic` (k 7) gave 58.6 / 104.8 / 76.5, 108.9 at 4 users, 273.1 at 16, and
`--deterministic --spec-k 3` 59.7 / 83.2 / 71.5, 132.2, 286.1, both with the same text as the adaptive depth. The drafter
reads the next layer's block input after layers 19, 23, 27, 31 and 35 (vLLM's `block_input` tap); vLLM itself refuses
DFlash for this architecture so far.

Long context (2026-12-07, one request each, prefill / decode tok/s):

| Prompt tokens | Legion | vLLM |
|--:|--:|--:|
| ~8K | 4,080 / 36.5 | 4,925 / 40.1 |
| ~128K | 3,997 / 34.5 | 5,527 / 39.3 |
| ~262K | 3,653 / 33.2 | 5,178 / 38.5 |
| ~524K | 2,913 / 31.1 | 4,435 / 37.4 |
| ~1M | 2,123 / 28.0 | 3,020 / 35.4 |

Both found the passphrase at every length. A 1M prompt takes Legion about 490 s to the first token, vLLM 344 s.

## What each flag does

- `--max-seqs` (`16`): How many requests are decoded at once (continuous batching). Set to the highest concurrency the benchmark uses.
- `--ctx-size` (`131072`, `1048576` for long context): Maximum tokens per sequence (prompt plus output). The KV cache is shared, so short requests do not reserve it.
- `--prefix-cache-states` (`0`): Saved recurrent states for prefix caching; `0` turns prefix caching off. Measurement only, so repeated benchmark prompts are not answered from the cache. Drop it for normal use.
- `--spec` (`mtp`): Speculative decoding with the checkpoint's own multi-token-prediction head. The head's experts are BF16 in the file and are requantized to Q8_0 at load (54 MiB); drafts use a 4-bit copy of the output head. Every draft is verified by the full model.
- `--spec` (`dflash`, DFlash 2 command): Speculative decoding with a block-diffusion drafter: one pass of a small model that reads the target's hidden states drafts up to 7 tokens, and one verify step checks them. Output-moving: the verify steps round differently from plain decode.
- `--spec-draft` (`RadixArk/Qwen4-35B-A3B-Dflash2`): The drafter, RadixArk's DFlash 2 checkpoint for this model (5 layers, blocks of 8, Apache-2.0).
- `--spec-draft-weights` (`q8_0`, DFlash 2 command): the drafter's BF16 matrices quantized to Q8_0 at load (half the bytes a draft pass reads). Drafts only, every token is still verified by the full model; at 4 and 16 users the drafts shape the verify batches, so the text can move.
- `--spec-draft-vocab-list` (`builtin`), `--spec-draft-vocab-conv` (`on`): drafts are scored over a list of 24,000 tokens (Basalt's Qwen4 MTP draft vocabulary) plus the conversation's last 256 tokens, from a 4-bit copy of those output-head rows. A token outside them is never drafted; the text can move, as with any drafting change.
- `--spec-pad-longest`, `--spec-chain-stop` (`on`, MTP command): a verify step pads its sequences only to its longest draft (a lone sequence drafts up to `--spec-k`), and a sequence's drafts stop where the chance of its chain being accepted through the next draft falls below what that draft costs (after Basalt's MTP drafter).
- `--spec-block-window` (`on`, DFlash 2 command): while one sequence decodes, it drafts the whole block and the verify step takes the window with the most expected tokens per millisecond (Basalt's DFlash 2 window policy); several sequences keep the depth policy.

## Optional

- `--deterministic`: Fixes the speculative depth at `--spec-k` (instead of following measured step times) and admits requests in waves, so the same requests give the same text every run; it also turns prefix caching off. Set `--spec-k` with it: without it the depth is fixed at 8 on a GB10, which is much slower.
- `--spec-k` (`3` in the table above): Maximum draft tokens per sequence and step; with `--deterministic`, the fixed depth.
- `--dense-fp8` (fast command): FP8 copies (one scale per row, made at load) of the BF16 dense projections (attention, DeltaNet, shared expert), read by decode and verify steps. Output-moving.
- `--dense-fp8-prompt` (fast command, with `--dense-fp8`): prompt steps read the copies too, as W8A8 GEMMs on the FP8 tensor cores; the BF16 originals are not loaded.
- `--head-fp8` (fast command, with `--dense-fp8`): an FP8 copy of the BF16 output head for the steps that read the dense copies; the BF16 head stays for the drafters.
- `--hc-fp8` (fast command, with `--dense-fp8`): FP8 copies of the hyper-connection mixers' down and up matrices for steps of 1-8 tokens.
- `--hc-bf16` (fast command): prompt steps keep the hyper-connection streams in BF16 between the mixers (half the stream bytes).
- `--nvfp4-a4 experts` (fast command): prompt steps of over 256 tokens run the routed experts W4A4 on the block-scaled FP4 tensor cores (activations quantized to NVFP4).
- `--nvfp4-expert-rows-bf16` (fast command): prompt steps store the experts' down-projection rows as BF16 instead of F32.
- `--nvfp4-a4-expert-stationary`, `--nvfp4-a4-gateup-stationary` (fast command, with `--nvfp4-a4 experts`): the W4A4 down and gate/up GEMMs keep each token tile in shared memory and walk the expert's row tiles over it. Same output as without them.
- `--gdn-state bf16`: the DeltaNet layers' recurrent states in BF16 between steps (computed in F32, rounded on store); half the state traffic of decode and verify steps. Output-moving. Not with tensor parallelism.
- `--qsa-scores-mma`: the sparse-attention indexer's prompt-step scores on the tensor cores (F16 high and low parts). Output-moving (FP32-level).
