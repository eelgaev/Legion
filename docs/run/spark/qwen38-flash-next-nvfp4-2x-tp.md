# Qwen3.8-Flash-Next NVFP4: 2x DGX Spark (tensor parallel)

[Back to the performance tables](../../../README.md#performance). How these runs were measured: [docs/run/README.md](../README.md). Send in your own numbers: [two machines](../../bench.md#two-machines).

`--model` is the downloaded snapshot of `nvidia/Qwen3.8-Flash-Next-NVFP4` on each Spark. One process per Spark.
Rank 0 serves HTTP; `--tp-peers` lists the two ranks' addresses on the QSFP link (rank 0 first) and is the same on
both. MTP uses the checkpoint's own head, so there is no `--spec-draft` file. Decode (46-61 tok/s at 1 user, median
53.5; 125.4 at 4, 265.3 at 16; deterministic client) and prefill (3,611 / 3,689 / 3,590 tok/s at 8K / 32K / 123K),
2026-12-11, medians over three sessions (2026-11-20: 46-60, 53.4 / 125.3 / 262.3 decode, 3,515 / 3,551 / 3,381
prefill; the gain since is in prefill):

```sh
# rank 0
legion serve \
  --model nvidia/Qwen3.8-Flash-Next-NVFP4 \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 262144 \
  --kv-cache-tokens 262144 \
  --prefix-cache-states 0 \
  --max-batch-tokens 4608 \
  --prefill-even \
  --warmup-prompt 13824 \
  --tp-wire bf16 \
  --tp-seq-par 1024 \
  --tp-profile 1 \
  --gdn-mma \
  --spec mtp \
  --spec-draft-vocab 65536 \
  --spec-k 2 \
  --tp-mtp-chain \
  --tp-mtp-local-rows \
  --spec-fixed \
  --tp-moe-ep \
  --prefill-slots 16 \
  --tp-rails 2 \
  --tp-head-split \
  --tp-commit-in-verify-min-seqs 8 \
  --ngram-keep-awake-ms 20 \
  --ngram-keep-awake-for 3600 \
  --tp-rank 0 \
  --tp-peers <rank0-ip>:7619,<rank1-ip>:7619
# rank 1: the same without --port, with --tp-rank 1
```

With `--tp-commit-in-verify-min-seqs 8` (2026-11-21, 2x ABBA vs the command without it): 16 users 260.6 -> 268.2 tok/s (+2.9%), 4 users / 1 user / prefill tie, same --deterministic output.

Measured against vLLM 0.33.0 with tensor parallel 2, MTP and CUDA graphs on the same two Sparks (2026-11-04:
43-58 (median 48.2) / 116.8 / 248.5 tok/s decode, 3,174 / 3,257 / 3,135 tok/s prefill); its command is in
[other engines](../other-engines.md).

`--tp-commit-in-verify-min-seqs 8` (in the command since 2026-11-21, on both ranks). After a verify step of 8 or more
sequences, each rank advances its gated DeltaNet states inside the next verify step instead of in a commit of its
own, so the states go through memory once less per round. 16 users: 248.2 -> 256.3 tok/s (median of 6 rounds
each from one binary, three sessions in alternating order; every round is above the round without the flag at the
same place of its session, +3.7% on average, while the rounds' ranges, 243-255 and 252-265, still overlap), same
output. Steps of fewer sequences run as without the flag (1 and 4 users: 49.2 -> 49.9 and 120.7 -> 122.6, inside
what the rounds spread), so the numbers above are without it. `--gdn-state-defer --gdn-state-defer-min-seqs 8` on
top (such steps also leave the states unwritten while the stored tokens have room) reads 257.0 at 16 users (rounds
256-268, 1 and 4 users 49.4 and 120.7), same output: about 1 ms less per verify step, which these rounds cannot
tell from the flag alone. On 2026-11-20's main the flag alone is a tie at 16 users. In two sessions in alternating
order it measured 263.1 / 264.7 tok/s against 263.0 / 256.8 without it. The 16-user cycle shrinks only about 1%,
because the commit moves into the verify step instead of going away. 1 and 4 users and prefill were unchanged.

## DFlash 2

`--spec dflash` with [Inco AI's DFlash 2 drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)
(Apache-2.0, 1.2 GB, read as shipped) instead of the checkpoint's MTP head. The drafter proposes up to 7 tokens in
one pass; it reads the mean of the four residual streams after layers 5, 15, 25, 35 and 45, which Legion picks from
its config (`--spec-draft-taps`). `--spec-draft` is the downloaded snapshot, on both Sparks:

```sh
# rank 0
legion serve \
  --model nvidia/Qwen3.8-Flash-Next-NVFP4 \
  --port 8090 \
  --device cuda \
  --max-seqs 16 \
  --ctx-size 262144 \
  --kv-cache-tokens 262144 \
  --prefix-cache-states 0 \
  --max-batch-tokens 4608 \
  --prefill-even \
  --warmup-prompt 13824 \
  --tp-wire bf16 \
  --tp-seq-par 1024 \
  --tp-profile 1 \
  --gdn-mma \
  --spec dflash \
  --spec-draft incoai/Qwen3.8-Flash-Next-DFlash2 \
  --spec-draft-weights q8_0 \
  --spec-draft-lm-head q4 \
  --spec-gate-cost-model off \
  --tp-draft-split \
  --tp-moe-ep \
  --prefill-slots 16 \
  --tp-rails 2 \
  --tp-head-split \
  --tp-commit-in-verify-min-seqs 8 \
  --ngram-keep-awake-ms 20 \
  --ngram-keep-awake-for 3600 \
  --tp-rank 0 \
  --tp-peers <rank0-ip>:7619,<rank1-ip>:7619
# rank 1: the same without --port, with --tp-rank 1
```

The fast version reads 8-bit copies of the BF16 weights, as the vLLM recipe below does for most of them (opt-in,
output-moving; both ranks). Change two values of the command above and add the rest:

```sh
  --max-batch-tokens 8704 --warmup-prompt 26112 \
  --dense-fp8 --dense-fp8-prompt --hc-fp8 --hc-fp8-mma=5 --head-fp8 --fp8-sliced-k \
  --hc-bf16 --nvfp4-expert-rows-bf16 --nvfp4-mm legion \
  --shexp-side --qsa-pool-pad-steps 64 --spec-block-window on
```

2026-12-24, commit b3dc1e94, two starts, the fixed prompts of the other rows, without the two keep-awake flags:

| | 1 user, median (range) | 4 users | 16 users | Prefill 8K | 32K |
|---|--:|--:|--:|--:|--:|
| this command | 82.3 (63-123) | 142.7 | 271.3 | 4,847 | 4,919 |
| the fast command of 2026-12-23 | 73.7 (61-107) | 134.5 | 280.8 | 3,820 | 3,841 |

- The older command had `--max-batch-tokens 4608 --warmup-prompt 13824`, `--fp8-small-batch-gemv`, and none of `--hc-fp8-mma`,
  `--hc-bf16`, `--nvfp4-expert-rows-bf16`, `--shexp-side`, `--qsa-pool-pad-steps` and `--spec-block-window`.
- Between the two, the second half of the QSFP port went from RDMA MTU 1024 to 4096 ([cable guide](../../dgx-spark-cable.md)). That
  alone is about 3% on prompts. The vLLM numbers below are from before.
- 16 users: 271.3 is the median of six rounds (260-283), after 1 and 4 users on the same server. On a fresh server both commands
  read 282, eight rounds each.
- `--hc-fp8-mma-max 32`, newer than these numbers: 4 users write 4-6% faster at a fixed depth of 6 drafts (two starts each way).
- Against the weights as shipped, the 8-bit set has a KL divergence of 0.016 (32 texts, 12,744 positions, steps of 28 tokens).
- For 4 to 16 users, newer still (#744): `--hc-fp8-mma-max 128 --hc-bf16-steps 9 --shexp-side-max 32` instead of
  `--hc-fp8-mma-max 32` makes their verify steps shorter; prompts read as fast as before. `--shexp-side-max` keeps the
  output, the other two move it: the whole set's KL divergence is then 0.022 in steps of 112 tokens, against 0.021 with
  the 32-token limit.

The tables below are from 2026-12-23, with the older fast command.

Two DGX Sparks, 2026-12-23, greedy, 16 sequences, prefix caching off, every row on the same pair of boxes, one
server start a row (vLLM two). Prose and code are [sparkDash](https://github.com/MiaAI-Lab/sparkDash)'s decode test,
which the vLLM recipe reports (thinking off, 400 forced tokens a request, total tok/s after the first token, median
of 3 rounds); "fixed prompts" is the deterministic client of the other rows (8 prompts, half of them with thinking;
the median request at 1 user, the total at 4 and 16):

| 1 / 4 / 16 users | Prose | Code | Fixed prompts |
|---|--:|--:|--:|
| Legion, no drafting | 29.6 / 88.8 / 236.5 | 29.7 / — / — | 29.5 / 85.3 / 216.5 |
| Legion, MTP (the command at the top) | 57.7 / 149.7 / 336.4 | 66.5 / 170.8 / 344.6 | 53.5 / 125.4 / 265.3 (2026-12-11) |
| Legion, MTP, adaptive depth (`--spec-gate-cost-model off` instead of `--spec-k 2 --spec-fixed`) | 68.5 / 149.2 / 352.6 | 107.8 / 198.0 / 413.6 | 61.5 / — / — |
| Legion, DFlash 2 | 70.4 / 152.7 / 363.4 | 120.3 / 249.4 / 482.1 | 55.9 / 126.3 / 264.8 |
| Legion, DFlash 2, fast | 85.7 / 169.9 / 347.4 | 142.5 / 275.3 / 498.7 | 73.7 / 134.5 / 280.8 |
| vLLM 0.35.0, the recipe | 93.4 / 175.4 / 386.5 | 158.7 / 299.9 / 584.2 | 77.2 / 141.7 / 252.7 |

| Prefill, one request | 8K | 32K | 254K |
|---|--:|--:|--:|
| Legion, no drafting | 3,742 | 3,516 ¹ | 3,470 ¹ |
| Legion, MTP | 3,890 | 3,933 | — |
| Legion, DFlash 2 | 3,914 | 3,955 | 3,658 |
| Legion, DFlash 2, fast | 3,820 | 3,841 | 3,528 |
| vLLM 0.35.0, the recipe | 4,508 / 2,708 ² | 4,699 / 2,913 ² | 3,463 / 3,033 ² |

¹ With one Spark at 82 °C, after the fast row in the same session. ² Its two starts; the first request after a start
reads 2,753 / 1,120.

With the weights as shipped, DFlash 2 beats the MTP command on every prose and code cell, most on code (1 user 66.5
-> 120.3), and is about level with it on the fixed prompts. Part of that is the MTP command's fixed 2 drafts: with
adaptive depth MTP reads 68.5 and 107.8 at 1 user, and on the fixed prompts it is ahead of DFlash 2 (61.5 against
55.9). At 4 and 16 users DFlash 2 keeps its lead on code (249 against 198, 482 against 414).

vLLM's recipe is ahead of the fast command at 1 user (9% on prose, 11% on code, 5% on the fixed prompts), on prose
and code at 16 users (11% and 17%), at 4 users (3-9%) and on 8K and 32K prompts in its better start. The fast
command is ahead at 16 users on the fixed prompts (11%) and on the 254K prompt.

vLLM here is [WeCodePixels' recipe](https://github.com/WeCodePixels/qwen38-flash-next-dual-spark) (its command is in
[other engines](../other-engines.md#qwen38-flash-next)): the same drafter at a fixed 6 drafts, FP8 copies of the
dense projections and mixers, an NVFP4 copy of the output head for the drafter and one-shot RDMA sums. Its authors
measured 97 / 185 / 393 (prose) and 159 / 326 / 588 (code) on their own pair.

Where a round goes at 1 user on code (7 rows, rank 0, one profiled run of the fast command before `--nvfp4-mm
legion`, `--head-fp8` and the split head under `min_tokens`): routed experts 15.9 ms, FP8 dense projections 9.0,
mixers 5.6, output head 5.1, the drafter 2.9, the rest about 10, and 6.8 ms idle, 4.0 of it waiting at the sums for
the rank whose experts were picked more. Since then the mixer kernels take 43 instead of 71 us each at 7 rows (the
same bits), and a round is 47 ms on code (6.8 tokens) against about 40 for vLLM (6.3 tokens).

- `--spec` (`dflash`), `--spec-draft`: the drafter, on both ranks (with `--tp-draft-split` each loads its share).
- `--spec-draft-weights` (`q8_0`), `--spec-draft-lm-head` (`q4`): the drafter's matrices and the target's output
  head it scores with, as 8-bit and 4-bit copies made at load. Drafts only: every token is verified by the full
  model.
- `--spec-gate-cost-model` (`off`): keeps drafting at 8 or more users, at the depth the measured step costs pick.
- `--tp-draft-split`: both Sparks run each draft round, each with half of the drafter's FFN rows (and of its 4-bit
  head where that splits). About 2 ms less a round at 1 user than with rank 0 drafting alone.
- `--spec-draft-taps` (`auto`): what the drafter reads. RadixArk's Qwen4-35B-A3B drafter reads the next layer's
  block input instead; `auto` tells them apart by the checkpoint.
- `--hc-fp8`, `--head-fp8`: 8-bit copies of the hyper-connection mixers (steps of up to 8 rows) and of the output
  head, whole on both ranks.
- `--fp8-small-batch-gemv`, `--fp8-sliced-k`: 8-bit matmuls of 5-64 rows on kernels that read at memory speed.
  Without them a 7-row verify step gains little from the 8-bit copies.
- `--nvfp4-mm` (`legion`): the grouped expert kernels also at 2-8 rows, where they skip the pairs of the other
  rank's experts that ggml's kernel computes with a zero weight (one run each: 1 user 77 / 134 -> 86 / 143 tok/s on
  prose / code, 4 users 131 / 257 -> 170 / 275).

Tried and slower: a 4-bit drafter (`--spec-draft-weights q4`: 87 / 131 instead of 86 / 143), and a drafter over the
shipped token list (1 user 73 / 117 instead of 78 / 133: too many tokens outside the list). The list was a test build:
`--spec-draft-vocab-list` is for one machine, with `--tp-rank` it is ignored with a warning. `--dense-fp8` and `--dense-fp8-prompt` alone are on the
[one-Spark page](qwen38-flash-next-nvfp4-1x.md#what-each-flag-does).

## MTP command, more options

### FP8 dense projections

`--dense-fp8` and `--dense-fp8-prompt` (opt-ins, output-moving, described on the
[one-Spark page](qwen38-flash-next-nvfp4-1x.md)) work here too; give both ranks the same flags (a rank that
differs from rank 0 refuses its hello). Each rank makes the FP8 copies of its own share of the BF16 dense
projections at load. A weight cut by output rows (query + gate, key, value, the DeltaNet `qkv` and `z`, the
shared expert's gate and up) keeps its rows' scales. A weight cut by input columns (the attention and DeltaNet
outputs, the shared expert's down) keeps the whole row's scale on both ranks, so each rank's codes are exactly
the one-Spark copy's codes for its columns; only the order of the sums differs, as it does for the BF16
weights. Each rank holds its share of the copies, and with both flags the BF16 originals of its share are not
loaded.

With the command above (2026-11-24, one session per pair of arms, deterministic client, 1 user x2, 4 and 16 users
x1, prefill two requests after the 8K warm-up): without the flags 1 user median 53.2-53.9, 4 users 124.4-124.8,
16 users 245.1-250.0, prefill 8K 3,514-3,526 and 32K 3,526-3,549 tok/s. `--dense-fp8`: 1 user 59.5-60.4
(+12%), 4 users 127.3, 16 users 263.5, prefill 8K 3,525 and 32K 3,517. `--dense-fp8 --dense-fp8-prompt`: 1 user
61.5-62.3 (+16%), 4 users 127.0, 16 users 245.4, prefill 8K 3,548 and 32K 3,558. Prefill moves less than on one
Spark: a prompt step here waits on its sums over the link, which the FP8 GEMMs do not shorten. Rank 0's free
memory at load: 75.2 GiB without the flags, 73.1 with `--dense-fp8`, 76.4 with both.

### Keep the SSD awake between requests

`--ngram-keep-awake-ms 20 --ngram-keep-awake-for 3600` (in the commands above since 2026-12-24, off by default, same
output; the numbers above are from before). The n-gram table is read from
rank 0's SSD, and that SSD reads at about half its speed after a few seconds without a read. A new prompt then waits
longer for its rows. With the two flags Legion reads one 4 KiB page whenever nothing was read for 20 ms, for an hour
after the last request. Only rank 0 needs them: rank 1 gets its rows from rank 0. It reads the table itself only if
that connection fails.

Six new prompts of 6.6K to 8.2K tokens (docs, Rust and Python; 2026-12-24, the fast DFlash 2 command with
`--max-batch-tokens 8704 --warmup-prompt 26112 --hc-bf16 --nvfp4-expert-rows-bf16`), two starts each way in turn, mean tok/s:

| Pause before the prompt | Without | With |
|---|--:|--:|
| 5 s | 4,043 / 4,137 / 4,139 | 4,167 / 4,389 / 4,338 (+3 to +6%) |
| 30 s | 4,322 / 4,321 / 4,323 | 4,537 / 4,528 / 4,495 (+4 to +5%) |

The cost is about 50 reads (200 KB) a second while the server waits. The SSD can't go to sleep in that time, which
takes some power; how much is not known, the Spark has no sensor for it. Other SSDs were not measured. With the table
in RAM (`--ngram-ram all`) the flags do nothing.

### Images

The checkpoint's vision tower (`model.visual.*`) loads on rank 0 only, and rank 0 encodes on its GPU; rank 1
gets each image's rows from rank 0 over the control connection, once per request. 2026-11-19, the command
above with `--deterministic`: a 1024 × 768 image (768 image tokens) encodes in 0.35 s and its first token comes
1.0 s after the request (0.65 s when the same image is sent again, its rows from the cache); 800 × 600 encodes
in 0.15 s (TTFT 0.69 s). Greedy answers to the five test images equal one Spark's. Text-only requests give the
same output as with `--no-mmproj`, at the same speed (with the CPU tower on rank 0: 8K prefill 3,515-3,546
tok/s against 3,528-3,530, 32K 3,526-3,552 against 3,532-3,545, 1 user 52.1-52.4 tok/s against 51.7-52.1; with
the GPU tower, `--deterministic` 16 / 4 / 1 users 266.4 / 123.2 / 49.7 tok/s against 267.0 / 122.3 / 49.9 with
the CPU tower).

## What each flag does

- `--max-seqs` (`16`): How many requests are decoded at once (continuous batching). Set to the highest concurrency the benchmark uses.
- `--ctx-size` (`262144`): Maximum tokens per sequence (prompt plus output). The model's full native context (also the default when the flag is left out). The KV cache is shared, so short requests do not reserve it.
- `--kv-cache-tokens` (`262144`): Size of the shared KV cache in tokens (all sequences plus the prefix cache). At least `--ctx-size`, so one request can use the full context; shorter requests share it.
- `--prefix-cache-states` (`0`): Saved recurrent states for prefix caching; `0` turns prefix caching off. Measurement only, so repeated benchmark prompts are not answered from the cache. Drop it for normal use.
- `--max-batch-tokens` (`4608`): Tokens per forward pass (decoding sequences plus prompt chunks). A bigger step amortizes each MoE step's expert reads over more prompt tokens.
- `--prefill-even`: Splits a long prompt into equal steps instead of full steps plus a short last one, because a short MoE step still reads every routed expert.
- `--warmup-prompt` (`13824`): Runs one prompt of about this many tokens before taking requests, so compute buffers (and, with `--tp-rank`, the network exchange buffers) are allocated at full size up front instead of during the first real prompt.
- `--tp-wire` (`bf16`): `bf16` sends large prompt-step sums at half the bytes over the single QSFP link; decode steps stay F32. Prompt output drifts slightly from F32 (all ranks still agree).
- `--tp-seq-par` (`1024`): Prompt steps of at least this many tokens also split the per-token work by tokens (sequence parallelism), so each Spark runs the hyper-connection mixers on only its share of the tokens.
- `--tp-profile` (`1`): Logs where step time goes (compute, waiting for the other rank, sends) every N steps. Measurement only, not needed for normal use.
- `--gdn-mma`: Gated DeltaNet layers of long prompts run on Legion's chunked tensor-core kernel even for head counts where ggml uses its per-token kernel. Same bits, faster prefill.
- `--spec` (`mtp`): Speculative decoding drafter. `mtp` uses the model's own multi-token-prediction head to draft tokens that one verify step then checks, which raises decode speed without changing greedy output. The NVFP4 checkpoint ships its head, so no `--spec-draft` file is needed.
- `--spec-draft-vocab` (`65536`): The MTP head scores only the first N vocabulary entries while drafting, reading N rows of the output head instead of all of them. Drafting gets cheaper; the verify step still checks against the full vocabulary, so output does not change.
- `--spec-k` (`2`): Maximum draft tokens per sequence and step.
- `--tp-mtp-chain`: Rank 0 sends a whole draft round as one request and every rank runs the round's further MTP passes on its own, instead of one network round trip per pass.
- `--tp-mtp-local-rows`: The other ranks read the MTP head's input rows from their own copy of the step output instead of receiving them from rank 0 (for prompt chunks and, with `--tp-mtp-chain`, for decode draft rounds too). Draft rounds also let the other
  ranks start their n-gram reads early, and the other ranks skip the output head (rank 0 samples): 16 users
  231.7 -> 240.5 tok/s, 4 users 111.7 -> 113.7, same output.
- `--spec-fixed`: Always drafts `--spec-k` tokens: turns off the depth policy's acceptance adaptation and its batch gate.
- `--tp-moe-ep`: Expert parallelism inside tensor parallelism: each expert lives on one rank, so its fixed cost is paid once instead of on both Sparks. Each rank reads and repacks only its own NVFP4 experts at load. The checkpoint's per-expert scales keep its experts
  on Legion's grouped NVFP4 kernels, which skip the other rank's (token, expert) pairs, so each rank computes only
  its own experts' pairs (steps of up to 8 tokens, such as 1-user decode, still compute them on the rank's first
  expert with a zero router weight, so they add nothing). In prompt steps the weighted expert sum and the shared
  expert's gate then run as one kernel that skips the other rank's zero-weight rows (prefill +4-5%, same bits).
  Since nothing then reads the other rank's rows, the grouped kernels no longer write zeros into them (prefill
  another +4-5%, same bits).
- `--prefill-slots` (`16`): How many prompts are read in one step (default 4). At 16, sixteen requests arriving
  together start decoding in the same step instead of four per step (16 users: 234.9 instead of about 223 tok/s in
  the same session without it; 1 and 4 users and prefill are unchanged). Batches change, so with several users
  greedy text can differ from the default's (as it already does between runs).
- `--tp-rails` (`2`): Each Spark's QSFP port is two RDMA devices, one per PCIe link of about 108 Gb/s. With
  `2`, prompt-step sums of at least 1 MiB go in 1 MiB pieces over both devices instead of only the one on the
  `--tp-peers` address (the second needs no IP address). Prefill +2% (2,523 / 2,609 / 2,506 tok/s before);
  decode steps stay on the first device, and the same bytes arrive, so output does not change.
- `--tp-head-split`: The output head reads its whole weight every step (1.27 GB here) and only rank 0 ran it. With
  this, a greedy decode or verify step computes it as two halves of the vocabulary, one on each Spark, and rank 0
  keeps the better of the two candidates per row. Same output (the pick and its tie order are the whole head's).
  Decode 41-53 / 116.4 / 242.8 -> 44-58 / 121.8 / 248.6 tok/s at 1 / 4 / 16 users in the same sessions; prefill
  unchanged. Requests with sampling or log probabilities keep the whole head on rank 0.
- `--tp-commit-in-verify-min-seqs` (`8`): After a verify step of 8 or more sequences, each rank advances its gated DeltaNet states inside the next verify step instead of in a separate commit pass. Same output; steps of fewer sequences run as without it.
- `--ngram-keep-awake-ms` (`20`), `--ngram-keep-awake-for` (`3600`): New prompts after a pause read 3-6% faster, because the SSD with the n-gram table stays awake; for that Legion does about 50 small reads a second while idle, for an hour at most ([details](#keep-the-ssd-awake-between-requests)).
- `--tp-rank` (`0`): This process's rank in tensor parallelism across machines (one process per DGX Spark). Rank 0 serves HTTP.
- `--tp-peers`: Every rank's `ip:port` on the QSFP link, in rank order, identical on all ranks.
