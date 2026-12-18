---
title: MTP drafts over a 24,000-token list
time: 2026-12-14T10:56Z
description: --spec-draft-vocab-list builtin: the Qwen4 MTP head scores Basalt's 24,000-token draft vocabulary instead of all 248,320 rows, and one user gets 6-8% faster on a DGX Spark.
prs: none
tags: dgx-spark, sm120, qwen4-35b-a3b
general: true
old-chart-notes: true
---
With `--spec mtp` on Qwen4-35B-A3B, every draft the MTP head makes ends in the output head: 248,320 rows, scored for every drafted token. Most of those tokens never come up. Legion can now draft over a fixed list of 24,000 tokens instead (`--spec-draft-vocab-list builtin`), which cuts a draft pass on a DGX Spark from 2.0 ms to 0.8 ms. One user gets 6-8% faster across chats, code, prose and structured output.

<div class="stats">
<div class="stat"><b>2.0 → 0.8 ms</b><span>one MTP draft pass, Qwen4-35B-A3B NVFP4 on a DGX Spark</span></div>
<div class="stat"><b>+8%</b><span>structured output, 1 user</span></div>
<div class="stat"><b>+6%</b><span>3 chats, 1 user</span></div>
</div>

## Where the list comes from

The idea and the list are Basalt's ([jesdga95/basalt](https://github.com/jesdga95/basalt), MIT). Its converter gives the Qwen4 MTP drafter a draft vocabulary: the 24,000 tokens Qwen4-35B-A3B generates most over chat, writing, math, structured output, code and tool calls, plus the control tokens. Legion ships that list as it is and uses it the same way: at load it copies those rows of the output head (4-bit on the GB10, where the MTP head already drafts from a 4-bit copy), and the head's pick is mapped back to its token id on the GPU. Every draft is still checked by the full model with its whole head, so nothing outside the list is lost from the output; it just never gets drafted. `FILE` instead of `builtin` takes your own list.

```chart
title: Qwen4-35B-A3B NVFP4, one DGX Spark, 1 user
note: tok/s, adaptive MTP, main vs `--spec-draft-vocab-list builtin`, medians of 3-6 servers.
series: main | with the list
Structured | count to 200, a JSON list | 85.2 | 92.2 (+8%)
Code | a Python LRU cache, a C parser | 75.0 | 80.2 (+7%)
Prose | an explainer, a short story | 55.9 | 60.0 (+7%)
Chats | the 3 standard chats, mean | 67.1 | 71.1 (+6%)
```

4 users 146.0 → 148.3 tok/s, 16 users 316.4 → 314.4 (the same within run-to-run noise), prefill unchanged.

## Deeper windows don't pay here

Basalt drafts wide windows, so I measured what deeper ones would buy Legion. With 8 drafts on every step, the 4th draft was kept on at most 11% of steps on any prompt (counting to 200 included), and the 5th on at most 5%; each extra verify row costs about 0.8 ms on the Spark, so 8 drafts ran 18-24% slower than the adaptive depth. The adaptive depth already stops at 2-3 drafts, and it keeps doing that with the cheaper passes. Basalt's lead on one user comes from a faster base step and drafts that hold up further, not from the window size alone.

## What it costs

26 MiB of VRAM for the copy. A token the list lacks (names in a JSON list, say) can't be drafted, so acceptance dips a little on such text; the cheaper passes more than make up for it in every prompt I ran. The draft probabilities are over the list's tokens, so the draft depth can come out differently from main's: replies with the flag can differ from main's even with `--deterministic`. With a fixed width (`--spec-fixed --spec-k 8 --spec-p-min 0`) every reply I checked was byte-identical to main's. It's opt-in for now, for the qwen4exp MTP head on one machine.
