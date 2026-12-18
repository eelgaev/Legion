---
title: Muse Glimmer 30B: two drafts each at 12 and 16 users
time: 2026-12-17T14:16Z
description: On one DGX Spark, Muse Glimmer 30B with its DFlash drafter now drafts two tokens per user past the batch gate instead of none: 12 users +24%, 16 users +11%.
prs: 425
tags: dgx-spark, sm120, muse
old-chart-notes: true
---
Muse Glimmer 30B on one DGX Spark (GB10) with its DFlash drafter used to stop drafting at 11 users. At 12 and 16 users, it was 2-3% slower than having no drafter. Now, users past that gate still draft up to two tokens, and the verify step only checks those. 12 users now decode at 142 tok/s instead of 115 (120 without a drafter), and 16 users at 165 instead of 148 (153). Single user output remains the same.

## Where the 2-3% went

I profiled a 12-user burst of identical requests with and without the drafter. The middle of the round was the same, but the edges differed. Prompts arrive four at a time. While the first few were decoding with under 11 users, they drafted deep. Their verify steps (16 rows per user) and draft passes ran between the steps of other prompts without kept CUDA graphs. This delayed the first token of the last prompt by about 0.2 s. In a 13 s round, that is 1.5%. The rest came from the drafter trying to keep up with every user's rows on gated steps.

## What changed

I made two changes for drafters where depth follows acceptance (DFlash, not MTP heads):

- `--spec-gated-depth`: past `--spec-max-batch`, each user can still draft this many tokens. The verify step pads to this depth instead of the full 16-token block. On a GB10, a dense 30B verify step with three rows per user costs nearly the same as one row. Since one draft pass covers all users, short drafts are worth it even at 16 users (about 1.4 extra tokens per verify step). This defaults to 2 for Muse Glimmer's DFlash drafter on one integrated GPU and 0 elsewhere. Depth 1 performed similarly at 12 users and 4-6% worse at 16.
- `--spec-gate-queued` (default on): the gate now counts prompts waiting in the queue along with users already decoding. This prevents deep drafting during admission when a burst exceeds the gate.

```chart
max: 174
widths: whole
title: Muse Glimmer 30B UD-Q4_K_XL + DFlash drafter, one DGX Spark (GB10)
note: total tok/s, 128 tokens per request at temperature 0, mean of 2 rounds; before = main with the drafter, after = this change (two sessions on the same box the same day). Without a drafter: 8 users 93.0, 12 users 118.5, 16 users 152.1. The 12 and 16 user bars are from the final build (its own session: no drafter 119.8 / 153.1); its two 16-user rounds were 157.8 and 172.1.
series: before | after
1 user | same text | 23.2 | 23.2 (+0%)
4 users | | 63.8 | 63.6 (+0%)
8 users | drafting as before | 100.8 | 99.3 (-1%)
12 users | | 114.7 | 142.3 (+24%)
16 users | | 148.3 | 165.0 (+11%)
```

I measured these on 2026-12-14 and checked again on 2026-12-17 after bringing the change onto current main (another Spark, one session, 2 rounds): 12 users 138.5 tok/s vs 113.4 before (117.0 without a drafter), 16 users 170.6 vs 146.5 (150.5), one user still the same text. The two new options only apply to model drafters such as DFlash; n-gram drafting, MTP heads and runs without a drafter behave as before.

Performance for 1 to 8 users is the same as before (8 users varies by a few tok/s depending on how many users draft during admission). The change is in [#425](https://github.com/eelgaev/Legion/pull/425).
