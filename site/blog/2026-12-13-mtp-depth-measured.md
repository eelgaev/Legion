---
title: MTP drafting that prices each depth from what it measures
time: 2026-12-13T09:16Z
description: Adaptive MTP depth now picks how far to draft from each user's own measured tokens per millisecond: up to +7% at 4 users on Spark and V100, with one user unchanged or better.
prs: 401
tags: dgx-spark, ac922, v100, sm70, sm120, gemma4, qwen4-35b-a3b
general: true
old-chart-notes: true
---
With `--spec mtp`, Legion picks how many tokens to draft ahead on every step. It now makes that pick from what it measures on your machine: how many tokens each depth actually gets accepted, and how long each depth's steps really take, host time included. Four users now get up to 7% more tokens per second on a DGX Spark and on two V100s, and one user stays the same or gets a little faster. It's the default with `--spec mtp`, so there's nothing to turn on.

<div class="stats">
<div class="stat"><b>+7.3%</b><span>4 users, Qwen4-35B-A3B Q4_K_M on 2x V100 (AC922)</span></div>
<div class="stat"><b>+4.9%</b><span>4 users, Qwen4-35B-A3B NVFP4 on one DGX Spark</span></div>
<div class="stat"><b>+5.7%</b><span>4 users, Gemma 4 31B on 2x V100</span></div>
</div>

## Drafting deeper isn't always better

The MTP head drafts tokens one after another, and the model checks them all in one verify step. A deeper draft gets more tokens when the guesses are right, but each extra draft costs a head pass and makes the verify step wider. Whether it pays depends on the text (code is easy to guess, prose less so) and on the GPU: on a Spark a wider verify step costs almost nothing, on a V100 it costs more. So the depth can't be a fixed number.

Legion already adjusted the depth as it went. Now each user's depth is priced from that user's own last chains: the tokens per step it got at each depth, against the same chains one draft shorter, at the step time it measured for each depth. A batch of users also tries the next depth early, so four users climb to the depth that pays in a dozen steps instead of sitting one below it ([#401](https://github.com/eelgaev/Legion/pull/401)).

## The V100 caught it

The first version was tested on a Spark and looked good. On the AC922 overnight, one user got 3-4% slower with Qwen4-35B-A3B, and up to 7% slower in Gemma chats. The cost model only counted GPU work, so it missed the 0.5-0.9 ms of host time every V100 step pays. That made one draft look cheaper than it is, and the policy dropped to depth 1 on half the steps, where main does it on a fifth. Now the host share of a step is measured too (only on steps that keep the same shape and have no prompt work in them), a user that dropped can climb back at its own long-run rate, and one user always gets to try the next depth up. Same night, both models pass on both machines.

```chart
title: 4 users decode, before and after
note: tok/s, main vs #401, same docs commands. Gemma is the fixed-prompt 4-user run.
series: main | \#401
Qwen4-35B-A3B | 2x V100, Q4_K_M | 156.8 | 168.3 (+7.3%)
Qwen4-35B-A3B | DGX Spark, NVFP4 | 155.9 | 163.5 (+4.9%)
Gemma 4 31B | 2x V100, QAT Q4_K_XL | 154.3 | 163.1 (+5.7%)
```

One user: Qwen4-35B-A3B on the V100s +1.0%, on the Spark (NVFP4) +0.5% in chats and +2.0% decoding after an 8K document; Gemma +0.2% on fixed prompts and +2.6% on the code chat. 16 users and prefill don't move. On the Spark, Qwen4-35B-A3B Q5_K_M now runs adaptive again in the run docs instead of `--spec-k 1`: chats are within half a percent and the long-document recall test gets 18% faster.

## What it costs

Nothing to set up. Text with drafting on depends on the depth anyway, so replies can differ from before. When you need the same bits every run, `--deterministic` still gives them (it fixes the draft width and the other things that can move a reply); `--spec-fixed` alone only fixes the draft width. One honest note: in my three Gemma chats on the V100s the middle one wrote different text and came out 3.7% slower; all three together took the same time as before.
