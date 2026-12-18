---
title: Qwen4-35B-A3B: decode kernels launched early, +1.7% for one user
time: 2026-12-16T01:16Z
description: The small Legion kernels of the decode chain now use programmatic dependent launch on a GB10: one-user decode +1.7%, same output.
prs: none
tags: dgx-spark, sm120, qwen4-35b-a3b
old-chart-notes: true
---
A one-user decode step of Qwen4-35B-A3B on a DGX Spark runs about 1,550 kernels. ggml's matvecs and Legion's router and expert kernels already used programmatic dependent launch (PDL), where the GPU sets up the next kernel while the current one is still running. About 440 small Legion kernels a step still launched the plain way and waited for the full launch gap: the hyper-connection mixer's combine-and-norm, low-rank gate and mix, the DeltaNet conv, gate prep and recurrence, and QSA's decode attention, combine and select. They now take the same PDL launch, the same pattern Legion's GLM decode uses (#594), and they wait for the kernel ahead before their first read. The DeltaNet recurrence also asks its slice of the state into L2 before it waits. It's on by default on compute capability 12.x (GB10, RTX 50). Nothing to turn on.

<div class="stats">
<div class="stat"><b>+1.7%</b><span>one-user decode without drafting, 38.81 → 39.47 tok/s</span></div>
<div class="stat"><b>~440</b><span>kernel boundaries a step that now overlap their launch</span></div>
<div class="stat"><b>0</b><span>output bits changed: chats, deterministic runs at depth 0 / 1.5K / 4K, long 8K / 32K answers, and MTP deterministic runs at 1, 4 and 16 users hash the same</span></div>
</div>

## Why the output can't move

Each of these kernels starts with `griddepcontrol.wait`, before it reads or writes anything. That instruction returns only when the kernel ahead has finished and its writes are visible, which is what a plain launch guarantees too. Only then does the kernel let the next one launch. The arithmetic and its order don't change. The one thing that runs before the wait is an L2 prefetch hint for the recurrent state, and a prefetch reads nothing back.

```chart
title: Qwen4-35B-A3B NVFP4 (RadixArk safetensors), one DGX Spark, docs command
note: total tok/s; 1 user: 3 greedy chats x 384 tokens on 3 servers a side; 4 and 16 users: 256 tokens a request, 4-10 rounds over 2-3 servers a side.
series: before | now
1 user | no drafting | 38.81 | 39.47 (+1.7%)
```

With 4 and 16 users (114.5 and 275 tok/s), with MTP drafting, and in prefill, the numbers stay where they were. Those steps are bound by weight and state bandwidth, so the launch gaps that disappear here are a much smaller share of the time.
