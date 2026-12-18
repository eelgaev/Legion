---
title: Gemma 4 31B at 16 sequences: the first rings stay in VRAM
time: 2026-12-14T04:06Z
description: On two V100s with 16 sequences, a spilled decode state now gives its VRAM to the rings the first users hold: 1 and 4 users +5%, same output.
prs: none
tags: ac922, v100, sm70, gemma4
old-chart-notes: true
---
Gemma 4 31B on an AC922 with two V100s, set up for 16 sequences of 262,144 tokens, keeps most of its sliding-window rings in host memory. Which part stays in VRAM now follows the rings the running sequences hold, so one user and four users decode 5% faster (9-12% with a few thousand tokens of context), with byte-identical output.

## Where the time went

With 16 sequences the decode state (every sequence's sliding-window ring, ~10 GB per GPU) doesn't fit beside the weights, so it spills into pinned host memory on the GPUs' NUMA node, read over NVLink. The buffer was VRAM first, then host memory, and the rings were laid out layer by layer: the first few layers had every sequence's ring in VRAM, all the others none. One user's verify step then gathered its keys from host memory in 92 of its 100 sliding-window reads, ~17.5 us each instead of ~4.5 us from VRAM: about 1.2 ms of a ~27 ms step.

## What changed

The spill buffer now gets the pool's layout when the rings are allocated and maps its VRAM by ring: the layers the MTP assistant reads in every draft pass keep all their rings in VRAM as before, then ring 0 of every layer gets VRAM, then ring 1, and so on, with the rest in host memory, in one address range as before. A new sequence takes the lowest free ring. Only where the bytes live changes, so the output is the same: every `--deterministic` hash matches main. No new flag. With 4 sequences (the rings fit) nothing changes.

```chart
widths: whole
title: Gemma 4 31B QAT UD-Q4_K_XL, AC922 (2x V100), --tp 2, MTP k=3, 16 sequences
note: tok/s in total, 256 tokens per request at temperature 0 (8 requests; 16 at 16 users; 3 in the context rows), --deterministic, mean of 2 rounds (the context rows: 1 round); before = main, after = this change.
series: before | after
1 user | 8 chats | 91.4 | 96.4 (+5%)
4 users | 8 chats | 151.4 | 159.1 (+5%)
16 users | 16 chats | 159.1 | 160.2 (+1%)
1 user | 1,536-token context | 52.7 | 58.8 (+12%)
1 user | 4,096-token context | 32.8 | 35.9 (+9%)
```

Sixteen users read the same bytes from host memory either way, so they decode the same. Loading takes a few seconds longer: the buffer is now ~200 allocations per GPU instead of two, and the load sizes it several times.
