# Live dashboard

A terminal dashboard of a running server: sequence slots and requests, throughput, link and memory bandwidth,
GPUs, speculative decoding, the KV and expert caches, the cold tier, the step breakdown, latency and the logs
(#1198). It runs in three ways:

```bash
# In the server's own terminal: the logs go to the dashboard's log panel.
legion serve -m model.gguf --tui

# From another terminal or machine, against a running server.
legion top                                # a local server on the default port (8090)
legion top --url http://192.0.2.10:8090
legion top --url https://192.0.2.10:8443 --insecure    # self-signed certificate
LEGION_ADMIN_KEY=... legion top --url http://192.0.2.10:8090  # a server with --admin-key
```

The third is the web UI (`/`): the **Dashboard** button in its header shows the same panels in
the page (see [Web dashboard](#web-dashboard)).

`q` closes the dashboard. Under `serve --tui` the server keeps running and logs to stdout again
(the status line stays off); Ctrl-C stops the server as it does without `--tui`. `--tui` needs
stdout to be a terminal: without one the server logs a warning and serves without the dashboard.

`legion top` reconnects by itself (0.5 s doubling to 10 s) and shows `disconnected: <why>`
while the server is away; `--interval-ms` (100-5000, default 250) sets how often the server
sends a snapshot.

## Keys

| Key | |
|---|---|
| `q` | quit (`serve --tui`: the server keeps running) |
| `p` | pause the screen (rates start over after it) |
| `r` | reset every max (the bright tick and `max` figure on the gauges) |
| `Tab` / `Shift-Tab` | focus the next panel; in the compact layout the focused panel shows next to the slots table |
| `?` | help, including why a value is n/a |
| `1`-`5` | the log level shown: ERROR ... TRACE |
| `/` | search the logs (Enter keeps the filter, Esc clears it) |
| `l` | the logs full screen |
| arrows, PgUp/PgDn, Home/End | scroll the logs |

Terminals of 120 x 46 and larger get the full layout (a row of link gauges and memory dials,
sparklines); smaller ones a compact one where the links panel has the same gauges and the
memory panel bars instead of dials. Under 36 rows the sparklines go, under 28 the step bar;
80 x 24 works.

## Slots

The first panel has one row per `--max-seqs` sequence slot (#1406):

```text
Slots (4: 1 busy, 1 warm, 2 free)
slot state   req   context          prompt  gen   tok/s  TTFT    age
0    decode  #12   ████████░░ 6.1K  5,840   212   164.2  210 ms  4s
1    warm    #9    ███░░░░░░░ 2.3K  (cached)                      1m02s
2    free
3    free
queued: 0
```

- **state:** `prefill` (reading its prompt) and `decode` are running; `warm` is a finished
  sequence whose cache (KV, sliding-window ring, KV slot) the engine keeps so the next prompt
  sharing its tokens resumes from it (prefix caching where the radix tree cannot serve: models
  with rings or KV slots); `free` holds nothing. A warm slot goes when a new sequence needs its
  room.
- **req:** the request's number, as the server numbers requests (a warm slot's last one).
- **context:** the tokens whose K/V the slot holds, as a bar over `--ctx-size` and a count.
- **prompt, gen:** the request's prompt tokens and the tokens generated so far; **tok/s,
  TTFT, age:** the request's (age: since it arrived); a warm slot's age is the time since it
  finished.
- **queued:** requests waiting for a slot.

Where the slots do not all fit, the ones reading a prompt come first, then decoding, warm and
free ones, the longest prompt first in each, and the last line counts the rest (`+6 not shown (3
decode, 3 free)`).

Models that place sequences (a KV slot or a ring per sequence) show each in its own slot
number; the others keep a sequence in the row it first got. Under `--tp-replicas` every replica
has its `--max-seqs` slots, numbered `r<replica>:<slot>` (`r1:0`), and the title says how many
replicas. The KV panel's `warm` is the warm slots' count. A server from before the slots view
sends no slots: the panel then shows its request rows (`#`, state, API, prompt, gen, tok/s,
TTFT, age) as before.

## Access

The three routes behind the dashboard (`/v1/stats`, `/v1/stats/stream`, `/v1/logs/stream`) are
admin routes (#1406): they show every request in flight and the server's logs, so a chat key
does not open them. `/v1/setup` (`legion bench --submit`) and `/v1/control_vector`
([serving.md](serving.md#change-the-default-while-the-server-runs)) follow the same rules.

```bash
legion serve -m model.gguf --api-key CHAT_KEY --admin-key ADMIN_KEY
LEGION_ADMIN_KEY=ADMIN_KEY legion top --url https://192.0.2.10:8443
```

| Server | Admin routes | Chat routes |
|---|---|---|
| no keys | this machine only, no key; others 403 | open |
| `--api-key` only | this machine only, with the API key; others 403 | the API key |
| `--admin-key` only | the admin key, from anywhere (no key 401) | open |
| both | the admin key (an API key gets 403, no key 401) | the API key or the admin key |

"This machine" is a loopback connection (`127.0.0.1`, `::1`) that carries no proxy header
(`Forwarded`, `X-Forwarded-For`, `X-Real-IP`): behind a reverse proxy on the same host, set
`--admin-key`. The 403 a remote caller gets names `--admin-key`. `--admin-key` is repeatable and
compared in constant time, like `--api-key`; `LEGION_ADMIN_KEY` keeps it out of the process
list. `serve --tui` runs in the server's own process and needs no key.

`legion top` sends `--admin-key` (`LEGION_ADMIN_KEY`) as `Authorization: Bearer`, or
`--api-key` (`LEGION_API_KEY`) when it has no admin key (a server without admin keys, from its
own machine). A refused stream shows `HTTP 401` or `HTTP 403` with the server's reason.

The log stream carries the server's log lines only. Legion never logs prompt or completion
text, and the ring keeps other crates' lines at INFO and above only (their debug and trace
lines can hold request headers and bodies).

## Web dashboard

The web UI's **Dashboard** button (header, next to Settings) shows the panels above in the page:
header and summary, requests (the slots view's data is in the snapshot, below), throughput with its 60 s / 10 min history, latency, the link
bars, the memory dials, GPUs, speculative decoding, KV, MoE, the cold tier, the step breakdown, and the logs
with a level filter and a search. The figures and their rules are the terminal's: the same
rates, `pk` is the 10 s peak and `max` the highest value since the page opened (it never decays
and a server restart keeps it; **Reset max** clears it), and the same n/a reasons (a server
without NVML shows `hardware counters n/a: <why>` in the hardware panels). **Pause** freezes the
screen; rates start over after it. Light and dark follow the UI's theme; on a phone the panels
stack in one column and the GPU table drops its clocks. The GPU, slot, memory and link grids
lay their tiles out in even rows (six slots make 3+3, eight GPUs make 4+4), and the memory dials
and the links sit side by side under the GPUs to keep the page short.

The page reads `/v1/stats/stream` and `/v1/logs/stream` with `fetch()` and a stream reader, the
key in the `Authorization` header (never in a URL). It asks for the admin key itself and keeps
it in the tab's `sessionStorage`, apart from the chat's API key (sent instead when no admin key
is set, as `legion top` does). A 401 or 403 stops the streams and shows the server's reason with
a key field; other failures reconnect (0.5 s doubling to 10 s). The streams run only while the
Dashboard is open, so a closed page costs the server nothing (its sampler stops a minute later).

## Endpoints

| Method | Path | |
|---|---|---|
| `GET` | `/v1/stats` | one snapshot (JSON) |
| `GET` | `/v1/stats/stream?interval_ms=250` | a snapshot per interval as server-sent events (`interval_ms` 100-5000, default 250) |
| `GET` | `/v1/logs/stream?level=info` | the last 2,000 log lines, then new ones as they come, as server-sent events; `level` is a name (`warn`) or 1-5, default everything |

The snapshot (`version: 1`) holds cumulative counters, so a client turns two snapshots into
rates and a missed one loses nothing: `header` (model, quant from the file name, layout, GPUs,
context, sequences, drafter, version), `engine` (requests by state, tokens, KV blocks, prefix
and expert cache hits, speculative counts, model bytes by kind of step and by stage, step
phases, the warm sequences), `requests` (one row per request in flight), `slots` (one per
sequence slot, below), `latency` (TTFT and ITL p50/p95 over five
minutes), `hw` (whether the hardware sampler runs, and why not), `gpus` (NVML per GPU with its
link and memory gauges; another rank's GPU has its `rank`), `host_gpus` (the GPUs NVML sees on a
host the engine does not run on, dimmed in the web card so an operator sees the whole box),
`network` (the tensor-parallel
exchange between machines) and `ranks` (with tensor parallelism over machines: each rank's host
and whether its sampler runs). Values a
backend cannot report are `null`, never a made-up number. New fields can appear without a
version bump; a changed meaning bumps it.

### `slots` and `engine.warm`

Added in #1406 without a version bump; a snapshot from an older server has neither (read
`slots` as `[]` and `warm` as `null`, and fall back to `requests`).

`engine.warm`: the number of warm slots (integer), `null` when the engine has no slots view.

`slots`: an array, one object per sequence slot, ordered by `group` then `slot`; with
`--tp-replicas` each replica's `--max-seqs` slots, else `--max-seqs` of them. Empty from an
engine without a slots view.

| Field | Type | |
|---|---|---|
| `group` | integer | the replica (`--tp-replicas`), else 0 |
| `slot` | integer | 0 to `--max-seqs` - 1 within its group |
| `state` | string | `prefill`, `decode`, `warm` or `free` |
| `request` | integer or null | the request's number, the `requests` rows' `id` (running: the request in it; warm: its last request, which has left `requests`); `null` when free |
| `context_tokens` | integer | tokens whose K/V the slot holds, of `header.ctx_size`; 0 when free |
| `prompt_tokens` | integer or null | the prompt's tokens (warm: its last prompt's); `null` when free |
| `generated` | integer or null | tokens generated (warm: its last reply's); `null` when free. Tokens, where `requests[].generated` counts output events |
| `tok_s` | number or null | a running slot's decode rate (its `requests` row's); `null` before its first token and when not running |
| `ttft_ms` | integer or null | a running slot's time to first token; `null` before it and when not running |
| `age_ms` | integer or null | running: the request's age; warm: milliseconds since it finished; `null` when free |
| `ring` | integer or null | the sliding-window ring it holds, for models with rings |
| `kv_slot` | integer or null | the KV-cache slot it holds, for models whose KV cache has slots |

Busy slots are `prefill` + `decode`; the queued count is the `requests` rows in state `queued`
(or `engine.waiting`, which also counts preempted sequences waiting to resume).

The engine writes the slots view when its sequences change (one admitted, finished, moved to
decoding or evicted) and, while a dashboard is attached, every 100 ms for the token counts, in
relaxed atomics: the steps take no lock for it, and a reader may see one slot's fields from two
writes a moment apart.

## Cost

Nothing runs until someone asks. The first stats request (or `--tui`) starts an NVML sampler
(every 250 ms) and turns on the engine's few dashboard counters (per-step phase times, accepts
per draft position); 60 s after the last stats request both stop again. Without a client the
engine pays one relaxed atomic load per step (and the TP exchange one relaxed add per frame). `--hw-counters` keeps its own sampler, which the
dashboard then shares. The sampler only queries NVML; it never touches the GPUs' streams.

## Tensor parallelism over machines

With `--tp-rank`/`--tp-peers` only rank 0 serves HTTP, so `legion top` and `--tui` run against
rank 0, and they show every rank's GPUs (#1222). While a dashboard watches, rank 0 opens one
small connection to each other rank on its `--tp-peers` port, next to the control connection
the steps take; that rank starts the same NVML sampler and sends its GPUs' readings four times a
second (a few hundred bytes of JSON a GPU), and stops its sampler when rank 0 hangs up (60 s
after the last stats request). The steps never wait for it: the readings have their own
connection and threads.

Rank 0's GPUs come first, then TP net (titled `TP net r0-r1`), then the other ranks' GPUs,
named `r1 GPU0 C2C` (`r1G0 C2C` when narrow); the GPU panel lists them as `1:0` and its title
names every rank's host (`GPUs  r0 gb10-a  r1 gb10-b`, `n/a` for a rank that sends no
readings). Legion's own bytes are counted by rank 0's engine, so another rank's links show only
their hardware counters, and its memory dial needs GPM.

## Throughput and latency

- **Decode tok/s:** generated tokens per second of wall time, from one step's tokens to another's at
  least a second later: next to a long prompt a step takes a second or more and its tokens land
  together, so between two snapshots there are often none. The figure holds through a step, falls
  when a stall outlasts the time it was measured over, and reads 0 once nothing decodes. Per request, the mean
  of the decoding requests' own rates.
- **Prefill tok/s:** prompt tokens over the engine's prefill time. A long prompt goes in one
  chunk per step, so prompt tokens per second of wall time jump between 0 and a spike; the
  dial keeps the last chunk's rate while a prompt is in flight. The 60 s and 10 min
  sparklines are wall-time rates.
- **ITL:** the time per streamed token. With speculative decoding the accepted tokens of a step
  arrive back to back, so a step's gap is shared out over its tokens. `/metrics`' inter-token
  histogram keeps the raw gaps between events (many near 0 ms).

## The gauges

Every link (one on a PCIe card, two per GPU on an AC922, one C2C on a GB10, plus TP net with
two Sparks) gets a title line and two solid bars, RX over TX:

```text
GPU0 NVLink CPU  / 75.0 GB/s  model 12.1  3 links NVLink 2
RX █████████▋▓▓▓14.5 GB/s  19%  pk 22.0  max 31.8░░│░░░░░
TX ██▏▓░░░░░░░░░░3.20 GB/s  4%  pk 6.10  max 12.4░│░░░░░░
```

(`░` stands for the empty part's dim background, which the terminal draws as a colour; `│`
is the max tick.)

Each bar fills to its own direction over the link's per-direction full scale, with the value
inside. Past the value a shaded "ghost" fill of the same hue, dimmer, runs on to the
direction's peak over the last 10 s (`pk`), then the empty part. The fill follows the load on a gradient from green through yellow (60%) and orange
(80%) to red (100%); terminals that announce 24-bit colour (`COLORTERM=truecolor`, or a `TERM`
such as kitty, ghostty, alacritty, foot or wezterm) get it in RGB, `*-256color` terminals in the
256-colour palette, others green under 60%, yellow under 85% and red above. Grey: no full
scale. The empty part is a dim background; the value reads dark over the filled part and in the
fill colour over the ghost and the empty part (16 colours: the ghost is the fill's colour,
dim). RX is cyan and TX magenta; the title's colour says the link's
type (NVLink green, PCIe blue, C2C red, TP net white).

A bright tick `│` in each bar, in a light shade of the fill's hue (16 colours: light green,
yellow or red), marks the direction's highest value since the dashboard started, with `max`
after `pk` in the value. It is drawn over the fill, so it shows on the solid part, the ghost and
the empty part alike (over the value text it becomes that cell's background). The max never
decays and a server restart keeps it; `r` resets every max, and the next sample starts it again.

RX and TX are the hardware counter's, over the time between the sampler's own reads
(`sampled_s`; four GPUs take it longer than a snapshot's 250 ms), and hold until its next one.
`model` (yellow) is Legion's model bytes: what the steps must read over the link (weights and
experts in host memory, host-tier KV), re-reads included, per second of step time. The engine
counts them, nothing measures them, so they can pass the link's speed. A GPU link without a counter gets
one bar of Legion's bytes (`L`) and `RX/TX n/a (<why>)` under it. TP net has no NIC counter
either, but there Legion's own exchange frames are all the traffic (`Legion` in its title): its RX and TX bars are
the frames received and sent, each against the NIC's per-direction speed, and its Legion
figure is the two together.
On narrow panels the title gets shorter instead of wrapping: the link's detail goes first, then
`model` becomes `L` and the name its short form (`G0 CPU / 75.0 GB/s L 12.1`), then the
unit, then the full scale; the value inside a bar drops `max` first, then `pk` (the ghost
fill and the max tick stay), then its unit and then its percentage. The bars of a column start in the same cell. Links go into
side-by-side columns where the width allows (a GPU's links stay together), and where they do
not fit with their titles (the compact layout with four GPUs) the title goes and each row starts
with a short name instead:

```text
G0 CPU RX  ▊8.00│░
G0 CPU TX  │2.00░░
```

The memory gauge is a speedometer (a Braille half dial) with a needle for the measured
bandwidth (cyan) and one for Legion's bytes (yellow), and a red tick across the arc at the
measured figure's 10 s peak (Legion's where nothing measures), also as `pk` after the figures,
and a longer white tick at the same figure's max (`max`); the compact layout's memory panel
shows the same as bars.

The same 10 s peak and max show next to the throughput panel's decode and prefill tok/s
(`decode 41.2 tok/s  pk 48.0  max 52.3`, `max` in white, cut before `pk` when the panel is
narrow) and as the `pk` and `max` columns after the GPU table's SM utilization and power (a
narrow table drops the clocks first, then the maxes). The peak is the highest value of the
last 10 s: a higher value takes over at once, a lower one once every higher sample is 10 s
old; a server restart clears the peaks but not the maxes, which only `r` resets.

| Gauge | Measured by | Full scale |
|---|---|---|
| PCIe | NVML PCIe throughput (TX/RX) | max generation x max width (`PCIe 4.0 x16`: 31.5 GB/s) |
| NVLink CPU | NVML NVLink data counters over the links to the CPU | links x the NVLink version's speed (NVLink 2: 25 GB/s per link) |
| NVLink peer | the same over the links to other GPUs | the same |
| C2C | GPM C2C throughput where NVML has it | NVML's C2C links x speed, or the Grace parts' 450 GB/s |
| TP net | Legion's own exchange frames, received (RX) and sent (TX); no NIC counter | the fastest active RDMA port or network interface (sysfs) |
| Memory | GPM DRAM bandwidth utilization x peak | bus width x max memory clock, or the part's spec |

What each machine shows:

- **An AC922 (4x V100):** an NVLink CPU and an NVLink peer gauge per GPU, both measured.
  Legion's figure on the CPU link is the experts and KV it streams from host memory. V100 has
  no GPM, so the memory dial (`GPU0 memory (est. model bytes)`) shows only Legion's needle:
  an estimate from the bytes its steps read, over the memory's peak (898 GB/s). NVML's memory
  utilization is the share of time the memory was busy, not of its bandwidth (busy 20% is not
  20% of peak): it shows as a note under the dial (`busy 20% of time`) and as the GPU panel's
  `mem %`.
- **A DGX Spark (GB10):** one C2C gauge (full scale from NVML: 8 links x 43.1 GB/s) and a
  memory dial against 273 GB/s (LPDDR5X). Neither has a hardware counter: the GB10 has no GPM
  (`nvidia-smi dmon --gpm-metrics 1,2,10` prints `-` for graphics activity, SM utilization and
  DRAM bandwidth under a full decode), no
  C2C counter, and NVML's memory utilization reads 0% while decode moves the whole bandwidth,
  so the dashboard shows it as n/a. GB10 has no CPU DRAM PMU either, so nothing counts the
  shared memory's traffic. What the memory dial does show is Legion's own bytes: the model
  bytes per step over the step time, which sits at about 270 GB/s during decode there. The
  C2C gauge reads `RX/TX n/a (no C2C counter)` and its bar and Legion figure count
  host-tier bytes, which a single Spark does not have (it is all one memory), so they stay at
  0. In the full layout such silent links shrink to a box beside the memory dial (or go, on a
  narrow screen), and the slots take their rows; Tab to Links brings the row back. VRAM is
  `unified`. With two Sparks a TP net gauge shows
  the exchange's bytes each way against the NIC's speed.
- **A PCIe card (RTX 4090 and the like):** a PCIe gauge measured by NVML, with Legion's host
  bytes; without GPM (Hopper and newer have it) the memory dial is the estimate from Legion's
  bytes over the peak (an RTX 4090: 384-bit at 10,501 MHz, about 1,008 GB/s), with NVML's
  busy share as the note, as on the AC922.

## Why a value is n/a

- **Hardware panels:** NVML is missing or sees no GPU; the reason shows in place.
- **PCIe TX/RX:** NVML has no PCIe throughput counter on this GPU.
- **C2C TX/RX:** no GPM C2C counter; the bar shows Legion's bytes and the label says
  `no C2C counter`.
- **Memory (measured needle):** no GPM. NVML's memory utilization is time busy, not
  bandwidth; on a GB10 it reads 0 under any load, so the GPU panel's `mem` column is n/a there.
  The dial still shows Legion's estimate; another machine's GPU (tensor parallelism over
  machines) has no Legion bytes here, so without GPM it gets no dial.
- **VRAM:** unified memory has no VRAM of its own.
- **Quant:** the model's file and directory names do not say.
- **Warm:** a server from before the slots view (or an engine without one).
- **Step bar:** the engine thread's time by phase. Attention and the TP exchange sit inside
  `step`: there are no device timers. While a long prompt prefills, a step is one prompt chunk,
  so the bar reads in seconds rather than milliseconds.
- **TP net:** Legion's own frames each way; no NIC counters.
