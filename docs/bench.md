# `legion bench`

`legion bench` is a client: it drives a running OpenAI- (or Anthropic-) compatible server,
Legion or another engine, and reports what it measured. `--save <dir>` writes the JSON, a
`meta.json` (command line, date, the server's `/health`) and a `README.md` with the table.

`legion bench --help` has examples, every default and what the columns mean:

```sh
legion bench --concurrency 1,4,16                                    # many users at once
legion bench --workload prefill --prompt-tokens 8000,32000,128000    # reading long prompts
legion bench --workload mixed --duration 60                          # chats next to long prompts
legion bench --submit                                                # a result file to send in
```

| `--workload` | What it measures |
|---|---|
| `bench` (default) | A concurrency sweep (`--concurrency 1,4,16`): throughput, per-user decode rate, TTFT, ITL. |
| `chats` | Three fixed chat prompts after a warm-up, with their texts (for output hashes). |
| `prefill` | One synthetic prompt per `--prompt-tokens N[,N...]`, `max_tokens` 1: prefill tok/s. |
| `bandwidth` | Model bytes per phase against the device roofline; Legion only (reads `/metrics`). See [bandwidth.md](bandwidth.md). |
| `mixed` | Chat latency under background long prompts (below). |

Every workload sends `temperature: 0` explicitly, so a server whose default is sampling still
runs greedy.

## `--workload mixed`

The metric of #51: chat inter-token latency while long prompts are prefilled in the
background. The target is chat p99 ITL at most 2 x the p50.

```sh
legion bench --workload mixed --url http://localhost:8090 --model <id> \
    --chat-streams 4 --long-prompt-tokens 16384 --long-every 10 --duration 120 \
    --save results/<date>_<model>_mixed
```

- **Chat class:** `--chat-streams` clients (default 4), each sending streaming chat requests
  back to back: `--chat-prompt-tokens` (default 512) in, `--chat-max-tokens` (default 256) out.
- **Long class:** prompts of `--long-prompt-tokens` (default 16384) arriving every
  `--long-every` seconds (default 10, the first one period after the start), or as a Poisson
  process with `--long-rate <per second>`; each generates `--long-max-tokens` (default 64).
  They are open-loop: a long prompt is sent on schedule even while earlier ones still run.
  `--long-every 0` (or `--long-rate 0`) runs the chats alone, the baseline to compare with.
- **Time:** `--warmup` seconds (default 10) of load, then `--duration` measured seconds
  (default 120). Requests that start in the warm-up are left out of the stats. Chat streams
  start no request after warm-up + duration; requests still running then finish and count.
- **Texts:** the `--workload prefill` format (`word123` items, about 3 tokens each), a
  different text per request so no prefix cache hits, all from `--seed` (default 0). The
  Poisson schedule follows `--seed` too, so a run is repeatable against other engines.
- **Requests:** plain OpenAI `/v1/chat/completions` streaming with `--model` and the optional
  `--api-key`, `temperature: 0`, `ignore_eos` with a fixed `max_tokens`, and
  `stream_options.include_usage`. `--priority-chat <int>` and `--priority-long <int>` set the
  request's `priority` field (lower first, as SGLang and vLLM read it); it is not sent when
  unset. Nothing reads `/metrics`, so SGLang and vLLM are measured the same way.
- **Declared lengths:** `--declared-max-tokens N` sends `max_tokens` N on every request and
  hangs up once the class's own output length has streamed (the server cancels the rest), as
  an agent asking for 32K tokens whose reply stops after a few hundred. It shows what a server
  reserves for `max_tokens` at admission (Legion's `--kv-admission`, #627). Those requests
  send no `ignore_eos` (a reply may stop earlier at its own end: past an ignored end of
  sequence a model can go on with tokens that stream no text, and the client would never hang
  up), and their output tokens are the streamed deltas, not `usage`.

The report, per class (table; `--json` prints the same as `mixed.json` in `--save`):

| Column | Meaning |
|---|---|
| ok/fail | Measured requests. |
| out tok/s | The class's output tokens over the measured window. |
| strm t/s | The median request's decode rate (tokens after the first over the time after the first). |
| TTFT p50 / p90 / p99 | Time to the first streamed token, ms. |
| ITL p50 / p90 / p99 / max | Gaps between consecutive streamed deltas, ms, over all requests of the class. |

and the line `chat ITL p99 / p50`, #51's number. A delta that carries several tokens (a
speculative decoding step) is one gap, as in `--workload bench`; the output token counts come
from the server's `usage`.

## Send in a result

`legion bench --submit` measures your server and writes one small TOML file for the benchmark page
on the website. **It sends nothing.** You read the file and open a pull request with it, in the
browser if you like: [benchmarks/README.md](../benchmarks/README.md) has the steps.

```sh
legion bench --submit                                                  # 1, 4, 16 users; 512 and 8192 tokens
legion bench --submit --concurrency 1,2 --prompt-tokens 8192,131072    # your own sizes
```

- **What it needs:** a Legion server that runs on an NVIDIA GPU.
- **Where to run it:** on the server's own machine, or anywhere with the server's admin key as
  `--api-key`. The server describes its hardware itself (`GET /v1/setup`), so a laptop works too.
- **What it sends to your server:** built-in texts, prose (`v1-prose`) or code (`v1-code`), new ones
  for every request, so nothing comes from the prefix cache. With speculative decoding on it
  measures both, because drafts depend on the text. `--prompts` picks one.
- **How it measures:** all users send their prompt at the same moment, one request each, three times
  per row. The file has the middle values. If the first replies would end before all users write, it
  makes the replies of that row longer and says so; `reply` has the length it used.
- **Writing speed:** it counts only the time in which all users are writing. Prompts still being read
  before that don't slow it down.
- **What it leaves out:** rows with more users than `--max-seqs`, rows that don't fit the context and
  rows with failed requests. It says so.
- **What it asks:** the model's Hugging Face name if the server can't tell, the memory's type and
  speed if nothing on the machine says, the cooling, a title and a description. Enter skips all but the
  name. Answers about the machine are kept in `~/.config/legion/machine.toml`, per server, and shown when they are used again. Without a terminal it
  asks nothing: use `--hf-name`, `--drafter-hf-name`, `--title` and `--description`.
- **Names:** the server only knows the name of weights it finds in the Hugging Face cache. For a drafter in a
  folder of its own, give `--drafter-hf-name ORG/NAME`; `drafter_link` stays empty then, paste it in by hand.

| Field | Meaning |
|---|---|
| `read_tok_s` | All prompt tokens / the time until the last user has a first token |
| `write_tok_s` | How many tokens a second all users get together while all of them are writing: from the last user's first token to the end of the first reply. Prompts still being read before that don't count. |
| `first_token_s` | How long the user who waited longest waited |
| `experts_on_gpu` | MoE models: the share of the experts in GPU memory |
| `changes_output` | Options in the command that change the numbers (other precision, other order of sums), so replies can differ slightly |
| `pcie_gen`, `pcie_lanes` | What the card really uses, read while the test runs: at rest a card drops to generation 1. `_max` is what card and slot can do together. |
| `comparison` | Optional, added by hand: a link to a `.md` file in this repo that compares Legion with other engines. The files here hold Legion's results only. |
| `gpu_to_gpu` | How the cards reach each other: `nvlink`, `pcie`, or `none` when they can't read each other's memory and everything goes through the host's |
| `virtual_machine` | Only there, as `true`, when the server sees that it runs in one. Cores and sockets are then what the machine was given. |

What is never in the file: serial numbers, GPU UUIDs, host and user names, addresses, ports, folders
and keys. The command is put together again from a list of options that may be shown. Weights are
shown by their name, other files as `<file>`, and `--api-key`, `--host` and `--port` are left out.

## Two machines

For two DGX Sparks with one cable that run one model together.

**1. Start both.** The run pages have each model's full command, for example
[Qwen3.8-Flash-Next NVFP4 on two Sparks](run/spark/qwen38-flash-next-nvfp4-2x-tp.md). The short form,
with the two addresses on the cable, rank 0 first:

```sh
# first Spark (rank 0)
legion serve --model M --device cuda --port 8090 --max-seqs 16 --tp-rank 0 --tp-peers "<rank0>:7619,<rank1>:7619"
# second Spark (rank 1)
legion serve --model M --device cuda --max-seqs 16 --tp-rank 1 --tp-peers "<rank0>:7619,<rank1>:7619"
```

Use the same Legion on both, and drop `--prefix-cache-states 0` or keep it: the prompts are new every
time either way.

**2. See that they are connected, over RDMA.** Each one logs this line before it loads its share:

```
tensor parallelism over machines: connected; loading this rank's share rank=0 ranks=2 transports=rank 1: rdma (rocep1s0f1)
```

`rdma` is what you want, with `--tp-rails 2` two devices in the brackets. `tcp` works but is slower.

**3. Measure once, on the first Spark.** Not on the second: only rank 0 answers requests, and it asks
the other one about its hardware.

```sh
legion bench --submit --url http://localhost:8090
```

**4. Look at the machine in the file.** For two GIGABYTE AI TOP ATOM it should look like this, with
`machines = 2` and `used = "rdma"`:

```toml
[machine]
name = "2x GB10"
vendor = "GIGABYTE"
product = "AI TOP ATOM"
family = "DGX Spark"
machines = 2
gpu = "NVIDIA GB10"
gpus = 1
gpus_used = 1
# ... memory and CPU of one of them

[machine.network]
used = "rdma"
type = "roce"
card = "ConnectX-7"
gbit = 200
links = 1
```

The command in the file has `--tp-peers "<rank0>,<rank1>"`, never your addresses.

**5. If something is off:**

- **`used = "tcp"`:** the addresses in `--tp-peers` have to be the ones on the cable's port, not on
  your normal network. Legion takes RDMA by itself when that port has it on both machines. To see why it
  doesn't, start both with `--tp-transport rdma`: then it stops with the reason instead of
  taking TCP. A log line `tensor parallel: no RDMA, the all-reduce takes TCP` has the reason too. A TCP
  result is fine to send in if that is your setup.
- **A `[[machine.other]]` section:** the two are not the same, and it lists what differs on the second
  one, for example its driver or Legion's version. Different versions of Legion or the driver are worth
  fixing first; different hardware is fine and stays in the file.
- **"machine 2 did not describe itself":** the second one runs an older Legion or could not be reached.
  Update it, or mention what it is in the description.
- **Two machines with `--node-rank`** (each runs half of the layers): the second one can't
  describe itself there. Mention it in the description.

**6. Open the pull request**, one for both machines: [benchmarks/README.md](../benchmarks/README.md).
