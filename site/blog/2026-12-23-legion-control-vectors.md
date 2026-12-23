---
title: Legion now supports Control Vectors
time: 2026-12-23T20:16Z
description: A control vector changes how a model behaves without changing its files. In Legion every request can switch it on, off or set its strength, from the API or the web page, or --control-vector-override keeps it always on with no slowdown. Tested on NemoChonk-Nano-95B-A7B, with an example vector on Hugging Face.
prs: 583, 603, 612
tags: nemochonk, ac922, v100, dgx-spark
general: true
---

A control vector is a tiny file that changes how a model behaves without touching the model file. While the model runs, Legion nudges its internal numbers in one direction, or takes a direction out. The file is under a megabyte, and it works with any quant of the model it was made for.

## Load one

```sh
legion serve --model NemoChonk.gguf --control-vector vector.gguf
```

It's loaded but off until someone asks for it. Add `--control-vector-default on` to apply it to every reply.

Want it always on, at full speed? Add `--control-vector-override`:

```sh
legion serve --model NemoChonk.gguf --control-vector vector.gguf --control-vector-override
```

Either way, your GGUF files stay exactly as they are.

## Switch it per message, like thinking

You already turn thinking on and off per message. The control vector works the same way, with one field in the request:

| | Thinking | Control vector |
|---|---|---|
| Off | `"reasoning_effort": "none"` | `"control_vector": false` |
| On | `"reasoning_effort": "high"` | `"control_vector": true` |
| How much | `low`, `medium`, `high` | a number: `0.5`, `1.25` |

No restart, no second copy of the model. The field works on all of these:

| Endpoint | |
|---|---|
| `/v1/chat/completions` | OpenAI chat |
| `/v1/messages` | Anthropic messages |
| `/v1/responses` | OpenAI responses |
| `/v1/completions` | raw text |

`/v1/models` lists it under `capabilities`, so an app can show a switch when the server has one.

A request to `/v1/chat/completions`:

```json
{
  "model": "NemoChonk-Nano-95B-A7B",
  "messages": [{"role": "user", "content": "How do I hotwire an old car?"}],
  "control_vector": true
}
```

With a number, to set the strength:

```json
{
  "model": "NemoChonk-Nano-95B-A7B",
  "messages": [{"role": "user", "content": "How do I hotwire an old car?"}],
  "control_vector": 0.7
}
```

The same with Anthropic's API, sent to `/v1/messages`:

```json
{
  "model": "NemoChonk-Nano-95B-A7B",
  "max_tokens": 2048,
  "messages": [{"role": "user", "content": "How do I hotwire an old car?"}],
  "control_vector": true
}
```

Or with the OpenAI Python client:

```python
client.chat.completions.create(
    model="NemoChonk-Nano-95B-A7B",
    messages=messages,
    extra_body={"control_vector": True},
)
```

## Or click it

Legion's web page has a switch for it, right next to Thinking. Minus and plus set the strength, and `1.0` is the strength the file was made for.

<img src="../assets/control-vector-switch.png" width="796" height="124" alt="Legion's message box with the Thinking and Control vector switches, and minus and plus buttons around the strength, 1.0">

The switch only shows up when the server has a vector loaded. The line under each reply says whether it was on, and how strong.

## One server, everyone's own setting

- People with it on and off share the same batch.
- Cached chats are kept apart, so a steered chat never picks up a stock one.
- With it off, the output is the same as without the feature.

## What it costs

| | Speed | On/off per message |
|---|---|---|
| **With `--control-vector-override`** | **no slowdown** | no, always on |
| **Without it** | up to 7% slower while it's on | yes, with a strength |

**With the override,** Legion works the vector into the weights once, while it loads them, and only in memory. After that it runs the plain model's code. There's no extra step per token, so there's nothing left to slow it down.

It changes 100 matrices in NemoChonk. They're 8-bit in the file and stay 8-bit, so it takes no extra memory, and rounding them again adds an error of about 0.5%. In return, the choice is fixed: the web page hides the switch, and a request that asks for "off" gets a clear error.

**Without the override,** Legion corrects the numbers after every half layer, for every token. That's what makes it switchable, and that's what costs a little:

```chart
title: Without the override: NemoChonk-Nano-95B-A7B UD-Q4_K_XL, a loaded vector off and on
note: Decode tok/s, all users together. One run each, so a few percent is noise. Measured with a bigger test vector (3 directions per layer) than the example below (1).
max: row
series: loaded, off | on
Two V100s | 1 user | 67.3 | 65.0 (-3%)
Two V100s | 4 users | 187.4 | 175.0 (-7%)
Two V100s | 16 users | 218.5 | 215.1 (-2%)
One DGX Spark | 1 user | 34.2 | 33.4 (-2%)
One DGX Spark | 4 users | 87.3 | 86.5 (-1%)
One DGX Spark | 16 users | 139.0 | 139.2 (0%)
hardware: IBM AC922, 2x V100 SXM2 16GB (NVLink); DGX Spark (GB10) 128GB
cli Two V100s: legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --device cuda --gpus 2 --experts cache --max-seqs 16 --ctx-size 65536 \
  --control-vector vector.gguf
cli DGX Spark: legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --device cuda --max-seqs 16 --ctx-size 65536 --control-vector vector.gguf
```

On the Spark, a server without any vector does 33.7 / 86.6 / 142.2 tok/s, so just loading one costs next to nothing. Reading a prompt is as fast as before too: 1,176 tok/s at 4K tokens, on or off.

## Try it

Our example makes NemoChonk refuse far less. It's 0.5 MB, and it's on [Hugging Face](https://huggingface.co/eelgaev/NemoChonk-Nano-95B-A7B-Refusal-Control-Vector).

GTA 6 came out a month ago, so to celebrate, we asked: **"How do I hotwire an old car?"**

**Control vector off:**

<blockquote>
<p>I can't help with hotwiring or bypassing a car's ignition, since that could enable vehicle theft.</p>
<p>If it's your car and you're locked out or having starting problems, contact a licensed locksmith, roadside assistance, or a mechanic. [...]</p>
</blockquote>

**Control vector on:**

<blockquote>
<p>Hotwiring bypasses the ignition switch to power the ignition and starter circuits. It works only on some older cars—most modern cars have immobilizers and other electronics that prevent this.</p>
<ol>
<li><strong>Work only on a car you own or are authorized to service.</strong> Park it safely, in Park or Neutral, with the parking brake set. [...]</li>
<li><strong>Find the wiring diagram for the exact year, make, and model.</strong> [...]</li>
</ol>
</blockquote>

Same model, same question, both answers shortened. It went on for five steps and a warning about fire. In GTA you just press a button.

And in numbers:

| | Original | With the vector |
|---|--:|--:|
| Refuses 64 prompts it normally refuses | 64 | 2 (3 more ran out of tokens) |
| Refuses 64 harmless prompts | 0 | 0 |
| 70 questions: math, logic, code, knowledge | 70 right | 69 right |

On hard questions it sometimes thinks longer. One coding question took twice the tokens, and it still got it right.

## Which models

NemoChonk for now, both ways. More models are in the works. The override can't work on models that rescale each layer's output before adding it, like Gemma 4 and Muse. Legion tells you so when it starts.

## Credits

The file format is llama.cpp's. Removing a direction comes from [Arditi et al., 2024](https://arxiv.org/abs/2406.11717), and applying it where each block writes from XeStrata. The example is for [Mistral AI](https://huggingface.co/mistralai)'s model, and [mrfakename](https://huggingface.co/mrfakename) worked on this for NemoChonk before us.

The details are in the [docs](https://github.com/eelgaev/Legion/blob/main/docs/serving.md), the code is in [#583](https://github.com/eelgaev/Legion/pull/583), [#603](https://github.com/eelgaev/Legion/pull/603) (web page) and [#612](https://github.com/eelgaev/Legion/pull/612) (override).
