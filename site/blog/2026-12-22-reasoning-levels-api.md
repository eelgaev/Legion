---
title: "Reasoning levels from the chat template: Legion's /v1/models and /props now list what each model accepts"
time: 2026-12-22T09:33Z
description: Legion reads each model's reasoning levels from its own chat template, with the same probe as llama.cpp, and lists them Anthropic-style in /v1/models and llama.cpp-style in /props. Checked on 74 checkpoints across our machines: all match llama.cpp.
prs: 571
tags: qwen4-35b-a3b, nemochonk, gemma4, glm-5.3-flash
general: true
---
Which reasoning levels does a model take? Not from its `config.json`: no checkpoint we have says it there. The levels
live in the chat template, the Jinja file inside every GGUF (`tokenizer.chat_template`) and next to every safetensors
checkpoint. Qwen4-35B-A3B's template takes `xhigh`, `high`, `low` and `off`, and raises an error on anything else.
NemoChonk-Nano takes `low`, `high` and `max`. Gemma 4 only has `enable_thinking`. Until now a client had to know this
in advance, and Legion passed whatever it got.

With [#571](https://github.com/eelgaev/Legion/pull/571), Legion finds out at load. It renders the template once per
candidate level (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) and once with an unknown value, and
compares the results. A level that raises is rejected; one that renders like the unknown value is not a level; two
levels that render the same are one level under the higher name. That is llama.cpp's probe (its
`common/jinja/caps.cpp`), ported to Legion's template engine: where llama.cpp tracks which variables a template
reads, Legion compares the rendered text instead.

## Where it shows up

- **`/v1/models`** lists each model's `capabilities` the way Anthropic's Models API does: `image_input`,
  `thinking` (`enabled` / `adaptive`) and `effort` with one `supported` leaf per level, plus the default. This
  replaces the old `["vision"]` list, so a client that read that list needs a small change.
- **`/props`** gives llama.cpp's `chat_template_caps`: the nine `supports_*` flags plus
  `reasoning_effort_levels` and `reasoning_effort_rejected`, so llama.cpp tooling reads Legion unchanged.
- **`legion template-caps --model <file or dir>`** prints the same without a GPU; it reads only the file headers.
- **Requests:** `reasoning_effort` on `/v1/chat/completions` and `output_config.effort` on `/v1/messages` now reach
  the template, so Qwen4-35B-A3B's `xhigh` really runs as `xhigh` (before, it silently got the template's default).
  A level the template rejects is a 400 with the list of levels it takes, instead of an error deep in rendering.

## Checked on every checkpoint we have

We ran `legion template-caps` over every chat checkpoint on our machines, GGUF and safetensors, and fed each template
through llama.cpp's own probe built from source. 74 of 74 match on every field.

| Model | Levels | Rejected | Default |
|--|--|--|--|
| Qwen4-35B-A3B (unsloth GGUF, RadixArk NVFP4) | xhigh, high, low, off | minimal, medium, max | high |
| Qwen3.8-27B / Flash-Next, Qwen's own template | low, medium, xhigh | minimal, high, max | xhigh |
| Qwen3.8-27B / Flash-Next, unsloth GGUF | low, medium, xhigh | minimal, max | xhigh |
| NemoChonk-Nano-95B-A7B | low, high, max | | high |
| DeepSeek-V4.1-Flash 1214 | xhigh, low, max | | xhigh |
| Inkling-2-Mini | none, minimal, low, medium, high, max | | high |
| GLM-5.3-Flash | low, high | | |
| Gemma 4 | (enable_thinking only) | | off |

Some of this surprised us:
- **Qwen's own Qwen3.8 template refuses `high`.** unsloth's copy of the same model leaves `high` to the default
  instead, so the same request is a 400 on one checkpoint and `xhigh` on the other (in llama.cpp too).
- **DeepSeek-V4.1-Flash changed its levels between releases**: 1017 takes low / high / max, 1214 takes xhigh /
  low / max.
- **NemoChonk** has real levels, not just a thinking switch.

The probe is also what let our December smartness test run every model at its true highest level: `max` for
NemoChonk, `xhigh` for Qwen4 and Muse, each checked by sending an invalid level first and watching the template
refuse it.
