# API Reference

This page lists the HTTP endpoints supported by Legion, the request fields honoured by each, and examples of requests and responses.

Unknown fields in request bodies are accepted and ignored.

Sampling fields a request leaves out (`temperature`, `top_p`, `top_k`, `min_p`, the penalties) take the served model's own defaults, not OpenAI's: see [Sampling defaults](serving.md#sampling-defaults). A field the request sets always wins, `temperature: 0` included.

## `/v1/chat/completions`

### Fields honoured

| Field | Type | Notes |
|---|---|---|
| `model` | string | Required. |
| `messages` | array | Required. List of chat messages. |
| `max_tokens` | integer | Optional. Without it the reply may use the rest of the context (or `--default-max-tokens`, if the server sets it; 4096 was the default before). |
| `max_completion_tokens` | integer | Optional. |
| `temperature` | float | Optional. |
| `top_p` | float | Optional. |
| `top_k` | integer | Optional. |
| `min_p` | float | Optional. |
| `seed` | integer | Optional. |
| `presence_penalty` | float | Optional. Counts the reply's tokens only, not the prompt's. |
| `frequency_penalty` | float | Optional. Counts the reply's tokens only, not the prompt's. |
| `repetition_penalty` | float | Optional. Counts the reply's tokens and the prompt's: all of it, with the chat template's tokens, as in HF transformers and vLLM. `1` is off. |
| `logprobs` | boolean | Default `false`. |
| `top_logprobs` | integer | Optional. |
| `n` | integer | Optional. |
| `stop` | string | array | Optional. |
| `stream` | boolean | Default `false`. |
| `stream_options` | object | Optional. |
| `tools` | array | Default `[]`. `defer_loading: true` on a tool (not an OpenAI field) counts if the server runs with `--deferred-tools chat` or `tool-list`: the tool then waits for a `tool_reference`; see [Tool search](#tool-search). |
| `tool_choice` | string or object | `auto` (default), `none`, `required`, or `{"type": "function", "function": {"name": "..."}}`; see [Tool choice](#tool-choice). |
| `parallel_tool_calls` | boolean | `false`: a single call when `tool_choice` requires one; no effect otherwise. |
| `reasoning_effort` | string | Optional. See [Thinking budget](#thinking-budget). |
| `thinking_budget_tokens` | integer | Optional (not an OpenAI field; `reasoning_budget_tokens` works too). At most this many reasoning tokens; see [Thinking budget](#thinking-budget). |
| `chat_template_kwargs` | object | Optional. |
| `response_format` | object | `text`, `json_object`, or `json_schema`; see [JSON output](#json-output). |
| `priority` | integer | Default `0`. Queue order under `--scheduling-policy priority`, lower first; see [Priority and fair share](serving.md#priority-and-fair-share). |
| `control_vector` | boolean or number | Optional (not an OpenAI field). `true` steers the reply with the server's control vector, a number with that factor, `false` leaves it alone; default: `false`, unless the server runs with `--control-vector-default on` or an admin [changed it](serving.md#change-the-default-while-the-server-runs). With `--control-vector-override` the vector is always on: leave the field out or send `true`; see [Control vectors](serving.md#control-vectors). |
| `user` | string | Optional. The client under `--fair-share user`. |

### Special tokens in messages

What a client sends in a chat (messages, tool results, tools, template variables) is read as plain
text: a `<|im_end|>` in it is those ten characters, not the token. Only the chat template writes
special tokens. This holds for `/v1/messages` and `/v1/responses` too. Three things clients send on
purpose still work as tokens: the reasoning and tool-call tags in an assistant message's `content`
(`<think>...</think>`), the outer `<tool_response>` pair of a user message that is one whole tool
result, and a `<|think|>` that starts the system text (Gemma 4's switch). To write the special tokens
yourself, send the whole prompt to `/v1/completions`.

### Example

**Request**
```sh
curl -s localhost:8090/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"mock","messages":[{"role":"user","content":"hi"}]}'
```

**Response**
```json
{
  "id": "chatcmpl-b157fb2735e44a20a3b8586cca34b7b0",
  "object": "chat.completion",
  "created": 1792166603,
  "model": "mock",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "You said: hi"
      },
      "finish_reason": "stop",
      "logprobs": null
    }
  ],
  "usage": {
    "prompt_tokens": 1,
    "completion_tokens": 3,
    "total_tokens": 4
  },
  "timings": {
    "prompt_n": 1,
    "prompt_ms": 6.178573,
    "prompt_per_second": 161.8496698185811,
    "predicted_n": 3,
    "predicted_ms": 17.75115,
    "predicted_per_second": 169.00313500815443,
    "queue_ms": 0.031
  }
}
```

`timings.queue_ms` is the time the request waited for a batch slot before its prefill began.

### Errors

**JSON shape**
```json
{
  "error": {
    "message": "string",
    "type": "string",
    "param": "string | null",
    "code": "string | null"
  }
}
```

**Example**
```json
{
  "error": {
    "message": "Failed to deserialize the JSON body into the target type: messages: invalid type: string \"not-a-list\", expected a sequence at line 1 column 39",
    "type": "invalid_request_error",
    "param": null,
    "code": null
  }
}
```

A prompt longer than the context, or a prompt plus `max_tokens` that needs more KV cache than the
whole cache holds, is HTTP 400 `invalid_request_error` with `"code": "context_length_exceeded"`
on every OpenAI endpoint, streaming or not (the Anthropic endpoints give the same 400 without
a code).

A request carries at most 16 images, each a base64 PNG, JPEG, WebP, GIF or HEIC/HEIF of up to 20 MB
(a `data:` URL; on `/v1/messages` a `base64` source). The server fetches no URLs. An image that unpacks to more
than `--max-image-megapixels` (default 256), or images that unpack to more than twice that together,
are HTTP 400 `invalid_request_error` on every endpoint that takes images. The size is read from the
file's header, and the message names it and the limit:
`image 1 of 1 is 60000 x 50000 pixels (3000 megapixels), more than the 256 megapixels an image may have (--max-image-megapixels)`.

The format is told by the file's content, not by the MIME type. Of a HEIC/HEIF file (`image/heic`,
`image/heif`: iPhone photos) the main picture is used, turned as the phone shows it; its depth map, HDR gain map and
Live Photo frames are ignored. Colours are taken as sRGB, as for the other formats, so a Display P3 photo
looks slightly paler. HEVC-coded pictures only: an AVIF file is a 400.

With thinking off (and for JSON output), a Qwen model's reply comes right after the think block
the template closed, and its first token often starts with a space (` red`). The content's
leading whitespace is trimmed, as llama.cpp's chat parser does, streamed or not. Reasoning, raw
`/v1/completions` text and other models' replies are as the model writes them.

---

## `/v1/completions`

### Fields honoured

| Field | Type | Notes |
|---|---|---|
| `model` | string | Required. |
| `prompt` | string | array | Required. |
| `max_tokens` | integer | Optional. |
| `temperature` | float | Optional. |
| `top_p` | float | Optional. |
| `top_k` | integer | Optional. |
| `min_p` | float | Optional. |
| `seed` | integer | Optional. |
| `presence_penalty` | float | Optional. Counts the reply's tokens only, not the prompt's. |
| `frequency_penalty` | float | Optional. Counts the reply's tokens only, not the prompt's. |
| `repetition_penalty` | float | Optional. Counts the reply's tokens and the prompt's: all of it, with the chat template's tokens, as in HF transformers and vLLM. `1` is off. |
| `n` | integer | Optional. |
| `stop` | string | array | Optional. |
| `stream` | boolean | Default `false`. |
| `stream_options` | object | Optional. |
| `response_format` | object | `text`, `json_object`, or `json_schema`; see [JSON output](#json-output). |
| `echo` | boolean | Default `false`. |
| `logprobs` | integer | Optional. |
| `prompt_logprobs` | integer | Optional, 0-256, non-streaming only (extension). Scores the prompt's own tokens: see [Prompt log probabilities](#prompt-log-probabilities). |
| `prompt_logprobs_last` | integer | Optional, 1-1024, default 1024 (extension). How many of the prompt's last tokens are scored. |
| `priority` | integer | Default `0`. Queue order under `--scheduling-policy priority`, lower first. |
| `control_vector` | boolean or number | Optional (not an OpenAI field). `true` steers the reply with the server's control vector, a number with that factor, `false` leaves it alone; default: `false`, unless the server runs with `--control-vector-default on` or an admin [changed it](serving.md#change-the-default-while-the-server-runs). With `--control-vector-override` the vector is always on: leave the field out or send `true`; see [Control vectors](serving.md#control-vectors). |
| `user` | string | Optional. The client under `--fair-share user`. |

### Prompt log probabilities

With `prompt_logprobs: k` the choice carries `prompt_logprobs`: for each of the prompt's last
`prompt_logprobs_last` tokens (the first prompt token is never scored) its position, token id, log probability
given the prompt before it, and the `k` most likely `[token id, log probability]` pairs at that position. Use it
for perplexity and KL-divergence checks (teacher-forced: the prompt is the reference text). The rows come from
the same prompt steps that serve the request (same chunks and kernels). The logits are computed 64 or 128 positions
at a time and only the scores are kept; should the GPU have no memory left even for that, this request fails with an
error that says so and the others go on. Positions served from the prefix cache ran no step and have no entry.

```json
"prompt_logprobs": {
  "positions": [1021, 1022],
  "token_ids": [279, 3283],
  "token_logprobs": [-0.41, -2.7],
  "top_logprobs": [[[279, -0.41], [264, -1.6]], [[1879, -0.6], [3283, -2.7]]]
}
```

### Example

**Request**
```sh
curl -s localhost:8090/v1/completions -H 'content-type: application/json' \
  -d '{"model":"mock","prompt":"hi"}'
```

**Response**
```json
{
  "id": "cmpl-759c2781ac224667864bbd09f05687b5",
  "object": "text_completion",
  "created": 1792166607,
  "model": "mock",
  "choices": [
    {
      "index": 0,
      "text": "You said: hi",
      "finish_reason": "stop",
      "logprobs": null
    }
  ],
  "usage": {
    "prompt_tokens": 1,
    "completion_tokens": 3,
    "total_tokens": 4
  },
  "timings": {
    "prompt_n": 1,
    "prompt_ms": 6.1549320000000005,
    "prompt_per_second": 162.47133193348031,
    "predicted_n": 3,
    "predicted_ms": 18.309815999999998,
    "predicted_per_second": 163.84654001984512
  }
}
```

### Errors

**JSON shape**
```json
{
  "error": {
    "message": "string",
    "type": "string",
    "param": "string | null",
    "code": "string | null"
  }
}
```

**Example**
```json
{
  "error": {
    "message": "Failed to deserialize the JSON body into the target type: prompt: data did not match any variant of untagged enum OneOrMany at line 1 column 29",
    "type": "invalid_request_error",
    "param": null,
    "code": null
  }
}
```

---

## `/v1/messages`

### Fields honoured

| Field | Type | Notes |
|---|---|---|
| `model` | string | Required. |
| `max_tokens` | integer | Required. |
| `system` | string | array | Optional. |
| `messages` | array | Required. |
| `stop_sequences` | array | Default `[]`. |
| `temperature` | float | Optional. |
| `top_p` | float | Optional. |
| `top_k` | integer | Optional. |
| `stream` | boolean | Default `false`. |
| `metadata` | any | Optional. `metadata.user_id` is the client under `--fair-share user`. |
| `tools` | array | Default `[]`. `defer_loading: true` changes nothing by default; with `--deferred-tools chat` or `tool-list` the tool stays out of the prompt until a `tool_reference` names it; see [Tool search](#tool-search). |
| `tool_choice` | object | `{"type": "auto"}` (default), `none`, `any`, or `{"type": "tool", "name": "..."}`; `disable_parallel_tool_use: true` beside `any` for a single call. See [Tool choice](#tool-choice). |
| `thinking` | object | Optional. `{"type": "enabled", "budget_tokens": N}` caps the reasoning at N tokens; see [Thinking budget](#thinking-budget). |
| `output_config` | object | Optional. `effort` is the reasoning effort, as `reasoning_effort` on chat completions (the levels are in `/v1/models`); see [Thinking budget](#thinking-budget). |
| `priority` | integer | Default `0`. Queue order under `--scheduling-policy priority`, lower first (not an Anthropic field). |
| `control_vector` | boolean or number | Optional (not an Anthropic field). `true` steers the reply with the server's control vector, a number with that factor, `false` leaves it alone; default: `false`, unless the server runs with `--control-vector-default on` or an admin [changed it](serving.md#change-the-default-while-the-server-runs). With `--control-vector-override` the vector is always on: leave the field out or send `true`; see [Control vectors](serving.md#control-vectors). |

### Example

**Request**
```sh
curl -s localhost:8090/v1/messages -H 'content-type: application/json' \
  -d '{"model":"mock","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}'
```

**Response**
```json
{
  "id": "msg_4aa122ff58574baf859d9e7fdc4564af",
  "type": "message",
  "role": "assistant",
  "content": [
    {
      "type": "text",
      "text": "You said: hi"
    }
  ],
  "model": "mock",
  "stop_reason": "end_turn",
  "stop_sequence": null,
  "usage": {
    "input_tokens": 1,
    "output_tokens": 3,
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 0
  },
  "timings": {
    "prompt_n": 1,
    "prompt_ms": 6.178573,
    "prompt_per_second": 161.8496698185811,
    "predicted_n": 3,
    "predicted_ms": 17.75115,
    "predicted_per_second": 169.00313500815443,
    "queue_ms": 0.031
  }
}
```

`timings` is not part of Anthropic's API; it is the object `/v1/chat/completions` sends. When
streaming it comes with `message_delta`.

### Errors

**JSON shape**
```json
{
  "type": "string",
  "error": {
    "type": "string",
    "message": "string"
  }
}
```

**Example**
```json
{
  "type": "error",
  "error": {
    "type": "invalid_request_error",
    "message": "Failed to deserialize the JSON body into the target type: missing field `max_tokens` at line 1 column 60"
  }
}
```

---

## `/v1/messages/count_tokens`

### Fields honoured

| Field | Type | Notes |
|---|---|---|
| `model` | string | Required. |
| `max_tokens` | integer | Optional (ignored). |
| `system` | string | array | Optional. |
| `messages` | array | Required. |
| `stop_sequences` | array | Default `[]`. |
| `temperature` | float | Optional. |
| `top_p` | float | Optional. |
| `top_k` | integer | Optional. |
| `stream` | boolean | Default `false`. |
| `metadata` | any | Optional. |
| `tools` | array | Default `[]`. |
| `tool_choice` | object | Optional. Checked as on `/v1/messages`. |
| `thinking` | object | Optional. |

### Example

**Request**
```sh
curl -s localhost:8090/v1/messages/count_tokens -H 'content-type: application/json' \
  -d '{"model":"mock","messages":[{"role":"user","content":"hi"}]}'
```

**Response**
```json
{
  "input_tokens": 1
}
```

### Errors

**JSON shape**
```json
{
  "type": "string",
  "error": {
    "type": "string",
    "message": "string"
  }
}
```

**Example**
```json
{
  "type": "error",
  "error": {
    "type": "invalid_request_error",
    "message": "invalid type: string \"hi\", expected a sequence"
  }
}
```

---

## `/v1/responses`

### Fields honoured

| Field | Type | Notes |
|---|---|---|
| `model` | string | Required. |
| `input` | string | array | Required. Items: `message`, `function_call`, `function_call_output`, `reasoning`, [`agent_message`](#agent-messages), [`tool_search_call` and `tool_search_output`](#tool-search), [`custom_tool_call` and `custom_tool_call_output`](#custom-tools), [`additional_tools`](#tools-that-come-later). |
| `instructions` | string | Optional. |
| `tools` | array | Default `[]`. Types: `function`, [`custom`](#custom-tools), [`namespace`](#namespaces), [`tool_search`](#tool-search). Any other type is a 400. |
| `tool_choice` | string or object | `auto` (default), `required`, or `{"type": "function", "name": "..."}`; `none` has no effect here. See [Tool choice](#tool-choice). |
| `parallel_tool_calls` | boolean | `false`: a single call when `tool_choice` requires one; no effect otherwise. |
| `max_output_tokens` | integer | Optional. Without it the reply may use the rest of the context (or `--default-max-tokens`, if the server sets it; 4096 was the default before). |
| `temperature` | float | Optional. |
| `top_p` | float | Optional. |
| `min_tokens` | integer | Default `0` (not an OpenAI field). The reply cannot end before this many tokens, reasoning included. At most the effective `max_output_tokens`. |
| `top_k`, `min_p`, `seed`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `ignore_eos`, `stop`, `thinking_budget_tokens`, `chat_template_kwargs` | | Optional (not OpenAI fields here). As on [`/v1/chat/completions`](#v1chatcompletions). |
| `extra_params` | object | Optional (llama.cpp's way to send such fields). Its fields count as if they stood in the request itself and win over the ones that do: `{"extra_params": {"seed": 42, "min_p": 0.05}}`. `repeat_penalty` works as a name for `repetition_penalty`. |
| `stream` | boolean | Default `false`. |
| `reasoning` | object | Optional. `effort` is the reasoning effort, as `reasoning_effort` on chat completions (the levels are in `/v1/models`), except that `minimal`, `low`, `medium`, `high`, `xhigh` and `max` never fail: one the template refuses is left out, with one warning in the log, and the model runs at its default (`minimal`: with thinking off, where the template can turn it off); see [Thinking budget](#thinking-budget). |
| `text.format` | object | JSON output format; see [JSON output](#json-output). |
| `previous_response_id` | string | Optional. |
| `store` | boolean | Optional. |
| `priority` | integer | Default `0`. Queue order under `--scheduling-policy priority`, lower first. |
| `control_vector` | boolean or number | Optional (not an OpenAI field). `true` steers the reply with the server's control vector, a number with that factor, `false` leaves it alone; default: `false`, unless the server runs with `--control-vector-default on` or an admin [changed it](serving.md#change-the-default-while-the-server-runs). With `--control-vector-override` the vector is always on: leave the field out or send `true`; see [Control vectors](serving.md#control-vectors). |
| `user` | string | Optional. The client under `--fair-share user`. |

### Agent messages

Codex's multi-agent mode delivers a message between agents as an `agent_message` item:

```json
{"type": "agent_message", "author": "/root", "recipient": "/root/worker",
 "content": [{"type": "input_text", "text": "Look at the failing test."}]}
```

The model reads it as a user turn that starts with who sent it: `Message from agent /root to
/root/worker:` and a line break, then the text. A text that already starts with Codex's own header
(`Message Type: ...`, `Sender: ...`, `Payload:`) is left as it is, as long as its sender is the
`author`. The parts are joined as sent: `input_text`, `encrypted_content` and `input_image` (a
`data:` URL). Codex puts the message for a model that isn't OpenAI's in `encrypted_content` as plain
text; Legion passes it on as text and can't read one that is really encrypted.

### Namespaces

A tool of type `namespace` groups functions. The model sees each member as one function called
`NAMESPACE__NAME`; its call goes back with `namespace` and `name` apart, and a `function_call` in
`input` takes `namespace` too. Members of the namespace `functions` keep their plain names. A
namespace's own description is not shown to the model. Two tools that end up with the same name are
a 400 (only a plain function may be there twice, as before).

### Custom tools

A `custom` tool takes one text instead of JSON arguments. Chat formats only know functions, so the
model sees a function with the string parameter `input`; the call comes back as a `custom_tool_call`
with that text in `input` (streamed as `response.custom_tool_call_input.delta` and `.done`), and
`custom_tool_call` and `custom_tool_call_output` items are accepted in `input`. A `format` of type
`grammar` is shown to the model in the description; Legion does not enforce it.

### Tool search

With hundreds of tools, the client can leave their definitions out and let the model ask. The client
runs the search; Legion passes the items on.

1. Declare a tool `{"type": "tool_search", "execution": "client", "description": ..., "parameters":
   ...}`. The model sees a function `tool_search`. Say in the description what can be found: Legion
   shows nothing of the tools themselves. Functions with `defer_loading: true` may be in `tools` or
   left out; neither costs a prompt token until a search finds them (with `--deferred-tools upfront`,
   those in `tools` are in the prompt from the start).
2. The model's search comes back as a `tool_search_call` item with its `arguments` as an object. When
   streaming, that is `response.output_item.added` and `response.output_item.done`; there are no
   events for the arguments.
3. Send that item back, followed by a `tool_search_output` with the same `call_id` and the definitions
   found in `tools` (types `function`, `custom` and `namespace`):

```json
{"type": "tool_search_output", "call_id": "call_0", "execution": "client", "status": "completed",
 "tools": [{"type": "namespace", "name": "mcp__calendar", "description": "Calendar", "tools": [
   {"type": "function", "name": "create_event", "description": "Create an event.",
    "defer_loading": true, "parameters": {"type": "object", "properties": {"title": {"type": "string"}}}}]}]}
```

From then on the model can call them, and `strict` and `--tool-grammar` cover them like any other
tool. Keep the output in `input`: a tool is loaded for as long as the conversation holds the item that
brought it.

Tool search run by the server (`execution` missing on the tool, or `server`) is a 400. So is a field
Legion doesn't know on any of these items and tools (an unknown field on a plain function is still
ignored).

A search may also return a tool that is in `tools` without `defer_loading`. It keeps the definition it
has there.

Without a `tool_search` tool, `defer_loading` on a `function` or `custom` tool is ignored and the tool is listed, as
before. If the server runs with `--deferred-tools chat` or `tool-list`, that is a 400.

On `/v1/messages` this is Anthropic's custom tool search: put the tools in `tools` with
`defer_loading: true` and answer the model's call to your search function with a `tool_result` that
holds `{"type": "tool_reference", "tool_name": "..."}` blocks. Start the server with `--deferred-tools`
for this: by default every tool is in the prompt and `tool_reference` blocks in a result are ignored.
With `chat` and `tool-list`, at least one tool must not be deferred. Anthropic's
`tool_search_tool_regex_*` and `tool_search_tool_bm25_*` run on the server and are a 400.

`/v1/chat/completions` has no tool search in OpenAI's API. Legion takes the shape some chat templates
use: `defer_loading: true` on the tool or in its `function`, and a `tool` message whose `content` list
holds `{"type": "tool_reference", "name": "..."}` parts. By default every tool is listed, as with
`upfront`, and the result names the tools found.

#### Where found tools go

`--deferred-tools` says what the prompt does with tools that wait for a search:

| Value | The model sees them | Prompt tokens | Prefix cache |
|---|---|---|---|
| `chat` | Once found, in the conversation. | Only for tools that were found. | Kept. |
| `tool-list` | Once found, in the conversation and at the end of the prompt's tool list, in the order they were found. | Only for tools that were found. | The whole conversation is read again after a search that finds a new tool, or another definition of one. |
| `upfront` | All from the start, in the tool list, as if they weren't deferred. | For every tool. | Kept. |

Without the option, `/v1/responses` uses `tool-list`. `/v1/messages` lists every tool, as `upfront`
does, but the result doesn't name the tools found. Setting `upfront` adds the names, and in our tests
models then called the right tool more often. With `chat`, Qwen4-35B-A3B often doesn't notice that it can
call a tool it has found, and runs shell commands instead. Nemotron 3.5 30B and Muse Glimmer 1.5 mostly
do, so with those `chat` is worth a try for long conversations with many searches.

- **`chat` and `tool-list`:** the search's result has the names, and a system turn that Legion adds right after it has the
  definitions. If the chat template takes no system turn there (Qwen3.6's, Gemma 3's), the definitions
  are in the result. A chat template that knows `tool_reference` parts, such as GLM-5.3's, writes its
  own text for them there, if Legion finds that it writes whole definitions.
- **`chat` with an empty tool list** (no tools sent, or all of them deferred): the tools that come go
  into the list, as with `tool-list`. Templates explain how to write a call only next to that list.
- **`upfront`:** the result only names the tools.
- **`upfront` needs the tools in the request.** `/v1/messages` clients always send them. Codex keeps them
  to itself and sends only what a search found, so there `upfront` does the same as `tool-list`.

### Tools that come later

A client can also bring tools without a search, at any point of the conversation:

- `/v1/responses`: an `additional_tools` item, `{"type": "additional_tools", "role": "developer",
  "tools": [...]}`, with any tool `tools` takes.
- `/v1/messages`: a `tool_addition` block in a `system` message, with a `tool_reference` to a tool in
  `tools` or with the whole `tool_definition` (type `custom` only). `tool_removal` takes a tool away.
- `/v1/chat/completions`: `tools` on a `system` message (not an OpenAI field).

The model reads the definitions at that place; if they come between a call and its results (parallel
calls count as one), after the results, together with the rest of a system message that brings them.
With `--deferred-tools chat` that is the only place, so the prompt before it stays cached. With
`tool-list` and `upfront`, and without the option, the tools also go to the end of the tool list, and
the conversation is read again once. Ahead of the first message, `additional_tools` and a system
message's `tools` just join the tool list.

A tool that was in the list from the start keeps the definition it has there, and after a
`tool_removal` it stays in the list: the model is told not to call it any more, but Legion does not
refuse the call.

Legion stores nothing about tools: a loaded tool lasts as long as the client sends the item or message
that brought it.

### Example

**Request**
```sh
curl -s localhost:8090/v1/responses -H 'content-type: application/json' \
  -d '{"model":"mock","input":"hi"}'
```

**Response**
```json
{
  "id": "resp_ec126e12802b4ea9a14bd83821b98101",
  "object": "response",
  "created_at": 1792166619,
  "status": "completed",
  "error": null,
  "incomplete_details": null,
  "instructions": null,
  "max_output_tokens": null,
  "model": "mock",
  "output": [
    {
      "type": "message",
      "id": "msg_b34396ee35764340936501ad1e91c44a",
      "role": "assistant",
      "status": "completed",
      "content": [
        {
          "type": "output_text",
          "text": "You said: hi",
          "annotations": []
        }
      ]
    }
  ],
  "parallel_tool_calls": true,
  "previous_response_id": null,
  "reasoning": {
    "effort": null,
    "summary": null
  },
  "store": false,
  "temperature": null,
  "text": {
    "format": {
      "type": "text"
    }
  },
  "tool_choice": "auto",
  "tools": [],
  "top_p": null,
  "truncation": "disabled",
  "usage": {
    "input_tokens": 1,
    "input_tokens_details": {
      "cached_tokens": 0
    },
    "output_tokens": 3,
    "output_tokens_details": {
      "reasoning_tokens": 0
    },
    "total_tokens": 4
  },
  "timings": {
    "prompt_n": 1,
    "prompt_ms": 6.178573,
    "prompt_per_second": 161.8496698185811,
    "predicted_n": 3,
    "predicted_ms": 17.75115,
    "predicted_per_second": 169.00313500815443,
    "queue_ms": 0.031
  },
  "user": null,
  "metadata": {}
}
```

`timings` is not part of OpenAI's API; it is the object `/v1/chat/completions` sends. When streaming
it is in the response of the last event (`response.completed` or `response.incomplete`).

### Errors

**JSON shape**
```json
{
  "error": {
    "message": "string",
    "type": "string",
    "param": "string | null",
    "code": "string | null"
  }
}
```

**Example**
```json
{
  "error": {
    "message": "Failed to deserialize the JSON body into the target type: input: data did not match any variant of untagged enum ResponsesInput at line 1 column 28",
    "type": "invalid_request_error",
    "param": null,
    "code": null
  }
}
```

---

## `/v1/models`

Also at `/models` (llama.cpp's path); `/v1/models/{id}` returns one entry, and an unknown id is a
404 with an OpenAI error (`type: "invalid_request_error"`, `code: "model_not_found"`,
`param: "model"`), like vLLM's.

### Fields honoured
None. This is a `GET` endpoint.

### What an entry carries

Each entry has OpenAI's `id`, `object`, `created`, `owned_by`, and what other servers' clients
read (#1395). A value Legion does not know is left out, never guessed.

| Field | Read by | Value |
| :--- | :--- | :--- |
| `capabilities` | Anthropic Models API clients | `image_input`, `thinking` (`types.enabled`, `types.adaptive`) and `effort`, each `{"supported": <bool>}`. `effort` has one leaf per level `low`, `medium`, `high`, `xhigh`, `max`, plus `minimal`, `none` or `off` where the model takes them, `"maps_to"` where a level runs as another, `"enforced_by": "engine"` on an `off` the template does not have but the engine does ([Thinking off](#thinking-off)), and the `default` level. Probed from the chat template at load (see [Thinking budget](#thinking-budget)). Legion's own `control_vector`: `{"supported": true, "default": "off"}` when the server has a [control vector](serving.md#control-vectors) loaded (`default`: what a request without the field gets; with `--control-vector-override` it is part of the weights and always on: `{"supported": true, "default": "on", "fixed": true}`, and requests leave the field out or send `true`), else `{"supported": false}`. Until #1421 this was a list (`["vision"]`). |
| `max_model_len` | vLLM, SGLang, Atlas | The per-sequence context: `--ctx-size`, or the model's native context when `--ctx-size 0`. |
| `context_length` | llama.cpp router mode, OpenRouter | The same value. |
| `root` | vLLM, SGLang | The checkpoint's file or directory NAME (never a path), else the model id. |
| `parent` | vLLM, SGLang | Always `null` (they list LoRA adapters under their base model; Legion has none). |
| `permission` | vLLM (legacy OpenAI) | One default `model_permission` object, `id` `modelperm-<id>`. |
| `architecture` | llama.cpp, Strata | `input_modalities` `["text"]`, or `["text", "image"]` with a vision tower; `output_modalities` `["text"]`. |
| `meta.n_ctx` | llama.cpp, Strata | The per-sequence context, as `max_model_len`. |
| `meta.n_ctx_train` | llama.cpp | The model's native context (GGUF `<arch>.context_length`; a safetensors checkpoint's `max_position_embeddings`). |
| `meta.n_vocab` | llama.cpp | Tokens in the vocabulary. |
| `meta.vocab_type` | llama.cpp | llama.cpp's `llama_vocab_type`: 1 SPM, 2 BPE, 3 WPM, 4 UGM, 5 RWKV. |
| `meta.n_embd` | llama.cpp | The input embedding width. |
| `meta.n_params` | llama.cpp | Elements of all weight tensors. |
| `meta.size` | llama.cpp | Bytes of all weight tensors. |
| `meta.ftype` | llama.cpp | GGUF `general.file_type` (GGUF files only). |

With `--served-model-name`, every alias is an entry of its own (its own `permission` id, the
same `root`).

### Example

**Request**
```sh
curl -s localhost:8090/v1/models
```

**Response** (the mock engine: no checkpoint, so `meta` holds only the context)
```json
{
  "object": "list",
  "data": [
    {
      "id": "mock",
      "object": "model",
      "created": 1792166596,
      "owned_by": "legion",
      "capabilities": {
        "image_input": { "supported": true },
        "thinking": { "supported": false, "types": { "enabled": { "supported": false }, "adaptive": { "supported": false } } },
        "effort": { "supported": false, "low": { "supported": false }, "medium": { "supported": false }, "high": { "supported": false }, "xhigh": { "supported": false }, "max": { "supported": false }, "off": { "supported": false } },
        "control_vector": { "supported": false }
      },
      "max_model_len": 32768,
      "context_length": 32768,
      "root": "mock",
      "parent": null,
      "permission": [
        {
          "id": "modelperm-mock",
          "object": "model_permission",
          "created": 1792166596,
          "allow_create_engine": false,
          "allow_sampling": true,
          "allow_logprobs": true,
          "allow_search_indices": false,
          "allow_view": true,
          "allow_fine_tuning": false,
          "organization": "*",
          "group": null,
          "is_blocking": false
        }
      ],
      "architecture": {
        "input_modalities": ["text", "image"],
        "output_modalities": ["text"]
      },
      "meta": { "n_ctx": 32768 }
    }
  ]
}
```

Qwen4-35B-A3B's template takes `low`, `high` and `xhigh` (and `off`), with `high` as its default:

```json
"capabilities": {
  "image_input": { "supported": false },
  "thinking": { "supported": true, "types": { "enabled": { "supported": true }, "adaptive": { "supported": true } } },
  "effort": {
    "supported": true,
    "low": { "supported": true }, "medium": { "supported": false }, "high": { "supported": true },
    "xhigh": { "supported": true }, "max": { "supported": false }, "off": { "supported": true },
    "default": "high"
  }
}
```

A GGUF model's `meta` has every field, e.g.
`{"n_ctx": 65536, "n_ctx_train": 262144, "n_vocab": 248320, "vocab_type": 2, "n_embd": 2048, "n_params": ..., "size": ..., "ftype": 15}`.

---

## `/props`

llama.cpp's server info, for front ends written against llama.cpp. Same API-key rule as
`/v1/models`.

| Field | Value |
| :--- | :--- |
| `default_generation_settings.n_ctx` | The per-sequence context. |
| `default_generation_settings.params` | The sampling defaults the server applies to a request that omits them (see `--sampling-defaults`), in llama.cpp's names: `temperature`, `top_k`, `top_p`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`. |
| `total_slots` | Sequences served at once (`--max-seqs`, all replicas'). |
| `model_alias` | The served name (the first `--served-model-name`, else the model id). |
| `model_path` | The checkpoint's file NAME only, no directory; left out when unknown. |
| `modalities` | `{"vision": <bool>, "audio": false}`. |
| `chat_template` | The template the server renders with; left out without one. |
| `chat_template_caps` | llama.cpp's template capabilities, probed the way llama.cpp does: `supports_string_content`, `supports_typed_content`, `supports_system_role`, `supports_tools`, `supports_tool_calls`, `supports_parallel_tool_calls`, `supports_object_arguments`, `supports_preserve_reasoning`, `supports_reasoning_effort`, `reasoning_effort_levels` and `reasoning_effort_rejected`. `{}` without a template. |
| `control_vector` | The loaded [control vector](serving.md#control-vectors): `file` (name), `mode`, `scale`, `default` (`off` / `on`), `layers` (first, last) and, with `--control-vector-override`, `fixed: true`; left out without one. |
| `build_info` | `<version>-<git commit>`. |

**Response** (mock engine)
```json
{
  "default_generation_settings": {
    "n_ctx": 32768,
    "params": {
      "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
      "presence_penalty": 0.0, "frequency_penalty": 0.0, "repeat_penalty": 1.0
    }
  },
  "total_slots": 64,
  "model_alias": "mock",
  "modalities": { "vision": true, "audio": false },
  "chat_template_caps": {},
  "build_info": "0.1.0-783614b"
}
```

Qwen4-35B-A3B's `chat_template_caps` (llama.cpp gives the same):

```json
{
  "reasoning_effort_levels": ["low", "high", "xhigh"],
  "reasoning_effort_rejected": ["minimal", "medium", "max"],
  "supports_object_arguments": true, "supports_parallel_tool_calls": true,
  "supports_preserve_reasoning": true, "supports_reasoning_effort": true,
  "supports_string_content": true, "supports_system_role": true, "supports_tool_calls": true,
  "supports_tools": true, "supports_typed_content": true
}
```

`legion template-caps --model <checkpoint>` prints both this and the `/v1/models` capabilities
from the checkpoint's headers alone (no tensor data, no GPU).

---

## `/slots`

llama.cpp's per-slot state: one entry per sequence slot (`--max-seqs`). Legion has no fixed
slot ids, so an admitted request takes the lowest free slot and keeps it until it ends; idle
slots pad the list up to `--max-seqs`. `n_prompt_tokens` is the prompt of the running or last
request in that slot (a context meter divides it by `n_ctx`). Same API-key rule as
`/v1/models`.

**Response** (mock engine, `max_batch` 2, one request running)
```json
[
  { "id": 0, "n_ctx": 32768, "is_processing": true, "n_prompt_tokens": 2 },
  { "id": 1, "n_ctx": 32768, "is_processing": false, "n_prompt_tokens": 0 }
]
```

---

## `/health`

### Fields honoured
None. This is a `GET` endpoint.

With `--tp 2` and one rank per GPU, a GPU that fails stops both for good; on any setup, so does a panic of the thread
that runs the model. Open requests get an error. `/health` then answers 503 with
`"status": "stopped"` and the reason in `error`. After a grace period of five seconds the server shuts down and the
process ends with status 1, so a supervisor (systemd's `Restart=on-failure`) can start it again. If the shutdown
hangs, for example on a GPU that no longer answers, the process is forced to exit 15 seconds after the stop.

### Example

**Request**
```sh
curl -s localhost:8090/health
```

**Response**
```json
{
  "status": "ok",
  "version": "0.1.0",
  "git": "783614b",
  "models": [
    "mock"
  ]
}
```

---

## `/metrics`

### Fields honoured
None. This is a `GET` endpoint.

### Example

**Request**
```sh
curl -s localhost:8090/metrics
```

**Response**
```text
# HELP legion_http_requests HTTP requests by matched route and status class.
# TYPE legion_http_requests counter
legion_http_requests_total{route="/v1/responses",status="2xx"} 1
legion_http_requests_total{route="/v1/chat/completions",status="2xx"} 1
legion_http_requests_total{route="/v1/messages",status="2xx"} 1
legion_http_requests_total{route="/v1/models",status="2xx"} 1
legion_http_requests_total{route="/v1/messages/count_tokens",status="2xx"} 1
legion_http_requests_total{route="/health",status="2xx"} 2
legion_http_requests_total{route="/v1/completions",status="2xx"} 1
...
```

## JSON output

Chat and legacy completions accept `"response_format":{"type":"json_object"}` for a
JSON object, or a schema such as:

```json
{"response_format":{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"boolean"}},"required":["a","b"]},"strict":true}}}
```

For `/v1/responses`, use `text.format` with `name`, `schema`, and optional `strict`
directly alongside `type`:

```json
{"text":{"format":{"type":"json_schema","name":"answer","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]},"strict":true}}}
```

`{"type":"text"}` preserves normal output. `strict` is accepted and ignored: JSON Schema
is always enforced. Unknown format types, missing schemas, and unsupported schema features
(such as `pattern`) return HTTP 400 with `error.param` set to `response_format` or `text.format`,
including for streaming requests.

The Qwen3.5 engine constrains each sampled token with the grammar engine. JSON requests
turn thinking off (`thinking = Some(false)`), overriding reasoning settings and
`chat_template_kwargs.enable_thinking`, so the output is the JSON document. Speculative
drafting is disabled for these requests. Reaching `max_tokens` or the context limit can
truncate the document (`finish_reason: "length"`); user stop strings can also end it early.
The grammar's supported schema subset and nesting limits are documented in
[`src/grammar/mod.rs`](../src/grammar/mod.rs).

Tools with `"strict": true` get the same enforcement for their calls (Qwen3-Coder call format);
see [Constrained output](serving.md#constrained-output-json-and-strict-tool-calls) for what is
constrained, the supported schemas and `--grammar-threads`.

The mock only proves request plumbing: it emits `{}` for JSON object mode and object schemas
without required properties, and its usual text otherwise. The Anthropic API is unchanged.

## Tool choice

| Chat completions | Messages | Responses | The reply |
|---|---|---|---|
| `"auto"` or left out | `{"type": "auto"}` | `"auto"` | the model decides |
| `"none"` | `{"type": "none"}` | - | the model decides, without `--tool-grammar` |
| `"required"` | `{"type": "any"}` | `"required"` | at least one call |
| `{"type": "function", "function": {"name": N}}` | `{"type": "tool", "name": N}` | `{"type": "function", "name": N}` (or `"custom"`), with `"namespace"` for a namespace's tool | one call, of the tool N |

A required call comes after the reasoning, if there is any, with no text before it, and is written
under the grammar of [strict tool calls](serving.md#constrained-output-json-and-strict-tool-calls),
whether the tool is `strict` or not. The reply cannot end before it; when `max_tokens` runs out first,
the finish reason is `length` and there is no call. With `parallel_tool_calls: false`
(`disable_parallel_tool_use` on messages), and always with a named tool, the reply ends after that
one call; otherwise text or more calls may follow it.

These are a 400: a required call without `tools`, a name that is not in `tools` (or of a deferred tool
no search has [loaded](#tool-search) yet), a required call with a JSON `response_format`, `allowed_tools` in mode `required`, any other unknown choice, a strict tool
whose schema the grammar cannot express, and a required call on a model whose call format Legion has
no grammar for. The grammar covers the Qwen3-Coder format (Qwen3.5 and later); Gemma 4, GLM, Mistral
(NemoChonk), Muse Glimmer, Kimi-K3 and Inkling-2 only take `auto` and `none`.

## Thinking budget

A request can cap a reply's reasoning: `thinking_budget_tokens` on chat completions (llama.cpp's
name; Strata's `reasoning_budget_tokens` is accepted too), or Anthropic's
`thinking: {"type": "enabled", "budget_tokens": N}` on messages. Once the reasoning holds N
tokens, the engine writes the model's own end of reasoning in place of its next tokens and the
answer follows:

| Format | Written at the budget |
|---|---|
| Qwen (`<think>`) | `\n</think>\n\n`, as the template closes thinking |
| GLM | `</think>` |
| Gemma 4 | `<channel\|>` (only the `thought` channel counts) |
| Inkling-2 | `<\|end_message\|>` of the thinking message |
| Mistral (NemoChonk) | `[/THINK]` |
| Muse Glimmer | `<\|eom\|>` of the message to `self` |

Only the tokens inside the reasoning count, not its markers, and the close never splits a
character, so `reasoning_content` holds at most N tokens (one or two more when a character is
split over tokens). `0` closes the reasoning as soon as it opens. The budget works with
streaming, speculative decoding and any `--max-seqs`; the drafts of a step end where the close
goes in. JSON output (`response_format`) has no reasoning, so no budget. There is no server
default: without a budget in the request nothing changes. A model whose chat format has no
reasoning markers ignores it.

`reasoning_effort` goes to the template when the template reads it (or `reasoning_strength`).
At load Legion renders the template once per level, as llama.cpp does: a level that renders
differently is one the model takes, a level the template refuses gets a 400 naming the levels
it takes, and a level that renders like an unknown value is left to the template (GLM-5.3-Flash
runs those at its default, Max). This covers Qwen4 (`low`, `high`, `xhigh`), Qwen3.8 (`low`,
`medium`, `xhigh`), NemoChonk (`low`, `high`, `max`), DeepSeek-V4.1, GLM-5.3-Flash, Inkling-2
and Muse Glimmer with no per-model code; `/props` and `/v1/models` show what each takes. A template with
only `enable_thinking` (Qwen3.5, Gemma 4, Nemotron 3.5) gets thinking on or off (`none`,
`minimal` and `off` turn it off) and no levels. The same variable in `chat_template_kwargs`
wins. A model whose template has neither, but whose chat format has reasoning markers, gets a
budget instead, unless the request sent one:

| `reasoning_effort` | Budget |
|---|---|
| `none` | 0 |
| `minimal` | 256 |
| `low` | 1024 |
| `medium` | 4096 |
| `high` | 16384 |
| `xhigh`, `max` | none |

### Thinking off

A request that says no thinking gets no reasoning, on every model whose reasoning the server
separates: `reasoning_effort: "none"` (or `"off"`) or
`chat_template_kwargs: {"enable_thinking": false}` on chat completions,
`reasoning: {"effort": "none"}` on responses, `thinking: {"type": "disabled"}` (or, without
`thinking`, `output_config: {"effort": "none"}`) on messages. Raw completions have no template,
so nothing to turn off.

- A template with an off of its own (Qwen, Gemma 4, Nemotron 3.5, DeepSeek-V4.1, Kimi-K3, and
  Inkling-2's effort `none`) gets it.
- A template without one (NemoChonk, GLM-5.3-Flash, Muse Glimmer, or one with no switch at all)
  gets its lowest level, if it has levels, and the engine closes the reasoning as soon as it
  opens, as a budget of 0 does. `/v1/models` then has
  `"off": {"supported": true, "enforced_by": "engine"}`. The opening and closing markers are
  generated tokens: they count in `completion_tokens` and `max_tokens` (two on NemoChonk).

Off wins over an effort level or a budget sent beside it, except that `enable_thinking: true`
wins over `reasoning_effort: "none"`. `minimal` is not off.
