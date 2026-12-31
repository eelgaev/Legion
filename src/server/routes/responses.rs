//! `POST /v1/responses` (stateless subset)

use std::convert::Infallible;

use axum::extract::State;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use futures::{StreamExt, stream};
use serde_json::{Value, json};
use tokio_util::sync::DropGuard;

use crate::api::openai::{
    IncompleteDetails, OutputContent, OutputItem, OutputText, ReasoningOut, ResponsesObject,
    ResponsesRequest, Timings,
};
use crate::api::{new_id, unix_now};
use crate::engine::{FinishReason, TokenEvent, ToolCall, Usage};
use crate::server::AppState;
use crate::server::collect::collect;
use crate::server::convert;
use crate::server::convert::agent_items::{CallNames, CallTarget, custom_input};
use crate::server::error::{ApiError, ErrorKind, OpenAiError};
use crate::server::fair_share::{self, CallerKey};
use crate::server::json_body::{JsonBody, JsonBodyError};

pub async fn responses(
    State(state): State<AppState>,
    caller: Option<Extension<CallerKey>>,
    body: Result<JsonBody<ResponsesRequest>, JsonBodyError>,
) -> Result<Response, OpenAiError> {
    let JsonBody(req) = body?;
    let mut gen_req = convert::responses_request(&state, &req)?;
    gen_req.scheduling.share_key = fair_share::share_key(
        state.config.fair_share,
        caller.map(|Extension(c)| c),
        req.user.as_deref(),
    );
    let model = state.resolve_model(&req.model)?.served_name;
    // Dropping the guard (client gone, handler future dropped) cancels the request.
    let guard = gen_req.cancel.clone().drop_guard();
    let tokens = state.engine.generate(gen_req)?;
    let base = Base::new(&req, model);
    let names = CallNames::read(&req);

    if !req.stream {
        let c = collect(tokens).await.map_err(|message| ApiError {
            kind: ErrorKind::Internal,
            message,
            param: None,
        })?;
        drop(guard);
        let mut output = Vec::new();
        if !c.reasoning.is_empty() {
            output.push(reasoning_item(new_id("rs_"), c.reasoning));
        }
        if !c.text.is_empty() || c.tool_calls.is_empty() {
            output.push(message_item(new_id("msg_"), c.text));
        }
        output.extend(c.tool_calls.into_iter().map(|c| call_item(&names, c)));
        let finish = c.finish.unwrap_or(FinishReason::Stop);
        let resp = base.object(finish_status(finish), output, Some(c.usage));
        return Ok(Json(resp).into_response());
    }

    let mut st = ResponsesStream {
        base,
        names,
        seq: 0,
        open: None,
        output: Vec::new(),
        _guard: guard,
    };
    let first = st.created();
    let events = stream::iter(first)
        .chain(tokens.flat_map(move |ev| stream::iter(st.on_event(ev))))
        .map(Ok::<_, Infallible>);
    Ok(Sse::new(events).into_response())
}

fn finish_status(r: FinishReason) -> &'static str {
    match r {
        FinishReason::Length => "incomplete",
        _ => "completed",
    }
}

fn reasoning_item(id: String, text: String) -> OutputItem {
    OutputItem::Reasoning {
        id,
        summary: vec![],
        content: vec![OutputText::reasoning(text)],
        status: "completed",
    }
}

fn message_item(id: String, text: String) -> OutputItem {
    OutputItem::Message {
        id,
        role: "assistant",
        status: "completed",
        content: vec![OutputContent::text(text)],
    }
}

fn call_item(names: &CallNames, c: ToolCall) -> OutputItem {
    match names.target(c.name) {
        CallTarget::Function { namespace, name } => OutputItem::FunctionCall {
            id: new_id("fc_"),
            call_id: c.id,
            namespace,
            name,
            arguments: c.arguments,
            status: "completed",
        },
        CallTarget::Search => OutputItem::ToolSearchCall {
            id: new_id("tsc_"),
            call_id: c.id,
            execution: "client",
            arguments: match c.arguments.trim() {
                "" => json!({}),
                // Only an object goes back in as one; anything else stays the model's text.
                text => match serde_json::from_str(text) {
                    Ok(v @ Value::Object(_)) => v,
                    _ => Value::String(c.arguments),
                },
            },
            status: "completed",
        },
        CallTarget::Custom { namespace, name } => OutputItem::CustomToolCall {
            id: new_id("ctc_"),
            call_id: c.id,
            namespace,
            name,
            input: custom_input(c.arguments),
            status: "completed",
        },
    }
}

/// A finished call's item as it was when it was added: nothing of its arguments yet.
fn started(item: &OutputItem) -> Value {
    match item {
        OutputItem::FunctionCall {
            id,
            call_id,
            namespace,
            name,
            ..
        } => {
            let mut item = json!({
                "id": id, "type": "function_call", "call_id": call_id, "name": name,
                "arguments": "", "status": "in_progress",
            });
            if let Some(namespace) = namespace {
                item["namespace"] = namespace.as_str().into();
            }
            item
        }
        OutputItem::ToolSearchCall {
            id,
            call_id,
            execution,
            ..
        } => json!({
            "id": id, "type": "tool_search_call", "call_id": call_id, "execution": execution,
            "arguments": {}, "status": "in_progress",
        }),
        OutputItem::CustomToolCall {
            id,
            call_id,
            namespace,
            name,
            ..
        } => {
            let mut item = json!({
                "id": id, "type": "custom_tool_call", "call_id": call_id, "name": name,
                "input": "", "status": "in_progress",
            });
            if let Some(namespace) = namespace {
                item["namespace"] = namespace.as_str().into();
            }
            item
        }
        OutputItem::Reasoning { .. } | OutputItem::Message { .. } => {
            unreachable!("call_item builds calls")
        }
    }
}

/// The request fields echoed back in every response object.
struct Base {
    id: String,
    created_at: u64,
    model: String,
    instructions: Option<String>,
    max_output_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    effort: Option<String>,
    tools: Vec<Value>,
    /// The request's `tool_choice` when it requires a call, else `auto`.
    tool_choice: Value,
    parallel_tool_calls: bool,
    text_format: Value,
}

impl Base {
    fn new(req: &ResponsesRequest, model: String) -> Self {
        let forced = req
            .tool_choice
            .as_ref()
            .filter(|c| convert::requires_call(c));
        Self {
            id: new_id("resp_"),
            created_at: unix_now(),
            model,
            instructions: req.instructions.clone(),
            max_output_tokens: req.max_output_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            effort: req.reasoning.as_ref().and_then(|r| r.effort.clone()),
            tools: req.tools.clone(),
            tool_choice: forced.cloned().unwrap_or_else(|| "auto".into()),
            parallel_tool_calls: forced.is_none() || req.parallel_tool_calls != Some(false),
            text_format: req
                .text
                .as_ref()
                .and_then(|t| t.get("format"))
                .cloned()
                .unwrap_or_else(|| json!({"type":"text"})),
        }
    }

    fn object(
        &self,
        status: &'static str,
        output: Vec<OutputItem>,
        usage: Option<Usage>,
    ) -> ResponsesObject {
        ResponsesObject {
            id: self.id.clone(),
            object: "response",
            created_at: self.created_at,
            status,
            error: None,
            incomplete_details: (status == "incomplete").then_some(IncompleteDetails {
                reason: "max_output_tokens",
            }),
            instructions: self.instructions.clone(),
            max_output_tokens: self.max_output_tokens,
            model: self.model.clone(),
            output,
            parallel_tool_calls: self.parallel_tool_calls,
            previous_response_id: None,
            reasoning: ReasoningOut {
                effort: self.effort.clone(),
                summary: None,
            },
            store: false,
            temperature: self.temperature,
            text: json!({"format": self.text_format}),
            tool_choice: self.tool_choice.clone(),
            tools: self.tools.clone(),
            top_p: self.top_p,
            truncation: "disabled",
            timings: usage.as_ref().and_then(Timings::from_usage),
            usage: usage.map(Into::into),
            user: None,
            metadata: json!({}),
        }
    }
}

/// The output item currently being streamed.
enum Open {
    Reasoning {
        id: String,
        index: u32,
        text: String,
    },
    Message {
        id: String,
        index: u32,
        text: String,
    },
}

struct ResponsesStream {
    base: Base,
    names: CallNames,
    seq: u32,
    open: Option<Open>,
    /// Items already finished, in output order.
    output: Vec<OutputItem>,
    _guard: DropGuard,
}

impl ResponsesStream {
    /// Builds one SSE event: the `type` and `sequence_number` fields are added here.
    fn event(&mut self, kind: &str, mut data: Value) -> Event {
        let o = data.as_object_mut().expect("event data is an object");
        o.insert("type".into(), kind.into());
        o.insert("sequence_number".into(), self.seq.into());
        self.seq += 1;
        Event::default()
            .event(kind)
            .json_data(&data)
            .expect("API types always serialize")
    }

    fn created(&mut self) -> Vec<Event> {
        let resp = json!({"response": self.base.object("in_progress", vec![], None)});
        vec![
            self.event("response.created", resp.clone()),
            self.event("response.in_progress", resp),
        ]
    }

    fn next_index(&self) -> u32 {
        self.output.len() as u32
    }

    /// Finishes the open item, if any.
    fn close(&mut self, out: &mut Vec<Event>) {
        match self.open.take() {
            None => {}
            Some(Open::Reasoning { id, index, text }) => {
                out.push(self.event(
                    "response.reasoning_text.done",
                    json!({"item_id": id, "output_index": index, "content_index": 0, "text": text}),
                ));
                let item = reasoning_item(id, text);
                out.push(self.event(
                    "response.output_item.done",
                    json!({"output_index": index, "item": item}),
                ));
                self.output.push(item);
            }
            Some(Open::Message { id, index, text }) => {
                out.push(self.event(
                    "response.output_text.done",
                    json!({"item_id": id, "output_index": index, "content_index": 0, "text": text, "logprobs": []}),
                ));
                out.push(self.event(
                    "response.content_part.done",
                    json!({
                        "item_id": id, "output_index": index, "content_index": 0,
                        "part": OutputContent::text(text.clone()),
                    }),
                ));
                let item = message_item(id, text);
                out.push(self.event(
                    "response.output_item.done",
                    json!({"output_index": index, "item": item}),
                ));
                self.output.push(item);
            }
        }
    }

    fn open_reasoning(&mut self, out: &mut Vec<Event>) {
        let id = new_id("rs_");
        let index = self.next_index();
        let item = json!({"id": id, "type": "reasoning", "summary": [], "content": [], "status": "in_progress"});
        out.push(self.event(
            "response.output_item.added",
            json!({"output_index": index, "item": item}),
        ));
        self.open = Some(Open::Reasoning {
            id,
            index,
            text: String::new(),
        });
    }

    fn open_message(&mut self, out: &mut Vec<Event>) {
        let id = new_id("msg_");
        let index = self.next_index();
        let item = json!({"id": id, "type": "message", "role": "assistant", "status": "in_progress", "content": []});
        out.push(self.event(
            "response.output_item.added",
            json!({"output_index": index, "item": item}),
        ));
        out.push(self.event(
            "response.content_part.added",
            json!({
                "item_id": id, "output_index": index, "content_index": 0,
                "part": OutputContent::text(String::new()),
            }),
        ));
        self.open = Some(Open::Message {
            id,
            index,
            text: String::new(),
        });
    }

    fn on_event(&mut self, ev: TokenEvent) -> Vec<Event> {
        let mut out = Vec::new();
        match ev {
            // The Responses API ignores logprobs; the engine is never asked for them here.
            TokenEvent::Started { .. }
            | TokenEvent::Logprobs(_)
            | TokenEvent::PromptLogprobs(_) => {}
            TokenEvent::Reasoning(t) => {
                if !matches!(self.open, Some(Open::Reasoning { .. })) {
                    self.close(&mut out);
                    self.open_reasoning(&mut out);
                }
                if let Some(Open::Reasoning { id, index, text }) = &mut self.open {
                    text.push_str(&t);
                    let data = json!({"item_id": id, "output_index": index, "content_index": 0, "delta": t});
                    out.push(self.event("response.reasoning_text.delta", data));
                }
            }
            TokenEvent::Text(t) => {
                if !matches!(self.open, Some(Open::Message { .. })) {
                    self.close(&mut out);
                    self.open_message(&mut out);
                }
                if let Some(Open::Message { id, index, text }) = &mut self.open {
                    text.push_str(&t);
                    let data = json!({
                        "item_id": id, "output_index": index, "content_index": 0,
                        "delta": t, "logprobs": [],
                    });
                    out.push(self.event("response.output_text.delta", data));
                }
            }
            TokenEvent::ToolCall(c) => {
                self.close(&mut out);
                let index = self.next_index();
                let item = call_item(&self.names, c);
                out.push(self.event(
                    "response.output_item.added",
                    json!({"output_index": index, "item": started(&item)}),
                ));
                // The API has no argument events for a tool search.
                if let OutputItem::FunctionCall { id, arguments, .. } = &item {
                    out.push(self.event(
                        "response.function_call_arguments.delta",
                        json!({"item_id": id, "output_index": index, "delta": arguments}),
                    ));
                    out.push(self.event(
                        "response.function_call_arguments.done",
                        json!({"item_id": id, "output_index": index, "arguments": arguments}),
                    ));
                }
                if let OutputItem::CustomToolCall { id, input, .. } = &item {
                    out.push(self.event(
                        "response.custom_tool_call_input.delta",
                        json!({"item_id": id, "output_index": index, "delta": input}),
                    ));
                    out.push(self.event(
                        "response.custom_tool_call_input.done",
                        json!({"item_id": id, "output_index": index, "input": input}),
                    ));
                }
                out.push(self.event(
                    "response.output_item.done",
                    json!({"output_index": index, "item": item}),
                ));
                self.output.push(item);
            }
            TokenEvent::Finished { reason, usage, .. } => {
                self.close(&mut out);
                // A reply with no output at all still has one (empty) message.
                if self.output.is_empty() {
                    self.open_message(&mut out);
                    self.close(&mut out);
                }
                let status = finish_status(reason);
                let resp = self
                    .base
                    .object(status, std::mem::take(&mut self.output), Some(usage));
                let kind = if status == "completed" {
                    "response.completed"
                } else {
                    "response.incomplete"
                };
                out.push(self.event(kind, json!({"response": resp})));
            }
            TokenEvent::Error(message) => {
                let err = json!({"code": "server_error", "message": message});
                let mut resp = self.base.object("failed", vec![], None);
                resp.error = Some(err.clone());
                out.push(self.event("response.failed", json!({"response": resp})));
                out.push(self.event(
                    "error",
                    json!({"code": "server_error", "message": message, "param": null}),
                ));
            }
        }
        out
    }
}
