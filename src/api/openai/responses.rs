//! Wire types for `POST /v1/responses`, the stateless subset.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use super::Timings;
use crate::api::OneOrMany;

/// Read through its own `Deserialize` below, which first merges `extra_params` into the body.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ResponsesRequest {
    pub model: String,
    pub text: Option<serde_json::Value>,
    pub input: ResponsesInput,
    pub instructions: Option<String>,
    #[serde(default)]
    pub tools: Vec<serde_json::Value>,
    pub tool_choice: Option<serde_json::Value>,
    /// `false`: one call at most, when `tool_choice` requires one.
    pub parallel_tool_calls: Option<bool>,
    pub max_output_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    /// Not in the OpenAI spec (vLLM extension); must be <= the effective `max_output_tokens`.
    pub min_tokens: Option<u32>,
    // The fields from here to `chat_template_kwargs` are not in the OpenAI spec either; they mean
    // what they mean on `/v1/chat/completions`.
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub seed: Option<u64>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    /// `repeat_penalty` is llama.cpp's name.
    #[serde(alias = "repeat_penalty")]
    pub repetition_penalty: Option<f32>,
    pub ignore_eos: Option<bool>,
    pub stop: Option<OneOrMany>,
    #[serde(alias = "reasoning_budget_tokens")]
    pub thinking_budget_tokens: Option<u32>,
    pub chat_template_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(default)]
    pub stream: bool,
    pub reasoning: Option<ReasoningConfig>,
    pub previous_response_id: Option<String>,
    pub store: Option<bool>,
    /// Queue priority, lower first (`--scheduling-policy priority`, #625).
    pub priority: Option<i32>,
    /// Not in the OpenAI spec: steers the reply with the server's control vector
    /// (`--control-vector`): true, false or a factor. Default: off
    /// (`--control-vector-default`).
    pub control_vector: Option<crate::api::ControlVector>,
    /// The end user, the fair-share key under `--fair-share user` (#625).
    pub user: Option<String>,
}

/// The fields of [`ResponsesRequest`] that have two names.
const SAME_FIELD: [[&str; 2]; 2] = [
    ["repetition_penalty", "repeat_penalty"],
    ["thinking_budget_tokens", "reasoning_budget_tokens"],
];

impl<'de> Deserialize<'de> for ResponsesRequest {
    /// llama.cpp's `extra_params`: an object whose fields count as if they stood in the request
    /// itself, and win over the ones that do.
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let mut body = serde_json::Value::deserialize(d)?;
        if let Some(fields) = body.as_object_mut() {
            match fields.remove("extra_params") {
                None | Some(serde_json::Value::Null) => {}
                Some(serde_json::Value::Object(extra)) => {
                    // The other name of a field would stay beside it and read as a duplicate.
                    for pair in SAME_FIELD {
                        if pair.iter().any(|name| extra.contains_key(*name)) {
                            fields.retain(|name, _| !pair.contains(&name.as_str()));
                        }
                    }
                    fields.extend(extra);
                }
                Some(_) => return Err(D::Error::custom("`extra_params` must be an object")),
            }
        }
        // The derived reader, not this one: `remote = "Self"` makes it an inherent function,
        // which path syntax resolves before the trait method. `body` is a buffered `Value`,
        // so the extractor's own path tracking stopped above here; re-tracking it against
        // the value keeps the field name of a typed failure (`temperature: invalid type: ...`)
        // instead of losing it at this boundary.
        struct Typed(ResponsesRequest);
        impl<'de2> Deserialize<'de2> for Typed {
            fn deserialize<D2: Deserializer<'de2>>(d2: D2) -> Result<Self, D2::Error> {
                Ok(Typed(ResponsesRequest::deserialize(d2)?))
            }
        }
        let typed: Typed = serde_path_to_error::deserialize(body).map_err(|e| {
            let path = e.path().to_string();
            let prefix = if path == "." { String::new() } else { format!("{path}: ") };
            D::Error::custom(format!("{prefix}{}", e.inner()))
        })?;
        Ok(typed.0)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ReasoningConfig {
    /// As `reasoning_effort` on chat completions.
    pub effort: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ResponsesInput {
    Text(String),
    Items(Vec<InputItem>),
}

/// The items agents send beyond messages, reasoning and function calls.
const AGENT_ITEMS: [&str; 6] = [
    "agent_message",
    "tool_search_call",
    "tool_search_output",
    "additional_tools",
    "custom_tool_call",
    "custom_tool_call_output",
];

/// One element of an `input` list. `message` is the default when `type` is absent.
#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "serde_json::Value")]
pub enum InputItem {
    Message(InputMessage),
    FunctionCall {
        call_id: String,
        namespace: Option<String>,
        name: String,
        arguments: String,
    },
    FunctionCallOutput {
        call_id: String,
        output: serde_json::Value,
    },
    Reasoning {
        content: Vec<ReasoningPart>,
        summary: Vec<ReasoningPart>,
    },
    /// One of [`AGENT_ITEMS`], as sent: the server reads it, so that an error can say which
    /// field is wrong.
    Agent(serde_json::Value),
    Unknown,
}

impl TryFrom<serde_json::Value> for InputItem {
    type Error = serde_json::Error;

    fn try_from(mut v: serde_json::Value) -> Result<Self, Self::Error> {
        let kind = v.get("type").and_then(|t| t.as_str()).unwrap_or("message");
        if AGENT_ITEMS.contains(&kind) {
            return Ok(Self::Agent(v));
        }
        if !matches!(
            kind,
            "message" | "function_call" | "function_call_output" | "reasoning"
        ) {
            return Ok(Self::Unknown);
        }
        let kind = kind.to_string();
        if let Some(o) = v.as_object_mut() {
            o.insert("type".into(), kind.into());
        }
        Ok(match serde_json::from_value::<TypedItem>(v)? {
            TypedItem::Message(m) => Self::Message(m),
            TypedItem::FunctionCall {
                call_id,
                namespace,
                name,
                arguments,
            } => Self::FunctionCall {
                call_id,
                namespace,
                name,
                arguments,
            },
            TypedItem::FunctionCallOutput { call_id, output } => {
                Self::FunctionCallOutput { call_id, output }
            }
            TypedItem::Reasoning { content, summary } => Self::Reasoning { content, summary },
        })
    }
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TypedItem {
    Message(InputMessage),
    FunctionCall {
        call_id: String,
        namespace: Option<String>,
        name: String,
        arguments: String,
    },
    FunctionCallOutput {
        call_id: String,
        output: serde_json::Value,
    },
    Reasoning {
        #[serde(default)]
        content: Vec<ReasoningPart>,
        #[serde(default)]
        summary: Vec<ReasoningPart>,
    },
}

#[derive(Debug, Clone, Deserialize)]
pub struct InputMessage {
    /// `system | developer | user | assistant`
    pub role: String,
    pub content: InputContent,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum InputContent {
    Text(String),
    Parts(Vec<InputPart>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InputPart {
    /// `default` on `text`: a proxy that omits the field on an empty part
    /// (the OpenAI spec allows `""` and some forwarders drop the key instead).
    InputText {
        #[serde(default)]
        text: String,
    },
    OutputText {
        #[serde(default)]
        text: String,
    },
    /// A `data:<mime>;base64,<data>` URL (remote URLs are rejected by the server).
    InputImage { image_url: String },
    #[serde(other)]
    Unsupported,
}

/// `reasoning_text` in `content`, `summary_text` in `summary`.
#[derive(Debug, Clone, Deserialize)]
pub struct ReasoningPart {
    #[serde(default)]
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResponsesObject {
    pub id: String,
    pub object: &'static str,
    pub created_at: u64,
    /// `in_progress | completed | incomplete | failed`
    pub status: &'static str,
    pub error: Option<serde_json::Value>,
    pub incomplete_details: Option<IncompleteDetails>,
    pub instructions: Option<String>,
    pub max_output_tokens: Option<u32>,
    pub model: String,
    pub output: Vec<OutputItem>,
    pub parallel_tool_calls: bool,
    pub previous_response_id: Option<String>,
    pub reasoning: ReasoningOut,
    pub store: bool,
    pub temperature: Option<f32>,
    pub text: serde_json::Value,
    pub tool_choice: serde_json::Value,
    pub tools: Vec<serde_json::Value>,
    pub top_p: Option<f32>,
    pub truncation: &'static str,
    pub usage: Option<ResponsesUsage>,
    /// Not in OpenAI's API; only on a finished response.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<Timings>,
    pub user: Option<String>,
    pub metadata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct IncompleteDetails {
    pub reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReasoningOut {
    pub effort: Option<String>,
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutputItem {
    Reasoning {
        id: String,
        summary: Vec<serde_json::Value>,
        content: Vec<OutputText>,
        status: &'static str,
    },
    Message {
        id: String,
        role: &'static str,
        status: &'static str,
        content: Vec<OutputContent>,
    },
    FunctionCall {
        id: String,
        call_id: String,
        /// Of a `namespace` tool's member.
        #[serde(skip_serializing_if = "Option::is_none")]
        namespace: Option<String>,
        name: String,
        arguments: String,
        status: &'static str,
    },
    /// The model searches for tools; the client answers with a `tool_search_output`.
    ToolSearchCall {
        id: String,
        call_id: String,
        execution: &'static str,
        /// The arguments' JSON object (their text, should the model write something else).
        arguments: serde_json::Value,
        status: &'static str,
    },
    /// A call of a `custom` tool, which takes one text.
    CustomToolCall {
        id: String,
        call_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        namespace: Option<String>,
        name: String,
        input: String,
        status: &'static str,
    },
}

/// A `reasoning_text` content part.
#[derive(Debug, Clone, Serialize)]
pub struct OutputText {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub text: String,
}

/// An `output_text` content part of a message.
#[derive(Debug, Clone, Serialize)]
pub struct OutputContent {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub text: String,
    pub annotations: Vec<serde_json::Value>,
}

impl OutputContent {
    pub fn text(text: String) -> Self {
        Self {
            kind: "output_text",
            text,
            annotations: vec![],
        }
    }
}

impl OutputText {
    pub fn reasoning(text: String) -> Self {
        Self {
            kind: "reasoning_text",
            text,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ResponsesUsage {
    pub input_tokens: u32,
    pub input_tokens_details: InputTokensDetails,
    pub output_tokens: u32,
    pub output_tokens_details: OutputTokensDetails,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct InputTokensDetails {
    pub cached_tokens: u32,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct OutputTokensDetails {
    pub reasoning_tokens: u32,
}

impl From<crate::engine::Usage> for ResponsesUsage {
    fn from(u: crate::engine::Usage) -> Self {
        Self {
            input_tokens: u.prompt_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: u.cached_tokens,
            },
            output_tokens: u.completion_tokens,
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: 0,
            },
            total_tokens: u.prompt_tokens + u.completion_tokens,
        }
    }
}
