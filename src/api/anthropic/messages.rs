use serde::{Deserialize, Serialize};

use crate::api::openai::Timings;

#[derive(Debug, Clone, Deserialize)]
pub struct MessagesRequest {
    pub model: String,
    pub max_tokens: u32,
    pub system: Option<SystemPrompt>,
    pub messages: Vec<InputMessage>,
    #[serde(default)]
    pub stop_sequences: Vec<String>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    #[serde(default)]
    pub stream: bool,
    pub metadata: Option<serde_json::Value>,
    #[serde(default)]
    pub tools: Vec<ToolDef>,
    pub tool_choice: Option<serde_json::Value>,
    pub thinking: Option<ThinkingConfig>,
    /// `output_config.effort`: the reasoning effort, as `/v1/models` lists it.
    pub output_config: Option<OutputConfig>,
    /// Not in the Anthropic API (vLLM's extension): lower is served first under
    /// `--scheduling-policy priority`; default 0.
    pub priority: Option<i32>,
    /// Not in the Anthropic API: steers the reply with the server's control vector
    /// (`--control-vector`): true, false or a factor. Default: off
    /// (`--control-vector-default`).
    pub control_vector: Option<crate::api::ControlVector>,
}

impl MessagesRequest {
    /// `metadata.user_id`, the end user for `--fair-share user`.
    pub fn user_id(&self) -> Option<&str> {
        self.metadata.as_ref()?.get("user_id")?.as_str()
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum SystemPrompt {
    Text(String),
    Blocks(Vec<InputBlock>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct InputMessage {
    /// `user | assistant | system`
    pub role: String,
    pub content: InputContent,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum InputContent {
    Text(String),
    Blocks(Vec<InputBlock>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InputBlock {
    /// `default`: a proxy that omits the field on an empty text block
    /// (the Anthropic spec allows `""` and some forwarders drop the key instead).
    Text {
        #[serde(default)]
        text: String,
    },
    Image {
        source: serde_json::Value,
    },
    Document {
        source: serde_json::Value,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    ToolResult {
        tool_use_id: String,
        content: Option<ToolResultContent>,
        #[serde(default)]
        is_error: bool,
    },
    Thinking {
        thinking: String,
        #[serde(default)]
        signature: String,
    },
    RedactedThinking {
        data: String,
    },
    /// In a `tool_result`: a deferred tool the client's search found.
    ToolReference {
        tool_name: String,
    },
    /// In a `system` message: offers a tool from here on, named by a `tool_reference` or given
    /// with its `tool_definition`.
    ToolAddition {
        tool: serde_json::Value,
    },
    /// In a `system` message: takes the tool a `tool_reference` names away.
    ToolRemoval {
        tool: serde_json::Value,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ToolResultContent {
    Text(String),
    Blocks(Vec<InputBlock>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolDef {
    /// `custom`, or one of Anthropic's own tools.
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub name: String,
    pub description: Option<String>,
    #[serde(default)]
    pub input_schema: serde_json::Value,
    /// `true`: not in the prompt until a `tool_reference` names it.
    pub defer_loading: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OutputConfig {
    /// `low | medium | high | xhigh | max`, or a level the model's template takes.
    pub effort: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ThinkingConfig {
    /// `enabled | disabled | adaptive`
    #[serde(rename = "type")]
    pub kind: String,
    pub budget_tokens: Option<u32>,
}

/// The assistant reply (non-streaming), also the `message` of `message_start`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub role: String,
    pub content: Vec<OutputBlock>,
    pub model: String,
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
    pub usage: Usage,
    /// Not in Anthropic's API; `None` in `message_start`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<Timings>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutputBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        signature: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    #[serde(default)]
    pub cache_creation_input_tokens: u32,
    #[serde(default)]
    pub cache_read_input_tokens: u32,
}
