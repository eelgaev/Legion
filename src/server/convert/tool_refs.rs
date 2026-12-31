//! Tools that load during the conversation on `/v1/messages` and `/v1/chat/completions` (#1505,
//! #1519): `defer_loading` keeps a tool out of the prompt until a tool result names it in a
//! `tool_reference`, and a system message can bring tools or take them away. As on
//! `/v1/responses` ([`super::agent_items`]), such a tool is shown where that message is.

use serde_json::{Map, Value};

use super::ApiError;
use super::agent_items::{Found, ToolPlace, merge, names, set_loaded, turn};
use crate::api::anthropic::{InputBlock, InputContent, MessagesRequest, ToolDef};
use crate::api::openai;
use crate::engine::{Message, Tool};

struct Known {
    tool: Tool,
    /// In the prompt's tool list from the start.
    listed: bool,
    /// Loaded by a message, as the how-manieth.
    loaded: Option<usize>,
}

/// The tools a request knows, as its messages change them. Read the messages in order.
pub(super) struct Shelf {
    found: Found,
    known: Vec<Known>,
    /// Tools loaded so far.
    count: usize,
}

impl Shelf {
    /// `tools`: each with whether it is deferred.
    pub(super) fn new(place: ToolPlace, tools: impl Iterator<Item = (Tool, bool)>) -> Self {
        let mut shelf = Self {
            found: Found::new(place),
            known: Vec::new(),
            count: 0,
        };
        tools.for_each(|(tool, deferred)| shelf.list(tool, deferred));
        shelf
    }

    /// Adds a tool to the prompt's list, unless it waits for a search: only before the first
    /// message that isn't a system one. A name that is both listed and waiting is listed.
    pub(super) fn list(&mut self, tool: Tool, deferred: bool) {
        let listed = !self.found.place().waits(deferred);
        if listed {
            self.known.retain(|k| k.listed || k.tool.name != tool.name);
        } else if self.find(&tool.name).is_some() {
            return;
        }
        self.known.push(Known {
            tool,
            listed,
            loaded: None,
        });
    }

    fn find(&mut self, name: &str) -> Option<&mut Known> {
        self.known.iter_mut().find(|k| k.tool.name == name)
    }

    fn named(&mut self, param: &str, name: &str) -> Result<&mut Known, ApiError> {
        self.find(name).ok_or_else(|| {
            let message = format!("Tool reference '{name}' not found in available tools");
            ApiError::invalid_param(param, message)
        })
    }

    /// The model may call the tool `name` from here on. Returns its definition.
    fn load(&mut self, param: &str, name: &str) -> Result<Tool, ApiError> {
        let count = self.count;
        let known = self.named(param, name)?;
        let new = !known.listed && known.loaded.is_none();
        if new {
            known.loaded = Some(count);
        }
        let tool = known.tool.clone();
        self.count += usize::from(new);
        Ok(tool)
    }

    /// A tool defined during the conversation. One the prompt lists keeps the definition it has
    /// there, and a loaded one stays as it was shown if the new definition waits for a search. Any
    /// other is replaced.
    fn define(&mut self, tool: Tool, deferred: bool) {
        match self.find(&tool.name) {
            Some(k) if k.listed || (deferred && k.loaded.is_some()) => {}
            Some(k) => k.tool = tool,
            None => self.known.push(Known {
                tool,
                listed: false,
                loaded: None,
            }),
        }
    }

    /// The tools the model can call: those the prompt lists from the start, then the loaded ones
    /// in the order they came ([`set_loaded`] says which the prompt lists). A tool listed from
    /// the start stays when it is taken away: without it, the prompt would change from there.
    /// `messages` get the turns that show what results found.
    pub(super) fn finish(
        mut self,
        kwargs: &mut Map<String, Value>,
        messages: &mut Vec<Message>,
    ) -> Vec<Tool> {
        self.found.add_turns(messages);
        let (listed, mut loaded): (Vec<Known>, Vec<Known>) =
            self.known.into_iter().partition(|k| k.listed);
        loaded.retain(|k| k.loaded.is_some());
        loaded.sort_by_key(|k| k.loaded);
        let mut tools: Vec<Tool> = listed.into_iter().map(|k| k.tool).collect();
        let first = tools.len();
        tools.extend(loaded.into_iter().map(|k| k.tool));
        set_loaded(kwargs, self.found.place(), &tools, first);
        tools
    }
}

/// The text of one message's parts, in order. Tools that load next to each other share a block.
pub(super) struct Parts<'a> {
    shelf: &'a mut Shelf,
    /// Between two texts.
    glue: &'static str,
    /// The message's number.
    at: usize,
    /// Tools come from a search's result; else from a system message.
    result: bool,
    out: String,
    /// What was written last: a block or a text.
    last: Option<bool>,
    /// Tools to show, once something named one.
    loaded: Option<Vec<Tool>>,
    gone: Vec<String>,
    /// Whether the text has blocks.
    shows: bool,
}

impl<'a> Parts<'a> {
    /// For a tool's result, which will be message `at`.
    pub(super) fn result(shelf: &'a mut Shelf, glue: &'static str, at: usize) -> Self {
        Self::new(shelf, glue, at, true)
    }

    /// For a system message, which will be message `at`.
    pub(super) fn system(shelf: &'a mut Shelf, glue: &'static str, at: usize) -> Self {
        Self::new(shelf, glue, at, false)
    }

    fn new(shelf: &'a mut Shelf, glue: &'static str, at: usize, result: bool) -> Self {
        Self {
            shelf,
            glue,
            at,
            result,
            out: String::new(),
            last: None,
            loaded: None,
            gone: Vec::new(),
            shows: false,
        }
    }

    fn write(&mut self, piece: &str, block: bool) {
        if let Some(last) = self.last {
            self.out += if block || last { "\n" } else { self.glue };
        }
        self.out += piece;
        self.last = Some(block);
        self.shows |= block;
    }

    fn flush(&mut self) {
        if let Some(tools) = self.loaded.take() {
            let listed =
                |t: &Tool| (self.shelf.known.iter()).any(|k| k.listed && k.tool.name == t.name);
            let all_listed = tools.iter().all(listed);
            let text = match self.result {
                true => self.shelf.found.text(self.at, tools, all_listed),
                false => {
                    let mut once = Vec::with_capacity(tools.len());
                    merge(&mut once, tools);
                    match self.shelf.found.upfront() && all_listed {
                        true => format!("These tools can be called now: {}", names(&once)),
                        false => turn(&once),
                    }
                }
            };
            self.write(&text, true);
        }
        let gone = std::mem::take(&mut self.gone);
        if !gone.is_empty() {
            let names = gone.join(", ");
            let text = format!("These tools are gone now. Do not call them again: {names}");
            self.write(&text, true);
        }
    }

    pub(super) fn text(&mut self, text: &str) {
        self.flush();
        self.write(text, false);
    }

    /// Loads the tool that a `tool_reference` in a result names. Without `--deferred-tools`, a
    /// reference to a tool the prompt lists adds nothing on `/v1/messages`, as before tool search.
    fn found(&mut self, param: &str, name: &str) -> Result<(), ApiError> {
        let (chosen, upfront) = (self.shelf.found.chosen(), self.shelf.found.upfront());
        match self.shelf.find(name) {
            Some(k) if k.listed && !chosen => Ok(()),
            // Nothing waits for the reference: a tool that has gone since is no mistake.
            None if upfront => {
                if chosen {
                    self.loaded.get_or_insert_default();
                }
                Ok(())
            }
            _ => self.load(param, name),
        }
    }

    /// Loads the tool a `tool_reference` names.
    pub(super) fn reference(&mut self, param: &str, name: &str) -> Result<(), ApiError> {
        match self.result {
            true => self.found(param, name),
            false => self.load(param, name),
        }
    }

    /// A tool with its definition.
    pub(super) fn define(
        &mut self,
        param: &str,
        tool: Tool,
        deferred: bool,
    ) -> Result<(), ApiError> {
        let name = tool.name.clone();
        let deferred = self.shelf.found.place().waits(deferred);
        self.shelf.define(tool, deferred);
        match deferred {
            true => Ok(()),
            false => self.load(param, &name),
        }
    }

    fn load(&mut self, param: &str, name: &str) -> Result<(), ApiError> {
        let tool = self.shelf.load(param, name)?;
        if !self.gone.is_empty() {
            self.flush();
        }
        self.loaded.get_or_insert_default().push(tool);
        Ok(())
    }

    fn remove(&mut self, param: &str, name: &str) -> Result<(), ApiError> {
        self.shelf.named(param, name)?.loaded = None;
        if self.loaded.is_some() {
            self.flush();
        }
        self.gone.push(name.into());
        Ok(())
    }

    /// The message with this text. Its role is the caller's.
    pub(super) fn finish(mut self) -> Message {
        self.flush();
        let change = self.shows && !self.result;
        if change {
            self.shelf.found.change(self.at);
        }
        Message {
            shows_tools: change && self.shelf.found.system_turns(),
            content: self.out,
            ..Default::default()
        }
    }
}

fn anthropic_tool(t: &ToolDef) -> Tool {
    Tool {
        name: t.name.clone(),
        description: t.description.clone(),
        parameters: t.input_schema.clone(),
        strict: false,
    }
}

/// The tools of a `/v1/messages` request, before its messages.
pub(super) fn anthropic_shelf(req: &MessagesRequest, place: ToolPlace) -> Result<Shelf, ApiError> {
    for (i, t) in req.tools.iter().enumerate() {
        if (t.kind.as_deref()).is_some_and(|k| k.starts_with("tool_search_tool_")) {
            return Err(ApiError::invalid_param(
                &format!("tools[{i}].type"),
                "tool search on the server is not supported; search in the client and return \
                 `tool_reference` blocks",
            ));
        }
    }
    let deferred = |t: &ToolDef| t.defer_loading == Some(true);
    if !req.tools.is_empty()
        && req.tools.iter().all(|t| place.waits(deferred(t)))
        && !defines_tools(req)
    {
        return Err(ApiError::invalid_param(
            "tools",
            "At least one tool must have defer_loading=false. All tools cannot be deferred.",
        ));
    }
    let tools = req.tools.iter().map(|t| (anthropic_tool(t), deferred(t)));
    Ok(Shelf::new(place, tools))
}

/// Whether a message brings a tool with its definition that doesn't wait for a search.
fn defines_tools(req: &MessagesRequest) -> bool {
    let blocks = req.messages.iter().flat_map(|m| match &m.content {
        InputContent::Blocks(b) => b.as_slice(),
        InputContent::Text(_) => &[],
    });
    blocks.into_iter().any(|b| {
        matches!(b, InputBlock::ToolAddition { tool } if tool["type"] == "tool_definition"
            && tool["definition"]["defer_loading"] != true)
    })
}

/// The text of a `tool_result`'s blocks: its text blocks and, for each run of references, what
/// stands for the tools they name ([`Found::text`]). The result will be message `at`.
pub(super) fn result_text(
    param: &str,
    blocks: &[InputBlock],
    shelf: &mut Shelf,
    at: usize,
) -> Result<String, ApiError> {
    let mut parts = Parts::result(shelf, "\n", at);
    for b in blocks {
        match b {
            InputBlock::ToolReference { tool_name } => parts.reference(param, tool_name)?,
            InputBlock::Text { text } => parts.text(text),
            _ => {}
        }
    }
    Ok(parts.finish().content)
}

/// The message for a system message's blocks: text, `tool_addition` and `tool_removal`. It will be
/// message `at`.
pub(super) fn system_message(
    param: &str,
    blocks: &[InputBlock],
    shelf: &mut Shelf,
    at: usize,
) -> Result<Message, ApiError> {
    // Texts joined exactly like the top-level `system` field's.
    let mut parts = Parts::system(shelf, "\n", at);
    for (j, b) in blocks.iter().enumerate() {
        let at = || format!("{param}[{j}].tool");
        match b {
            InputBlock::Text { text } => parts.text(text),
            InputBlock::ToolAddition { tool } if tool["type"] == "tool_definition" => {
                let at = format!("{}.definition", at());
                let t: ToolDef = serde_json::from_value(tool["definition"].clone())
                    .map_err(|e| ApiError::invalid_param(&at, e.to_string()))?;
                if t.kind.as_deref().is_some_and(|k| k != "custom") {
                    return Err(ApiError::invalid_param(
                        &format!("{at}.type"),
                        "a message can only define tools of type `custom`",
                    ));
                }
                parts.define(&at, anthropic_tool(&t), t.defer_loading == Some(true))?;
            }
            InputBlock::ToolAddition { tool } => {
                parts.reference(&at(), referenced(&at(), tool)?)?
            }
            InputBlock::ToolRemoval { tool } => parts.remove(&at(), referenced(&at(), tool)?)?,
            _ => {
                return Err(ApiError::invalid_param(
                    param,
                    "system messages may only contain text, tool_addition and tool_removal",
                ));
            }
        }
    }
    Ok(parts.finish())
}

/// The name in a `{"type": "tool_reference", "name": ...}`.
fn referenced<'a>(param: &str, tool: &'a Value) -> Result<&'a str, ApiError> {
    (tool["name"].as_str())
        .filter(|_| tool["type"] == "tool_reference")
        .ok_or_else(|| {
            let message = "expected a `tool_reference` with a `name`, or, to add a tool, a \
                           `tool_definition`";
            ApiError::invalid_param(param, message)
        })
}

fn openai_tool(t: &openai::ToolDef) -> (Tool, bool) {
    let tool = Tool {
        name: t.function.name.clone(),
        description: t.function.description.clone(),
        parameters: t.function.parameters.clone(),
        strict: t.function.strict == Some(true),
    };
    let deferred = [t.defer_loading, t.function.defer_loading].contains(&Some(true));
    (tool, deferred)
}

/// The tools of a chat completions request, before its messages.
pub(super) fn chat_shelf(tools: &[openai::ToolDef], place: ToolPlace) -> Shelf {
    Shelf::new(place, tools.iter().map(openai_tool))
}

/// The `tools` of a system message.
pub(super) fn message_tools(param: &str, tools: &Value) -> Result<Vec<(Tool, bool)>, ApiError> {
    let param = format!("{param}.tools");
    let list = (tools.as_array())
        .ok_or_else(|| ApiError::invalid_param(&param, "`tools` must be a list"))?;
    (list.iter().enumerate())
        .map(|(j, t)| {
            let t = serde_json::from_value(t.clone())
                .map_err(|e| ApiError::invalid_param(&format!("{param}[{j}]"), e.to_string()))?;
            Ok(openai_tool(&t))
        })
        .collect()
}

#[cfg(test)]
mod tests;
