//! Tool search on `/v1/messages`, run by the client (#1505): tools with `defer_loading` stay out
//! of the prompt until a `tool_result` names them in a `tool_reference` block. As on
//! `/v1/responses` ([`super::agent_items`]), a loaded tool is shown where that result is.

use serde_json::{Map, Value};

use super::ApiError;
use super::agent_items::{Found, ToolPlace, set_loaded};
use crate::api::anthropic::{
    InputBlock, InputContent, MessagesRequest, ToolDef, ToolResultContent,
};
use crate::engine::Tool;

fn tool(t: &ToolDef) -> Tool {
    Tool {
        name: t.name.clone(),
        description: t.description.clone(),
        parameters: t.input_schema.clone(),
        strict: false,
    }
}

/// The text of a `tool_result`'s blocks, which is message `at`: its text blocks and, for each run
/// of references, what stands for the tools they name ([`Found::text`]). Without
/// `--deferred-tools` references add nothing, as before tool search.
pub(super) fn result_text(
    param: &str,
    blocks: &[InputBlock],
    tools: &[ToolDef],
    found: &mut Found,
    at: usize,
) -> Result<String, ApiError> {
    let mut parts: Vec<String> = Vec::new();
    let mut run: Option<Vec<Tool>> = None;
    for b in blocks {
        match b {
            InputBlock::ToolReference { .. } if !found.chosen() => {}
            InputBlock::ToolReference { tool_name } => {
                let run = run.get_or_insert_default();
                match tools.iter().find(|t| t.name == *tool_name) {
                    Some(named) => run.push(tool(named)),
                    // Nothing waits for the reference: a tool that has gone since is no mistake.
                    None if found.upfront() => {}
                    None => {
                        return Err(ApiError::invalid_param(
                            param,
                            format!("Tool reference '{tool_name}' not found in available tools"),
                        ));
                    }
                }
            }
            InputBlock::Text { text } => {
                parts.extend(run.take().map(|tools| found.text(at, tools, true)));
                parts.push(text.clone());
            }
            _ => {}
        }
    }
    parts.extend(run.take().map(|tools| found.text(at, tools, true)));
    Ok(parts.join("\n"))
}

/// The tools the model can call: those that aren't deferred (none is with
/// [`ToolPlace::upfront`]), then the deferred ones a result
/// has named, in the order of their first mention ([`set_loaded`] says which the prompt lists).
pub(super) fn tools(
    req: &MessagesRequest,
    place: ToolPlace,
    kwargs: &mut Map<String, Value>,
) -> Result<Vec<Tool>, ApiError> {
    for (i, t) in req.tools.iter().enumerate() {
        if (t.kind.as_deref()).is_some_and(|k| k.starts_with("tool_search_tool_")) {
            return Err(ApiError::invalid_param(
                &format!("tools[{i}].type"),
                "tool search on the server is not supported; search in the client and return \
                 `tool_reference` blocks",
            ));
        }
    }
    let (deferred, shown): (Vec<&ToolDef>, Vec<&ToolDef>) =
        (req.tools.iter()).partition(|t| t.defer_loading == Some(true) && !place.upfront());
    if shown.is_empty() && !deferred.is_empty() {
        return Err(ApiError::invalid_param(
            "tools",
            "At least one tool must have defer_loading=false. All tools cannot be deferred.",
        ));
    }
    let mut tools: Vec<Tool> = shown.into_iter().map(tool).collect();
    let first = tools.len();
    for name in referenced(req) {
        if let Some(t) = deferred.iter().find(|t| t.name == name)
            && !tools[first..].iter().any(|t| t.name == name)
        {
            tools.push(tool(t));
        }
    }
    set_loaded(kwargs, place, &tools[first..]);
    Ok(tools)
}

/// The names in the conversation's `tool_reference` blocks, in order.
fn referenced(req: &MessagesRequest) -> impl Iterator<Item = &str> {
    let blocks = req.messages.iter().flat_map(|m| match &m.content {
        InputContent::Blocks(b) => b.as_slice(),
        InputContent::Text(_) => &[],
    });
    let results = blocks.flat_map(|b| match b {
        InputBlock::ToolResult {
            content: Some(ToolResultContent::Blocks(b)),
            ..
        } => b.as_slice(),
        _ => &[],
    });
    results.filter_map(|b| match b {
        InputBlock::ToolReference { tool_name } => Some(tool_name.as_str()),
        _ => None,
    })
}
