//! `tool_choice` of the three chat endpoints -> [`ToolChoice`].

use serde_json::Value;

use super::ApiError;
use super::agent_items::{CallNames, CallTarget, flat_name, real_namespace};
use crate::engine::{TOOL_CHOICE_KWARG, Tool, ToolChoice};

/// Puts the request's `tool_choice` into the engine's `kwargs`; only the field sets it, never a
/// template variable of that name. Each endpoint's spelling is read everywhere: `"required"` or
/// `{"type": "any"}`; `{"type": "function", "function": {"name": N}}`, `{"type": "function",
/// "name": N}` or `{"type": "tool", "name": N}`. `parallel` is `parallel_tool_calls`, which
/// counts only when a call is required (Anthropic's `disable_parallel_tool_use` is in the
/// choice). `format` is the request's response format, whose JSON reply cannot be a call.
pub(super) fn set(
    kwargs: &mut serde_json::Map<String, Value>,
    choice: Option<&Value>,
    tools: &[Tool],
    parallel: Option<bool>,
    format: Option<&Value>,
) -> Result<(), ApiError> {
    kwargs.remove(TOOL_CHOICE_KWARG);
    let Some(choice) = parse(choice, tools, parallel)? else {
        return Ok(());
    };
    let text = |f: &Value| f.get("type").and_then(Value::as_str) == Some("text");
    if choice.forces() && format.is_some_and(|f| !text(f)) {
        return Err(bad(
            "a required tool call and a JSON response format can't be combined",
        ));
    }
    let choice = serde_json::to_value(choice).expect("a tool choice serializes");
    kwargs.insert(TOOL_CHOICE_KWARG.into(), choice);
    Ok(())
}

fn bad(message: impl Into<String>) -> ApiError {
    ApiError::invalid_param("tool_choice", message)
}

fn unknown(name: &str) -> ApiError {
    bad(format!(
        "tool_choice names the tool `{name}`, which is not in `tools`"
    ))
}

/// Refuses a choice that names a `namespace` and a `name` no tool was declared with, though
/// together they spell another tool's flat name (`a` and `b__c` for `c` of `a__b`).
pub(super) fn check_member(choice: &Value, names: &CallNames) -> Result<(), ApiError> {
    if !matches!(kind(choice), Some("function" | "tool")) {
        return Ok(());
    }
    let field = |key: &str| choice.get(key).and_then(Value::as_str);
    let (Some(ns), Some(name)) = (real_namespace(field("namespace")), field("name")) else {
        return Ok(());
    };
    let flat = flat_name(Some(ns), name);
    let declared = CallTarget::Function {
        namespace: Some(ns.into()),
        name: name.into(),
    };
    if names.target(flat.clone()) == declared {
        Ok(())
    } else {
        Err(unknown(&flat))
    }
}

/// `None`: `auto`.
fn parse(
    choice: Option<&Value>,
    tools: &[Tool],
    parallel: Option<bool>,
) -> Result<Option<ToolChoice>, ApiError> {
    let Some(v) = choice.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let one = parallel == Some(false)
        || v.get("disable_parallel_tool_use").and_then(Value::as_bool) == Some(true);
    match kind(v) {
        Some("auto") => Ok(None),
        Some("none") => Ok(Some(ToolChoice::None)),
        // The whole list or a part of it, the model's choice either way: as `auto`.
        Some("allowed_tools") if mode(v) != Some("required") => Ok(None),
        Some("required" | "any") if tools.is_empty() => Err(bad(
            "tool_choice requires a tool call, but the request has no tools",
        )),
        Some("required" | "any") => Ok(Some(ToolChoice::Required { one })),
        Some("function" | "tool") => {
            let name = (v.pointer("/function/name"))
                .or_else(|| v.get("name"))
                .and_then(Value::as_str)
                .ok_or_else(|| bad("tool_choice needs the tool's `name`"))?;
            // Codex names a namespace's member as its calls do: `namespace` beside `name`.
            let ns = v.get("namespace").and_then(Value::as_str);
            let name = flat_name(ns, name);
            if !tools.iter().any(|t| t.name == name) {
                return Err(unknown(&name));
            }
            Ok(Some(ToolChoice::Named(name)))
        }
        _ => Err(bad(
            "unsupported tool_choice; expected auto, none, required (any) or a tool's name",
        )),
    }
}

/// Whether the `tool_choice` `v` of a request that was accepted requires a call.
pub(crate) fn requires_call(v: &Value) -> bool {
    matches!(kind(v), Some("required" | "any" | "function" | "tool"))
}

/// What a choice asks for, in either spelling: the string or the object's `type`.
pub(super) fn kind(v: &Value) -> Option<&str> {
    v.as_str().or_else(|| v.get("type")?.as_str())
}

/// An `allowed_tools` choice's mode (chat completions nest it).
fn mode(v: &Value) -> Option<&str> {
    (v.pointer("/allowed_tools/mode").or_else(|| v.get("mode")))?.as_str()
}
