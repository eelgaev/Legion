//! A chat template's own text for tools that came in after its tool list (#1519).

use std::cell::OnceCell;

use serde_json::{Map, Value, json};

use super::agent_items::{TOOL_SEARCH, merge};
use crate::chat_template::ChatTemplate;
use crate::engine::Tool;

/// Stands for a result's text when a template is asked what it writes around one.
const PROBE: &str = "legion-result-text";

/// A chat template that knows `tool_reference` parts, compiled and checked when the first block
/// needs it.
pub(super) struct Native {
    source: String,
    compiled: OnceCell<Option<ChatTemplate>>,
}

impl Native {
    /// For the model with this chat template, if it has a text of its own.
    pub(super) fn of(chat_template: Option<&str>) -> Option<Self> {
        let source = chat_template.filter(|t| t.contains("tool_reference"))?;
        Some(Self {
            source: source.into(),
            compiled: OnceCell::new(),
        })
    }

    /// The text the template puts in a tool's result for references to `tools`. `None` if it
    /// doesn't write whole definitions ([`writes_definitions`]), fails or leaves a tool out.
    pub(super) fn write(&self, tools: &[Tool]) -> Option<String> {
        let compile = || {
            let template = ChatTemplate::new(&self.source, "", "").ok()?;
            writes_definitions(&template).then_some(template)
        };
        let template = self.compiled.get_or_init(compile).as_ref()?;
        // One reference and one definition for each name: the last one, as everywhere.
        let mut once: Vec<Tool> = Vec::with_capacity(tools.len());
        merge(&mut once, tools.iter().cloned());
        let block = block(template, &once)?;
        (once.iter().all(|t| block.contains(&t.name))).then_some(block)
    }
}

/// Whether `template` writes the definition of each tool that references name. Asked with two
/// tools whose names and parameters are found nowhere else: a real tool's name can be part of
/// another's, or stand there without the parameters.
fn writes_definitions(template: &ChatTemplate) -> bool {
    let name = |i: usize| format!("legion_name_{i}");
    let field = |i: usize| format!("legion_field_{i}");
    let tools = [0, 1].map(|i| Tool {
        name: name(i),
        description: (i == 0).then(|| "A tool.".into()),
        parameters: json!({"type": "object", "properties": {field(i): {"type": "string"}}}),
        strict: false,
    });
    block(template, &tools)
        .is_some_and(|b| (0..tools.len()).all(|i| b.contains(&name(i)) && b.contains(&field(i))))
}

/// What `template` writes for references to `tools`: a small chat is rendered with the references
/// and once more with [`PROBE`] in their place, and what both have around it is cut off. The
/// result stays a string that way, so a result can mix text and references, also for templates
/// that drop one of them. `None` if the template doesn't render that.
fn block(template: &ChatTemplate, tools: &[Tool]) -> Option<String> {
    let mut hf_tools = vec![json!({"type": "function", "function": {
        "name": TOOL_SEARCH, "description": "Finds tools.",
        "parameters": {"type": "object", "properties": {}}}})];
    hf_tools.extend(tools.iter().map(|t| {
        let mut f = json!({"name": t.name});
        if let Some(description) = &t.description {
            f["description"] = description.as_str().into();
        }
        f["parameters"] = t.parameters.clone();
        f["defer_loading"] = true.into();
        json!({"type": "function", "function": f, "defer_loading": true})
    }));
    let hf_tools = Value::from(hf_tools);
    let render = |content: Value| {
        let call = json!({"id": "call_0", "type": "function",
                          "function": {"name": TOOL_SEARCH, "arguments": {}}});
        let messages = json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_0", "content": content},
        ]);
        template.render_json(&messages, &hf_tools, &Map::new()).ok()
    };
    let probe = render(PROBE.into())?;
    let (before, after) = probe.split_once(PROBE)?;
    let references = (tools.iter())
        .map(|t| json!({"type": "tool_reference", "name": t.name, "tool_name": t.name}));
    let text = render(references.collect())?;
    let block = text.strip_prefix(before)?.strip_suffix(after)?;
    Some(block.to_string())
}
