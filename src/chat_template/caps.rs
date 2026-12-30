//! What a chat template can do, found by rendering probe conversations (#1421): llama.cpp's
//! `chat_template_caps` (its `common/jinja/caps.cpp`, MIT, whose probes these follow), and
//! the reasoning-effort facts `/v1/models` and the request path need. Probed once per template
//! at load, for any template: nothing here knows a model.
//!
//! llama.cpp's Jinja runtime records which values a render reads; minijinja does not, so the
//! flags here compare renders instead: a probe value counts as used when it shows in the output
//! or changes it, and a variable (`reasoning_effort` or `reasoning_strength`, which llama.cpp
//! binds to the same value, and `enable_thinking`) is read when setting it changes the render
//! or makes it raise. The effort levels follow llama.cpp exactly: one user turn with `enable_thinking` on is rendered
//! for each candidate; a candidate that raises is rejected (never `none`, which also turns
//! thinking off), one that renders like an unknown value is not honoured, one that renders like
//! an earlier level is its alias (the higher name is kept), and the rest are the levels, lowest
//! first. Rejected values are listed only when a level was found.

use serde::Serialize;
use serde_json::{Map, Value, json};

use super::ChatTemplate;

/// llama.cpp's effort candidates, lowest first.
pub const EFFORT_CANDIDATES: [&str; 7] =
    ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// An effort no template knows: what a template does with a value it does not honour.
const UNKNOWN: &str = "REASONING_EFFORT_UNKNOWN";

/// llama.cpp's `chat_template_caps`, keys in its (sorted) order, and Legion's effort probe.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Caps {
    /// The efforts the template renders distinctly, lowest first.
    pub reasoning_effort_levels: Vec<String>,
    /// The efforts it raises on (answered with a 400).
    pub reasoning_effort_rejected: Vec<String>,
    pub supports_object_arguments: bool,
    pub supports_parallel_tool_calls: bool,
    pub supports_preserve_reasoning: bool,
    pub supports_reasoning_effort: bool,
    pub supports_string_content: bool,
    pub supports_system_role: bool,
    pub supports_tool_calls: bool,
    pub supports_tools: bool,
    pub supports_typed_content: bool,
    /// A system message right after a tool's result shows there (#1505).
    #[serde(skip)]
    pub system_after_result: bool,
    /// What each effort does, for `/v1/models` and the request path.
    #[serde(skip)]
    pub effort: Effort,
}

/// The reasoning-effort probe beyond llama.cpp's keys.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Effort {
    /// Each of [`EFFORT_CANDIDATES`] (with `supports_reasoning_effort`).
    pub outcomes: Vec<(&'static str, Outcome)>,
    /// The level that renders like no effort with thinking on.
    pub default: Option<String>,
    /// The value a request for no reasoning (`none`) sends with `enable_thinking` off: the
    /// template's own `off` or `none` when it honours one, else its lowest level.
    pub none_value: Option<String>,
    /// A request can turn thinking off: `none_value` is the template's `off` / `none`, or
    /// `enable_thinking: false` changes the render.
    pub turns_off: bool,
    /// `enable_thinking: false` alone changes the render: the template's off needs no effort.
    pub switches: bool,
    /// The template reads `reasoning_effort` / `reasoning_strength` / `enable_thinking`.
    pub reads_effort: bool,
    pub reads_strength: bool,
    pub reads_enable_thinking: bool,
    /// No `enable_thinking` renders like `true` (`Some(true)`) or like `false`.
    pub thinking_by_default: Option<bool>,
}

/// What one effort candidate does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// A level of its own.
    Level,
    /// Renders like this (higher) level.
    Alias(String),
    /// Renders like a value the template does not know.
    Ignored,
    /// The template raises on it.
    Rejected,
}

impl Effort {
    /// `effort`'s outcome, `None` for a value that is not a candidate.
    pub fn outcome(&self, effort: &str) -> Option<&Outcome> {
        self.outcomes
            .iter()
            .find(|(c, _)| *c == effort)
            .map(|(_, o)| o)
    }
}

type Kwargs = Map<String, Value>;

/// llama.cpp's `caps_try_execute`: the render, or `None` if the template raises; a failed
/// render is tried once more with an empty `reasoning_content` on the assistant turns that lack
/// one (some templates require it).
fn try_render(
    t: &ChatTemplate,
    messages: &Value,
    tools: &Value,
    kwargs: &Kwargs,
) -> Option<String> {
    if let Ok(s) = t.render_json(messages, tools, kwargs) {
        return Some(s);
    }
    let mut messages = messages.clone();
    let mut added = false;
    for m in messages.as_array_mut().into_iter().flatten() {
        if let Some(o) = m.as_object_mut()
            && o.get("role").and_then(Value::as_str) == Some("assistant")
            && !o.contains_key("reasoning_content")
        {
            o.insert("reasoning_content".into(), "".into());
            added = true;
        }
    }
    if !added {
        return None;
    }
    t.render_json(&messages, tools, kwargs).ok()
}

fn user(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

fn kwargs(pairs: &[(&str, Value)]) -> Kwargs {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.clone()))
        .collect()
}

/// llama.cpp's tool probe conversation: a call (two with `parallel`) of `tool1` with
/// `arguments`, its result and a follow-up; `calls: false` leaves the calls out.
fn tool_conversation(arguments: &Value, calls: bool, parallel: bool) -> Value {
    let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "tool1", "arguments": arguments}});
    let mut assistant = json!({"role": "assistant", "content": ""});
    if calls {
        let mut list = vec![call("call00001")];
        if parallel {
            list.push(call("call00002"));
        }
        assistant["tool_calls"] = Value::Array(list);
    }
    json!([
        user("User message"),
        assistant,
        {"role": "tool", "content": "Tool response", "tool_call_id": "call00001"},
        {"role": "assistant", "content": "The tool response was 'tool response'"},
        user("User message"),
    ])
}

fn tool_list() -> Value {
    json!([{
        "name": "tool",
        "type": "function",
        "function": {
            "name": "tool1",
            "description": "Tool description",
            "parameters": {
                "type": "object",
                "properties": {"arg": {"type": "string", "description": "Arg description"}},
                "required": ["arg"],
            },
        },
    }])
}

/// The capabilities of `t`.
pub fn probe(t: &ChatTemplate) -> Caps {
    let no_tools = json!([]);
    let none = Kwargs::new();
    let mut caps = Caps::default();

    // Content: a string, then a list of typed parts. Typed content counts when its text shows
    // and the list itself is not printed.
    const MARK: &str = "STRING_MARKER";
    caps.supports_string_content =
        try_render(t, &json!([user(MARK)]), &no_tools, &none).is_some_and(|s| s.contains(MARK));
    let typed = json!([{"role": "user", "content": [{"type": "text", "text": MARK}]}]);
    caps.supports_typed_content = try_render(t, &typed, &no_tools, &none)
        .is_some_and(|s| s.contains(MARK) && !s.contains("\"text\"") && !s.contains("'text'"));

    // A system message's content shows.
    let system = json!([{"role": "system", "content": "System message"}, user("User message")]);
    caps.supports_system_role =
        try_render(t, &system, &no_tools, &none).is_some_and(|s| s.contains("System message"));

    // Tools: the call with object arguments first; they count when their value shows (as
    // llama.cpp, `tojson` of them too). Without that, string arguments.
    let tools = tool_list();
    let object = json!({"arg": "value"});
    let with_object = try_render(t, &tool_conversation(&object, true, false), &tools, &none);
    caps.supports_object_arguments = with_object.as_deref().is_some_and(|s| s.contains("value"));
    let arguments = if caps.supports_object_arguments {
        object
    } else {
        Value::from(r#"{"arg": "value"}"#)
    };
    let calls = if caps.supports_object_arguments {
        with_object
    } else {
        try_render(
            t,
            &tool_conversation(&arguments, true, false),
            &tools,
            &none,
        )
    };
    if let Some(calls) = &calls {
        // A part counts as read when leaving it out changes the render (or fails it).
        let differs = |messages: &Value, tools: &Value| {
            try_render(t, messages, tools, &none).as_ref() != Some(calls)
        };
        caps.supports_tools = differs(&tool_conversation(&arguments, true, false), &no_tools);
        caps.supports_tool_calls = differs(&tool_conversation(&arguments, false, false), &tools);
        caps.supports_parallel_tool_calls =
            try_render(t, &tool_conversation(&arguments, true, true), &tools, &none)
                .is_some_and(|s| &s != calls);
    }

    // A system message after a tool's result, as the last one: some templates raise on it, and
    // some leave it out.
    let mut later = tool_conversation(&arguments, true, false);
    if let Some(list) = later.as_array_mut() {
        list.truncate(3);
        list.push(json!({"role": "system", "content": "System message"}));
    }
    caps.system_after_result = try_render(t, &later, &tools, &none).is_some_and(|s| {
        let result = s.find("Tool response");
        result.is_some_and(|at| s[at..].contains("System message"))
    });

    // Reasoning of an earlier turn shows when the client asks to keep it.
    const PLACEHOLDER: &str = "<REASONING_CONTENT_PLACEHOLDER>";
    let history = json!([
        user("User message"),
        {"role": "assistant", "content": "Assistant message", "reasoning_content": PLACEHOLDER},
        user("User message"),
        {"role": "assistant", "content": "Assistant message", "reasoning_content": "Reasoning content"},
        user("User message"),
    ]);
    let keep = kwargs(&[
        ("enable_thinking", true.into()),
        ("preserve_thinking", true.into()),
        ("clear_thinking", false.into()),
        ("truncate_history_thinking", false.into()),
        ("drop_thinking", false.into()),
    ]);
    caps.supports_preserve_reasoning =
        try_render(t, &history, &no_tools, &keep).is_some_and(|s| s.contains(PLACEHOLDER));

    probe_effort(t, &mut caps);
    caps
}

/// The reasoning-effort part of [`probe`].
fn probe_effort(t: &ChatTemplate, caps: &mut Caps) {
    let turn = json!([user("User message")]);
    let no_tools = json!([]);
    let with = |pairs: &[(&str, Value)]| try_render(t, &turn, &no_tools, &kwargs(pairs));
    let render = |thinking: Option<bool>, effort: Option<&str>| {
        let mut pairs = Vec::new();
        if let Some(on) = thinking {
            pairs.push(("enable_thinking", Value::from(on)));
        }
        if let Some(v) = effort {
            pairs.push(("reasoning_effort", v.into()));
            pairs.push(("reasoning_strength", v.into()));
        }
        with(&pairs)
    };
    // A variable is read when setting it changes the render (or fails it), with thinking
    // left unset or on.
    let unset = render(None, None);
    let thinking_on = render(Some(true), None);
    let reads = |var: &str| {
        EFFORT_CANDIDATES.into_iter().chain([UNKNOWN]).any(|v| {
            with(&[(var, v.into())]) != unset
                || with(&[("enable_thinking", true.into()), (var, v.into())]) != thinking_on
        })
    };
    let e = &mut caps.effort;
    e.reads_effort = reads("reasoning_effort");
    e.reads_strength = reads("reasoning_strength");
    caps.supports_reasoning_effort = e.reads_effort || e.reads_strength;

    // Thinking on and off without an effort.
    let (on, off) = (thinking_on, render(Some(false), None));
    e.reads_enable_thinking = on != unset || off != unset;
    let switches = on.is_some() && off.is_some() && on != off;
    e.thinking_by_default = if !switches {
        None
    } else if unset == on {
        Some(true)
    } else if unset == off {
        Some(false)
    } else {
        None
    };
    e.turns_off = switches;
    e.switches = switches;
    if !caps.supports_reasoning_effort {
        return;
    }

    // llama.cpp's level probe.
    let unknown = render(Some(true), Some(UNKNOWN));
    let mut renders: Vec<String> = Vec::new();
    let mut slots: Vec<(&'static str, Result<usize, Outcome>)> = Vec::new();
    for c in EFFORT_CANDIDATES {
        let slot = match render(Some(true), Some(c)) {
            None => {
                if c != "none" {
                    caps.reasoning_effort_rejected.push(c.into());
                }
                Err(Outcome::Rejected)
            }
            Some(r) if Some(&r) == unknown.as_ref() => Err(Outcome::Ignored),
            Some(r) => match renders.iter().position(|x| *x == r) {
                Some(i) => {
                    caps.reasoning_effort_levels[i] = c.into();
                    Ok(i)
                }
                None => {
                    renders.push(r);
                    caps.reasoning_effort_levels.push(c.into());
                    Ok(renders.len() - 1)
                }
            },
        };
        slots.push((c, slot));
    }
    if caps.reasoning_effort_levels.is_empty() {
        caps.reasoning_effort_rejected.clear();
    }
    let levels = &caps.reasoning_effort_levels;
    e.outcomes = slots
        .into_iter()
        .map(|(c, slot)| {
            let outcome = match slot {
                Ok(i) if levels[i] == c => Outcome::Level,
                Ok(i) => Outcome::Alias(levels[i].clone()),
                Err(o) => o,
            };
            (c, outcome)
        })
        .collect();
    // The level a request without an effort runs at: the one that renders like no variables.
    e.default = unset
        .as_ref()
        .and_then(|r| renders.iter().position(|x| x == r))
        .map(|i| levels[i].clone());

    // No reasoning: the template's own `off` or `none` when it honours one with thinking off,
    // else its lowest level (thinking off as far as `enable_thinking` goes).
    let unknown_off = render(Some(false), Some(UNKNOWN));
    let honoured =
        |v: &str| render(Some(false), Some(v)).is_some_and(|r| Some(&r) != unknown_off.as_ref());
    if let Some(v) = ["off", "none"].into_iter().find(|v| honoured(v)) {
        e.none_value = Some(v.into());
        e.turns_off = true;
    } else {
        e.none_value = levels
            .first()
            .filter(|l| render(Some(false), Some(l)).is_some())
            .cloned();
    }
}

#[cfg(test)]
mod tests;
