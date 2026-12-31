//! `tool_choice` on the three chat endpoints: what reaches the engine, and what is refused.

use std::sync::Arc;

use serde_json::{Value, json};

use super::*;
use crate::engine::TOOL_CHOICE_KWARG;
use crate::engine::mock::{MockConfig, MockEngine};

const ENDPOINTS: [&str; 3] = ["chat", "responses", "messages"];

fn with(mut body: Value, extra: &Value) -> Value {
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

/// The engine's tool choice for a request with the tools `a` and `b` (none with `bare`) and
/// the fields `extra`, or the error's parameter.
fn choice(endpoint: &str, bare: bool, extra: Value) -> Result<Option<Value>, Option<String>> {
    let state = AppState::new(Arc::new(MockEngine::new(MockConfig::default())));
    let tools = |f: fn(&str) -> Value| match bare {
        true => json!([]),
        false => json!([f("a"), f("b")]),
    };
    let messages = json!([{"role": "user", "content": "hi"}]);
    let req = match endpoint {
        "chat" => {
            let tools = tools(|n| json!({"type": "function", "function": {"name": n}}));
            let body = json!({"model": "mock", "messages": messages, "tools": tools});
            chat_request(&state, &serde_json::from_value(with(body, &extra)).unwrap())
        }
        "responses" => {
            let tools = tools(|n| json!({"type": "function", "name": n}));
            let body = json!({"model": "mock", "input": "hi", "tools": tools});
            responses_request(&state, &serde_json::from_value(with(body, &extra)).unwrap())
        }
        _ => {
            let tools = tools(|n| json!({"name": n, "input_schema": {"type": "object"}}));
            let body =
                json!({"model": "mock", "max_tokens": 9, "messages": messages, "tools": tools});
            messages_request(&state, &serde_json::from_value(with(body, &extra)).unwrap())
        }
    };
    req.map(|r| r.template_kwargs.get(TOOL_CHOICE_KWARG).cloned())
        .map_err(|e| e.param)
}

/// Each endpoint's own way to require a call, and one call only.
#[tokio::test]
async fn a_required_call_reaches_the_engine() {
    let several = Ok(Some(json!({"required": {"one": false}})));
    let one = Ok(Some(json!({"required": {"one": true}})));
    for endpoint in ["chat", "responses"] {
        let ask = |extra| choice(endpoint, false, extra);
        assert_eq!(ask(json!({"tool_choice": "required"})), several);
        assert_eq!(
            ask(json!({"tool_choice": "required", "parallel_tool_calls": true})),
            several
        );
        assert_eq!(
            ask(json!({"tool_choice": "required", "parallel_tool_calls": false})),
            one
        );
    }
    let ask = |extra| choice("messages", false, extra);
    assert_eq!(ask(json!({"tool_choice": {"type": "any"}})), several);
    assert_eq!(
        ask(json!({"tool_choice": {"type": "any", "disable_parallel_tool_use": true}})),
        one
    );
}

#[tokio::test]
async fn a_named_tool_reaches_the_engine() {
    for (endpoint, named) in [
        (
            "chat",
            json!({"type": "function", "function": {"name": "b"}}),
        ),
        ("responses", json!({"type": "function", "name": "b"})),
        ("messages", json!({"type": "tool", "name": "b"})),
    ] {
        assert_eq!(
            choice(endpoint, false, json!({"tool_choice": named})),
            Ok(Some(json!({"named": "b"}))),
            "{endpoint}"
        );
    }
}

#[tokio::test]
async fn a_choice_that_cannot_be_met_is_refused() {
    let refused = Err(Some("tool_choice".to_string()));
    for endpoint in ENDPOINTS {
        for (bare, tool_choice) in [
            (true, json!("required")),
            (true, json!({"type": "any"})),
            (true, json!({"type": "function", "name": "a"})),
            (false, json!({"type": "function", "name": "c"})),
            (false, json!({"type": "tool", "name": "c"})),
            (false, json!({"type": "function"})),
            (false, json!("always")),
            (false, json!({"type": "web_search"})),
            (
                false,
                json!({"type": "allowed_tools", "mode": "required", "tools": []}),
            ),
        ] {
            assert_eq!(
                choice(endpoint, bare, json!({"tool_choice": tool_choice})),
                refused,
                "{endpoint} {tool_choice}"
            );
        }
    }
    let format = json!({"type": "json_object"});
    for (endpoint, extra) in [
        ("chat", json!({"response_format": format})),
        ("responses", json!({"text": {"format": format}})),
    ] {
        let forced = with(json!({"tool_choice": "required"}), &extra);
        assert_eq!(choice(endpoint, false, forced), refused, "{endpoint}");
        let auto = with(json!({"tool_choice": "auto"}), &extra);
        assert_eq!(choice(endpoint, false, auto), Ok(None), "{endpoint}");
    }
}

/// `auto` is a request without the field, `none` is what it was.
#[tokio::test]
async fn auto_and_none_stay_as_they_were() {
    for endpoint in ENDPOINTS {
        for extra in [
            json!({}),
            json!({"tool_choice": null}),
            json!({"tool_choice": "auto"}),
            json!({"tool_choice": {"type": "auto"}}),
            json!({"tool_choice": "auto", "parallel_tool_calls": false}),
        ] {
            assert_eq!(
                choice(endpoint, false, extra.clone()),
                Ok(None),
                "{endpoint} {extra}"
            );
        }
    }
    let none = Ok(Some(json!("none")));
    assert_eq!(choice("chat", false, json!({"tool_choice": "none"})), none);
    assert_eq!(
        choice("messages", false, json!({"tool_choice": {"type": "none"}})),
        none
    );
    // `/v1/responses` never read it, in either spelling.
    for none in [json!("none"), json!({"type": "none"})] {
        assert_eq!(
            choice("responses", false, json!({"tool_choice": none})),
            Ok(None)
        );
    }
}

/// A namespace's member goes by `namespace` and `name`, as in its calls, or by its flat name.
#[tokio::test]
async fn a_namespaced_tool_is_named_either_way() {
    let state = AppState::new(Arc::new(MockEngine::new(MockConfig::default())));
    let ask = |tool_choice: Value| {
        let member = json!({"type": "function", "name": "create"});
        let body = json!({
            "model": "mock",
            "input": "hi",
            "tools": [{"type": "namespace", "name": "cal", "tools": [member]}],
            "tool_choice": tool_choice,
        });
        responses_request(&state, &serde_json::from_value(body).unwrap())
            .map(|r| r.template_kwargs.get(TOOL_CHOICE_KWARG).cloned())
            .map_err(|e| e.param)
    };
    let named = Ok(Some(json!({"named": "cal__create"})));
    assert_eq!(
        ask(json!({"type": "function", "namespace": "cal", "name": "create"})),
        named
    );
    assert_eq!(
        ask(json!({"type": "function", "name": "cal__create"})),
        named
    );
    let refused = Err(Some("tool_choice".to_string()));
    assert_eq!(ask(json!({"type": "function", "name": "create"})), refused);
    assert_eq!(
        ask(json!({"type": "function", "namespace": "mail", "name": "create"})),
        refused
    );
}

/// Two names that only spell a declared tool's flat name together name no tool.
#[tokio::test]
async fn a_namespace_and_name_are_checked_as_a_pair() {
    let state = AppState::new(Arc::new(MockEngine::new(MockConfig::default())));
    let ask = |namespace: &str, name: &str| {
        let member = json!({"type": "function", "name": "c"});
        let body = json!({
            "model": "mock",
            "input": "hi",
            "tools": [
                {"type": "namespace", "name": "a__b", "tools": [member]},
                {"type": "function", "name": "x__y"},
            ],
            "tool_choice": {"type": "function", "namespace": namespace, "name": name},
        });
        responses_request(&state, &serde_json::from_value(body).unwrap())
            .map(|r| r.template_kwargs.get(TOOL_CHOICE_KWARG).cloned())
            .map_err(|e| e.param)
    };
    let refused = Err(Some("tool_choice".to_string()));
    assert_eq!(ask("a__b", "c"), Ok(Some(json!({"named": "a__b__c"}))));
    assert_eq!(ask("a", "b__c"), refused);
    assert_eq!(ask("x", "y"), refused);
    // No namespace, spelled out.
    for none in ["", "functions"] {
        assert_eq!(ask(none, "x__y"), Ok(Some(json!({"named": "x__y"}))));
    }
}

/// A custom tool can be named like a function, alone or in a namespace.
#[tokio::test]
async fn a_custom_tool_can_be_named() {
    let state = AppState::new(Arc::new(MockEngine::new(MockConfig::default())));
    let ask = |tool_choice: Value| {
        let body = json!({
            "model": "mock",
            "input": "hi",
            "tools": [
                {"type": "custom", "name": "patch"},
                {"type": "namespace", "name": "git", "tools": [{"type": "custom", "name": "apply"}]},
            ],
            "tool_choice": tool_choice,
        });
        responses_request(&state, &serde_json::from_value(body).unwrap())
            .map(|r| r.template_kwargs.get(TOOL_CHOICE_KWARG).cloned())
            .map_err(|e| e.param)
    };
    for kind in ["custom", "function"] {
        assert_eq!(
            ask(json!({"type": kind, "name": "patch"})),
            Ok(Some(json!({"named": "patch"})))
        );
        assert_eq!(
            ask(json!({"type": kind, "namespace": "git", "name": "apply"})),
            Ok(Some(json!({"named": "git__apply"})))
        );
    }
    assert_eq!(
        ask(json!({"type": "custom", "name": "other"})),
        Err(Some("tool_choice".to_string()))
    );
}
