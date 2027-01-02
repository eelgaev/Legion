//! A request's thinking budget on each front end: `thinking_budget_tokens` (or Strata's
//! `reasoning_budget_tokens`) on chat completions, `thinking.budget_tokens` on Anthropic
//! messages, carried to the engine under `BUDGET_KWARG` and nowhere else.

use std::sync::Arc;

use serde_json::json;

use super::*;
use crate::engine::mock::{MockConfig, MockEngine};

fn state() -> AppState {
    AppState::new(Arc::new(MockEngine::new(MockConfig::default())))
}

fn chat(extra: serde_json::Value) -> GenerateRequest {
    let mut v = json!({"model": "mock", "messages": [{"role": "user", "content": "hi"}]});
    v.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let req: openai::ChatCompletionRequest = serde_json::from_value(v).unwrap();
    chat_request(&state(), &req).unwrap()
}

fn messages(thinking: Option<serde_json::Value>) -> GenerateRequest {
    let mut v = json!({
        "model": "mock",
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "hi"}],
    });
    if let Some(t) = thinking {
        v["thinking"] = t;
    }
    let req: anthropic::MessagesRequest = serde_json::from_value(v).unwrap();
    messages_request(&state(), &req).unwrap()
}

#[tokio::test]
async fn chat_budget_fields_reach_the_engine() {
    for field in ["thinking_budget_tokens", "reasoning_budget_tokens"] {
        let mut extra = serde_json::Map::new();
        extra.insert(field.into(), 64.into());
        let r = chat(serde_json::Value::Object(extra));
        assert_eq!(r.template_kwargs[BUDGET_KWARG], 64, "{field}");
        // A budget alone does not switch thinking on or off.
        assert_eq!(r.thinking, None);
    }
    let r = chat(json!({"thinking_budget_tokens": 0, "reasoning_effort": "high"}));
    assert_eq!(r.template_kwargs[BUDGET_KWARG], 0);
    assert_eq!(r.thinking, Some(true));
}

#[tokio::test]
async fn no_budget_sends_nothing() {
    assert!(chat(json!({})).template_kwargs.is_empty());
    let r = chat(json!({"reasoning_effort": "low"}));
    assert!(!r.template_kwargs.contains_key(BUDGET_KWARG));
    assert!(messages(None).template_kwargs.is_empty());
}

#[tokio::test]
async fn anthropic_budget_tokens_count_only_when_thinking_is_enabled() {
    let r = messages(Some(json!({"type": "enabled", "budget_tokens": 2048})));
    assert_eq!(r.template_kwargs[BUDGET_KWARG], 2048);
    assert_eq!(r.thinking, Some(true));
    let r = messages(Some(json!({"type": "disabled", "budget_tokens": 2048})));
    assert!(!r.template_kwargs.contains_key(BUDGET_KWARG));
    for t in [json!({"type": "enabled"}), json!({"type": "adaptive"})] {
        let r = messages(Some(t.clone()));
        assert!(r.template_kwargs.is_empty(), "{t}");
    }
}

/// Whether the request reaches the engine marked as no thinking ([`OFF_KWARG`]).
fn off(r: &GenerateRequest) -> bool {
    r.template_kwargs.get(OFF_KWARG) == Some(&json!(true))
}

/// #1454: every way to say no thinking on chat completions marks the request, the web UI's body
/// with its switch off included; `minimal`, a level and silence do not.
#[tokio::test]
async fn chat_requests_that_say_off_are_marked() {
    for extra in [
        json!({"reasoning_effort": "none"}),
        json!({"reasoning_effort": "off"}),
        json!({"chat_template_kwargs": {"enable_thinking": false}}),
        // `enable_thinking` wins over the effort, both ways.
        json!({"chat_template_kwargs": {"enable_thinking": false}, "reasoning_effort": "high"}),
        json!({"chat_template_kwargs": {"enable_thinking": false}, "reasoning_effort": "minimal"}),
        json!({"reasoning_effort": "none", "stream": true, "temperature": 0.7}),
    ] {
        let r = chat(extra.clone());
        assert!(off(&r), "{extra}");
        assert_eq!(r.thinking, Some(false), "{extra}");
    }
    for extra in [
        json!({}),
        json!({"reasoning_effort": "minimal"}),
        json!({"reasoning_effort": "low"}),
        json!({"thinking_budget_tokens": 0}),
        json!({"chat_template_kwargs": {"enable_thinking": true}, "reasoning_effort": "none"}),
        // The mark is the server's, not a template variable.
        json!({"chat_template_kwargs": {"legion.thinking_off": true}}),
        json!({"response_format": {"type": "json_object"}}),
    ] {
        let r = chat(extra.clone());
        assert!(!r.template_kwargs.contains_key(OFF_KWARG), "{extra}");
    }
}

#[tokio::test]
async fn messages_and_responses_that_say_off_are_marked() {
    let message = |extra: serde_json::Value| {
        let mut v = json!({
            "model": "mock",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "hi"}],
        });
        v.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let req: anthropic::MessagesRequest = serde_json::from_value(v).unwrap();
        messages_request(&state(), &req).unwrap()
    };
    for extra in [
        json!({"thinking": {"type": "disabled"}}),
        json!({"thinking": {"type": "disabled"}, "output_config": {"effort": "high"}}),
        json!({"output_config": {"effort": "none"}}),
        json!({"output_config": {"effort": "off"}}),
    ] {
        let r = message(extra.clone());
        assert!(off(&r), "{extra}");
        assert_eq!(r.thinking, Some(false), "{extra}");
    }
    for extra in [
        json!({}),
        json!({"output_config": {"effort": "low"}}),
        json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": "none"}}),
        json!({"thinking": {"type": "enabled", "budget_tokens": 1024}}),
    ] {
        assert!(!off(&message(extra.clone())), "{extra}");
    }

    let response = |effort: Option<&str>| {
        let mut v = json!({"model": "mock", "input": "hi"});
        if let Some(e) = effort {
            v["reasoning"] = json!({"effort": e});
        }
        let req: openai::ResponsesRequest = serde_json::from_value(v).unwrap();
        responses_request(&state(), &req).unwrap()
    };
    assert!(off(&response(Some("none"))) && off(&response(Some("off"))));
    for effort in [None, Some("minimal"), Some("low"), Some("high")] {
        assert!(!off(&response(effort)), "{effort:?}");
    }
    assert!(response(None).template_kwargs.is_empty());
}
