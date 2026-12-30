//! The fields `/v1/responses` shares with `/v1/chat/completions`, sent directly or in
//! `extra_params`.

use std::sync::Arc;

use serde_json::{Value, json};

use super::{chat_request, responses_request};
use crate::api::openai;
use crate::engine::GenerateRequest;
use crate::engine::mock::{MockConfig, MockEngine};
use crate::server::AppState;
use crate::server::error::ApiError;

fn state() -> AppState {
    AppState::new(Arc::new(MockEngine::new(MockConfig::default())))
}

fn with(mut base: Value, extra: &Value) -> Value {
    let fields = extra.as_object().unwrap().clone();
    base.as_object_mut().unwrap().extend(fields);
    base
}

fn response(extra: &Value) -> Result<GenerateRequest, ApiError> {
    let body = with(json!({"model": "mock", "input": "hi"}), extra);
    let req: openai::ResponsesRequest = serde_json::from_value(body).unwrap();
    responses_request(&state(), &req)
}

fn chat(extra: &Value) -> GenerateRequest {
    let messages = json!([{"role": "user", "content": "hi"}]);
    let body = with(json!({"model": "mock", "messages": messages}), extra);
    let req: openai::ChatCompletionRequest = serde_json::from_value(body).unwrap();
    chat_request(&state(), &req).unwrap()
}

/// What the fields end up as, for comparing two requests.
fn settings(r: &GenerateRequest) -> String {
    format!(
        "{:?}",
        (
            &r.sampling,
            &r.stop,
            r.ignore_eos,
            r.min_tokens,
            r.thinking,
            &r.template_kwargs
        )
    )
}

fn all_fields() -> Value {
    json!({
        "temperature": 0.5, "top_p": 0.9, "top_k": 7, "min_p": 0.05, "seed": 42,
        "presence_penalty": 0.5, "frequency_penalty": -0.5, "repetition_penalty": 1.1,
        "ignore_eos": true, "min_tokens": 3, "stop": ["END", "STOP"],
        "thinking_budget_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": false, "style": "short"},
    })
}

#[tokio::test]
async fn the_fields_mean_what_they_mean_on_chat() {
    let r = response(&all_fields()).unwrap();
    assert_eq!((r.sampling.seed, r.sampling.top_k), (Some(42), 7));
    assert_eq!(r.stop, ["END", "STOP"]);
    assert_eq!(settings(&r), settings(&chat(&all_fields())));
    // And none of them changes anything while it is left out.
    assert_eq!(
        settings(&response(&json!({})).unwrap()),
        settings(&chat(&json!({})))
    );
}

#[tokio::test]
async fn extra_params_are_the_same_fields() {
    let nested = response(&json!({"extra_params": all_fields()})).unwrap();
    assert_eq!(
        settings(&nested),
        settings(&response(&all_fields()).unwrap())
    );
    // They win over the request's own, and llama.cpp's name for the penalty works.
    let r = response(&json!({
        "seed": 1, "top_k": 5, "extra_params": {"seed": 2, "repeat_penalty": 1.2}
    }))
    .unwrap();
    assert_eq!((r.sampling.seed, r.sampling.top_k), (Some(2), 5));
    assert_eq!(r.sampling.repetition_penalty, 1.2);
    assert!(response(&json!({"extra_params": null})).is_ok());
    assert!(response(&json!({"extra_params": {"mirostat": 2}})).is_ok());
}

#[tokio::test]
async fn bad_values_are_refused() {
    for (extra, param) in [
        (json!({"min_p": 1.5}), "min_p"),
        (json!({"presence_penalty": 3.0}), "presence_penalty"),
        (
            json!({"extra_params": {"repetition_penalty": 0.0}}),
            "repetition_penalty",
        ),
        (
            json!({"chat_template_kwargs": {"enable_thinking": "no"}}),
            "chat_template_kwargs.enable_thinking",
        ),
    ] {
        let e = response(&extra).err().unwrap();
        assert_eq!(e.param.as_deref(), Some(param), "{extra}");
    }
    let body = json!({"model": "mock", "input": "hi", "extra_params": [1]});
    let e = serde_json::from_value::<openai::ResponsesRequest>(body).unwrap_err();
    assert!(e.to_string().contains("extra_params"), "{e}");
}

/// `extra_params` wins under either name of a field that has two.
#[tokio::test]
async fn extra_params_win_over_the_other_name_of_a_field() {
    for (outer, inner) in [
        ("repetition_penalty", "repeat_penalty"),
        ("repeat_penalty", "repetition_penalty"),
    ] {
        let r = response(&json!({outer: 1.0, "extra_params": {inner: 1.5}})).unwrap();
        let want = response(&json!({"repetition_penalty": 1.5})).unwrap();
        assert_eq!(settings(&r), settings(&want), "{outer} under {inner}");
    }
    for (outer, inner) in [
        ("thinking_budget_tokens", "reasoning_budget_tokens"),
        ("reasoning_budget_tokens", "thinking_budget_tokens"),
    ] {
        let r = response(&json!({outer: 64, "extra_params": {inner: 32}})).unwrap();
        let want = response(&json!({"thinking_budget_tokens": 32})).unwrap();
        assert_eq!(settings(&r), settings(&want), "{outer} under {inner}");
    }
}

/// Without a limit both APIs leave the reply the rest of the context (#1529);
/// `--default-max-tokens` and the request's own limit still count.
#[tokio::test]
async fn no_limit_is_the_rest_of_the_context() {
    use crate::engine::REST_OF_CONTEXT;
    let none = json!({});
    assert_eq!(chat(&none).max_tokens, REST_OF_CONTEXT);
    assert_eq!(response(&none).unwrap().max_tokens, REST_OF_CONTEXT);
    assert_eq!(chat(&json!({"max_tokens": 5})).max_tokens, 5);
    let five = response(&json!({"max_output_tokens": 5})).unwrap();
    assert_eq!(five.max_tokens, 5);
    let mut state = state();
    let mut config = (*state.config).clone();
    config.default_max_tokens = Some(77);
    state.config = Arc::new(config);
    let body = json!({"model": "mock", "messages": [{"role": "user", "content": "hi"}]});
    let req: openai::ChatCompletionRequest = serde_json::from_value(body).unwrap();
    assert_eq!(chat_request(&state, &req).unwrap().max_tokens, 77);
}
