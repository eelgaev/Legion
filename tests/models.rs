mod common;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::*;
use legion::server::AppState;
use serde_json::{Value, json};

#[tokio::test]
async fn health() {
    let (status, v) = get("/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["status"], "ok");
    assert_eq!(v["version"], env!("CARGO_PKG_VERSION"));
    assert!(!v["git"].as_str().unwrap_or("").is_empty());
    assert_eq!(v["models"], serde_json::json!(["mock"]));
}

#[tokio::test]
async fn models() {
    let (status, v) = get("/v1/models").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"][0]["id"], "mock");

    let (status, v) = get("/v1/models/mock").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["id"], "mock");
    assert_eq!(v["object"], "model");

    let (status, v) = get("/v1/models/nope").await;
    assert_openai_error(status, &v, StatusCode::NOT_FOUND);
    // vLLM's 404: the error names the `model` parameter.
    assert_eq!(v["error"]["param"], "model");
}

#[tokio::test]
async fn model_entries_carry_the_context_and_the_model_card_fields() {
    // #1395: what vLLM / SGLang / llama.cpp clients read. The mock has no checkpoint, so
    // the meta holds only the context.
    let (status, v) = get("/v1/models").await;
    assert_eq!(status, StatusCode::OK);
    let m = &v["data"][0];
    assert_eq!(m["max_model_len"], 32768);
    assert_eq!(m["context_length"], 32768);
    assert_eq!(m["root"], "mock");
    assert_eq!(m["parent"], Value::Null);
    assert_eq!(m["permission"][0]["id"], "modelperm-mock");
    assert_eq!(m["permission"][0]["object"], "model_permission");
    assert_eq!(m["permission"][0]["organization"], "*");
    assert_eq!(
        m["architecture"],
        json!({"input_modalities": ["text", "image"], "output_modalities": ["text"]})
    );
    assert_eq!(m["meta"], json!({"n_ctx": 32768}));
    // `/v1/models/{id}` is the same object.
    let (_, one) = get("/v1/models/mock").await;
    assert_eq!(&one, m);
}

#[tokio::test]
async fn served_names_each_get_their_permission() {
    let app = app_with(|s| {
        let config = legion::server::ServerConfig {
            served_model_names: vec!["a".into(), "b".into()],
            ..Default::default()
        };
        AppState::with_config(s.engine, config)
    });
    let (_, body) = send_to(app, Request::get("/v1/models").body(Body::empty()).unwrap()).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["data"][1]["id"], "b");
    assert_eq!(v["data"][1]["root"], "mock");
    assert_eq!(v["data"][1]["permission"][0]["id"], "modelperm-b");
}

#[tokio::test]
async fn props_like_llama_cpp() {
    let (status, v) = get("/props").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["default_generation_settings"]["n_ctx"], 32768);
    // The mock declares no defaults: OpenAI's.
    let p = &v["default_generation_settings"]["params"];
    assert_eq!(p["temperature"], 1.0);
    assert_eq!(p["top_p"], 1.0);
    assert_eq!(p["top_k"], 0);
    assert_eq!(p["min_p"], 0.0);
    assert_eq!(p["repeat_penalty"], 1.0);
    assert_eq!(v["total_slots"], 64);
    assert_eq!(v["model_alias"], "mock");
    assert_eq!(v["modalities"], json!({"vision": true, "audio": false}));
    // No checkpoint: no file name, no template.
    assert!(v.get("model_path").is_none());
    assert!(v.get("chat_template").is_none());
    assert!(
        v["build_info"]
            .as_str()
            .unwrap()
            .starts_with(env!("CARGO_PKG_VERSION"))
    );
}

#[tokio::test]
async fn slots_show_a_running_request() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;
    let engine = legion::engine::mock::MockEngine::new(legion::engine::mock::MockConfig {
        step: std::time::Duration::from_millis(10),
        max_batch: 2,
        ..Default::default()
    });
    let app = legion::server::router(AppState::new(std::sync::Arc::new(engine)));
    let slots = |app: axum::Router| async move {
        let (status, body) =
            send_to(app, Request::get("/slots").body(Body::empty()).unwrap()).await;
        assert_eq!(status, StatusCode::OK);
        serde_json::from_str::<Value>(&body).unwrap()
    };
    let idle = json!({"id": 0, "n_ctx": 32768, "is_processing": false, "n_prompt_tokens": 0});
    let v = slots(app.clone()).await;
    assert_eq!(v.as_array().unwrap().len(), 2);
    assert_eq!(v[0], idle);

    let req = post(
        "/v1/chat/completions",
        chat(json!({"stream": true, "max_tokens": 1000, "ignore_eos": true})),
    );
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let mut body = resp.into_body();
    // Output text comes after the request was admitted.
    let mut seen = String::new();
    while !seen.contains("said") {
        let frame = body.frame().await.unwrap().unwrap();
        if let Some(d) = frame.data_ref() {
            seen.push_str(&String::from_utf8_lossy(d));
        }
    }
    let v = slots(app.clone()).await;
    assert_eq!(v[0]["is_processing"], true);
    let prompt = v[0]["n_prompt_tokens"].as_u64().unwrap();
    assert_eq!(prompt, 2, "\"hi there\": two mock tokens");
    assert_eq!(v[1]["is_processing"], false);

    // Cut short: the slot is free again and keeps the last prompt's size.
    drop(body);
    let mut v = slots(app.clone()).await;
    for _ in 0..100 {
        if v[0]["is_processing"] == false {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        v = slots(app.clone()).await;
    }
    assert_eq!(v[0]["is_processing"], false);
    assert_eq!(v[0]["n_prompt_tokens"], prompt);
}

#[tokio::test]
async fn models_without_v1_is_the_same_list() {
    let list = |uri: &str| Request::get(uri).body(Body::empty()).unwrap();
    // llama.cpp's `/models`, which LLM proxies (simple-llm-proxy) discover models with.
    // Of one server: its models' `created` is when it started.
    let app = app();
    let (status, plain) = send_to(app.clone(), list("/models")).await;
    assert_eq!(status, StatusCode::OK);
    let (_, v1) = send_to(app, list("/v1/models")).await;
    assert_eq!(plain, v1);
}

// --- chat completions ---
