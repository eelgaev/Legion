use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode, header};
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::engine::mock::{MockConfig, MockEngine};
use crate::engine::model_meta::ControlVector;
use crate::engine::{
    CONTROL_VECTOR_KWARG, Engine, EngineError, GenerateRequest, ModelInfo, TokenStream,
};
use crate::server::{AppState, ServerConfig, router};

const PATH: &str = "/v1/control_vector";
const KEY: &str = "sk-admin";

/// The mock engine, keeping the setting each request reached it with (`null`: none).
struct Recorder {
    inner: MockEngine,
    seen: Arc<Mutex<Vec<Value>>>,
}

impl Engine for Recorder {
    fn models(&self) -> Vec<ModelInfo> {
        self.inner.models()
    }

    fn generate(&self, req: GenerateRequest) -> Result<TokenStream, EngineError> {
        let ask = req.template_kwargs.get(CONTROL_VECTOR_KWARG).cloned();
        self.seen.lock().unwrap().push(ask.unwrap_or_default());
        self.inner.generate(req)
    }
}

fn vector() -> ControlVector {
    ControlVector {
        file: "style.gguf".into(),
        mode: "add".into(),
        scale: 0.8,
        default: "off".into(),
        layers: [8, 31],
        fixed: false,
    }
}

struct Server {
    app: Router,
    seen: Arc<Mutex<Vec<Value>>>,
}

fn server(control_vector: Option<ControlVector>) -> Server {
    let seen = Arc::<Mutex<Vec<Value>>>::default();
    let engine = Recorder {
        inner: MockEngine::new(MockConfig {
            step: Duration::ZERO,
            control_vector,
            ..Default::default()
        }),
        seen: seen.clone(),
    };
    let config = ServerConfig {
        api_keys: vec!["sk-chat".into()],
        admin_keys: vec![KEY.into()],
        ..Default::default()
    };
    Server {
        app: router(AppState::with_config(Arc::new(engine), config)),
        seen,
    }
}

impl Server {
    async fn send(&self, path: &str, key: Option<&str>, body: Option<&str>) -> (StatusCode, Value) {
        let mut req = match body {
            Some(_) => Request::post(path).header(header::CONTENT_TYPE, "application/json"),
            None => Request::get(path),
        };
        if let Some(k) = key {
            req = req.header(header::AUTHORIZATION, format!("Bearer {k}"));
        }
        let mut req = req
            .body(Body::from(body.unwrap_or_default().to_owned()))
            .unwrap();
        let peer: SocketAddr = "192.0.2.10:40000".parse().unwrap();
        req.extensions_mut().insert(ConnectInfo(peer));
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, serde_json::from_slice(&body).unwrap_or_default())
    }

    async fn read(&self) -> (StatusCode, Value) {
        self.send(PATH, Some(KEY), None).await
    }

    async fn set(&self, ask: &str) -> (StatusCode, Value) {
        let body = format!(r#"{{"control_vector": {ask}}}"#);
        self.send(PATH, Some(KEY), Some(&body)).await
    }

    /// The setting a request to `path` with the field `ask` (`None`: left out) reaches the
    /// engine with.
    async fn asked(&self, path: &str, ask: Option<Value>) -> Value {
        let mut body = match path {
            "/v1/completions" => json!({"prompt": "hi"}),
            "/v1/responses" => json!({"input": "hi"}),
            _ => json!({"messages": [{"role": "user", "content": "hi"}]}),
        };
        body["model"] = json!("mock");
        if path != "/v1/responses" {
            body["max_tokens"] = json!(4);
        }
        if let Some(ask) = ask {
            body["control_vector"] = ask;
        }
        let (status, reply) = self
            .send(path, Some("sk-chat"), Some(&body.to_string()))
            .await;
        assert_eq!(status, StatusCode::OK, "{path}: {reply}");
        self.seen.lock().unwrap().pop().expect("a request")
    }
}

fn message(reply: &Value) -> &str {
    reply["error"]["message"].as_str().unwrap_or_default()
}

#[tokio::test]
async fn a_new_default_reaches_every_front_end_and_the_request_wins() {
    let s = server(Some(vector()));
    let paths = [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/responses",
    ];
    for path in paths {
        assert_eq!(s.asked(path, None).await, json!(null), "{path}: untouched");
    }
    for (ask, want) in [
        ("0.5", json!(0.5)),
        ("true", json!(true)),
        ("false", json!(false)),
        ("-2", json!(-2.0)),
    ] {
        assert_eq!(s.set(ask).await.0, StatusCode::OK);
        for path in paths {
            assert_eq!(s.asked(path, None).await, want, "{path}");
            assert_eq!(s.asked(path, Some(json!(null))).await, want, "{path}");
            for own in [json!(false), json!(true), json!(0.25)] {
                assert_eq!(s.asked(path, Some(own.clone())).await, own, "{path}");
            }
        }
    }
}

#[tokio::test]
async fn shows_what_is_set() {
    let s = server(Some(vector()));
    let shown = |ask: Value, default: &str| {
        json!({"control_vector": ask, "vector": {
            "file": "style.gguf", "mode": "add", "scale": 0.8, "default": default,
            "layers": [8, 31],
        }})
    };
    assert_eq!(s.read().await, (StatusCode::OK, shown(json!(false), "off")));
    for (ask, want, default) in [
        ("0.5", json!(0.5), "on"),
        ("0", json!(0.0), "off"),
        ("true", json!(true), "on"),
        ("false", json!(false), "off"),
        ("-1.5", json!(-1.5), "on"),
    ] {
        let want = (StatusCode::OK, shown(want, default));
        assert_eq!(s.set(ask).await, want);
        assert_eq!(s.read().await, want);
        // What clients read follows.
        let (_, props) = s.send("/props", Some("sk-chat"), None).await;
        assert_eq!(props["control_vector"]["default"], default);
        let (_, models) = s.send("/v1/models", Some("sk-chat"), None).await;
        let cap = &models["data"][0]["capabilities"]["control_vector"];
        assert_eq!(cap["default"], default);
    }
    // Started with `--control-vector-default on`.
    let on = server(Some(ControlVector {
        default: "on".into(),
        ..vector()
    }));
    assert_eq!(on.read().await.1["control_vector"], json!(true));
    assert_eq!(on.set("false").await.0, StatusCode::OK);
    assert_eq!(on.read().await.1["vector"]["default"], "off");
}

#[tokio::test]
async fn bad_settings_change_nothing() {
    let s = server(Some(ControlVector {
        scale: 1e10,
        ..vector()
    }));
    assert_eq!(s.set("0.5").await.0, StatusCode::OK);
    // No setting, no 32-bit float, and one that is none any more times the file's scale.
    for ask in [r#""on""#, "null", "[1]", "1e39", "-1e39", "1e30"] {
        let (status, reply) = s.set(ask).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{ask}: {reply}");
        assert_eq!(reply["error"]["param"], "control_vector", "{ask}");
        assert!(message(&reply).contains("control_vector"), "{reply}");
    }
    for body in ["{}", r#"{"scale": 1}"#, "3", "{"] {
        let (status, _) = s.send(PATH, Some(KEY), Some(body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    }
    assert_eq!(s.read().await.1["control_vector"], json!(0.5));
    assert_eq!(s.asked("/v1/completions", None).await, json!(0.5));
}

#[tokio::test]
async fn needs_the_admin_key() {
    let s = server(Some(vector()));
    let body = r#"{"control_vector": true}"#;
    for (key, want) in [
        (None, StatusCode::UNAUTHORIZED),
        (Some("sk-wrong"), StatusCode::UNAUTHORIZED),
        (Some("sk-chat"), StatusCode::FORBIDDEN),
    ] {
        assert_eq!(s.send(PATH, key, None).await.0, want, "{key:?}");
        assert_eq!(s.send(PATH, key, Some(body)).await.0, want, "{key:?}");
    }
    assert_eq!(s.read().await.1["control_vector"], json!(false));
}

#[tokio::test]
async fn without_a_vector_it_says_so() {
    let s = server(None);
    for (status, reply) in [s.read().await, s.set("true").await, s.set("false").await] {
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(message(&reply).contains("no control vector"), "{reply}");
    }
    assert_eq!(s.asked("/v1/completions", None).await, json!(null));
}

#[tokio::test]
async fn a_vector_in_the_weights_stays_on() {
    let s = server(Some(ControlVector {
        default: "on".into(),
        fixed: true,
        ..vector()
    }));
    for ask in ["false", "0", "0.5"] {
        let (status, reply) = s.set(ask).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(message(&reply).contains("--control-vector-override"));
    }
    assert_eq!(s.set("true").await.0, StatusCode::OK);
    assert_eq!(s.read().await.1["control_vector"], json!(true));
}
