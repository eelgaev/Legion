use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

use super::{interval, max_rank};
use crate::engine::mock::{MockConfig, MockEngine};
use crate::server::routes::ADMIN_PATHS;
use crate::server::{AppState, ServerConfig, router};

const ROUTES: [&str; 5] = ADMIN_PATHS;
/// A chat route, for the other half of the matrix.
const CHAT: &str = "/v1/models";
const LOCAL: &str = "127.0.0.1:40000";
const LOCAL6: &str = "[::1]:40000";
/// An IPv4-mapped loopback address, as a dual-stack listener reports it.
const LOCAL_MAPPED: &str = "[::ffff:127.0.0.1]:40000";
const REMOTE: &str = "192.0.2.10:40000";

fn app_with(api: &[&str], admin: &[&str]) -> Router {
    let engine = MockEngine::new(MockConfig {
        step: Duration::ZERO,
        // `/v1/control_vector` answers when there is one.
        control_vector: Some(crate::engine::model_meta::ControlVector {
            file: "v.gguf".into(),
            mode: "add".into(),
            scale: 1.0,
            default: "off".into(),
            layers: [0, 5],
            fixed: false,
        }),
        ..Default::default()
    });
    let config = ServerConfig {
        api_keys: api.iter().map(|k| k.to_string()).collect(),
        admin_keys: admin.iter().map(|k| k.to_string()).collect(),
        ..ServerConfig::default()
    };
    let state = AppState::with_config(Arc::new(engine), config);
    // `/v1/setup` answers once the CLI told it about the load.
    let _ = state.setup.set(Default::default());
    router(state)
}

fn app(keys: &[&str]) -> Router {
    app_with(keys, &[])
}

/// A request from `peer` (as the listener's `ConnectInfo` gives it), with `headers`.
fn request(uri: &str, peer: &str, key: Option<&str>, headers: &[(&str, &str)]) -> Request<Body> {
    let mut req = Request::get(uri);
    if let Some(k) = key {
        req = req.header("authorization", format!("Bearer {k}"));
    }
    for (name, value) in headers {
        req = req.header(*name, *value);
    }
    let mut req = req.body(Body::empty()).unwrap();
    let addr: SocketAddr = peer.parse().unwrap();
    req.extensions_mut().insert(ConnectInfo(addr));
    req
}

/// The status only: the two streams never end, so their bodies are not read.
async fn status_from(app: Router, uri: &str, peer: &str, key: Option<&str>) -> StatusCode {
    app.oneshot(request(uri, peer, key, &[]))
        .await
        .unwrap()
        .status()
}

async fn status(app: Router, uri: &str, key: Option<&str>) -> StatusCode {
    status_from(app, uri, LOCAL, key).await
}

/// The error body's message (a 401/403 is one small JSON object).
async fn message(app: Router, req: Request<Body>) -> (StatusCode, String) {
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let body = http_body_util::BodyExt::collect(resp.into_body())
        .await
        .unwrap()
        .to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    (
        status,
        v["error"]["message"].as_str().unwrap_or("").to_string(),
    )
}

#[tokio::test]
async fn dashboard_routes_need_the_key() {
    // API keys only: a local caller still needs one.
    for uri in ROUTES {
        let app = app(&["sk-dash"]);
        assert_eq!(
            status(app.clone(), uri, None).await,
            StatusCode::UNAUTHORIZED,
            "{uri} without a key"
        );
        assert_eq!(
            status(app.clone(), uri, Some("sk-wrong")).await,
            StatusCode::UNAUTHORIZED,
            "{uri} with a wrong key"
        );
        assert_eq!(
            status(app, uri, Some("sk-dash")).await,
            StatusCode::OK,
            "{uri} with the key"
        );
    }
}

#[tokio::test]
async fn dashboard_routes_open_locally_without_keys_configured() {
    for uri in ROUTES {
        for peer in [LOCAL, LOCAL6, LOCAL_MAPPED] {
            assert_eq!(
                status_from(app(&[]), uri, peer, None).await,
                StatusCode::OK,
                "{uri} from {peer}"
            );
        }
    }
}

#[tokio::test]
async fn without_an_admin_key_remote_callers_get_403_naming_it() {
    for uri in ROUTES {
        for keys in [&[][..], &["sk-chat"][..]] {
            let (s, msg) = message(app(keys), request(uri, REMOTE, Some("sk-chat"), &[])).await;
            assert_eq!(s, StatusCode::FORBIDDEN, "{uri} keys {keys:?}");
            assert!(msg.contains("--admin-key"), "{msg}");
        }
        // Through a reverse proxy on this machine: not local.
        for h in ["x-forwarded-for", "x-real-ip", "forwarded"] {
            let req = request(uri, LOCAL, None, &[(h, "192.0.2.10")]);
            let (s, _) = message(app(&[]), req).await;
            assert_eq!(s, StatusCode::FORBIDDEN, "{uri} via {h}");
        }
        // No connection address (an embedded router): not local either.
        let req = Request::get(uri).body(Body::empty()).unwrap();
        let (s, _) = message(app(&[]), req).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{uri} without ConnectInfo");
    }
}

#[tokio::test]
async fn admin_key_rules_over_http() {
    for uri in ROUTES {
        for peer in [LOCAL, REMOTE] {
            let app = app_with(&["sk-chat"], &["sk-admin", "sk-admin-2"]);
            let st = |key| status_from(app.clone(), uri, peer, key);
            assert_eq!(st(None).await, StatusCode::UNAUTHORIZED, "{uri} {peer}");
            assert_eq!(st(Some("sk-wrong")).await, StatusCode::UNAUTHORIZED);
            assert_eq!(st(Some("sk-chat")).await, StatusCode::FORBIDDEN);
            assert_eq!(st(Some("sk-admin")).await, StatusCode::OK);
            assert_eq!(st(Some("sk-admin-2")).await, StatusCode::OK);
        }
    }
    // A chat key's 403 says what is missing, in the OpenAI error shape.
    let app = app_with(&["sk-chat"], &["sk-admin"]);
    let (s, msg) = message(app, request("/v1/stats", REMOTE, Some("sk-chat"), &[])).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    assert!(msg.contains("admin key"), "{msg}");
}

#[tokio::test]
async fn chat_routes_take_either_key() {
    for peer in [LOCAL, REMOTE] {
        // Both kinds of keys: the chat route takes the chat key and the admin key.
        let app = app_with(&["sk-chat"], &["sk-admin"]);
        let st = |key| status_from(app.clone(), CHAT, peer, key);
        assert_eq!(st(None).await, StatusCode::UNAUTHORIZED);
        assert_eq!(st(Some("sk-wrong")).await, StatusCode::UNAUTHORIZED);
        assert_eq!(st(Some("sk-chat")).await, StatusCode::OK);
        assert_eq!(st(Some("sk-admin")).await, StatusCode::OK);
        // An admin key alone leaves the chat routes as they were: open.
        let app = app_with(&[], &["sk-admin"]);
        assert_eq!(
            status_from(app.clone(), CHAT, peer, None).await,
            StatusCode::OK
        );
        // No keys: open from anywhere.
        assert_eq!(
            status_from(app_with(&[], &[]), CHAT, peer, None).await,
            StatusCode::OK
        );
    }
}

#[tokio::test]
async fn stats_is_a_version_1_snapshot() {
    let resp = app(&[])
        .oneshot(request("/v1/stats", LOCAL, None, &[]))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = http_body_util::BodyExt::collect(resp.into_body())
        .await
        .unwrap()
        .to_bytes();
    let snap: crate::dashboard::snapshot::Snapshot = serde_json::from_slice(&body).unwrap();
    assert_eq!(snap.version, 1);
}

#[test]
fn interval_is_clamped() {
    assert_eq!(interval(None), Duration::from_millis(250));
    assert_eq!(interval(Some(10)), Duration::from_millis(100));
    assert_eq!(interval(Some(1000)), Duration::from_millis(1000));
    assert_eq!(interval(Some(60_000)), Duration::from_millis(5000));
}

#[test]
fn level_filter() {
    assert_eq!(max_rank(None), 5);
    assert_eq!(max_rank(Some("warn")), 2);
    assert_eq!(max_rank(Some("INFO")), 3);
    assert_eq!(max_rank(Some("1")), 1);
    assert_eq!(max_rank(Some("9")), 5);
}
