//! API-key and admin-key authentication.
//!
//! Chat routes: with no keys in [`ServerConfig::api_keys`] every request passes through;
//! otherwise each request must present one of the API keys or an admin key in
//! `Authorization: Bearer <key>` or `x-api-key: <key>` (Anthropic clients send the latter).
//!
//! Admin routes ([`routes::ADMIN_PATHS`], #1406): with `--admin-key` they need an admin key (an
//! API key gets 403); without one they answer loopback callers only (403 naming `--admin-key`
//! otherwise), and those still need an API key when the server has some. A loopback request
//! carrying a proxy's forwarding header (`Forwarded`, `X-Forwarded-For`, `X-Real-IP`) counts as
//! remote: a reverse proxy on the same host must not open the admin routes to everyone.
//!
//! `GET /health` and the web UI static files (`/`, `/assets/*`) never need a key.
//!
//! [`ServerConfig::api_keys`]: crate::server::ServerConfig::api_keys

use std::net::SocketAddr;

use axum::extract::{ConnectInfo, Request, State};
use axum::http::{HeaderMap, Method};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::engine::queue::ShareKey;
use crate::server::error::{AnthropicError, ApiError, ErrorKind, OpenAiError};
use crate::server::fair_share::{CallerKey, FairShare};
use crate::server::{AppState, routes};

/// The 403 an admin route gives a caller from another machine when the server has no admin key.
pub(crate) const REMOTE_ADMIN: &str = "the admin routes (stats, logs, control vector) answer only local callers \
     unless the server sets --admin-key; start it with --admin-key and send that key";
/// The 403 an admin route gives an API key that is not an admin key.
pub(crate) const API_KEY_ON_ADMIN: &str =
    "this route needs an admin key (--admin-key); an API key is not enough";

/// What [`decide`] lets a request do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Access {
    Allow,
    /// 401: no key, or one the server does not know.
    Unauthorized(&'static str),
    /// 403: a known key this route does not take, or a remote caller on an admin route.
    Forbidden(&'static str),
}

/// The access rule, apart from HTTP: `admin_route` is an [`routes::ADMIN_PATHS`] path,
/// `loopback` a caller on this machine (not through a forwarding proxy), `key` the presented one.
pub(crate) fn decide(
    api_keys: &[String],
    admin_keys: &[String],
    admin_route: bool,
    loopback: bool,
    key: Option<&str>,
) -> Access {
    let admin = key.is_some_and(|k| any_matches(admin_keys, k));
    let api = key.is_some_and(|k| any_matches(api_keys, k));
    if admin_route {
        if admin_keys.is_empty() {
            if !loopback {
                return Access::Forbidden(REMOTE_ADMIN);
            }
            // A local caller: as on the chat routes (no admin key can match here).
        } else {
            return match key {
                None => Access::Unauthorized("missing admin key"),
                Some(_) if admin => Access::Allow,
                Some(_) if api => Access::Forbidden(API_KEY_ON_ADMIN),
                Some(_) => Access::Unauthorized("invalid admin key"),
            };
        }
    }
    if api_keys.is_empty() || admin || api {
        return Access::Allow;
    }
    match key {
        None => Access::Unauthorized("missing API key"),
        Some(_) => Access::Unauthorized("invalid API key"),
    }
}

pub async fn authenticate(State(state): State<AppState>, mut req: Request, next: Next) -> Response {
    let path = req.uri().path().to_owned();
    if req.method() == Method::GET && (path == "/health" || routes::webui::is_static_path(&path)) {
        // The probe, and the web UI's static files: they carry no secrets; the page sends
        // the key with its API calls.
        return next.run(req).await;
    }
    let admin_route = routes::is_admin_path(&path);
    let config = &state.config;
    let key = extract_key(req.headers()).map(str::to_owned);
    match decide(
        &config.api_keys,
        &config.admin_keys,
        admin_route,
        admin_route && is_local(&req),
        key.as_deref(),
    ) {
        Access::Allow => {
            // `--fair-share api-key`: the caller's key, hashed, for the engine's queue. Without
            // `--api-key` whatever key the client presents; with it, only an accepted one.
            if config.fair_share == FairShare::ApiKey
                && let Some(key) = key.as_deref().map(ShareKey::of)
            {
                req.extensions_mut().insert(CallerKey(key));
            }
            next.run(req).await
        }
        Access::Unauthorized(message) => reject(&path, ErrorKind::Authentication, message),
        Access::Forbidden(message) => reject(&path, ErrorKind::Permission, message),
    }
}

/// True when the connection comes from this machine and no proxy says it forwards someone else.
/// A request without the connection's address (a test's `oneshot`) is not local.
fn is_local(req: &Request) -> bool {
    let Some(ConnectInfo(addr)) = req.extensions().get::<ConnectInfo<SocketAddr>>() else {
        return false;
    };
    addr.ip().to_canonical().is_loopback() && !forwarded(req.headers())
}

/// A reverse proxy's forwarding headers.
fn forwarded(headers: &HeaderMap) -> bool {
    ["forwarded", "x-forwarded-for", "x-real-ip"]
        .iter()
        .any(|h| headers.contains_key(*h))
}

fn any_matches(keys: &[String], provided: &str) -> bool {
    keys.iter()
        .any(|key| constant_time_eq(key.as_bytes(), provided.as_bytes()))
}

/// The caller's key: `Authorization: Bearer <key>` first, then `x-api-key`. A malformed or
/// non-Bearer `Authorization` header falls through to `x-api-key`.
fn extract_key(headers: &HeaderMap) -> Option<&str> {
    let bearer = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|value| {
            // RFC 9110: the scheme is case-insensitive.
            let (scheme, token) = value.split_once(' ')?;
            scheme
                .eq_ignore_ascii_case("bearer")
                .then_some(token)
                .filter(|t| !t.is_empty())
        });
    bearer.or_else(|| {
        headers
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .filter(|v| !v.is_empty())
    })
}

/// 401 or 403 in the shape the route's front end expects: Anthropic for `/v1/messages*`,
/// OpenAI for everything else.
fn reject(path: &str, kind: ErrorKind, message: &str) -> Response {
    let error = ApiError {
        kind,
        message: message.into(),
        param: None,
    };
    if path.starts_with("/v1/messages") {
        AnthropicError(error).into_response()
    } else {
        OpenAiError(error).into_response()
    }
}

/// Xor-fold over the bytes: every byte pair and the length difference are combined into one
/// accumulator, so the comparison time depends only on the lengths, not on where keys differ.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= (x ^ y) as usize;
    }
    diff == 0
}

#[cfg(test)]
mod tests;
