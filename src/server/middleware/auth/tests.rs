use axum::http::HeaderName;

use super::*;

fn headers(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
    let mut h = HeaderMap::new();
    for (name, value) in pairs {
        h.insert(HeaderName::from_static(name), value.parse().unwrap());
    }
    h
}

#[test]
fn constant_time_eq_matches_and_rejects() {
    assert!(constant_time_eq(b"", b""));
    assert!(constant_time_eq(b"sk-abc123", b"sk-abc123"));
    assert!(!constant_time_eq(b"sk-abc123", b"sk-abc124"));
    assert!(!constant_time_eq(b"sk-abc", b"sk-abc123"));
    assert!(!constant_time_eq(b"sk-abc123", b"sk-abc"));
    // Same length, differing only in the last byte.
    assert!(!constant_time_eq(b"sk-abc123", b"sk-abc12x"));
}

#[test]
fn bearer_header_is_read() {
    let h = headers(&[("authorization", "Bearer sk-abc")]);
    assert_eq!(extract_key(&h), Some("sk-abc"));
    // The scheme is case-insensitive.
    let h = headers(&[("authorization", "bearer sk-abc")]);
    assert_eq!(extract_key(&h), Some("sk-abc"));
}

#[test]
fn x_api_key_header_is_read() {
    let h = headers(&[("x-api-key", "sk-abc")]);
    assert_eq!(extract_key(&h), Some("sk-abc"));
}

#[test]
fn bearer_wins_over_x_api_key() {
    let h = headers(&[("authorization", "Bearer sk-a"), ("x-api-key", "sk-b")]);
    assert_eq!(extract_key(&h), Some("sk-a"));
}

#[test]
fn non_bearer_or_malformed_headers_fall_through() {
    let h = headers(&[("authorization", "Basic dXNlcjpwdw==")]);
    assert_eq!(extract_key(&h), None);
    let h = headers(&[("authorization", "Bearer")]);
    assert_eq!(extract_key(&h), None);
    let h = headers(&[("authorization", "Bearer ")]);
    assert_eq!(extract_key(&h), None);
    // A broken `Authorization` does not hide a valid `x-api-key`.
    let h = headers(&[
        ("authorization", "Basic dXNlcjpwdw=="),
        ("x-api-key", "sk-b"),
    ]);
    assert_eq!(extract_key(&h), Some("sk-b"));
    let h = headers(&[]);
    assert_eq!(extract_key(&h), None);
}

/// The keys a server can be started with (#1406's auth matrix).
#[derive(Debug, Clone, Copy)]
enum Keys {
    None,
    ApiOnly,
    AdminOnly,
    Both,
}

fn keys(k: Keys) -> (Vec<String>, Vec<String>) {
    let api = vec!["sk-chat".to_string(), "sk-chat-2".to_string()];
    let admin = vec!["sk-admin".to_string()];
    match k {
        Keys::None => (vec![], vec![]),
        Keys::ApiOnly => (api, vec![]),
        Keys::AdminOnly => (vec![], admin),
        Keys::Both => (api, admin),
    }
}

const KEYS: [Keys; 4] = [Keys::None, Keys::ApiOnly, Keys::AdminOnly, Keys::Both];
const PRESENTED: [Option<&str>; 4] = [None, Some("sk-chat"), Some("sk-admin"), Some("sk-wrong")];

/// What #1406 asks for, spelled out case by case.
fn expected(k: Keys, admin_route: bool, loopback: bool, key: Option<&str>) -> Access {
    use Access::*;
    let has_api = matches!(k, Keys::ApiOnly | Keys::Both);
    let has_admin = matches!(k, Keys::AdminOnly | Keys::Both);
    // The chat key only counts where the server has it; the admin key where it has that.
    let is_api = has_api && key == Some("sk-chat");
    let is_admin = has_admin && key == Some("sk-admin");
    if admin_route && has_admin {
        return match key {
            None => Unauthorized("missing admin key"),
            _ if is_admin => Allow,
            _ if is_api => Forbidden(API_KEY_ON_ADMIN),
            _ => Unauthorized("invalid admin key"),
        };
    }
    if admin_route && !loopback {
        return Forbidden(REMOTE_ADMIN);
    }
    // Chat routes, and local callers of the admin routes without an admin key.
    if !has_api || is_api || is_admin {
        Allow
    } else if key.is_none() {
        Unauthorized("missing API key")
    } else {
        Unauthorized("invalid API key")
    }
}

#[test]
fn auth_matrix() {
    let mut cases = 0;
    for k in KEYS {
        let (api, admin) = keys(k);
        for admin_route in [false, true] {
            for loopback in [false, true] {
                for key in PRESENTED {
                    let got = decide(&api, &admin, admin_route, loopback, key);
                    let want = expected(k, admin_route, loopback, key);
                    assert_eq!(
                        got, want,
                        "{k:?} admin_route={admin_route} loopback={loopback} key={key:?}"
                    );
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 64);
}

#[test]
fn auth_matrix_spot_checks() {
    use Access::*;
    let (api, admin) = keys(Keys::Both);
    // A chat key on an admin route: 403, even from this machine.
    assert_eq!(
        decide(&api, &admin, true, true, Some("sk-chat")),
        Forbidden(API_KEY_ON_ADMIN)
    );
    // The admin key opens the chat routes too, and the admin routes from anywhere.
    assert_eq!(decide(&api, &admin, false, false, Some("sk-admin")), Allow);
    assert_eq!(decide(&api, &admin, true, false, Some("sk-admin")), Allow);
    // Any of several API keys.
    assert_eq!(decide(&api, &admin, false, false, Some("sk-chat-2")), Allow);
    // No keys at all: chat open, admin local only, with a message naming --admin-key.
    let (api, admin) = keys(Keys::None);
    assert_eq!(decide(&api, &admin, false, false, None), Allow);
    assert_eq!(decide(&api, &admin, true, true, None), Allow);
    assert_eq!(
        decide(&api, &admin, true, false, None),
        Forbidden(REMOTE_ADMIN)
    );
    assert!(REMOTE_ADMIN.contains("--admin-key"));
    assert!(API_KEY_ON_ADMIN.contains("--admin-key"));
    // API keys only: a local admin caller still needs the API key.
    let (api, admin) = keys(Keys::ApiOnly);
    assert_eq!(
        decide(&api, &admin, true, true, None),
        Unauthorized("missing API key")
    );
    assert_eq!(decide(&api, &admin, true, true, Some("sk-chat")), Allow);
    assert_eq!(
        decide(&api, &admin, true, false, Some("sk-chat")),
        Forbidden(REMOTE_ADMIN)
    );
    // Admin keys only: the chat routes stay open, whatever key comes.
    let (api, admin) = keys(Keys::AdminOnly);
    assert_eq!(decide(&api, &admin, false, false, Some("sk-wrong")), Allow);
    assert_eq!(
        decide(&api, &admin, true, true, None),
        Unauthorized("missing admin key")
    );
}

#[test]
fn proxy_headers_mark_a_request_forwarded() {
    assert!(!forwarded(&headers(&[])));
    assert!(forwarded(&headers(&[("x-forwarded-for", "192.0.2.7")])));
    assert!(forwarded(&headers(&[("x-real-ip", "192.0.2.7")])));
    assert!(forwarded(&headers(&[("forwarded", "for=192.0.2.7")])));
}
