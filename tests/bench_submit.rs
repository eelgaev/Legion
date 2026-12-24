//! `legion bench --submit` against `legion serve` (mock engine) with a private value in every
//! option that can hold one: the file, its place, what is left out, and that nothing private is in
//! what the server tells or the file says. And another engine, which cannot describe itself.
//!
//! The mock engine uses no GPU and CI has none, so [`with_gpu`] stands between the two and adds one.

mod common;

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Command, Output};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use legion::hw::machine::gpus::Pcie;
use legion::server::setup::Setup;
use legion::submission::{GpuLink, Submission, check};

/// A `legion serve` on a port it bound itself; always killed when the guard drops.
struct Server {
    child: Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

const KEY: &str = "sk-johnskey1234567";

fn serve(dir: &Path) -> Server {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_legion"));
    cmd.args(["serve", "--host", "127.0.0.1", "--api-key", KEY])
        .args(["--cors", "http://johndoe.example"])
        .args(["--served-model-name", "johndoe-model"])
        .args(["--max-seqs", "4", "--nvfp4-a4", "prefill"])
        .arg("--chat-template-file")
        .arg(dir.join("johndoe/template.jinja"))
        .arg("--conv-disk")
        .arg(dir.join("johndoe/chats"))
        .env("LEGION_CACHE_TYPE_K", "q8_0");
    let (child, port) = common::serve::spawn(cmd);
    Server { child, port }
}

/// A server in front of the one on `port` that passes everything on and gives `/v1/setup` a GPU,
/// whose PCIe link is at rest the first time and at work from then on. Returns its address.
fn with_gpu(port: u16) -> String {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async move {
            let (client, asked) = (reqwest::Client::new(), Arc::new(AtomicU32::new(0)));
            let pass = move |method: Method, uri: Uri, headers: HeaderMap, body: Bytes| {
                let (client, asked) = (client.clone(), asked.clone());
                async move { forward(&client, port, &asked, method, uri, headers, body).await }
            };
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            tx.send(listener.local_addr().unwrap()).unwrap();
            let app = Router::new().fallback(pass);
            axum::serve(listener, app).await.unwrap();
        });
    });
    format!("http://{}", rx.recv().unwrap())
}

async fn forward(
    client: &reqwest::Client,
    port: u16,
    asked: &AtomicU32,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let mut req = client.request(method, format!("http://127.0.0.1:{port}{uri}"));
    for name in ["authorization", "content-type"] {
        if let Some(v) = headers.get(name) {
            req = req.header(name, v);
        }
    }
    let resp = req.body(body).send().await.unwrap();
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap();
    if uri.path() != "/v1/setup" || !status.is_success() {
        return (status, Body::from_stream(resp.bytes_stream())).into_response();
    }
    let mut s: Setup = serde_json::from_slice(&resp.bytes().await.unwrap()).unwrap();
    let pcie = Pcie {
        generation: if asked.fetch_add(1, Ordering::Relaxed) == 0 {
            1
        } else {
            3
        },
        lanes: 8,
        gen_max: 3,
        lanes_max: 8,
    };
    s.machine.gpu = Some("NVIDIA GeForce GTX 1660 Ti".into());
    (s.machine.gpus, s.machine.gpus_used) = (1, 1);
    s.machine.gpu_link = Some(GpuLink {
        gpu_to_cpu: Some("pcie".into()),
        ..Default::default()
    });
    s.pcie_now = vec![pcie];
    serde_json::to_string(&s).unwrap().into_response()
}

fn submit(url: &str, dir: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_legion"))
        .args(["bench", "--submit", "--url", url])
        .args(extra)
        .current_dir(dir)
        .env("HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join("config"))
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap()
}

#[test]
fn a_file_without_anything_private() {
    let dir = tempfile::tempdir().unwrap();
    let server = serve(dir.path());
    let url = with_gpu(server.port);
    let small = [
        "--api-key",
        KEY,
        "--hf-name",
        "example/Mock",
        "--concurrency",
        "1,2,8",
        "--prompt-tokens",
        "64,200",
        "--gen-tokens",
        "8",
    ];
    let o = submit(&url, dir.path(), &small);
    let (out, err) = (
        String::from_utf8(o.stdout).unwrap(),
        String::from_utf8(o.stderr).unwrap(),
    );
    assert!(o.status.success(), "{err}");
    let file: Submission = toml::from_str(&out).unwrap_or_else(|e| panic!("{e}\n{out}"));
    println!("{out}\n{err}");
    check(&file).unwrap();

    assert_eq!(file.model, "example/Mock");
    assert!(file.title.starts_with("Mock on "), "{}", file.title);
    // Eight users are more than --max-seqs.
    let rows: Vec<_> = (file.results.iter())
        .map(|r| (r.prompts.as_str(), r.users, r.prompt, r.runs))
        .collect();
    let want = [(1, 64), (1, 200), (2, 64), (2, 200)].map(|(u, p)| ("v1-prose", u, p, 3));
    assert_eq!(rows, want);
    assert!(err.contains("left out: 8 users, 64 tokens"), "{err}");
    // Eight tokens a reply are too few to measure, so the replies got longer.
    assert!(file.results.iter().all(|r| r.reply >= 128), "{out}");
    assert!(err.contains("tokens instead of 8"), "{err}");
    assert_eq!(
        file.command,
        "legion serve --max-seqs 4 --nvfp4-a4 prefill --chat-template-file \"<file>\" \
         --conv-disk \"<folder>\" --cache-type-k q8_0"
    );
    let changes = ["--nvfp4-a4 prefill", "--cache-type-k q8_0"];
    assert_eq!(file.changes_output.len(), 2);
    assert!(
        changes
            .iter()
            .all(|c| file.changes_output.iter().any(|f| f == c))
    );
    // The mock engine streams nothing from a disk.
    assert!(file.machine.disk.is_empty());

    // At rest it was generation 1.
    let link = file.machine.gpu_link.as_ref().unwrap();
    assert_eq!(
        (link.pcie_gen, link.pcie_lanes),
        (Some(3), Some(8)),
        "{out}"
    );

    let host = std::fs::read_to_string("/proc/sys/kernel/hostname").unwrap_or_default();
    let port = server.port.to_string();
    let mut secrets = vec![KEY, "johndoe", "127.0.0.1", &port, "/tmp", "example.org"];
    // A short host name can be part of an ordinary word.
    secrets.extend(Some(host.trim()).filter(|h| h.len() > 5));
    for secret in secrets {
        assert!(!out.contains(secret), "{secret} in\n{out}");
    }

    assert!(err.contains("Nothing was sent anywhere"), "{err}");
    // Not in a checkout: the file is beside the person, and nothing was asked or kept.
    let written: Vec<_> = (std::fs::read_dir(dir.path()).unwrap().flatten())
        .filter(|f| f.path().extension().is_some_and(|e| e == "toml"))
        .collect();
    assert_eq!(written.len(), 1);
    // `println!` ends the printed copy with one more line break.
    let kept = std::fs::read_to_string(written[0].path()).unwrap();
    assert_eq!(format!("{kept}\n"), out);
    assert!(!dir.path().join("config").exists());
}

#[test]
fn the_model_has_to_have_a_name() {
    let dir = tempfile::tempdir().unwrap();
    let server = serve(dir.path());
    let url = with_gpu(server.port);
    let o = submit(&url, dir.path(), &["--api-key", KEY]);
    let err = String::from_utf8(o.stderr).unwrap();
    assert!(!o.status.success() && err.contains("--hf-name"), "{err}");
    // A caller without the key learns nothing.
    let o = submit(&url, dir.path(), &["--hf-name", "a/b"]);
    let err = String::from_utf8(o.stderr).unwrap();
    assert!(!o.status.success() && err.contains("--api-key"), "{err}");
    assert!(o.stdout.is_empty());
}

/// The mock engine runs without a GPU, with or without one in the machine.
#[test]
fn a_server_without_a_gpu_is_told_so_first() {
    let dir = tempfile::tempdir().unwrap();
    let server = serve(dir.path());
    let url = format!("http://127.0.0.1:{}", server.port);
    let o = submit(&url, dir.path(), &["--api-key", KEY, "--hf-name", "a/b"]);
    let err = String::from_utf8(o.stderr).unwrap();
    assert!(!o.status.success() && o.stdout.is_empty(), "{err}");
    assert!(err.contains("--submit needs a server"), "{err}");
}

#[test]
fn another_engine_is_told_so() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for mut s in listener.incoming().flatten() {
            let _ = s.read(&mut [0u8; 4096]);
            let _ = s.write_all(
                b"HTTP/1.1 404 Not Found\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}",
            );
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let o = submit(&url, dir.path(), &["--hf-name", "a/b"]);
    let err = String::from_utf8(o.stderr).unwrap();
    assert!(!o.status.success(), "{err}");
    assert!(err.contains("needs a Legion server"), "{err}");
}
