//! The tiny NemoChonk behind the server, in a process of its own: the end of a `--tp 2` pair or of
//! the model thread ends the process.

use std::net::SocketAddr;
use std::process::Command;

use futures::StreamExt;

use super::*;
use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use crate::engine::{GenerateRequest, Prompt, SamplingParams, TokenEvent, TokenStream};
use crate::server::{AppState, serve};

fn ask(
    e: &dyn Engine,
    prompt: &str,
    max_tokens: u32,
) -> Result<TokenStream, crate::engine::EngineError> {
    e.generate(GenerateRequest {
        model: "tiny".into(),
        prompt: Prompt::Text(prompt.into()),
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        max_tokens,
        stop: vec![],
        ignore_eos: true,
        min_tokens: 0,
        thinking: None,
        template_kwargs: Default::default(),
        response_format: None,
        cancel: tokio_util::sync::CancellationToken::new(),
        scheduling: Default::default(),
    })
}

/// Whether the reply finished; its error if not.
async fn end(mut s: TokenStream) -> Result<(), String> {
    loop {
        match s.next().await.expect("an end") {
            TokenEvent::Finished { .. } => return Ok(()),
            TokenEvent::Error(e) => return Err(e.to_string()),
            _ => {}
        }
    }
}

async fn health(addr: SocketAddr) -> (u16, serde_json::Value) {
    let r = reqwest::get(format!("http://{addr}/health")).await.unwrap();
    (
        r.status().as_u16(),
        serde_json::from_slice(&r.bytes().await.unwrap()).unwrap(),
    )
}

/// Run by [`a_stopped_pair_ends_the_process`] only: it ends its process.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "run by another test (it ends the process)"]
async fn child() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    crate::model::nemochonk::tiny::write(&model, 13, 4096).unwrap();
    let cfg = LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 512,
        threads: 1,
        max_seqs: 2,
        tp: 2,
        ..LmConfig::new(&model, DeviceChoice::Cpu)
    };
    let engine = Arc::new(LmEngine::load(cfg).unwrap());
    let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = free.local_addr().unwrap();
    drop(free);
    let server = tokio::spawn(serve(addr, AppState::new(engine.clone())));
    while tokio::net::TcpStream::connect(addr).await.is_err() {
        tokio::time::sleep(EVERY).await;
    }
    // Errors of one request: refused, and dropped while it runs. The server goes on.
    assert!(ask(&*engine, &"long ".repeat(400), 8).is_err());
    drop(ask(&*engine, "dropped", 400).unwrap());
    end(ask(&*engine, "still fine", 8).unwrap()).await.unwrap();
    tokio::time::sleep(2 * EVERY).await;
    assert_eq!(health(addr).await.0, 200);
    assert!(!server.is_finished());

    let running = ask(&*engine, "running", 400).unwrap();
    engine.fail_next_step();
    let e = end(running).await.unwrap_err();
    assert!(e.contains("failed by the test"), "{e}");
    let (status, body) = health(addr).await;
    assert_eq!((status, &body["status"]), (503, &"stopped".into()));
    let why = body["error"].as_str().unwrap();
    assert!(
        why.contains("rank 0") && why.contains("failed by the test"),
        "{why}"
    );
    let served = server.await.unwrap().unwrap_err().to_string();
    assert!(served.contains(why), "{served}");
    println!("all checked");
    // As a thread that waits for a dead GPU: the process has to end all the same.
    std::future::pending::<()>().await;
}

/// Run by [`a_dead_model_thread_ends_the_process`] only: it ends its process.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "run by another test (it ends the process)"]
async fn dead_thread_child() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    crate::model::nemochonk::tiny::write(&model, 13, 4096).unwrap();
    let cfg = LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 512,
        threads: 1,
        max_seqs: 2,
        ..LmConfig::new(&model, DeviceChoice::Cpu)
    };
    let engine = Arc::new(LmEngine::load(cfg).unwrap());
    let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = free.local_addr().unwrap();
    drop(free);
    let server = tokio::spawn(serve(addr, AppState::new(engine.clone())));
    while tokio::net::TcpStream::connect(addr).await.is_err() {
        tokio::time::sleep(EVERY).await;
    }
    // A poisoned row is one request's end (#1496), a 500 without a stream.
    *engine.faults().nan_after.lock().unwrap() = Some((3, 5));
    let r = reqwest::Client::new()
        .post(format!("http://{addr}/v1/completions"))
        .header("content-type", "application/json")
        .body(r#"{"model": "tiny", "prompt": "bad", "max_tokens": 9, "temperature": 0, "ignore_eos": true}"#)
        .send()
        .await
        .unwrap();
    let status = r.status().as_u16();
    let body = String::from_utf8_lossy(&r.bytes().await.unwrap()).into_owned();
    assert!(status == 500 && body.contains("NaN"), "{status} {body}");
    end(ask(&*engine, "still fine", 8).unwrap()).await.unwrap();
    tokio::time::sleep(2 * EVERY).await;
    assert_eq!(health(addr).await.0, 200);
    assert!(!server.is_finished());

    // Its first step does not end before `go` drops.
    let (go, hold) = std::sync::mpsc::channel();
    *engine.faults().hold.lock().unwrap() = Some(hold);
    let running = ask(&*engine, "running", 400).unwrap();
    (engine.faults().panic).store(true, std::sync::atomic::Ordering::Release);
    drop(go);
    end(running).await.unwrap_err();
    while engine.stopped().is_none() {
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
    let (status, body) = health(addr).await;
    assert_eq!((status, &body["status"]), (503, &"stopped".into()));
    let why = body["error"].as_str().unwrap();
    assert!(why.contains("broken by the test"), "{why}");
    let served = server.await.unwrap().unwrap_err().to_string();
    assert!(served.contains(why), "{served}");
    println!("all checked");
    std::future::pending::<()>().await;
}

#[test]
fn a_stopped_pair_ends_the_process() {
    ends_with_status_1("server::stop::tests::child");
}

#[test]
fn a_dead_model_thread_ends_the_process() {
    ends_with_status_1("server::stop::tests::dead_thread_child");
}

fn ends_with_status_1(child: &str) {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", child, "--ignored", "--nocapture"])
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(said.contains("all checked"), "{said}\n{err}");
    // A failed test ends with 101.
    assert_eq!(out.status.code(), Some(1), "{said}\n{err}");
}

/// Run by [`a_second_signal_kills_the_process`] only: it ends its process.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "run by another test (it ends the process)"]
async fn signalled_child() {
    use nix::sys::signal::{Signal, raise};
    let mut stop = crate::server::StopSignals::install().unwrap();
    let first = tokio::spawn(async move { stop.recv().await });
    raise(Signal::SIGTERM).unwrap();
    first.await.unwrap();
    // `timeout` sends its signal twice: that is one stop, not two.
    raise(Signal::SIGTERM).unwrap();
    println!("one stop");
    tokio::time::sleep(2 * crate::server::SIGNAL_AGAIN).await;
    raise(Signal::SIGTERM).unwrap();
    println!("still here");
}

#[test]
fn a_second_signal_kills_the_process() {
    use std::os::unix::process::ExitStatusExt;
    let out = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "server::stop::tests::signalled_child",
            "--ignored",
            "--nocapture",
        ])
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(
        said.contains("one stop") && !said.contains("still here"),
        "{said}"
    );
    assert_eq!(out.status.signal(), Some(libc::SIGTERM), "{said}");
}
