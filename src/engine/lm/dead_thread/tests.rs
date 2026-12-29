use std::sync::atomic::Ordering;

use futures::StreamExt;

use super::*;
use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use crate::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenStream};

fn ask(e: &LmEngine, prompt: &str) -> Result<TokenStream, crate::engine::EngineError> {
    e.generate(GenerateRequest {
        model: "tiny".into(),
        prompt: Prompt::Text(prompt.into()),
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        max_tokens: 200,
        stop: vec![],
        ignore_eos: true,
        min_tokens: 0,
        thinking: None,
        template_kwargs: Default::default(),
        response_format: None,
        cancel: Default::default(),
        scheduling: Default::default(),
    })
}

/// The error a reply ends with.
async fn error(mut s: TokenStream) -> String {
    loop {
        let next = tokio::time::timeout(std::time::Duration::from_secs(120), s.next());
        match next.await.expect("no answer").expect("an end") {
            TokenEvent::Error(e) => {
                assert!(s.next().await.is_none(), "one end");
                return e.to_string();
            }
            TokenEvent::Finished { .. } => panic!("finished"),
            _ => {}
        }
    }
}

/// A panic of the worker thread ends the running requests and the queued ones with an error, the
/// engine says why it stopped, and takes no more. With the text on the worker and on its own thread.
#[tokio::test(flavor = "multi_thread")]
async fn a_panic_ends_every_request_and_the_engine() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    crate::model::nemochonk::tiny::write(&model, 5, 4096).unwrap();
    for stream_thread_seqs in [0, 1] {
        let e = LmEngine::load(LmConfig {
            model_name: Some("tiny".into()),
            ctx_size: 512,
            threads: 1,
            max_seqs: 1,
            stream_thread_seqs,
            ..LmConfig::new(&model, DeviceChoice::Cpu)
        })
        .unwrap();
        assert_eq!(e.stopped(), None);
        // One runs (its first step does not end before `go` drops), one waits for its slot.
        let (go, hold) = std::sync::mpsc::channel();
        *e.faults().hold.lock().unwrap() = Some(hold);
        let mut running = ask(&e, "running").unwrap();
        running.next().await.unwrap();
        let queued = ask(&e, "queued").unwrap();
        e.faults().panic.store(true, Ordering::Release);
        drop(go);
        for s in [running, queued] {
            let why = error(s).await;
            assert!(why.contains("the request was not finished"), "{why}");
        }
        while e.stopped().is_none() {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let why = e.stopped().unwrap();
        assert_eq!(why, "the model thread panicked: broken by the test");
        // The worker's end may take a moment after its reason.
        match ask(&e, "late") {
            Ok(s) => assert!(error(s).await.contains("not finished")),
            Err(e) => assert!(e.to_string().contains("stopped"), "{e}"),
        }
    }
}
