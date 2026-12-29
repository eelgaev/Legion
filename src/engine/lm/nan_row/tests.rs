//! A poisoned row through the whole engine, on the tiny NemoChonk (recurrent layers and
//! attention) on the CPU.

use std::path::Path;

use futures::StreamExt;
use tokio_util::sync::CancellationToken;

use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use crate::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent, TokenStream};
use crate::model::nemochonk::tiny;
use crate::spec::{SpecConfig, SpecKind};

fn config(model: &Path) -> LmConfig {
    LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 1024,
        kv_cache_tokens: Some(4096),
        threads: 1,
        max_seqs: 2,
        use_ref: true,
        ..LmConfig::new(model, DeviceChoice::Cpu)
    }
}

fn start(e: &LmEngine, prompt: &str, sampling: &SamplingParams) -> TokenStream {
    e.generate(GenerateRequest {
        model: "tiny".into(),
        prompt: Prompt::Text(prompt.into()),
        sampling: sampling.clone(),
        max_tokens: 40,
        stop: vec![],
        ignore_eos: true,
        min_tokens: 0,
        thinking: None,
        template_kwargs: Default::default(),
        response_format: None,
        cancel: CancellationToken::new(),
        scheduling: Default::default(),
    })
    .unwrap()
}

/// How a reply ended: its text, with the prompt tokens from the cache or the error.
async fn end(mut s: TokenStream) -> (String, Result<u32, String>) {
    let mut text = String::new();
    loop {
        let next = tokio::time::timeout(std::time::Duration::from_secs(120), s.next());
        match next.await.expect("no answer").expect("an end") {
            TokenEvent::Text(t) => text.push_str(&t),
            TokenEvent::Finished { usage, .. } => return (text, Ok(usage.cached_tokens)),
            TokenEvent::Error(e) => {
                assert!(s.next().await.is_none(), "nothing after the error");
                return (text, Err(e.to_string()));
            }
            _ => {}
        }
    }
}

/// `n` tokens (the tokenizer's are bytes) no two `tag`s share a start of.
fn text(tag: char, n: usize) -> String {
    let s: String = (0..).map(|i| format!("{tag}{i} ")).take(n).collect();
    s[..n].into()
}

/// Two requests at once, one poisoned after `at` tokens: it ends with the error and what it said
/// before, the other says what it says alone, and the first one sent again reads nothing from the
/// cache and gives a healthy engine's reply.
async fn one_of_two(cfg: &LmConfig, sampling: &SamplingParams, what: &str) {
    let (bad, good) = (text('a', 200), text('b', 150));
    let healthy = LmEngine::load(cfg.clone()).unwrap();
    let (bad_text, _) = end(start(&healthy, &bad, sampling)).await;
    let (good_text, _) = end(start(&healthy, &good, sampling)).await;
    drop(healthy);
    // On the prompt's last row, and inside the reply.
    for at in [200, 217] {
        let e = LmEngine::load(cfg.clone()).unwrap();
        *e.faults().nan_after.lock().unwrap() = Some((200, at));
        let (a, b) = (start(&e, &bad, sampling), start(&e, &good, sampling));
        let ((said, error), (other, finished)) = tokio::join!(end(a), end(b));
        let error = error.expect_err(what);
        assert!(error.contains("NaN"), "{what}, {at}: {error}");
        assert!(error.contains(&format!("after {at} tokens")), "{error}");
        assert!(bad_text.starts_with(&said), "{what}, {at}: {said:?}");
        assert_eq!(said.is_empty(), at == 200, "{what}, {at}: {said:?}");
        assert_eq!(
            (other, finished),
            (good_text.clone(), Ok(0)),
            "{what}, {at}"
        );
        assert!(e.stopped().is_none());

        *e.faults().nan_after.lock().unwrap() = None;
        let again = end(start(&e, &bad, sampling)).await;
        assert_eq!(again, (bad_text.clone(), Ok(0)), "{what}, {at}: again");
    }
}

fn greedy() -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        ..Default::default()
    }
}

fn sampled() -> SamplingParams {
    SamplingParams {
        temperature: 0.8,
        seed: Some(3),
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_nan_row_ends_its_own_request() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let cfg = config(&model);
    one_of_two(&cfg, &greedy(), "greedy").await;
    one_of_two(&cfg, &sampled(), "sampled").await;
    let logprobs = SamplingParams {
        logprobs: Some(3),
        ..greedy()
    };
    one_of_two(&cfg, &logprobs, "log probabilities").await;
    let ranks = LmConfig { tp: 2, ..cfg };
    one_of_two(&ranks, &greedy(), "two ranks").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_nan_verify_row_ends_its_own_request() {
    let dir = tempfile::tempdir().unwrap();
    let (model, head) = (dir.path().join("m.gguf"), dir.path().join("mtp.gguf"));
    tiny::write_with_mtp(&model, &head, 5, 4096).unwrap();
    let cfg = LmConfig {
        spec: SpecConfig {
            kind: SpecKind::Mtp,
            draft: Some(head),
            k: 2,
            fixed: true,
            ..Default::default()
        },
        ..config(&model)
    };
    one_of_two(&cfg, &greedy(), "greedy").await;
}

/// A chat's earlier turn goes with it, but not a start another prompt was read over.
#[tokio::test(flavor = "multi_thread")]
async fn what_others_share_stays_cached() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let e = LmEngine::load(config(&model)).unwrap();
    let system = text('s', 256);
    let ask = async |tail: String| {
        end(start(&e, &format!("{system}{tail}"), &greedy()))
            .await
            .1
    };
    ask(text('a', 130)).await.unwrap();
    let shared = ask(text('b', 140)).await.unwrap();
    let third = ask(text('c', 150)).await.unwrap();
    // Poisoned in its reply.
    *e.faults().nan_after.lock().unwrap() = Some((256 + 170, 256 + 175));
    let turn = format!("{} And then? {}", text('b', 140), text('x', 19));
    assert_eq!(turn.len(), 170);
    ask(turn.clone()).await.unwrap_err();
    *e.faults().nan_after.lock().unwrap() = None;
    // The turn before it is gone; the start `a` and `c` also have is as good as before.
    let again = ask(turn).await.unwrap();
    assert!(again <= 256, "{again} tokens from the poisoned chat");
    assert!(again >= third.min(shared), "{again} of {third}");
    assert!(ask(text('c', 150)).await.unwrap() >= third);
}
