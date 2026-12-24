//! Saved states behind a whole engine, on the tiny NemoChonk (recurrent DeltaProduct layers and
//! attention) on the CPU: a resumed turn's log probabilities are a full read's, bit for bit.

use std::path::Path;

use futures::StreamExt;
use tokio_util::sync::CancellationToken;

use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use crate::engine::{
    Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent, TokenLogprob, TokenStream,
};
use crate::model::nemochonk::tiny;

fn engine(model: &Path) -> LmEngine {
    LmEngine::load(LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 1024,
        threads: 2,
        max_seqs: 2,
        use_ref: true,
        ..LmConfig::new(model, DeviceChoice::Cpu)
    })
    .unwrap()
}

fn start(e: &LmEngine, prompt: &str, max_tokens: u32) -> TokenStream {
    e.generate(GenerateRequest {
        model: "tiny".into(),
        prompt: Prompt::Text(prompt.into()),
        sampling: SamplingParams {
            temperature: 0.0,
            logprobs: Some(20),
            ..Default::default()
        },
        max_tokens,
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

/// The reply's log probabilities and how many prompt tokens came from the cache.
async fn finish(mut s: TokenStream) -> (Vec<TokenLogprob>, u32) {
    let mut out = Vec::new();
    loop {
        // An engine that waits for blocks nobody will free never answers.
        let next = tokio::time::timeout(std::time::Duration::from_secs(120), s.next());
        match next.await.expect("no answer").expect("a finish") {
            TokenEvent::Logprobs(l) => out.extend(l),
            TokenEvent::Finished { usage, .. } => return (out, usage.cached_tokens),
            TokenEvent::Error(e) => panic!("{e}"),
            _ => {}
        }
    }
}

async fn ask(e: &LmEngine, prompt: &str, max_tokens: u32) -> (Vec<TokenLogprob>, u32) {
    finish(start(e, prompt, max_tokens)).await
}

/// `n` tokens (the tokenizer's are bytes) no two `tag`s share a start of.
fn text(tag: char, n: usize) -> String {
    let s: String = (0..).map(|i| format!("{tag}{i} ")).take(n).collect();
    s[..n].into()
}

/// A follow-up so short that it ends in the KV block the last turn ended in resumes inside that
/// block. The resume was moved back to the block's start, but not the recurrent state, which
/// then took the tokens between twice: another reply than a full read's.
#[tokio::test(flavor = "multi_thread")]
async fn a_short_follow_up_resumes_inside_a_block() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let e = engine(&model);
    let chat = text('a', 300);
    ask(&e, &chat, 1).await;
    let next = format!("{chat} And then?");
    let (got, cached) = ask(&e, &next, 24).await;
    let (cold, _) = ask(&engine(&model), &next, 24).await;
    assert_eq!(got, cold, "resumed at {cached}");
    assert_eq!(cached, 300);
}
