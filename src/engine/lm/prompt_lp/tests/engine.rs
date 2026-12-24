//! Prompt log probabilities through the whole engine on the tiny NemoChonk (CPU).

use std::path::Path;
use std::sync::atomic::Ordering;

use futures::StreamExt;
use tokio_util::sync::CancellationToken;

use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use crate::engine::{
    Engine, GenerateRequest, Prompt, PromptLogprobs, PromptTokenLogprob, SamplingParams, TokenEvent,
};
use crate::model::core::FAIL_TAIL_ROWS;
use crate::model::nemochonk::tiny;

fn engine(model: &Path, chunk: usize) -> LmEngine {
    LmEngine::load(LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 1024,
        threads: 2,
        max_seqs: 2,
        use_ref: true,
        prefill_chunk: chunk,
        // A prompt is one step, whatever ran before it.
        prefix_cache_states: 0,
        ..LmConfig::new(model, DeviceChoice::Cpu)
    })
    .unwrap()
}

/// The reply and the prompt's scores, or the request's error.
async fn ask(
    e: &LmEngine,
    prompt: &str,
    last: Option<u32>,
) -> Result<(String, Vec<PromptTokenLogprob>), String> {
    let mut s = e
        .generate(GenerateRequest {
            model: "tiny".into(),
            prompt: Prompt::Text(prompt.into()),
            sampling: SamplingParams {
                temperature: 0.0,
                prompt_logprobs: last.map(|last| PromptLogprobs { last, top: 3 }),
                ..Default::default()
            },
            max_tokens: 24,
            stop: vec![],
            ignore_eos: true,
            min_tokens: 0,
            thinking: None,
            template_kwargs: Default::default(),
            response_format: None,
            cancel: CancellationToken::new(),
            scheduling: Default::default(),
        })
        .unwrap();
    let (mut text, mut scores) = (String::new(), Vec::new());
    loop {
        match s.next().await.expect("an end") {
            TokenEvent::Text(t) => text += &t,
            TokenEvent::PromptLogprobs(l) => scores.extend(l),
            TokenEvent::Finished { .. } => return Ok((text, scores)),
            TokenEvent::Error(e) => return Err(e.to_string()),
            _ => {}
        }
    }
}

/// Scores of a tail computed after the step are those of tails short enough for its graph, every
/// position once and in order, and the reply is the one without scores.
#[tokio::test(flavor = "multi_thread")]
async fn a_long_tail_scores_as_short_ones() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let p = "Pack my box with five dozen liquor jugs. ".repeat(8);
    let (plain, none) = ask(&engine(&model, 512), &p, None).await.unwrap();
    assert!(none.is_empty());
    let (text, long) = ask(&engine(&model, 512), &p, Some(200)).await.unwrap();
    assert_eq!(text, plain);
    let (_, short) = ask(&engine(&model, 32), &p, Some(200)).await.unwrap();
    assert_eq!((long.len(), short.len()), (200, 200));
    for (i, (a, b)) in long.iter().zip(&short).enumerate() {
        assert_eq!((a.pos, a.token), (b.pos, b.token));
        assert_eq!(a.pos, long[0].pos + i as u32);
        assert_eq!(a.top.len(), 3);
        assert!((a.logprob - b.logprob).abs() < 1e-3, "position {}", a.pos);
    }
}

/// A tail that finds no memory ends its own request with the error; the one beside it and those
/// after it are answered.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_tail_is_its_requests_own() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let e = engine(&model, 512);
    let (p, q) = ("Sphinx of black quartz. ".repeat(8), "How vexingly quick. ");
    let (plain, _) = ask(&e, q, None).await.unwrap();
    // 97 scored tokens and the row of the first output token: no other test has 98 rows.
    FAIL_TAIL_ROWS.store(98, Ordering::Relaxed);
    let (scored, other) = tokio::join!(ask(&e, &p, Some(97)), ask(&e, q, None));
    let error = scored.unwrap_err();
    assert!(error.contains("log probabilities"), "{error}");
    assert_eq!(other.unwrap().0, plain);
    FAIL_TAIL_ROWS.store(0, Ordering::Relaxed);
    assert_eq!(ask(&e, &p, Some(97)).await.unwrap().1.len(), 97);
}
