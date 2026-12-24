//! `--tp 2` on a Qwen3.8-Flash-Next safetensors checkpoint through the engine on the CPU (#1467).

use super::*;
use futures::StreamExt;
use legion::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use legion::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent};

/// The log probabilities of the greedy reply to each of two prompts sent together.
async fn scores(cfg: &LmConfig) -> Vec<Vec<f32>> {
    let cfg = cfg.clone();
    let engine = tokio::task::spawn_blocking(move || LmEngine::load(cfg))
        .await
        .unwrap()
        .unwrap();
    let streams = ["ababbaab", "bbaabab"].map(|p| {
        engine
            .generate(GenerateRequest {
                model: "tiny".into(),
                prompt: Prompt::Text(p.repeat(4)),
                sampling: SamplingParams {
                    temperature: 0.,
                    logprobs: Some(0),
                    ..Default::default()
                },
                max_tokens: 12,
                stop: vec![],
                ignore_eos: true,
                min_tokens: 0,
                thinking: None,
                template_kwargs: Default::default(),
                response_format: None,
                cancel: Default::default(),
                scheduling: Default::default(),
            })
            .unwrap()
    });
    let mut all = Vec::new();
    for mut s in streams {
        let mut row = Vec::new();
        loop {
            match s.next().await.unwrap() {
                TokenEvent::Logprobs(rows) => row.extend(rows.iter().map(|r| r.logprob as f32)),
                TokenEvent::Finished { .. } => break,
                TokenEvent::Error(e) => panic!("{e}"),
                _ => {}
            }
        }
        assert_eq!(row.len(), 12);
        all.push(row);
    }
    all
}

#[tokio::test(flavor = "multi_thread")]
async fn a_checkpoint_runs_on_a_local_pair() {
    let dir = tempfile::tempdir().unwrap();
    // Experts of 128 rows: half of one is still a whole NVFP4 block of columns.
    checkpoint_split::<128>(dir.path(), SHUFFLED, true, None);
    let mut cfg = LmConfig {
        model_name: Some("tiny".into()),
        max_seqs: 2,
        ctx_size: 128,
        threads: 1,
        use_ref: true,
        prefill_chunk: 16,
        max_batch_tokens: 32,
        ..LmConfig::new(dir.path(), DeviceChoice::Cpu)
    };
    let one = scores(&cfg).await;
    cfg.tp = 2;
    let two = scores(&cfg).await;
    assert_eq!(two, scores(&cfg).await, "the pair repeats itself");
    // The sums round in another order, so later tokens may differ; the first ones cannot by much.
    for (a, b) in one.iter().zip(&two) {
        assert!((a[0] - b[0]).abs() < 0.05, "{a:?} against {b:?}");
    }
}
