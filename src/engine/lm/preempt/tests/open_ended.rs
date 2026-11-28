//! Requests without a limit through the whole engine (#1529), under `reserve`, on a tiny model
//! with random weights and the CPU reference kernels.

use futures::StreamExt;

use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use crate::engine::{
    Engine, GenerateRequest, Prompt, REST_OF_CONTEXT, SamplingParams, TokenEvent, Usage,
};
use crate::model::qwen35::tiny::{self, TinyConfig};
use crate::spec::{SpecConfig, SpecKind};

const CTX: usize = 256;

fn load(dir: &std::path::Path, spec: SpecConfig, kv_tokens: usize) -> LmEngine {
    load_groups(dir, spec, kv_tokens, 0)
}

/// With `groups` above 1: two stages and that many decoding groups in flight.
fn load_groups(
    dir: &std::path::Path,
    spec: SpecConfig,
    kv_tokens: usize,
    groups: usize,
) -> LmEngine {
    let path = dir.join("tiny.gguf");
    let cfg = TinyConfig {
        seed: 7,
        mtp: true,
        ..Default::default()
    };
    tiny::write(&path, &cfg).unwrap();
    LmEngine::load(LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: CTX,
        threads: 1,
        max_seqs: 4,
        use_ref: true,
        spec,
        kv_cache_tokens: Some(kv_tokens),
        layer_split: if groups > 1 { vec![1] } else { vec![] },
        pipeline_groups: groups,
        ..LmConfig::new(path, DeviceChoice::Cpu)
    })
    .unwrap()
}

fn mtp() -> SpecConfig {
    SpecConfig {
        kind: SpecKind::Mtp,
        k: 3,
        fixed: true,
        ..Default::default()
    }
}

/// Greedy, never stopping by itself: the reply ends at its limit.
async fn run(e: &LmEngine, prompt: &str, max_tokens: u32) -> (String, Usage) {
    let mut s = e
        .generate(GenerateRequest {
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
            response_format: None,
            template_kwargs: Default::default(),
            cancel: Default::default(),
            scheduling: Default::default(),
        })
        .unwrap();
    let mut text = String::new();
    loop {
        match s.next().await.expect("a finish") {
            TokenEvent::Text(t) => text += &t,
            TokenEvent::Finished { usage, .. } => return (text, usage),
            TokenEvent::Error(e) => panic!("{e}"),
            _ => {}
        }
    }
}

const PROMPTS: [&str; 4] = ["the lazy dog", "a quick fox", "one red hen", "my old cat"];

/// More replies than the pool holds, each growing past what it reserved to the end of the
/// context: some are preempted, and every one ends with the text it has alone.
#[tokio::test(flavor = "multi_thread")]
async fn replies_grow_to_the_end_of_the_context() {
    for spec in [SpecConfig::default(), mtp()] {
        let dir = tempfile::tempdir().unwrap();
        let mut alone = Vec::new();
        {
            let e = load(dir.path(), spec.clone(), 8 * CTX);
            for p in PROMPTS {
                let (text, usage) = run(&e, p, REST_OF_CONTEXT).await;
                let all = usage.prompt_tokens + usage.completion_tokens;
                assert!(all as usize >= CTX, "{all} tokens of {CTX}");
                alone.push(text);
            }
            assert_eq!(e.stats().preemptions, 0);
        }
        let e = load(dir.path(), spec, 2 * CTX);
        let all = PROMPTS.map(|p| run(&e, p, REST_OF_CONTEXT));
        let together = futures::future::join_all(all).await;
        assert!(e.stats().preemptions > 0, "nothing was preempted");
        for ((text, _), alone) in together.iter().zip(&alone) {
            assert_eq!(text, alone);
        }
    }
}

/// One reply at a time, each as long as the pool: what a finished chat left in the cache, its
/// saved state's partly filled last block too, makes room without a pause.
#[tokio::test(flavor = "multi_thread")]
async fn a_reply_alone_is_never_preempted() {
    for spec in [SpecConfig::default(), mtp()] {
        let dir = tempfile::tempdir().unwrap();
        let e = load(dir.path(), spec, CTX);
        for p in PROMPTS {
            run(&e, p, REST_OF_CONTEXT).await;
            assert_eq!(e.stats().preemptions, 0, "after {p:?}");
        }
    }
}

/// Replies with a limit hold their whole reservation as before: they are never preempted, also
/// not for the growth of one without a limit beside them, which finishes too.
#[tokio::test(flavor = "multi_thread")]
async fn replies_with_a_limit_keep_their_reservation() {
    let dir = tempfile::tempdir().unwrap();
    let e = load(dir.path(), SpecConfig::default(), 2 * CTX);
    let limited = PROMPTS.map(|p| run(&e, p, 200));
    for (_, usage) in futures::future::join_all(limited).await {
        assert_eq!(usage.completion_tokens, 200);
    }
    assert_eq!(e.stats().preemptions, 0);
    let mixed = (PROMPTS.iter().enumerate())
        .map(|(i, p)| run(&e, p, if i == 0 { REST_OF_CONTEXT } else { 200 }));
    let replies = futures::future::join_all(mixed).await;
    assert!(replies[0].1.completion_tokens > 200);
    for (_, usage) in &replies[1..] {
        assert_eq!(usage.completion_tokens, 200);
    }
}

/// With decoding groups in flight a reply without a limit grows too, instead of reserving the
/// whole context: in a pool of two contexts all four run at once, and where it runs short the
/// groups drain, one is preempted, and every reply ends with the text it has alone.
#[tokio::test(flavor = "multi_thread")]
async fn replies_grow_in_groups_in_flight() {
    for spec in [SpecConfig::default(), mtp()] {
        let dir = tempfile::tempdir().unwrap();
        let mut alone = Vec::new();
        {
            let e = load_groups(dir.path(), spec.clone(), 8 * CTX, 2);
            for p in PROMPTS {
                alone.push(run(&e, p, REST_OF_CONTEXT).await.0);
            }
            let all = PROMPTS.map(|p| run(&e, p, REST_OF_CONTEXT));
            for ((text, _), alone) in futures::future::join_all(all).await.iter().zip(&alone) {
                assert_eq!(text, alone);
            }
            assert_eq!(e.stats().preemptions, 0);
        }
        let e = load_groups(dir.path(), spec, 2 * CTX, 2);
        let all = PROMPTS.map(|p| run(&e, p, REST_OF_CONTEXT));
        let together = futures::future::join_all(all).await;
        assert!(e.stats().preemptions > 0, "they ran one after another");
        for ((text, _), alone) in together.iter().zip(&alone) {
            assert_eq!(text, alone);
        }
    }
}
