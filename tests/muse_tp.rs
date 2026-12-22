//! `--tp 2` and `--tp 4` on Muse Glimmer (#1437) through the engine on the CPU: the ranks of one process,
//! each with its share of the heads and FFN rows, give the greedy output of one rank for the
//! tiny `muse-glimmer`: batched, with a warm sequence, on a second run, and with a DFlash 2
//! drafter split over the ranks.

use futures::StreamExt;
use legion::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use legion::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent};
use legion::model::muse::tiny;
use legion::spec::dflash::tiny::{TINY_V2, TinyDraft, write_gguf};
use legion::spec::{SpecConfig, SpecKind};
use tokio_util::sync::CancellationToken;

const MAX_TOKENS: u32 = 48;

fn config(path: &std::path::Path, tp: usize, spec: &SpecConfig) -> LmConfig {
    LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 512,
        threads: 2,
        max_seqs: 2,
        max_batch_tokens: 40,
        prefill_chunk: 16,
        ring_step: Some(16),
        use_ref: true,
        // The sliding layers in rings, as the ranks have them.
        ring_gather: true,
        tp,
        spec: spec.clone(),
        ..LmConfig::new(path, DeviceChoice::Cpu)
    }
}

fn request(prompt: &str) -> GenerateRequest {
    GenerateRequest {
        model: "tiny".into(),
        prompt: Prompt::Text(prompt.into()),
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        max_tokens: MAX_TOKENS,
        stop: vec![],
        ignore_eos: true,
        min_tokens: 0,
        thinking: None,
        template_kwargs: Default::default(),
        response_format: None,
        cancel: CancellationToken::new(),
        scheduling: Default::default(),
    }
}

/// Every prompt at once (more than `max_seqs`), then the first again (a warm sequence).
async fn run_all(engine: &LmEngine) -> Vec<(String, u32)> {
    let prompts = [
        "The quick brown fox jumps over the lazy dog. ".repeat(4),
        "0123456789".repeat(9),
        "tensor parallel".into(),
    ];
    let mut streams: Vec<_> = prompts
        .iter()
        .map(|p| engine.generate(request(p)).unwrap())
        .collect();
    let mut replies = Vec::new();
    for s in &mut streams {
        replies.push(collect(s).await);
    }
    let mut again = engine.generate(request(&prompts[0])).unwrap();
    replies.push(collect(&mut again).await);
    replies
}

async fn collect(s: &mut (impl futures::Stream<Item = TokenEvent> + Unpin)) -> (String, u32) {
    let mut text = String::new();
    loop {
        match s.next().await.expect("stream ended without Finished") {
            TokenEvent::Text(t) => text += &t,
            TokenEvent::Finished { usage, .. } => return (text, usage.completion_tokens),
            TokenEvent::Error(e) => panic!("engine error: {e}"),
            _ => {}
        }
    }
}

async fn load(c: LmConfig) -> LmEngine {
    tokio::task::spawn_blocking(move || LmEngine::load(c))
        .await
        .unwrap()
        .unwrap()
}

/// The output of one rank, then of `n` (twice) must be the same, with `spec`.
async fn ranks_match_one(path: &std::path::Path, n: usize, spec: SpecConfig) {
    let one = run_all(&load(config(path, 1, &spec)).await).await;
    assert!(one.iter().all(|r| r.1 == MAX_TOKENS), "too short");
    let many = load(config(path, n, &spec)).await;
    for round in 0..2 {
        assert_eq!(one, run_all(&many).await, "round {round}");
    }
    if spec.enabled() {
        assert!(many.stats().spec.drafted > 0, "nothing drafted");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn two_ranks_give_the_output_of_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("muse.gguf");
    tiny::write(&path, 11).unwrap();
    ranks_match_one(&path, 2, SpecConfig::default()).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn four_ranks_give_the_output_of_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("muse.gguf");
    tiny::write(&path, 11).unwrap();
    ranks_match_one(&path, 4, SpecConfig::default()).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn ranks_draft_with_a_split_dflash2_drafter() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("muse.gguf");
    tiny::write(&path, 11).unwrap();
    let draft = dir.path().join("dflash.gguf");
    let c = TinyDraft {
        v2: Some(TINY_V2),
        // Two shares of whole 32-value blocks.
        n_ff: 128,
        ..TinyDraft::default()
    };
    write_gguf(&draft, &c).unwrap();
    let spec = SpecConfig {
        kind: SpecKind::Dflash,
        k: 5,
        fixed: true,
        draft: Some(draft),
        ..Default::default()
    };
    ranks_match_one(&path, 2, spec.clone()).await;
    ranks_match_one(&path, 4, spec).await;
}

/// What the ranks cannot do yet fails at load, by name.
#[test]
fn unsupported_combinations_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("muse.gguf");
    tiny::write(&path, 11).unwrap();
    let off = SpecConfig::default();
    let dspark = SpecConfig {
        kind: SpecKind::Dspark,
        k: 3,
        draft: Some(dir.path().join("none.gguf")),
        ..Default::default()
    };
    let gpus = LmConfig {
        gpus: 2,
        ..config(&path, 2, &off)
    };
    for (c, want) in [
        (config(&path, 3, &off), "--tp 2 or 4"),
        (gpus, "one GPU per rank"),
        (config(&path, 2, &dspark), "--spec mtp|dflash"),
    ] {
        let e = LmEngine::load(c).err().expect("refused").to_string();
        assert!(e.contains(want), "{e}");
    }
}
