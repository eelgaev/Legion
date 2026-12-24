//! `--tp 2` on Muse Glimmer (#1437) through the engine on the CPU: two ranks of one process,
//! each with its share of the heads and FFN rows, give the greedy output of one rank for the
//! tiny `muse-glimmer`: batched, with a warm sequence, on a second run, with a DFlash 2 drafter
//! split over the ranks, and steered by a control vector.

use futures::StreamExt;
use legion::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use legion::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent};
use legion::ggml::types;
use legion::gguf::{GgufWriter, Value};
use legion::model::core::cvec;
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

/// The output of one rank, then of two (twice) must be the same, with `spec`.
async fn ranks_match_one(path: &std::path::Path, spec: SpecConfig) {
    steered_ranks_match_one(path, spec, None).await;
}

/// The same with a control vector on every request; returns the output.
async fn steered_ranks_match_one(
    path: &std::path::Path,
    spec: SpecConfig,
    vector: Option<cvec::Options>,
) -> Vec<(String, u32)> {
    let config = |tp| LmConfig {
        control_vector: vector.clone(),
        ..config(path, tp, &spec)
    };
    let one = run_all(&load(config(1)).await).await;
    assert!(one.iter().all(|r| r.1 == MAX_TOKENS), "too short");
    let two = load(config(2)).await;
    for round in 0..2 {
        assert_eq!(one, run_all(&two).await, "round {round}");
    }
    if spec.enabled() {
        assert!(two.stats().spec.drafted > 0, "nothing drafted");
    }
    one
}

/// The split DFlash 2 drafter of a tiny Muse Glimmer.
fn dflash2(dir: &std::path::Path) -> SpecConfig {
    let draft = dir.join("dflash.gguf");
    let c = TinyDraft {
        v2: Some(TINY_V2),
        // Two shares of whole 32-value blocks.
        n_ff: 128,
        ..TinyDraft::default()
    };
    write_gguf(&draft, &c).unwrap();
    SpecConfig {
        kind: SpecKind::Dflash,
        k: 5,
        fixed: true,
        draft: Some(draft),
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn two_ranks_give_the_output_of_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("muse.gguf");
    tiny::write(&path, 11).unwrap();
    ranks_match_one(&path, SpecConfig::default()).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn two_ranks_draft_with_a_split_dflash2_drafter() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("muse.gguf");
    tiny::write(&path, 11).unwrap();
    ranks_match_one(&path, dflash2(dir.path())).await;
}

/// `--control-vector` with `--tp 2`: both ranks steer every sum alike, plain and drafting.
#[tokio::test(flavor = "multi_thread")]
async fn two_ranks_steer_as_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("muse.gguf");
    tiny::write(&path, 11).unwrap();
    let mut w = GgufWriter::new();
    w.set("general.architecture", &Value::String(cvec::ARCH.into()))
        .unwrap();
    for il in 0..tiny::N_LAYER {
        let v: Vec<u8> = (0..tiny::E as usize)
            .map(|i| (((i + il + 1) * 48) % 101) as f32 / 50.0 - 1.0)
            .flat_map(f32::to_le_bytes)
            .collect();
        w.add_tensor(&format!("direction.{il}"), types::F32, &[tiny::E], &v)
            .unwrap();
    }
    let vector = cvec::Options {
        path: dir.path().join("v.gguf"),
        scale: 0.2,
        layers: None,
        mode: None,
        default_on: true,
        override_weights: false,
    };
    w.write(&vector.path).unwrap();
    let plain = run_all(&load(config(&path, 2, &SpecConfig::default())).await).await;
    for spec in [SpecConfig::default(), dflash2(dir.path())] {
        let steered = steered_ranks_match_one(&path, spec, Some(vector.clone())).await;
        assert_ne!(steered, plain);
    }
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
        (config(&path, 4, &off), "--tp 2"),
        (gpus, "one GPU per rank"),
        (config(&path, 2, &dspark), "Muse Glimmer: dflash"),
    ] {
        let e = LmEngine::load(c).err().expect("refused").to_string();
        assert!(e.contains(want), "{e}");
    }
}
