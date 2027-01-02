//! Tensor parallelism over machines through the engine on the CPU, ranks as threads over loopback,
//! for the tiny GLM-5.3-Flash: with a drafter that reads the target's layers on rank 0 alone
//! (`--spec dflash|dspark`) or split over both (`--tp-draft-split`), two ranks give the greedy
//! output of one under `--tp-seq-par`, `--tp-overlap` and `--tp-head-split` (#1541).

use futures::StreamExt;
use legion::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use legion::engine::{Engine, FinishReason, GenerateRequest, Prompt, SamplingParams, TokenEvent};
use legion::model::glm5next::tiny;
use legion::spec::dflash::tiny::{self as tiny_draft, TINY_V2, TinyDraft};
use legion::spec::{SpecConfig, SpecKind};
use legion::tp_net::{Overlap, TpNetConfig};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

const MAX_TOKENS: u32 = 60;

fn prompts() -> Vec<String> {
    vec![
        "The quick brown fox jumps over the lazy dog. ".repeat(4),
        "0123456789".repeat(9),
        "tensor parallel".into(),
    ]
}

fn config(path: &std::path::Path, tp_net: Option<TpNetConfig>) -> LmConfig {
    LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 512,
        threads: 1,
        max_seqs: 2,
        max_batch_tokens: 40,
        prefill_chunk: 16,
        use_ref: true,
        tp_net,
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
async fn run_all(engine: &LmEngine) -> Vec<(String, FinishReason, u32)> {
    let ps = prompts();
    let streams: Vec<_> = ps
        .iter()
        .map(|p| engine.generate(request(p)).unwrap())
        .collect();
    let mut replies = Vec::new();
    for mut s in streams {
        replies.push(collect(&mut s).await);
    }
    let mut s = engine.generate(request(&ps[0])).unwrap();
    replies.push(collect(&mut s).await);
    replies
}

async fn collect(
    s: &mut (impl futures::Stream<Item = TokenEvent> + Unpin),
) -> (String, FinishReason, u32) {
    let mut text = String::new();
    loop {
        match s.next().await.expect("stream ended without Finished") {
            TokenEvent::Text(t) => text += &t,
            TokenEvent::Finished { reason, usage, .. } => {
                return (text, reason, usage.completion_tokens);
            }
            TokenEvent::Error(e) => panic!("engine error: {e}"),
            _ => {}
        }
    }
}

fn free_ports(n: usize) -> Vec<String> {
    let ls: Vec<std::net::TcpListener> = (0..n)
        .map(|_| std::net::TcpListener::bind("127.0.0.1:0").unwrap())
        .collect();
    ls.iter()
        .map(|l| l.local_addr().unwrap().to_string())
        .collect()
}

/// A drafter that reads the target's layers `target_layers`, DFlash 2 or DSpark.
fn drafter(dir: &std::path::Path, kind: SpecKind, target_layers: Vec<usize>) -> SpecConfig {
    let path = dir.join(format!("{}-{target_layers:?}.gguf", kind.name()));
    let dspark = kind == SpecKind::Dspark;
    let c = TinyDraft {
        v2: (!dspark).then_some(TINY_V2),
        markov_rank: dspark.then_some(8),
        n_ff: 128,
        target_layers,
        ..TinyDraft::default()
    };
    tiny_draft::write_gguf(&path, &c).unwrap();
    SpecConfig {
        kind,
        k: 3,
        fixed: true,
        draft: Some(path),
        ..Default::default()
    }
}

/// Both ranks' loads, rank 1's on a thread of its own: it serves rank 0 until that disconnects.
async fn load_both(
    cfg: impl Fn(usize) -> LmConfig,
) -> (
    Result<LmEngine, String>,
    std::thread::JoinHandle<Option<String>>,
) {
    let c = cfg(1);
    let follower = std::thread::spawn(move || LmEngine::load(c).err().map(|e| e.to_string()));
    let c = cfg(0);
    let lead = tokio::task::spawn_blocking(move || LmEngine::load(c))
        .await
        .unwrap();
    (lead.map_err(|e| e.to_string()), follower)
}

/// Rank 0's steps gather every layer its drafter reads from both ranks' shares of the tokens:
/// rank 1, without the drafter, has to take part, or rank 0 waits for it (#1541). Layers below
/// the last, and the last one among them.
#[tokio::test(flavor = "multi_thread")]
async fn two_ranks_draft_from_gathered_layers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("glm.gguf");
    tiny::write(&path, 11).unwrap();
    // The tiny prompt steps' micro-batches are a few tokens.
    legion::tp_net::micro::set_min_cols(1);
    for (kind, layers, draft_split) in [
        (SpecKind::Dspark, vec![0, 2], false),
        (SpecKind::Dspark, vec![1, 3], false),
        (SpecKind::Dflash, vec![0, 2], false),
        (SpecKind::Dflash, vec![1, 3], false),
        (SpecKind::Dflash, vec![1, 3], true),
    ] {
        let spec = drafter(dir.path(), kind, layers.clone());
        let config = |tp_net| LmConfig {
            spec: spec.clone(),
            ..config(&path, tp_net)
        };
        let one = run_all(&LmEngine::load(config(None)).unwrap()).await;
        assert!(one.iter().all(|r| r.2 == MAX_TOKENS), "too short");
        for (seq_par, overlap, head_split) in [
            (0, Overlap::Off, false),
            (4, Overlap::Off, false),
            (4, Overlap::Mixers, true),
        ] {
            let peers = free_ports(2);
            let (lead, follower) = load_both(|rank| {
                config(Some(TpNetConfig {
                    rank,
                    peers: peers.clone(),
                    timeout: Duration::from_secs(20),
                    seq_par,
                    overlap,
                    head_split,
                    draft_split,
                    ..Default::default()
                }))
            })
            .await;
            let lead = lead.unwrap();
            let what = format!(
                "{} of {layers:?}, split {draft_split}, seq-par {seq_par}, {overlap:?}",
                kind.name()
            );
            assert_eq!(run_all(&lead).await, one, "{what}");
            assert!(lead.stats().spec.drafted > 0, "{what}: nothing drafted");
            drop(lead);
            let e = follower.join().unwrap().expect("rank 1 stops with rank 0");
            assert!(e.contains("rank 0 disconnected"), "{what}: {e}");
        }
    }
}

/// A control vector for every layer of the tiny model.
fn vector(path: &std::path::Path) {
    use legion::gguf::{GgufWriter, Value};
    let mut w = GgufWriter::new();
    let arch = Value::String("controlvector".into());
    w.set("general.architecture", &arch).unwrap();
    for il in 0..tiny::N_LAYER {
        let v: Vec<u8> = (0..tiny::E as usize)
            .flat_map(|i| (((i + il + 1) * 48 % 101) as f32 / 50.0 - 1.0).to_le_bytes())
            .collect();
        let name = format!("direction.{il}");
        w.add_tensor(&name, legion::ggml::types::F32, &[tiny::E], &v)
            .unwrap();
    }
    w.write(path).unwrap();
}

/// [`request`] steered by `factor`.
fn steered_request(prompt: &str, factor: f64) -> GenerateRequest {
    let mut r = request(prompt);
    r.template_kwargs
        .insert(legion::engine::CONTROL_VECTOR_KWARG.into(), factor.into());
    r
}

/// A control vector over machines: off, on and a negative factor in shared steps give one rank's
/// text, with all-reduces, with `--tp-seq-par` (each rank steers its share of the tokens by their
/// own factors), with `--tp-overlap` (which steered steps leave out), both modes of a vector,
/// and with a drafter that reads the steered layers, whole or split.
#[tokio::test(flavor = "multi_thread")]
async fn two_ranks_steer_as_one() {
    use legion::model::core::cvec::{Mode, Options};
    let dir = tempfile::tempdir().unwrap();
    let (path, v) = (dir.path().join("glm.gguf"), dir.path().join("v.gguf"));
    tiny::write(&path, 11).unwrap();
    vector(&v);
    legion::tp_net::micro::set_min_cols(1);
    let dflash = drafter(dir.path(), SpecKind::Dflash, vec![1, 3]);
    for (mode, scale, spec) in [
        (Mode::Add, 0.2, SpecConfig::default()),
        (Mode::Project, 0.02, SpecConfig::default()),
        (Mode::Add, 0.2, dflash),
    ] {
        let drafts = spec.draft.is_some();
        let steered = |tp_net| LmConfig {
            control_vector: Some(Options {
                path: v.clone(),
                scale,
                layers: None,
                mode: Some(mode),
                default_on: false,
                override_weights: false,
            }),
            max_seqs: 4,
            spec: spec.clone(),
            ..config(&path, tp_net)
        };
        let run = async |e: &LmEngine| {
            let p = &prompts()[0];
            let mut streams: Vec<_> = [0.0, 1.0, -0.7, 0.0]
                .into_iter()
                .map(|f| e.generate(steered_request(p, f)).unwrap())
                .collect();
            let mut out = Vec::new();
            for s in &mut streams {
                out.push(collect(s).await.0);
            }
            out
        };
        let one = run(&LmEngine::load(steered(None)).unwrap()).await;
        assert!(one[0] == one[3], "{mode:?}: the plain replies differ");
        assert!(one[0] != one[1] && one[1] != one[2], "{mode:?}: no effect");
        for (seq_par, overlap, split) in [
            (0, Overlap::Off, false),
            (4, Overlap::Off, false),
            (4, Overlap::Mixers, true),
        ] {
            let peers = free_ports(2);
            let (lead, follower) = load_both(|rank| {
                steered(Some(TpNetConfig {
                    rank,
                    peers: peers.clone(),
                    timeout: Duration::from_secs(60),
                    seq_par,
                    overlap,
                    head_split: split,
                    draft_split: split && drafts,
                    ..Default::default()
                }))
            })
            .await;
            let lead = lead.unwrap();
            let what = format!("{mode:?}, drafts {drafts}, seq-par {seq_par}, {overlap:?}");
            assert_eq!(run(&lead).await, one, "{what}");
            assert_eq!(lead.stats().spec.drafted > 0, drafts, "{what}");
            drop(lead);
            let e = follower.join().unwrap().expect("rank 1 stops with rank 0");
            assert!(e.contains("rank 0 disconnected"), "{what}: {e}");
        }
    }
}

/// Ranks given drafters that read other layers do not start: their steps would differ.
#[tokio::test(flavor = "multi_thread")]
async fn ranks_with_drafters_of_other_layers_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("glm.gguf");
    tiny::write(&path, 11).unwrap();
    let peers = free_ports(2);
    let (lead, follower) = load_both(|rank| LmConfig {
        spec: drafter(dir.path(), SpecKind::Dspark, vec![rank, 2]),
        ..config(
            &path,
            Some(TpNetConfig {
                rank,
                peers: peers.clone(),
                timeout: Duration::from_secs(20),
                ..Default::default()
            }),
        )
    })
    .await;
    let e = lead.err().expect("refused");
    assert!(e.contains("--spec-draft"), "{e}");
    assert!(e.contains("[0, 2]") && e.contains("[1, 2]"), "{e}");
    follower.join().unwrap();
}
