//! `--tp 2 --gpus 4` (#1438) through the engine on the CPU: two ranks with two stages each, wherever
//! the layers are split, give the greedy output of one rank on one stage for the tiny `qwen4exp`:
//! plain, drafting with a split MTP head, from the prefix cache, steered, and with prompt steps
//! shared out by tokens. The layouts and what is refused, too.

use super::super::super::layout::Layout;
use super::super::super::{LongPrompts, TpPrefill};
use super::super::*;
use crate::engine::{
    Engine, GenerateRequest, Prompt, PromptLogprobs, PromptTokenLogprob, SamplingParams, TokenEvent,
};
use crate::ggml::types;
use crate::gguf::{GgufFile, GgufWriter, Value};
use crate::model::core::cvec;
use crate::model::core::pair::sum::watch;
use crate::model::qwen4::tiny;
use crate::residency::{ExpertMode, ResidencyConfig};
use crate::spec::{SpecConfig, SpecKind};
use futures::StreamExt;
use tokio_util::sync::CancellationToken;

const MAX_TOKENS: u32 = 16;

/// One rank and stage, or with `split` two ranks whose second stages start at that layer.
fn config(path: &std::path::Path, split: Option<usize>) -> LmConfig {
    LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 768,
        // Two ranks with two stages: no more threads that spin while they wait.
        threads: 1,
        max_seqs: 3,
        max_batch_tokens: 96,
        prefill_chunk: 48,
        // Prompts go through the stages in pieces.
        pipeline_micro: 16,
        use_ref: true,
        tp: if split.is_some() { 2 } else { 1 },
        gpus: if split.is_some() { 4 } else { 1 },
        layer_split: split.into_iter().collect(),
        ..LmConfig::new(path, DeviceChoice::Cpu)
    }
}

/// The tiny model in `dir`, and its MTP head as a drafter of fixed or moving depth.
fn models(dir: &std::path::Path) -> (std::path::PathBuf, impl Fn(bool) -> SpecConfig + use<>) {
    let (path, mtp) = (dir.join("q4.gguf"), dir.join("mtp.gguf"));
    tiny::write_tp(&path, Some(&mtp), 11).unwrap();
    let spec = move |fixed| SpecConfig {
        kind: SpecKind::Mtp,
        k: 3,
        fixed,
        p_min: 0.0,
        draft: Some(mtp.clone()),
        ..Default::default()
    };
    (path, spec)
}

fn vector(dir: &std::path::Path) -> cvec::Options {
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
    let path = dir.join("v.gguf");
    w.write(&path).unwrap();
    cvec::Options {
        path,
        scale: 0.2,
        layers: None,
        mode: Some(cvec::Mode::Add),
        default_on: false,
        override_weights: false,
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

/// A request's text, prompt log probabilities and prompt tokens read from the cache.
type Answer = (String, Vec<PromptTokenLogprob>, u32);

async fn answer(engine: &LmEngine, r: GenerateRequest) -> Answer {
    let mut s = engine.generate(r).unwrap();
    let (mut text, mut scored) = (String::new(), Vec::new());
    loop {
        match s.next().await.expect("stream ended without Finished") {
            TokenEvent::Text(t) => text += &t,
            TokenEvent::PromptLogprobs(p) => scored.extend(p),
            TokenEvent::Finished { usage, .. } => {
                assert_eq!(usage.completion_tokens, MAX_TOKENS);
                return (text, scored, usage.cached_tokens);
            }
            TokenEvent::Error(e) => panic!("engine error: {e}"),
            _ => {}
        }
    }
}

const LONG: &str = "The quick brown fox jumps over the lazy dog. ";

/// Several users at once (one more than there is room for), then one again and one that goes on from
/// it: both start from the prefix cache.
async fn texts(engine: &LmEngine) -> Vec<String> {
    let prompts = [
        LONG.repeat(5),
        "0123456789".repeat(7),
        "two pairs".into(),
        LONG.repeat(3) + "And back.",
    ];
    let all = prompts.iter().map(|p| answer(engine, request(p)));
    let mut out: Vec<String> = (futures::future::join_all(all).await.into_iter())
        .map(|a| a.0)
        .collect();
    let more = LONG.repeat(5) + &out[0] + " And then?";
    for p in [&prompts[0], &more] {
        let (text, _, cached) = answer(engine, request(p)).await;
        assert!(cached > 0, "nothing came from the prefix cache");
        out.push(text);
    }
    out
}

/// Loads `c`; one that takes minutes hangs, which its own thread does not keep the test from saying.
async fn load(c: LmConfig) -> LmEngine {
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        let _ = tx.send(LmEngine::load(c));
    });
    let limit = std::time::Duration::from_secs(180);
    match tokio::time::timeout(limit, rx).await {
        Ok(engine) => engine.expect("the load panicked").unwrap(),
        Err(_) => panic!("STUCK: the load was not done after {limit:?}"),
    }
}

/// `run` on `engine`, which is given back; ranks that no longer get on fail the test, saying where
/// they wait ([`watch`]), instead of hanging it.
async fn watched<T>(engine: LmEngine, run: impl AsyncFnOnce(&LmEngine) -> T) -> (LmEngine, T) {
    use std::sync::atomic::{AtomicBool, Ordering};
    let sum = (engine.pair.as_ref()).and_then(|p| p.upgrade());
    let done = Arc::new(AtomicBool::new(false));
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::spawn({
        let done = done.clone();
        move || {
            if let Err(e) = watch::wait(sum.as_deref(), || done.load(Ordering::Acquire)) {
                let _ = tx.send(e);
            }
        }
    });
    // Not dropped after a failure: that would wait for the ranks.
    let engine = std::mem::ManuallyDrop::new(engine);
    let out = tokio::select! {
        biased;
        out = run(&engine) => out,
        Ok(e) = rx => panic!("{e}"),
    };
    done.store(true, Ordering::Release);
    (std::mem::ManuallyDrop::into_inner(engine), out)
}

/// [`texts`] of `c`'s engine, watched.
async fn texts_of(c: LmConfig) -> (LmEngine, Vec<String>) {
    watched(load(c).await, texts).await
}

/// The sums of each pair of `engine`, the same on both ranks once it is idle.
fn sums(engine: &LmEngine) -> [u64; 2] {
    let sum = (engine.pair.as_ref()).and_then(|p| p.upgrade()).unwrap();
    assert_eq!(sum.pairs(), 2);
    let count = || [0, 1].map(|p| [0, 1].map(|rank| sum.pair(p).all_reduces(rank)));
    // A last draft pass may still run behind the replies.
    let t0 = std::time::Instant::now();
    loop {
        let n = count();
        std::thread::sleep(std::time::Duration::from_millis(50));
        if n == count() && n.iter().all(|r| r[0] == r[1]) {
            return n.map(|r| r[0]);
        }
        assert!(t0.elapsed().as_secs() < 20, "the ranks' sums differ: {n:?}");
    }
}

/// `with` applied to one rank's config and to two pairs', split at each of `splits`: the same texts.
async fn pairs_match_one(
    path: &std::path::Path,
    splits: &[usize],
    with: impl Fn(LmConfig) -> LmConfig,
) {
    let (_, one) = texts_of(with(config(path, None))).await;
    for &split in splits {
        let (two, got) = texts_of(with(config(path, Some(split)))).await;
        assert_eq!(got, one, "split at {split}");
        let [a, b] = sums(&two);
        // Two sums a layer; drafts add theirs on the last pair.
        let layers = [split, tiny::N_LAYER - split].map(|n| n as u64);
        assert!(a > 0 && a.is_multiple_of(2 * layers[0]));
        let decoded = a / layers[0] * layers[1];
        if two.stats().spec.drafted > 0 {
            assert!(b > decoded, "split at {split}: no draft on the last pair");
        } else {
            assert_eq!(b, decoded, "split at {split}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn two_pairs_give_the_output_of_one_rank() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = models(dir.path());
    pairs_match_one(&path, &[1, 2, 3], |c| c).await;
    // Each stage at its own piece of the prompt (`--long-dataflow`).
    let dataflow = |c| LmConfig {
        long_prompts: LongPrompts {
            dataflow: true,
            ..Default::default()
        },
        ..c
    };
    pairs_match_one(&path, &[1], dataflow).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn two_pairs_draft_with_a_split_mtp_head() {
    let dir = tempfile::tempdir().unwrap();
    let (path, spec) = models(dir.path());
    for (fixed, split) in [(true, 1), (false, 3)] {
        pairs_match_one(&path, &[split], |c| LmConfig {
            spec: spec(fixed),
            ..c
        })
        .await;
    }
}

/// With a cache for some of the experts, each rank's of its halves.
#[tokio::test(flavor = "multi_thread")]
async fn two_pairs_cache_their_experts() {
    let dir = tempfile::tempdir().unwrap();
    let (path, spec) = models(dir.path());
    pairs_match_one(&path, &[1], |c| LmConfig {
        residency: ResidencyConfig {
            mode: ExpertMode::Cache,
            cache_bytes: Some(64 << 10),
            ..Default::default()
        },
        spec: spec(true),
        ..c
    })
    .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn two_pairs_share_out_prompt_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = models(dir.path());
    let (_, one) = texts_of(config(&path, None)).await;
    let gathers = &crate::model::core::shares::GATHERS[0];
    for split in [1, 3] {
        let before = gathers.load(std::sync::atomic::Ordering::Relaxed);
        let c = LmConfig {
            tp_prefill: TpPrefill::Tokens,
            ..config(&path, Some(split))
        };
        assert_eq!(texts_of(c).await.1, one, "split at {split}");
        assert!(gathers.load(std::sync::atomic::Ordering::Relaxed) > before);
    }
}

/// A control vector at different factors in one batch, plain and drafting, and a prompt read again
/// from the cache.
#[tokio::test(flavor = "multi_thread")]
async fn two_pairs_steer_as_one_rank() {
    let dir = tempfile::tempdir().unwrap();
    let (path, spec) = models(dir.path());
    let vector = vector(dir.path());
    let run = async |c: LmConfig| {
        let engine = load(LmConfig {
            control_vector: Some(vector.clone()),
            ..c
        })
        .await;
        let ask = async |engine: &LmEngine| {
            let steered = |factor: f64| {
                let mut r = request(&LONG.repeat(4));
                r.template_kwargs
                    .insert(crate::engine::CONTROL_VECTOR_KWARG.into(), factor.into());
                answer(engine, r)
            };
            let mut out = futures::future::join_all([0.0, 1.0, -0.7].map(&steered)).await;
            out.push(steered(1.0).await);
            out.into_iter().map(|a| a.0).collect::<Vec<_>>()
        };
        watched(engine, ask).await.1
    };
    for spec in [SpecConfig::default(), spec(true)] {
        let one = run(LmConfig {
            spec: spec.clone(),
            ..config(&path, None)
        })
        .await;
        assert!(one[0] != one[1] && one[1] != one[2] && one[1] == one[3]);
        for split in [1, 3] {
            let c = LmConfig {
                spec: spec.clone(),
                ..config(&path, Some(split))
            };
            assert_eq!(run(c).await, one, "split at {split}");
        }
    }
}

/// Prompt log probabilities: a scored tail over several pieces of the prompt, which only rank 0
/// asks for. Close to one rank's, as the parts are added in another order.
#[tokio::test(flavor = "multi_thread")]
async fn two_pairs_score_a_prompt_as_one_rank() {
    let dir = tempfile::tempdir().unwrap();
    let (path, spec) = models(dir.path());
    let score = async |c: LmConfig| {
        let engine = load(LmConfig {
            spec: spec(true),
            ..c
        })
        .await;
        let ask = async |engine: &LmEngine| {
            let mut r = request(&LONG.repeat(4));
            r.sampling.prompt_logprobs = Some(PromptLogprobs { last: 70, top: 0 });
            // Beside a request that is decoding, then alone and partly from the prefix cache.
            let (_, both) = futures::join!(
                answer(engine, request("two pairs")),
                answer(engine, r.clone())
            );
            [both, answer(engine, r).await]
        };
        watched(engine, ask).await.1
    };
    let one = score(config(&path, None)).await;
    let two = score(config(&path, Some(1))).await;
    assert_eq!(one[0].1.len(), 70);
    for (a, b) in one.iter().zip(&two) {
        assert_eq!(a.0, b.0);
        // One token a byte. Positions from the prefix cache have no entry.
        let of = |cached: u32| (LONG.len() * 4 - cached as usize - 1).min(70);
        assert_eq!((a.1.len(), b.1.len()), (of(a.2), of(b.2)));
        assert_eq!(a.2, b.2);
        for (x, y) in a.1.iter().zip(&b.1) {
            assert_eq!((x.pos, x.token), (y.pos, y.token));
            assert!(
                (x.logprob - y.logprob).abs() < 0.01,
                "at {}: {} and {}",
                x.pos,
                x.logprob,
                y.logprob
            );
        }
    }
}

/// Each rank's stages hold every tensor of its share once, a layer's on the layer's stage, and both
/// ranks split the layers at the same place.
#[test]
fn a_ranks_stages_hold_their_own_layers() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = models(dir.path());
    let cfg = config(&path, Some(1));
    check(&cfg).unwrap();
    let sum = Arc::new(pair_sums(&cfg, 0).unwrap());
    let ranks = rank_configs(&cfg, sum, 0);
    let gguf = GgufFile::open(&path).unwrap();
    for (rank, c) in ranks.iter().enumerate() {
        let p = c.tp_pair.as_ref().unwrap();
        assert_eq!(c.gpus, 2);
        assert_eq!(p.gpus().collect::<Vec<_>>(), [rank, rank + 2]);
        assert_eq!(p.other_gpus().collect::<Vec<_>>(), [1 - rank, 3 - rank]);
        let share = crate::tp_net::shard::view(&gguf, rank, 2).unwrap();
        let layout = Layout::plan(c, &share).unwrap();
        let layers: Vec<_> = layout.stages.iter().map(|s| s.1.clone()).collect();
        assert_eq!(layers, [0..1, 1..tiny::N_LAYER]);
        // Weights where the stages' GPUs are: fine. One of them on another GPU is named.
        let cuda = [rank, rank + 2];
        let names: Vec<String> = share.tensors().into_iter().map(|t| t.name).collect();
        let on = |n: &str| match super::super::super::layout::layer_of(n) {
            Some(0) => Some(cuda[0]),
            Some(_) => Some(cuda[1]),
            None => None,
        };
        let placed = names.iter().map(|n| (n.clone(), on(n)));
        assert_eq!(layout.misplaced(placed, &cuda), None);
        let wrong = names.iter().map(|n| (n.clone(), Some(cuda[0])));
        let e = layout.misplaced(wrong, &cuda).unwrap();
        assert!(e.contains(&format!("runs on CUDA{}", cuda[1])), "{e}");
    }
    // The rank that plans second takes the first one's split, whatever it would choose.
    let [a, b] = ranks.map(|c| c.tp_pair.unwrap());
    assert_eq!(a.same_cuts(vec![3]), [1]);
    assert_eq!(b.same_cuts(vec![2]), [1]);
}

#[test]
fn what_two_pairs_cannot_do_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (path, spec) = models(dir.path());
    let ok = || config(&path, Some(2));
    let dflash = SpecConfig {
        kind: SpecKind::Dflash,
        k: 3,
        draft: spec(true).draft,
        ..Default::default()
    };
    let cache = |f: fn(&mut ResidencyConfig)| {
        let mut c = ok();
        f(&mut c.residency);
        c
    };
    let muse = dir.path().join("muse.gguf");
    crate::model::muse::tiny::write(&muse, 11).unwrap();
    for (c, want) in [
        (
            LmConfig {
                pipeline_groups: 2,
                ..ok()
            },
            "--pipeline-groups",
        ),
        (
            LmConfig {
                layer_split: vec![1, 2],
                ..ok()
            },
            "one layer",
        ),
        (
            LmConfig {
                spec: dflash,
                ..ok()
            },
            "--spec mtp only",
        ),
        (cache(|r| r.stage_peer = true), "--prefill-peer-stage"),
        (LmConfig { gpus: 2, ..ok() }, "but for --gpus 4"),
        (
            LmConfig {
                tp: 4,
                gpus: 1,
                layer_split: vec![],
                ..ok()
            },
            "--tp 2 --gpus 4",
        ),
        (
            LmConfig {
                model_path: muse,
                ..ok()
            },
            "Qwen3.8-Flash-Next GGUF only",
        ),
    ] {
        let e = LmEngine::load(c).err().expect("refused").to_string();
        assert!(e.contains(want), "{want}: {e}");
    }
}
