//! `--tp-per-gpu`'s checks and the ranks' configs: one GPU each, their link's ends taken once.

use super::*;

fn cfg(tp: usize) -> LmConfig {
    LmConfig {
        tp,
        tp_per_gpu: true,
        ..LmConfig::new(std::path::Path::new("m.gguf"), DeviceChoice::Cpu)
    }
}

fn cpu_sum() -> Arc<PairSum> {
    let cpu = crate::ggml::Backend::cpu().unwrap().buffer_type();
    Arc::new(PairSum::new([cpu, cpu], cpu, 64).unwrap())
}

#[test]
fn needs_tp_2_and_one_gpu_per_rank() {
    assert!(check(&cfg(2)).is_ok());
    for bad in [
        cfg(1),
        cfg(4),
        LmConfig {
            tp_plan: Some(crate::tp::Mode::Run),
            ..cfg(9)
        },
        LmConfig { gpus: 2, ..cfg(2) },
        LmConfig {
            layer_split: vec![30],
            ..cfg(2)
        },
        LmConfig {
            pair_tp: true,
            ..cfg(2)
        },
        LmConfig {
            dense_fp8: true,
            ..cfg(2)
        },
        LmConfig {
            device: DeviceChoice::Cuda,
            attention: Attention::Gather,
            ..cfg(2)
        },
    ] {
        let e = check(&bad).unwrap_err().to_string();
        assert!(e.starts_with("--tp-per-gpu: "), "{e}");
    }
}

#[test]
fn each_rank_loads_one_gpu_of_the_pair() {
    let ranks = rank_configs(&cfg(2), cpu_sum(), 2);
    for (want, c) in ranks.iter().enumerate() {
        assert_eq!(c.tp, 1);
        assert!(!c.tp_per_gpu, "a rank's load must not split again");
        let p = c.tp_pair.as_ref().unwrap();
        assert_eq!((p.rank, p.cuda), (want, 2 + want));
        // Rings for the sliding layers with gather attention too, as under the meta device.
        assert!(c.ring_gather);
    }
}

#[test]
fn each_rank_takes_its_own_end_once() {
    let mut ranks = rank_configs(&cfg(2), cpu_sum(), 0)
        .into_iter()
        .filter_map(|c| c.tp_pair);
    let (r0, r1) = (ranks.next().unwrap(), ranks.next().unwrap());
    assert!(matches!(r0.take_end(), Some(End::Lead(_, _))));
    assert!(matches!(r1.take_end(), Some(End::Serve(_))));
    // A second load of the same rank finds nothing.
    assert!(r0.clone().take_end().is_none());
    assert!(r1.take_end().is_none());
    // Both ranks hold the same all-reduce.
    assert!(Arc::ptr_eq(&r0.sum, &r1.sum));
}

/// Greedy text of the tiny dense Qwen3.5 at `--tp 2`, three prompts at once and then the first
/// again (a cached prefix), and how many tokens were drafted.
async fn replies(cfg: LmConfig) -> (Vec<String>, u64) {
    let engine = tokio::task::spawn_blocking(|| LmEngine::load(cfg));
    let engine = engine.await.unwrap().unwrap();
    generate(engine, false, false).await
}

async fn generate(engine: LmEngine, verify: bool, fail: bool) -> (Vec<String>, u64) {
    use crate::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent};
    use futures::StreamExt;
    let start = |prompt: &str| {
        let sampling = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let request = GenerateRequest {
            model: "tiny".into(),
            prompt: Prompt::Text(prompt.into()),
            sampling,
            max_tokens: 16,
            stop: vec![],
            ignore_eos: true,
            min_tokens: 0,
            thinking: None,
            response_format: None,
            template_kwargs: Default::default(),
            cancel: Default::default(),
            scheduling: Default::default(),
        };
        engine.generate(request).unwrap()
    };
    let fox = "The quick brown fox jumps over the lazy dog. ".repeat(4);
    let mut out = Vec::new();
    let batch = [&fox[..], "0123456789", "tensor parallel"];
    let one = &batch[..1];
    for round in [if verify { one } else { &batch[..] }, one] {
        let streams: Vec<_> = round.iter().map(|p| start(p)).collect();
        for mut s in streams {
            let mut text = String::new();
            loop {
                match s.next().await.expect("an end") {
                    TokenEvent::Text(t) => text += &t,
                    TokenEvent::Finished { usage, .. } => {
                        assert!(!fail);
                        if verify && !out.is_empty() {
                            assert!(usage.cached_tokens > 0);
                        }
                        assert_eq!(usage.completion_tokens, 16);
                        break;
                    }
                    TokenEvent::Error(e) if fail => {
                        assert!(text.is_empty() && e.contains("all-reduce"), "{e}");
                        return (out, 0);
                    }
                    TokenEvent::Error(e) => panic!("{e}"),
                    _ => {}
                }
            }
            out.push(text);
        }
    }
    let spec = engine.stats().spec;
    if verify {
        assert!(spec.drafted > spec.accepted);
    }
    (out, spec.drafted)
}

/// `--tp-plan run` serves the text of the split by hand, whose shares are the same bytes: plain,
/// and drafting with the MTP head in a file of its own or in the model's.
#[tokio::test(flavor = "multi_thread")]
async fn a_planned_pair_gives_the_text_of_the_split_by_hand() {
    use crate::model::qwen35::tiny;
    use crate::spec::{SpecConfig, SpecKind};
    let dir = tempfile::tempdir().unwrap();
    let path = |n: &str| dir.path().join(n);
    let mut both = tiny::TinyConfig {
        seed: 7,
        ..Default::default()
    };
    tiny::write(path("m.gguf"), &both).unwrap();
    tiny::write_mtp_head(path("h.gguf"), &both).unwrap();
    both.mtp = true;
    tiny::write(path("both.gguf"), &both).unwrap();
    let mtp = |draft| SpecConfig {
        kind: SpecKind::Mtp,
        k: 3,
        draft,
        fixed: true,
        ..Default::default()
    };
    for (model, spec) in [
        ("m.gguf", SpecConfig::default()),
        ("m.gguf", mtp(Some(path("h.gguf")))),
        ("both.gguf", mtp(None)),
    ] {
        let drafts = spec.enabled();
        let hand = LmConfig {
            model_name: Some("tiny".into()),
            ctx_size: 512,
            // Two ranks' spinning threads on a small machine take minutes.
            threads: 1,
            max_seqs: 2,
            max_batch_tokens: 40,
            prefill_chunk: 16,
            use_ref: true,
            tp: 2,
            spec,
            ..LmConfig::new(path(model), DeviceChoice::Cpu)
        };
        let run = LmConfig {
            tp_plan: Some(crate::tp::Mode::Run),
            ..hand.clone()
        };
        if model == "both.gguf" {
            both.n_embd = 128;
            let mut wide = hand.clone();
            wide.tp = 1;
            wide.model_path = path("wide.gguf");
            tiny::write_groups::<4, 8>(&wide.model_path, &both).unwrap();
            local_ranks_match_ordered_sums(wide).await;
        }
        let (want, got) = (replies(hand).await, replies(run).await);
        assert_eq!(want, got, "{model}");
        assert_eq!(got.1 > 0, drafts, "{model}");
    }
}

/// `--tp-plan` without two ranks to run it, and `check` where a model is loaded, are refused.
#[test]
fn a_plan_needs_its_ranks() {
    use crate::tp::Mode;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    crate::model::qwen35::tiny::write(&path, &Default::default()).unwrap();
    let cfg = |tp, mode| LmConfig {
        tp,
        tp_plan: Some(mode),
        ..LmConfig::new(&path, DeviceChoice::Cpu)
    };
    let e = LmEngine::load(cfg(1, Mode::Run)).err().unwrap().to_string();
    assert!(e.contains("needs one rank per GPU"), "{e}");
    let e = LmEngine::load(cfg(2, Mode::Check)).err().unwrap();
    assert!(e.to_string().contains("only prints"), "{e}");
    assert!(LmEngine::tp_plan_report(&cfg(1, Mode::Check)).is_err());
    let said = LmEngine::tp_plan_report(&cfg(2, Mode::Check)).unwrap();
    assert!(said.contains("sums: 8 a step"), "{said}");
}

async fn local_ranks_match_ordered_sums(mut c: LmConfig) {
    use crate::model::core::pair::sum::tests::Probe;
    let one = generate(LmEngine::load(c.clone()).unwrap(), true, false).await;
    assert_eq!(one.0[0], one.0[1]);
    c.tp_plan = Some(crate::tp::Mode::Run);
    let even = [2, 3, 4, 5, 8].map(|n| (n, false));
    for (n, uneven) in even.into_iter().chain([(3, true)]) {
        c.tp = n;
        let run = |slow, fail| {
            let cpu = crate::ggml::Backend::cpu().unwrap().buffer_type();
            let mut sum =
                PairSum::group(&vec![cpu; n], &vec![cpu; 2 * (n - 1)], cpu, 3072).unwrap();
            sum.probe = Some(Probe {
                slow,
                uneven,
                fail,
                ..Default::default()
            });
            let engine = load_ranks(c.clone(), Arc::new(sum)).unwrap();
            generate(engine, true, fail)
        };
        let want = run(true, false).await;
        if n == 3 && !uneven {
            let engine = LmEngine::load(c.clone()).unwrap();
            assert_eq!(want, generate(engine, true, false).await);
        }
        assert_eq!(want, run(false, false).await, "{n}, uneven {uneven}");
        if uneven {
            let g = crate::gguf::GgufFile::open(&c.model_path).unwrap();
            let p = crate::tp::serve::plan_for(&[&g], &[2000, 1000, 1000], true).unwrap();
            let report = crate::tp::report(&[&g], &p);
            assert!(
                report.contains("qwen35.feed_forward_length: 64 | 32 | 32"),
                "{report}"
            );
            assert!(run(false, true).await.0.is_empty());
        }
    }
}
