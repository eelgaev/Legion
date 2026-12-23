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
fn a_ranks_prompts_borrow_the_cache_earlier_unless_told_otherwise() {
    use super::super::LongPrompts;
    let mut l = LongPrompts::default();
    l.pair_min_tokens();
    assert_eq!(l.min_tokens, super::super::PAIR_LONG_PROMPT);
    for given in [0, 1000, 8192] {
        let mut l = LongPrompts {
            min_tokens: given,
            ..Default::default()
        };
        l.pair_min_tokens();
        assert_eq!(l.min_tokens, given);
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
    generate(engine, Round::Batch, false).await
}

enum Round {
    Batch,
    Resume,
    Rollback,
}

async fn generate(engine: LmEngine, mode: Round, fail: bool) -> (Vec<String>, u64) {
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
    let verify = !matches!(mode, Round::Batch);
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
    if matches!(mode, Round::Rollback) {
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
    let mut missing = LmConfig::new(path("m.gguf"), DeviceChoice::Cpu);
    missing.tp = 2;
    missing.tp_plan = Some(crate::tp::Mode::Check);
    missing.spec = mtp(None);
    assert!(
        LmEngine::tp_plan_report(&missing)
            .unwrap_err()
            .to_string()
            .contains("MTP needs a head")
    );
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
    let plain = LmConfig {
        tp: 2,
        ..LmConfig::new(&path, DeviceChoice::Cpu)
    };
    assert_eq!(
        implied(&plain),
        Some("--tp 2 on a dense qwen35 model: one rank per GPU (as --tp-per-gpu)")
    );
    let e = LmEngine::load(cfg(1, Mode::Run)).err().unwrap().to_string();
    assert!(e.contains("needs one rank per GPU"), "{e}");
    let e = LmEngine::load(cfg(2, Mode::Check)).err().unwrap();
    assert!(e.to_string().contains("only prints"), "{e}");
    assert!(LmEngine::tp_plan_report(&cfg(1, Mode::Check)).is_err());
    assert!(LmEngine::tp_plan_report(&cfg(9, Mode::Check)).is_err());
    let said = LmEngine::tp_plan_report(&cfg(2, Mode::Check)).unwrap();
    assert!(said.contains("sums: 8 a step"), "{said}");
}

async fn local_ranks_match_ordered_sums(mut c: LmConfig) {
    use crate::model::core::pair::sum::tests::Probe;
    let one = generate(LmEngine::load(c.clone()).unwrap(), Round::Rollback, false).await;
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
            generate(engine, Round::Rollback, fail)
        };
        let want = run(true, false).await;
        if n == 3 && !uneven {
            let engine = LmEngine::load(c.clone()).unwrap();
            assert_eq!(want, generate(engine, Round::Rollback, false).await);
        }
        assert_eq!(want, run(false, false).await, "{n}, uneven {uneven}");
        if uneven {
            let g = crate::gguf::GgufFile::open(&c.model_path).unwrap();
            let p = crate::tp::serve::plan_for(&[&g], &[2000, 1000, 1000], false).unwrap();
            let report = crate::tp::report(&[&g], &p);
            assert!(
                report.contains("qwen35.feed_forward_length: 64 | 32 | 32"),
                "{report}"
            );
            assert!(run(false, true).await.0.is_empty());
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn planned_muse_resumes_across_windows() {
    use crate::model::core::pair::sum::tests::Probe;
    use crate::model::muse::tiny;
    use crate::spec::dflash::tiny::{TINY_V2, TinyDraft, write_gguf};
    use crate::spec::{SpecConfig, SpecKind};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    tiny::write_heads(&path, 11, 8, 2).unwrap();
    let mut cfg = LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 512,
        threads: 1,
        max_seqs: 2,
        max_batch_tokens: 40,
        prefill_chunk: 16,
        ring_step: Some(16),
        use_ref: true,
        tp_plan: Some(crate::tp::Mode::Run),
        ..LmConfig::new(&path, DeviceChoice::Cpu)
    };
    for n in [2, 3, 4, 8] {
        cfg.tp = n;
        let g = crate::gguf::GgufFile::open(&path).unwrap();
        let (_, run) = super::super::tp_node::plan(&cfg, &g, n).unwrap();
        let check = LmConfig {
            tp_plan: Some(crate::tp::Mode::Check),
            ..cfg.clone()
        };
        assert_eq!(LmEngine::tp_plan_report(&check).unwrap(), run);
        let reference = if n == 2 {
            LmEngine::load(LmConfig {
                tp_plan: None,
                ..cfg.clone()
            })
            .unwrap()
        } else {
            let cpu = crate::ggml::Backend::cpu().unwrap().buffer_type();
            let mut sum =
                PairSum::group(&vec![cpu; n], &vec![cpu; 2 * (n - 1)], cpu, 3072).unwrap();
            sum.probe = Some(Probe {
                slow: true,
                ..Default::default()
            });
            load_ranks(cfg.clone(), Arc::new(sum)).unwrap()
        };
        let want = generate(reference, Round::Resume, false).await;
        assert_eq!(want.0[0], want.0[1]);
        let engine = LmEngine::load(cfg.clone()).unwrap();
        assert_eq!(
            want,
            generate(engine, Round::Resume, false).await,
            "{n} ranks"
        );
    }

    let qwen = dir.path().join("q.gguf");
    crate::model::qwen35::tiny::write_groups::<2, 8>(&qwen, &Default::default()).unwrap();
    for tp in [3, 5] {
        let mut q = LmConfig {
            tp,
            model_path: qwen.clone(),
            ..cfg.clone()
        };
        let file = crate::gguf::GgufFile::open(&qwen).unwrap();
        let (_, run) = super::super::tp_node::plan(&q, &file, tp).unwrap();
        q.tp_plan = Some(crate::tp::Mode::Check);
        assert_eq!(LmEngine::tp_plan_report(&q).unwrap(), run);
        q.tp_plan = Some(crate::tp::Mode::Run);
        let engine = LmEngine::load(q).unwrap();
        let (text, _) = generate(engine, Round::Resume, false).await;
        assert_eq!(text[0], text[1]);
    }
    cfg.spec.kind = SpecKind::Mtp;
    let e = LmEngine::load(cfg.clone()).err().unwrap().to_string();
    assert!(e.contains("no MTP head"), "{e}");

    let draft = dir.path().join("dflash.gguf");
    cfg.spec = SpecConfig {
        kind: SpecKind::Dflash,
        fixed: true,
        draft: Some(draft.clone()),
        ..Default::default()
    };
    for k in [0, 5] {
        cfg.spec.k = k;
        let e = LmEngine::load(cfg.clone()).err().unwrap().to_string();
        assert!(e.contains("drafter") && e.contains("--tp 2"), "{e}");
    }
    cfg.tp = 2;
    write_gguf(
        &draft,
        &TinyDraft {
            v2: Some(TINY_V2),
            n_ff: 128,
            ..Default::default()
        },
    )
    .unwrap();
    let planned = generate(LmEngine::load(cfg.clone()).unwrap(), Round::Resume, false).await;
    cfg.tp_plan = None;
    let hand = generate(LmEngine::load(cfg).unwrap(), Round::Resume, false).await;
    assert!(hand.1 > 0);
    assert_eq!(planned, hand);
}

/// Greedy replies of `cfg`'s engine to a few prompts, all at once, then one of them again.
async fn nemo_replies(cfg: LmConfig) -> Vec<String> {
    use crate::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent};
    use futures::StreamExt;
    let engine = tokio::task::spawn_blocking(move || LmEngine::load(cfg))
        .await
        .unwrap()
        .unwrap();
    let ask = |p: &str| {
        let r = GenerateRequest {
            model: "tiny".into(),
            prompt: Prompt::Text(p.into()),
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            max_tokens: 40,
            stop: vec![],
            ignore_eos: true,
            min_tokens: 0,
            thinking: None,
            template_kwargs: Default::default(),
            response_format: None,
            cancel: tokio_util::sync::CancellationToken::new(),
            scheduling: Default::default(),
        };
        engine.generate(r).unwrap()
    };
    let long = "The quick brown fox jumps over the lazy dog. ".repeat(4);
    let mut streams: Vec<_> = [&long[..], "0123456789 0123456789", "pair"]
        .into_iter()
        .map(ask)
        .collect();
    let mut out = Vec::new();
    streams.push(ask(&long));
    for mut s in streams {
        let mut text = String::new();
        loop {
            match s.next().await.expect("a stream ends with Finished") {
                TokenEvent::Text(t) => text += &t,
                TokenEvent::Finished { .. } => break,
                TokenEvent::Error(e) => panic!("engine error: {e}"),
                _ => {}
            }
        }
        out.push(text);
    }
    out
}

/// `--tp 2` of a tiny NemoChonk, through the engine: two ranks without `--tp-per-gpu`, plain and
/// with `--spec mtp` (verify steps, their commits and the split head), give one rank's text.
#[tokio::test(flavor = "multi_thread")]
async fn nemochonk_ranks_give_one_ranks_text() {
    use crate::model::nemochonk::tiny;
    use crate::spec::{SpecConfig, SpecKind};
    let dir = tempfile::tempdir().unwrap();
    let (m, h) = (dir.path().join("m.gguf"), dir.path().join("h.gguf"));
    tiny::write_with_mtp(&m, &h, 13, 4096).unwrap();
    let four = LmConfig {
        tp: 4,
        ..LmConfig::new(&m, DeviceChoice::Cpu)
    };
    let refused = LmEngine::load(four).err().unwrap().to_string();
    assert!(refused.contains("--tp 2"), "{refused}");
    for mtp in [false, true] {
        let cfg = |tp: usize| LmConfig {
            model_name: Some("tiny".into()),
            ctx_size: 512,
            threads: 2,
            max_seqs: 2,
            max_batch_tokens: 40,
            prefill_chunk: 16,
            tp,
            spec: SpecConfig {
                kind: if mtp { SpecKind::Mtp } else { SpecKind::None },
                draft: mtp.then(|| h.clone()),
                k: if mtp { 2 } else { 0 },
                fixed: mtp,
                ..Default::default()
            },
            ..LmConfig::new(&m, DeviceChoice::Cpu)
        };
        assert!(implied(&cfg(2)).is_some() && implied(&cfg(1)).is_none());
        let mut preview = cfg(2);
        preview.tp_plan = Some(crate::tp::Mode::Check);
        let report = LmEngine::tp_plan_report(&preview).unwrap();
        assert!(report.contains("ffn_up_exps.weight"));
        assert_eq!(report.contains("2 a drafted token"), mtp);
        preview.tp_plan = Some(crate::tp::Mode::Run);
        let planned = nemo_replies(preview.clone()).await;
        let one = nemo_replies(cfg(1)).await;
        let two = nemo_replies(cfg(2)).await;
        assert_eq!(one, two, "mtp {mtp}");
        assert_eq!(two, planned, "mtp {mtp}");
        if !mtp {
            use crate::spec::dflash::tiny::{TINY_V2, TinyDraft, write_gguf};
            let draft = dir.path().join("dflash.gguf");
            write_gguf(
                &draft,
                &TinyDraft {
                    v2: Some(TINY_V2),
                    target_vocab: tiny::n_vocab() as usize,
                    ..Default::default()
                },
            )
            .unwrap();
            preview.spec = SpecConfig {
                kind: SpecKind::Dflash,
                draft: Some(draft),
                k: 5,
                fixed: true,
                ..Default::default()
            };
        }
        let run = |c| generate(LmEngine::load(c).unwrap(), Round::Rollback, false);
        let got = run(preview.clone()).await;
        preview.tp_plan = None;
        assert_eq!(got, run(preview).await, "mtp {mtp}");
        assert_eq!(got.0[0], got.0[1]);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn qwen4_pair_drafts_and_resumes() {
    use crate::model::qwen4::tiny;
    use crate::residency::ExpertMode;
    use crate::spec::{SpecConfig, SpecKind};
    let dir = tempfile::tempdir().unwrap();
    let (m, h) = (dir.path().join("target.gguf"), dir.path().join("head.gguf"));
    tiny::write_tp(&m, Some(&h), 11).unwrap();
    let mut cfg = LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 512,
        threads: 1,
        max_seqs: 2,
        max_batch_tokens: 40,
        prefill_chunk: 16,
        use_ref: true,
        tp: 3,
        ..LmConfig::new(&m, DeviceChoice::Cpu)
    };
    let err = LmEngine::load(cfg.clone()).err().unwrap().to_string();
    assert!(err.contains("--tp 2"), "{err}");
    let mut narrow = cfg.clone();
    narrow.tp = 2;
    narrow.model_path = dir.path().join("narrow.gguf");
    tiny::write(&narrow.model_path, None, 11).unwrap();
    let err = LmEngine::tp_plan_report(&narrow).unwrap_err().to_string();
    assert!(err.contains("equal halves"), "{err}");
    for mtp in [false, true] {
        cfg.tp = 1;
        if mtp {
            cfg.spec = SpecConfig {
                kind: SpecKind::Mtp,
                draft: Some(h.clone()),
                k: 3,
                fixed: true,
                ..Default::default()
            };
        }
        let one = replies(cfg.clone()).await;
        cfg.tp = 2;
        assert!(implied(&cfg).is_some());
        let hand = replies(cfg.clone()).await;
        assert_eq!(one.0, hand.0);
        assert_eq!(hand.1 > 0, mtp);
        let mut cached = cfg.clone();
        cached.residency.mode = ExpertMode::Cache;
        // Two of eight experts per layer, including the head.
        cached.residency.cache_bytes = Some(5 * 2 * 6528);
        let resume = |c| {
            use crate::engine::Engine;
            let engine = LmEngine::load(c).unwrap();
            assert!(engine.stats().expert_cache_slots > 0);
            generate(engine, Round::Resume, false)
        };
        let warm = resume(cached.clone()).await;
        assert_eq!(warm.0[0], hand.0[0]);
        assert_eq!(warm.0[0], warm.0[1]);
        cached.tp_plan = Some(crate::tp::Mode::Check);
        let report = LmEngine::tp_plan_report(&cached).unwrap();
        assert_eq!(report.contains("2 a drafted token"), mtp);
        cached.tp_plan = Some(crate::tp::Mode::Run);
        assert_eq!(warm, resume(cached).await);
        let mut planned = cfg.clone();
        planned.tp_plan = Some(crate::tp::Mode::Run);
        assert_eq!(hand.0, replies(planned).await.0);
    }
}

#[test]
fn a_panicking_follower_wakes_peers() {
    let sum = cpu_sum();
    let peer = sum.clone();
    let thread = std::thread::spawn(move || {
        let _follower = Follower(peer);
        panic!("follower stopped during a step");
    });
    assert!(thread.join().is_err());
    assert!(sum.failed());
}

#[tokio::test(flavor = "multi_thread")]
async fn gemma_wraps_and_resumes_with_a_split_assistant() {
    use crate::model::gemma4::tiny;
    use crate::spec::{SpecConfig, SpecKind};
    use crate::tp::Mode;
    let dir = tempfile::tempdir().unwrap();
    let (path, head) = (dir.path().join("m.gguf"), dir.path().join("assistant.gguf"));
    tiny::write_dense(&path, 11).unwrap();
    tiny::write_assistant(&head, 5).unwrap();
    let mut cfg = LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 512,
        threads: 1,
        max_seqs: 2,
        max_batch_tokens: 40,
        prefill_chunk: 16,
        ring_step: Some(16),
        use_ref: true,
        ..LmConfig::new(&path, DeviceChoice::Cpu)
    };
    let run = async |c| generate(LmEngine::load(c).unwrap(), Round::Resume, false).await;
    let one = run(cfg.clone()).await;
    assert_eq!(one.0[0], one.0[1]);
    cfg.tp = 2;
    assert!(implied(&cfg).is_none());
    let steered = LmConfig {
        control_vector: Some(crate::model::core::cvec::Options {
            path: "vector.gguf".into(),
            scale: 1.,
            layers: None,
            mode: None,
            default_on: false,
        }),
        ..cfg.clone()
    };
    assert!(implied(&steered).is_some());
    for mtp in [false, true] {
        if mtp {
            cfg.spec = SpecConfig {
                kind: SpecKind::Mtp,
                draft: Some(head.clone()),
                k: 3,
                fixed: true,
                ..Default::default()
            };
        }
        let hand = run(LmConfig {
            tp_per_gpu: true,
            ..cfg.clone()
        })
        .await;
        assert_eq!(hand.0, one.0);
        assert_eq!(hand.1 > 0, mtp);
        let mut planned = LmConfig {
            tp_plan: Some(Mode::Check),
            ..cfg.clone()
        };
        let report = LmEngine::tp_plan_report(&planned).unwrap();
        assert!(report.contains("sums: 14 a step"));
        planned.tp_plan = Some(Mode::Run);
        assert_eq!(hand, run(planned.clone()).await);
        if mtp {
            planned.tp = 3;
            let three = run(planned).await;
            assert!(three.1 > 0);
            assert_eq!(three.0[0], three.0[1]);
        }
    }
    tiny::write_without_ple(&path, 3).unwrap();
    cfg.tp_plan = Some(Mode::Check);
    assert!(
        LmEngine::tp_plan_report(&cfg)
            .unwrap()
            .contains("sums: 16 a step")
    );
    cfg.tp_plan = Some(Mode::Run);
    let moe = run(cfg).await;
    assert!(moe.1 > 0);
    assert_eq!(moe.0[0], moe.0[1]);
}
