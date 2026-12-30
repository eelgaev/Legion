//! `--tp-per-gpu`'s checks and the ranks' configs: one GPU each, their link's ends taken once.

use super::*;

mod muse;
mod two_pairs;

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
    assert_eq!(degree(&cfg(1)), 1);
    assert_eq!(degree(&cfg(4)), 4);
    let [r0, r1] = rank_configs(&cfg(2), cpu_sum(), 2);
    for (want, c) in [r0, r1].iter().enumerate() {
        assert_eq!(c.tp, 1);
        // Start checks that refuse tensor parallelism still see the pair (#1516).
        assert_eq!(degree(c), 2);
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

/// A host tier given by hand passes on a pair, as an automatic one does.
#[test]
fn each_rank_may_have_a_host_tier() {
    let asked = LmConfig {
        kv_host_tokens: Some(1 << 20),
        ..cfg(2)
    };
    for r in rank_configs(&asked, cpu_sum(), 0) {
        assert_eq!(r.kv_host_tokens, Some(1 << 20));
        super::super::tp_node::check_config(&r).unwrap();
    }
}

#[test]
fn each_rank_takes_its_own_end_once() {
    let [r0, r1] = rank_configs(&cfg(2), cpu_sum(), 0);
    let (r0, r1) = (r0.tp_pair.unwrap(), r1.tp_pair.unwrap());
    let rank1 = std::thread::spawn(|| ());
    r1.set_rank1(rank1);
    assert!(matches!(r0.take_end(), Some(End::Lead(_, Some(_)))));
    assert!(matches!(r1.take_end(), Some(End::Serve(_))));
    // A second load of the same rank finds nothing.
    assert!(r0.clone().take_end().is_none());
    assert!(r1.take_end().is_none());
    // Both ranks hold the same all-reduce.
    assert!(Arc::ptr_eq(&r0.sum, &r1.sum));
}

#[test]
fn whole_experts_need_nemochonk_on_a_pair_with_the_cache() {
    use super::super::TpPrefill;
    use crate::residency::{ExpertMode, ResidencyConfig};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    crate::model::nemochonk::tiny::write(&path, 3, 4096).unwrap();
    let ask = |tp: usize, device, mode| LmConfig {
        tp,
        tp_prefill: TpPrefill::Experts,
        residency: ResidencyConfig {
            mode,
            ..Default::default()
        },
        ..LmConfig::new(&path, device)
    };
    let ok = ask(2, DeviceChoice::Cuda, ExpertMode::Cache);
    assert_eq!(prefill_refused(&ok), None);
    let e = prefill_refused(&ask(1, DeviceChoice::Cuda, ExpertMode::Cache)).unwrap();
    assert!(e.contains("--tp 2"), "{e}");
    let e = prefill_refused(&ask(2, DeviceChoice::Cuda, ExpertMode::Auto)).unwrap();
    assert!(e.contains("--experts cache"), "{e}");
    let other = LmConfig {
        model_path: "m.gguf".into(),
        ..ok.clone()
    };
    assert!(prefill_refused(&other).unwrap().contains("NemoChonk"));
    // Both ranks' caches stage whole experts, and no prompt borrows them as a short one.
    for r in rank_configs(&ok, cpu_sum(), 0) {
        assert!(r.residency.whole_prompts && prefill_refused(&r).is_none());
        assert_eq!(r.long_prompts.short_min_tokens, Some(0));
    }
    let rows = LmConfig {
        tp_prefill: TpPrefill::Rows,
        ..ok
    };
    assert_eq!(prefill_refused(&rows), None);
    assert!(!rank_configs(&rows, cpu_sum(), 0)[0].residency.whole_prompts);
}

#[test]
fn tokens_need_qwen4_on_a_pair() {
    use super::super::TpPrefill;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    crate::model::qwen4::tiny::write_tp(&path, None, 3).unwrap();
    let ask = |tp: usize, tp_prefill| LmConfig {
        tp,
        tp_prefill,
        ..LmConfig::new(&path, DeviceChoice::Cuda)
    };
    // Whatever holds the experts.
    let ok = ask(2, TpPrefill::Tokens);
    assert_eq!(prefill_refused(&ok), None);
    for r in rank_configs(&ok, cpu_sum(), 0) {
        assert!(prefill_refused(&r).is_none() && !r.residency.whole_prompts);
        assert_eq!(
            r.long_prompts.short_min_tokens,
            ok.long_prompts.short_min_tokens
        );
    }
    // Only where the GPUs reach each other.
    assert!(shares_refused(&ok, false).is_none());
    assert!(shares_refused(&ok, true).unwrap().contains("peer access"));
    assert!(shares_refused(&ask(2, TpPrefill::Rows), true).is_none());
    let e = prefill_refused(&ask(1, TpPrefill::Tokens)).unwrap();
    assert!(e.contains("tokens needs --tp 2"), "{e}");
    let e = prefill_refused(&ask(2, TpPrefill::Experts)).unwrap();
    assert!(e.contains("experts is for NemoChonk"), "{e}");
    crate::model::nemochonk::tiny::write(&path, 3, 4096).unwrap();
    let e = prefill_refused(&ok).unwrap();
    assert!(e.contains("tokens is for Qwen4"), "{e}");
}

/// Greedy replies of `cfg`'s engine to a few prompts, all at once, then one of them again.
async fn replies(cfg: LmConfig) -> Vec<String> {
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
            threads: 1,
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
        assert!(implied(&cfg(2)) && !implied(&cfg(1)));
        let one = replies(cfg(1)).await;
        let two = replies(cfg(2)).await;
        assert_eq!(one, two, "mtp {mtp}");
    }
}

/// Chats with images on a tiny NemoChonk and a tiny `pixtral` tower (#1489): the picture reaches
/// the answer, its rows and breaks and `[IMG_END]` are counted, a chat sent again takes its
/// prompt from the prefix cache with the same answer; `--tp 2` gives one rank's text, plain, with
/// a control vector on, and with that and `--spec mtp`, prompts in chunks that cut the images.
#[tokio::test(flavor = "multi_thread")]
async fn nemochonk_ranks_read_images_like_one() {
    use crate::engine::{
        Engine, GenerateRequest, ImageInput, Message, Prompt, Role, SamplingParams, TokenEvent,
    };
    use crate::model::core::cvec::Options;
    use crate::model::nemochonk::tiny;
    use crate::spec::{SpecConfig, SpecKind};
    use crate::vision::tiny as tower;
    use futures::StreamExt;
    use tokio_util::sync::CancellationToken;
    let dir = tempfile::tempdir().unwrap();
    let (m, h) = (dir.path().join("m.gguf"), dir.path().join("h.gguf"));
    tiny::write_for_images(&m, &h, 13, 4096).unwrap();
    let mmproj = dir.path().join("mmproj.gguf");
    tower::write_pixtral(&mmproj, tiny::E as u32, 7).unwrap();
    let vector = tiny::control_vector(dir.path(), 5);
    // 78 x 45 pixels: 4 lines of 7 tokens.
    let image = |seed: u8| ImageInput {
        bytes: tower::bmp(78, 45, |x, y| {
            [(x * 3) as u8 ^ seed, (y * 5) as u8, seed.wrapping_mul(31)]
        }),
        mime: "image/bmp".into(),
    };
    let request = |images: Vec<ImageInput>| GenerateRequest {
        model: "tiny".into(),
        prompt: Prompt::Chat {
            system: None,
            messages: vec![Message {
                role: Some(Role::User),
                // The text comes after the images: a short one, so they still weigh in the reply.
                content: "What is there to see in these pictures? ".into(),
                images,
                ..Default::default()
            }],
            tools: vec![],
        },
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        max_tokens: 32,
        stop: vec![],
        ignore_eos: true,
        min_tokens: 0,
        thinking: None,
        template_kwargs: Default::default(),
        response_format: None,
        cancel: CancellationToken::new(),
        scheduling: Default::default(),
    };
    async fn finish(mut s: impl futures::Stream<Item = TokenEvent> + Unpin) -> (String, u32, u32) {
        let mut text = String::new();
        loop {
            match s.next().await.expect("a stream ends with Finished") {
                TokenEvent::Text(t) => text += &t,
                TokenEvent::Finished { usage, .. } => {
                    return (text, usage.prompt_tokens, usage.cached_tokens);
                }
                TokenEvent::Error(e) => panic!("engine error: {e}"),
                _ => {}
            }
        }
    }
    let mut plain = Vec::new();
    for (steered, mtp) in [(false, false), (true, false), (true, true)] {
        let mut told = Vec::new();
        for tp in [1, 2] {
            let e = LmEngine::load(LmConfig {
                model_name: Some("tiny".into()),
                mmproj: Some(mmproj.clone()),
                ctx_size: 512,
                threads: 1,
                max_seqs: 2,
                max_batch_tokens: 40,
                prefill_chunk: 16,
                tp,
                control_vector: steered.then(|| Options {
                    path: vector.clone(),
                    scale: 1.0,
                    layers: None,
                    mode: None,
                    default_on: true,
                    override_weights: false,
                }),
                spec: SpecConfig {
                    kind: if mtp { SpecKind::Mtp } else { SpecKind::None },
                    draft: mtp.then(|| h.clone()),
                    k: if mtp { 2 } else { 0 },
                    fixed: mtp,
                    ..Default::default()
                },
                ..LmConfig::new(&m, DeviceChoice::Cpu)
            })
            .unwrap();
            assert!(e.models()[0].vision);
            let streams = [
                vec![image(1)],
                vec![image(200)],
                vec![],
                vec![image(1), image(200)],
                vec![image(77)],
            ]
            .map(|i| e.generate(request(i)).unwrap());
            let mut out = Vec::new();
            for s in streams {
                out.push(finish(s).await);
            }
            // The other chats may have pushed the first out of the small prefix cache: then it
            // is read again, and the time after that comes from the cache.
            let again = finish(e.generate(request(vec![image(1)])).unwrap()).await;
            assert_eq!(again.0, out[0].0, "tp {tp}: the same chat again");
            let cached = finish(e.generate(request(vec![image(1)])).unwrap()).await;
            assert_eq!(cached.0, out[0].0, "tp {tp}: from the prefix cache");
            assert!(cached.2 > 0, "tp {tp}: nothing came from the prefix cache");
            // The same prompt but for the picture's pixels.
            assert!(
                [1, 4].iter().any(|&k| out[k].0 != out[0].0),
                "no image reaches the answer: {:?}",
                out[0].0
            );
            // 28 rows, 3 breaks and `[IMG_END]` an image.
            assert_eq!(out[0].1, out[2].1 + 32);
            assert_eq!(out[3].1, out[2].1 + 64);
            told.push(out.into_iter().map(|o| o.0).collect::<Vec<_>>());
        }
        assert_eq!(told[0], told[1], "steered {steered}, mtp {mtp}");
        match (steered, mtp) {
            (false, _) => plain = told.remove(0),
            (true, false) => assert_ne!(told[0], plain, "the control vector is on"),
            _ => {}
        }
    }
}

/// `--tp 2` of a tiny `qwen4exp` (#1443: DeltaNet, sparse attention, hyper-connections, routed
/// experts), through the engine: two ranks without `--tp-per-gpu`, plain and with `--spec mtp`,
/// give one rank's text, also with prompts shared out by tokens (`--tp-prefill tokens`), of which
/// one comes again from the prefix cache.
#[tokio::test(flavor = "multi_thread")]
async fn qwen4exp_ranks_give_one_ranks_text() {
    use super::super::TpPrefill;
    use crate::model::core::shares::GATHERS;
    use crate::model::qwen4::tiny;
    use crate::spec::{SpecConfig, SpecKind};
    use std::sync::atomic::Ordering::Relaxed;
    let dir = tempfile::tempdir().unwrap();
    let (m, h) = (dir.path().join("m.gguf"), dir.path().join("h.gguf"));
    tiny::write_tp(&m, Some(&h), 3).unwrap();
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
            threads: 1,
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
        assert!(implied(&cfg(2)) && !implied(&cfg(1)));
        let one = replies(cfg(1)).await;
        let two = replies(cfg(2)).await;
        assert_eq!(one, two, "mtp {mtp}");
        let before = GATHERS[0].load(Relaxed);
        let tokens = LmConfig {
            tp_prefill: TpPrefill::Tokens,
            ..cfg(2)
        };
        assert_eq!(one, replies(tokens).await, "by tokens, mtp {mtp}");
        assert!(GATHERS[0].load(Relaxed) > before);
    }
}

/// `--verify-shared-buffer` (#1467): a tiny `qwen4exp`'s MTP verify graphs of one and of several
/// sequences in shared compute buffers give the text they give in buffers of their own.
#[tokio::test(flavor = "multi_thread")]
async fn shared_verify_buffers_give_the_same_text() {
    use crate::model::qwen4::tiny;
    use crate::spec::{SpecConfig, SpecKind};
    let dir = tempfile::tempdir().unwrap();
    let (m, h) = (dir.path().join("m.gguf"), dir.path().join("h.gguf"));
    tiny::write_tp(&m, Some(&h), 3).unwrap();
    let cfg = |shared: bool, tp: usize| {
        let mut cfg = LmConfig {
            model_name: Some("tiny".into()),
            ctx_size: 512,
            threads: 1,
            max_seqs: 2,
            max_batch_tokens: 40,
            prefill_chunk: 16,
            tp,
            spec: SpecConfig {
                kind: SpecKind::Mtp,
                draft: Some(h.clone()),
                k: 2,
                fixed: true,
                ..Default::default()
            },
            ..LmConfig::new(&m, DeviceChoice::Cpu)
        };
        cfg.switches.verify_shared_buffer = Some(shared);
        cfg
    };
    for tp in [1, 2] {
        let own = replies(cfg(false, tp)).await;
        assert_eq!(replies(cfg(true, tp)).await, own, "--tp {tp}");
    }
}

#[test]
fn a_panic_on_rank_1_stops_the_pair() {
    for panics in [false, true] {
        let sum = cpu_sum();
        let guard = AbortOnPanic(sum.clone());
        let rank1 = std::thread::spawn(move || {
            let _guard = guard;
            assert!(!panics, "rank 1 stopped in a step");
        });
        assert_eq!(rank1.join().is_err(), panics);
        assert_eq!(sum.failed(), panics);
    }
}
