use super::*;
use serde_json::json;

mod engine;

fn vector(seed: u8, scale: f32, default_on: bool) -> Vector {
    Vector {
        digest: [seed; 32],
        scale,
        default_on,
    }
}

#[test]
fn requests_pick_their_factor() {
    let v = vector(1, 0.5, false);
    let coef =
        |v: &Vector, ask: Option<serde_json::Value>| resolve(Some(v), ask.as_ref()).unwrap().coef;
    assert_eq!(coef(&v, None), 0.0);
    assert_eq!(coef(&v, Some(json!(null))), 0.0);
    assert_eq!(coef(&v, Some(json!(true))), 0.5);
    assert_eq!(coef(&v, Some(json!(-2))), -1.0);
    let on = vector(1, 0.5, true);
    assert_eq!(coef(&on, None), 0.5);
    assert_eq!(coef(&on, Some(json!(false))), 0.0);
    assert_eq!(coef(&on, Some(json!(0))), 0.0);
    assert!(resolve(Some(&v), Some(&json!("on"))).is_err());
    assert!(resolve(Some(&vector(1, 1e30, true)), Some(&json!(1e30))).is_err());
    // Without a vector only "off" is served.
    assert_eq!(resolve(None, None), Ok(Steering::default()));
    assert_eq!(resolve(None, Some(&json!(false))), Ok(Steering::default()));
    assert!(resolve(None, Some(&json!(true))).is_err());
}

#[test]
fn keys_differ_by_vector_and_factor_and_off_is_plain() {
    let prompt: Vec<u32> = (0..10).collect();
    let key = |v: Vector, ask| {
        let s = resolve(Some(&v), Some(&ask)).unwrap();
        s.key(&prompt, None)
    };
    assert_eq!(key(vector(1, 1.0, true), json!(false)), None);
    let keys: Vec<Vec<u32>> = [
        key(vector(1, 1.0, false), json!(true)),
        key(vector(2, 1.0, false), json!(true)),
        key(vector(1, 1.0, false), json!(0.5)),
        key(vector(1, 1.0, false), json!(-1.0)),
    ]
    .map(Option::unwrap)
    .to_vec();
    for (i, k) in keys.iter().enumerate() {
        assert!(k[..8].iter().all(|&t| t >= 0x8000_0000), "{k:?}");
        assert_eq!(k[8..], prompt[8..]);
        for other in &keys[..i] {
            assert!((0..8).all(|j| k[j] != other[j]));
        }
    }
    // The conversation tier's addresses follow the key: none is shared, from the first block on.
    let chains = |k: &[u32]| crate::engine::lm::conv_tier::block_chains_salted(&[], k, 5);
    for k in &keys {
        assert!(chains(k).iter().all(|c| !chains(&prompt).contains(c)));
    }
    // The same factor however it is asked for: one cache.
    assert_eq!(
        key(vector(1, 0.5, false), json!(true)),
        Some(keys[2].clone())
    );
    // Images' stand-ins after the first tokens stay; the prompt with its reply is keyed alike.
    let s = resolve(Some(&vector(1, 1.0, true)), None).unwrap();
    let images = vec![7; 10];
    assert_eq!(s.key(&prompt, Some(images)).unwrap()[8..], [7; 2]);
    assert_eq!(s.keyed(&prompt), keys[0]);
    assert_eq!(s.keyed(&prompt[..2]), keys[0][..2]);
    assert_eq!(Steering::default().keyed(&prompt), prompt);
}

/// Prompts that differ in one of their first tokens only keep different keys, and different
/// chains on disk, under one setting.
#[test]
fn keys_keep_the_prompts_apart() {
    let s = resolve(Some(&vector(1, 1.0, true)), None).unwrap();
    let prompt: Vec<u32> = (100..110).collect();
    let key = s.keyed(&prompt);
    for i in 0..prompt.len() {
        for t in [0, 1, 99, 248_319] {
            let mut other = prompt.clone();
            other[i] = t;
            let other = s.keyed(&other);
            assert_ne!(other[i], key[i], "token {i}");
            let chains = |k: &[u32]| crate::engine::lm::conv_tier::block_chains_salted(&[], k, 10);
            assert_ne!(chains(&key), chains(&other));
        }
    }
}

pub(in crate::engine::lm) fn write_vector(vector: &std::path::Path, layers: usize) {
    use crate::gguf::{GgufWriter, Value};
    use crate::model::core::cvec;
    let mut w = GgufWriter::new();
    w.set("general.architecture", &Value::String(cvec::ARCH.into()))
        .unwrap();
    for il in 0..layers {
        let v: Vec<_> = (0..64)
            .flat_map(|i| (((i * 23 + il) % 17) as f32 / 8. - 1.).to_le_bytes())
            .collect();
        w.add_tensor(
            &format!("direction.{il}"),
            crate::ggml::types::F32,
            &[64],
            &v,
        )
        .unwrap();
    }
    w.write(vector).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn local_ranks_resume_only_their_own_setting() {
    use crate::engine::{Engine, lm::LmEngine};
    use crate::model::{muse, qwen35};
    use crate::spec::dflash::tiny::{TINY_V2, TinyDraft, write_gguf};
    use crate::spec::{SpecConfig, SpecKind};
    use engine::{ask, config};

    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    let vector = dir.path().join("vector.gguf");
    let prompt = "The quick brown fox jumps over the lazy dog. ".repeat(3);
    for qwen in [true, false] {
        let layers = if qwen {
            let cfg = qwen35::tiny::TinyConfig {
                mtp: true,
                ..Default::default()
            };
            qwen35::tiny::write_groups::<2, 8>(&model, &cfg).unwrap();
            cfg.n_layer as usize
        } else {
            muse::tiny::write_heads(&model, 11, 8, 2).unwrap();
            muse::tiny::N_LAYER
        };
        write_vector(&vector, layers);
        let mut cfg = config(&model, Some(vector.clone()));
        cfg.threads = 1;
        cfg.max_batch_tokens = 40;
        cfg.prefill_chunk = 16;
        cfg.ring_step = Some(16);
        if qwen {
            mismatched_hello(&cfg);
        }
        for (n, planned) in [(1, false), (2, false), (2, true), (3, true), (4, true)] {
            cfg.tp = n;
            cfg.tp_plan = planned.then_some(crate::tp::Mode::Run);
            cfg.control_vector.as_mut().unwrap().default_on = planned;
            let e = LmEngine::load(cfg.clone()).unwrap();
            let (on, cached) = ask(&e, &prompt, json!(true)).await;
            assert_eq!(cached, 0);
            let (again, cached) = ask(&e, &prompt, json!(1.0)).await;
            assert_eq!(on, again);
            assert!(cached > 0);
            let (other, cached) = ask(&e, &prompt, json!(-0.5)).await;
            assert_eq!(cached, 0);
            assert_ne!(on, other);
            let (off, cached) = ask(&e, &prompt, json!(false)).await;
            assert_eq!(cached, 0);
            assert_ne!(on, off);
            let (default, _) = ask(&e, &prompt, json!(null)).await;
            assert_eq!(&default, if planned { &on } else { &off });
            let (a, b) = tokio::join!(ask(&e, &prompt, json!(-0.5)), ask(&e, &prompt, json!(true)));
            assert_eq!(a.0, other);
            assert_eq!(b.0, on);
            drop(e);

            if !qwen && n != 2 {
                continue;
            }
            let mut spec = SpecConfig {
                kind: SpecKind::Mtp,
                fixed: true,
                k: 3,
                ..Default::default()
            };
            if !qwen {
                let draft = dir.path().join("draft.gguf");
                write_gguf(
                    &draft,
                    &TinyDraft {
                        v2: Some(TINY_V2),
                        n_ff: 128,
                        ..Default::default()
                    },
                )
                .unwrap();
                spec.kind = SpecKind::Dflash;
                spec.draft = Some(draft);
                spec.k = 5;
            }
            let mut drafting = cfg.clone();
            drafting.spec = spec;
            let e = LmEngine::load(drafting).unwrap();
            assert_eq!(on, ask(&e, &prompt, json!(true)).await.0);
            assert!(e.stats().spec.drafted > 0);
        }
    }
}

fn mismatched_hello(cfg: &crate::engine::lm::LmConfig) {
    use crate::engine::lm::{LmEngine, tp_pair};
    use crate::model::core::{cvec::Mode, pair::sum::PairSum};
    use std::sync::Arc;

    let cpu = crate::ggml::Backend::cpu().unwrap().buffer_type();
    let sum = Arc::new(PairSum::new([cpu, cpu], cpu, 1024).unwrap());
    let mut ranks = tp_pair::rank_configs(cfg, sum, 0);
    let mut follower = ranks.pop().unwrap();
    follower.control_vector.as_mut().unwrap().mode = Some(Mode::Project);
    let handle = std::thread::spawn(move || assert!(LmEngine::load(follower).is_err()));
    let err = LmEngine::load(ranks.pop().unwrap()).err().unwrap();
    assert!(
        err.to_string().contains("--control-vector differs"),
        "{err}"
    );
    handle.join().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn planned_mixed_factors_and_prefixes() {
    use crate::engine::lm::LmEngine;
    use crate::model::nemochonk::tiny;
    use engine::{ask, config};

    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    tiny::write(&model, 13, 4096).unwrap();
    let mut cfg = config(&model, Some(engine::vector(dir.path(), 1)));
    cfg.tp = 2;
    cfg.max_seqs = 4;
    let p = "The quick brown fox jumps over the lazy dog, again. ".repeat(6);
    let mixed = async |e: LmEngine| {
        let texts = engine::mixed(&e, &p).await;
        for (factor, text) in [json!(false), json!(true), json!(0.7)]
            .into_iter()
            .zip(&texts)
        {
            let (again, cached) = ask(&e, &p, factor).await;
            assert!(cached > 0);
            assert_eq!(&again, text);
        }
        assert_eq!(ask(&e, &p, json!(0.5)).await.1, 0);
        texts
    };
    let hand = mixed(LmEngine::load(cfg.clone()).unwrap()).await;
    cfg.tp_plan = Some(crate::tp::Mode::Run);
    assert_eq!(hand, mixed(LmEngine::load(cfg).unwrap()).await);

    use crate::model::{gemma4, qwen4};
    let vector = dir.path().join("gemma-vector.gguf");
    write_vector(&vector, gemma4::tiny::PATTERN.len());
    gemma4::tiny::write_dense(&model, 11).unwrap();
    let mut cfg = config(&model, Some(vector));
    cfg.threads = 1;
    cfg.max_seqs = 4;
    cfg.tp = 2;
    cfg.tp_per_gpu = true;
    cfg.prefill_chunk = 16;
    cfg.ring_step = Some(16);
    let hand = mixed(LmEngine::load(cfg.clone()).unwrap()).await;
    cfg.tp_per_gpu = false;
    cfg.tp_plan = Some(crate::tp::Mode::Run);
    assert_eq!(hand, mixed(LmEngine::load(cfg).unwrap()).await);

    let vector = dir.path().join("q4-vector.gguf");
    write_vector(&vector, qwen4::tiny::N_LAYER);
    qwen4::tiny::write_tp(&model, None, 11).unwrap();
    let mut cfg = config(&model, Some(vector));
    cfg.threads = 1;
    cfg.max_seqs = 4;
    cfg.tp = 2;
    let hand = mixed(LmEngine::load(cfg.clone()).unwrap()).await;
    cfg.tp_plan = Some(crate::tp::Mode::Run);
    assert_eq!(hand, mixed(LmEngine::load(cfg.clone()).unwrap()).await);
    cfg.tp = 1;
    cfg.tp_plan = None;
    assert_eq!(hand, mixed(LmEngine::load(cfg).unwrap()).await);
}

#[tokio::test(flavor = "multi_thread")]
async fn network_requests_keep_factors_and_skip_disk_restore() {
    use crate::engine::{
        Engine,
        lm::{LmEngine, conv_tier::ConvDiskCfg},
    };
    use crate::tp_net::{TpNetConfig, tests::free_ports};
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    let vector = dir.path().join("vector.gguf");
    crate::model::qwen35::tiny::write(&model, &Default::default()).unwrap();
    write_vector(&vector, 4);
    let mut base = engine::config(&model, Some(vector));
    base.threads = 1;
    base.max_seqs = 4;
    base.prefill_chunk = 16;
    base.max_batch_tokens = 40;
    let prompt = "The quick brown fox jumps over the lazy dog. ".repeat(3);
    for (planned, mismatch) in [(false, true), (false, false), (true, false)] {
        let mut cfg = base.clone();
        cfg.tp_plan = planned.then_some(crate::tp::Mode::Run);
        cfg.tp_net = Some(TpNetConfig {
            peers: free_ports(2),
            timeout: Duration::from_secs(20),
            ..Default::default()
        });
        cfg.conv_disk = Some(ConvDiskCfg {
            dir: dir.path().join("tier"),
            gib: 1.,
            ttl_min: 60,
            restore: true,
            verify_threads: 1,
            state_stride: 1,
            pending_gib: 1.,
            state_cache_mib: 0,
        });
        let mut peer = cfg.clone();
        peer.tp_net.as_mut().unwrap().rank = 1;
        if mismatch {
            // Same selected directions, different file.
            let other = dir.path().join("other.gguf");
            write_vector(&other, 3);
            peer.control_vector.as_mut().unwrap().path = other;
            for c in [&mut cfg, &mut peer] {
                c.control_vector.as_mut().unwrap().layers = Some((0, 2));
            }
        }
        let follower = std::thread::spawn(move || LmEngine::load(peer).err().unwrap().to_string());
        let loaded = LmEngine::load(cfg);
        if mismatch {
            for e in [loaded.err().unwrap().to_string(), follower.join().unwrap()] {
                assert!(e.contains("--control-vector file"), "{e}");
            }
            continue;
        }
        let e = loaded.unwrap();
        assert!(e.conv_stats().is_none() && e.conv_disk_desc().is_none());
        let texts = engine::mixed(&e, &prompt).await;
        for (factor, want) in [json!(false), json!(true), json!(0.7)]
            .into_iter()
            .zip(texts)
        {
            let (text, cached) = engine::ask(&e, &prompt, factor).await;
            assert_eq!(text, want);
            assert!(cached > 0);
        }
        assert_eq!(engine::ask(&e, &prompt, json!(0.5)).await.1, 0);
        drop(e);
        assert!(follower.join().unwrap().contains("rank 0 disconnected"));
    }
}
