//! Steered requests through the whole engine on the tiny NemoChonk (CPU): settings never share
//! a cached prefix, off is the stock text, speculation keeps the steered text.

use std::path::{Path, PathBuf};

use futures::StreamExt;
use serde_json::{Value as Json, json};
use tokio_util::sync::CancellationToken;

use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine, TpPrefill};
use crate::engine::{
    CONTROL_VECTOR_KWARG, Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent,
};
use crate::model::core::cvec::{self, Options};
use crate::model::nemochonk::tiny::{
    self, control_vector as vector, control_vector_for as vector_for,
};
use crate::spec::{SpecConfig, SpecKind};

fn config(model: &Path, vector: Option<PathBuf>) -> LmConfig {
    LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 1024,
        threads: 1,
        max_seqs: 2,
        use_ref: true,
        control_vector: vector.map(|path| Options {
            path,
            scale: 1.0,
            layers: None,
            mode: None,
            default_on: true,
            override_weights: false,
        }),
        ..LmConfig::new(model, DeviceChoice::Cpu)
    }
}

fn request(prompt: &str, ask: Json) -> GenerateRequest {
    let mut template_kwargs = serde_json::Map::new();
    if !ask.is_null() {
        template_kwargs.insert(CONTROL_VECTOR_KWARG.into(), ask);
    }
    GenerateRequest {
        model: "tiny".into(),
        prompt: Prompt::Text(prompt.into()),
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        max_tokens: 24,
        stop: vec![],
        ignore_eos: true,
        min_tokens: 0,
        thinking: None,
        template_kwargs,
        response_format: None,
        cancel: CancellationToken::new(),
        scheduling: Default::default(),
    }
}

/// The reply and how many prompt tokens came from a cache.
async fn ask(e: &LmEngine, prompt: &str, ask: Json) -> (String, u32) {
    let mut s = e.generate(request(prompt, ask)).unwrap();
    let mut text = String::new();
    loop {
        match s.next().await.expect("a finish") {
            TokenEvent::Text(t) => text += &t,
            TokenEvent::Finished { usage, .. } => return (text, usage.cached_tokens),
            TokenEvent::Error(e) => panic!("{e}"),
            _ => {}
        }
    }
}

fn prompt() -> String {
    "The quick brown fox jumps over the lazy dog, again. ".repeat(6)
}

#[tokio::test(flavor = "multi_thread")]
async fn settings_never_share_a_cached_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let p = prompt();
    let stock = LmEngine::load(config(&model, None)).unwrap();
    let (plain, _) = ask(&stock, &p, Json::Null).await;
    assert!(
        stock.generate(request(&p, json!(true))).is_err(),
        "no vector loaded"
    );
    drop(stock);

    // Opt-in: off is the default.
    let mut cfg = config(&model, Some(vector(dir.path(), 1)));
    cfg.control_vector.as_mut().unwrap().default_on = false;
    let e = LmEngine::load(cfg).unwrap();
    assert_eq!(ask(&e, &p, Json::Null).await, (plain.clone(), 0));
    let shown = e.models()[0].meta.control_vector.clone().unwrap();
    assert_eq!(
        (shown.file.as_str(), shown.mode.as_str()),
        ("v1.gguf", "add")
    );
    assert_eq!((shown.default.as_str(), shown.layers), ("off", [0, 5]));
    drop(e);

    let e = LmEngine::load(config(&model, Some(vector(dir.path(), 1)))).unwrap();
    assert_eq!(
        e.models()[0].meta.control_vector.as_ref().unwrap().default,
        "on"
    );
    // Off is the stock text and shares its cache.
    assert_eq!(ask(&e, &p, json!(false)).await, (plain.clone(), 0));
    let (text, cached) = ask(&e, &p, json!(false)).await;
    assert_eq!(text, plain);
    assert!(cached > 0);
    // On finds nothing of it, then its own.
    let (on, cached) = ask(&e, &p, json!(true)).await;
    assert_eq!(cached, 0);
    assert_ne!(on, plain);
    // Requests that do not say are steered, with the same cache.
    let (again, cached) = ask(&e, &p, Json::Null).await;
    assert_eq!(again, on);
    assert!(cached > 0);
    // Another factor is another setting.
    let (_, cached) = ask(&e, &p, json!(0.5)).await;
    assert_eq!(cached, 0);
    // The next turn of a steered chat: its reply's tokens too are the setting's own.
    let next = format!("{p}{on} And then?");
    let (_, cached) = ask(&e, &next, json!(true)).await;
    assert!(cached > 0);
    let (text, _) = ask(&e, &p, json!(false)).await;
    assert_eq!(text, plain);
}

/// `POST /v1/control_vector` through the server: requests that don't say get the default of the
/// moment they arrived, running and queued ones included, and no default reads another's cache.
#[tokio::test(flavor = "multi_thread")]
async fn a_new_default_is_for_later_requests() {
    use axum::body::{Body, to_bytes};
    use axum::http::Request;
    use tower::ServiceExt;

    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let mut cfg = config(&model, Some(vector(dir.path(), 1)));
    cfg.control_vector.as_mut().unwrap().default_on = false;
    cfg.max_seqs = 1; // the second request waits for the first
    let server = crate::server::ServerConfig {
        admin_keys: vec!["sk-admin".into()],
        ..Default::default()
    };
    let engine = std::sync::Arc::new(LmEngine::load(cfg).unwrap());
    let app = crate::server::router(crate::server::AppState::with_config(engine, server));
    let post = |path: &str, body: Json| {
        let req = Request::post(path)
            .header("content-type", "application/json")
            .header("authorization", "Bearer sk-admin")
            .body(Body::from(body.to_string()))
            .unwrap();
        let app = app.clone();
        async move {
            let r = app.oneshot(req).await.unwrap();
            assert!(r.status().is_success(), "{}", r.status());
            r.into_body()
        }
    };
    // A streamed reply's head comes once the engine has the request; its body as it is made.
    let start = |p: &str, own: Option<Json>| {
        let mut body = json!({
            "model": "tiny", "prompt": p, "max_tokens": 96, "temperature": 0, "ignore_eos": true,
            "stream": true, "stream_options": {"include_usage": true},
        });
        if let Some(own) = own {
            body["control_vector"] = own;
        }
        post("/v1/completions", body)
    };
    let finish = async |body: Body| {
        let bytes = to_bytes(body, usize::MAX).await.unwrap();
        let (mut text, mut cached) = (String::new(), 0);
        for line in std::str::from_utf8(&bytes).unwrap().lines() {
            let Some(data) = line.strip_prefix("data: ").filter(|d| *d != "[DONE]") else {
                continue;
            };
            let v: Json = serde_json::from_str(data).unwrap();
            assert!(v.get("error").is_none(), "{v}");
            text += v["choices"][0]["text"].as_str().unwrap_or_default();
            let c = &v["usage"]["prompt_tokens_details"]["cached_tokens"];
            cached = c.as_u64().unwrap_or(cached);
        }
        (text, cached)
    };
    let set = |to: Json| post("/v1/control_vector", json!({ "control_vector": to }));
    let (a, b) = (format!("A{}", prompt()), format!("B{}", prompt()));

    let (first, queued) = (start(&a, None).await, start(&b, None).await);
    drop(set(json!(true)).await);
    let (off_a, _) = finish(first).await;
    let (off_b, _) = finish(queued).await;
    // Off was their setting: asked for by name it gives the same texts.
    for (p, want) in [(&b, &off_b), (&a, &off_a)] {
        assert_eq!(&finish(start(p, Some(json!(false))).await).await.0, want);
    }
    let (_, cached) = finish(start(&a, Some(json!(false))).await).await;
    assert!(cached > 0);
    // The new default: another text, nothing of that cache, then its own.
    let (on, cached) = finish(start(&a, None).await).await;
    assert_ne!(on, off_a);
    assert_eq!(cached, 0);
    let (text, cached) = finish(start(&a, Some(json!(true))).await).await;
    assert_eq!(text, on);
    assert!(cached > 0);
    // Another factor is another cache again.
    drop(set(json!(0.5)).await);
    assert_eq!(finish(start(&a, None).await).await.1, 0);
    drop(set(json!(false)).await);
    assert_eq!(finish(start(&a, None).await).await.0, off_a);
}

/// `--control-vector-override`: the text of the same vector per request, requests that would
/// change it are refused, prefixes are cached, and the files stay as they are.
#[tokio::test(flavor = "multi_thread")]
async fn a_vector_in_the_weights_gives_the_steered_text() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let v = vector(dir.path(), 1);
    let files = || (std::fs::read(&model).unwrap(), std::fs::read(&v).unwrap());
    let before = files();
    let load = |fixed: bool, mode| {
        let mut cfg = config(&model, Some(v.clone()));
        let o = cfg.control_vector.as_mut().unwrap();
        (o.mode, o.scale) = (Some(mode), 0.2);
        o.override_weights = fixed;
        LmEngine::load(cfg)
    };
    let p = prompt();
    let hook = load(false, cvec::Mode::Project).unwrap();
    let (on, _) = ask(&hook, &p, json!(true)).await;
    let (off, _) = ask(&hook, &p, json!(false)).await;
    assert_ne!(on, off);
    drop(hook);

    let e = load(true, cvec::Mode::Project).unwrap();
    let shown = e.models()[0].meta.control_vector.clone().unwrap();
    assert!(shown.fixed);
    assert_eq!(
        (shown.default.as_str(), shown.mode.as_str()),
        ("on", "project")
    );
    assert_eq!(ask(&e, &p, Json::Null).await, (on.clone(), 0));
    let (again, cached) = ask(&e, &p, json!(true)).await;
    assert_eq!(again, on);
    assert!(cached > 0);
    for no in [json!(false), json!(0.5)] {
        let err = e.generate(request(&p, no)).err().expect("refused");
        assert!(
            err.to_string().contains("--control-vector-override"),
            "{err}"
        );
    }
    drop(e);
    let err = load(true, cvec::Mode::Add)
        .err()
        .expect("refused")
        .to_string();
    assert!(err.contains("project"), "{err}");
    assert!(files() == before, "a file was written");
}

/// Under one setting, a prompt that differs from a cached one in its first token only starts from
/// nothing, and answers as a server that never saw the other.
#[tokio::test(flavor = "multi_thread")]
async fn a_steered_prompt_never_resumes_from_another() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let load = || LmEngine::load(config(&model, Some(vector(dir.path(), 1)))).unwrap();
    let (a, b) = (format!("A{}", prompt()), format!("B{}", prompt()));
    let (cold, _) = ask(&load(), &b, json!(true)).await;
    let e = load();
    ask(&e, &a, json!(true)).await;
    assert_eq!(ask(&e, &b, json!(true)).await, (cold, 0));
    assert!(ask(&e, &a, json!(true)).await.1 > 0);
}

/// Restarted servers over one conversation tier directory: a chain written under one vector is
/// revived under it, never under another vector or with none. (The tier copies blocks from GPU
/// memory only.)
#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a GPU"]
async fn the_disk_tier_keeps_settings_apart() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let tier = dir.path().join("tier");
    let run_on = async |v: Option<usize>, on: Json, p: String| {
        let mut cfg = config(&model, v.map(|s| vector(dir.path(), s)));
        // Steps of a block, so that the prompt has states to revive from.
        cfg.max_batch_tokens = 64;
        cfg.device = DeviceChoice::Cuda;
        for sub in ["blocks", "states", "pending"] {
            std::fs::create_dir_all(tier.join(sub)).unwrap();
        }
        cfg.conv_disk = Some(crate::engine::lm::conv_tier::ConvDiskCfg {
            dir: tier.clone(),
            gib: 1.0,
            ttl_min: 60,
            restore: true,
            verify_threads: 1,
            state_stride: 1,
            pending_gib: 1.0,
            state_cache_mib: 0,
        });
        let e = LmEngine::load(cfg).unwrap();
        let out = ask(&e, &p, on).await;
        drop(e); // the writer finishes
        out
    };
    let run = async |v, on| run_on(v, on, prompt()).await;
    let (on, cached) = run(Some(1), json!(true)).await;
    assert_eq!(cached, 0);
    let (plain, cached) = run(None, Json::Null).await;
    assert_eq!(cached, 0);
    assert_ne!(on, plain);
    let (_, cached) = run(Some(2), json!(true)).await;
    assert_eq!(cached, 0);
    // Another first letter under the same vector.
    let other = prompt().replacen('T', "S", 1);
    let (_, cached) = run_on(Some(1), json!(true), other).await;
    assert_eq!(cached, 0);
    let (text, cached) = run(Some(1), json!(true)).await;
    assert_eq!(text, on);
    assert!(cached > 0, "the tier revived nothing of its own setting");
    let (text, cached) = run(Some(2), json!(false)).await;
    assert_eq!(text, plain);
    assert!(cached > 0, "off shares the stock server's chains");
}

/// MTP drafts from the plain head; the steered target verifies them, so the text is the steered
/// one.
#[tokio::test(flavor = "multi_thread")]
async fn mtp_keeps_the_steered_text() {
    let dir = tempfile::tempdir().unwrap();
    let (model, head) = (dir.path().join("m.gguf"), dir.path().join("mtp.gguf"));
    tiny::write_with_mtp(&model, &head, 13, 4096).unwrap();
    let v = vector(dir.path(), 1);
    let mut texts = Vec::new();
    for spec in [
        SpecConfig::default(),
        SpecConfig {
            kind: SpecKind::Mtp,
            draft: Some(head.clone()),
            k: 2,
            fixed: true,
            ..Default::default()
        },
    ] {
        let mut cfg = config(&model, Some(v.clone()));
        cfg.spec = spec;
        let e = LmEngine::load(cfg).unwrap();
        texts.push((
            ask(&e, &prompt(), json!(true)).await.0,
            ask(&e, &prompt(), json!(false)).await.0,
        ));
    }
    assert_eq!(texts[0], texts[1]);
    assert_ne!(texts[0].0, texts[0].1);
}

/// `--tp 2`, one executor per rank: rank 1 steers every sequence as rank 0 says, so replies are one
/// executor's, with off, on and a factor in one batch, plain and with `--spec mtp`; prefixes are
/// cached per setting on both.
#[tokio::test(flavor = "multi_thread")]
async fn two_ranks_give_one_executors_steered_text() {
    two_ranks(TpPrefill::Rows).await;
}

/// The same with the prompts' experts whole on one rank each (`--tp-prefill experts`): vectors,
/// drafts and the prefix cache need nothing of their own.
#[tokio::test(flavor = "multi_thread")]
async fn two_ranks_with_whole_experts_give_the_same_text() {
    use crate::model::core::whole_experts::RAN;
    let ran = RAN.load(std::sync::atomic::Ordering::Relaxed);
    two_ranks(TpPrefill::Experts).await;
    assert!(RAN.load(std::sync::atomic::Ordering::Relaxed) > ran);
}

/// The same for Qwen4. Of a model whose texts stay the same when every sub-layer is nudged by a
/// rounding error (seed 3's do not: one rank with a factor of 1e-7 parts from itself as two ranks
/// part from one, by 0.17 in log probability at the second token).
#[tokio::test(flavor = "multi_thread")]
async fn two_qwen4_ranks_give_one_executors_steered_text() {
    two_qwen4_ranks(TpPrefill::Rows).await;
}

/// The same with the prompts' steps shared out by tokens (`--tp-prefill tokens`, #1465).
#[tokio::test(flavor = "multi_thread")]
async fn two_qwen4_ranks_by_tokens_give_the_same_text() {
    use crate::model::core::shares::GATHERS;
    let before = GATHERS[0].load(std::sync::atomic::Ordering::Relaxed);
    two_qwen4_ranks(TpPrefill::Tokens).await;
    assert!(GATHERS[0].load(std::sync::atomic::Ordering::Relaxed) > before);
}

async fn two_qwen4_ranks(prefill: TpPrefill) {
    use crate::model::qwen4::tiny;
    let dir = tempfile::tempdir().unwrap();
    let (model, head) = (dir.path().join("m.gguf"), dir.path().join("mtp.gguf"));
    tiny::write_tp(&model, Some(&head), 5).unwrap();
    let v = vector_for(dir.path(), 1, tiny::E, tiny::N_LAYER);
    check_two_ranks(&model, &head, v, prefill).await;
}

async fn two_ranks(prefill: TpPrefill) {
    let dir = tempfile::tempdir().unwrap();
    let (model, head) = (dir.path().join("m.gguf"), dir.path().join("mtp.gguf"));
    tiny::write_with_mtp(&model, &head, 13, 4096).unwrap();
    check_two_ranks(&model, &head, vector(dir.path(), 1), prefill).await;
}

async fn check_two_ranks(model: &Path, head: &Path, v: PathBuf, prefill: TpPrefill) {
    for (mtp, mode) in [(false, cvec::Mode::Add), (true, cvec::Mode::Project)] {
        let load = |tp: usize, steered: bool| {
            let mut cfg = config(model, steered.then(|| v.clone()));
            if let Some(o) = &mut cfg.control_vector {
                o.mode = Some(mode);
                // At full strength every steered reply is one token over and over.
                o.scale = 0.2;
            }
            cfg.tp = tp;
            if tp == 2 {
                cfg.tp_prefill = prefill;
            }
            cfg.max_seqs = 4;
            if mtp {
                cfg.spec = SpecConfig {
                    kind: SpecKind::Mtp,
                    draft: Some(head.to_path_buf()),
                    k: 2,
                    fixed: true,
                    ..Default::default()
                };
            }
            LmEngine::load(cfg).unwrap()
        };
        let p = prompt();
        let texts = async |e: &LmEngine| {
            let ((off, _), (on, _), (part, _)) = tokio::join!(
                ask(e, &p, json!(false)),
                ask(e, &p, Json::Null),
                ask(e, &p, json!(-0.7)),
            );
            [off, on, part]
        };
        let one = texts(&load(1, true)).await;
        let stock = load(2, false);
        let (plain, _) = ask(&stock, &p, Json::Null).await;
        drop(stock);
        let e = load(2, true);
        let two = texts(&e).await;
        assert_eq!(one, two, "mtp {mtp}");
        assert_eq!(
            two[0], plain,
            "mtp {mtp}: off is the server without a vector"
        );
        assert!(two[0] != two[1] && two[1] != two[2], "mtp {mtp}: {two:?}");
        // Again, from each setting's own cached prefix; a new factor finds none.
        for (c, want) in [json!(false), json!(true), json!(-0.7)]
            .into_iter()
            .zip(&two)
        {
            let (text, cached) = ask(&e, &p, c).await;
            assert_eq!(&text, want, "mtp {mtp}: resumed");
            assert!(cached > 0);
        }
        assert_eq!(ask(&e, &p, json!(0.5)).await.1, 0);
    }
}
