//! The engine's use of [`RecentPrompts`], on a tiny model on the CPU.

use tokio_util::sync::CancellationToken;

use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use crate::engine::{Engine, GenerateRequest, Prompt};
use crate::model::nemochonk::tiny;

#[tokio::test(flavor = "multi_thread")]
async fn a_queued_request_is_kept_and_a_counted_one_is_not() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 16384).unwrap();
    let engine = |states, tokenizer_cache| {
        LmEngine::load(LmConfig {
            model_name: Some("tiny".into()),
            ctx_size: 16384,
            threads: 1,
            max_seqs: 1,
            use_ref: true,
            prefix_cache_states: states,
            tokenizer_cache,
            ..LmConfig::new(&model, DeviceChoice::Cpu)
        })
        .unwrap()
    };
    let request = |prompt: &str| GenerateRequest {
        model: "tiny".into(),
        prompt: Prompt::Text(prompt.into()),
        sampling: Default::default(),
        max_tokens: 1,
        stop: vec![],
        ignore_eos: true,
        min_tokens: 0,
        thinking: None,
        template_kwargs: Default::default(),
        response_format: None,
        cancel: CancellationToken::new(),
        scheduling: Default::default(),
    };
    let text = "some words, ".repeat(500);
    let e = engine(8, 1 << 20);
    let kept = |e: &LmEngine| e.recent_prompts().map(|r| r.lock().map.len());
    let n = e.count_tokens(&request(&text)).unwrap();
    assert_eq!(kept(&e), Some(0));
    drop(e.generate(request(&text)).unwrap());
    assert_eq!(kept(&e), Some(1));
    assert_eq!(e.count_tokens(&request(&text)).unwrap(), n);
    // Off without prefix caching, or by its own option.
    assert_eq!(kept(&engine(0, 1 << 20)), None);
    assert_eq!(kept(&engine(8, 0)), None);
}
