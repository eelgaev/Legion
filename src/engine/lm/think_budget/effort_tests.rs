//! `/v1/responses`' `reasoning.effort` (#1459) does what `reasoning_effort` does on chat
//! completions: the same prompt, or the same refusal, with every template of the repo.

use std::sync::Arc;

use serde_json::{Value, json};

use super::off_tests::{LEVELS_ONLY, MISTRAL, NO_SWITCH, QWEN, load, template};
use super::*;
use crate::api::openai;
use crate::chat_template::{ChatTemplate, caps};
use crate::engine::mock::{MockConfig, MockEngine};
use crate::engine::{EFFORT_KWARG, GenerateRequest, OFF_KWARG, Prompt};
use crate::server::AppState;
use crate::server::convert::{chat_request, responses_request};

const EFFORTS: [&str; 9] = [
    "none", "off", "minimal", "low", "medium", "high", "xhigh", "max", "bogus",
];

fn state() -> AppState {
    AppState::new(Arc::new(MockEngine::new(MockConfig::default())))
}

fn response(effort: &str) -> GenerateRequest {
    let v = json!({"model": "mock", "input": "hi", "reasoning": {"effort": effort}});
    let req: openai::ResponsesRequest = serde_json::from_value(v).unwrap();
    responses_request(&state(), &req).unwrap()
}

fn chat(effort: &str) -> GenerateRequest {
    let v = json!({
        "model": "mock",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": effort,
    });
    let req: openai::ChatCompletionRequest = serde_json::from_value(v).unwrap();
    chat_request(&state(), &req).unwrap()
}

/// The prompt of `req`, its variables put in as `LmEngine::render` does; `Err`: its 400. The
/// date is fixed for the templates that print it.
fn prompt(tpl: &ChatTemplate, switch: &Switch, req: &GenerateRequest) -> Result<String, String> {
    let mut kwargs = req.template_kwargs.clone();
    kwargs.insert("current_date".into(), "2026-01-01".into());
    if let Some(on) = req.thinking {
        kwargs.insert("enable_thinking".into(), on.into());
    }
    let effort = kwargs.remove(EFFORT_KWARG);
    let off = kwargs.remove(OFF_KWARG) == Some(Value::Bool(true));
    effort_kwargs(&mut kwargs, effort, off, switch)?;
    let Prompt::Chat { messages, .. } = &req.prompt else {
        unreachable!()
    };
    Ok(tpl.render(None, messages, &[], true, &kwargs).unwrap())
}

#[tokio::test]
async fn responses_efforts_render_as_on_chat_completions() {
    // Each template's levels (none: it has no effort of its own) and the ones it refuses.
    let templates: [(&str, &[&str], &[&str]); 5] = [
        (
            "qwen4",
            &["low", "high", "xhigh"],
            &["minimal", "medium", "max"],
        ),
        ("glm53", &["low", "high"], &[]),
        (
            "deepseek41",
            &["low", "high", "max"],
            &["minimal", "medium", "xhigh"],
        ),
        ("qwen3", &[], &[]),
        ("gemma4", &[], &[]),
    ];
    for (name, levels, refused) in templates {
        let tpl = template(name);
        let switch = Switch::of(Some(&caps::probe(&tpl)));
        let mut seen = Vec::new();
        for level in levels {
            let got = prompt(&tpl, &switch, &response(level)).unwrap();
            assert!(!seen.contains(&got), "{name}: {level} changes nothing");
            seen.push(got);
        }
        for effort in refused {
            let e = prompt(&tpl, &switch, &response(effort)).unwrap_err();
            assert!(e.contains(&levels.join(", ")), "{name} {effort}: {e}");
        }
    }
    for name in [
        "qwen3",
        "qwen36",
        "qwen4",
        "gemma3",
        "gemma4",
        "nemotron35",
        "deepseek41",
        "glm53",
        "inkling2",
        "muse15",
    ] {
        let tpl = template(name);
        let switch = Switch::of(Some(&caps::probe(&tpl)));
        // An effort outside the known ones is the template's to judge: not rendered here.
        for effort in &EFFORTS[..8] {
            assert_eq!(
                prompt(&tpl, &switch, &response(effort)),
                prompt(&tpl, &switch, &chat(effort)),
                "{name} {effort}"
            );
        }
    }
    for effort in EFFORTS {
        let (r, c) = (response(effort), chat(effort));
        assert_eq!(r.template_kwargs[EFFORT_KWARG], effort);
        assert_eq!(r.template_kwargs, c.template_kwargs, "{effort}");
        assert_eq!(r.thinking, c.thinking, "{effort}");
    }
}

/// [`response`] for the tiny model of [`load`].
fn tiny(effort: &str) -> GenerateRequest {
    GenerateRequest {
        model: "tiny".into(),
        ..response(effort)
    }
}

/// Through the engine: a template without a switch gets the effort's budget, one with levels
/// refuses what it does not take.
#[tokio::test(flavor = "multi_thread")]
async fn responses_efforts_reach_the_engine() {
    let dir = tempfile::tempdir().unwrap();
    let e = load(dir.path(), &QWEN, NO_SWITCH, false);
    for (effort, budget) in [
        ("none", Some(0)),
        ("low", Some(1024)),
        ("medium", Some(4096)),
        ("max", None),
    ] {
        assert_eq!(e.prepare(tiny(effort)).unwrap().budget, budget, "{effort}");
    }
    drop(e);
    let e = load(dir.path(), &MISTRAL, LEVELS_ONLY, false);
    let tokens = |effort| e.prepare(tiny(effort)).map(|p| p.prompt);
    assert_ne!(tokens("low").unwrap(), tokens("max").unwrap());
    let err = tokens("medium").err().expect("refused").to_string();
    assert!(err.contains("low, high, max"), "{err}");
}
