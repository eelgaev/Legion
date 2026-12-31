//! A `tool_choice` that asks for a call ([`TOOL_CHOICE_KWARG`], #1502), through the whole engine
//! on a tiny model of random weights: greedy, and at a temperature where every token is as
//! likely as any other, the end of the reply and stray call markup included.

use futures::StreamExt;
use serde_json::{Value, json};

use super::off_tests::{MISTRAL, NO_SWITCH, OWN_OFF, QWEN, load, request, user};
use crate::engine::lm::LmEngine;
use crate::engine::{
    BUDGET_KWARG, Engine, EngineError, FinishReason, GenerateRequest, Prompt, TOOL_CHOICE_KWARG,
    TokenEvent, Tool, ToolCall,
};

/// Neither opens nor closes the reasoning: the model may do it.
const MODEL_THINKS: &str = "{% for m in messages %}({{ m.role }}){{ m.content }}{% endfor %}";

fn several() -> Value {
    json!({"required": {"one": false}})
}

fn one() -> Value {
    json!({"required": {"one": true}})
}

fn named() -> Value {
    json!({"named": "find"})
}

/// A chat with the tools `look` (strict) and `find` (not), under `choice`.
fn ask(choice: Option<Value>, mut kwargs: Value) -> GenerateRequest {
    if let Some(choice) = choice {
        kwargs[TOOL_CHOICE_KWARG] = choice;
    }
    let mut req = request(vec![user("Which fox jumps?")], kwargs);
    req.ignore_eos = false;
    req.max_tokens = 700;
    let Prompt::Chat { tools, .. } = &mut req.prompt else {
        unreachable!()
    };
    *tools = [("look", true), ("find", false)]
        .map(|(name, strict)| Tool {
            name: name.into(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {"unit": {"enum": ["c", "f"]}},
                "required": ["unit"],
            }),
            strict,
        })
        .into();
    req
}

#[derive(Debug)]
struct Reply {
    reasoning: String,
    text: String,
    calls: Vec<ToolCall>,
    reason: FinishReason,
    /// Reasoning came after a call.
    resumed: bool,
}

async fn run(e: &LmEngine, req: GenerateRequest) -> Reply {
    let mut s = e.generate(req).unwrap();
    let mut resumed = false;
    let (mut reasoning, mut text, mut calls) = (String::new(), String::new(), Vec::new());
    loop {
        match s.next().await.expect("a finish") {
            TokenEvent::Reasoning(t) => {
                resumed |= !calls.is_empty();
                reasoning += &t;
            }
            TokenEvent::Text(t) => text += &t,
            TokenEvent::ToolCall(c) => calls.push(c),
            TokenEvent::Finished { reason, .. } => {
                return Reply {
                    reasoning,
                    text,
                    calls,
                    reason,
                    resumed,
                };
            }
            TokenEvent::Error(e) => panic!("{e}"),
            _ => {}
        }
    }
}

fn check_args(reply: &Reply) {
    for c in &reply.calls {
        let args: Value = serde_json::from_str(&c.arguments).unwrap();
        assert!(
            args == json!({"unit": "c"}) || args == json!({"unit": "f"}),
            "{reply:?}"
        );
    }
}

/// The reply is its reasoning and one call, of `find` when it is named.
fn check_one(reply: &Reply, choice: &Value) {
    assert_eq!(reply.calls.len(), 1, "{choice}: {reply:?}");
    assert_eq!(reply.reason, FinishReason::ToolCalls, "{choice}: {reply:?}");
    assert_eq!(reply.text.trim(), "", "{choice}: {reply:?}");
    assert!(!reply.resumed, "{choice}: {reply:?}");
    if *choice == named() {
        assert_eq!(reply.calls[0].name, "find", "{reply:?}");
    }
    check_args(reply);
}

/// The call comes right after the reasoning, or at once with thinking off, with and without
/// MTP drafts, and the drafts change nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_required_call_follows_the_reasoning() {
    let mut replies: Vec<Vec<String>> = Vec::new();
    for mtp in [false, true] {
        let mut texts = Vec::new();
        for template in [NO_SWITCH, OWN_OFF] {
            let dir = tempfile::tempdir().unwrap();
            let e = load(dir.path(), &QWEN, template, mtp);
            let kwargs = match template {
                NO_SWITCH => json!({BUDGET_KWARG: 8}),
                _ => json!({"enable_thinking": false}),
            };
            for choice in [one(), named()] {
                let reply = run(&e, ask(Some(choice.clone()), kwargs.clone())).await;
                check_one(&reply, &choice);
                assert_eq!(reply.reasoning.is_empty(), template == OWN_OFF, "{reply:?}");
                let c = &reply.calls[0];
                texts.push(format!("{} {} {}", reply.reasoning, c.name, c.arguments));
            }
            // More may follow the first call.
            let reply = run(&e, ask(Some(several()), kwargs)).await;
            assert!(!reply.calls.is_empty(), "{reply:?}");
        }
        replies.push(texts);
    }
    assert_eq!(replies[0], replies[1], "MTP changed the reply");
}

/// The end of the reply sampled in the reasoning closes it, before the call it is no choice, and
/// markup in the reasoning is not the call: a reply has its call unless `max_tokens` cut it.
#[tokio::test(flavor = "multi_thread")]
async fn no_reply_ends_before_its_call() {
    for (template, mtp) in [
        (NO_SWITCH, false),
        (NO_SWITCH, true),
        (OWN_OFF, true),
        (MODEL_THINKS, false),
        (MODEL_THINKS, true),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let e = load(dir.path(), &QWEN, template, mtp);
        let (mut called, mut without) = (0, 0);
        for seed in 0..16 {
            for choice in [one(), named()] {
                let mut req = ask(Some(choice.clone()), json!({}));
                req.sampling.temperature = 1000.0;
                req.sampling.seed = Some(seed);
                let reply = run(&e, req).await;
                if reply.reason == FinishReason::Length {
                    assert!(reply.calls.is_empty(), "{seed}: {reply:?}");
                    continue;
                }
                check_one(&reply, &choice);
                called += 1;
            }
            let mut req = ask(None, json!({}));
            req.sampling.temperature = 1000.0;
            req.sampling.seed = Some(seed);
            without += usize::from(run(&e, req).await.calls.is_empty());
        }
        assert!(called >= 16, "{template} {mtp}: {called} of 32 called");
        assert!(without > 0, "every reply calls a tool by itself");
    }
}

/// `max_tokens` inside the reasoning: `length`, and no call.
#[tokio::test(flavor = "multi_thread")]
async fn max_tokens_before_the_call_is_length() {
    let dir = tempfile::tempdir().unwrap();
    let e = load(dir.path(), &QWEN, NO_SWITCH, true);
    let mut req = ask(Some(one()), json!({BUDGET_KWARG: 8}));
    req.max_tokens = 4;
    let reply = run(&e, req).await;
    assert_eq!(reply.reason, FinishReason::Length);
    assert!(reply.calls.is_empty() && reply.text.is_empty(), "{reply:?}");
}

/// A stop string neither ends the reply before its call nor matches the engine's own text.
#[tokio::test(flavor = "multi_thread")]
async fn a_stop_string_waits_for_the_call() {
    let dir = tempfile::tempdir().unwrap();
    let e = load(dir.path(), &QWEN, OWN_OFF, false);
    let mut req = ask(Some(one()), json!({"enable_thinking": false}));
    req.stop = [" ", "\n", "\t", "\r"].map(Into::into).into();
    check_one(&run(&e, req).await, &one());
}

/// A call format without a grammar refuses the request; `auto` runs as before.
#[tokio::test(flavor = "multi_thread")]
async fn a_format_without_a_call_grammar_refuses() {
    let dir = tempfile::tempdir().unwrap();
    let e = load(dir.path(), &MISTRAL, NO_SWITCH, false);
    for choice in [several(), named()] {
        match e.generate(ask(Some(choice), json!({}))).map(|_| ()) {
            Err(EngineError::InvalidRequest(m)) => assert!(m.contains("tool_choice"), "{m}"),
            other => panic!("{other:?}"),
        }
    }
    let mut req = ask(None, json!({}));
    req.max_tokens = 8;
    run(&e, req).await;
}
