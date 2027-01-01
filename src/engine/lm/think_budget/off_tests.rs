//! A request that says no thinking ([`OFF_KWARG`], #1454): the template's own off where it has
//! one, rendered as before, else a budget of 0, with every template of the repo and through the
//! whole engine on a tiny model.

use std::path::Path;

use futures::StreamExt;
use serde_json::{Value, json};

use super::super::chat_format::ChatFormat;
use super::*;
use crate::chat_template::{ChatTemplate, caps};
use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use crate::engine::{
    BUDGET_KWARG, EFFORT_KWARG, Engine, FinishReason, GenerateRequest, Message, OFF_KWARG, Prompt,
    ResponseFormat, Role, SamplingParams, TokenEvent, Tool, Usage,
};
use crate::model::qwen35::tiny::{self, TinyConfig};
use crate::spec::{SpecConfig, SpecKind};

type Kwargs = serde_json::Map<String, Value>;

/// NemoChonk's levels: low, high (the default) and max, anything else refused, and no off.
/// Earlier replies keep their closed reasoning; the prompt opens the next one.
pub(super) const LEVELS_ONLY: &str = "{% set e = reasoning_effort | default('high', true) %}\
    {% if e not in ['low', 'high', 'max'] %}{{ raise_exception('low, high or max') }}{% endif %}\
    ({{ e }}){% for m in messages %}{% if m.role == 'assistant' %}[THINK][/THINK]{{ m.content }}\
    {% else %}({{ m.role }}){{ m.content }}{% endif %}{% endfor %}[THINK]";
/// Always opens `<think>`, reads nothing.
pub(super) const NO_SWITCH: &str =
    "{% for m in messages %}({{ m.role }}){{ m.content }}{% endfor %}<think>\n";
/// Qwen3.5's switch.
pub(super) const OWN_OFF: &str = "{% for m in messages %}({{ m.role }}){{ m.content }}{% endfor %}\
    {% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n\
    {% else %}<think>\n{% endif %}";

pub(super) const MISTRAL: [&str; 4] = ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"];
pub(super) const QWEN: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

pub(super) fn template(name: &str) -> ChatTemplate {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/chat_template/templates")
        .join(format!("{name}.jinja"));
    ChatTemplate::new(&std::fs::read_to_string(path).unwrap(), "", "").unwrap()
}

pub(super) fn user(text: &str) -> Message {
    Message {
        role: Some(Role::User),
        content: text.into(),
        ..Default::default()
    }
}

/// The prompt with the template variables `sent`, then `effort` and `off` as the engine puts
/// them in. The date is fixed for the templates that print it.
fn prompt(
    tpl: &ChatTemplate,
    switch: &Switch,
    sent: Value,
    effort: Option<&str>,
    off: bool,
) -> String {
    let mut kwargs: Kwargs = sent.as_object().unwrap().clone();
    kwargs.insert("current_date".into(), "2026-01-01".into());
    effort_kwargs(&mut kwargs, effort.map(Into::into), off, switch).unwrap();
    tpl.render(None, &[user("hi")], &[], true, &kwargs).unwrap()
}

/// Which templates have an off, and that every way to say it gives the same prompt there: the
/// one `enable_thinking: false` or `none` always gave.
#[test]
fn templates_with_an_off_keep_it() {
    let off = json!({"enable_thinking": false});
    for name in [
        "qwen3",
        "qwen36",
        "qwen4",
        "gemma4",
        "nemotron35",
        "deepseek41",
    ] {
        let tpl = template(name);
        let switch = Switch::of(Some(&caps::probe(&tpl)));
        assert!(switch.turns_off(), "{name}");
        let want = prompt(&tpl, &switch, off.clone(), None, false);
        for effort in [
            None,
            Some("none"),
            Some("off"),
            Some("high"),
            Some("medium"),
        ] {
            let got = prompt(&tpl, &switch, off.clone(), effort, true);
            assert_eq!(got, want, "{name} {effort:?}");
        }
        assert_ne!(
            prompt(&tpl, &switch, json!({"enable_thinking": true}), None, false),
            want,
            "{name}"
        );
    }
    // Inkling-2 reads no `enable_thinking`: its off is the effort `none`, however it was said.
    let tpl = template("inkling2");
    let switch = Switch::of(Some(&caps::probe(&tpl)));
    assert!(switch.turns_off());
    let want = prompt(&tpl, &switch, off.clone(), Some("none"), false);
    assert!(want.contains("Thinking effort level: 0<|end_message|>"));
    for effort in [None, Some("none"), Some("high")] {
        let got = prompt(&tpl, &switch, off.clone(), effort, true);
        assert_eq!(got, want, "{effort:?}");
    }
}

/// Templates without an off: the lowest level goes to the template and the engine does the rest.
#[test]
fn templates_without_an_off_get_their_lowest_level() {
    let levels_only = ChatTemplate::new(LEVELS_ONLY, "", "").unwrap();
    for (name, tpl) in [
        ("glm53", template("glm53")),
        ("muse15", template("muse15")),
        ("levels only", levels_only),
    ] {
        let switch = Switch::of(Some(&caps::probe(&tpl)));
        assert!(!switch.turns_off(), "{name}");
        let low = prompt(&tpl, &switch, json!({}), Some("low"), false);
        for effort in [None, Some("none"), Some("off"), Some("high")] {
            let got = prompt(
                &tpl,
                &switch,
                json!({"enable_thinking": false}),
                effort,
                true,
            );
            assert_eq!(got, low, "{name} {effort:?}");
        }
    }
    for tpl in [
        template("gemma3"),
        ChatTemplate::new(NO_SWITCH, "", "").unwrap(),
    ] {
        let switch = Switch::of(Some(&caps::probe(&tpl)));
        assert_eq!(switch, Switch::None);
        assert!(!switch.turns_off());
    }
}

/// `/v1/models`: off works on every model that reasons, and says when the engine does it.
#[test]
fn capabilities_say_who_turns_thinking_off() {
    let off = |tpl: &ChatTemplate, marks: bool| {
        let probe = caps::probe(tpl);
        let r = reasoning(&Switch::of(Some(&probe)), Some(&probe), marks);
        crate::api::openai::capabilities(false, &r, None)["effort"]["off"].clone()
    };
    let engine = json!({"supported": true, "enforced_by": "engine"});
    for name in [
        "qwen3",
        "qwen36",
        "qwen4",
        "gemma4",
        "nemotron35",
        "deepseek41",
        "inkling2",
    ] {
        assert_eq!(
            off(&template(name), true),
            json!({"supported": true}),
            "{name}"
        );
    }
    for name in ["glm53", "muse15"] {
        assert_eq!(off(&template(name), true), engine, "{name}");
        // Without reasoning markers nothing can end it.
        assert_eq!(off(&template(name), false), json!({"supported": false}));
    }
    for src in [LEVELS_ONLY, NO_SWITCH] {
        assert_eq!(off(&ChatTemplate::new(src, "", "").unwrap(), true), engine);
    }
    // No reasoning at all.
    assert_eq!(off(&template("gemma3"), false), json!({"supported": false}));
}

/// The tiny model with an MTP head, `markup` in its vocabulary and `template`.
pub(super) fn load(
    dir: &Path,
    markup: &'static [&'static str],
    template: &'static str,
    mtp: bool,
) -> LmEngine {
    let path = dir.join("tiny.gguf");
    let cfg = TinyConfig {
        seed: 7,
        mtp: true,
        user_tokens: markup,
        chat_template: Some(template),
        ..Default::default()
    };
    tiny::write(&path, &cfg).unwrap();
    let spec = if mtp {
        SpecConfig {
            kind: SpecKind::Mtp,
            k: 3,
            fixed: true,
            ..Default::default()
        }
    } else {
        SpecConfig::default()
    };
    LmEngine::load(LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 1024,
        threads: 1,
        max_seqs: 2,
        use_ref: true,
        tool_grammar: true,
        spec,
        ..LmConfig::new(path, DeviceChoice::Cpu)
    })
    .unwrap()
}

/// A greedy chat; `kwargs`: what the server hands the engine for the request.
pub(super) fn request(messages: Vec<Message>, kwargs: Value) -> GenerateRequest {
    let template_kwargs = kwargs.as_object().unwrap().clone();
    GenerateRequest {
        model: "tiny".into(),
        prompt: Prompt::Chat {
            system: None,
            messages,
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
        thinking: (template_kwargs.contains_key(OFF_KWARG)).then_some(false),
        response_format: None,
        template_kwargs,
        cancel: Default::default(),
        scheduling: Default::default(),
    }
}

#[derive(Debug, PartialEq)]
struct Reply {
    reasoning: String,
    text: String,
    reason: FinishReason,
}

async fn run(e: &LmEngine, req: GenerateRequest) -> (Reply, Usage) {
    let mut s = e.generate(req).unwrap();
    let (mut reasoning, mut text) = (String::new(), String::new());
    loop {
        match s.next().await.expect("a finish") {
            TokenEvent::Reasoning(t) => reasoning += &t,
            TokenEvent::Text(t) => text += &t,
            TokenEvent::Finished { reason, usage, .. } => {
                let reply = Reply {
                    reasoning,
                    text,
                    reason,
                };
                return (reply, usage);
            }
            TokenEvent::Error(e) => panic!("{e}"),
            _ => {}
        }
    }
}

fn question() -> Vec<Message> {
    vec![user(&"Which fox jumps over the lazy dog? ".repeat(8))]
}

/// Off is an answer without reasoning where the prompt opens it, the same as a budget of 0 with
/// the template's lowest level, with and without MTP drafts; a request that does not say thinks.
#[tokio::test(flavor = "multi_thread")]
async fn off_answers_without_reasoning_on_a_template_without_one() {
    let mut replies = Vec::new();
    for mtp in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let e = load(dir.path(), &MISTRAL, LEVELS_ONLY, mtp);
        let (silent, _) = run(&e, request(question(), json!({}))).await;
        assert!(!silent.reasoning.is_empty(), "{silent:?}");
        let (off, usage) = run(&e, request(question(), json!({OFF_KWARG: true}))).await;
        assert_eq!(off.reasoning, "");
        assert!(
            !off.text.is_empty() && !off.text.contains("THINK]"),
            "{off:?}"
        );
        assert_eq!(usage.spec.is_some(), mtp);
        for kwargs in [
            json!({OFF_KWARG: true, EFFORT_KWARG: "none"}),
            // Off wins over a level and a budget sent beside it.
            json!({OFF_KWARG: true, EFFORT_KWARG: "high", BUDGET_KWARG: 8}),
            json!({EFFORT_KWARG: "low", BUDGET_KWARG: 0}),
        ] {
            let (same, _) = run(&e, request(question(), kwargs.clone())).await;
            assert_eq!(same, off, "{kwargs}");
        }
        replies.push((silent, off));
    }
    assert_eq!(replies[0], replies[1], "MTP changed the text");
}

/// The next turn resumes from the first one's cache and answers as a server that never saw it.
#[tokio::test(flavor = "multi_thread")]
async fn the_next_turn_of_an_off_chat_is_cached() {
    let dir = tempfile::tempdir().unwrap();
    let e = load(dir.path(), &MISTRAL, LEVELS_ONLY, true);
    let (first, _) = run(&e, request(question(), json!({OFF_KWARG: true}))).await;
    let mut chat = question();
    chat.push(Message {
        role: Some(Role::Assistant),
        content: first.text,
        ..Default::default()
    });
    chat.push(user("And then?"));
    let (warm, usage) = run(&e, request(chat.clone(), json!({OFF_KWARG: true}))).await;
    assert!(usage.cached_tokens > 0);
    assert_eq!(warm.reasoning, "");
    drop(e);
    let e = load(dir.path(), &MISTRAL, LEVELS_ONLY, true);
    let (cold, usage) = run(&e, request(chat, json!({OFF_KWARG: true}))).await;
    assert_eq!(usage.cached_tokens, 0);
    assert_eq!(warm, cold);
}

/// Qwen's close ends in a blank line: it is not the start of the answer, and a stop string does
/// not match it. JSON output keeps its grammar, strict tools and `--tool-grammar` change nothing.
#[tokio::test(flavor = "multi_thread")]
async fn the_close_stays_out_of_the_answer() {
    let dir = tempfile::tempdir().unwrap();
    let e = load(dir.path(), &QWEN, NO_SWITCH, true);
    let (off, _) = run(&e, request(question(), json!({OFF_KWARG: true}))).await;
    assert_eq!(off.reasoning, "");
    assert!(!off.text.is_empty() && !off.text.starts_with(char::is_whitespace));

    let mut req = request(question(), json!({OFF_KWARG: true}));
    req.stop = vec!["\n".into()];
    let (stopped, _) = run(&e, req).await;
    assert_eq!(stopped.text, off.text.split('\n').next().unwrap());

    let mut req = request(question(), json!({OFF_KWARG: true}));
    let Prompt::Chat { tools, .. } = &mut req.prompt else {
        unreachable!()
    };
    tools.push(Tool {
        name: "look".into(),
        description: None,
        parameters: json!({"type": "object", "properties": {}}),
        strict: true,
    });
    let (with_tools, _) = run(&e, req).await;
    assert_eq!(with_tools, off, "the template prints no tools");

    let mut req = request(question(), json!({OFF_KWARG: true}));
    req.response_format = Some(ResponseFormat::JsonSchema(json!({"const": {"ok": true}})));
    req.ignore_eos = false;
    let (json, _) = run(&e, req).await;
    assert_eq!(
        (json.reasoning.as_str(), json.text.as_str()),
        ("", r#"{"ok":true}"#)
    );
}

/// A row of NaNs under a token the budget forces ends the request too (#1496): the model has
/// nothing valid to go on from.
#[tokio::test(flavor = "multi_thread")]
async fn a_nan_row_under_the_forced_close_ends_the_request() {
    let dir = tempfile::tempdir().unwrap();
    let e = load(dir.path(), &QWEN, NO_SWITCH, false);
    let mut sampled = request(question(), json!({BUDGET_KWARG: 0}));
    sampled.sampling.temperature = 0.8;
    sampled.sampling.seed = Some(3);
    let mut scored = request(question(), json!({BUDGET_KWARG: 0}));
    scored.sampling.logprobs = Some(2);
    for req in [sampled, scored] {
        let n = e.prepare(req.clone()).unwrap().prompt.len();
        // The first token of the close, and its second.
        for at in [n, n + 1] {
            *e.faults().nan_after.lock().unwrap() = Some((n, at));
            let mut s = e.generate(req.clone()).unwrap();
            let error = loop {
                match s.next().await.expect("an end") {
                    TokenEvent::Error(e) => break e.to_string(),
                    TokenEvent::Finished { .. } => panic!("finished, NaN after {at} of {n}"),
                    _ => {}
                }
            };
            assert!(error.contains(&format!("after {at} tokens")), "{error}");
        }
        *e.faults().nan_after.lock().unwrap() = None;
        // Without the NaNs it finishes.
        run(&e, req).await;
    }
}

/// A template with its own off runs without a budget: nothing of the engine's is in the way.
#[tokio::test(flavor = "multi_thread")]
async fn the_templates_own_off_gets_no_budget() {
    let dir = tempfile::tempdir().unwrap();
    let e = load(dir.path(), &QWEN, OWN_OFF, false);
    let off = request(question(), json!({OFF_KWARG: true}));
    assert_eq!(e.prepare(off.clone()).unwrap().budget, None);
    // The same request before the mark existed.
    let mut before = off.clone();
    before.template_kwargs.clear();
    let (a, b) = (e.prepare(off).unwrap(), e.prepare(before).unwrap());
    assert_eq!((a.prompt, a.budget), (b.prompt, b.budget));
    // `minimal` and JSON output say `thinking: false` without the mark: no budget from it.
    drop(e);
    let e = load(dir.path(), &MISTRAL, LEVELS_ONLY, false);
    let mut unmarked = request(question(), json!({}));
    unmarked.thinking = Some(false);
    assert_eq!(e.prepare(unmarked).unwrap().budget, None);
    let off = request(question(), json!({OFF_KWARG: true}));
    assert_eq!(e.prepare(off).unwrap().budget, Some(0));
}

/// A reply whose reasoning is closed as soon as it opens, then `after`, through the format's
/// parsers: no reasoning, and the calls and the answer whole.
fn closed_reply(markup: &[&str], pre: &str, opened: bool, after: &str) -> Vec<TokenEvent> {
    let tok = super::tests::tokenizer(markup, &["\u{10a}"], pre);
    let format = ChatFormat::detect(&tok);
    let marks = format.think_marks().unwrap();
    let mut budget = ThinkBudget::new(marks, &tok, 0, opened);
    let mut reply = String::new();
    if !opened {
        budget.accept(marks.open_close().0);
        reply += &super::tests::text(&tok, &[marks.open_close().0]);
    }
    while let Some(t) = budget.forced() {
        budget.accept(t);
        reply += &super::tests::text(&tok, &[t]);
    }
    reply += after;
    let tools = [Tool {
        name: "look".into(),
        description: None,
        parameters: json!({"type": "object", "properties": {"n": {"type": "integer"}}}),
        strict: false,
    }];
    let mut reasoning = format.reasoning_parser(opened, &tools, false);
    // As the engine does for a budget of 0 in a prompt that opened the reasoning.
    if opened {
        reasoning = reasoning.with_first_newline_dropped();
    }
    let mut calls = format.tool_parser(&tools, false);
    let mut events = Vec::new();
    let mut through = |evs: Vec<TokenEvent>, events: &mut Vec<TokenEvent>| {
        for ev in evs {
            match ev {
                TokenEvent::Text(t) => events.extend(calls.push(&t)),
                ev => events.push(ev),
            }
        }
    };
    for c in reply.chars() {
        through(reasoning.push(&c.to_string()), &mut events);
    }
    through(reasoning.finish(), &mut events);
    events.extend(calls.finish());
    events
}

#[test]
fn tool_calls_follow_a_closed_reasoning() {
    let glm = [
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<arg_key>",
        "<arg_value>",
    ];
    let cases: [(&[&str], &str, bool, &str); 4] = [
        (
            &MISTRAL,
            "tekken-num3",
            false,
            "[TOOL_CALLS]look[ARGS]{\"n\": 3}",
        ),
        (
            &glm,
            "glm4",
            true,
            "<tool_call>look<arg_key>n</arg_key><arg_value>3</arg_value></tool_call>",
        ),
        (
            &QWEN,
            "qwen2",
            true,
            "<tool_call>\n<function=look>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            &QWEN,
            "qwen2",
            false,
            "<tool_call>\n<function=look>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>",
        ),
    ];
    for (markup, pre, opened, call) in cases {
        let events = closed_reply(markup, pre, opened, call);
        let calls: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                TokenEvent::ToolCall(c) => Some((c.name.as_str(), c.arguments.as_str())),
                TokenEvent::Text(t) => {
                    assert_eq!(t.trim(), "", "{pre}: {events:?}");
                    None
                }
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1, "{pre}: {events:?}");
        assert_eq!(calls[0].0, "look");
        assert_eq!(
            serde_json::from_str::<Value>(calls[0].1).unwrap(),
            json!({"n": 3})
        );
        let reasoning: String = events
            .iter()
            .filter_map(|e| match e {
                TokenEvent::Reasoning(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "", "{pre}: {events:?}");
    }
}
