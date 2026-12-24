use super::super::chat_format::ChatFormat;
use super::*;
use crate::engine::TokenEvent;
use crate::engine::tool_parser::{ToolParser, inkling, muse};
use crate::gguf::{GgufFile, GgufWriter, Value};

/// A byte-level vocabulary: `special` control tokens first, then plain ones.
pub(super) fn tokenizer(special: &[&str], plain: &[&str], pre: &str) -> Tokenizer {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vocab.gguf");
    let tokens: Vec<&str> = special.iter().chain(plain).copied().collect();
    let types = (0..tokens.len())
        .map(|i| Value::I32(if i < special.len() { 3 } else { 1 }))
        .collect();
    let mut writer = GgufWriter::new();
    for (key, value) in [
        ("tokenizer.ggml.model", Value::String("gpt2".into())),
        ("tokenizer.ggml.pre", Value::String(pre.into())),
        (
            "tokenizer.ggml.tokens",
            Value::Array(tokens.iter().map(|t| Value::String((*t).into())).collect()),
        ),
        ("tokenizer.ggml.token_type", Value::Array(types)),
        ("tokenizer.ggml.merges", Value::Array(vec![])),
    ] {
        writer.set(key, &value).unwrap();
    }
    writer.write(&path).unwrap();
    Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap()
}

fn shipped(file: &str) -> Tokenizer {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file);
    Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap()
}

fn id(tok: &Tokenizer, t: &str) -> u32 {
    tok.token_id(t).unwrap_or_else(|| panic!("no token {t:?}"))
}

pub(super) fn text(tok: &Tokenizer, ids: &[u32]) -> String {
    let bytes: Vec<u8> = ids
        .iter()
        .flat_map(|&t| tok.token_to_piece(t).to_vec())
        .collect();
    String::from_utf8(bytes).unwrap()
}

/// A decode loop: the model writes `think` until its reasoning is closed (by itself after
/// `natural` tokens, or by the budget), then `answer`. Returns the tokens kept, each step
/// taking the budget's token when it has one.
fn decode(b: &mut ThinkBudget, think: u32, natural: &[u32], answer: &[u32]) -> Vec<u32> {
    let close = b.marks.close;
    let (mut kept, mut answer, mut natural) = (Vec::new(), answer.iter(), natural.iter());
    loop {
        // The model's token is only drawn when the budget has none to put in its place.
        let t = match b.forced() {
            Some(t) => t,
            None if kept.contains(&close) => match answer.next() {
                Some(&t) => t,
                None => return kept,
            },
            None => natural.next().copied().unwrap_or(think),
        };
        b.accept(t);
        kept.push(t);
        assert!(kept.len() < 10_000, "the reasoning never closed");
    }
}

/// Reasoning events kept, text events through the tool parser when there is one.
fn route(
    events: &mut Vec<TokenEvent>,
    evs: Vec<TokenEvent>,
    tools: &mut Option<Box<dyn ToolParser>>,
) {
    for ev in evs {
        match (ev, tools.as_mut()) {
            (TokenEvent::Text(t), Some(p)) => events.extend(p.push(&t)),
            (ev, _) => events.push(ev),
        }
    }
}

/// The reply's text through the format's parsers a character at a time, as streamed:
/// `(reasoning, answer)`.
fn stream(format: &ChatFormat, inside: Option<bool>, reply: &str) -> (String, String) {
    let mut reasoning = inside.map(|i| format.reasoning_parser(i, &[], false));
    let mut tools = format.framed().then(|| format.tool_parser(&[], false));
    let mut events = Vec::new();
    for c in reply.chars() {
        let evs = match &mut reasoning {
            Some(r) => r.push(&c.to_string()),
            None => vec![TokenEvent::Text(c.to_string())],
        };
        route(&mut events, evs, &mut tools);
    }
    if let Some(r) = &mut reasoning {
        let evs = r.finish();
        route(&mut events, evs, &mut tools);
    }
    if let Some(p) = &mut tools {
        events.extend(p.finish());
    }
    let (mut thought, mut answer) = (String::new(), String::new());
    for ev in events {
        match ev {
            TokenEvent::Reasoning(t) => thought.push_str(&t),
            TokenEvent::Text(t) => answer.push_str(&t),
            other => panic!("unexpected event: {other:?}"),
        }
    }
    (thought, answer)
}

/// Qwen: `<think>`/`</think>` with `\n</think>\n\n` written, as the template closes it.
fn qwen() -> Tokenizer {
    tokenizer(
        &[
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
        ],
        &["Ċ", "a", "answer", "Ã", "©"],
        "qwen2",
    )
}

#[test]
fn each_format_closes_its_reasoning_its_own_way() {
    let tok = qwen();
    let format = ChatFormat::detect(&tok);
    let marks = format.think_marks().unwrap();
    assert_eq!(text(&tok, marks.inject()), "\n</think>\n\n");
    assert!(marks.inject().contains(&id(&tok, "</think>")));

    let glm = tokenizer(
        &[
            "<think>",
            "</think>",
            "<tool_call>",
            "<arg_key>",
            "<arg_value>",
        ],
        &[],
        "glm4",
    );
    let marks = ChatFormat::detect(&glm).think_marks().cloned().unwrap();
    assert_eq!(marks.inject(), [id(&glm, "</think>")]);

    let gemma = shipped("ggml-vocab-gemma-4.gguf");
    let marks = ChatFormat::detect(&gemma).think_marks().cloned().unwrap();
    assert_eq!(marks.inject(), [id(&gemma, "<channel|>")]);

    let ink = tokenizer(&inkling::MARKUP, &["a"], "inkling2");
    let marks = ChatFormat::detect(&ink).think_marks().cloned().unwrap();
    assert_eq!(marks.inject(), [id(&ink, inkling::END)]);

    let m = tokenizer(&muse::MARKUP, &["a"], "llama4");
    let marks = ChatFormat::detect(&m).think_marks().cloned().unwrap();
    assert_eq!(marks.inject(), [id(&m, muse::EOM)]);

    // No reasoning markers, no budget.
    let plain = tokenizer(&["<|im_end|>"], &["a"], "qwen2");
    assert!(ChatFormat::detect(&plain).think_marks().is_none());
}

#[test]
fn qwen_reasoning_stops_at_the_budget_and_the_answer_follows() {
    let tok = qwen();
    let format = ChatFormat::detect(&tok);
    let marks = format.think_marks().unwrap();
    let (a, answer) = (id(&tok, "a"), id(&tok, "answer"));
    for budget in [0, 1, 5, 64] {
        // The prompt opened `<think>\n`.
        let mut b = ThinkBudget::new(marks, &tok, budget, true);
        let kept = decode(&mut b, a, &[], &[answer]);
        assert_eq!(b.used(), budget);
        assert!(!b.inside());
        let reply = text(&tok, &kept);
        assert_eq!(
            reply,
            format!("{}\n</think>\n\nanswer", "a".repeat(budget as usize))
        );
        let (thought, text) = stream(&format, Some(true), &reply);
        assert_eq!(thought.trim(), "a".repeat(budget as usize), "{budget}");
        assert_eq!(text.trim(), "answer", "{budget}");
    }
}

#[test]
fn a_budget_larger_than_the_reasoning_changes_nothing() {
    let tok = qwen();
    let format = ChatFormat::detect(&tok);
    let marks = format.think_marks().unwrap();
    let (a, answer, close) = (id(&tok, "a"), id(&tok, "answer"), id(&tok, "</think>"));
    let natural = [a, a, a, close];
    let mut b = ThinkBudget::new(marks, &tok, 4, true);
    let kept = decode(&mut b, a, &natural, &[answer, answer]);
    assert_eq!(kept, [a, a, a, close, answer, answer]);
    assert_eq!(b.used(), 3);
    // Spent, but closed: nothing more is replaced, not even a later `</think>`.
    assert!(b.forced().is_none());
}

#[test]
fn reasoning_the_model_opens_counts_from_its_opener() {
    let tok = qwen();
    let marks = ChatFormat::detect(&tok).think_marks().cloned().unwrap();
    let (a, open, close) = (id(&tok, "a"), id(&tok, "<think>"), id(&tok, "</think>"));
    let mut b = ThinkBudget::new(&marks, &tok, 2, false);
    // Outside the reasoning nothing counts.
    for _ in 0..5 {
        assert!(b.forced().is_none());
        b.accept(a);
    }
    b.accept(open);
    assert!(b.inside());
    b.accept(a);
    b.accept(a);
    let mut closed = Vec::new();
    while let Some(t) = b.forced() {
        b.accept(t);
        closed.push(t);
    }
    assert_eq!(closed, marks.inject());
    assert!(closed.contains(&close));
    assert_eq!(b.used(), 2);
}

#[test]
fn the_close_waits_for_a_whole_character() {
    let tok = qwen();
    let marks = ChatFormat::detect(&tok).think_marks().cloned().unwrap();
    // `Ã` `©` are the two bytes of `é`.
    let (lead, cont) = (id(&tok, "Ã"), id(&tok, "©"));
    let mut b = ThinkBudget::new(&marks, &tok, 1, true);
    b.accept(lead);
    assert_eq!(b.used(), 1);
    assert!(b.forced().is_none(), "not inside `é`");
    b.accept(cont);
    assert_eq!(b.forced(), Some(marks.inject()[0]));
}

#[test]
fn drafts_end_where_the_budget_replaces_a_token() {
    let tok = qwen();
    let marks = ChatFormat::detect(&tok).think_marks().cloned().unwrap();
    let (a, open, close) = (id(&tok, "a"), id(&tok, "<think>"), id(&tok, "</think>"));
    // 3 left: 3 drafts kept, the step's 4th token is the close.
    let b = ThinkBudget::new(&marks, &tok, 3, true);
    let mut drafts = vec![a; 8];
    b.cut(&mut drafts);
    assert_eq!(drafts.len(), 3);
    // The model closing first keeps every draft.
    let mut drafts = vec![a, close, a, a, a, a];
    b.cut(&mut drafts);
    assert_eq!(drafts.len(), 6);
    // Spent: none.
    let mut b = ThinkBudget::new(&marks, &tok, 0, true);
    let mut drafts = vec![a; 4];
    b.cut(&mut drafts);
    assert!(drafts.is_empty());
    // Closing: none either, a token per step.
    b.accept(b.forced().unwrap());
    let mut drafts = vec![a; 4];
    b.cut(&mut drafts);
    assert!(drafts.is_empty());
    // Outside: drafts that open the reasoning end with its budget there.
    let b = ThinkBudget::new(&marks, &tok, 1, false);
    let mut drafts = vec![a, a];
    b.cut(&mut drafts);
    assert_eq!(drafts.len(), 2);
    let mut drafts = vec![a, open, a, a, a];
    b.cut(&mut drafts);
    assert_eq!(drafts, [a, open, a]);
}

#[test]
fn gemma_counts_the_thought_channel_only() {
    let tok = shipped("ggml-vocab-gemma-4.gguf");
    let format = ChatFormat::detect(&tok);
    let marks = format.think_marks().cloned().unwrap();
    let (open, close) = (id(&tok, "<|channel>"), id(&tok, "<channel|>"));
    let words = |s: &str| tok.encode_with(s, false, false);
    let mut b = ThinkBudget::new(&marks, &tok, 4, false);
    let mut kept = vec![open];
    b.accept(open);
    for t in words("thought") {
        assert!(b.forced().is_none());
        b.accept(t);
        kept.push(t);
    }
    assert!(b.inside());
    assert_eq!(b.used(), 0, "the channel's name is not reasoning");
    let think = words("\nplan the answer carefully and at length");
    let mut think = think.iter();
    while let Some(t) = b.forced().or_else(|| think.next().copied()) {
        let forced = b.forced().is_some();
        b.accept(t);
        kept.push(t);
        if forced {
            break;
        }
    }
    assert_eq!(kept.last(), Some(&close));
    assert_eq!(b.used(), 4);
    kept.extend(words("Paris."));
    let (thought, answer) = stream(&format, Some(false), &text(&tok, &kept));
    // The parser drops the newline after the channel's name.
    let counted = text(&tok, &kept[1 + words("thought").len()..][..4]);
    assert_eq!(thought, counted.trim_start_matches('\n'));
    assert_eq!(answer, "Paris.");
    // Another channel's name: not reasoning.
    let mut b = ThinkBudget::new(&marks, &tok, 0, false);
    b.accept(open);
    for t in words("final") {
        b.accept(t);
    }
    assert!(!b.inside() && b.forced().is_none());
    // The prompt opened the channel (after a tool response): inside from the start.
    let b = ThinkBudget::new(&marks, &tok, 0, true);
    assert_eq!(b.forced(), Some(close));
}

#[test]
fn inkling_closes_the_thinking_message_and_the_answer_message_follows() {
    let tok = tokenizer(&inkling::MARKUP, &["a", "answer"], "inkling2");
    let format = ChatFormat::detect(&tok);
    let marks = format.think_marks().unwrap();
    let (msg, thinking, end, text_part) = (
        id(&tok, inkling::MESSAGE),
        id(&tok, inkling::THINKING),
        id(&tok, inkling::END),
        id(&tok, inkling::MARKUP[3]),
    );
    let (a, answer) = (id(&tok, "a"), id(&tok, "answer"));
    for budget in [0, 3] {
        let mut b = ThinkBudget::new(marks, &tok, budget, false);
        let kept = decode(&mut b, a, &[msg, thinking], &[msg, text_part, answer, end]);
        assert_eq!(b.used(), budget);
        let (thought, text) = stream(&format, Some(false), &text(&tok, &kept));
        assert_eq!(
            (thought.as_str(), text.as_str()),
            ("a".repeat(budget as usize).as_str(), "answer")
        );
    }
}

#[test]
fn muse_counts_messages_to_self_only() {
    let tok = tokenizer(
        &muse::MARKUP,
        &["a", "answer", "Ġto=self", "Ġto=user", "assistant"],
        "llama4",
    );
    let format = ChatFormat::detect(&tok);
    let marks = format.think_marks().unwrap();
    let (start, message, eom) = (
        id(&tok, muse::START),
        id(&tok, muse::MESSAGE),
        id(&tok, muse::EOM),
    );
    let (a, answer) = (id(&tok, "a"), id(&tok, "answer"));
    let (to_self, to_user, assistant) = (
        id(&tok, "Ġto=self"),
        id(&tok, "Ġto=user"),
        id(&tok, "assistant"),
    );
    for budget in [0, 2, 64] {
        // The reply starts in the first message's header.
        let mut b = ThinkBudget::new(marks, &tok, budget, false);
        let kept = decode(
            &mut b,
            a,
            &[to_self, message],
            // (`<|eot|>`, a stop token, ends the reply before its text.)
            &[start, assistant, to_user, message, answer],
        );
        assert_eq!(b.used(), budget);
        let reply = text(&tok, &kept);
        let (thought, text) = stream(&format, None, &reply);
        assert_eq!(thought, "a".repeat(budget as usize), "{reply}");
        assert_eq!(text, "answer", "{reply}");
    }
    // The answer's message is not counted.
    let mut b = ThinkBudget::new(marks, &tok, 0, false);
    for t in [to_user, message, a, a, a, eom] {
        assert!(b.forced().is_none());
        b.accept(t);
    }
    assert_eq!(b.used(), 0);
    // Nor is a reply without framing, however long.
    let mut b = ThinkBudget::new(marks, &tok, 0, false);
    for _ in 0..100 {
        assert!(b.forced().is_none());
        b.accept(a);
    }
}

/// A template's switch, from its probe.
fn switch_of(tpl: &crate::chat_template::ChatTemplate) -> Switch {
    Switch::of(Some(&crate::chat_template::caps::probe(tpl)))
}

#[test]
fn the_effort_goes_to_the_templates_switch_or_becomes_a_budget() {
    let tpl = |src: &str| crate::chat_template::ChatTemplate::new(src, "", "").unwrap();
    assert_eq!(
        switch_of(&tpl("{% if enable_thinking %}<think>{% endif %}")),
        Switch::Native { turns_off: true }
    );
    assert!(matches!(
        switch_of(&tpl("{{ enable_thinking }}{{ reasoning_effort }}")),
        Switch::Template(_)
    ));
    assert!(matches!(
        switch_of(&tpl("{% set rs = reasoning_strength %}{{ rs }}")),
        Switch::Template(_)
    ));
    assert_eq!(switch_of(&tpl("{{ '<think>\\n' }}")), Switch::None);
    assert_eq!(Switch::of(None), Switch::None);
    assert_eq!(effort_budget("none"), Some(0));
    assert_eq!(effort_budget("off"), Some(0));
    assert_eq!(effort_budget("low"), Some(1024));
    assert_eq!(effort_budget("medium"), Some(4096));
    assert_eq!(effort_budget("high"), Some(16384));
    assert_eq!(effort_budget("max"), None);
}

/// A shipped chat template fixture and its source.
fn fixture(name: &str, bos: &str, eos: &str) -> (crate::chat_template::ChatTemplate, String) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/chat_template/templates")
        .join(format!("{name}.jinja"));
    let src = std::fs::read_to_string(path).unwrap();
    let tpl = crate::chat_template::ChatTemplate::new(&src, bos, eos).unwrap();
    (tpl, src)
}

type Kwargs = serde_json::Map<String, serde_json::Value>;

fn render_kwargs(tpl: &crate::chat_template::ChatTemplate, kwargs: &Kwargs) -> String {
    let user = crate::engine::Message {
        role: Some(crate::engine::Role::User),
        content: "Write a haiku about rain.".into(),
        ..Default::default()
    };
    tpl.render(None, &[user], &[], true, kwargs).unwrap()
}

/// The prompt a chat renders to with top-level `reasoning_effort` `effort` and the client's
/// `chat_template_kwargs` `client`, the way the server and `render` build the variables:
/// `enable_thinking` from the effort unless the client set it, then [`effort_kwargs`]. `Err`:
/// the request's 400.
fn render_effort(
    tpl: &crate::chat_template::ChatTemplate,
    switch: &Switch,
    effort: Option<&str>,
    client: &[(&str, serde_json::Value)],
) -> Result<String, String> {
    let mut kwargs: Kwargs = client
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.clone()))
        .collect();
    if let Some(e) = effort
        && !kwargs.contains_key("enable_thinking")
    {
        let on = !matches!(e, "none" | "minimal" | "off");
        kwargs.insert("enable_thinking".into(), on.into());
    }
    effort_kwargs(&mut kwargs, effort.map(Into::into), false, switch)?;
    Ok(render_kwargs(tpl, &kwargs))
}

/// The pieces of a rendered prompt (split at each `<|`) that hold `needle`, trimmed.
fn lines_with<'a>(text: &'a str, needle: &str) -> Vec<&'a str> {
    text.split("<|")
        .filter(|l| l.contains(needle))
        .map(str::trim)
        .collect()
}

/// #1420: Qwen4-35B-A3B's own levels reach its template; the others are refused.
#[test]
fn qwen4_takes_its_own_levels() {
    let (tpl, _) = fixture("qwen4", "", "<|im_end|>");
    let switch = switch_of(&tpl);
    assert!(matches!(switch, Switch::Template(_)));
    let effort_line = |effort: Option<&str>| {
        let got = render_effort(&tpl, &switch, effort, &[]).unwrap();
        lines_with(&got, "Reasoning effort")[0].to_string()
    };
    assert_eq!(
        effort_line(None),
        "im_start|>system\nReasoning effort is set to high."
    );
    for level in ["low", "high", "xhigh"] {
        assert_eq!(
            effort_line(Some(level)),
            format!("im_start|>system\nReasoning effort is set to {level}."),
        );
    }
    // No reasoning is the template's own `off`.
    for none in ["none", "off"] {
        assert_eq!(
            effort_line(Some(none)),
            "im_start|>system\nReasoning effort is set to off."
        );
    }
    // What the template raises on is the request's 400.
    for rejected in ["minimal", "medium", "max"] {
        let err = render_effort(&tpl, &switch, Some(rejected), &[]).unwrap_err();
        assert!(err.contains("levels: low, high, xhigh"), "{err}");
    }
    // The client's own kwarg wins over the top-level effort.
    let got = render_effort(
        &tpl,
        &switch,
        Some("low"),
        &[("reasoning_effort", "xhigh".into())],
    )
    .unwrap();
    assert!(got.contains("Reasoning effort is set to xhigh."));
}

/// A kwarg the template does not read leaves the top-level effort alone; one it reads wins.
#[test]
fn only_the_kwargs_the_template_reads_override_the_effort() {
    let tpl = crate::chat_template::ChatTemplate::new(
        "{% if reasoning_effort == 'medium' %}medium{% else %}other{% endif %}",
        "",
        "",
    )
    .unwrap();
    let switch = switch_of(&tpl);
    assert!(
        matches!(switch, Switch::Template(_)),
        "medium alone still counts"
    );
    let strength = [("reasoning_strength", "low".into())];
    assert_eq!(
        render_effort(&tpl, &switch, Some("medium"), &strength).unwrap(),
        "medium"
    );
    let effort = [("reasoning_effort", "low".into())];
    assert_eq!(
        render_effort(&tpl, &switch, Some("medium"), &effort).unwrap(),
        "other"
    );
}

#[test]
fn glm_takes_low_and_high_and_runs_the_rest_at_max() {
    let (tpl, _) = fixture("glm53", "", "<|endoftext|>");
    let switch = switch_of(&tpl);
    let line = |effort: Option<&str>| {
        let got = render_effort(&tpl, &switch, effort, &[]).unwrap();
        lines_with(&got, "Reasoning Effort")[0].to_string()
    };
    assert_eq!(line(None), "system|>Reasoning Effort: Max");
    assert_eq!(line(Some("low")), "system|>Reasoning Effort: Low");
    assert_eq!(line(Some("high")), "system|>Reasoning Effort: High");
    // Not its levels: the template's own Max, as before for xhigh and max.
    for effort in ["medium", "xhigh", "max", "bogus"] {
        assert_eq!(
            line(Some(effort)),
            "system|>Reasoning Effort: Max",
            "{effort}"
        );
    }
    // No reasoning: its lowest level.
    assert_eq!(line(Some("none")), "system|>Reasoning Effort: Low");
    let got = render_effort(
        &tpl,
        &switch,
        Some("low"),
        &[("reasoning_effort", "high".into())],
    )
    .unwrap();
    assert_eq!(
        lines_with(&got, "Reasoning Effort"),
        ["system|>Reasoning Effort: High"]
    );
}

#[test]
fn inkling_takes_the_effort_as_sent() {
    let (tpl, _) = fixture("inkling2", "", "<|content_model_end_sampling|>");
    let switch = switch_of(&tpl);
    let default = render_kwargs(&tpl, &Kwargs::new());
    assert_eq!(render_effort(&tpl, &switch, None, &[]).unwrap(), default);
    assert!(default.contains("Thinking effort level: 0.9<|end_message|>"));
    for (effort, level) in [
        ("none", "0"),
        ("minimal", "0.1"),
        ("low", "0.2"),
        ("medium", "0.7"),
        ("high", "0.9"),
        ("xhigh", "0.99"),
        ("max", "0.99"),
    ] {
        let got = render_effort(&tpl, &switch, Some(effort), &[]).unwrap();
        assert!(
            got.contains(&format!("Thinking effort level: {level}<|end_message|>")),
            "{effort}: {got}"
        );
    }
}

#[test]
fn templates_with_enable_thinking_only_get_no_effort() {
    for (name, bos, eos) in [("qwen3", "", "<|im_end|>"), ("gemma4", "<bos>", "<eos>")] {
        let (tpl, _) = fixture(name, bos, eos);
        let switch = switch_of(&tpl);
        assert_eq!(switch, Switch::Native { turns_off: true }, "{name}");
        // Every effort is only `enable_thinking`, as before.
        for effort in ["none", "minimal", "low", "medium", "high", "xhigh", "max"] {
            let mut thinking = Kwargs::new();
            thinking.insert(
                "enable_thinking".into(),
                (!matches!(effort, "none" | "minimal")).into(),
            );
            assert_eq!(
                render_effort(&tpl, &switch, Some(effort), &[]).unwrap(),
                render_kwargs(&tpl, &thinking),
                "{name} {effort}"
            );
        }
    }
}

/// DeepSeek-V4.1's `reasoning_effort` (low, high, max) now reaches it, next to
/// `enable_thinking`.
#[test]
fn deepseek_takes_its_own_levels() {
    let (tpl, _) = fixture(
        "deepseek41",
        "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>",
        "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
    );
    let switch = switch_of(&tpl);
    let Switch::Template(caps) = &switch else {
        panic!("{switch:?}")
    };
    assert_eq!(caps.reasoning_effort_levels, ["low", "high", "max"]);
    assert_eq!(
        caps.reasoning_effort_rejected,
        ["minimal", "medium", "xhigh"]
    );
    for level in ["low", "high", "max"] {
        let mut sent = Kwargs::new();
        sent.insert("enable_thinking".into(), true.into());
        sent.insert("reasoning_effort".into(), level.into());
        assert_eq!(
            render_effort(&tpl, &switch, Some(level), &[]).unwrap(),
            render_kwargs(&tpl, &sent),
            "{level}"
        );
    }
    assert!(render_effort(&tpl, &switch, Some("medium"), &[]).is_err());
    assert!(render_effort(&tpl, &switch, Some("none"), &[]).is_ok());
}

#[test]
fn muse_takes_the_effort_as_its_strength() {
    let tpl = crate::chat_template::ChatTemplate::new(
        "{{ reasoning_strength }}|{{ reasoning_effort }}",
        "",
        "",
    )
    .unwrap();
    let switch = switch_of(&tpl);
    let mut kwargs = Kwargs::new();
    effort_kwargs(&mut kwargs, Some("medium".into()), false, &switch).unwrap();
    assert_eq!(kwargs["reasoning_strength"], "medium");
    assert_eq!(kwargs["reasoning_effort"], "medium");
    let mut kwargs = Kwargs::new();
    kwargs.insert("reasoning_strength".into(), "low".into());
    effort_kwargs(&mut kwargs, Some("high".into()), false, &switch).unwrap();
    assert_eq!(kwargs["reasoning_strength"], "low");
    let mut kwargs = Kwargs::new();
    effort_kwargs(&mut kwargs, None, false, &switch).unwrap();
    assert!(kwargs.is_empty());
}

#[test]
fn muse15_takes_its_four_levels() {
    let (tpl, _) = fixture("muse15", "<|begin_of_text|>", "<|eot|>");
    let switch = switch_of(&tpl);
    // A fixed date: the template prints `strftime_now` otherwise, which can change between
    // renders at midnight.
    let date = ("current_date", serde_json::Value::from("2026-01-01"));
    let xhigh = render_effort(&tpl, &switch, None, std::slice::from_ref(&date)).unwrap();
    assert!(xhigh.contains("Reasoning strength: 512."));
    for (effort, n) in [
        ("none", 8),
        ("low", 8),
        ("medium", 32),
        ("high", 256),
        ("xhigh", 512),
    ] {
        let got = render_effort(&tpl, &switch, Some(effort), std::slice::from_ref(&date)).unwrap();
        assert!(
            got.contains(&format!("Reasoning strength: {n}.")),
            "{effort}"
        );
        assert_eq!(
            got.replace(
                &format!("Reasoning strength: {n}."),
                "Reasoning strength: 512."
            ),
            xhigh,
            "{effort}"
        );
    }
    for rejected in ["minimal", "max"] {
        assert!(render_effort(&tpl, &switch, Some(rejected), std::slice::from_ref(&date)).is_err());
    }
    let got = render_effort(
        &tpl,
        &switch,
        Some("low"),
        &[date, ("reasoning_effort", "high".into())],
    )
    .unwrap();
    assert!(got.contains("Reasoning strength: 256."));
}

/// `/v1/models`' `capabilities` for each switch: a template's own levels, `enable_thinking`
/// only, the budget table, and no reasoning.
#[test]
fn capabilities_follow_the_switch() {
    let caps = |switch: &Switch, probe: Option<&Caps>, marks: bool| {
        crate::api::openai::capabilities(false, &reasoning(switch, probe, marks), None)
    };
    let (qwen4, _) = fixture("qwen4", "", "<|im_end|>");
    let probe = crate::chat_template::caps::probe(&qwen4);
    let switch = Switch::of(Some(&probe));
    assert_eq!(
        caps(&switch, Some(&probe), true)["effort"],
        serde_json::json!({
            "supported": true,
            "low": {"supported": true},
            "medium": {"supported": false},
            "high": {"supported": true},
            "xhigh": {"supported": true},
            "max": {"supported": false},
            "off": {"supported": true},
            "default": "high"
        })
    );
    let (inkling, _) = fixture("inkling2", "", "<|content_model_end_sampling|>");
    let probe = crate::chat_template::caps::probe(&inkling);
    let switch = Switch::of(Some(&probe));
    let effort = &caps(&switch, Some(&probe), true)["effort"];
    assert_eq!(
        effort["xhigh"],
        serde_json::json!({"supported": true, "maps_to": "max"})
    );
    assert_eq!(effort["none"], serde_json::json!({"supported": true}));
    assert_eq!(effort["off"], serde_json::json!({"supported": true}));
    assert_eq!(effort["default"], "high");

    let (gemma, _) = fixture("gemma4", "<bos>", "<eos>");
    let probe = crate::chat_template::caps::probe(&gemma);
    let switch = Switch::of(Some(&probe));
    let v = caps(&switch, Some(&probe), true);
    assert_eq!(v["thinking"]["supported"], true);
    assert_eq!(
        v["effort"],
        serde_json::json!({
            "supported": false,
            "low": {"supported": false},
            "medium": {"supported": false},
            "high": {"supported": false},
            "xhigh": {"supported": false},
            "max": {"supported": false},
            "off": {"supported": true},
            "default": "off"
        })
    );

    let v = caps(&Switch::None, None, true);
    assert_eq!(v["thinking"]["types"]["enabled"]["supported"], true);
    assert_eq!(
        v["effort"]["xhigh"],
        serde_json::json!({"supported": true, "maps_to": "max"})
    );
    assert_eq!(v["effort"]["default"], "max");

    let v = caps(&Switch::None, None, false);
    assert_eq!(
        v,
        serde_json::json!({
            "image_input": {"supported": false},
            "thinking": {
                "supported": false,
                "types": {"enabled": {"supported": false}, "adaptive": {"supported": false}}
            },
            "effort": {
                "supported": false,
                "low": {"supported": false},
                "medium": {"supported": false},
                "high": {"supported": false},
                "xhigh": {"supported": false},
                "max": {"supported": false},
                "off": {"supported": false}
            },
            "control_vector": {"supported": false}
        })
    );
}

#[test]
fn muse15_renders_tools() {
    let (tpl, _) = fixture("muse15", "<|begin_of_text|>", "<|eot|>");
    let user = crate::engine::Message {
        role: Some(crate::engine::Role::User),
        content: "Weather in Paris?".into(),
        ..Default::default()
    };
    let tool = crate::engine::Tool {
        name: "get_weather".into(),
        description: Some("Current weather".into()),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }),
        strict: false,
    };
    let got = tpl
        .render(None, &[user], &[tool], true, &Kwargs::new())
        .unwrap();
    assert!(got.contains("<atem:function_calls>"));
    assert!(got.contains("{\"name\": \"get_weather\", \"description\": \"Current weather\""));
    assert!(got.contains(
        "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"user\"."
    ));
    assert!(got.ends_with("<|start|>assistant"));
}
