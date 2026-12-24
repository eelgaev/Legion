use super::*;
use crate::engine::TokenEvent;
use crate::gguf::{GgufFile, GgufWriter, Value};
use serde_json::json;

fn tokenizer(tokens: &[&str], pre: &str) -> Tokenizer {
    vocab(tokens, pre, false)
}

/// [`tokenizer`] with every token a control token (`tokenizer.ggml.token_type` 3), as the
/// markup of a real vocabulary is: text then encodes them as the tokens.
fn control_tokenizer(tokens: &[&str], pre: &str) -> Tokenizer {
    vocab(tokens, pre, true)
}

fn vocab(tokens: &[&str], pre: &str, control: bool) -> Tokenizer {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vocab.gguf");
    let mut writer = GgufWriter::new();
    for (key, value) in [
        ("tokenizer.ggml.model", Value::String("gpt2".into())),
        ("tokenizer.ggml.pre", Value::String(pre.into())),
        (
            "tokenizer.ggml.tokens",
            Value::Array(tokens.iter().map(|t| Value::String((*t).into())).collect()),
        ),
        ("tokenizer.ggml.merges", Value::Array(vec![])),
    ] {
        writer.set(key, &value).unwrap();
    }
    if control {
        let types = tokens.iter().map(|_| Value::I32(3)).collect();
        writer
            .set("tokenizer.ggml.token_type", &Value::Array(types))
            .unwrap();
    }
    writer.write(&path).unwrap();
    Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap()
}

fn check_parsers(format: &ChatFormat, reasoning: &str, call: &str) {
    let mut parser = format.reasoning_parser(false, &[], false);
    let mut events = Vec::new();
    for c in reasoning.chars() {
        events.extend(parser.push(&c.to_string()));
    }
    events.extend(parser.finish());
    let mut thought = String::new();
    let mut answer = String::new();
    for event in events {
        match event {
            TokenEvent::Reasoning(t) => thought.push_str(&t),
            TokenEvent::Text(t) => answer.push_str(&t),
            other => panic!("unexpected event: {other:?}"),
        }
    }
    assert_eq!(thought, "plan");
    assert_eq!(answer, "answer");

    let mut parser = format.tool_parser(
        &[Tool {
            name: "lookup".into(),
            description: None,
            parameters: json!({"type": "object", "properties": {"n": {"type": "integer"}}}),
            strict: false,
        }],
        false,
    );
    let mut events = Vec::new();
    for c in call.chars() {
        events.extend(parser.push(&c.to_string()));
    }
    events.extend(parser.finish());
    let [TokenEvent::ToolCall(call)] = events.as_slice() else {
        panic!("expected one tool call: {events:?}");
    };
    assert_eq!(call.name, "lookup");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&call.arguments).unwrap(),
        json!({"n": 3})
    );
    assert!(parser.had_calls());
}

#[test]
fn qwen_and_nemotron_keep_think_and_coder_parsers() {
    // Qwen3.5/3.6 and Qwen4 use the Qwen pre-tokenizers, Nemotron-H uses pixtral.
    for pre in ["qwen35", "qwen4", "qwen2", "pixtral"] {
        let tok = tokenizer(&["<think>", "</think>", "<tool_call>", "</tool_call>"], pre);
        let format = ChatFormat::detect(&tok);
        for (prompt, inside) in [
            ("assistant", false),
            ("assistant<think>\n", true),
            ("assistant<think></think>\n", false),
            ("<think>old</think>assistant<think>", true),
            ("</think>", false),
        ] {
            assert_eq!(
                format.prompt_reasoning(prompt),
                Some(inside),
                "{pre}: {prompt}"
            );
        }
        check_parsers(
            &format,
            "<think>plan</think>answer",
            "<tool_call><function=lookup><parameter=n>3</parameter></function></tool_call>",
        );
    }
}

/// NemoChonk's Mistral markup: `[THINK]` reasoning, `[TOOL_CALLS]NAME[ARGS]{...}` calls, the
/// four control tokens printed for the parsers.
#[test]
fn mistral_markup_takes_its_parsers() {
    let tok = control_tokenizer(
        &[
            "</s>",
            "[THINK]",
            "[/THINK]",
            "[TOOL_CALLS]",
            "[ARGS]",
            "[INST]",
        ],
        "tekken-num3",
    );
    let format = ChatFormat::detect(&tok);
    let shown: Vec<u32> = ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"]
        .iter()
        .map(|t| tok.token_id(t).unwrap())
        .collect();
    assert_eq!(format.shown_for(true, true), shown);
    // Markup of a parser that does not run stays hidden.
    assert_eq!(format.shown_for(true, false), shown[..2]);
    assert_eq!(format.shown_for(false, true), shown[2..]);
    assert!(format.shown_for(false, false).is_empty());
    assert!(!format.framed());
    assert!(format.template_bos());
    assert_eq!(
        format.prompt_reasoning("[INST]hi[/INST][THINK]a[/THINK]b</s>[INST]more[/INST]"),
        Some(false)
    );
    assert!(format.think_marks().is_some());
    check_parsers(
        &format,
        "[THINK]plan[/THINK]answer",
        "[TOOL_CALLS]lookup[ARGS]{\"n\": 3}",
    );
}

#[test]
fn qwen_trims_content_only_after_a_closed_think_block() {
    let tok = tokenizer(
        &["<think>", "</think>", "<tool_call>", "</tool_call>"],
        "qwen35",
    );
    let off = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let on = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n";
    // An earlier turn's closed thinking does not start this reply.
    let earlier = "<|im_start|>assistant\n<think>a</think>\n\nb<|im_end|>\n<|im_start|>assistant\n";
    for arch in ["qwen35", "qwen35moe", "qwen4exp"] {
        let format = ChatFormat::detect(&tok).for_arch(Some(arch));
        assert!(format.trims_content(off), "{arch}");
        assert!(!format.trims_content(on), "{arch}");
        assert!(!format.trims_content(earlier), "{arch}");
        assert!(!format.trims_content(""), "{arch}");
    }
    // The same vocabulary under another architecture (or none) keeps the model's text.
    for arch in [
        Some("nemotron_h"),
        Some("deepseek41"),
        Some("glm5-next"),
        None,
    ] {
        let format = ChatFormat::detect(&tok).for_arch(arch);
        assert!(!format.trims_content(off), "{arch:?}");
    }
    assert!(!ChatFormat::detect(&tok).trims_content(off));
    // A Qwen architecture over another format's vocabulary (no `<think>`, Gemma 4 channels).
    let plain = tokenizer(&["<tool_call>", "</tool_call>"], "qwen35");
    let format = ChatFormat::detect(&plain).for_arch(Some("qwen35"));
    assert!(!format.trims_content(off));
    let gemma = tokenizer(
        &["<|channel>", "<channel|>", "<|tool_call>", "<think>"],
        "qwen2",
    );
    let format = ChatFormat::detect(&gemma).for_arch(Some("qwen35"));
    assert!(!format.trims_content("<|channel>thought<channel|>"));
    assert!(!format.trims_content(off));
}

#[test]
fn glm_vocabularies_take_the_arg_key_parser_and_no_strict_tools() {
    let tok = tokenizer(
        &[
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<arg_key>",
            "</arg_key>",
            "<arg_value>",
            "</arg_value>",
            "<|observation|>",
        ],
        "glm4",
    );
    let format = ChatFormat::detect(&tok);
    assert_eq!(format.prompt_reasoning("<|assistant|><think>"), Some(true));
    check_parsers(
        &format,
        "<think>plan</think>answer",
        "<tool_call>lookup<arg_key>n</arg_key><arg_value>3</arg_value></tool_call>",
    );
    assert_eq!(format.strict_tools(), None);
    assert!(format.stop_tokens(&tok).contains(&8));
}

#[test]
fn gemma_channels_take_precedence_and_start_inside_only_when_the_prompt_opens_them() {
    let tok = tokenizer(
        &["<|channel>", "<channel|>", "<|tool_call>", "<think>"],
        "qwen2",
    );
    let format = ChatFormat::detect(&tok);
    for (prompt, inside) in [
        ("assistant", false),
        ("<|channel>thought<channel|>", false),
        ("<|turn>model\n<|channel>thought\n<channel|>", false),
        ("<|channel>thought\nold\n<channel|>user", false),
        ("<think>", false),
        // The template opens the channel after a tool response when thinking is on.
        ("<|channel>thought", true),
        (
            "<|tool_response>...<tool_response|><|channel>thought\n",
            true,
        ),
    ] {
        assert_eq!(format.prompt_reasoning(prompt), Some(inside), "{prompt}");
    }
    check_parsers(
        &format,
        "<|channel>thoughtplan<channel|>answer",
        "<|tool_call>call:lookup{n:3}<tool_call|>",
    );
}

#[test]
fn partial_channel_vocabularies_keep_the_fallback_format() {
    let markers = ["<|channel>", "<channel|>", "<|tool_call>"];
    for missing in 0..markers.len() {
        let tokens: Vec<_> = markers
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| (i != missing).then_some(t))
            .collect();
        let format = ChatFormat::detect(&tokenizer(&tokens, "qwen2"));
        assert_eq!(format.prompt_reasoning("<think>"), None);
        check_parsers(
            &format,
            "<think>plan</think>answer",
            "<tool_call><function=lookup><parameter=n>3</parameter></function></tool_call>",
        );
    }
}

#[test]
fn stop_tokens_include_each_available_marker_even_without_channels() {
    let tokens = [
        "<|im_end|>",
        "<|endoftext|>",
        "<turn|>",
        "<|tool_response>",
        "<|observation|>",
    ];
    for mask in 0..1 << tokens.len() {
        let vocab: Vec<_> = tokens
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| (mask & (1 << i) != 0).then_some(t))
            .collect();
        let tok = tokenizer(&vocab, "qwen2");
        let format = ChatFormat::detect(&tok);
        let expected: Vec<_> = [tok.eos_id(), tok.eot_id()]
            .into_iter()
            .flatten()
            .chain(0..vocab.len() as u32)
            .collect();
        assert_eq!(format.stop_tokens(&tok), expected);
    }
}

#[test]
fn shipped_vocabularies_select_the_expected_reasoning_markers() {
    for (file, markers) in [
        ("ggml-vocab-qwen35.gguf", ("<think>", "</think>")),
        (
            "ggml-vocab-gemma-4.gguf",
            ("<|channel>thought", "<channel|>"),
        ),
    ] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data")
            .join(file);
        let tok = Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap();
        assert_eq!(ChatFormat::detect(&tok).reasoning, markers, "{file}");
    }
}

#[test]
fn inkling_markup_is_shown_and_parsed_on_every_reply() {
    let markup = crate::engine::tool_parser::inkling::MARKUP;
    let mut vocab = vec!["<|endoftext|>", "<think>", "<tool_call>", "</tool_call>"];
    vocab.extend(markup);
    let tok = tokenizer(&vocab, "inkling2");
    let format = ChatFormat::detect(&tok);
    assert_eq!(format.shown_for(false, false), [4, 5, 6, 7, 8, 9, 10]);
    assert!(format.framed());
    assert_eq!(format.strict_tools(), None);
    assert_eq!(
        format.reasoning,
        ("<|content_thinking|>", "<|end_message|>")
    );
    assert!(format.stop_tokens(&tok).contains(&0));
    // Earlier turns' thinking is closed; generation starts outside it.
    for prompt in [
        "<|message_user|><|content_text|>Hi<|end_message|>",
        "<|message_model|><|content_thinking|>old<|end_message|><|message_user|>",
    ] {
        assert_eq!(format.prompt_reasoning(prompt), Some(false), "{prompt}");
    }
    // Reasoning, then the framed answer, through both parsers.
    let mut reasoning = format.reasoning_parser(false, &[], false);
    let mut parser = format.tool_parser(&[], false);
    let mut events = Vec::new();
    let reply = "<|message_model|><|content_thinking|>plan<|end_message|>\
                 <|message_model|><|content_text|>answer<|end_message|>";
    for c in reply.chars() {
        for ev in reasoning.push(&c.to_string()) {
            match ev {
                TokenEvent::Text(t) => events.extend(parser.push(&t)),
                other => events.push(other),
            }
        }
    }
    events.extend(reasoning.finish());
    events.extend(parser.finish());
    let (mut thought, mut answer) = (String::new(), String::new());
    for ev in events {
        match ev {
            TokenEvent::Reasoning(t) => thought.push_str(&t),
            TokenEvent::Text(t) => answer.push_str(&t),
            other => panic!("unexpected event: {other:?}"),
        }
    }
    assert_eq!((thought.as_str(), answer.as_str()), ("plan", "answer"));
    // Without all of the markup, the other formats.
    let tok = tokenizer(&markup[..6], "inkling2");
    assert!(ChatFormat::detect(&tok).shown_for(false, false).is_empty());
}

#[test]
fn muse_markup_is_shown_and_parsed_on_every_reply() {
    use crate::engine::tool_parser::muse;
    let mut vocab = vec!["<|endoftext|>"];
    vocab.extend(muse::MARKUP);
    vocab.push("<atem:function_calls>");
    let tok = tokenizer(&vocab, "llama4");
    let format = ChatFormat::detect(&tok);
    // `<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`, `<atem:function_calls>`.
    assert_eq!(format.shown_for(false, false), [1, 2, 3, 4, 5]);
    assert!(format.framed());
    assert_eq!(format.strict_tools(), None);
    // `<|eot|>` ends the turn; `<|eom|>` (one message of it) does not.
    let stops = format.stop_tokens(&tok);
    assert!(stops.contains(&4));
    assert!(!stops.contains(&3));
    assert_eq!(
        format.prompt_reasoning("<|start|>user<|message|>Hi<|eot|><|start|>assistant"),
        None
    );
    let mut parser = format.tool_parser(&[], false);
    let mut events = Vec::new();
    let reply = " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>answer";
    for c in reply.chars() {
        events.extend(parser.push(&c.to_string()));
    }
    events.extend(parser.finish());
    let (mut thought, mut answer) = (String::new(), String::new());
    for ev in events {
        match ev {
            TokenEvent::Reasoning(t) => thought.push_str(&t),
            TokenEvent::Text(t) => answer.push_str(&t),
            other => panic!("unexpected event: {other:?}"),
        }
    }
    assert_eq!((thought.as_str(), answer.as_str()), ("plan", "answer"));
    // Without all of the markup, the other formats.
    let tok = tokenizer(&muse::MARKUP[..3], "llama4");
    assert!(ChatFormat::detect(&tok).shown_for(false, false).is_empty());
}

/// The Qwen format prints its tags even where the vocabulary marks them control tokens
/// (Qwen4-35B-A3B's GGUF), but only for the parsers a reply runs: the `<think>` tags with a
/// reasoning parser, the `<tool_call>` tags with a tool parser.
#[test]
fn qwen_tags_are_shown_for_their_parsers() {
    let tok = tokenizer(
        &["a", "<think>", "</think>", "<tool_call>", "</tool_call>"],
        "qwen4",
    );
    let format = ChatFormat::detect(&tok).for_arch(Some("qwen4exp"));
    assert!(format.shown_for(false, false).is_empty());
    assert_eq!(format.shown_for(true, false), [1, 2]);
    assert_eq!(format.shown_for(false, true), [3, 4]);
    assert_eq!(format.shown_for(true, true), [1, 2, 3, 4]);
    assert_eq!(format.think_tags(), Some((1, 2)));
    let tok = tokenizer(&["a", "b"], "qwen4");
    let format = ChatFormat::detect(&tok).for_arch(Some("qwen4exp"));
    assert!(format.shown_for(true, true).is_empty());
    assert_eq!(format.think_tags(), None);
}

/// Other architectures never print the tags: their replies stay as before.
#[test]
fn qwen_tags_stay_hidden_for_other_archs() {
    let tok = tokenizer(
        &["a", "<think>", "</think>", "<tool_call>", "</tool_call>"],
        "qwen35",
    );
    for arch in [None, Some("qwen35"), Some("qwen35moe"), Some("glm5next")] {
        let format = ChatFormat::detect(&tok).for_arch(arch);
        assert!(format.shown_for(true, true).is_empty(), "{arch:?}");
        assert_eq!(format.think_tags(), None, "{arch:?}");
    }
}

/// Gemma 4's reasoning is its channel: no `<think>` tags are shown for it.
#[test]
fn gemma_has_no_think_tags() {
    let tok = tokenizer(
        &[
            "a",
            "<|channel>",
            "<channel|>",
            "<|tool_call>",
            "<think>",
            "</think>",
        ],
        "qwen2",
    );
    let format = ChatFormat::detect(&tok).for_arch(Some("qwen4exp"));
    assert_eq!(format.think_tags(), None);
    assert!(format.shown_for(true, false).is_empty());
}

/// `reply` (the prompt opened the think block) through `format`'s reasoning parser for a
/// request with or without `tools`, then the tool parser: `(reasoning, text, call names)`.
fn split_reply(format: &ChatFormat, tools: bool, reply: &str) -> (String, String, Vec<String>) {
    let declared = [Tool {
        name: "lookup".into(),
        description: None,
        parameters: json!({"type": "object", "properties": {"n": {"type": "integer"}}}),
        strict: false,
    }];
    let mut reasoning = format.reasoning_parser(true, if tools { &declared } else { &[] }, false);
    let mut calls = format.tool_parser(&declared, false);
    let mut events = Vec::new();
    for c in reply.chars() {
        events.extend(reasoning.push(&c.to_string()));
    }
    events.extend(reasoning.finish());
    let (mut thought, mut text, mut names) = (String::new(), String::new(), Vec::new());
    let mut tool_events = Vec::new();
    for e in events {
        match e {
            TokenEvent::Reasoning(t) => thought.push_str(&t),
            TokenEvent::Text(t) => tool_events.extend(calls.push(&t)),
            other => panic!("unexpected event: {other:?}"),
        }
    }
    tool_events.extend(calls.finish());
    for e in tool_events {
        match e {
            TokenEvent::Text(t) => text.push_str(&t),
            TokenEvent::ToolCall(c) => names.push(c.name),
            other => panic!("unexpected event: {other:?}"),
        }
    }
    (thought, text, names)
}

/// #1267: a Qwen-format reply that ends with a call in its open reasoning calls the tool when
/// the request has tools; without tools, and in the GLM and Gemma formats, it stays reasoning.
#[test]
fn qwen_calls_in_open_reasoning_end_it_only_with_tools() {
    let reply = "use lookup\n<tool_call>\n<function=lookup>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>";
    let qwen = ChatFormat::detect(&tokenizer(
        &["<think>", "</think>", "<tool_call>", "</tool_call>"],
        "qwen35",
    ))
    .for_arch(Some("qwen35"));
    assert_eq!(
        split_reply(&qwen, true, reply),
        (
            "use lookup\n".into(),
            String::new(),
            vec!["lookup".to_string()]
        )
    );
    assert_eq!(
        split_reply(&qwen, false, reply),
        (reply.into(), String::new(), vec![])
    );
    let glm = ChatFormat::detect(&tokenizer(
        &[
            "<think>",
            "</think>",
            "<tool_call>",
            "<arg_key>",
            "<arg_value>",
        ],
        "glm4",
    ));
    let gemma = ChatFormat::detect(&tokenizer(
        &["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>"],
        "qwen2",
    ));
    for format in [&glm, &gemma] {
        assert!(!format.calls_end_reasoning);
        assert_eq!(split_reply(format, true, reply).0, reply);
    }
}

/// `(reasoning, text, calls as (name, arguments))`.
type Split = (String, String, Vec<(String, String)>);

/// `pieces` through `format`'s reasoning parser (`inside`: the prompt opened the think block)
/// and tool parser for a request declaring `remember`, as the stream sends them.
fn through_both(format: &ChatFormat, inside: bool, pieces: &[&str]) -> Split {
    let declared = [Tool {
        name: "remember".into(),
        description: None,
        parameters: json!({"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}),
        strict: false,
    }];
    let mut reasoning = format.reasoning_parser(inside, &declared, false);
    let mut calls = format.tool_parser(&declared, false);
    let mut out: Split = Default::default();
    let take = |events: Vec<TokenEvent>, out: &mut Split| {
        for e in events {
            match e {
                TokenEvent::Reasoning(t) => out.0.push_str(&t),
                TokenEvent::Text(t) => out.1.push_str(&t),
                TokenEvent::ToolCall(c) => out.2.push((c.name, c.arguments)),
                other => panic!("unexpected event: {other:?}"),
            }
        }
    };
    let mut through_tools = |events: Vec<TokenEvent>, out: &mut Split| {
        for e in events {
            match e {
                TokenEvent::Text(t) => take(calls.push(&t), out),
                other => take(vec![other], out),
            }
        }
    };
    for piece in pieces {
        through_tools(reasoning.push(piece), &mut out);
    }
    through_tools(reasoning.finish(), &mut out);
    take(calls.finish(), &mut out);
    out
}

/// [`through_both`] for `reply` whole, split at every char boundary and char by char: all
/// agree (a streamed reply and a whole one), and that is the result.
fn every_split(format: &ChatFormat, inside: bool, reply: &str) -> Split {
    let whole = through_both(format, inside, &[reply]);
    for cut in (0..=reply.len()).filter(|&c| reply.is_char_boundary(c)) {
        let got = through_both(format, inside, &[&reply[..cut], &reply[cut..]]);
        assert_eq!(got, whole, "cut at {cut} of {reply:?}");
    }
    let chars: Vec<String> = reply.chars().map(String::from).collect();
    let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
    assert_eq!(through_both(format, inside, &refs), whole, "char by char");
    whole
}

/// Fara1.5 ([`ToolQuirks`]): a bare call, or a call left without `</tool_call>`, that ends a
/// reply in its open reasoning ends the reasoning and is called, through both parsers,
/// streamed or not. Text that does not read as a call stays reasoning. Without the quirks
/// (Qwen3.5 and every other model) the replies split as before: all reasoning.
#[test]
fn fara_calls_in_open_reasoning_end_it_through_both_parsers() {
    let qwen = ChatFormat::detect(&tokenizer(
        &["<think>", "</think>", "<tool_call>", "</tool_call>"],
        "qwen35",
    ))
    .for_arch(Some("qwen35"));
    let fara = qwen.clone().with_tool_quirks(ToolQuirks { lenient: true });
    let tea = || {
        vec![(
            "remember".to_string(),
            r#"{"text":"Likes tea"}"#.to_string(),
        )]
    };
    let call = "<function=remember>\n<parameter=text>\nLikes tea\n</parameter>\n</function>";
    let s = |r: &str, t: &str, c: Vec<(String, String)>| (r.to_string(), t.to_string(), c);

    for reply in [
        // Bare.
        format!("I'll save it.\n{call}"),
        // No `</tool_call>`.
        format!("I'll save it.\n<tool_call>\n{call}"),
        // Bare, then a stray close.
        format!("I'll save it.\n{call}\n</tool_call>\n"),
        // Complete, as before (#1267).
        format!("I'll save it.\n<tool_call>\n{call}\n</tool_call>"),
    ] {
        assert_eq!(
            every_split(&fara, true, &reply),
            s("I'll save it.\n", "", tea()),
            "{reply:?}"
        );
        let main = if reply.ends_with("</tool_call>") && reply.contains("\n<tool_call>") {
            s("I'll save it.\n", "", tea())
        } else {
            s(&reply, "", vec![])
        };
        assert_eq!(every_split(&qwen, true, &reply), main, "{reply:?}");
    }
    // The reply opens its reasoning itself.
    let opened = format!("<think>\nI'll save it.\n{call}");
    assert_eq!(
        every_split(&fara, false, &opened),
        s("I'll save it.\n", "", tea())
    );
    assert_eq!(
        every_split(&qwen, false, &opened),
        s(&opened[8..], "", vec![])
    );

    // Not calls: they stay reasoning, with the quirks too.
    for reply in [
        "maybe <function=remember> later".to_string(),
        "maybe <tool_call>\n<function=remember>\nlater".to_string(),
        "x\n<function=assistant>\n<parameter=action>\nstop\n</parameter>\n</function>".to_string(),
        format!("{call}\nand then more"),
        format!("{call}\n</think>"),
    ] {
        let thought = reply.strip_suffix("</think>").unwrap_or(&reply).to_string();
        assert_eq!(
            every_split(&fara, true, &reply),
            s(&thought, "", vec![]),
            "{reply:?}"
        );
        assert_eq!(
            every_split(&qwen, true, &reply),
            s(&thought, "", vec![]),
            "{reply:?}"
        );
    }

    // Fara answering through a function it made up at the end of its open reasoning (shapes
    // from a real run): the answer is the reply's text, the markup is gone.
    for (reply, answer) in [
        (
            "Greet.\n<tool_call>\n<function=assistant>\n<parameter=action>\nreply\n</parameter>\n<parameter=text>\nHello, how can I help you today?\n</parameter>\n</function>\n</tool_call>",
            "Hello, how can I help you today?",
        ),
        (
            "Greet.\n<tool_call>\n<function=answer>direct\n</parameter>\n<parameter=answer_text>\nHi! What can I help you with today?\n</parameter>\n</function>\n</tool_call>",
            "Hi! What can I help you with today?",
        ),
        (
            "Greet.\n<tool_call>\n<function=answer>\nHi! How can I help you today?\n</answer>\n</tool_call>",
            "Hi! How can I help you today?",
        ),
        ("Greet.\n<function=answer>\nHi\n</function>", "Hi"),
    ] {
        assert_eq!(
            every_split(&fara, true, reply),
            s("Greet.\n", answer, vec![]),
            "{reply:?}"
        );
        // Main: a complete block ends the reasoning and stays text (#1267), a bare one is reasoning.
        let main = match reply.find("<tool_call>") {
            Some(at) => s(&reply[..at], &reply[at..], vec![]),
            None => s(reply, "", vec![]),
        };
        assert_eq!(every_split(&qwen, true, reply), main, "{reply:?}");
    }

    // After the reasoning closed: the tool parser alone, as before.
    let closed = format!("plan</think>\n{call}");
    assert_eq!(every_split(&fara, true, &closed), s("plan", "", tea()));
    assert_eq!(every_split(&qwen, true, &closed), s("plan", call, vec![]));
}
