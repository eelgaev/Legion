use super::*;
use crate::engine::reasoning::ReasoningParser;
use crate::engine::tool_parser::ToolParser;
use serde_json::json;

fn tools() -> Vec<Tool> {
    vec![Tool {
        name: "get_weather".into(),
        description: None,
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        strict: false,
    }]
}

/// The reply through the reasoning parser and this one, `pieces` one at a time: the reasoning,
/// the text and the calls.
fn run(
    pieces: &[String],
    tools: &[Tool],
    undeclared: bool,
) -> (String, String, Vec<(String, Value)>) {
    let mut reasoning = ReasoningParser::new(THINK, END_THINK, false);
    let mut parser = MistralParser::new(tools, undeclared);
    let mut events = Vec::new();
    let feed = |evs: Vec<TokenEvent>, parser: &mut MistralParser, events: &mut Vec<TokenEvent>| {
        for ev in evs {
            match ev {
                TokenEvent::Text(t) => events.extend(parser.push(&t)),
                other => events.push(other),
            }
        }
    };
    for p in pieces {
        feed(reasoning.push(p), &mut parser, &mut events);
    }
    feed(reasoning.finish(), &mut parser, &mut events);
    events.extend(parser.finish());
    let (mut thought, mut text, mut calls) = (String::new(), String::new(), Vec::new());
    for ev in events {
        match ev {
            TokenEvent::Reasoning(t) => thought.push_str(&t),
            TokenEvent::Text(t) => text.push_str(&t),
            TokenEvent::ToolCall(c) => {
                calls.push((c.name, serde_json::from_str(&c.arguments).unwrap()))
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }
    (thought, text, calls)
}

/// Token-sized pieces: the control tokens alone, the text a few bytes at a time.
fn pieces(reply: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = reply;
    while !rest.is_empty() {
        if let Some(t) = MARKUP.iter().find(|t| rest.starts_with(*t)) {
            out.push(t.to_string());
            rest = &rest[t.len()..];
            continue;
        }
        let mut n = rest.len().min(3);
        while !rest.is_char_boundary(n) {
            n += 1;
        }
        let cut = MARKUP
            .iter()
            .filter_map(|t| rest[..n].find(t))
            .min()
            .unwrap_or(n);
        let n = if cut == 0 { n } else { cut };
        out.push(rest[..n].to_string());
        rest = &rest[n..];
    }
    out
}

fn split(reply: &str, tools: &[Tool]) -> (String, String, Vec<(String, Value)>) {
    run(&pieces(reply), tools, false)
}

#[test]
fn reasoning_then_text() {
    let (thought, text, calls) = split("[THINK]Hmm, easy.[/THINK]Paris.", &tools());
    assert_eq!(thought, "Hmm, easy.");
    assert_eq!(text, "Paris.");
    assert!(calls.is_empty());
}

#[test]
fn text_without_reasoning() {
    let (thought, text, calls) = split("Just text, [brackets] and {braces}.", &tools());
    assert_eq!(thought, "");
    assert_eq!(text, "Just text, [brackets] and {braces}.");
    assert!(calls.is_empty());
}

#[test]
fn reasoning_then_calls() {
    let reply = "[THINK]Need the weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}\
                 [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Lyon [x] {y}\"}";
    let (thought, text, calls) = split(reply, &tools());
    assert_eq!(thought, "Need the weather.");
    assert_eq!(text, "");
    assert_eq!(
        calls,
        [
            ("get_weather".to_string(), json!({"city": "Paris"})),
            ("get_weather".to_string(), json!({"city": "Lyon [x] {y}"})),
        ]
    );
}

#[test]
fn text_then_call() {
    let reply = "Let me check.[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Rome\"}";
    let (_, text, calls) = split(reply, &tools());
    assert_eq!(text, "Let me check.");
    assert_eq!(
        calls,
        [("get_weather".to_string(), json!({"city": "Rome"}))]
    );
}

#[test]
fn whole_reply_in_one_piece() {
    let reply = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Oslo\"}".to_string();
    let (_, text, calls) = run(&[reply], &tools(), false);
    assert_eq!(text, "");
    assert_eq!(
        calls,
        [("get_weather".to_string(), json!({"city": "Oslo"}))]
    );
}

#[test]
fn undeclared_call_stays_text_unless_asked() {
    let reply = "[TOOL_CALLS]nope[ARGS]{\"a\": 1}";
    let (_, text, calls) = split(reply, &tools());
    assert!(calls.is_empty());
    assert_eq!(text, reply);
    let (_, text, calls) = run(&pieces(reply), &tools(), true);
    assert_eq!(text, "");
    assert_eq!(calls, [("nope".to_string(), json!({"a": 1}))]);
}

#[test]
fn unfinished_call_stays_text() {
    let reply = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Par";
    let (_, text, calls) = split(reply, &tools());
    assert!(calls.is_empty());
    assert_eq!(text, reply);
    let reply = "[TOOL_CALLS]get_weath";
    let (_, text, calls) = split(reply, &tools());
    assert!(calls.is_empty());
    assert_eq!(text, reply);
    // The name's spacing comes back as written.
    let reply = "[TOOL_CALLS] nope [ARGS]{}";
    let (_, text, calls) = split(reply, &tools());
    assert!(calls.is_empty());
    assert_eq!(text, reply);
}
