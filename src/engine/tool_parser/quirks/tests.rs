//! Fara1.5's raw replies (all to "Hi" or a small question, with one `remember` tool) as
//! fixtures: with the quirks on they give clean calls and no markup in the text; with them off
//! (every other model) the output is the parser's as before.

use serde_json::json;

use super::super::{Qwen3CoderParser, ToolParser};
use super::ToolQuirks;
use crate::engine::{TokenEvent, Tool};

fn tools() -> Vec<Tool> {
    vec![Tool {
        name: "remember".into(),
        description: Some("Saves one lasting fact about the user for all later chats.".into()),
        parameters: json!({"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}),
        strict: false,
    }]
}

#[derive(Debug, PartialEq)]
enum Ev {
    Text(String),
    Call(String, String),
}

fn text(s: &str) -> Ev {
    Ev::Text(s.into())
}
fn call(n: &str, a: &str) -> Ev {
    Ev::Call(n.into(), a.into())
}

fn run(mut p: Box<dyn ToolParser>, pieces: &[&str]) -> (Vec<Ev>, bool) {
    let mut events = Vec::new();
    for piece in pieces {
        events.extend(p.push(piece));
    }
    events.extend(p.finish());
    let mut out: Vec<Ev> = Vec::new();
    for e in events {
        match e {
            TokenEvent::Text(t) => match out.last_mut() {
                Some(Ev::Text(prev)) => prev.push_str(&t),
                _ => out.push(Ev::Text(t)),
            },
            TokenEvent::ToolCall(c) => out.push(Ev::Call(c.name, c.arguments)),
            other => panic!("unexpected {other:?}"),
        }
    }
    (out, p.had_calls())
}

fn lenient() -> Box<dyn ToolParser> {
    Box::new(Qwen3CoderParser::lenient(&tools(), false))
}
fn plain() -> Box<dyn ToolParser> {
    Box::new(Qwen3CoderParser::new(&tools(), false))
}

/// `input` whole, split at every char boundary and char by char (streamed) all give
/// `expected`, so a streamed reply and a whole one agree.
fn check(mk: fn() -> Box<dyn ToolParser>, input: &str, expected: &[Ev], had: bool) {
    let (got, got_had) = run(mk(), &[input]);
    assert_eq!(got, expected, "whole");
    assert_eq!(got_had, had, "had_calls");
    for cut in 0..=input.len() {
        if input.is_char_boundary(cut) {
            assert_eq!(
                run(mk(), &[&input[..cut], &input[cut..]]).0,
                expected,
                "cut at {cut}"
            );
        }
    }
    let chars: Vec<String> = input.chars().map(String::from).collect();
    let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
    assert_eq!(run(mk(), &refs).0, expected, "char by char");
}

const F1: &str = "<tool_call>\n<function=remember>\n<parameter=text>\nNo new fact to remember from this greeting.\n</parameter>\n</function>\n</tool_call>";
const F2: &str = "<tool_call>\n<function=assistant>\n<parameter=action>\nanswer\n</parameter>\n<parameter=text>\nHi there! How can I help?\n</parameter>\n</function>\n</tool_call>";
const F3: &str = "<tool_call>\n<function=remember>\n{\"text\": \"N/A\"}}\n</tool_call>";
const F5_CALL: &str =
    "<tool_call>\n<function=remember>\n<parameter=text>\n\n</parameter>\n</function>\n</tool_call>";
const F5_TAIL: &str = "<tool_call>\n<function=answer>\nHi there! How can I help?\n<tool_call>\n<answer>\nHi there!\n</answer>\n</tool_call>";
const B_CALL: &str = "<tool_call>\n<function=remember>\n<parameter=text>\n17 × 23 = 391\n</parameter>\n</function>\n</tool_call>";
const B_TAIL: &str =
    "<tool_call>\n<function=answer>\n17 times 23 is 391.\n</parameter>\n</function>\n</tool_call>";

#[test]
fn fara_identity_enables_the_quirks_and_qwen_does_not() {
    // Fara1.5-4B-Q4_K_M.gguf: general.name "Fara1.5 4B", general.basename "Fara1.5".
    let fara = ToolQuirks::for_model([
        Some("Fara1.5 4B"),
        Some("Fara1.5"),
        Some("Fara1.5-4B-Q4_K_M.gguf"),
    ]);
    assert!(fara.lenient);
    assert!(ToolQuirks::for_model([None, None, Some("fara1.5-4b")]).lenient);
    let qwen = ToolQuirks::for_model([
        Some("Qwen3.5 4B"),
        Some("Qwen3.5"),
        Some("Qwen3.5-4B-Q8_0.gguf"),
    ]);
    assert_eq!(qwen, ToolQuirks::default());
    assert!(!ToolQuirks::for_model([None, None, None]).lenient);
    assert!(!ToolQuirks::for_model([Some("Far"), Some("ultrafara")]).lenient);
}

#[test]
fn fixture_1_valid_call() {
    let expected = [call(
        "remember",
        r#"{"text":"No new fact to remember from this greeting."}"#,
    )];
    check(lenient, F1, &expected, true);
    check(plain, F1, &expected, true);
}

#[test]
fn fixture_2_undeclared_function_is_dropped() {
    check(lenient, F2, &[], false);
    // Main: the block stays text.
    check(plain, F2, &[text(F2)], false);
    // `--undeclared-tool-calls call` still hands it to the client.
    let (got, had) = run(Box::new(Qwen3CoderParser::lenient(&tools(), true)), &[F2]);
    assert!(had);
    assert_eq!(
        got,
        [call(
            "assistant",
            r#"{"action":"answer","text":"Hi there! How can I help?"}"#
        )]
    );
}

#[test]
fn fixture_3_json_body_extra_brace_no_function_close() {
    check(lenient, F3, &[call("remember", r#"{"text":"N/A"}"#)], true);
    check(plain, F3, &[text(F3)], false);
}

#[test]
fn fixture_5_empty_value_then_nested_unclosed_blocks() {
    let input = format!("{F5_CALL}\n{F5_TAIL}");
    check(lenient, &input, &[call("remember", r#"{"text":""}"#)], true);
    check(
        plain,
        &input,
        &[call("remember", r#"{"text":""}"#), text(F5_TAIL)],
        true,
    );
}

#[test]
fn fixture_b_valid_call_then_broken_block() {
    let input = format!("{B_CALL}\n{B_TAIL}");
    let c = call("remember", r#"{"text":"17 × 23 = 391"}"#);
    check(lenient, &input, std::slice::from_ref(&c), true);
    check(plain, &input, &[c, text(B_TAIL)], true);
}

#[test]
fn broken_block_alone_finishes_without_calls() {
    // Case A of the report, a JSON body that does parse once read leniently.
    let a = "<tool_call>\n<function=remember>\n{\"text\": \"User said: Hi\"}}\n</tool_call>";
    check(
        lenient,
        a,
        &[call("remember", r#"{"text":"User said: Hi"}"#)],
        true,
    );
    let junk = "<tool_call>\n<function=remember>\nnot json\n</tool_call>";
    check(lenient, junk, &[], false);
    check(plain, junk, &[text(junk)], false);
}

#[test]
fn two_valid_calls() {
    let second = "<tool_call>\n<function=remember>\n<parameter=text>\nLikes tea\n</parameter>\n</function>\n</tool_call>";
    let input = format!("{F1}\n{second}");
    let expected = [
        call(
            "remember",
            r#"{"text":"No new fact to remember from this greeting."}"#,
        ),
        call("remember", r#"{"text":"Likes tea"}"#),
    ];
    check(lenient, &input, &expected, true);
    check(plain, &input, &expected, true);
}

#[test]
fn multi_line_value() {
    let input = "<tool_call>\n<function=remember>\n<parameter=text>\nline one\nline two\n</parameter>\n</function>\n</tool_call>";
    let expected = [call("remember", r#"{"text":"line one\nline two"}"#)];
    check(lenient, input, &expected, true);
    check(plain, input, &expected, true);
}

#[test]
fn text_before_a_call() {
    let input = format!("Noted, saving that.\n{F1}");
    let expected = [
        text("Noted, saving that.\n"),
        call(
            "remember",
            r#"{"text":"No new fact to remember from this greeting."}"#,
        ),
    ];
    check(lenient, &input, &expected, true);
    check(plain, &input, &expected, true);
}

#[test]
fn reply_without_a_call() {
    let input = "Hi there! How can I help you today? a < b, x </y> <tool_cool>";
    check(lenient, input, &[text(input)], false);
    check(plain, input, &[text(input)], false);
}

#[test]
fn stray_closing_tags_are_dropped() {
    let input = "Hi there!\n</parameter>\n</function>\n</tool_call>";
    check(lenient, input, &[text("Hi there!\n")], false);
    check(plain, input, &[text(input)], false);
}

#[test]
fn bare_function_block_is_a_call() {
    let input =
        "<function=remember>\n<parameter=text>\nLikes tea\n</parameter>\n</function>\n</tool_call>";
    check(
        lenient,
        input,
        &[call("remember", r#"{"text":"Likes tea"}"#)],
        true,
    );
    let undeclared = "Sure.\n<function=answer>\nHi\n</function>";
    check(lenient, undeclared, &[text("Sure.\n")], false);
}

#[test]
fn unterminated_block_at_the_end() {
    // Complete but for `</tool_call>`: still a call.
    let input =
        "Ok.\n<tool_call>\n<function=remember>\n<parameter=text>\nx\n</parameter>\n</function>";
    check(
        lenient,
        input,
        &[text("Ok.\n"), call("remember", r#"{"text":"x"}"#)],
        true,
    );
    // Cut short: dropped.
    let cut = "Ok.\n<tool_call>\n<function=remember>\n<parameter=text>\nx";
    check(lenient, cut, &[text("Ok.\n")], false);
    check(plain, cut, &[text(cut)], false);
}

#[test]
fn hermes_body_is_read() {
    let input = "<tool_call>\n{\"name\": \"remember\", \"arguments\": {\"text\": \"Likes tea\"}}\n</tool_call>";
    check(
        lenient,
        input,
        &[call("remember", r#"{"text":"Likes tea"}"#)],
        true,
    );
    check(plain, input, &[text(input)], false);
}

#[test]
fn reopened_block_keeps_its_last_call() {
    let input = "<tool_call>\n<function=answer>\nHi\n<tool_call>\n<function=remember>\n<parameter=text>\nLikes tea\n</parameter>\n</function>\n</tool_call>";
    check(
        lenient,
        input,
        &[call("remember", r#"{"text":"Likes tea"}"#)],
        true,
    );
}

#[test]
fn lookalikes_are_released() {
    let pieces = ["a <tool_c", "ool> x </func", "k> <function", "al>"];
    let whole = "a <tool_cool> x </funck> <functional>";
    assert_eq!(run(lenient(), &pieces).0, [text(whole)]);
    // Held back only while it could still be a tag.
    let mut p = lenient();
    assert_eq!(p.push("x </para"), [TokenEvent::Text("x ".into())]);
    assert_eq!(p.push("ble"), [TokenEvent::Text("</parable".into())]);
}
