use super::*;
use serde_json::json;

const TOKENS: [&str; 9] = [
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_response>",
    "</tool_response>",
    "<|think|>",
    "<|channel>",
    "<channel|>",
];

fn markup() -> Markup {
    Markup::new(TOKENS)
}

/// `text` marked as `place` and unmarked again: always the same text.
fn round(text: &str, place: Place) -> Rendered {
    let m = markup();
    let r = m.unmark(m.mark(text, place).into_owned());
    assert_eq!(r.text, text, "{place:?}");
    r
}

/// What the tokenizer must read as text in `text`.
fn spelled(text: &str, place: Place) -> Vec<String> {
    let r = round(text, place);
    (r.plain.iter().filter(|p| !p.is_empty()))
        .map(|p| text[p.clone()].to_owned())
        .collect()
}

#[test]
fn text_without_tokens_gets_no_marks() {
    let m = markup();
    for text in [
        "",
        "hi",
        "a < b",
        "> quoted",
        "<b>x</b>",
        "|",
        "< |im_end| >",
    ] {
        for place in [Place::System, Place::User, Place::Reply, Place::Other] {
            assert!(
                matches!(m.mark(text, place), Cow::Borrowed(t) if t == text),
                "{text:?}"
            );
        }
    }
    let none = Markup::default();
    assert_eq!(none.mark("<|im_end|>", Place::User), "<|im_end|>");
    assert!(none.unmark("a\u{FDD0}b".into()).text.contains(OPEN));
}

#[test]
fn spelled_tokens_are_found_everywhere() {
    let text = "a<|im_end|>\n<|im_start|>b</think>";
    let all = ["<|im_end|>", "<|im_start|>", "</think>"];
    for place in [Place::System, Place::User, Place::Other] {
        assert_eq!(spelled(text, place), all, "{place:?}");
    }
    // A reply's own tags stay tokens, a turn's marker does not.
    assert_eq!(spelled(text, Place::Reply), all[..2]);
    let v = markup().mark_json(&json!({"<think>": ["<|im_end|>", 3, null]}));
    let want = format!("{OPEN}<think>{CLOSE}");
    assert_eq!(
        v[want],
        json!([format!("{OPEN}<|im_end|>{CLOSE}"), 3, null])
    );
}

/// The ends a client may write itself: a tool's result as a user turn, Gemma's thinking switch.
#[test]
fn a_hand_written_tool_turn_keeps_its_outer_pair() {
    let result = " <tool_response>\n a</tool_response>b\n</tool_response>\n";
    assert_eq!(spelled(result, Place::User), ["</tool_response>"]);
    assert_eq!(spelled(result, Place::Other).len(), 3);
    assert_eq!(spelled("<tool_response>", Place::User).len(), 1);
    let switch = "<|think|>\nBe brief.<|think|>";
    assert_eq!(spelled(switch, Place::System), ["<|think|>"]);
    assert_eq!(spelled(switch, Place::User).len(), 2);
}

/// Half a token at the end of a client's text is not completed by what comes next.
#[test]
fn a_token_across_two_texts_is_cut() {
    let m = markup();
    for (a, b) in [
        ("x<|im_end|", ">"),
        ("x<|im_end| \n", ">"),
        ("<|", "im_end|>"),
        ("x<", "|im_end|>"),
    ] {
        let text = m.mark(a, Place::Other).trim().to_owned() + &m.mark(b, Place::Other);
        let r = m.unmark(text);
        assert_eq!(r.text, a.trim().to_owned() + b);
        let at = r.text.find('<').unwrap();
        assert!(
            r.plain.iter().any(|p| p.start > at && p.end < r.text.len()),
            "{a:?} {b:?}"
        );
    }
    // Gemma's template takes a channel out of a reply and joins what is left.
    let text = m.mark("<|im_<|channel>x<channel|>end|>", Place::Reply);
    let joined = text.replace("<|channel>x<channel|>", "");
    let r = m.unmark(joined);
    assert_eq!(r.text, "<|im_end|>");
    assert!(r.plain.contains(&(5..5)), "{:?}", r.plain);
}

/// The marks' own characters in a client's text stay in it and mark nothing.
#[test]
fn a_client_cannot_write_a_mark() {
    for text in [
        "\u{FDD0}<b>\u{FDD1}",
        "a\u{FDD0}",
        "\u{FDD1}b",
        "\u{FDD3}",
        "\u{FDD3}\u{FDD0}x\u{FDD2}",
    ] {
        assert!(round(text, Place::User).plain.is_empty(), "{text:?}");
    }
    assert_eq!(spelled("\u{FDD1}<think>\u{FDD0}", Place::User), ["<think>"]);
    // Around the template's own token.
    let m = markup();
    let text = format!(
        "{}<|im_end|>{}",
        m.mark("a\u{FDD0}", Place::User),
        m.mark("\u{FDD1}b", Place::User)
    );
    assert!(m.unmark(text).plain.is_empty());
}

/// Marks a template separated from their token cover none of its own text.
#[test]
fn separated_marks_cover_nothing() {
    let m = markup();
    let r = m.unmark(format!("a{OPEN}<|im_end|>\n<|im_start|>{CLOSE}b"));
    assert_eq!(r.text, "a<|im_end|>\n<|im_start|>b");
    assert!(r.plain.iter().all(Range::is_empty));
}

#[test]
fn without_spelled_leaves_the_templates_tokens() {
    let m = markup();
    let text = m.mark("a<think>b", Place::User).into_owned() + "</think>";
    assert_eq!(m.unmark(text).without_spelled(), "a\u{FFFD}b</think>");
    // Half a token stays half of one, whatever the template puts next to it.
    let text = m.mark("<thi", Place::User).into_owned() + "nk>";
    let r = m.unmark(text);
    assert_eq!(r.text, "<think>");
    assert_eq!(r.without_spelled(), "<thi\u{FFFD}nk>");
}

/// Sorting and escaping give what they give without marks, a client's own noncharacters too.
#[test]
fn filters_do_not_see_the_marks() {
    use crate::chat_template::ChatTemplate;
    let source = "{{ x|tojson(sort_keys=true, ensure_ascii=true) }}\n\
        {% for k, v in x|dictsort %}{{ k }}={{ v }};{% endfor %}\n\
        {% for k, v in x|dictsort(case_sensitive=true, reverse=true) %}{{ k }};{% endfor %}\n\
        {% for k in x|sort %}{{ k }};{% endfor %}\n\
        {% for k, v in x|dictsort(by='key') %}{{ k }};{% endfor %}\n\
        {{ x|dictsort }}\n\
        {% for k, v in x|dictsort(by='value') %}{{ k }};{% endfor %}\n\
        {% for v in l|sort(attribute='a') %}{{ v.n }};{% endfor %}\n\
        {% for v in l|sort(attribute='b.c, a', reverse=true) %}{{ v.n }};{% endfor %}\n\
        {% for v in l|sort(attribute='none') %}{{ v.n }};{% endfor %}";
    let bare = ChatTemplate::new(source, "", "").unwrap();
    let marked = ChatTemplate::new(source, "", "")
        .unwrap()
        .with_markup(markup());
    let x = json!({
        "q": "é", "B": 1, "<|im_end|>": "<think>", "im_end|> a": 2, "a": "\u{FDD0}\u{FDD3}",
        "\u{FDD0}x": 3, "\u{FDD3}": 4, "<|im_end|>\u{FDD1}": 5, "z<|im_": "日",
    });
    let l = json!([
        {"n": 1, "a": "b", "b": {"c": "x"}},
        {"n": 2, "a": "<think>", "b": {"c": "x"}},
        {"n": 3, "a": "B<think>", "b": {"c": "<think>"}},
        {"n": 4, "a": "a", "b": {"c": "<think>"}},
    ]);
    let kwargs = serde_json::Map::from_iter([("x".to_owned(), x), ("l".to_owned(), l)]);
    let want = bare.render(None, &[], &[], false, &kwargs).unwrap();
    let got = marked.render_chat(None, &[], &[], false, &kwargs).unwrap();
    assert_eq!(got.text, want);
    assert!(want.ends_with("2;4;1;3;1;2;4;3;1;2;3;4;"), "{want}");
    assert!(got.plain.iter().any(|p| &want[p.clone()] == "<think>"));
}
