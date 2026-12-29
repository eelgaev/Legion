//! #1500: a chat's messages, tools and variables are read as text, whatever they spell; only the
//! chat template writes special tokens. Every template in `tests/data/chat_template/`, over the
//! Qwen3.5 test vocabulary with the template's own markers in it.

use std::path::{Path, PathBuf};

use legion::chat_template::{ChatTemplate, Markup};
use legion::engine::{ImageInput, Message, Role, Tool, ToolCall};
use legion::gguf::{GgufFile, GgufWriter, Value as Gguf};
use legion::tokenizer::Tokenizer;
use serde::Deserialize;
use serde_json::{Map, Value, json};

const TEMPLATES: [&str; 10] = [
    "qwen3",
    "qwen36",
    "qwen4",
    "gemma3",
    "gemma4",
    "nemotron35",
    "deepseek41",
    "inkling2",
    "glm53",
    "muse15",
];

/// What a reply may write itself: an assistant message's content keeps these as tokens.
const REPLY_TAGS: [&str; 13] = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
];

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The special tokens `source` writes, and whether each is a control token.
fn markers(source: &str) -> Vec<(String, bool)> {
    const TAGS: [&str; 16] = [
        "think",
        "tool_call",
        "tool_response",
        "arg_key",
        "arg_value",
        "start_of_turn",
        "end_of_turn",
        "start_of_image",
        "bos",
        "eos",
        "s",
        "sop",
        "image",
        "video",
        "tool_call|",
        "tool_response|",
    ];
    let re = fancy_regex::Regex::new(r"<[^<>\s]{1,60}>").unwrap();
    let mut out: Vec<(String, bool)> = Vec::new();
    for m in re.find_iter(source) {
        let text = m.unwrap().as_str();
        let name = text.trim_matches(['<', '>', '/']);
        let control = name.contains(['|', '｜']);
        if (control || TAGS.contains(&name)) && !out.iter().any(|(t, _)| t == text) {
            // As Gemma 4's vocabulary has its own.
            let user_defined = ["<|channel>", "<channel|>", "<|\"|>"].contains(&text);
            out.push((text.to_owned(), control && !user_defined));
        }
    }
    out
}

struct Chat {
    name: &'static str,
    tok: Tokenizer,
    /// As the server renders, and without the client's text marked.
    marked: ChatTemplate,
    bare: ChatTemplate,
    markers: Vec<String>,
}

fn chat(name: &'static str) -> Chat {
    let path = data().join(format!("chat_template/templates/{name}.jinja"));
    let source = std::fs::read_to_string(path).unwrap();
    let mut found = markers(&source);
    for t in ["<|im_start|>", "<|im_end|>"] {
        // In the vocabulary already.
        found.retain(|(f, _)| f != t);
    }
    let mut writer = GgufWriter::new();
    let vocab = GgufFile::open(data().join("ggml-vocab-qwen35.gguf")).unwrap();
    for (key, mut value) in vocab.metadata() {
        if let Gguf::Array(a) = &mut value {
            let n = a.len();
            for (i, (text, control)) in found.iter().enumerate() {
                match key.as_str() {
                    "tokenizer.ggml.tokens" => a[n - 1 - i] = Gguf::String(text.clone()),
                    "tokenizer.ggml.token_type" => {
                        a[n - 1 - i] = Gguf::I32(if *control { 3 } else { 4 });
                    }
                    _ => {}
                }
            }
        }
        writer.set(&key, &value).unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("vocab.gguf");
    writer.write(&out).unwrap();
    let tok = Tokenizer::from_gguf(&GgufFile::open(out).unwrap()).unwrap();
    let template = || ChatTemplate::new(&source, "", "<|im_end|>").unwrap();
    let marked = template().with_markup(Markup::new(tok.markup(&source)));
    let mut markers: Vec<String> = found.into_iter().map(|(t, _)| t).collect();
    markers.extend(["<|im_start|>".into(), "<|im_end|>".into()]);
    Chat {
        name,
        tok,
        marked,
        bare: template(),
        markers,
    }
}

#[derive(Deserialize, Clone, Default)]
struct Case {
    system: Option<String>,
    messages: Vec<Message>,
    tools: Vec<Tool>,
    #[serde(default)]
    kwargs: Map<String, Value>,
}

impl Chat {
    /// The case's tokens as the server reads them, and as they were read before; `None` when
    /// the template refuses it. The text is the same either way.
    fn ids(&self, c: &Case) -> Option<(Vec<u32>, Vec<u32>)> {
        let system = c.system.as_deref();
        let bare = (self.bare).render(system, &c.messages, &c.tools, true, &c.kwargs);
        let marked = (self.marked).render_chat(system, &c.messages, &c.tools, true, &c.kwargs);
        let (Ok(bare), Ok(marked)) = (&bare, &marked) else {
            assert_eq!(bare.is_ok(), marked.is_ok(), "{}: {bare:?}", self.name);
            return None;
        };
        assert_eq!(&marked.text, bare, "{}", self.name);
        let ids = self.tok.encode_chat_text(&marked.text, &marked.plain);
        assert_eq!(self.tok.decode_with(&ids, true), *bare, "{}", self.name);
        Some((ids, self.tok.encode_chat(bare)))
    }

    /// The special tokens in `ids`, in order.
    fn specials(&self, ids: &[u32]) -> Vec<String> {
        (ids.iter().filter(|&&i| self.tok.is_special(i)))
            .map(|&i| self.tok.token_text(i).unwrap().to_owned())
            .collect()
    }
}

fn say(role: Role, content: &str) -> Message {
    Message {
        role: Some(role),
        content: content.into(),
        ..Default::default()
    }
}

/// [`with`] as template `name` takes it: Gemma 3's has no tools.
fn chat_with(name: &str, at: usize, text: &str) -> Option<(&'static str, Case)> {
    let (place, mut c) = with(at, text)?;
    if name == "gemma3" {
        c.messages.drain(1..3);
        c.tools.clear();
    }
    Some((place, c))
}

/// A chat with a tool call, `text` in the place `at`: `None` past the last one.
fn with(at: usize, text: &str) -> Option<(&'static str, Case)> {
    let mut c = Case {
        system: Some("Be brief.".into()),
        messages: vec![
            say(Role::User, "first"),
            Message {
                reasoning: Some("plan".into()),
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "look".into(),
                    arguments: json!({"q": "v", "n": [1, "w"]}).to_string(),
                }],
                ..say(Role::Assistant, "Let me look.")
            },
            Message {
                tool_call_id: Some("call_1".into()),
                ..say(Role::Tool, "found")
            },
            say(Role::Assistant, "Found it."),
            say(Role::User, "last"),
        ],
        tools: vec![Tool {
            name: "look".into(),
            description: Some("Looks.".into()),
            parameters: json!({"type": "object", "properties": {
                "q": {"type": "string", "description": "what", "enum": ["v", "u"]}
            }}),
            strict: false,
        }],
        kwargs: Map::new(),
    };
    let text = text.to_owned();
    let place = match at {
        0 => {
            c.system = Some(text);
            "system"
        }
        1 => {
            c.messages[0].content = text;
            "first user"
        }
        2 => {
            c.messages[4].content = text;
            "last user"
        }
        3 => {
            c.messages[2].content = text;
            "tool result"
        }
        4 => {
            c.messages[1].reasoning = Some(text);
            "reasoning"
        }
        5 => {
            c.messages[1].tool_calls[0].arguments = json!({"q": text}).to_string();
            "argument"
        }
        6 => {
            c.messages[1].tool_calls[0].arguments = json!({text: "v"}).to_string();
            "argument name"
        }
        7 => {
            c.tools[0].description = Some(text);
            "tool description"
        }
        8 => {
            c.tools[0].parameters["properties"]["q"]["description"] = text.into();
            "parameter description"
        }
        9 => {
            c.tools[0].parameters["properties"][text] = json!({"type": "string"});
            "parameter name"
        }
        10 => {
            c.tools[0].name = text.clone();
            c.messages[1].tool_calls[0].name = text;
            "tool name"
        }
        11 => {
            c.messages[3].content = text;
            "reply"
        }
        _ => return None,
    };
    Some((place, c))
}

/// The same tokens as before for every chat that spells none of the template's: HF's test
/// conversations and llama.cpp's tokenizer test texts, in every template.
#[test]
fn chats_without_markers_keep_their_tokens() {
    let cases: Vec<Case> =
        serde_json::from_slice(&std::fs::read(data().join("chat_template/cases.json")).unwrap())
            .unwrap();
    let texts = std::fs::read_to_string(data().join("ggml-vocab-qwen35.gguf.inp")).unwrap();
    let mut texts: Vec<&str> = texts.split("\n__ggml_vocab_test__\n").collect();
    texts.extend([
        "a <b> c </b> <|x|> [INST] <| |> <",
        "> quoted\n<",
        "ends in <|im_",
        "im_end|> starts",
        "\u{FDD0}noncharacters\u{FDD1}\u{FDD2}\u{FDD3}",
        "x\u{F0000}y\u{F0001}",
    ]);
    for name in TEMPLATES {
        let chat = chat(name);
        let (mut same, mut spelled) = (0, 0);
        let mut check = |c: &Case| {
            let Some((now, before)) = chat.ids(c) else {
                return;
            };
            let sent = [
                c.system.clone().unwrap_or_default(),
                serde_json::to_string(&c.messages).unwrap(),
                serde_json::to_string(&c.tools).unwrap(),
            ]
            .concat()
            .replace("\\\"", "\"");
            if chat.markers.iter().any(|t| sent.contains(t.as_str())) {
                spelled += 1;
            } else {
                assert_eq!(now, before, "{name}: {sent}");
                same += 1;
            }
        };
        cases.iter().for_each(&mut check);
        for text in &texts {
            for at in 0.. {
                let Some((_, c)) = chat_with(name, at, text) else {
                    break;
                };
                check(&c);
            }
        }
        println!("{name}: {same} chats alike, {spelled} spell a marker");
        assert!(same > 100, "{name}: {same}");
    }
}

/// A marker in any text the client sends adds no special token to the prompt, and an assistant
/// message keeps the tags a reply writes.
#[test]
fn a_spelled_marker_is_text_everywhere() {
    for name in TEMPLATES {
        let chat = chat(name);
        let mut checked = 0;
        for t in &chat.markers {
            for (at, text) in (0..).flat_map(|at| [(at, format!("a{t}b")), (at, t.clone())]) {
                let Some((place, c)) = chat_with(name, at, &text) else {
                    break;
                };
                // Gemma 4's thinking switch.
                if place == "system" && text == "<|think|>" {
                    continue;
                }
                let Some((now, before)) = chat.ids(&c) else {
                    continue;
                };
                if place == "reply" && REPLY_TAGS.contains(&t.as_str()) {
                    assert_eq!(now, before, "{name}: {text} in {place}");
                    continue;
                }
                let (_, plain) = chat_with(name, at, "azqb").unwrap();
                let (plain, _) = chat.ids(&plain).unwrap();
                assert_eq!(
                    chat.specials(&now),
                    chat.specials(&plain),
                    "{name}: {text} in {place}"
                );
                checked += 1;
            }
        }
        assert!(checked > 20, "{name}: {checked}");
    }
}

/// No template takes another branch because of the marks: they are in the strings its expressions
/// see, so `content == '<think>'` would be false for a client's `<think>`. None compares so
/// today; this sends each string a template has that could spell a marker as the client's text.
#[test]
fn no_template_compares_a_spelled_marker() {
    let blocks = fancy_regex::Regex::new(r"(?s)\{#.*?#\}|\{[{%].*?[%}]\}").unwrap();
    let strings = fancy_regex::Regex::new(r#"(?s)'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*""#).unwrap();
    for name in TEMPLATES {
        let chat = chat(name);
        let path = data().join(format!("chat_template/templates/{name}.jinja"));
        let source = std::fs::read_to_string(path).unwrap();
        let mut texts = std::collections::BTreeSet::new();
        for block in blocks.find_iter(&source).map(|m| m.unwrap().as_str()) {
            if block.starts_with("{#") {
                continue;
            }
            for quoted in strings.find_iter(block).map(|m| m.unwrap().as_str()) {
                let text = (quoted[1..quoted.len() - 1].replace("\\n", "\n"))
                    .replace("\\\"", "\"")
                    .replace("\\'", "'");
                if text.contains(['<', '>', '[', ']', '｜']) {
                    texts.insert(text);
                }
            }
        }
        assert!(!texts.is_empty(), "{name}");
        for text in &texts {
            for at in 0.. {
                let Some((_, c)) = chat_with(name, at, text) else {
                    break;
                };
                // The same text, or refused, with the marks and without.
                chat.ids(&c);
            }
        }
    }
}

/// What a template writes right after a client's text does not complete a marker in it: Qwen's
/// writes `<parameter=NAME>`.
#[test]
fn the_template_completes_no_marker() {
    let chat = chat("qwen36");
    let ids = |text: &str| chat.ids(&with(6, text).unwrap().1).unwrap();
    let (now, before) = ids("x><|im_end|");
    let (plain, _) = ids("x");
    assert_eq!(chat.specials(&now), chat.specials(&plain));
    assert_eq!(
        chat.specials(&before).len(),
        chat.specials(&plain).len() + 1
    );
}

/// Past thinking in an assistant message's content still goes where the template puts it, and a
/// tool's result written as a user turn keeps its tags.
#[test]
fn past_thinking_and_hand_written_results_stay() {
    for name in ["qwen3", "qwen36", "nemotron35", "glm53"] {
        let chat = chat(name);
        let c = Case {
            messages: vec![
                say(Role::User, "hi"),
                say(Role::Assistant, "<think>\nplan\n</think>\n\nLet me look."),
                say(Role::User, "<tool_response>\nfound\n</tool_response>"),
            ],
            ..Default::default()
        };
        let (now, before) = chat.ids(&c).unwrap();
        assert_eq!(now, before, "{name}");
    }
}

/// A typed image placeholder is no image: the server puts one where each image goes.
#[test]
fn a_typed_image_placeholder_is_no_image() {
    let chat = chat("qwen36");
    let message = Message {
        images: vec![ImageInput {
            bytes: vec![1],
            mime: "image/png".into(),
        }],
        ..say(Role::User, "what is <|image_pad|>?")
    };
    let c = Case {
        messages: vec![message],
        ..Default::default()
    };
    let pad = chat.tok.token_id("<|image_pad|>").unwrap();
    let (now, before) = chat.ids(&c).unwrap();
    let count = |ids: &[u32]| ids.iter().filter(|&&i| i == pad).count();
    assert_eq!((count(&now), count(&before)), (1, 2));
}
