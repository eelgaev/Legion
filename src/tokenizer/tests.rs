use super::*;

#[test]
fn byte_table_matches_gpt2() {
    let t = byte_to_char_table();
    assert_eq!(t[b'A' as usize], 'A');
    assert_eq!(t[b' ' as usize], '\u{120}'); // Ġ
    assert_eq!(t[b'\n' as usize], '\u{10A}'); // Ċ
    assert_eq!(t[0], '\u{100}');
    assert_eq!(t[0xAD], '\u{143}');
}

#[test]
fn byte_token_parse() {
    assert_eq!(parse_byte_token("<0x0A>"), Some(10));
    assert_eq!(parse_byte_token("<0xZZ>"), None);
    assert_eq!(parse_byte_token("abc"), None);
}

/// The `llama4` pre-tokenizer (Muse Glimmer's): case runs split, digits by three, `/` kept with
/// the punctuation before it (with the newlines after).
#[test]
fn gpt4o_pre_tokens() {
    let (re, ignore_merges) = pre_regex("llama4").unwrap();
    assert!(!ignore_merges);
    let re = Regex::new(re).unwrap();
    let split = |t: &str| -> Vec<String> {
        re.find_iter(t)
            .map(|m| m.unwrap().as_str().to_string())
            .collect()
    };
    assert_eq!(
        split("Hello WORLDwide, it's 12345 cases.//\n\nOK"),
        [
            "Hello",
            " WORLDwide",
            ",",
            " it's",
            " ",
            "123",
            "45",
            " cases",
            ".//\n\n",
            "OK"
        ]
    );
    assert_eq!(split("CamelCase"), ["Camel", "Case"]);
}

/// The `tekken-num3` pre-tokenizer (NemoChonk's): tekken's, with numbers in right-aligned
/// groups of three digits.
#[test]
fn tekken_num3_pre_tokens() {
    let (re, ignore_merges) = pre_regex("tekken-num3").unwrap();
    assert!(ignore_merges);
    let re = Regex::new(re).unwrap();
    let split = |t: &str| -> Vec<String> {
        re.find_iter(t)
            .map(|m| m.unwrap().as_str().to_string())
            .collect()
    };
    assert_eq!(
        split("Hello WORLDwide, it's 1234567 cases 12.//\n\nOK"),
        [
            "Hello",
            " WORLDwide",
            ",",
            " it",
            "'s",
            " ",
            "1",
            "234",
            "567",
            " cases",
            " ",
            "12",
            ".//\n\n",
            "OK"
        ]
    );
    assert_eq!(split("x 1000"), ["x", " ", "1", "000"]);
}

/// The `tekken` pre-tokenizer (Nemotron 3.5 Bolt 74B-A9B's): case runs split, single digits,
/// `/` kept with the punctuation before it, merges skipped for whole-vocabulary pieces.
#[test]
fn tekken_pre_tokens() {
    let (re, ignore_merges) = pre_regex("tekken").unwrap();
    assert!(ignore_merges);
    let re = Regex::new(re).unwrap();
    let split = |t: &str| -> Vec<String> {
        re.find_iter(t)
            .map(|m| m.unwrap().as_str().to_string())
            .collect()
    };
    assert_eq!(
        split("Hello WORLDwide, it's 12345 cases.//\n\nOK"),
        [
            "Hello",
            " WORLDwide",
            ",",
            " it",
            "'s",
            " ",
            "1",
            "2",
            "3",
            "4",
            "5",
            " cases",
            ".//\n\n",
            "OK"
        ]
    );
    assert_eq!(split("CamelCase"), ["Camel", "Case"]);
}

/// The `deepseek-v3` / `joyai-llm` pre-tokenizer: digits by three, CJK runs, then the third
/// expression on each piece on its own. The expected pieces are what the `tokenizers` library
/// gives with DeepSeek-V4.1-Flash's tokenizer.json (its three `Split` steps).
#[test]
fn deepseek3_pre_tokens() {
    assert_eq!(pre_regex("joyai-llm"), Some((RE_DEEPSEEK3, false)));
    assert_eq!(pre_regex("deepseek-v3"), Some((RE_DEEPSEEK3, false)));
    assert!(pre_splits("qwen35").is_empty());
    let res: Vec<Regex> = pre_splits("joyai-llm")
        .iter()
        .chain([&RE_DEEPSEEK3])
        .map(|re| Regex::new(re).unwrap())
        .collect();
    let split = |t: &str| -> Vec<String> {
        split_pieces(res.iter(), t)
            .into_iter()
            .map(|(s, e)| t[s..e].to_string())
            .collect()
    };
    let cases: [(&str, &[&str]); 12] = [
        (
            "Hello world, it's 12345 cases.\n\nOK",
            &[
                "Hello", " world", ",", " it", "'s", " ", "123", "45", " cases", ".\n\n", "OK",
            ],
        ),
        ("x  \n  y", &["x", "  \n", " ", " y"]),
        ("a\tb  c\n\n d", &["a", "\tb", " ", " c", "\n\n", " d"]),
        (
            "价格是1234元，日本語のテキスト。カタカナ",
            &[
                "价格是",
                "123",
                "4",
                "元",
                "，",
                "日本語のテキスト",
                "。",
                "カタカナ",
            ],
        ),
        (
            "\"quoted\" (paren) -dash x.y",
            &[
                "\"quoted", "\"", " (", "paren", ")", " -", "dash", " x", ".y",
            ],
        ),
        (
            "naïve café 3.14159 über",
            &["naïve", " café", " ", "3", ".", "141", "59", " über"],
        ),
        ("emoji 👍🏽 ok", &["emoji", " 👍🏽", " ok"]),
        (
            "line1\r\nline2   \n",
            &["line", "1", "\r\n", "line", "2", "   \n"],
        ),
        ("a\u{200b}b", &["a", "\u{200b}b"]),
        (
            "fn main() {\n    let x = 42;\n}\n",
            &[
                "fn", " main", "()", " {\n", "   ", " let", " x", " =", " ", "42", ";\n", "}\n",
            ],
        ),
        (
            "##Title\n- item_one: v2.0",
            &[
                "##", "Title", "\n", "-", " item", "_one", ":", " v", "2", ".", "0",
            ],
        ),
        ("", &[]),
    ];
    for (text, want) in cases {
        assert_eq!(split(text), want, "{text:?}");
    }
}

/// The `kimi-k2` pre-tokenizer (Kimi-K3's tiktoken split): Han runs apart from the letters
/// around them, case runs split, digits by three.
#[test]
fn kimi_pre_tokens() {
    let (re, ignore_merges) = pre_regex("kimi-k2").unwrap();
    assert!(!ignore_merges);
    let re = Regex::new(re).unwrap();
    let split = |t: &str| -> Vec<String> {
        re.find_iter(t)
            .map(|m| m.unwrap().as_str().to_string())
            .collect()
    };
    assert_eq!(
        split("Hello WORLDwide, it's 12345 cases.\n\nOK"),
        [
            "Hello",
            " WORLDwide",
            ",",
            " it's",
            " ",
            "123",
            "45",
            " cases",
            ".\n\n",
            "OK"
        ]
    );
    assert_eq!(split("abc中文def"), ["abc", "中文", "def"]);
    assert_eq!(split("CamelCase"), ["Camel", "Case"]);
}

/// Qwen4's pre-tokenizer is Qwen3.5's regex with llama.cpp's `ignore_merges` (an in-vocabulary
/// pre-token is one token, whatever its merges would make).
#[test]
fn qwen4_pre_tokenizer() {
    assert_eq!(pre_regex("qwen4"), Some((RE_QWEN35, true)));
    assert_eq!(pre_regex("qwen35"), Some((RE_QWEN35, false)));
    assert!(pre_splits("qwen4").is_empty());
}

/// `tests/data`.
fn data() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// A vocabulary of `bos` and `eos`, control tokens; other text encodes to nothing.
fn bos_vocab(bos: &str, eos: &str, add_bos: bool, add_eos: bool) -> Tokenizer {
    use crate::gguf::{GgufWriter, Value};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vocab.gguf");
    let mut w = GgufWriter::new();
    let strings = |s: &[&str]| Value::Array(s.iter().map(|t| Value::String((*t).into())).collect());
    for (key, value) in [
        ("tokenizer.ggml.model", Value::String("gpt2".into())),
        ("tokenizer.ggml.pre", Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens", strings(&[bos, eos])),
        (
            "tokenizer.ggml.token_type",
            Value::Array(vec![Value::I32(3), Value::I32(3)]),
        ),
        ("tokenizer.ggml.merges", strings(&[])),
        ("tokenizer.ggml.bos_token_id", Value::U32(0)),
        ("tokenizer.ggml.eos_token_id", Value::U32(1)),
        ("tokenizer.ggml.add_bos_token", Value::Bool(add_bos)),
        ("tokenizer.ggml.add_eos_token", Value::Bool(add_eos)),
    ] {
        w.set(key, &value).unwrap();
    }
    w.write(&path).unwrap();
    Tokenizer::from_gguf(&crate::gguf::GgufFile::open(path).unwrap()).unwrap()
}

fn gemma4_vocab() -> Tokenizer {
    Tokenizer::from_gguf(
        &crate::gguf::GgufFile::open(data().join("ggml-vocab-gemma-4.gguf")).unwrap(),
    )
    .unwrap()
}

/// The template's BOS and EOS texts, its models' `add_bos`, and how many BOS a chat of it
/// starts with: what the model's files say (GGUF metadata or tokenizer.json).
fn template_bos(name: &str) -> (&'static str, &'static str, bool, usize) {
    match name {
        "gemma3" => ("<bos>", "<end_of_turn>", true, 1),
        "gemma4" => ("<bos>", "<eos>", true, 1),
        "muse15" => ("<|begin_of_text|>", "<|eot|>", true, 1),
        "deepseek41" => ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", false, 1),
        "glm53" => ("[gMASK]", "<|endoftext|>", false, 1),
        "nemotron35" => ("<s>", "<|im_end|>", false, 0),
        "qwen3" | "qwen36" | "qwen4" => ("<|endoftext|>", "<|im_end|>", false, 0),
        "inkling2" => ("", "<|content_model_end_sampling|>", false, 0),
        other => panic!("{other}.jinja: add its BOS here"),
    }
}

/// One BOS token at the start of a rendered chat, for every template in
/// `tests/data/chat_template/templates`: the template's own or the tokenizer's, never both.
#[test]
fn every_template_gives_at_most_one_bos() {
    let mut twice = Vec::new();
    let dir = data().join("chat_template/templates");
    for file in std::fs::read_dir(dir).unwrap() {
        let path = file.unwrap().path();
        let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
        let (bos, eos, add_bos, want) = template_bos(&name);
        let tpl = crate::chat_template::ChatTemplate::new(
            &std::fs::read_to_string(&path).unwrap(),
            bos,
            eos,
        )
        .unwrap();
        let user = crate::engine::Message {
            role: Some(crate::engine::Role::User),
            content: "Hello there!".into(),
            ..Default::default()
        };
        for system in [None, Some("Be brief.")] {
            let text = tpl
                .render(
                    system,
                    std::slice::from_ref(&user),
                    &[],
                    true,
                    &Default::default(),
                )
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let tok = if name == "gemma4" {
                gemma4_vocab()
            } else {
                // Inkling-2 has no BOS: a token no template writes stands in.
                let bos = if bos.is_empty() { "<none>" } else { bos };
                bos_vocab(bos, eos, add_bos, false)
            };
            let id = tok.bos_id().unwrap();
            let count = |ids: &[u32]| ids.iter().filter(|&&t| t == id).count();
            let chat = tok.encode_chat(&text);
            assert_eq!(count(&chat), want, "{name}: {text:?}");
            assert!(want == 0 || chat[0] == id, "{name}");
            // As a raw prompt, the template's BOS and the tokenizer's.
            if count(&tok.encode(&text, true)) > 1 {
                twice.push(name.clone());
            }
        }
    }
    twice.sort();
    twice.dedup();
    assert_eq!(twice, ["gemma3", "gemma4", "muse15"]);
}

/// Only a leading BOS the tokenizer would repeat is dropped, and an EOS is still added.
#[test]
fn encode_chat_drops_only_the_repeated_bos() {
    let tok = bos_vocab("<s>", "</s>", true, true);
    assert_eq!(tok.encode_chat("<s>hi"), [0, 1]);
    assert_eq!(tok.encode_chat("hi"), [0, 1]);
    assert_eq!(tok.encode_chat("<s>hi<s>"), [0, 0, 1]);
    assert_eq!(tok.encode("<s>hi", true), [0, 0, 1]);
    let tok = bos_vocab("<s>", "</s>", false, false);
    assert_eq!(tok.encode_chat("<s>hi"), [0]);
    assert_eq!(tok.encode_chat("hi"), Vec::<u32>::new());
}
