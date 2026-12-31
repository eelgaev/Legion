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
        split_pieces(res.iter(), t, &mut false)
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

/// #1434: a prompt's tokens before a place in its text, with a BOS the text has not and without.
#[test]
fn tokens_within_stops_at_the_byte() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    crate::model::nemochonk::tiny::write(&path, 5, 64).unwrap();
    let mut t = Tokenizer::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
    let text = "a history, then a message";
    for bos in [false, true] {
        t.add_bos = bos && t.bos.is_some();
        let ids = t.encode_with(text, true, true);
        let first = usize::from(t.add_bos);
        for at in [0, 11, text.len()] {
            let n = t.tokens_within(&ids, text, at);
            assert_eq!(t.decode(&ids[first..n]), text[..at], "bos {bos}, {at}");
        }
        // Text the tokens are not of.
        assert_eq!(t.tokens_within(&ids, "no", 2), first);
    }
}

/// [`ascii::word_end`] is the Qwen patterns' match wherever it answers, on random strings of the
/// characters that matter to them, and it answers for most of plain text.
#[test]
fn ascii_words_are_the_regex_matches() {
    let alphabet: Vec<char> = "aZstrevmlLd09 '.,!-_\n\r\t\u{1}\u{7f}\u{b}\u{85}\u{a0}é\u{300}日٣½"
        .chars()
        .collect();
    let mut state = 77u64;
    let mut next = |n: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % n
    };
    for re in [RE_QWEN2, RE_QWEN35] {
        let regex = Regex::new(re).unwrap();
        let mut answered = 0;
        for _ in 0..60_000 {
            let len = 1 + next(9);
            let text: String = (0..len).map(|_| alphabet[next(alphabet.len())]).collect();
            let mut pos = 0;
            while pos < text.len() {
                let m = regex.find_from_pos(&text, pos).unwrap().unwrap();
                assert_eq!(m.start(), pos, "{text:?}");
                if let Some(end) = ascii::word_end(text.as_bytes(), pos) {
                    assert_eq!(end, m.end(), "{text:?} from {pos}");
                    answered += 1;
                }
                pos = m.end();
            }
        }
        assert!(answered > 50_000, "{answered}");
        let text = "The cache holds 64 lines, each (64 bytes) wide; it's read in 3 cycles.";
        let mut pos = 0;
        let mut asked = 0;
        while pos < text.len() {
            pos = ascii::word_end(text.as_bytes(), pos).unwrap_or_else(|| {
                asked += 1;
                regex.find_from_pos(text, pos).unwrap().unwrap().end()
            });
        }
        assert_eq!(asked, 1);
    }
}
