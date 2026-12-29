use super::*;

#[test]
fn added_tokens_are_found_by_content() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"added_tokens": [{"id": 7, "content": "<|endoftext|>"}, {"id": 9, "content": "<|user|>"}]}"#,
    )
    .unwrap();
    assert_eq!(added_token_id(dir.path(), "<|user|>").unwrap(), Some(9));
    assert_eq!(added_token_id(dir.path(), "<|observation|>").unwrap(), None);
    let empty = tempfile::tempdir().unwrap();
    assert_eq!(added_token_id(empty.path(), "<|user|>").unwrap(), None);
}

#[test]
fn the_compat_tokenizer_stands_in_for_a_missing_top_one() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("tokenizer-compat")).unwrap();
    std::fs::write(
        dir.path().join("tokenizer-compat/tokenizer.json"),
        r#"{"added_tokens": [{"id": 3, "content": "<think>"}]}"#,
    )
    .unwrap();
    assert_eq!(added_token_id(dir.path(), "<think>").unwrap(), Some(3));
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"added_tokens": [{"id": 5, "content": "<think>"}]}"#,
    )
    .unwrap();
    assert_eq!(added_token_id(dir.path(), "<think>").unwrap(), Some(5));
}

#[test]
fn the_compat_chat_template_stands_in_for_a_missing_top_one() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(template_file(dir.path(), true).unwrap(), None);
    std::fs::create_dir(dir.path().join("tokenizer-compat")).unwrap();
    std::fs::write(
        dir.path().join("tokenizer-compat/chat_template.jinja"),
        "compat",
    )
    .unwrap();
    assert_eq!(
        template_file(dir.path(), true).unwrap().as_deref(),
        Some("compat")
    );
    // Other checkpoints never read it.
    assert_eq!(template_file(dir.path(), false).unwrap(), None);
    std::fs::write(
        dir.path().join("chat_template.json"),
        r#"{"chat_template": "json"}"#,
    )
    .unwrap();
    assert_eq!(
        template_file(dir.path(), true).unwrap().as_deref(),
        Some("json")
    );
    std::fs::write(dir.path().join("chat_template.jinja"), "top").unwrap();
    assert_eq!(
        template_file(dir.path(), true).unwrap().as_deref(),
        Some("top")
    );
}

#[test]
fn template_processing_adds_a_leading_bos_only() {
    // Muse Glimmer 1.5's post-processor: `<|begin_of_text|> $A`, pair `<bos> $A <bos> $B`.
    let p: Json = serde_json::from_str(
        r#"{"type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                     {"Sequence": {"id": "A", "type_id": 0}},
                     {"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 1}},
                     {"Sequence": {"id": "B", "type_id": 1}}]}"#,
    )
    .unwrap();
    let s = |t: &str| Some(t.to_string());
    let specials = [s("<|begin_of_text|>"), s("<|end_of_text|>"), None];
    assert_eq!(
        template_adds(&p, &specials).unwrap(),
        vec![("bos", true), ("sep", false)]
    );
    // A leading token other than the BOS would not be added: refused.
    let other = [s("<s>"), s("</s>"), None];
    let err = template_adds(&p, &other).unwrap_err();
    assert!(err.contains("is not the tokenizer's BOS"), "{err}");
}

#[test]
fn template_processing_after_byte_level_keeps_its_bos() {
    let s = |t: &str| Some(t.to_string());
    let specials = [s("<s>"), s("</s>"), None];
    let template = r#"{"type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": "<s>"}}, {"Sequence": {"id": "A"}}],
        "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}}"#;
    let byte_level = r#"{"type": "ByteLevel", "add_prefix_space": false}"#;
    for order in [
        format!("[{byte_level}, {template}]"),
        format!("[{template}, {byte_level}]"),
    ] {
        let pp: Json =
            serde_json::from_str(&format!(r#"{{"type": "Sequence", "processors": {order}}}"#))
                .unwrap();
        let add = post_processor_adds(Some(&pp), &specials).unwrap();
        assert_eq!(add.get("bos"), Some(&true), "{order}");
        assert_eq!(add.get("eos"), Some(&false), "{order}");
    }
    // ByteLevel alone still adds nothing; no post-processor sets no flag.
    let pp: Json = serde_json::from_str(byte_level).unwrap();
    let add = post_processor_adds(Some(&pp), &specials).unwrap();
    assert_eq!(
        (add.get("bos"), add.get("eos")),
        (Some(&false), Some(&false))
    );
    assert!(post_processor_adds(None, &specials).unwrap().is_empty());
    assert!(
        post_processor_adds(Some(&Json::Null), &specials)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn template_processing_refuses_singles_it_cannot_encode() {
    let s = |t: &str| Some(t.to_string());
    let specials = [s("<s>"), s("</s>"), None];
    let single = |els: &str| -> Result<Vec<(&'static str, bool)>, String> {
        let p: Json = serde_json::from_str(&format!(r#"{{"single": [{els}]}}"#)).unwrap();
        template_adds(&p, &specials)
    };
    let (bos, a, eos) = (
        r#"{"SpecialToken": {"id": "<s>"}}"#,
        r#"{"Sequence": {"id": "A"}}"#,
        r#"{"SpecialToken": {"id": "</s>"}}"#,
    );
    let marker = r#"{"SpecialToken": {"id": "<m>"}}"#;
    // `<s> $A <m> </s>`: the marker could not be inserted.
    let err = single(&format!("{bos}, {a}, {marker}, {eos}")).unwrap_err();
    assert!(err.contains("more than one token around $A"), "{err}");
    assert!(single(&format!("{bos}, {marker}, {a}")).is_err());
    // A trailing token other than the EOS, a second sequence, no $A, a multi-id token.
    assert!(single(&format!("{a}, {marker}")).is_err());
    assert!(single(&format!(r#"{a}, {{"Sequence": {{"id": "B"}}}}"#)).is_err());
    assert!(single(&format!("{bos}, {eos}")).is_err());
    let p: Json = serde_json::from_str(
        r#"{"single": [{"Sequence": {"id": "A"}}, {"SpecialToken": {"id": "<pair>"}}],
            "special_tokens": {"<pair>": {"id": "<pair>", "ids": [5, 6]}}}"#,
    )
    .unwrap();
    let err = template_adds(&p, &[None, None, None]).unwrap_err();
    assert!(err.contains("is 2 ids"), "{err}");
    // The shapes it can encode.
    assert_eq!(single(a).unwrap(), vec![]);
    assert_eq!(single(&format!("{bos}, {a}")).unwrap(), vec![("bos", true)]);
    assert_eq!(
        single(&format!("{bos}, {a}, {eos}")).unwrap(),
        vec![("bos", true), ("eos", true)]
    );
}

#[test]
fn template_processing_reads_a_trailing_eos_and_a_separator() {
    let p: Json = serde_json::from_str(
        r#"{"single": [{"Sequence": {"id": "A"}}, {"SpecialToken": {"id": "</s>"}}],
            "pair": [{"Sequence": {"id": "A"}}, {"SpecialToken": {"id": "</s>"}},
                     {"SpecialToken": {"id": "</s>"}}, {"Sequence": {"id": "B"}},
                     {"SpecialToken": {"id": "</s>"}}]}"#,
    )
    .unwrap();
    let specials = [None, Some("</s>".to_string()), None];
    assert_eq!(
        template_adds(&p, &specials).unwrap(),
        vec![("eos", true), ("sep", true)]
    );
}

/// A tokenizer from the steps `dir`'s `tokenizer.json` states, over a checkpoint of one tensor.
fn stated(dir: &Path, vocab: u64) -> Result<crate::tokenizer::Tokenizer, String> {
    stated_or_made(dir, None, vocab)
}

/// [`stated`] with the importer's directory `made`.
fn stated_or_made(
    dir: &Path,
    made: Option<&Path>,
    vocab: u64,
) -> Result<crate::tokenizer::Tokenizer, String> {
    let ck = tempfile::tempdir().unwrap();
    let head = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(head);
    file.extend_from_slice(&[0; 4]);
    std::fs::write(ck.path().join("model.safetensors"), file).unwrap();
    let ckpt = crate::safetensors::Checkpoint::open(ck.path()).unwrap();
    let mut b = Builder::new(std::sync::Arc::new(ckpt));
    as_stated(&mut b, dir, made, &serde_json::json!({}), vocab)?;
    b.direct("w", "w", None)?;
    let g = b.finish(ck.path().into()).map_err(|e| e.to_string())?;
    crate::tokenizer::Tokenizer::from_gguf(&g).map_err(|e| e.to_string())
}

/// What Legion's tokenizer says to one case of the original's: the kinds of answers that differ.
fn differs(tok: &crate::tokenizer::Tokenizer, c: &Json) -> Vec<&'static str> {
    let ids = |k: &str| serde_json::from_value::<Vec<u32>>(c[k].clone()).ok();
    let text = c["text"].as_str().unwrap();
    let plain = ids("plain").expect("plain ids");
    let mut bad = Vec::new();
    if tok.encode_with(text, false, true) != plain {
        bad.push("ids");
    }
    if tok.encode_with(text, true, true) != ids("ids").expect("ids") {
        bad.push("around");
    }
    if c["back"]
        .as_str()
        .is_some_and(|b| tok.decode_with(&plain, true) != b)
    {
        bad.push("back");
    }
    if c["shown"].as_str().is_some_and(|b| tok.decode(&plain) != b) {
        bad.push("shown");
    }
    let mut stream = tok.decode_stream().render_special(true).begins();
    let mut out: String = plain.iter().map(|&id| stream.push(id)).collect();
    out += &stream.finish();
    // How many marks stand for broken bytes is open while more of them may come.
    if (c["back"].as_str()).is_some_and(|b| !b.contains('\u{FFFD}') && b != out) {
        bad.push("stream");
    }
    bad
}

/// `LEGION_TEST_TOKENIZERS`: a directory of tokenizer folders, one of the same names with `.json`
/// files of texts and what the original tokenizer makes of them (`plain`: ids, `ids`: with those
/// around, `back`, `shown`: the text again, with and without special tokens), and one with the
/// importer's folders, `tk:cases:made`. One line for each tokenizer.
#[test]
#[ignore = "needs a model (LEGION_TEST_TOKENIZERS: tokenizer.json files and the library's ids)"]
fn stated_steps_give_the_librarys_ids() {
    let v = std::env::var("LEGION_TEST_TOKENIZERS").expect("LEGION_TEST_TOKENIZERS");
    let [tk, cases, made] = *v.split(':').collect::<Vec<_>>() else {
        panic!("tk:cases:made");
    };
    let mut names: Vec<_> = (std::fs::read_dir(cases).unwrap())
        .filter_map(|e| {
            Some(
                e.unwrap()
                    .file_name()
                    .to_str()?
                    .strip_suffix(".json")?
                    .to_string(),
            )
        })
        .collect();
    names.sort();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let wrong = std::sync::atomic::AtomicUsize::new(0);
    let one = |name: &str| {
        let made = Path::new(made).join(name);
        let made = made.exists().then_some(made);
        let tok = match stated_or_made(&Path::new(tk).join(name), made.as_deref(), 400_000) {
            Ok(t) => t,
            Err(e) => return println!("{name}: refused: {e}"),
        };
        let json = std::fs::read_to_string(Path::new(cases).join(format!("{name}.json"))).unwrap();
        let all: Vec<Json> = serde_json::from_str(&json).unwrap();
        let bad: Vec<_> = (all.iter())
            .map(|c| (c["text"].as_str().unwrap(), differs(&tok, c), c))
            .filter(|(_, d, _)| !d.is_empty())
            .collect();
        let mut line = format!(
            "{name}: {} of {} texts right",
            all.len() - bad.len(),
            all.len()
        );
        for (t, d, c) in bad.iter().take(3) {
            let t: String = t.chars().take(60).collect();
            line += &format!("\n   {t:?} {d:?}");
            if d.contains(&"ids") {
                let got = tok.encode_with(c["text"].as_str().unwrap(), false, true);
                let want: Vec<u32> = serde_json::from_value(c["plain"].clone()).unwrap();
                let at = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
                let show = |v: &[u32]| {
                    let v = &v[at.min(v.len())..(at + 6).min(v.len())];
                    let v: Vec<_> = v.iter().map(|&i| tok.token_text(i)).collect();
                    format!("{v:?}")
                };
                line += &format!(" at {at}: {} want {}", show(&got), show(&want));
            }
        }
        println!("{line}");
        wrong.fetch_add(bad.len(), std::sync::atomic::Ordering::Relaxed);
    };
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism()
            .map_or(1, |n| n.get() / 2)
            .max(1)
        {
            s.spawn(|| {
                while let Some(n) =
                    names.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                {
                    one(n);
                }
            });
        }
    });
    assert_eq!(wrong.into_inner(), 0);
}

fn write_tokenizer(j: Json) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), j.to_string()).unwrap();
    dir
}

/// Plain text with marks for spaces and `<0xXX>` bytes: the mark in front of the text, merges,
/// bytes for what the vocabulary lacks, and a special token that takes the space behind it.
#[test]
fn plain_text_vocabularies_follow_their_stated_steps() {
    let vocab = serde_json::json!({
        "<s>": 0, "▁": 1, "h": 2, "i": 3, "hi": 4, "▁hi": 5, "<0xC3>": 6, "<0xA9>": 7
    });
    let file = |metaspace: Json| {
        write_tokenizer(serde_json::json!({
            "normalizer": null,
            "pre_tokenizer": metaspace,
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"}, {"type": "Fuse"}]},
            "model": {"type": "BPE", "byte_fallback": true, "vocab": vocab,
                      "merges": ["h i", "▁ hi"]},
            "added_tokens": [{"id": 0, "content": "<s>", "special": true, "rstrip": true}]
        }))
    };
    let meta = |scheme: &str, split: bool| {
        serde_json::json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": scheme,
                           "split": split})
    };
    let ids = |j: Json, t: &str| stated(file(j).path(), 8).unwrap().encode(t, true);
    assert_eq!(ids(meta("first", false), "hi hié"), [5, 5, 6, 7]);
    assert_eq!(ids(meta("never", false), "hi hi"), [4, 5]);
    // Only the very first piece gets a mark with `first`; every piece with `always`.
    assert_eq!(ids(meta("first", false), "hi<s> hi"), [5, 0, 4]);
    assert_eq!(ids(meta("always", true), "hi<s> hi"), [5, 0, 5]);
    let tok = stated(file(meta("first", true)).path(), 8).unwrap();
    assert_eq!(tok.decode(&[5, 6, 7]), " hié");
}

/// A match that stays with the text in front of it, or behind it (ids of the `tokenizers` library).
#[test]
fn a_split_leaves_its_match_with_a_neighbour() {
    let ids = |behavior: &str, t: &str| {
        let dir = write_tokenizer(serde_json::json!({
            "pre_tokenizer": {"type": "Split", "pattern": {"String": "-"},
                              "behavior": behavior, "invert": false},
            "model": {"type": "BPE", "byte_fallback": true,
                      "vocab": {"a": 0, "b": 1, "-": 2, "a-": 3, "-b": 4, "--": 5, "ab": 6},
                      "merges": ["- -", "a -", "- b", "a b"]}
        }));
        stated(dir.path(), 7).unwrap().encode(t, true)
    };
    assert_eq!(ids("MergedWithPrevious", "a--bab-"), [3, 2, 1, 6, 2]);
    assert_eq!(ids("MergedWithNext", "a--bab-"), [0, 2, 4, 6, 2]);
}

/// Marks cut one by one, or in runs; ASCII's signs count as well (ids of the `tokenizers` library).
#[test]
fn punctuation_is_cut_off_the_words() {
    let ids = |behavior: &str, t: &str| {
        let dir = write_tokenizer(serde_json::json!({
            "pre_tokenizer": {"type": "Punctuation", "behavior": behavior},
            "model": {"type": "BPE", "byte_fallback": true,
                      "vocab": {"a": 0, "-": 1, "+": 2, "¿": 3, "a-": 4, "-+": 5, "+a": 6, "¿a": 7,
                                "aa": 8},
                      "merges": ["a -", "- +", "+ a", "¿ a", "a a"]}
        }));
        stated(dir.path(), 9).unwrap().encode(t, true)
    };
    assert_eq!(ids("Isolated", "aa-+a¿a"), [8, 1, 2, 0, 3, 0]);
    assert_eq!(ids("Contiguous", "aa-+a¿a"), [8, 5, 0, 3, 0]);
}

/// NFKC writes wide and joined letters as plain ones, NFC leaves them.
#[test]
fn letters_in_another_form_are_written_plain() {
    let ids = |form: &str, t: &str| {
        let dir = write_tokenizer(serde_json::json!({
            "normalizer": {"type": form},
            "model": {"type": "BPE", "byte_fallback": true, "merges": ["f f"],
                      "vocab": {"f": 0, "i": 1, "A": 2, "é": 3, "ﬁ": 4, "Ａ": 5, "ff": 6}}
        }));
        stated(dir.path(), 7).unwrap().encode(t, true)
    };
    assert_eq!(ids("NFKC", "ﬁＡe\u{301}"), [0, 1, 2, 3]);
    assert_eq!(ids("NFC", "ﬁＡe\u{301}"), [4, 5, 3]);
}

/// A cut behind the step that turns text into bytes sees the letters the bytes are written as
/// (ids of the `tokenizers` library).
#[test]
fn a_cut_behind_the_bytes_sees_their_letters() {
    let ids = |class: &str, t: &str| {
        let dir = write_tokenizer(serde_json::json!({
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
                {"type": "Split", "pattern": {"Regex": class}, "behavior": "Isolated",
                 "invert": false}]},
            "model": {"type": "BPE", "vocab": {"1": 0, "2": 1, "a": 2, "12": 3, "a1": 4, "aa": 5,
                                               "Ġ": 6, "Ġ1": 7},
                      "merges": ["1 2", "a 1", "a a", "Ġ 1"]}
        }));
        stated(dir.path(), 8).unwrap().encode(t, true)
    };
    assert_eq!(ids("[0-9]", "aa12"), [5, 0, 1]);
    assert_eq!(ids(r"Ġ?\d", "aa 12"), [5, 7, 1]);
    // No white space is left to cut at.
    assert_eq!(ids(r"\s", "aa 12"), [5, 6, 3]);
}

/// What the steps cannot say is refused by name, not left out.
#[test]
fn unknown_steps_are_refused_by_name() {
    let bytes = serde_json::json!({"type": "ByteLevel", "add_prefix_space": false});
    let model = serde_json::json!({"type": "BPE", "vocab": {"a": 0}, "merges": []});
    let refusal = |normalizer: Json, pre: Json, model: &Json| {
        let dir = write_tokenizer(serde_json::json!({
            "normalizer": normalizer, "pre_tokenizer": pre, "model": model
        }));
        stated(dir.path(), 4).err().expect("a refusal")
    };
    let other = serde_json::json!({"type": "Unheard"});
    assert!(refusal(other, bytes.clone(), &model).contains("`Unheard` normalizer"));
    let split = serde_json::json!({"type": "UnicodeScripts"});
    assert!(refusal(Json::Null, split, &model).contains("`UnicodeScripts` pre-tokenizer"));
    let mut dropout = model.clone();
    dropout["dropout"] = serde_json::json!(0.1);
    assert!(refusal(Json::Null, bytes.clone(), &dropout).contains("dropout"));
    let mut unknown = model.clone();
    unknown["unk_token"] = serde_json::json!("?");
    assert!(refusal(Json::Null, bytes, &unknown).contains("unknown token `?`"));
    let words = serde_json::json!({"type": "WordPiece", "vocab": {"a": 0}});
    assert!(refusal(Json::Null, Json::Null, &words).contains("unknown token `[UNK]`"));
    let other = serde_json::json!({"type": "Unheard", "vocab": {"a": 0}});
    assert!(refusal(Json::Null, Json::Null, &other).contains("`Unheard` model"));
    let named = serde_json::json!({"type": "Split", "pattern": {"Regex": "[[:punct:]]"}});
    assert!(refusal(Json::Null, named, &model).contains("a named class"));
}

/// The ids and the text again, as the `tokenizers` library gives them, for each text.
fn says(tok: Json, vocab: u64, cases: &[(&str, &[u32], &str)]) {
    let tok = stated(write_tokenizer(tok).path(), vocab).unwrap();
    for (text, ids, back) in cases {
        assert_eq!(tok.encode_with(text, false, true), *ids, "{text:?}");
        assert_eq!(tok.decode_with(ids, true), *back, "{text:?}");
        let mut stream = tok.decode_stream().render_special(true).begins();
        let mut out: String = ids.iter().map(|&id| stream.push(id)).collect();
        out += &stream.finish();
        assert_eq!(out, *back, "{text:?} token by token");
    }
}

/// The longest piece from a word's start on, then from there; a word that cannot be made whole, or
/// is too long, is unknown. Or every word is one token.
#[test]
fn words_are_made_of_their_longest_pieces() {
    let vocab = serde_json::json!({"[UNK]": 0, "un": 1, "##able": 2, "##a": 3, "able": 4, "una": 5,
        "##b": 6, "unable": 7});
    let file = |model: Json| {
        serde_json::json!({
            "pre_tokenizer": {"type": "Whitespace"},
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
            "model": model
        })
    };
    let mut model = serde_json::json!({"type": "WordPiece", "unk_token": "[UNK]",
        "continuing_subword_prefix": "##", "max_input_chars_per_word": 6, "vocab": vocab});
    let cases: &[(&str, &[u32], &str)] = &[
        ("able unable", &[4, 7], "able unable"),
        ("unab una", &[5, 6, 5], "unab una"),
        // `una` is longer than `un`, and nothing goes on with `x`: no way back.
        ("unax able", &[0, 4], "[UNK] able"),
        ("unababa", &[0], "[UNK]"),
    ];
    says(file(model.clone()), 8, cases);
    // Older files do not say the type.
    model.as_object_mut().unwrap().remove("type");
    says(file(model), 8, cases);
    let level = serde_json::json!({"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab});
    let cases: &[(&str, &[u32], &str)] = &[("unable unab able", &[7, 0, 4], "unable [UNK] able")];
    says(file(level), 8, cases);
}

/// The largest sum of scores, not the longest tokens; unknown characters side by side are one.
#[test]
fn scores_choose_the_tokens() {
    let file = |bytes: bool| {
        serde_json::json!({
            "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]},
            "model": {"type": "Unigram", "unk_id": 0, "byte_fallback": bytes, "vocab": [
                ["<unk>", 0.0], ["a", -1.0], ["b", -1.5], ["ab", -2.6], ["abc", -2.0], ["c", -3.0],
                ["<0xC3>", -9.0], ["<0xA9>", -9.0]]}
        })
    };
    says(
        file(false),
        8,
        &[
            ("abcab", &[4, 1, 2], "abcab"),
            ("xyab", &[0, 1, 2], "<unk>ab"),
        ],
    );
    says(
        file(true),
        8,
        &[("abé", &[1, 2, 6, 7], "abé"), ("x", &[0], "<unk>")],
    );
}

/// sentencepiece does not take a byte token's spelling in a text for that token.
#[test]
fn a_byte_tokens_spelling_is_a_text() {
    let file = |apart: bool| {
        serde_json::json!({
            "decoder": {"type": "Fuse"},
            "model": {"type": "Unigram", "unk_id": 0, "byte_fallback": true, "bytes_apart": apart,
                      "vocab": [["<unk>", 0.0], ["<", -1.0], ["0x", -1.0], ["41>", -1.0], ["<0x41>", -2.0]]}
        })
    };
    says(file(false), 5, &[("<0x41>", &[4], "<0x41>")]);
    says(file(true), 5, &[("<0x41>", &[1, 2, 3], "<0x41>")]);
}

/// A mark at the end of a word is a space in the text, but not behind the last one.
#[test]
fn words_may_end_with_a_mark() {
    says(
        serde_json::json!({
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "decoder": {"type": "BPEDecoder", "suffix": "</w>"},
            "model": {"type": "BPE", "unk_token": "[u]", "end_of_word_suffix": "</w>",
                      "fuse_unk": true, "merges": ["a b</w>", "b a"],
                      "vocab": {"[u]": 0, "a": 1, "b</w>": 2, "b": 3, "ab</w>": 4, "ba": 5}}
        }),
        6,
        &[
            ("ab bab", &[4, 3, 4], "ab bab"),
            ("xxab x", &[0, 4, 0], "[u]ab [u]"),
            ("b", &[2], "b"),
        ],
    );
}

/// What becomes of an expression's matches, and of the text between them.
#[test]
fn matches_go_where_their_step_says() {
    // Metaspace puts a `_` in front of every piece, so the text read back shows where it was cut.
    let pieces = |behavior: &str, invert: bool| {
        let dir = write_tokenizer(serde_json::json!({
            "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"String": "-"}, "behavior": behavior, "invert": invert},
                {"type": "Metaspace", "replacement": "_", "prepend_scheme": "always",
                 "split": false}]},
            "decoder": {"type": "Fuse"},
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "-": 2, "_": 3}, "merges": []}
        }));
        let tok = stated(dir.path(), 4).unwrap();
        tok.decode(&tok.encode("a--bab-", true))
    };
    for (behavior, plain, inverted) in [
        ("Isolated", "_a_-_-_bab_-", "_a_-_-_bab_-"),
        ("Removed", "_a_bab", "_-_-_-"),
        ("Contiguous", "_a_--_bab_-", "_a_--_bab_-"),
        ("MergedWithPrevious", "_a-_-_bab-", "_a_-_-bab_-"),
        ("MergedWithNext", "_a_-_-bab_-", "_a-_-_bab-"),
    ] {
        assert_eq!(pieces(behavior, false), plain, "{behavior}");
        assert_eq!(pieces(behavior, true), inverted, "{behavior} inverted");
    }
}

/// Added tokens: from the left and the longest there, whole words, white space beside them, and
/// one that is looked for in the changed text.
#[test]
fn added_tokens_are_found_as_they_say() {
    says(
        serde_json::json!({
            "normalizer": {"type": "NFD"},
            "decoder": {"type": "Fuse"},
            "model": {"type": "BPE", "merges": [], "vocab": {
                "a": 0, "b": 1, "c": 2, "d": 3, " ": 4, "é": 5, "_": 6, "X": 7}},
            "added_tokens": [
                {"id": 10, "content": "ab", "normalized": false},
                {"id": 11, "content": "bcd", "normalized": false},
                {"id": 12, "content": "abab", "normalized": false},
                {"id": 13, "content": "dd", "normalized": false, "single_word": true},
                {"id": 14, "content": "<l>", "normalized": false, "lstrip": true},
                {"id": 15, "content": "<r>", "normalized": false, "rstrip": true, "special": true},
                {"id": 16, "content": "É", "normalized": true}]
        }),
        17,
        &[
            ("abcd", &[10, 2, 3], "abcd"),
            ("ababab", &[12, 10], "ababab"),
            ("dd add dd", &[13, 4, 0, 3, 3, 4, 13], "dd add dd"),
            ("a  <l> a", &[0, 14, 4, 0], "a<l> a"),
            ("a <r>  a", &[0, 4, 15, 0], "a <r>a"),
            ("aE\u{301}b", &[0, 16, 1], "aE\u{301}b"),
            ("É", &[16], "E\u{301}"),
        ],
    );
}

/// Marks put in front of every word: each is a space again, but the text's first.
#[test]
fn marks_in_front_of_every_word() {
    let marks = serde_json::json!({"type": "Metaspace", "replacement": "▁",
                                   "prepend_scheme": "always", "split": true});
    says(
        serde_json::json!({
            "pre_tokenizer": {"type": "Sequence",
                              "pretokenizers": [{"type": "WhitespaceSplit"}, marks]},
            "decoder": marks,
            "model": {"type": "BPE", "vocab": {"▁": 0, "a": 1, "▁a": 2}, "merges": ["▁ a"]}
        }),
        3,
        &[("a aa", &[2, 2, 1], "a aa"), ("  a", &[2], "a")],
    );
}

/// Words get spaces between them, but for the text's first and some before punctuation.
#[test]
fn a_prefix_marks_the_rest_of_a_word() {
    says(
        serde_json::json!({
            "pre_tokenizer": {"type": "Whitespace"},
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
            "model": {"type": "BPE", "continuing_subword_prefix": "##", "merges": [["a", "##b"]],
                      "vocab": {"a": 0, "##b": 1, "ab": 2, ".": 3, "b": 4, "##a": 5}}
        }),
        6,
        &[
            ("ab  b .aba", &[2, 4, 3, 2, 5], "ab b. aba"),
            (". ba", &[3, 4, 5], ". ba"),
        ],
    );
}

/// Bytes that make a mark together are replaced in the finished text.
#[test]
fn a_mark_from_bytes_is_a_space_too() {
    let to = serde_json::json!({"type": "Replace", "pattern": {"String": "▁"}, "content": " "});
    says(
        serde_json::json!({
            "decoder": {"type": "Sequence",
                        "decoders": [to, {"type": "ByteFallback"}, {"type": "Fuse"}, to]},
            "model": {"type": "BPE", "byte_fallback": true, "merges": [],
                      "vocab": {"a": 0, "<0xE2>": 1, "<0x96>": 2, "<0x81>": 3}}
        }),
        4,
        &[("a▁a", &[0, 1, 2, 3, 0], "a a")],
    );
}

/// A token with a zero byte, which GGUF strings cannot hold.
#[test]
fn a_token_may_be_a_zero_byte() {
    says(
        serde_json::json!({
            "decoder": {"type": "Fuse"},
            "model": {"type": "BPE", "vocab": {"a": 0, "\0": 1, "a\0": 2}, "merges": [["a", "\0"]]}
        }),
        3,
        &[("a\0\0", &[2, 1], "a\0\0")],
    );
}

/// A checkpoint without a tokenizer.json takes the importer's, and one that reads or writes
/// anything otherwise than the original did is refused.
#[test]
fn the_importers_texts_are_checked() {
    let model = serde_json::json!({
        "decoder": {"type": "Fuse"}, "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}
    });
    let made = write_tokenizer(model);
    let empty = tempfile::tempdir().unwrap();
    let load = |checks: Json| {
        std::fs::write(made.path().join("tokens.json"), checks.to_string()).unwrap();
        stated_or_made(empty.path(), Some(made.path()), 2)
    };
    let missing = stated_or_made(empty.path(), Some(made.path()), 2).err();
    assert!(missing.unwrap().contains("no tokens.json"));
    let one = |ids: &[u32], back: &str| {
        serde_json::json!({"checks": [{"text": "ab", "ids": ids, "back": back}],
                           "first": [1], "last": [0, 0]})
    };
    let tok = load(one(&[0, 1], "ab")).unwrap();
    // What the importer saw around a text.
    assert_eq!(tok.encode("a", true), [1, 0, 0, 0]);
    assert_eq!(tok.encode_chat("a"), [0]);
    let reads = load(one(&[1, 1], "ab")).err().unwrap();
    assert!(reads.contains("token 0 is Some(0), not Some(1)"), "{reads}");
    assert!(load(one(&[0, 1], "a b")).err().unwrap().contains("writes"));
}

/// The ids around a text, from each kind of step that says them.
#[test]
fn post_processors_put_ids_around_a_text() {
    let around = |p: Json| {
        let dir = write_tokenizer(serde_json::json!({
            "post_processor": p,
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2}, "merges": []}
        }));
        stated(dir.path(), 3).map(|t| t.encode("a", true))
    };
    let token = |t: &str| serde_json::json!({"SpecialToken": {"id": t, "type_id": 0}});
    let text = serde_json::json!({"Sequence": {"id": "A", "type_id": 0}});
    let template = |single: &[&Json]| {
        serde_json::json!({"type": "TemplateProcessing", "single": single, "pair": [],
            "special_tokens": {"b": {"ids": [1]}, "c": {"ids": [2, 1]}}})
    };
    let (b, c) = (token("b"), token("c"));
    assert_eq!(
        around(template(&[&b, &c, &text, &b])).unwrap(),
        [1, 2, 1, 0, 1]
    );
    assert!(
        around(template(&[&b]))
            .unwrap_err()
            .contains("the text 0 times")
    );
    let roberta =
        serde_json::json!({"type": "RobertaProcessing", "cls": ["b", 1], "sep": ["c", 2]});
    let both =
        serde_json::json!({"type": "Sequence", "processors": [{"type": "ByteLevel"}, roberta]});
    assert_eq!(around(both).unwrap(), [1, 0, 2]);
}

/// A decoder's expressions: in every token, and one that says it is for the text's start.
#[test]
fn expressions_replace_in_what_is_written() {
    let decoder = |last: &str| {
        serde_json::json!({
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "ByteFallback"},
                {"type": "Replace", "pattern": {"Regex": "▁"}, "content": " "},
                {"type": "Fuse"},
                {"type": "Replace", "pattern": {"Regex": last}, "content": ""}]},
            "model": {"type": "BPE", "merges": [], "vocab": {"▁": 0, "a": 1, "\n": 2}}
        })
    };
    let cases: &[(&str, &[u32], &str)] = &[
        // Only at the text's start, not at a line's.
        ("▁▁a\n▁a", &[0, 0, 1, 2, 0, 1], " a\n a"),
        ("a▁", &[1, 0], "a "),
    ];
    says(decoder(r"(?<!\n)^ "), 3, cases);
    says(decoder(r"\A "), 3, cases);
    // At every line's start, or more than one character: not said yet.
    for other in ["^ ", r"(?<!\n)^ +"] {
        let e = stated(write_tokenizer(decoder(other)).path(), 3)
            .err()
            .unwrap();
        assert!(e.contains("behind `Fuse`"), "{e}");
    }
}

/// An added token behind the model's last row is found, for the prompt to be refused by name; one
/// of the vocabulary itself is an error of the files.
#[test]
fn tokens_without_a_row_are_named() {
    let file = |vocab: Json| {
        serde_json::json!({
            "decoder": {"type": "Fuse"},
            "added_tokens": [{"id": 2, "content": "<picture>", "special": true, "normalized": false}],
            "model": {"type": "BPE", "merges": [], "vocab": vocab}
        })
    };
    let made = write_tokenizer(file(serde_json::json!({"a": 0, "b": 1})));
    let checks = serde_json::json!({"checks": [
        {"text": "a<picture>", "ids": [0, 2], "back": "a<picture>"}]});
    std::fs::write(made.path().join("tokens.json"), checks.to_string()).unwrap();
    let tok = stated_or_made(made.path(), Some(made.path()), 2).unwrap();
    assert_eq!(tok.vocab_size(), 2);
    let ids = tok.encode("ab<picture>", true);
    assert_eq!(ids, [0, 1, 2]);
    assert_eq!(tok.beyond(&ids), Some("<picture>"));
    assert_eq!(tok.beyond(&[0, 1]), None);
    let wrong = write_tokenizer(file(serde_json::json!({"a": 0, "b": 1, "c": 3})));
    let e = stated(wrong.path(), 2).err().unwrap();
    assert!(e.contains("id 3, beyond"), "{e}");
}

/// A text the file lists as two added tokens is the one the vocabulary itself has for it.
#[test]
fn a_text_listed_twice_is_the_vocabularys_token() {
    let one = |id: u32| serde_json::json!({"id": id, "content": "<picture>", "special": true, "normalized": false});
    let made = write_tokenizer(serde_json::json!({
        "decoder": {"type": "Fuse"},
        "added_tokens": [one(1), one(2)],
        "model": {"type": "BPE", "merges": [], "vocab": {"a": 0, "<picture>": 1}}
    }));
    let config = serde_json::json!({"added_tokens_decoder": {"1": one(1), "2": one(2)}});
    std::fs::write(
        made.path().join("tokenizer_config.json"),
        config.to_string(),
    )
    .unwrap();
    let tok = stated(made.path(), 3).unwrap();
    assert_eq!(tok.encode("a<picture>", true), [0, 1]);
}
