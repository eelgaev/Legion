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
