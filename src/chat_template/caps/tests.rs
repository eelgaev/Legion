use super::*;

fn fixture(name: &str, bos: &str, eos: &str) -> ChatTemplate {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/chat_template/templates")
        .join(format!("{name}.jinja"));
    ChatTemplate::new(&std::fs::read_to_string(path).unwrap(), bos, eos).unwrap()
}

/// Every fixture's capabilities are llama.cpp's for the same template.
#[test]
fn every_fixture_matches_llama_cpp() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/chat_template");
    let want: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("llama_cpp_caps.json")).unwrap())
            .unwrap();
    let mut wrong = Vec::new();
    for (name, want) in want.as_object().unwrap() {
        let src = std::fs::read_to_string(dir.join(format!("templates/{name}.jinja"))).unwrap();
        // llama.cpp probes with empty BOS and EOS.
        let got = serde_json::to_value(probe(&ChatTemplate::new(&src, "", "").unwrap())).unwrap();
        for (key, w) in want.as_object().unwrap() {
            if &got[key] != w {
                wrong.push(format!("{name}.{key}: {} (llama.cpp {w})", got[key]));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

fn inline(src: &str) -> Caps {
    probe(&ChatTemplate::new(src, "", "").unwrap())
}

/// The keys of llama.cpp's `chat_template_caps`, nothing more.
#[test]
fn serialises_llama_cpps_keys() {
    let v = serde_json::to_value(probe(&fixture("qwen4", "", "<|im_end|>"))).unwrap();
    let keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        [
            "reasoning_effort_levels",
            "reasoning_effort_rejected",
            "supports_object_arguments",
            "supports_parallel_tool_calls",
            "supports_preserve_reasoning",
            "supports_reasoning_effort",
            "supports_string_content",
            "supports_system_role",
            "supports_tool_calls",
            "supports_tools",
            "supports_typed_content",
        ]
    );
}

/// Qwen4-35B-A3B's template takes `reasoning_effort` in ('xhigh', 'high', 'low', 'off') and
/// raises on anything else: llama.cpp's levels and rejected list for it.
#[test]
fn qwen4_levels_and_rejected_match_llama_cpp() {
    let caps = probe(&fixture("qwen4", "", "<|im_end|>"));
    assert!(caps.supports_reasoning_effort);
    assert_eq!(caps.reasoning_effort_levels, ["low", "high", "xhigh"]);
    assert_eq!(caps.reasoning_effort_rejected, ["minimal", "medium", "max"]);
    let e = &caps.effort;
    assert_eq!(e.default.as_deref(), Some("high"));
    assert_eq!(e.none_value.as_deref(), Some("off"));
    assert!(e.turns_off && e.reads_effort && e.reads_enable_thinking && !e.reads_strength);
    assert_eq!(e.outcome("none"), Some(&Outcome::Rejected));
    assert_eq!(e.outcome("max"), Some(&Outcome::Rejected));
    assert_eq!(e.outcome("xhigh"), Some(&Outcome::Level));
    assert!(caps.supports_system_role && caps.supports_tools && caps.supports_tool_calls);
    assert!(caps.supports_parallel_tool_calls && caps.supports_object_arguments);
    assert!(caps.supports_preserve_reasoning && caps.supports_string_content);
}

#[test]
fn muse15_has_four_levels_and_no_off() {
    let caps = probe(&fixture("muse15", "<|begin_of_text|>", "<|eot|>"));
    assert_eq!(
        caps.reasoning_effort_levels,
        ["low", "medium", "high", "xhigh"]
    );
    assert_eq!(caps.reasoning_effort_rejected, ["minimal", "max"]);
    assert_eq!(caps.effort.default.as_deref(), Some("xhigh"));
    // No `off`: no reasoning is its lowest level.
    assert_eq!(caps.effort.none_value.as_deref(), Some("low"));
    assert!(!caps.effort.turns_off);
}

/// GLM-5.3 renders anything but low and high as its Max: those are not honoured, and nothing
/// is rejected.
#[test]
fn glm_ignores_what_it_does_not_know() {
    let caps = probe(&fixture("glm53", "", "<|endoftext|>"));
    assert_eq!(caps.reasoning_effort_levels, ["low", "high"]);
    assert!(caps.reasoning_effort_rejected.is_empty());
    for c in ["none", "minimal", "medium", "xhigh", "max"] {
        assert_eq!(caps.effort.outcome(c), Some(&Outcome::Ignored), "{c}");
    }
    assert_eq!(caps.effort.default, None);
}

/// Inkling-2 maps xhigh and max to the same level: the higher name is kept.
#[test]
fn aliases_keep_the_higher_name() {
    let caps = probe(&fixture("inkling2", "", "<|content_model_end_sampling|>"));
    assert_eq!(
        caps.reasoning_effort_levels,
        ["none", "minimal", "low", "medium", "high", "max"]
    );
    assert_eq!(
        caps.effort.outcome("xhigh"),
        Some(&Outcome::Alias("max".into()))
    );
    assert_eq!(caps.effort.default.as_deref(), Some("high"));
    assert_eq!(caps.effort.none_value.as_deref(), Some("none"));
}

#[test]
fn enable_thinking_only_is_no_effort() {
    let gemma = probe(&fixture("gemma4", "<bos>", "<eos>"));
    assert!(!gemma.supports_reasoning_effort);
    assert!(gemma.reasoning_effort_levels.is_empty() && gemma.reasoning_effort_rejected.is_empty());
    assert!(gemma.effort.reads_enable_thinking && gemma.effort.turns_off);
    assert_eq!(gemma.effort.thinking_by_default, Some(false));
    let qwen3 = probe(&fixture("qwen3", "", "<|im_end|>"));
    assert!(!qwen3.supports_reasoning_effort);
    assert_eq!(qwen3.effort.thinking_by_default, Some(true));
    assert!(qwen3.supports_system_role && qwen3.supports_tools && qwen3.supports_tool_calls);
    assert!(!qwen3.supports_preserve_reasoning && !qwen3.supports_typed_content);
}

/// Small templates, each with llama.cpp's own answer for it (same commit as the fixtures').
#[test]
fn small_templates_match_llama_cpp() {
    let cases = [
        // Reads `reasoning_effort` and raises on every value: no levels, so nothing rejected.
        (
            "{% if reasoning_effort is defined %}{{ raise_exception('no') }}{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}",
            r#"{"supports_object_arguments":false,"supports_parallel_tool_calls":false,"supports_preserve_reasoning":false,"supports_reasoning_effort":true,"supports_string_content":true,"supports_system_role":true,"supports_tool_calls":false,"supports_tools":false,"supports_typed_content":false,"reasoning_effort_levels":[],"reasoning_effort_rejected":[]}"#,
        ),
        // Two levels; `none` raises too but is never listed.
        (
            "{% if reasoning_effort not in ['low', 'high'] %}{{ raise_exception('no') }}{% endif %}{{ reasoning_effort }}",
            r#"{"supports_object_arguments":false,"supports_parallel_tool_calls":false,"supports_preserve_reasoning":false,"supports_reasoning_effort":true,"supports_string_content":false,"supports_system_role":false,"supports_tool_calls":false,"supports_tools":false,"supports_typed_content":false,"reasoning_effort_levels":["low","high"],"reasoning_effort_rejected":["minimal","medium","xhigh","max"]}"#,
        ),
        // No system role.
        (
            "{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('no system') }}{% endif %}{{ m.content }}{% endfor %}",
            r#"{"supports_object_arguments":false,"supports_parallel_tool_calls":false,"supports_preserve_reasoning":false,"supports_reasoning_effort":false,"supports_string_content":true,"supports_system_role":false,"supports_tool_calls":false,"supports_tools":false,"supports_typed_content":false,"reasoning_effort_levels":[],"reasoning_effort_rejected":[]}"#,
        ),
        // Typed content parts.
        (
            "{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}{% endfor %}",
            r#"{"supports_object_arguments":false,"supports_parallel_tool_calls":false,"supports_preserve_reasoning":false,"supports_reasoning_effort":false,"supports_string_content":true,"supports_system_role":true,"supports_tool_calls":false,"supports_tools":false,"supports_typed_content":true,"reasoning_effort_levels":[],"reasoning_effort_rejected":[]}"#,
        ),
    ];
    for (src, want) in cases {
        let want: serde_json::Value = serde_json::from_str(want).unwrap();
        assert_eq!(serde_json::to_value(inline(src)).unwrap(), want, "{src}");
    }
    // A content list printed as it is is not typed content.
    assert!(!inline("{% for m in messages %}{{ m.content }}{% endfor %}").supports_typed_content);
}

/// A template that only tests for one level still reads the variable, and the default is the
/// level a request without one renders like (none when thinking is off by default).
#[test]
fn one_level_and_the_default_without_an_effort() {
    let caps = inline("{% if reasoning_effort == 'medium' %}medium{% else %}high{% endif %}");
    assert!(caps.supports_reasoning_effort);
    assert_eq!(caps.reasoning_effort_levels, ["medium"]);
    assert_eq!(caps.effort.default, None);
    let caps = inline(
        "{% if enable_thinking is defined and enable_thinking %}<think>{{ reasoning_effort | default('high') }}{% endif %}",
    );
    assert!(caps.supports_reasoning_effort);
    assert_eq!(
        caps.effort.default, None,
        "thinking is off without enable_thinking"
    );
}

/// Which templates show a system message right after a tool's result (#1505): Gemma 3's raises
/// on it, and Qwen3.6's leaves it out.
#[test]
fn a_system_message_after_a_result() {
    for (name, takes) in [
        ("deepseek41", true),
        ("gemma3", false),
        ("gemma4", true),
        ("glm53", true),
        ("inkling2", true),
        ("muse15", true),
        ("nemotron35", true),
        ("qwen3", true),
        ("qwen36", false),
        ("qwen4", true),
    ] {
        let caps = probe(&fixture(name, "", ""));
        assert_eq!(caps.system_after_result, takes, "{name}");
    }
}

/// Muse Glimmer 1.5's template writes today's date unless the request gives one; Qwen4's has none.
#[test]
fn a_date_in_the_request_replaces_todays() {
    let muse = fixture("muse15", "<|begin_of_text|>", "<|eot|>");
    assert!(muse.reads_date());
    assert!(!fixture("qwen4", "", "<|im_end|>").reads_date());
    let render = |date: Option<&str>| {
        let kwargs = date.map(|d| ("current_date".to_string(), d.into()));
        let user = [crate::engine::Message {
            role: Some(crate::engine::Role::User),
            content: "hi".into(),
            ..Default::default()
        }];
        (muse.render(None, &user, &[], true, &kwargs.into_iter().collect())).unwrap()
    };
    assert!(render(None).contains("Current date: 2"));
    let (a, b) = (render(Some("2026-01-01")), render(Some("2026-01-02")));
    assert!(a.contains("Current date: 2026-01-01."));
    assert_eq!(a.replace("2026-01-01", "2026-01-02"), b);
}
