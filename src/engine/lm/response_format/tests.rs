use super::*;
use crate::chat_template::ChatTemplate;
use crate::engine::lm::LmEngine;
use crate::engine::{GenerateRequest, ModelInfo, Prompt, SamplingParams};
use crate::gguf::GgufFile;
use std::sync::{Arc, Mutex};

#[test]
fn deterministic_wave_key_is_opt_in_and_survives_queueing() {
    let mut e = engine(Some("qwen35"));
    let req = request();
    assert!(e.prepare(req.clone()).unwrap().wave_key.is_none());
    e.deterministic_waves = true;
    let prepared = e.prepare(req.clone()).unwrap();
    let expected = prepared.wave_key.clone();
    assert!(expected.is_some());
    let mut other = req;
    other.sampling.seed = Some(42);
    assert_ne!(expected, e.prepare(other).unwrap().wave_key);
    let (tx, rx) = std::sync::mpsc::channel();
    e.submit = Some(tx);
    let _stream = e.submit_prepared(prepared).ok().unwrap();
    assert_eq!(rx.recv().unwrap().wave_key, expected);
}

#[test]
fn json_overrides_thinking_and_template_kwargs() {
    let engine = engine(None);
    let mut req = request();
    let (rendered, reasoning) = engine.render(&req).unwrap();
    assert_eq!((&*rendered.text, reasoning), ("<think></think>", None));
    req.response_format = None;
    assert_eq!(engine.render(&req).unwrap().0.text, "<think>");
}

/// A Qwen model's reply right after the think block its template closed (thinking off, or a
/// JSON reply) starts with its content's leading whitespace trimmed; with thinking on, a raw
/// completion or another architecture, the content is as the model writes it.
#[test]
fn thinking_off_trims_the_qwen_reply_content() {
    let think = think_vocab();
    let qwen = engine_over(Some("qwen35"), think.clone());
    let mut req = request();
    // JSON: thinking off.
    assert!(qwen.prompt(&req).unwrap().1.trim_content);
    req.response_format = None;
    req.template_kwargs = Default::default();
    req.thinking = Some(false);
    let (_, start, ..) = qwen.prompt(&req).unwrap();
    assert!(start.trim_content);
    assert_eq!(start.reasoning, Some(false));
    req.thinking = Some(true);
    let (_, start, ..) = qwen.prompt(&req).unwrap();
    assert!(!start.trim_content);
    assert_eq!(start.reasoning, Some(true));
    req.thinking = Some(false);
    req.prompt = Prompt::Text("<think></think>".into());
    assert!(!qwen.prompt(&req).unwrap().1.trim_content);
    req.prompt = request().prompt;
    for arch in [None, Some("nemotron_h")] {
        assert!(
            !engine_over(arch, think.clone())
                .prompt(&req)
                .unwrap()
                .1
                .trim_content,
            "{arch:?}"
        );
    }
}

/// A JSON-mode chat with thinking asked for both ways.
fn request() -> GenerateRequest {
    GenerateRequest {
        model: String::new(),
        prompt: Prompt::Chat {
            system: None,
            messages: vec![],
            tools: vec![],
        },
        sampling: SamplingParams::default(),
        max_tokens: 32,
        stop: vec![],
        ignore_eos: false,
        min_tokens: 0,
        thinking: Some(true),
        response_format: Some(ResponseFormat::JsonObject),
        template_kwargs: serde_json::from_value(serde_json::json!({"enable_thinking":true}))
            .unwrap(),
        cancel: Default::default(),
        scheduling: Default::default(),
    }
}

/// An engine over the Qwen3.5 test vocabulary whose template opens or closes a think block,
/// with the chat format of architecture `arch`.
fn engine(arch: Option<&str>) -> LmEngine {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/ggml-vocab-qwen35.gguf");
    engine_over(
        arch,
        Arc::new(Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap()),
    )
}

/// The test vocabulary with `<think>` and `</think>` in its last two (padding) slots. The
/// fixture is a Qwen2 vocabulary without them, so a chat format over it has no reasoning at
/// all (and nothing to trim after).
pub(in crate::engine::lm) fn think_vocab() -> Arc<Tokenizer> {
    use crate::gguf::{GgufWriter, Value as GgufValue};
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/ggml-vocab-qwen35.gguf");
    let mut writer = GgufWriter::new();
    for (key, mut value) in GgufFile::open(path).unwrap().metadata() {
        if key == "tokenizer.ggml.tokens"
            && let GgufValue::Array(tokens) = &mut value
        {
            let n = tokens.len();
            tokens[n - 2] = GgufValue::String("<think>".into());
            tokens[n - 1] = GgufValue::String("</think>".into());
        }
        writer.set(&key, &value).unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("vocab.gguf");
    writer.write(&out).unwrap();
    Arc::new(Tokenizer::from_gguf(&GgufFile::open(out).unwrap()).unwrap())
}

/// [`engine`] over `tokenizer`.
pub(in crate::engine::lm) fn engine_over(
    arch: Option<&str>,
    tokenizer: Arc<Tokenizer>,
) -> LmEngine {
    LmEngine {
        deterministic_waves: false,
        vision: None,
        info: ModelInfo::default(),
        control_vector: None,
        conv_tier: None,
        chat_format: super::super::chat_format::ChatFormat::detect(&tokenizer).for_arch(arch),
        effort_switch: super::super::think_budget::Switch::None,
        saves_messages: false,
        recent: None,
        undeclared_tool_calls: false,
        tool_grammar: false,
        tokenizer,
        template: Some(
            ChatTemplate::new(
                "{% if enable_thinking %}<think>{% else %}<think></think>{% endif %}",
                "",
                "",
            )
            .unwrap(),
        ),
        grammars: Mutex::new(GrammarCache::default()),
        ctx_size: 128,
        kv_blocks: 2,
        spec_k: 0,
        max_waiting: 1,
        queued: Default::default(),
        live: Default::default(),
        warming: Default::default(),
        verify_warming: Default::default(),
        verify_warmup: None,
        stats: Default::default(),
        refits_cache: false,
        refit_go: Default::default(),
        board: std::sync::Arc::new(crate::engine::slot_board::SlotBoard::new(1)),
        submit: None,
        arrived: Default::default(),
        coming: Default::default(),
        worker: None,
        died: Default::default(),
        faults: Default::default(),
        pair: None,
        load_report: Default::default(),
        pipeline_groups: 0,
        split_probe: None,
        _tier_plan: None,
    }
}

fn vocab() -> &'static Tokenizer {
    static T: std::sync::OnceLock<Tokenizer> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/ggml-vocab-qwen35.gguf");
        Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap()
    })
}

fn compiler() -> &'static crate::grammar::GrammarCompiler {
    static C: std::sync::OnceLock<crate::grammar::GrammarCompiler> = std::sync::OnceLock::new();
    C.get_or_init(|| crate::grammar::GrammarCompiler::new(vocab()))
}

/// The ids `mask` leaves finite in a row of `n` zero logits.
fn kept(c: &mut Constraint, n: usize) -> Vec<u32> {
    let mut logits = vec![0.0f32; n];
    c.mask(&mut logits);
    (0..n as u32)
        .filter(|&i| logits[i as usize].is_finite())
        .collect()
}

fn allowed(m: &crate::grammar::Matcher) -> Vec<u32> {
    let mut words = vec![0u32; m.mask_words()];
    m.fill_mask(&mut words);
    (0..(words.len() * 32) as u32)
        .filter(|&i| words[i as usize / 32] >> (i % 32) & 1 == 1)
        .collect()
}

#[test]
fn apply_mask_keeps_only_allowed_ids() {
    let mask = [0b101u32, 0, 1 << 31];
    let mut logits: Vec<f32> = (0..100).map(|i| i as f32).collect();
    assert!(apply_mask(&mask, &mut logits));
    for (i, l) in logits.iter().enumerate() {
        // Ids past the mask (96..100) are not allowed either.
        let keep = matches!(i, 0 | 2 | 95);
        assert_eq!(l.is_finite(), keep, "id {i}");
        if keep {
            assert_eq!(*l, i as f32);
        }
    }
    // Allowed ids already at minus infinity (min_tokens masking): nothing left.
    let mut logits = vec![0.0f32; 64];
    logits[0] = f32::NEG_INFINITY;
    logits[2] = f32::NEG_INFINITY;
    assert!(!apply_mask(&[0b101], &mut logits));
    assert!(logits.iter().all(|l| *l == f32::NEG_INFINITY));
    assert!(!apply_mask(&[], &mut [1.0, 2.0]));
}

/// The mask threads give the masks the engine thread would find itself, token after token.
#[test]
fn mask_threads_match_inline_masks() {
    let g = compiler()
        .compile_json_schema(&serde_json::json!({
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"enum": ["x", "y"]}},
            "required": ["a", "b"]
        }))
        .unwrap();
    let n = vocab().vocab_size() + 7;
    let ids = vocab().encode(r#"{"a": 12, "b": "y"}"#, false);
    let inline = MaskPool::new(0);
    for threads in [1, 2, 4] {
        let pool = MaskPool::new(threads);
        let (mut a, mut b) = (
            Constraint::format(&g, &pool),
            Constraint::format(&g, &inline),
        );
        let mut m = g.matcher();
        for &id in &ids {
            assert!(a.active() && a.trigger().is_none());
            let want = allowed(&m);
            assert_eq!(kept(&mut a, n), want);
            assert_eq!(kept(&mut b, n), want);
            m.accept_token(id).unwrap();
            assert_eq!(a.accept(id, false), Ok(false));
            assert_eq!(b.accept(id, false), Ok(false));
        }
        let eos = vocab().eos_id().unwrap();
        assert!(kept(&mut a, n).contains(&eos));
        assert_eq!(a.accept(eos, false), Ok(true));
        // A token off the grammar is an error.
        let mut c = Constraint::format(&g, &pool);
        assert!(c.accept(vocab().encode("]", false)[0], false).is_err());
    }
}

/// Many sequences' masks at once over a few threads.
#[test]
fn mask_threads_serve_many_sequences() {
    let g = compiler()
        .compile_json_schema(&serde_json::json!({"type": "array", "items": {"type": "boolean"}}))
        .unwrap();
    let pool = MaskPool::new(2);
    let n = vocab().vocab_size();
    let ids = vocab().encode("[true, false, true]", false);
    let mut seqs: Vec<Constraint> = (0..32).map(|_| Constraint::format(&g, &pool)).collect();
    let mut m = g.matcher();
    for &id in &ids {
        let want = allowed(&m);
        for c in &mut seqs {
            assert_eq!(kept(c, n), want);
            c.accept(id, false).unwrap();
        }
        m.accept_token(id).unwrap();
    }
}

#[test]
fn strict_tools_constrain_only_inside_a_call() {
    let open = vocab().token_id("<|endoftext|>").unwrap();
    let end = vocab().token_id("<|im_start|>").unwrap();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"unit": {"enum": ["c", "f"]}},
        "required": ["unit"]
    });
    let g = compiler()
        .compile_tool_calls(
            &[crate::grammar::ToolSpec {
                name: "w",
                strict: Some(&schema),
            }],
            end,
            false,
        )
        .unwrap();
    let n = vocab().vocab_size();
    for threads in [0, 2] {
        let pool = MaskPool::new(threads);
        let mut c = Constraint::tools(&g, open, false, &pool);
        let free = vocab().encode("Let me check.", false);
        for _ in 0..2 {
            // Free text, and the open token inside reasoning, leave it unconstrained.
            for &id in free.iter().chain([&open]) {
                assert!(!c.active());
                assert_eq!(c.trigger(), Some(open));
                assert_eq!(c.accept(id, true), Ok(false));
            }
            for &id in &free {
                assert_eq!(c.accept(id, false), Ok(false));
            }
            assert_eq!(c.accept(open, false), Ok(false));
            assert!(c.active());
            assert_eq!(c.trigger(), None);
            let body = vocab().encode(
                "\n<function=w>\n<parameter=unit>\nf\n</parameter>\n</function>\n",
                false,
            );
            let mut m = g.matcher();
            for &id in &body {
                assert_eq!(kept(&mut c, n), allowed(&m));
                assert_eq!(c.accept(id, false), Ok(false));
                m.accept_token(id).unwrap();
            }
            assert_eq!(kept(&mut c, n), vec![end]);
            // The call's end: free text again, for the next call.
            assert_eq!(c.accept(end, false), Ok(false));
            assert!(!c.active());
        }
        // Inside a call, a token off the grammar is an error.
        c.accept(open, false).unwrap();
        assert!(c.accept(vocab().encode("x", false)[0], false).is_err());
    }
}

/// `--tool-grammar` (`all`): tools that are not strict follow their schema where the grammar can
/// express it (required parameters present), any parameters where it cannot; names are the
/// declared ones either way. Without it, such tools' calls are only checked by name, as before.
#[test]
fn tool_grammar_constrains_tools_that_are_not_strict() {
    let end = vocab().token_id("<|im_start|>").unwrap();
    let tool = |name: &str, parameters: serde_json::Value| crate::engine::Tool {
        name: name.into(),
        description: None,
        parameters,
        strict: false,
    };
    let tools = [
        tool(
            "remember",
            serde_json::json!({"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}),
        ),
        // A keyword the call grammar does not follow: any parameters.
        tool(
            "note",
            serde_json::json!({"type": "object", "properties": {"text": {"type": "string", "minLength": 3}}}),
        ),
    ];
    let fits = |g: &crate::grammar::Grammar, text: &str| {
        let mut m = g.matcher();
        vocab()
            .encode(text, false)
            .into_iter()
            .all(|id| m.accept_token(id).is_ok())
            && allowed(&m).contains(&end)
    };
    let full = "\n<function=remember>\n<parameter=text>\nLikes tea\n</parameter>\n</function>\n";
    let missing = "\n<function=remember>\n</function>\n";
    let other_param =
        "\n<function=remember>\n<parameter=action>\nanswer\n</parameter>\n</function>\n";
    let free = "\n<function=note>\n<parameter=anything>\nx\n</parameter>\n</function>\n";
    let undeclared = "\n<function=assistant>\n<parameter=text>\nHi\n</parameter>\n</function>\n";
    let mut cache = GrammarCache::default();
    let all = cache
        .compile_tools(vocab(), &tools, end, false, true)
        .unwrap();
    assert!(fits(&all, full));
    assert!(!fits(&all, missing));
    assert!(!fits(&all, other_param));
    assert!(fits(&all, free));
    assert!(!fits(&all, undeclared));
    let names_only = cache
        .compile_tools(vocab(), &tools, end, false, false)
        .unwrap();
    assert!(fits(&names_only, full));
    assert!(fits(&names_only, missing));
    assert!(fits(&names_only, other_param));
    assert!(!fits(&names_only, undeclared));
    // A required call follows the same schemas, and is refused rather than leave a strict one out.
    let required = cache.compile_required_tools(vocab(), &tools, end).unwrap();
    assert!(fits(&required, full) && !fits(&required, missing));
    assert!(fits(&required, free) && !fits(&required, undeclared));
    let [remember, mut note] = tools;
    note.strict = true;
    let tools = [remember, note];
    assert!(cache.compile_required_tools(vocab(), &tools, end).is_err());
    assert!(
        cache
            .compile_tools(vocab(), &tools, end, false, true)
            .is_ok()
    );
}

/// `--tool-grammar` follows a non-strict schema only when the grammar keeps every one of its
/// constraints and the parser reads its literals back: an `enum` / `const` beside other
/// constraints, or with a call's closing tag inside, takes any parameters instead.
#[test]
fn tool_grammar_follows_only_schemas_it_keeps_whole() {
    let c = GrammarCompiler::new(vocab());
    let params = |text: serde_json::Value| serde_json::json!({"type": "object", "properties": {"text": text}, "required": ["text"]});
    for ok in [
        serde_json::json!({"type": "string"}),
        serde_json::json!({"type": "string", "enum": ["a", "abcd"]}),
        serde_json::json!({"const": "fixed", "description": "only this"}),
    ] {
        assert!(c.expresses_tool_params(&params(ok.clone())), "{ok}");
    }
    for bypassed in [
        serde_json::json!({"type": "string", "enum": ["a", "abcd"], "minLength": 3}),
        serde_json::json!({"type": "string", "const": "a", "maxLength": 0}),
        serde_json::json!({"type": "string", "enum": ["a", "b"], "const": "c"}),
        serde_json::json!({"type": "string", "enum": ["a</parameter>b"]}),
        serde_json::json!({"type": "string", "enum": ["a</parameter>\n<parameter=x>\nb"]}),
        serde_json::json!({"const": "x</function>"}),
        serde_json::json!({"type": "array", "items": {"enum": ["</tool_call>"]}}),
    ] {
        assert!(
            !c.expresses_tool_params(&params(bypassed.clone())),
            "{bypassed}"
        );
    }
    // Parameters named like keywords are parameters, not keywords: their schemas are walked.
    let named = |extra: serde_json::Value| serde_json::json!({"type": "object", "properties": {"enum": extra, "text": {"type": "string"}}, "required": ["enum", "text"]});
    assert!(c.expresses_tool_params(&named(serde_json::json!({"type": "string"}))));
    assert!(c.expresses_tool_params(&named(
        serde_json::json!({"type": "string", "enum": ["a", "b"]})
    )));
    assert!(!c.expresses_tool_params(&named(
        serde_json::json!({"type": "string", "enum": ["a"], "minLength": 3})
    )));
    let consts = serde_json::json!({"type": "object", "properties": {"const": {"type": "integer"}, "default": {"type": "string"}}, "required": ["const"]});
    assert!(c.expresses_tool_params(&consts));
}

/// `--tool-grammar` with a schema too big for the state limit: the calls stay constrained
/// (declared names, strict tools' schemas), that tool's parameters are left free.
#[test]
fn tool_grammar_keeps_the_calls_constrained_past_the_state_limit() {
    let end = vocab().token_id("<|im_start|>").unwrap();
    let tool = |name: &str, strict: bool, parameters: serde_json::Value| crate::engine::Tool {
        name: name.into(),
        description: None,
        parameters,
        strict,
    };
    let big = serde_json::json!({"type": "object", "properties": {"flags": {"type": "array", "items": {"type": "boolean"}, "maxItems": 2000}}, "required": ["flags"]});
    let small = serde_json::json!({"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]});
    let fits = |g: &crate::grammar::Grammar, text: &str| {
        let mut m = g.matcher();
        vocab()
            .encode(text, false)
            .into_iter()
            .all(|id| m.accept_token(id).is_ok())
            && allowed(&m).contains(&end)
    };
    let mut cache = GrammarCache {
        compiler: Some(GrammarCompiler::with_options(
            vocab(),
            crate::grammar::Options {
                max_nfa_states: 20_000,
                ..Default::default()
            },
        )),
        ..Default::default()
    };
    // The limit bites: as a strict tool the big schema does not compile.
    assert!(
        cache
            .compile_tools(
                vocab(),
                &[tool("flags", true, big.clone())],
                end,
                false,
                false
            )
            .is_err()
    );
    let tools = [tool("flags", false, big), tool("remember", true, small)];
    let g = cache
        .compile_tools(vocab(), &tools, end, false, true)
        .unwrap();
    // `flags` takes any parameters, `remember` keeps its schema, names stay declared.
    assert!(fits(
        &g,
        "\n<function=flags>\n<parameter=anything>\nx\n</parameter>\n</function>\n"
    ));
    assert!(fits(
        &g,
        "\n<function=remember>\n<parameter=text>\nLikes tea\n</parameter>\n</function>\n"
    ));
    assert!(!fits(&g, "\n<function=remember>\n</function>\n"));
    assert!(!fits(&g, "\n<function=assistant>\n</function>\n"));
}

/// A call opened inside the reasoning under its grammar (Fara1.5 with `--tool-grammar`) with a
/// thinking budget: the budget pauses for the call (its tokens do not count, no close is forced
/// in the middle of it, which the grammar would reject), then runs on and closes the reasoning
/// after it. As `Active::advance` does it.
#[test]
fn a_thinking_budget_waits_for_a_call_opened_in_the_reasoning() {
    use super::super::think_budget::{Marks, ThinkBudget};
    // This vocabulary has three control tokens: stand-ins for the call's tags and the
    // reasoning's close (the reply starts inside the reasoning, so its open never comes).
    let open = vocab().token_id("<|endoftext|>").unwrap();
    let end = vocab().token_id("<|im_start|>").unwrap();
    let marks = &Marks::tags(vocab(), "<|im_start|>", "<|im_end|>", "<|im_end|>").unwrap();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"]
    });
    let g = compiler()
        .compile_tool_calls(
            &[crate::grammar::ToolSpec {
                name: "remember",
                strict: Some(&schema),
            }],
            end,
            false,
        )
        .unwrap();
    let a = vocab().encode("a", false)[0];
    let body = vocab().encode(
        "\n<function=remember>\n<parameter=text>\nLikes tea and long walks\n</parameter>\n</function>\n",
        false,
    );
    // The model: one reasoning token, the call, then reasoning on.
    let model: Vec<u32> = [a, open]
        .into_iter()
        .chain(body.iter().copied())
        .chain([end])
        .chain([a; 8])
        .collect();
    let call_end = 2 + body.len() + 1;
    let pool = MaskPool::new(0);
    // Budget 2 runs out at the opener, inside the call; 3 one token after it.
    for budget in [2, 3] {
        let mut c = Constraint::tools(&g, open, true, &pool);
        let mut b = ThinkBudget::new(marks, vocab(), budget, true);
        let mut at = None;
        for (i, &t) in model.iter().enumerate() {
            b.pause(c.active());
            if c.active() && budget == 2 {
                // Unpaused, the budget would close the reasoning here, in the call.
                let mut unpaused = b.clone();
                unpaused.pause(false);
                assert!(unpaused.forced().is_some());
            }
            if b.forced().is_some() {
                at = Some(i);
                break;
            }
            assert_eq!(c.accept(t, true), Ok(false), "budget {budget} at {i}");
            b.accept(t);
            b.pause(c.active());
        }
        // The whole call went through its grammar; the close is due right after it (and
        // after the reasoning token that spends budget 3). Only the reasoning counted.
        assert!(!c.active());
        assert_eq!(at, Some(call_end + budget as usize - 2), "budget {budget}");
        assert_eq!(b.used(), budget);
        assert_eq!(b.forced(), Some(marks.inject()[0]));
    }
}

/// Speculative decoding after a call opened inside the reasoning (Fara1.5 with
/// `--tool-grammar`) under a thinking budget: the pause ends with the token that closes the
/// call, as `Active::advance` does it, so the next step's drafts are cut where the budget closes
/// the reasoning (`cut_at_budget`). A pause left on until the next `advance` let drafts run past
/// the limit; the verify step recorded them in the sampler's penalties and the forced close then
/// dropped them from the reply.
#[test]
fn drafts_after_a_call_in_the_reasoning_stop_at_the_thinking_budget() {
    use super::super::think_budget::{Marks, ThinkBudget};
    let open = vocab().token_id("<|endoftext|>").unwrap();
    let end = vocab().token_id("<|im_start|>").unwrap();
    let marks = &Marks::tags(vocab(), "<|im_start|>", "<|im_end|>", "<|im_end|>").unwrap();
    let g = compiler()
        .compile_tool_calls(
            &[crate::grammar::ToolSpec {
                name: "remember",
                strict: None,
            }],
            end,
            false,
        )
        .unwrap();
    let a = vocab().encode("a", false)[0];
    let body = vocab().encode(
        "\n<function=remember>\n<parameter=text>\nLikes tea\n</parameter>\n</function>\n",
        false,
    );
    let call: Vec<u32> = [a, open]
        .into_iter()
        .chain(body.iter().copied())
        .chain([end])
        .collect();
    let pool = MaskPool::new(0);
    // Budget 2 runs out at the opener (the close is due right after the call), 3 one token
    // after it.
    for (budget, kept) in [(2, 0), (3, 1)] {
        let mut c = Constraint::tools(&g, open, true, &pool);
        let mut b = ThinkBudget::new(marks, vocab(), budget, true);
        let mut stale = b.clone();
        for &t in &call {
            b.pause(c.active());
            stale.pause(c.active());
            assert_eq!(b.forced(), None, "budget {budget}");
            assert_eq!(c.accept(t, true), Ok(false));
            b.accept(t);
            stale.accept(t);
            b.pause(c.active());
        }
        assert!(!c.active());
        // Drafts proposed before the next `advance`: cut at the budget's close.
        let mut drafts = vec![a; 4];
        b.cut(&mut drafts);
        assert_eq!(drafts.len(), kept, "budget {budget}");
        // Still paused from the call's last token, none would be cut.
        let mut drafts = vec![a; 4];
        stale.cut(&mut drafts);
        assert_eq!(drafts.len(), 4, "budget {budget}");
    }
}

/// Drawn drafts with a strict tool call's opener among them (#1495): judged like any other, so
/// the opener comes up as often as the model has it, with and without `--spec-block-window`.
/// Point masses still end before it.
#[test]
fn a_drawn_tool_call_opener_is_judged() {
    use crate::engine::lm::{cut_at_opener, ends_step};
    use crate::engine::sampling::{Dist, Rng};
    use crate::spec::{Draft, accept, depth::DepthModel};
    const OPEN: u32 = 1;
    struct Fixed(Rng);
    impl accept::Target for Fixed {
        fn dist(&mut self, _: usize) -> Option<Dist> {
            Some(Dist::Probs(vec![(0, 0.6), (OPEN, 0.4)]))
        }
        fn uniform(&mut self) -> f64 {
            self.0.next_f64()
        }
        fn push(&mut self, _: u32) {}
    }
    let schema = serde_json::json!({"type": "object", "properties": {}});
    let end = vocab().token_id("<|im_start|>").unwrap();
    let tool = crate::grammar::ToolSpec {
        name: "w",
        strict: Some(&schema),
    };
    let g = compiler().compile_tool_calls(&[tool], end, false).unwrap();
    // A sequence waiting for a call: the opener is armed.
    let c = Constraint::tools(&g, OPEN, false, &MaskPool::new(0));
    let mut greedy = Draft {
        tokens: vec![0, OPEN, 0],
        ..Default::default()
    };
    cut_at_opener(&mut greedy, c.trigger().unwrap());
    assert_eq!(greedy.tokens, vec![0]);
    // One draft barely pays, three do: a window over what the opener left would move with it.
    let mut m = DepthModel::block();
    for _ in 0..4 {
        for (rows, ms) in [(1, 20.0), (2, 38.0), (3, 39.0), (4, 40.0)] {
            m.record_step(rows, ms);
            m.record_lone_step(rows, ms);
        }
    }
    const N: usize = 200_000;
    let q = vec![0.5f32, 0.5];
    for windowed in [false, true] {
        let (mut t, mut rng) = (Fixed(Rng::new(5)), Rng::new(6));
        // The first two tokens, or an opener alone: 0 0, 0 1, 1.
        let mut seen = [0usize; 3];
        for _ in 0..N {
            let mut out: Vec<u32> = Vec::new();
            while out.len() < 2 && !out.contains(&OPEN) {
                let mut d = Draft {
                    tokens: (0..3).map(|_| u32::from(rng.next_f64() >= 0.5)).collect(),
                    probs: vec![q.clone(); 3],
                    confidence: vec![0.8; 3],
                    tree: None,
                };
                cut_at_opener(&mut d, c.trigger().unwrap());
                if windowed {
                    let n = m.draft_window(&d, 3);
                    d.tokens.truncate(n);
                }
                d.probs.truncate(d.tokens.len());
                let o =
                    accept::verify(&mut t, &d.tokens, &d.probs, ends_step(Some(&c), false, &[]));
                // Nothing is sampled after an opener: the call's grammar takes over.
                assert!(o.appended.iter().rev().skip(1).all(|&t| t != OPEN));
                out.extend(o.appended);
            }
            seen[if out[0] == OPEN { 2 } else { out[1] as usize }] += 1;
        }
        for (got, p) in seen.iter().zip([0.36, 0.24, 0.4]) {
            let sd = (N as f64 * p * (1.0 - p)).sqrt();
            let off = (*got as f64 - N as f64 * p).abs() / sd;
            assert!(
                off < 5.0,
                "window {windowed}: {seen:?}, {off:.1} standard deviations off"
            );
        }
    }
}

/// The same for a draft tree (#1494): its nodes are picked, not drawn, so it is cut before the
/// opener and the row above picks it. The opener comes up as often as the model has it, and
/// nothing is sampled after it, were it left in the tree too.
#[test]
fn a_tree_keeps_a_tool_call_openers_chance_and_ends_there() {
    use crate::engine::lm::{draft_tree::before_opener, ends_step};
    use crate::engine::sampling::{Dist, Rng};
    use crate::spec::{accept, tree};
    const OPEN: u32 = 1;
    struct Fixed(Rng);
    impl accept::Target for Fixed {
        fn dist(&mut self, _: usize) -> Option<Dist> {
            Some(Dist::Probs(vec![(0, 0.6), (OPEN, 0.4)]))
        }
        fn uniform(&mut self) -> f64 {
            self.0.next_f64()
        }
        fn push(&mut self, _: u32) {}
    }
    let schema = serde_json::json!({"type": "object", "properties": {}});
    let end = vocab().token_id("<|im_start|>").unwrap();
    let tool = crate::grammar::ToolSpec {
        name: "w",
        strict: Some(&schema),
    };
    let g = compiler().compile_tool_calls(&[tool], end, false).unwrap();
    let c = Constraint::tools(&g, OPEN, false, &MaskPool::new(0));
    // Both tokens at every depth, the opener the likelier: it has children until it is cut.
    let whole = tree::grow(0, 8, 3, |_, _| vec![(OPEN, 0.6), (0, 0.4)]);
    let mut cut = whole.clone();
    cut.retain(3, |path| before_opener(path, c.trigger()));
    assert!(whole.tokens.contains(&OPEN) && whole.parents.contains(&1));
    assert_eq!(cut.tokens, vec![0; cut.len()]);
    assert!(!cut.is_empty());
    // Without a call to wait for nothing is cut.
    let mut free = whole.clone();
    free.retain(3, |path| before_opener(path, None));
    assert_eq!(free, whole);
    const N: usize = 200_000;
    for (what, t) in [("cut", &cut), ("whole", &whole)] {
        let mut f = Fixed(Rng::new(7));
        // The first two tokens, or an opener alone: 0 0, 0 1, 1.
        let mut seen = [0usize; 3];
        for _ in 0..N {
            let mut out: Vec<u32> = Vec::new();
            while out.len() < 2 && !out.contains(&OPEN) {
                let (o, path) = tree::verify_tree(&mut f, t, ends_step(Some(&c), false, &[]));
                assert!(o.appended.iter().rev().skip(1).all(|&t| t != OPEN));
                // The rows whose keys stay: all but the last token's.
                assert_eq!(path.len(), o.appended.len());
                out.extend(o.appended);
            }
            seen[if out[0] == OPEN { 2 } else { out[1] as usize }] += 1;
        }
        for (got, p) in seen.iter().zip([0.36, 0.24, 0.4]) {
            let sd = (N as f64 * p * (1.0 - p)).sqrt();
            let off = (*got as f64 - N as f64 * p).abs() / sd;
            assert!(
                off < 5.0,
                "{what}: {seen:?}, {off:.1} standard deviations off"
            );
        }
    }
}

/// Until its first call, a reply that has to make one can only write whitespace and the call's
/// opener outside the reasoning, and is free inside it.
#[test]
fn a_required_call_constrains_the_reply_until_it_is_made() {
    let [open, end, close] =
        ["<|endoftext|>", "<|im_start|>", "<|im_end|>"].map(|t| vocab().token_id(t).unwrap());
    let schema = serde_json::json!({"type": "object", "properties": {}});
    let calls = compiler()
        .compile_tool_calls(
            &[crate::grammar::ToolSpec {
                name: "w",
                strict: Some(&schema),
            }],
            end,
            false,
        )
        .unwrap();
    let first = |one| FirstCall {
        call: compiler().compile_blank(vec![open]).unwrap(),
        think: None,
        close: Some(close),
        one,
        at: None,
    };
    let n = vocab().vocab_size();
    let body = vocab().encode("\n<function=w>\n</function>\n", false);
    let space = vocab().encode("\n", false)[0];
    for one in [true, false] {
        let mut c = Constraint::tools(&calls, open, false, &MaskPool::new(0));
        assert!(!c.owes_call() && c.reasoning_end().is_none());
        c = c.requiring(&first(one), true);
        // Its reasoning is free, up to the close a draft must stop at; an opener there is text.
        assert!(c.owes_call() && !c.active());
        assert_eq!(c.reasoning_end(), Some(close));
        for id in [space, open, body[1], close] {
            assert_eq!(c.accept(id, true), Ok(false));
            assert!(!c.active());
        }
        c.wait_for_call(false);
        assert!(c.active() && !c.in_call());
        let at_start = kept(&mut c, n);
        assert!(at_start.contains(&open) && at_start.contains(&space));
        assert!(!at_start.contains(&body[1]) && !at_start.contains(&end));
        assert!(
            at_start
                .iter()
                .all(|&t| t == open || vocab().decode(&[t]).chars().all(char::is_whitespace))
        );
        // The whitespace has an end.
        for _ in 0..4 {
            c.accept(space, false).unwrap();
            c.wait_for_call(false);
        }
        assert_eq!(kept(&mut c, n), [open]);
        c.accept(open, false).unwrap();
        assert!(c.in_call() && c.owes_call() && c.reasoning_end().is_none());
        for &id in &body {
            c.accept(id, false).unwrap();
            c.wait_for_call(false);
        }
        assert_eq!(kept(&mut c, n), [end]);
        assert_eq!(c.accept(end, false), Ok(false));
        assert!(!c.owes_call() && !c.active());
        assert_eq!(c.done(), one);
    }
}

/// `auto` is a request without a choice, and neither it nor `none` owes a call.
#[test]
fn only_a_forced_choice_owes_a_call() {
    let e = engine(None);
    for choice in [None, Some("none")] {
        let mut req = request();
        req.response_format = None;
        if let Some(c) = choice {
            (req.template_kwargs).insert(crate::engine::TOOL_CHOICE_KWARG.into(), c.into());
        }
        let p = e.prepare(req).unwrap();
        assert!(p.first_call.is_none() && p.tool_grammar.is_none());
    }
}
