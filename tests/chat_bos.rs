//! One BOS token at the start of a rendered chat, for every template in
//! `tests/data/chat_template/templates`: the template's own or the tokenizer's, never both.

use std::path::{Path, PathBuf};

use legion::chat_template::ChatTemplate;
use legion::engine::Message;
use legion::gguf::{GgufFile, GgufWriter, Value};
use legion::tokenizer::Tokenizer;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// A vocabulary of `bos` and `eos`, control tokens; other text encodes to nothing.
fn vocab(bos: &str, eos: &str, add_bos: bool, add_eos: bool) -> Tokenizer {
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
    Tokenizer::from_gguf(&GgufFile::open(path).unwrap()).unwrap()
}

fn gemma4() -> Tokenizer {
    Tokenizer::from_gguf(&GgufFile::open(data().join("ggml-vocab-gemma-4.gguf")).unwrap()).unwrap()
}

/// The template's BOS and EOS texts, its models' `add_bos`, and how many BOS a chat of it
/// starts with: what the model's files say (GGUF metadata or tokenizer.json).
fn model(name: &str) -> (&'static str, &'static str, bool, usize) {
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

#[test]
fn every_template_gives_at_most_one_bos() {
    let mut twice = Vec::new();
    let dir = data().join("chat_template/templates");
    for file in std::fs::read_dir(dir).unwrap() {
        let path = file.unwrap().path();
        let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
        let (bos, eos, add_bos, want) = model(&name);
        let tpl = ChatTemplate::new(&std::fs::read_to_string(&path).unwrap(), bos, eos).unwrap();
        let user: Message =
            serde_json::from_value(serde_json::json!({"role": "user", "content": "Hello there!"}))
                .unwrap();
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
                gemma4()
            } else {
                vocab(bos, eos, add_bos, false)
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
    let tok = vocab("<s>", "</s>", true, true);
    assert_eq!(tok.encode_chat("<s>hi"), [0, 1]);
    assert_eq!(tok.encode_chat("hi"), [0, 1]);
    assert_eq!(tok.encode_chat("<s>hi<s>"), [0, 0, 1]);
    assert_eq!(tok.encode("<s>hi", true), [0, 0, 1]);
    let tok = vocab("<s>", "</s>", false, false);
    assert_eq!(tok.encode_chat("<s>hi"), [0]);
    assert_eq!(tok.encode_chat("hi"), Vec::<u32>::new());
}
