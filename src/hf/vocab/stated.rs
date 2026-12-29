//! The vocabulary of a checkpoint nothing is known about beforehand: the steps its own
//! `tokenizer.json` states ([`crate::tokenizer::steps`]), or the one the importer wrote for a
//! checkpoint without such a file.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use serde_json::{Value as Json, json};

use super::{Builder, CONTROL, NORMAL, SPECIAL, UNUSED, USER_DEFINED, template_file};
use crate::gguf::Value;
use crate::safetensors::python_json;
use crate::tokenizer::steps::words::is_whole;
use crate::tokenizer::steps::{MERGES_KEY, PRE, SCORES_KEY, STEPS_KEY};

/// llama.cpp's type of a `<0xXX>` token.
const BYTE: i32 = 6;

fn read_json(path: &Path) -> Result<Option<Json>, String> {
    match std::fs::read_to_string(path) {
        Ok(s) => {
            (python_json(s.as_bytes()).map(Some)).map_err(|e| format!("{}: {e}", path.display()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn list<'j>(j: Option<&'j Json>, k: &str) -> impl Iterator<Item = &'j Json> {
    let list = j.and_then(|j| j.get(k)).and_then(Json::as_array);
    list.into_iter().flatten()
}

fn content(j: &Json) -> Option<&str> {
    j.as_str().or_else(|| j.get("content")?.as_str())
}

/// The text of every token of the model's own vocabulary, by its number, and a `Unigram`'s scores.
fn vocabulary(model: &Json) -> Result<(BTreeMap<u64, String>, Vec<Value>), String> {
    let kind = model.get("type").and_then(Json::as_str);
    // Files from before the type was written are told by what they hold.
    let merges = kind == Some("BPE") || kind.is_none() && model.get("merges").is_some();
    let scores = kind == Some("Unigram") || kind.is_none() && model.get("unk_id").is_some();
    match model.get("vocab") {
        Some(Json::Object(v)) if merges || is_whole(model) => {
            let one = |(t, id): (&String, &Json)| Some((id.as_u64()?, t.clone()));
            let all: Option<BTreeMap<_, _>> = v.iter().map(one).collect();
            let all = all.ok_or("tokenizer.json: non-integer vocab id")?;
            if all.len() < v.len() {
                return Err("tokenizer.json: two texts with one id".into());
            }
            Ok((all, vec![]))
        }
        Some(Json::Array(v)) if scores => {
            let one = |p: &Json| Some((p.get(0)?.as_str()?.to_string(), p.get(1)?.as_f64()?));
            let all: Option<Vec<_>> = v.iter().map(one).collect();
            let all = all.ok_or("tokenizer.json: a token without its score")?;
            let scores = all.iter().map(|t| Value::F64(t.1)).collect();
            let texts = all.into_iter().enumerate();
            Ok((texts.map(|(i, t)| (i as u64, t.0)).collect(), scores))
        }
        _ => Err(format!(
            "tokenizer.json has a `{}` model, which is not supported",
            kind.unwrap_or("nameless")
        )),
    }
}

/// Every merge as the ids of its two sides and of what they make.
fn merges(model: &Json, ids: &HashMap<&str, u32>) -> Result<Vec<Value>, String> {
    let prefix = (model.get("continuing_subword_prefix"))
        .and_then(Json::as_str)
        .unwrap_or_default();
    let mut out = Vec::new();
    for m in list(Some(model), "merges") {
        let pair = match m {
            Json::String(s) => s.split_once(' '),
            m => m
                .get(0)
                .and_then(Json::as_str)
                .zip(m.get(1).and_then(Json::as_str)),
        };
        let (a, b) = pair.ok_or_else(|| format!("tokenizer.json: the merge {m} is no pair"))?;
        let made = format!("{a}{}", b.strip_prefix(prefix).unwrap_or(b));
        for t in [a, b, &made] {
            let id = ids.get(t).ok_or_else(|| {
                format!("tokenizer.json: the merge {m} is of tokens the vocabulary has not")
            })?;
            out.push(Value::U32(*id));
        }
    }
    Ok(out)
}

/// The ids a `post_processor` puts before and behind a text.
fn around(pp: Option<&Json>) -> Result<[Vec<u64>; 2], String> {
    let mut out = [vec![], vec![]];
    let Some(p) = pp.filter(|p| !p.is_null()) else {
        return Ok(out);
    };
    let kind = p.get("type").and_then(Json::as_str).unwrap_or_default();
    let unsupported = |why: String| Err(format!("tokenizer.json has a `{kind}` step {why}"));
    match kind {
        // Only what each token's place in the text is.
        "ByteLevel" => {}
        "Sequence" => {
            for p in list(Some(p), "processors") {
                let [a, z] = around(Some(p))?;
                out[0].splice(0..0, a);
                out[1].extend(z);
            }
        }
        "TemplateProcessing" => {
            let mut texts = 0;
            for e in list(Some(p), "single") {
                if let Some(s) = e.pointer("/Sequence/id").and_then(Json::as_str) {
                    if s != "A" {
                        return unsupported(format!("with the text `{s}` for a single one"));
                    }
                    texts += 1;
                } else if let Some(t) = e.pointer("/SpecialToken/id").and_then(Json::as_str) {
                    let ids = p.get("special_tokens").and_then(|s| s.get(t));
                    let mut ids = list(ids, "ids").filter_map(Json::as_u64).peekable();
                    if ids.peek().is_none() {
                        return unsupported(format!("with the token `{t}`, which has no id"));
                    }
                    out[texts.min(1)].extend(ids);
                } else {
                    return unsupported(format!("with {e}"));
                }
            }
            if texts != 1 {
                return unsupported(format!("that has the text {texts} times"));
            }
        }
        "RobertaProcessing" | "BertProcessing" => {
            for (k, side) in [("cls", 0), ("sep", 1)] {
                match p.get(k).and_then(|t| t.get(1)?.as_u64()) {
                    Some(i) => out[side].push(i),
                    None => return unsupported(format!("without `{k}`")),
                }
            }
        }
        _ => return unsupported("which is not supported".into()),
    }
    Ok(out)
}

/// The added tokens of `tokenizer.json`, with what `tokenizer_config.json` and
/// `special_tokens_map.json` say on top, as transformers registers them.
fn added_tokens(
    tok: &Json,
    tc: Option<&Json>,
    map: Option<&Json>,
    own: &HashMap<&str, u32>,
) -> Vec<Json> {
    let is = |a: &Json, text: &str, id: u64| {
        content(a) == Some(text) && a.get("id").and_then(Json::as_u64) == Some(id)
    };
    let mut all: Vec<Json> = list(Some(tok), "added_tokens").cloned().collect();
    let listed = all.clone();
    all.retain(|a| {
        let own = content(a).and_then(|t| Some((t, u64::from(*own.get(t)?))));
        own.is_none_or(|(t, id)| is(a, t, id) || !listed.iter().any(|b| is(b, t, id)))
    });
    let more = (tc.and_then(|t| t.get("added_tokens_decoder"))).and_then(Json::as_object);
    for (id, t) in more.into_iter().flatten() {
        let (Ok(id), Some(text)) = (id.parse::<u64>(), content(t)) else {
            continue;
        };
        // Listed twice, a text is the token the vocabulary itself has for it.
        let own = own.get(text).map(|i| u64::from(*i)).filter(|i| *i != id);
        if own.is_some_and(|own| all.iter().any(|a| is(a, text, own))) {
            continue;
        }
        let mut t = t.clone();
        t["id"] = json!(id);
        match (all.iter_mut()).find(|a| content(a) == Some(text)) {
            Some(a) => *a = t,
            None => all.push(t),
        }
    }
    let named = [tc, map].into_iter().flatten().flat_map(|j| {
        let one = SPECIAL
            .iter()
            .filter_map(|(typ, _)| j.get(format!("{typ}_token")));
        one.chain(list(Some(j), "additional_special_tokens"))
    });
    for text in named.filter_map(content) {
        match (all.iter_mut()).find(|a| content(a) == Some(text)) {
            Some(a) => a["special"] = json!(true),
            None => {
                if let Some(id) = own.get(text) {
                    all.push(json!({"id": id, "content": text, "special": true}));
                }
            }
        }
    }
    all
}

/// Writes the vocabulary of the checkpoint in `dir` as its files state it, and every token its
/// `generation_config.json` ends a reply at. `made` is the importer's directory: its
/// `tokenizer.json` stands in for a missing one, and its `tokens.json` holds texts with the ids
/// the original tokenizer gives them. `vocab_size` is the model's: what the tokenizer has not of
/// it is `[PAD{i}]`.
pub(in crate::hf) fn as_stated(
    b: &mut Builder,
    dir: &Path,
    made: Option<&Path>,
    config: &Json,
    vocab_size: u64,
) -> Result<(), String> {
    let own_file = super::tokenizer_json(dir)?;
    let tok = match (own_file, made) {
        (Some(t), _) => t,
        (None, Some(made)) => read_json(&made.join("tokenizer.json"))?.ok_or(
            "no tokenizer.json, neither the checkpoint's nor one of the importer's (run it again)",
        )?,
        (None, None) => return Err("no tokenizer.json".into()),
    };
    let model = tok.get("model").ok_or("tokenizer.json: no `model`")?;
    let (own, scores) = vocabulary(model)?;
    let own_ids: HashMap<&str, u32> = own.iter().map(|(i, t)| (t.as_str(), *i as u32)).collect();
    let merges = merges(model, &own_ids)?;
    let tc = read_json(&dir.join("tokenizer_config.json"))?;
    let map = read_json(&dir.join("special_tokens_map.json"))?;
    let added = added_tokens(&tok, tc.as_ref(), map.as_ref(), &own_ids);

    let mut texts = own.clone();
    let mut special: HashMap<u64, bool> = HashMap::new();
    let mut outside = HashSet::new();
    // Tokens the file adds behind the model's last row, as a picture's place in a model without
    // pictures: found in a text, which is then refused ([`crate::tokenizer::Tokenizer::beyond`]), never written.
    let mut beyond = Vec::new();
    for a in &added {
        if let (Some(id), Some(t)) = (a.get("id").and_then(Json::as_u64), content(a)) {
            if id >= vocab_size {
                beyond.push(t);
                continue;
            }
            if own.get(&id).is_none_or(|o| o != t) {
                outside.insert(id);
            }
            texts.insert(id, t.to_string());
            special.insert(id, a.get("special").and_then(Json::as_bool) == Some(true));
        }
    }
    if let Some((max, _)) = texts.last_key_value().filter(|t| *t.0 >= vocab_size) {
        return Err(format!(
            "tokenizer has id {max}, beyond the model's vocab_size {vocab_size}"
        ));
    }
    if !beyond.is_empty() {
        tracing::info!(
            tokens = ?beyond,
            "added tokens the model has no row for: a prompt with one is refused"
        );
    }
    let id_of = |t: &str| {
        let a = (added.iter()).find(|a| content(a) == Some(t));
        (a.and_then(|a| a.get("id")?.as_u64())).or(own_ids.get(t).map(|i| u64::from(*i)))
    };

    let bytes = model.get("byte_fallback").and_then(Json::as_bool) == Some(true);
    let mut zeros = serde_json::Map::new();
    let (mut tokens, mut types) = (Vec::new(), Vec::new());
    for i in 0..vocab_size {
        let (t, typ) = match (texts.get(&i), special.get(&i)) {
            (None, _) => (format!("[PAD{i}]"), UNUSED),
            (Some(t), Some(true)) => (t.clone(), CONTROL),
            (Some(t), Some(false)) => (t.clone(), USER_DEFINED),
            (Some(t), None) if bytes && t.len() == 6 && t.starts_with("<0x") => (t.clone(), BYTE),
            (Some(t), None) => (t.clone(), NORMAL),
        };
        types.push(Value::I32(typ));
        tokens.push(Value::String(if t.contains('\0') {
            zeros.insert(i.to_string(), t.clone().into());
            t.replace('\0', "\u{2400}")
        } else {
            t
        }));
    }

    // Special tokens' ids: by the text tokenizer_config.json names, then config.json's.
    let mut ids: HashMap<&str, u64> = HashMap::new();
    for (typ, stem) in SPECIAL {
        let named = [&tc, &map].into_iter().flatten();
        let named = named.filter_map(|j| content(j.get(format!("{typ}_token"))?));
        let key = format!("{typ}_token_id");
        let id = named.filter_map(id_of).next().or_else(|| {
            let text = config.get("text_config").and_then(|t| t.get(&key));
            config.get(&key).filter(|v| !v.is_null()).or(text)?.as_u64()
        });
        if let Some(id) = id.filter(|id| *id < vocab_size) {
            ids.insert(typ, id);
            b.set(&format!("tokenizer.ggml.{stem}"), Value::U32(id as u32))?;
        }
    }
    let checks = match made {
        Some(made) => read_json(&made.join("tokens.json"))?.ok_or(
            "no tokens.json: the importer writes it, with texts to check the tokenizer on (run \
             it again)",
        )?,
        None => Json::Null,
    };
    // transformers may put other tokens around a text than the file says, by the settings beside
    // it: the importer has seen which.
    let [first, last] = match (checks.get("first"), checks.get("last")) {
        (Some(first), Some(last)) => [first.clone(), last.clone()],
        _ => around(tok.get("post_processor"))?.map(|ids| json!(ids)),
    };
    let settings: serde_json::Map<String, Json> = (model.as_object().into_iter().flatten())
        .filter(|(k, _)| !matches!(k.as_str(), "vocab" | "merges"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let steps = json!({
        "normalizer": tok.get("normalizer"),
        "pre_tokenizer": tok.get("pre_tokenizer"),
        "decoder": tok.get("decoder"),
        "added_tokens": added,
        "model": settings,
        "outside": outside.into_iter().collect::<Vec<_>>(),
        "zeros": zeros,
        "first": first,
        "last": last,
        "checks": checks.get("checks"),
    });
    b.set("tokenizer.ggml.model", Value::String("gpt2".into()))?;
    b.set("tokenizer.ggml.pre", Value::String(PRE.into()))?;
    b.set(STEPS_KEY, Value::String(steps.to_string()))?;
    b.set("tokenizer.ggml.tokens", Value::Array(tokens))?;
    b.set("tokenizer.ggml.token_type", Value::Array(types))?;
    for (key, list) in [(MERGES_KEY, merges), (SCORES_KEY, scores)] {
        if !list.is_empty() {
            b.set(key, Value::Array(list))?;
        }
    }

    let template = match tc.as_ref().and_then(|t| t.get("chat_template")) {
        Some(Json::String(s)) => Some(s.clone()),
        // Several by name; the plain one is `default`.
        Some(Json::Array(a)) => (a.iter())
            .find(|t| t.get("name").and_then(Json::as_str) == Some("default"))
            .and_then(|t| t.get("template")?.as_str())
            .map(str::to_string),
        _ => None,
    };
    if let Some(t) = template.map_or_else(|| template_file(dir, true), |t| Ok(Some(t)))? {
        b.set("tokenizer.chat_template", Value::String(t))?;
    }

    let ends = read_json(&dir.join("generation_config.json"))?;
    let ends = match ends.as_ref().and_then(|g| g.get("eos_token_id")) {
        Some(Json::Array(a)) => a.iter().filter_map(Json::as_u64).collect(),
        Some(id) => id.as_u64().into_iter().collect(),
        None => vec![],
    };
    if !ends.is_empty() {
        let ends = ends.into_iter().map(|id| Value::U32(id as u32)).collect();
        b.set("tokenizer.ggml.eos_token_ids", Value::Array(ends))?;
    }
    Ok(())
}
