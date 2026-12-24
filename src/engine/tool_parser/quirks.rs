//! Per-model tool-call quirks: Fara1.5 (a fine-tune of Qwen3.5-4B with its Qwen3-Coder call
//! format) often writes broken call markup: a JSON object as the arguments
//! (`<function=NAME>\n{"text": "..."}}`, sometimes with one brace too many), a missing
//! `</function>`, calls to functions the request did not declare (`assistant`, `answer`), or
//! blocks opened again before they close. Every other model's replies go through the parsers as
//! before: only [`ToolQuirks::for_model`] turns this on, from the model's own name.
//!
//! With the quirks on, the Qwen3-Coder parser ([`super::Qwen3CoderParser::lenient`]):
//! - reads a JSON object after `<function=NAME>` (up to `</function>` or the block's end) as the
//!   call's arguments, tolerating one trailing extra `}`, and a Hermes body
//!   (`{"name": ..., "arguments": ...}`);
//! - takes a block opened again before it closed (a `<tool_call>` followed by `<function=`)
//!   from its last `<tool_call>`; a block that reads as a call whole keeps a `<tool_call>` in
//!   an argument's text;
//! - reads a bare `<function=NAME>...</function>` (no `<tool_call>`) as a call, a
//!   `</function>` inside a parameter's value or a JSON string not ending it;
//! - with the reasoning parser ([`crate::engine::reasoning::ReasoningParser::with_lenient_calls`]),
//!   ends a reply's open reasoning at a bare call or a last call left open, as it does at
//!   complete `<tool_call>` blocks;
//! - drops, with a warning that carries the raw text, every block it cannot read (calls to
//!   undeclared functions included, unless `--undeclared-tool-calls call`), an unterminated
//!   one at the reply's end, and stray `</parameter>`, `</function>` and `</tool_call>` tags.
//!
//! Text that only looks like the start of a tag is held back only until it can no longer be
//! one, as for the open tag.

use serde_json::{Map, Value};

use super::{Core, call_id, known, parse_qwen3_coder};
use crate::engine::reasoning::longest_suffix_prefix;
use crate::engine::{TokenEvent, Tool, ToolCall};

/// The tool-call quirks of a model ([`Self::for_model`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ToolQuirks {
    /// Read broken Qwen3-Coder calls leniently and never show call markup as text.
    pub lenient: bool,
}

impl ToolQuirks {
    /// The quirks of the model named `name` and `basename` (a GGUF's `general.name` and
    /// `general.basename`), or, only when neither is set, `file` (the checkpoint file's or
    /// directory's name): Fara1.5's lenient calls for a name that starts with `Fara` (any
    /// case); none for any other model. Fara1.5 has Qwen3.5-4B's architecture and chat
    /// template, so only its name tells them apart.
    pub fn for_model(name: Option<&str>, basename: Option<&str>, file: Option<&str>) -> Self {
        let set = |n: &Option<&str>| n.is_some_and(|n| !n.trim().is_empty());
        let names = if set(&name) || set(&basename) {
            [name, basename]
        } else {
            [file, None]
        };
        let fara = names.into_iter().flatten().any(|n| {
            n.trim()
                .get(..4)
                .is_some_and(|p| p.eq_ignore_ascii_case("fara"))
        });
        Self { lenient: fara }
    }

    /// [`Self::for_model`] from a GGUF's metadata and the checkpoint's path.
    pub fn from_gguf(gguf: &crate::gguf::GgufFile, path: &std::path::Path) -> Self {
        let file = path.file_name().map(|n| n.to_string_lossy().into_owned());
        Self::for_model(
            gguf.get_str("general.name").as_deref(),
            gguf.get_str("general.basename").as_deref(),
            file.as_deref(),
        )
    }
}

/// A bare call's open tag, read as a call when no `<tool_call>` came before it.
const FUNC_OPEN: &str = "<function=";
const FUNC_CLOSE: &str = "</function>";
/// Closing tags outside any block: dropped.
const STRAYS: [&str; 2] = ["</parameter>", FUNC_CLOSE];

impl Core {
    pub(super) fn push_lenient(&mut self) -> Vec<TokenEvent> {
        let mut events = Vec::new();
        loop {
            if self.inside {
                // A bare `<function=` block ends at a `</function>` that is not an
                // argument's text ([`markup_find`]) or at the block's close.
                if self.bare {
                    let func = markup_find(&self.held, FUNC_CLOSE).map(|at| (at, FUNC_CLOSE.len()));
                    let close = self.held.find(self.close).map(|at| (at, self.close.len()));
                    let Some((at, len)) = func.into_iter().chain(close).min() else {
                        return events;
                    };
                    self.end_bare(&mut events, at, len);
                    continue;
                }
                let Some(at) = self.held.find(self.close) else {
                    return events;
                };
                let body: String = self.held[..at].to_string();
                self.held.drain(..at + self.close.len());
                self.inside = false;
                self.block(&mut events, &body);
                continue;
            }
            // The first open tag, bare call or stray close.
            let mut first: Option<(usize, &'static str)> = None;
            for tag in [self.open, FUNC_OPEN, self.close, STRAYS[0], STRAYS[1]] {
                if let Some(at) = self.held.find(tag)
                    && first.is_none_or(|(f, _)| at < f)
                {
                    first = Some((at, tag));
                }
            }
            match first {
                Some((at, tag)) => {
                    let before: String = self.held[..at].to_string();
                    self.held.drain(..at + tag.len());
                    self.emit_text(&mut events, before);
                    if tag == self.open {
                        self.inside = true;
                    } else if tag == FUNC_OPEN {
                        self.inside = true;
                        self.bare = true;
                    } else {
                        tracing::warn!(tag, "tool call: dropped a stray closing tag");
                        self.trim_leading = true;
                    }
                }
                None => {
                    let hold = [self.open, FUNC_OPEN, self.close, STRAYS[0], STRAYS[1]]
                        .iter()
                        .map(|t| longest_suffix_prefix(&self.held, t))
                        .max()
                        .unwrap_or(0);
                    let cut = self.held.len() - hold;
                    let out: String = self.held.drain(..cut).collect();
                    self.emit_text(&mut events, out);
                    return events;
                }
            }
        }
    }

    pub(super) fn finish_lenient(&mut self) -> Vec<TokenEvent> {
        let mut events = self.finish_blocks();
        // Fara answered only through calls to functions it made up: their text is the reply.
        if !self.shown && !self.answers.is_empty() {
            let answer = std::mem::take(&mut self.answers).join("\n\n");
            tracing::warn!("tool call: a dropped call's answer is the reply's text");
            self.trim_leading = false;
            self.emit_text(&mut events, answer);
        }
        events
    }

    fn finish_blocks(&mut self) -> Vec<TokenEvent> {
        let mut events = Vec::new();
        if self.inside && self.bare {
            // Unterminated: a call if it reads as one (the model ended before its close);
            // what a `</function>` in it cut off ([`Self::end_bare`]) is read on as usual.
            self.end_bare(&mut events, self.held.len(), 0);
            events.extend(self.push_lenient());
            events.extend(self.finish_blocks());
            return events;
        }
        let rest = std::mem::take(&mut self.held);
        if std::mem::take(&mut self.inside) {
            // Unterminated: a call if it reads as one (the model ended before its close).
            self.block(&mut events, &rest);
        } else {
            self.emit_text(&mut events, rest);
        }
        events
    }

    /// Ends the bare call whose text after `<function=` is `held[..at]`, closed by the
    /// `len`-byte tag at `at` (`len` 0: the reply ended there). A `</function>` inside an
    /// argument's text did not end it; if the call then does not read as one, that first
    /// `</function>` ends it after all, and the text after it is read on.
    fn end_bare(&mut self, events: &mut Vec<TokenEvent>, at: usize, len: usize) {
        let closed_by_func = &self.held[at..at + len] == FUNC_CLOSE;
        let func_close = if closed_by_func { FUNC_CLOSE } else { "" };
        let mut body = format!("{FUNC_OPEN}{}{func_close}", &self.held[..at]);
        let mut used = at + len;
        if self.read(&body).is_none()
            && let Some(k) = self.held[..at].find(FUNC_CLOSE)
        {
            body = format!("{FUNC_OPEN}{}{FUNC_CLOSE}", &self.held[..k]);
            used = k + FUNC_CLOSE.len();
        }
        self.held.drain(..used);
        self.inside = false;
        self.bare = false;
        self.block(events, &body);
    }

    /// What a block's `body` (between its tags) reads as, and the byte the call starts at.
    /// A block opened again inside (a `<tool_call>` followed by `<function=`) is read from
    /// that last open tag first; then the whole body (so an argument's text may hold the
    /// tag); then from its last open tag of any kind.
    fn read(&self, body: &str) -> Option<(usize, (String, String))> {
        let parse = |from: usize| {
            (self.parse)(&body[from..], &self.tools, self.call_undeclared).map(|c| (from, c))
        };
        let reopened = (body.rmatch_indices(self.open))
            .map(|(i, _)| i + self.open.len())
            .find(|&i| body[i..].trim_start().starts_with(FUNC_OPEN));
        let last = body.rfind(self.open).map(|i| i + self.open.len());
        reopened
            .and_then(parse)
            .or_else(|| parse(0))
            .or_else(|| last.filter(|&l| Some(l) != reopened).and_then(parse))
    }

    /// One block's `body` (between the tags): a call ([`Self::read`]), or dropped with a
    /// warning. What came before a reopened block's open tag is dropped.
    fn block(&mut self, events: &mut Vec<TokenEvent>, body: &str) {
        match self.read(body) {
            Some((from, (name, arguments))) => {
                if from > 0 {
                    tracing::warn!(
                        raw = %format!("{}{}", self.open, &body[..from - self.open.len()]),
                        "tool call: dropped a block opened again before it closed"
                    );
                }
                self.had_calls = true;
                events.push(TokenEvent::ToolCall(ToolCall {
                    id: call_id(),
                    name,
                    arguments,
                }));
            }
            None => {
                tracing::warn!(
                    raw = %format!("{}{body}{}", self.open, self.close),
                    "tool call: dropped a block that does not parse as a call to a declared tool"
                );
                if !self.call_undeclared
                    && let Some(answer) = undeclared_answer(body, &self.tools)
                {
                    self.answers.push(answer);
                }
            }
        }
        self.trim_leading = true;
    }
}

/// The answer in a block `body` that calls a function the request did not declare (Fara1.5
/// answering through a made-up `answer`, `assistant` or `ai_response` tool): its longest
/// parameter value, else its text up to the next tag. `None` for a declared function, a
/// body that is not a `<function=` call, or no text.
fn undeclared_answer(body: &str, tools: &[Tool]) -> Option<String> {
    let rest = body.trim_start().strip_prefix(FUNC_OPEN)?;
    let end = rest.find('>')?;
    if known(tools, rest[..end].trim()) {
        return None;
    }
    let rest = &rest[end + 1..];
    let mut values: Vec<&str> = Vec::new();
    let mut from = rest;
    while let Some(at) = from.find("<parameter=") {
        let after = &from[at..];
        let Some(gt) = after.find('>') else {
            break;
        };
        let value = &after[gt + 1..];
        // A value left unclosed (no `</parameter>` before the next `<parameter=`) ends at the
        // next structural tag, not at the body's end, so its call's closing tags never reach
        // the reply.
        let close = value.find("</parameter>");
        let stop = match close {
            Some(c) if value[..c].find("<parameter=").is_none() => c,
            _ => [
                "<parameter=",
                "</function>",
                "<function=",
                "</tool_call>",
                "<tool_call>",
            ]
            .iter()
            .filter_map(|t| value.find(t))
            .min()
            .unwrap_or(value.len()),
        };
        values.push(value[..stop].trim());
        from = &value[stop..];
    }
    let answer = match values.into_iter().max_by_key(|v| v.len()) {
        Some(v) => v,
        // Text up to the next tag (`</answer>`, `</parameter>`, `<tool_call>`, ...).
        None => {
            let b = rest.as_bytes();
            let stop = (0..b.len())
                .find(|&i| {
                    b[i] == b'<'
                        && b.get(i + 1)
                            .is_some_and(|c| *c == b'/' || c.is_ascii_alphabetic())
                })
                .unwrap_or(b.len());
            rest[..stop].trim()
        }
    };
    // A lone lowercase word (`stop`, `reply`, `direct`) is an action name, not an answer.
    let keyword = answer.bytes().all(|c| c.is_ascii_lowercase() || c == b'_');
    (!keyword).then(|| answer.to_string())
}

/// Where `tag` first starts in `text` (a call's text after its open tag) as markup: not
/// inside a parameter's value (from `<parameter=KEY>` to its `</parameter>`, or to the end
/// while either is missing) and not inside a JSON string (a `"` within braces).
fn markup_find(text: &str, tag: &str) -> Option<usize> {
    const PARAM: &[u8] = b"<parameter=";
    const PARAM_END: &[u8] = b"</parameter>";
    let find = |h: &[u8], n: &[u8]| h.windows(n.len()).position(|w| w == n);
    let b = text.as_bytes();
    let (mut i, mut depth) = (0, 0usize);
    while i < b.len() {
        let rest = &b[i..];
        if rest.starts_with(tag.as_bytes()) {
            return Some(i);
        }
        if rest.starts_with(PARAM) {
            let key = i + PARAM.len();
            let value = key + b[key..].iter().position(|&c| c == b'>')? + 1;
            i = value + find(&b[value..], PARAM_END)? + PARAM_END.len();
            continue;
        }
        match b[i] {
            b'{' => depth += 1,
            b'}' => depth = depth.saturating_sub(1),
            b'"' if depth > 0 => {
                i += 1;
                while b.get(i) != Some(&b'"') {
                    i += if b.get(i)? == &b'\\' { 2 } else { 1 };
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// [`parse_qwen3_coder`], else a JSON object as the arguments after `<function=NAME>` (up to
/// `</function>`, which may be missing), else a Hermes body. One trailing extra `}` is
/// tolerated in the JSON.
pub(super) fn parse_qwen3_coder_lenient(
    body: &str,
    tools: &[Tool],
    call_undeclared: bool,
) -> Option<(String, String)> {
    if let Some(call) = parse_qwen3_coder(body, tools, call_undeclared) {
        return Some(call);
    }
    let body = body.trim();
    let declared = |name: &str| !name.is_empty() && (known(tools, name) || call_undeclared);
    if body.starts_with('{') {
        let Value::Object(obj) = json_lenient(body)? else {
            return None;
        };
        let name = obj.get("name")?.as_str()?.to_string();
        if !declared(&name) {
            return None;
        }
        let arguments = match obj.get("arguments").or_else(|| obj.get("parameters")) {
            None => Value::Object(Map::new()),
            Some(Value::String(s)) => json_lenient(s)?,
            Some(v) => v.clone(),
        };
        if !arguments.is_object() {
            return None;
        }
        return Some((name, serde_json::to_string(&arguments).ok()?));
    }
    let rest = body.strip_prefix(FUNC_OPEN)?;
    let end = rest.find('>')?;
    let name = rest[..end].trim().to_string();
    if !declared(&name) {
        return None;
    }
    let inner = rest[end + 1..].trim();
    let inner = inner.strip_suffix(FUNC_CLOSE).unwrap_or(inner).trim_end();
    if !inner.starts_with('{') {
        return None;
    }
    let args = json_lenient(inner)?;
    if !args.is_object() {
        return None;
    }
    Some((name, serde_json::to_string(&args).ok()?))
}

/// One JSON value making up all of `s` but for one optional trailing extra `}`.
fn json_lenient(s: &str) -> Option<Value> {
    let mut values = serde_json::Deserializer::from_str(s).into_iter::<Value>();
    let value = values.next()?.ok()?;
    let tail = s[values.byte_offset()..].trim();
    (tail.is_empty() || tail == "}").then_some(value)
}

#[cfg(test)]
mod tests;
