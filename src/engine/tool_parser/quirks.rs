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
//! - takes a block opened again before it closed from its last `<tool_call>`;
//! - reads a bare `<function=NAME>...</function>` (no `<tool_call>`) as a call;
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
    /// The quirks of the model named `names` (a GGUF's `general.name` and `general.basename`,
    /// the checkpoint file's or directory's name): Fara1.5's lenient calls for a name that
    /// starts with `Fara` (any case); none for any other model. Fara1.5 has Qwen3.5-4B's
    /// architecture and chat template, so only its name tells them apart.
    pub fn for_model<'a>(names: impl IntoIterator<Item = Option<&'a str>>) -> Self {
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
        Self::for_model([
            gguf.get_str("general.name").as_deref(),
            gguf.get_str("general.basename").as_deref(),
            file.as_deref(),
        ])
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
                // A bare `<function=` block ends at `</function>` or the block's close.
                let end = if self.bare {
                    [FUNC_CLOSE, self.close]
                        .iter()
                        .filter_map(|t| self.held.find(t).map(|at| (at, t.len())))
                        .min()
                } else {
                    self.held.find(self.close).map(|at| (at, self.close.len()))
                };
                let Some((at, len)) = end else {
                    return events;
                };
                let mut body: String = self.held[..at].to_string();
                let closed_by_func = self.bare && &self.held[at..at + len] == FUNC_CLOSE;
                self.held.drain(..at + len);
                self.inside = false;
                if std::mem::take(&mut self.bare) {
                    body.insert_str(0, FUNC_OPEN);
                    if closed_by_func {
                        body.push_str(FUNC_CLOSE);
                    }
                }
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
        let mut events = Vec::new();
        let rest = std::mem::take(&mut self.held);
        if std::mem::take(&mut self.inside) {
            // Unterminated: a call if it reads as one (the model ended before its close).
            let body = if std::mem::take(&mut self.bare) {
                format!("{FUNC_OPEN}{rest}")
            } else {
                rest
            };
            self.block(&mut events, &body);
        } else {
            self.emit_text(&mut events, rest);
        }
        events
    }

    /// One block's `body` (between the tags): a call, or dropped with a warning. A block
    /// opened again inside is read from its last open tag; what came before it is dropped.
    fn block(&mut self, events: &mut Vec<TokenEvent>, body: &str) {
        let body = match body.rfind(self.open) {
            Some(i) => {
                tracing::warn!(
                    raw = %format!("{}{}", self.open, &body[..i]),
                    "tool call: dropped a block opened again before it closed"
                );
                &body[i + self.open.len()..]
            }
            None => body,
        };
        match (self.parse)(body, &self.tools, self.call_undeclared) {
            Some((name, arguments)) => {
                self.had_calls = true;
                events.push(TokenEvent::ToolCall(ToolCall {
                    id: call_id(),
                    name,
                    arguments,
                }));
            }
            None => tracing::warn!(
                raw = %format!("{}{body}{}", self.open, self.close),
                "tool call: dropped a block that does not parse as a call to a declared tool"
            ),
        }
        self.trim_leading = true;
    }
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
