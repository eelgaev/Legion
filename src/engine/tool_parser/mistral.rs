//! Mistral's tool calls (mistral_common's v11+ format, NemoChonk's template): after the
//! reasoning (`[THINK]...[/THINK]`, which the reasoning parser takes out) and any text,
//!
//! ```text
//! [TOOL_CALLS]NAME[ARGS]{...json...}[TOOL_CALLS]NAME[ARGS]{...}
//! ```
//!
//! with no close tag: a call ends where its JSON arguments end. `[TOOL_CALLS]` and `[ARGS]` are
//! control tokens the detokenizer prints for this parser. As llama.cpp's `ministral3` parser
//! (MIT): text up to the first `[TOOL_CALLS]`, then the calls.

use serde_json::Value;

use super::{Tool, ToolCall, call_id, known};
use crate::engine::TokenEvent;
use crate::engine::reasoning::longest_suffix_prefix;

pub const TOOL_CALLS: &str = "[TOOL_CALLS]";
pub const ARGS: &str = "[ARGS]";
pub const THINK: &str = "[THINK]";
pub const END_THINK: &str = "[/THINK]";

/// The control tokens the detokenizer prints for the parsers.
pub const MARKUP: [&str; 4] = [THINK, END_THINK, TOOL_CALLS, ARGS];

#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    Text,
    /// After `[TOOL_CALLS]`: the name until `[ARGS]`.
    Name,
    /// After `[ARGS]`: the arguments of the call `name` (as written, untrimmed, so a fallback
    /// gives the text back unchanged) until their JSON ends.
    Args(String),
}

pub struct MistralParser {
    tools: Vec<Tool>,
    call_undeclared: bool,
    state: State,
    held: String,
    had_calls: bool,
    /// A call was just emitted: drop whitespace-only text until real text follows.
    trim_leading: bool,
}

impl MistralParser {
    pub fn new(tools: &[Tool], call_undeclared: bool) -> Self {
        Self {
            tools: tools.to_vec(),
            call_undeclared,
            state: State::Text,
            held: String::new(),
            had_calls: false,
            trim_leading: false,
        }
    }

    fn emit_text(&mut self, events: &mut Vec<TokenEvent>, text: String) {
        let text = if self.trim_leading {
            text.trim_start().to_string()
        } else {
            text
        };
        if text.is_empty() {
            return;
        }
        self.trim_leading = false;
        events.push(TokenEvent::Text(text));
    }

    /// The call `name` with the JSON object at the start of `args`, and the bytes it took:
    /// `Ok(None)` while the JSON may still complete, `Err` when it cannot be a call.
    fn call(&self, name: &str, args: &str, end: bool) -> Result<Option<(ToolCall, usize)>, ()> {
        let name = name.trim();
        let lead = args.len() - args.trim_start().len();
        let body = &args[lead..];
        if body.is_empty() {
            return if end { Err(()) } else { Ok(None) };
        }
        if !body.starts_with('{') {
            return Err(());
        }
        let mut it = serde_json::Deserializer::from_str(body).into_iter::<Value>();
        match it.next() {
            Some(Ok(v)) => {
                let used = lead + it.byte_offset();
                if name.is_empty() || (!known(&self.tools, name) && !self.call_undeclared) {
                    return Err(());
                }
                let arguments = serde_json::to_string(&v).map_err(|_| ())?;
                Ok(Some((
                    ToolCall {
                        id: call_id(),
                        name: name.to_string(),
                        arguments,
                    },
                    used,
                )))
            }
            Some(Err(e)) if e.is_eof() && !end => Ok(None),
            _ => Err(()),
        }
    }

    fn step(&mut self, end: bool) -> Vec<TokenEvent> {
        let mut events = Vec::new();
        loop {
            match self.state.clone() {
                State::Text => {
                    if let Some(at) = self.held.find(TOOL_CALLS) {
                        let before: String = self.held[..at].to_string();
                        self.held.drain(..at + TOOL_CALLS.len());
                        self.emit_text(&mut events, before);
                        self.state = State::Name;
                        continue;
                    }
                    let keep = if end {
                        0
                    } else {
                        longest_suffix_prefix(&self.held, TOOL_CALLS)
                    };
                    let out: String = self.held.drain(..self.held.len() - keep).collect();
                    self.emit_text(&mut events, out);
                    return events;
                }
                State::Name => {
                    let Some(at) = self.held.find(ARGS) else {
                        if end {
                            let rest = format!("{TOOL_CALLS}{}", std::mem::take(&mut self.held));
                            self.state = State::Text;
                            self.emit_text(&mut events, rest);
                        }
                        return events;
                    };
                    let name = self.held[..at].to_string();
                    self.held.drain(..at + ARGS.len());
                    self.state = State::Args(name);
                }
                State::Args(name) => match self.call(&name, &self.held, end) {
                    Ok(None) => return events,
                    Ok(Some((call, used))) => {
                        self.held.drain(..used);
                        self.had_calls = true;
                        self.trim_leading = true;
                        self.state = State::Text;
                        events.push(TokenEvent::ToolCall(call));
                    }
                    Err(()) => {
                        // Not a call: the markup and what followed it stay text.
                        let rest =
                            format!("{TOOL_CALLS}{name}{ARGS}{}", std::mem::take(&mut self.held));
                        self.state = State::Text;
                        self.trim_leading = false;
                        events.push(TokenEvent::Text(rest));
                        return events;
                    }
                },
            }
        }
    }
}

impl super::ToolParser for MistralParser {
    fn push(&mut self, piece: &str) -> Vec<TokenEvent> {
        self.held.push_str(piece);
        self.step(false)
    }

    fn finish(&mut self) -> Vec<TokenEvent> {
        self.step(true)
    }

    fn had_calls(&self) -> bool {
        self.had_calls
    }
}

#[cfg(test)]
mod tests;
