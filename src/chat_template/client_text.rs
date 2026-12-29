//! Which part of a rendered chat the client sent (#1500). A chat template pastes messages, tools
//! and variables between control tokens like `<|im_start|>`; a client's text that spells one is
//! only text, and must not end its turn or open another.
//!
//! [`Markup::mark`] puts noncharacters around each spelling in the client's strings before the
//! render, so they go wherever the template takes the text (trimmed, JSON-escaped, split,
//! joined), and [`Markup::unmark`] takes them out of the render again, remembering where they
//! were. The tokenizer then reads the same text as before, except that no special token matches
//! at those places. A chat that spells no token gets no marks at all. The idea is HF
//! transformers' (Apache-2.0, `apply_chat_template(sanitize_control_tokens=True)`), as is which
//! tokens count: the control ones, and the user-defined ones the template writes.

use std::borrow::Cow;
use std::collections::HashSet;
use std::ops::Range;

use aho_corasick::{AhoCorasick, MatchKind};
use serde_json::Value as Json;

/// Before and after a spelled token.
const OPEN: char = '\u{FDD0}';
const CLOSE: char = '\u{FDD1}';
/// At the end of a text that is a part of a token, which what the template puts next to it could
/// complete.
const EDGE: char = '\u{FDD2}';
/// Before one of these four characters in the client's own text: that one is text, not a mark.
pub(super) const ESCAPE: char = '\u{FDD3}';

/// What the model itself writes inside a reply: read as tokens in an assistant message's
/// content, where clients send back `<think>` blocks and tool calls as they got them.
const REPLY_TAGS: [&str; 18] = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
    "[THINK]",
    "[/THINK]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "｜DSML｜",
];

/// Around a tool's result in a user message: a client that writes its own tool turns. Qwen's
/// templates look for the pair, and write it so themselves.
const RESULT_TAGS: (&str, &str) = ("<tool_response>", "</tool_response>");

/// Gemma 4's documented way to ask for thinking: the first thing in the system text.
const THINK_SWITCH: &str = "<|think|>";

pub(super) fn is_mark(c: char) -> bool {
    matches!(c, OPEN..=ESCAPE)
}

/// `text` as the client sent it, for sorting: marks at its start would move it.
pub(super) fn without_marks(text: &str) -> Cow<'_, str> {
    if !text.contains(is_mark) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            ESCAPE => out.extend(chars.next()),
            c if is_mark(c) => {}
            c => out.push(c),
        }
    }
    Cow::Owned(out)
}

/// Where a client's text stands in the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Place {
    System,
    User,
    /// An assistant message's content.
    Reply,
    /// Anything else: tools and their results, calls, reasoning, template variables.
    Other,
}

/// A rendered chat.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Rendered {
    pub text: String,
    /// Bytes of `text` no special token may touch, in order: tokens the client spelled. An empty
    /// range is a point none may span.
    pub plain: Vec<Range<usize>>,
}

impl Rendered {
    /// The text for looking for the template's tokens: U+FFFD stands for each one the client
    /// spelled, and at each point none may span.
    pub fn without_spelled(&self) -> Cow<'_, str> {
        if self.plain.is_empty() {
            return Cow::Borrowed(&self.text);
        }
        let mut out = String::with_capacity(self.text.len());
        let mut at = 0;
        for r in &self.plain {
            let before = &self.text[at..r.start];
            out.push_str(before);
            // A token's range follows the point its first mark left.
            if !before.is_empty() || !out.ends_with('\u{FFFD}') {
                out.push('\u{FFFD}');
            }
            at = r.end;
        }
        out.push_str(&self.text[at..]);
        Cow::Owned(out)
    }
}

/// The tokens only a template may write; none by default, and then nothing is marked.
#[derive(Default)]
pub struct Markup {
    find: Option<AhoCorasick>,
    /// By pattern of `find`: one of [`REPLY_TAGS`].
    reply: Vec<bool>,
    /// The tokens' beginnings and ends, of two characters or more.
    heads: HashSet<String>,
    tails: HashSet<String>,
    /// Bytes of the longest token.
    longest: usize,
}

impl Markup {
    pub fn new<'a>(tokens: impl IntoIterator<Item = &'a str>) -> Self {
        let tokens: Vec<&str> = tokens.into_iter().filter(|t| !t.is_empty()).collect();
        if tokens.is_empty() {
            return Self::default();
        }
        let (mut heads, mut tails) = (HashSet::new(), HashSet::new());
        for t in &tokens {
            let cuts: Vec<usize> = t.char_indices().map(|(i, _)| i).collect();
            let n = cuts.len();
            heads.extend((2..n).map(|k| t[..cuts[k]].to_owned()));
            tails.extend((2..n).map(|k| t[cuts[n - k]..].to_owned()));
        }
        Self {
            reply: tokens.iter().map(|t| REPLY_TAGS.contains(t)).collect(),
            longest: tokens.iter().map(|t| t.len()).max().unwrap_or(0),
            // Only a vocabulary of gigabytes would not build.
            find: AhoCorasick::builder()
                .match_kind(MatchKind::LeftmostLongest)
                .build(&tokens)
                .ok(),
            heads,
            tails,
        }
    }

    /// `text` with its marks.
    pub(super) fn mark<'a>(&self, text: &'a str, place: Place) -> Cow<'a, str> {
        let Some(find) = &self.find else {
            return Cow::Borrowed(text);
        };
        let mut marks: Vec<(usize, char)> = Vec::new();
        let within = inside_kept(text, place);
        let mut at = within.start;
        for m in find.find_iter(&text[within.clone()]) {
            let (start, end) = (within.start + m.start(), within.start + m.end());
            self.mark_edges(text, at..start, &mut marks);
            if place != Place::Reply || !self.reply[m.pattern().as_usize()] {
                marks.extend([(start, OPEN), (end, CLOSE)]);
            }
            at = end;
        }
        self.mark_edges(text, at..within.end, &mut marks);
        marks.extend(text.match_indices(is_mark).map(|(i, _)| (i, ESCAPE)));
        if marks.is_empty() {
            return Cow::Borrowed(text);
        }
        // Stable: an escape stays right before its character.
        marks.sort_by_key(|&(i, _)| i);
        let mut out = String::with_capacity(text.len() + marks.len() * OPEN.len_utf8());
        let mut at = 0;
        for (i, c) in marks {
            out.push_str(&text[at..i]);
            out.push(c);
            at = i;
        }
        out.push_str(&text[at..]);
        Cow::Owned(out)
    }

    /// Marks the ends of `text[range]`, which spells no token, where they are part of one. The
    /// template may trim it, so spaces around it do not count.
    fn mark_edges(&self, text: &str, range: Range<usize>, marks: &mut Vec<(usize, char)>) {
        let part = &text[range.clone()];
        let end = range.start + part.trim_end().len();
        let start = range.end - part.trim_start().len();
        if start >= end {
            return;
        }
        let part = &text[start..end];
        let lens = || 2..=part.len().min(self.longest);
        if lens().any(|n| part.get(..n).is_some_and(|p| self.tails.contains(p))) {
            marks.push((start, EDGE));
        }
        if lens().any(|n| (part.get(part.len() - n..)).is_some_and(|p| self.heads.contains(p))) {
            marks.push((end, EDGE));
        }
    }

    /// `v` with every string in it marked, keys too.
    pub(super) fn mark_json(&self, v: &Json) -> Json {
        let mark = |s: &str| self.mark(s, Place::Other).into_owned();
        match v {
            Json::String(s) => Json::String(mark(s)),
            Json::Array(a) => a.iter().map(|v| self.mark_json(v)).collect(),
            Json::Object(o) => Json::Object(
                o.iter()
                    .map(|(k, v)| (mark(k), self.mark_json(v)))
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    /// The render of marked strings without the marks, and where the client spelled a token.
    pub(super) fn unmark(&self, text: String) -> Rendered {
        let Some(find) = self.find.as_ref().filter(|_| text.contains(is_mark)) else {
            return Rendered {
                text,
                plain: Vec::new(),
            };
        };
        let mut out = String::with_capacity(text.len());
        let mut plain = Vec::new();
        let mut open = None;
        let mut rest = text.as_str();
        while let Some(i) = rest.find(is_mark) {
            out.push_str(&rest[..i]);
            let mut chars = rest[i..].chars();
            let mark = chars.next();
            let here = out.len();
            if mark == Some(ESCAPE)
                && let Some(c) = chars.clone().next().filter(|&c| is_mark(c))
            {
                out.push(c);
                chars.next();
                rest = chars.as_str();
                continue;
            }
            // Only a whole token: a template that splits at one leaves its marks alone around
            // text of its own. Those still end a piece of the client's text.
            let spelled = open.filter(|&o: &usize| {
                mark == Some(CLOSE)
                    && find
                        .find(&out[o..])
                        .is_some_and(|m| m.start() == 0 && m.end() == here - o)
            });
            plain.push(spelled.unwrap_or(here)..here);
            open = (mark == Some(OPEN)).then_some(here);
            rest = chars.as_str();
        }
        out.push_str(rest);
        Rendered { text: out, plain }
    }
}

/// The bytes of `text` between the tokens a client may write at its ends in this place.
fn inside_kept(text: &str, place: Place) -> Range<usize> {
    let trimmed = text.trim();
    let start = text.len() - text.trim_start().len();
    let end = start + trimmed.len();
    match place {
        Place::System if trimmed.starts_with(THINK_SWITCH) => {
            start + THINK_SWITCH.len()..text.len()
        }
        Place::User
            if trimmed.len() >= RESULT_TAGS.0.len() + RESULT_TAGS.1.len()
                && trimmed.starts_with(RESULT_TAGS.0)
                && trimmed.ends_with(RESULT_TAGS.1) =>
        {
            start + RESULT_TAGS.0.len()..end - RESULT_TAGS.1.len()
        }
        _ => 0..text.len(),
    }
}

#[cfg(test)]
mod tests;
