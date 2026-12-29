//! Added tokens: texts that are one token wherever they stand, found before anything else.

use std::collections::HashMap;

use serde_json::Value as Json;

use super::change::{Change, apply};
use super::on;

#[derive(Debug)]
struct Token {
    id: u32,
    text: String,
    special: bool,
    word: bool,
    left: bool,
    right: bool,
}

/// Tokens by their first byte, the longest first.
#[derive(Debug, Default)]
struct Set(HashMap<u8, Vec<Token>>);

#[derive(Debug, Default)]
pub(super) struct Added {
    /// Found in the text as it is.
    plain: Set,
    /// Found in the text once it is changed.
    changed: Set,
    /// What those of `changed` became, where that is another text: it is what they write.
    written: HashMap<u32, String>,
}

/// A part of the text, or an added token in it.
#[derive(Debug, PartialEq)]
pub(super) enum Part {
    Text(usize, usize),
    Token(u32),
}

impl Added {
    pub(super) fn read(tokens: &[Json], changes: &[Change]) -> Self {
        let mut all = Added::default();
        // A text that is there twice is its last token.
        let mut by_text: HashMap<&str, &Json> = HashMap::new();
        for t in tokens {
            if let Some(s) = t.get("content").and_then(Json::as_str) {
                by_text.insert(s, t);
            }
        }
        for (s, t) in by_text {
            let Some(id) = t.get("id").and_then(Json::as_u64) else {
                continue;
            };
            let special = on(t, "special", false);
            let late = on(t, "normalized", !special);
            let text = if late {
                apply(changes, s).into_owned()
            } else {
                s.to_string()
            };
            if text != s {
                all.written.insert(id as u32, text.clone());
            }
            let Some(&first) = text.as_bytes().first() else {
                continue;
            };
            let set = if late {
                &mut all.changed
            } else {
                &mut all.plain
            };
            set.0.entry(first).or_default().push(Token {
                id: id as u32,
                text,
                special,
                word: on(t, "single_word", false),
                left: on(t, "lstrip", false),
                right: on(t, "rstrip", false),
            });
        }
        for set in [&mut all.plain, &mut all.changed] {
            for v in set.0.values_mut() {
                v.sort_by_key(|t| (std::cmp::Reverse(t.text.len()), t.id));
            }
        }
        all
    }

    /// The text token `id` writes, if it is not the one its file says.
    pub(super) fn written(&self, id: u32) -> Option<&str> {
        self.written.get(&id).map(String::as_str)
    }

    /// The text of token `id` where it is found.
    pub(super) fn text(&self, id: u32) -> Option<&str> {
        (self
            .plain
            .0
            .values()
            .chain(self.changed.0.values())
            .flatten())
        .find(|t| t.id == id)
        .map(|t| t.text.as_str())
    }

    pub(super) fn plain(&self, text: &str, special: bool) -> Vec<Part> {
        self.plain.find(text, special)
    }

    pub(super) fn changed(&self, text: &str, special: bool) -> Vec<Part> {
        self.changed.find(text, special)
    }
}

impl Set {
    /// Cuts `text` at its tokens, from the left, the longest at each place. `special`: special
    /// tokens count, else their text is text.
    fn find(&self, text: &str, special: bool) -> Vec<Part> {
        let mut out = Vec::new();
        let (mut from, mut at) = (0, 0);
        let b = text.as_bytes();
        while at < b.len() && !self.0.is_empty() {
            let hit = (self.0.get(&b[at]).into_iter().flatten())
                .find(|t| b[at..].starts_with(t.text.as_bytes()));
            let Some(t) = hit else {
                at += 1;
                continue;
            };
            let (mut s, mut e) = (at, at + t.text.len());
            at = e;
            let inside = |c: Option<char>| c.is_some_and(is_word);
            if t.special && !special
                || t.word
                    && (inside(text[..s].chars().next_back()) || inside(text[e..].chars().next()))
            {
                continue;
            }
            if t.left {
                s = text[..s].trim_end().len().max(from);
            }
            if t.right {
                e = text.len() - text[e..].trim_start().len();
            }
            if from < s {
                out.push(Part::Text(from, s));
            }
            out.push(Part::Token(t.id));
            from = e;
            at = at.max(e);
        }
        if from < text.len() {
            out.push(Part::Text(from, text.len()));
        }
        out
    }
}

/// A character of a word (`\w`).
fn is_word(c: char) -> bool {
    use std::sync::OnceLock;
    static RE: OnceLock<fancy_regex::Regex> = OnceLock::new();
    let re = RE.get_or_init(|| fancy_regex::Regex::new(r"\w").expect("a fixed expression"));
    let mut buf = [0; 4];
    re.is_match(c.encode_utf8(&mut buf)).unwrap_or(false)
}
