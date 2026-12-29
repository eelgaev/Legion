//! From tokens back to text: a `decoder`'s steps.

use std::collections::HashMap;

use serde_json::Value as Json;

use super::{compile, kind, list, onig, refuse, text};
use crate::tokenizer::{byte_to_char_table, parse_byte_token};

#[derive(Debug)]
enum Op {
    Replace(String, String),
    /// Every match of an expression in one token.
    ReplaceAll(fancy_regex::Regex, String),
    /// `<0xXX>` is a byte.
    Fallback,
    /// GPT-2's letters are bytes, if all of the token's are such letters.
    Letters(HashMap<char, u8>),
    /// Up to so many of this character at the token's start / end go.
    Strip(char, usize, usize),
    /// A word of its own gets a space in front unless it is the text's first; this prefix marks a
    /// word's later pieces and goes. With `true` some spaces before punctuation go too.
    Words(String, bool),
}

/// What a `WordPiece` decoder writes for each of these.
const TIDY: [(&str, &str); 11] = [
    (" .", "."),
    (" ?", "?"),
    (" !", "!"),
    (" ,", ","),
    (" ' ", "'"),
    (" n't", "n't"),
    (" 'm", "'m"),
    (" do not", " don't"),
    (" 's", "'s"),
    (" 've", "'ve"),
    (" 're", "'re"),
];

/// What each token writes, and what the whole text loses.
#[derive(Debug, Default)]
pub(super) struct Decoder {
    ops: Vec<Op>,
    /// Up to so many of this character at the text's start go.
    pub(super) start: Option<(char, usize)>,
    /// ... and at its end.
    pub(super) end: Option<(char, usize)>,
    /// Characters of the finished text and what each becomes.
    pub(super) late: Vec<(char, String)>,
    /// The text's first token writes nothing for this mark.
    first: Option<String>,
}

impl Decoder {
    pub(super) fn read(j: Option<&Json>) -> Result<Self, String> {
        let mut d = Decoder::default();
        let steps = list(j, "decoders");
        if steps.is_empty() {
            // Without one every token is a word.
            return Ok(Decoder {
                end: Some((' ', 1)),
                ops: vec![Op::Replace(String::new(), " ".into())],
                ..Decoder::default()
            });
        }
        let mut fused = false;
        for s in steps {
            let late = || refuse(format!("a `{}` decoder behind `Fuse`", kind(s)));
            match kind(s) {
                "Fuse" => fused = true,
                "Strip" => {
                    let c = text(s, "content")?.chars().next().unwrap_or(' ');
                    let n = |k: &str| s.get(k).and_then(Json::as_u64).unwrap_or(0) as usize;
                    let (a, z) = (n("start"), n("stop"));
                    if fused {
                        d.start = (a > 0).then_some((c, a));
                        d.end = (z > 0).then_some((c, z));
                    } else {
                        d.ops.push(Op::Strip(c, a, z));
                    }
                }
                "Replace" if fused && at_start(s).is_some() => {
                    if d.start.is_some() || !text(s, "content")?.is_empty() {
                        return late();
                    }
                    d.start = at_start(s).map(|c| (c, 1));
                }
                "Replace" if fused => {
                    let from = s.pointer("/pattern/String").and_then(Json::as_str);
                    let mut from = from.unwrap_or_default().chars();
                    match (from.next(), from.next()) {
                        (Some(c), None) if d.start.is_none() && d.end.is_none() => {
                            d.late.push((c, text(s, "content")?));
                        }
                        // More than one character may come in two parts.
                        _ => return late(),
                    }
                }
                _ if fused => return late(),
                "Replace" => match s.pointer("/pattern/String").and_then(Json::as_str) {
                    Some(from) => d.ops.push(Op::Replace(from.into(), text(s, "content")?)),
                    None => match s.pointer("/pattern/Regex").and_then(Json::as_str) {
                        Some(re) => {
                            let re = compile(&onig(re)?)?;
                            d.ops.push(Op::ReplaceAll(re, text(s, "content")?));
                        }
                        None => return refuse("a `Replace` decoder without a pattern"),
                    },
                },
                "ByteFallback" => d.ops.push(Op::Fallback),
                "ByteLevel" => {
                    let table = byte_to_char_table();
                    let back = table.iter().enumerate().map(|(b, &c)| (c, b as u8));
                    d.ops.push(Op::Letters(back.collect()));
                }
                "Metaspace" => {
                    let mark = text(s, "replacement")?;
                    let never = s.get("prepend_scheme").and_then(Json::as_str) == Some("never")
                        || s.get("prepend_scheme").is_none()
                            && s.get("add_prefix_space").and_then(Json::as_bool) == Some(false);
                    if !never {
                        d.first = Some(mark.clone());
                    }
                    d.ops.push(Op::Replace(mark, " ".into()));
                }
                "BPEDecoder" => {
                    d.ops.push(Op::Replace(text(s, "suffix")?, " ".into()));
                    d.end = Some((' ', 1));
                }
                "WordPiece" => {
                    let tidy = s.get("cleanup").and_then(Json::as_bool).unwrap_or(true);
                    d.ops.push(Op::Words(text(s, "prefix")?, tidy));
                }
                o => return refuse(format!("a `{o}` decoder")),
            }
        }
        Ok(d)
    }

    /// The bytes token `t` writes.
    pub(super) fn piece(&self, t: &str) -> Vec<u8> {
        self.run(t, false)
    }

    fn run(&self, t: &str, first: bool) -> Vec<u8> {
        let mut t = t.to_string();
        for op in &self.ops {
            match op {
                Op::Replace(a, b) if a.is_empty() => t.push_str(b),
                Op::Replace(a, b) => t = t.replace(a.as_str(), b),
                Op::ReplaceAll(re, b) => {
                    t = re.replace_all(&t, fancy_regex::NoExpand(b)).into_owned();
                }
                Op::Fallback => {
                    if let Some(b) = parse_byte_token(&t) {
                        return vec![b];
                    }
                }
                Op::Letters(back) => {
                    if let Some(b) = t.chars().map(|c| back.get(&c).copied()).collect() {
                        return b;
                    }
                }
                Op::Strip(c, a, z) => {
                    let (from, to) = stripped(&t, Some((*c, *a)), Some((*c, *z)));
                    t = t[from..to].to_string();
                }
                Op::Words(prefix, tidy) => {
                    if !first {
                        t = match t.strip_prefix(prefix.as_str()) {
                            Some(rest) => rest.to_string(),
                            None => format!(" {t}"),
                        };
                    }
                    if *tidy {
                        t = TIDY.iter().fold(t, |t, (a, b)| t.replace(a, b));
                    }
                }
            }
        }
        t.into_bytes()
    }

    /// The bytes token `t` writes as a text's first one, where that differs.
    pub(super) fn first(&self, t: &str) -> Option<Vec<u8>> {
        if let Some(mark) = self.first.as_deref() {
            return Some(self.run(&t.replace(mark, ""), true));
        }
        let words = self.ops.iter().any(|op| matches!(op, Op::Words(..)));
        words.then(|| self.run(t, true))
    }
}

/// The character a `Replace` finds only as the whole text's first one, by an expression that says
/// so: the start of a line that no line end is in front of, or the start of the text.
fn at_start(s: &Json) -> Option<char> {
    let re = s.pointer("/pattern/Regex")?.as_str()?;
    let c = (re.strip_prefix(r"(?<!\n)^")).or_else(|| re.strip_prefix(r"\A"))?;
    let mut c = c.chars();
    match (c.next(), c.next()) {
        (Some(x), None) if x == ' ' || x.is_alphanumeric() || x == '▁' => Some(x),
        _ => None,
    }
}

/// The range of `t` without up to so many of a character at each end.
pub(super) fn stripped(
    t: &str,
    start: Option<(char, usize)>,
    end: Option<(char, usize)>,
) -> (usize, usize) {
    let count = |mut it: Box<dyn Iterator<Item = char> + '_>, what: Option<(char, usize)>| {
        let Some((c, n)) = what else { return 0 };
        let mut k = 0;
        while k < n && it.next() == Some(c) {
            k += 1;
        }
        k * c.len_utf8()
    };
    let from = count(Box::new(t.chars()), start);
    let to = t.len() - count(Box::new(t[from..].chars().rev()), end);
    (from, to)
}
