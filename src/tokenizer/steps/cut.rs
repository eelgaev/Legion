//! Where the text is cut into words: a `pre_tokenizer`'s steps.

use std::borrow::Cow;

use fancy_regex::Regex;
use serde_json::Value as Json;

use super::change::byte_letters;
use super::{compile, kind, list, on, onig, refuse, text};

/// GPT-2's split, what `ByteLevel` applies with `use_regex`.
const RE_GPT2: &str = r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// What becomes of the matches of an expression.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Keep {
    /// A piece each, like the text between two.
    Isolated,
    /// Gone.
    Removed,
    /// Matches side by side are one piece.
    Contiguous,
    /// Part of the piece before.
    WithPrevious,
    /// Part of the piece behind.
    WithNext,
}

#[derive(Debug)]
enum Op {
    /// `true`: what is between the matches counts as them.
    Cut(Regex, Keep, bool),
    Replace(String, String),
    /// Put in front of every piece that doesn't start with it; `true`: only of one that starts
    /// with the text's first character.
    Lead(String, bool),
    Bytes,
}

#[derive(Debug, Default)]
pub(super) struct Cuts(Vec<Op>);

/// A text and its words.
pub(super) struct Words<'t> {
    pub(super) text: Cow<'t, str>,
    pub(super) at: Vec<(usize, usize)>,
    /// The vocabulary spells these words' bytes as GPT-2's letters.
    pub(super) bytes: bool,
}

fn keep(p: &Json) -> Result<Keep, String> {
    Ok(match p.get("behavior").and_then(Json::as_str) {
        None | Some("Isolated") => Keep::Isolated,
        Some("Removed") => Keep::Removed,
        Some("Contiguous") => Keep::Contiguous,
        Some("MergedWithPrevious") => Keep::WithPrevious,
        Some("MergedWithNext") => Keep::WithNext,
        Some(o) => return refuse(format!("a `{}` of kind {o}", kind(p))),
    })
}

impl Cuts {
    pub(super) fn read(j: Option<&Json>) -> Result<Self, String> {
        let mut ops = Vec::new();
        for p in list(j, "pretokenizers") {
            one(p, &mut ops)?;
        }
        Ok(Cuts(ops))
    }

    /// The words of `text`; `front`: how many bytes at its start are what became of the first
    /// character of the whole text.
    pub(super) fn words<'t>(&self, text: Cow<'t, str>, front: usize) -> Vec<Words<'t>> {
        let mut out = Vec::new();
        run(&self.0, text, front, &mut out);
        out
    }
}

fn one(p: &Json, ops: &mut Vec<Op>) -> Result<(), String> {
    let mut cut = |re: &str, keep, invert| -> Result<(), String> {
        ops.push(Op::Cut(compile(re)?, keep, invert));
        Ok(())
    };
    match kind(p) {
        "Split" => {
            let re = match (p.pointer("/pattern/Regex"), p.pointer("/pattern/String")) {
                (Some(Json::String(re)), _) => onig(re)?,
                (_, Some(Json::String(s))) => fancy_regex::escape(s).into_owned(),
                _ => return refuse("a `Split` without a pattern"),
            };
            cut(&re, keep(p)?, on(p, "invert", false))?;
        }
        "Digits" if on(p, "individual_digits", false) => cut(r"\p{N}", Keep::Isolated, false)?,
        "Digits" => cut(r"\p{N}+", Keep::Isolated, false)?,
        // Unicode's punctuation and all of ASCII's, which has signs like `+` as well.
        "Punctuation" => cut(PUNCTUATION, keep(p)?, false)?,
        "Whitespace" => cut(r"\w+|[^\w\s]+", Keep::Removed, true)?,
        "WhitespaceSplit" => cut(r"\s", Keep::Removed, false)?,
        "BertPreTokenizer" => {
            cut(r"\s", Keep::Removed, false)?;
            cut(PUNCTUATION, Keep::Isolated, false)?;
        }
        "CharDelimiterSplit" => {
            let at = text(p, "delimiter")?;
            cut(&fancy_regex::escape(&at), Keep::Removed, false)?;
        }
        "ByteLevel" => {
            let regex = on(p, "use_regex", true);
            if on(p, "add_prefix_space", true) {
                ops.push(Op::Lead(" ".into(), false));
            }
            if regex {
                ops.push(Op::Cut(compile(RE_GPT2)?, Keep::Isolated, false));
            }
            ops.push(Op::Bytes);
        }
        "Metaspace" => {
            let mark = text(p, "replacement")?;
            let split = on(p, "split", true);
            ops.push(Op::Replace(" ".into(), mark.clone()));
            match p.get("prepend_scheme").and_then(Json::as_str) {
                Some("never") => {}
                Some("first") => ops.push(Op::Lead(mark.clone(), true)),
                Some("always") => ops.push(Op::Lead(mark.clone(), false)),
                // Files older than the scheme.
                None if on(p, "add_prefix_space", true) => ops.push(Op::Lead(mark.clone(), false)),
                None => {}
                Some(o) => return refuse(format!("a `Metaspace` that prepends `{o}`")),
            }
            if split {
                let re = compile(&fancy_regex::escape(&mark))?;
                ops.push(Op::Cut(re, Keep::WithNext, false));
            }
        }
        o => return refuse(format!("a `{o}` pre-tokenizer")),
    }
    Ok(())
}

/// With the characters the library's tables know, those of Unicode 8.
const PUNCTUATION: &str = r"[[\p{P}\x{166D}\x{111C9}&&\p{age:8.0}]$+<=>^`|~]";

fn run<'t>(ops: &[Op], mut text: Cow<'t, str>, mut front: usize, out: &mut Vec<Words<'t>>) {
    if text.is_empty() {
        return;
    }
    let mut at = vec![(0, text.len())];
    let mut whole = true;
    for (i, op) in ops.iter().enumerate() {
        match op {
            Op::Cut(re, keep, invert) => {
                let mut next = Vec::with_capacity(at.len() * 2);
                for (s, e) in at {
                    cut(re, *keep, *invert, &text, s, e, &mut next);
                }
                at = next;
                whole = false;
            }
            Op::Bytes if i + 1 == ops.len() => {
                return out.push(Words {
                    text,
                    at,
                    bytes: true,
                });
            }
            _ if whole => {
                if let Some(new) = change(op, &text, front > 0) {
                    front = ahead(op, &text, front);
                    text = Cow::Owned(new);
                }
                at = vec![(0, text.len())];
            }
            // Every piece is a text of its own from here on.
            _ => {
                for (s, e) in at {
                    run(
                        &ops[i..],
                        Cow::Owned(text[s..e].into()),
                        front.saturating_sub(s),
                        out,
                    );
                }
                return;
            }
        }
    }
    out.push(Words {
        text,
        at,
        bytes: false,
    });
}

fn change(op: &Op, t: &str, start: bool) -> Option<String> {
    match op {
        Op::Replace(a, b) => t.contains(a.as_str()).then(|| t.replace(a.as_str(), b)),
        Op::Lead(p, once) => (!t.is_empty() && (start || !once) && !t.starts_with(p.as_str()))
            .then(|| format!("{p}{t}")),
        Op::Bytes => Some(byte_letters(t)),
        Op::Cut(..) => None,
    }
}

/// [`run`]'s `front` after [`change`].
fn ahead(op: &Op, t: &str, front: usize) -> usize {
    let head = &t[..front.min(t.len())];
    match op {
        _ if front == 0 => 0,
        Op::Replace(a, b) => head.replace(a.as_str(), b).len(),
        Op::Lead(p, _) => p.len() + front,
        Op::Bytes => byte_letters(head).len(),
        Op::Cut(..) => front,
    }
}

/// Cuts `text[start..end]`, on its own: look-arounds see its ends as the text's.
fn cut(
    re: &Regex,
    keep: Keep,
    invert: bool,
    text: &str,
    start: usize,
    end: usize,
    out: &mut Vec<(usize, usize)>,
) {
    let from = out.len();
    // Whether the last piece was a match, and one may still go to it.
    let mut last = None;
    let mut put = |s: usize, e: usize, hit: bool| {
        if s == e {
            return;
        }
        let join = match keep {
            Keep::Removed if hit => return,
            Keep::Isolated | Keep::Removed => false,
            Keep::Contiguous => last == Some(hit),
            Keep::WithPrevious => hit && last == Some(false),
            Keep::WithNext => !hit && last == Some(true),
        };
        last = Some(hit);
        match out.last_mut().filter(|_| join) {
            Some(p) => p.1 = e,
            None => out.push((s, e)),
        }
    };
    let mut pos = start;
    for m in re.find_iter(&text[start..end]) {
        // A backtracking limit: the rest of the piece stays whole.
        let Ok(m) = m else { break };
        let (s, e) = (start + m.start(), start + m.end());
        put(pos, s, invert);
        put(s, e, !invert);
        pos = e;
    }
    put(pos, end, invert);
    debug_assert!(out[from..].iter().all(|(s, e)| s < e));
}
