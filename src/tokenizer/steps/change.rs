//! Changes to the text between two added tokens, before it is cut: a `normalizer`'s steps.

use std::borrow::Cow;
use std::sync::OnceLock;

use fancy_regex::Regex;
use serde_json::Value as Json;
use unicode_normalization::char::is_combining_mark;
use unicode_normalization::{UnicodeNormalization, is_nfc, is_nfd, is_nfkc, is_nfkd};

use super::charsmap::Charsmap;
use super::{compile, kind, list, on, onig, refuse, text};
use crate::tokenizer::byte_to_char_table;

#[derive(Debug)]
pub(super) enum Change {
    Nfc,
    Nfd,
    /// Letters in another form, such as a wide or a joined one, become the plain ones as well.
    Nfkc,
    Nfkd,
    Lower,
    /// Every combining mark goes.
    Marks,
    /// White space at the start / the end goes.
    Trim(bool, bool),
    /// Control characters go, others that show nothing become a space.
    Quiet,
    Bert(Bert),
    Replace(String, String),
    ReplaceAll(Regex, String),
    /// Put in front of a text that is not empty.
    Prepend(String),
    /// A table of characters and what each becomes.
    Table(Charsmap),
    /// Every byte as GPT-2's letter for it.
    Bytes,
}

#[derive(Debug)]
pub(super) struct Bert {
    clean: bool,
    chinese: bool,
    marks: bool,
    lower: bool,
    other: Regex,
    nonspacing: Regex,
}

/// The steps of a `normalizer`.
pub(super) fn read(j: Option<&Json>) -> Result<Vec<Change>, String> {
    list(j, "normalizers").into_iter().map(one).collect()
}

fn one(n: &Json) -> Result<Change, String> {
    Ok(match kind(n) {
        "NFC" => Change::Nfc,
        "NFD" => Change::Nfd,
        "NFKC" => Change::Nfkc,
        "NFKD" => Change::Nfkd,
        "Lowercase" => Change::Lower,
        "StripAccents" => Change::Marks,
        "Strip" => Change::Trim(on(n, "strip_left", true), on(n, "strip_right", true)),
        "Nmt" => Change::Quiet,
        "Prepend" => Change::Prepend(text(n, "prepend")?),
        "ByteLevel" => Change::Bytes,
        "Precompiled" => {
            let map = text(n, "precompiled_charsmap")?;
            Change::Table(Charsmap::read(&map, on(n, "longest", false)).or_else(refuse)?)
        }
        "Replace" => {
            let to = text(n, "content")?;
            match (n.pointer("/pattern/String"), n.pointer("/pattern/Regex")) {
                (Some(Json::String(from)), _) => Change::Replace(from.clone(), to),
                (_, Some(Json::String(re))) => Change::ReplaceAll(compile(&onig(re)?)?, to),
                _ => return refuse("a `Replace` normalizer without a pattern"),
            }
        }
        "BertNormalizer" => {
            let lower = on(n, "lowercase", true);
            Change::Bert(Bert {
                clean: on(n, "clean_text", true),
                chinese: on(n, "handle_chinese_chars", true),
                marks: on(n, "strip_accents", lower),
                lower,
                other: compile(r"[\p{Cc}\p{Cf}\p{Co}&&\p{age:8.0}&&[^\t\n\r]]|\x{fffd}")?,
                nonspacing: compile(r"[\p{Mn}&&\p{age:8.0}]")?,
            })
        }
        o => return refuse(format!("a `{o}` normalizer")),
    })
}

/// `text` after all of `changes`.
pub(super) fn apply<'t>(changes: &[Change], text: &'t str) -> Cow<'t, str> {
    apply_from(changes, text, 0).0
}

/// [`apply`], and how many bytes at its start came from the first `front` bytes of `text`.
/// "In front of the text's first word" goes by that place, not by what is first in the end: where
/// a change drops the text's first character, no word is its first one.
pub(super) fn apply_from<'t>(
    changes: &[Change],
    text: &'t str,
    mut front: usize,
) -> (Cow<'t, str>, usize) {
    let mut t = Cow::Borrowed(text);
    for c in changes {
        if let Some(new) = c.of(&t) {
            if front > 0 {
                front = c.front(&t, &new, front).min(new.len());
            }
            t = Cow::Owned(new);
        }
    }
    (t, front)
}

impl Change {
    /// What `t` becomes; `None`: it stays.
    fn of(&self, t: &str) -> Option<String> {
        // A form by the library's tables, which know no newer characters: each of those stands
        // for itself, and nothing moves or joins across it.
        let form = |same: fn(&str) -> bool, new: fn(&str) -> String| {
            (!same(t)).then(|| {
                let mut out = String::with_capacity(t.len());
                for part in t.split_inclusive(is_new) {
                    let end = part.trim_end_matches(is_new).len();
                    out.push_str(&new(&part[..end]));
                    out.push_str(&part[end..]);
                }
                out
            })
        };
        let changed = |new: Cow<str>| match new {
            Cow::Owned(s) => Some(s),
            Cow::Borrowed(_) => None,
        };
        match self {
            Change::Nfc => form(is_nfc, |t| t.nfc().collect()),
            Change::Nfd => form(is_nfd, |t| t.nfd().collect()),
            Change::Nfkc => form(is_nfkc, |t| t.nfkc().collect()),
            Change::Nfkd => form(is_nfkd, |t| t.nfkd().collect()),
            Change::Lower => Some(lower(t)),
            Change::Marks => {
                // The last two are no marks any more.
                let gone = |c: char| {
                    is_combining_mark(c) && !is_new(c) && c != '\u{111C9}'
                        || matches!(c, '\u{1CF2}' | '\u{1CF3}')
                };
                Some(t.chars().filter(|c| !gone(*c)).collect())
            }
            Change::Trim(left, right) => {
                let t = if *left { t.trim_start() } else { t };
                Some(if *right { t.trim_end() } else { t }.to_string())
            }
            Change::Quiet => Some(t.chars().filter_map(quiet).collect()),
            Change::Bert(b) => Some(b.of(t)),
            Change::Replace(a, b) => t.contains(a.as_str()).then(|| t.replace(a.as_str(), b)),
            Change::ReplaceAll(re, b) => {
                changed(re.replace_all(t, fancy_regex::NoExpand(b.as_str())))
            }
            Change::Prepend(p) => (!t.is_empty()).then(|| format!("{p}{t}")),
            Change::Table(map) => map.of(t),
            Change::Bytes => Some(byte_letters(t)),
        }
    }
}

impl Change {
    /// How many bytes at the start of `new`, which [`Self::of`] made of `t`, are what became of
    /// the first `front` bytes of `t`, as the library counts it.
    fn front(&self, t: &str, new: &str, front: usize) -> usize {
        let head = &t[..front];
        let head = self.of(head).unwrap_or_else(|| head.to_string());
        // A mark behind may join a letter: characters are counted, not bytes.
        let chars = |n: usize| new.chars().take(n).map(char::len_utf8).sum();
        match self {
            Change::Nfc | Change::Nfd | Change::Nfkd => chars(head.chars().count()),
            // Where a letter became several and a mark joins a later one, that is not the front.
            Change::Nfkc => {
                let same = new.chars().zip(head.chars()).take_while(|(a, b)| a == b);
                chars(same.count().max(1))
            }
            Change::Trim(left, _) => {
                let gone = if *left {
                    t.len() - t.trim_start().len()
                } else {
                    0
                };
                front.saturating_sub(gone)
            }
            Change::Prepend(p) => p.len() + front,
            Change::Replace(a, b) => {
                let all = t.match_indices(a.as_str()).map(|(s, m)| (s, s + m.len()));
                replaced(t, all, b.len(), front)
            }
            Change::ReplaceAll(re, b) => {
                let all = re.find_iter(t).map_while(Result::ok);
                replaced(t, all.map(|m| (m.start(), m.end())), b.len(), front)
            }
            // What the table drops at the start, the library takes for the character behind it.
            Change::Table(map) if head.is_empty() || map.takes_marks(t) => chars(1),
            Change::Table(_) => chars(head.chars().count()),
            Change::Lower | Change::Marks | Change::Quiet | Change::Bert(_) | Change::Bytes => {
                head.len()
            }
        }
    }
}

/// [`Change::front`] where each of `matches` in `t` became `len` bytes. Those count as what the
/// match's last character was.
fn replaced(
    t: &str,
    matches: impl Iterator<Item = (usize, usize)>,
    len: usize,
    front: usize,
) -> usize {
    let (mut out, mut from) = (0, 0);
    for (s, e) in matches {
        if s >= front {
            break;
        }
        out += s - from;
        from = e;
        let last = t[s..e].char_indices().next_back().map_or(s, |(i, _)| s + i);
        if last >= front {
            return out;
        }
        out += len;
    }
    out + front.saturating_sub(from)
}

/// A character that came with Unicode 10 or later.
fn is_new(c: char) -> bool {
    static OLD: OnceLock<Regex> = OnceLock::new();
    let old = OLD.get_or_init(|| Regex::new(r"\p{age:9.0}").expect("a fixed expression"));
    // All of these are old.
    !c.is_ascii() && !old.is_match(c.encode_utf8(&mut [0; 4])).unwrap_or(true)
}

/// `t`'s bytes as GPT-2's letters.
pub(super) fn byte_letters(t: &str) -> String {
    let table = byte_to_char_table();
    t.bytes().map(|b| table[b as usize]).collect()
}

/// Letter by letter: no rule looks at a letter's neighbours.
fn lower(t: &str) -> String {
    t.chars().flat_map(char::to_lowercase).collect()
}

/// sentencepiece's rule for text of translation models.
fn quiet(c: char) -> Option<char> {
    match c as u32 {
        0x01..=0x08 | 0x0B | 0x0E..=0x1F | 0x7F | 0x8F | 0x9F => None,
        0x09 | 0x0A | 0x0C | 0x0D | 0x1680 | 0x200B..=0x200F | 0x2028 | 0x2029 | 0x2581 => {
            Some(' ')
        }
        0xFEFF | 0xFFFD => Some(' '),
        _ => Some(c),
    }
}

impl Bert {
    fn of(&self, t: &str) -> String {
        let mut t = t.to_string();
        if self.clean {
            t = self.other.replace_all(&t, "").into_owned();
            t = t
                .chars()
                .map(|c| if c.is_whitespace() { ' ' } else { c })
                .collect();
        }
        if self.chinese {
            let mut out = String::with_capacity(t.len());
            for c in t.chars() {
                if ideograph(c) {
                    out.extend([' ', c, ' ']);
                } else {
                    out.push(c);
                }
            }
            t = out;
        }
        if self.marks {
            let nfd: String = t.nfd().collect();
            t = self.nonspacing.replace_all(&nfd, "").into_owned();
        }
        if self.lower { lower(&t) } else { t }
    }
}

/// BERT's Chinese characters.
fn ideograph(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F | 0x2B920..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}
