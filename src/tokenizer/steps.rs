//! A tokenizer that states its own steps: the checkpoint's `tokenizer.json`, read as it is
//! instead of picked by a `tokenizer.ggml.pre` name. A model loaded with `--form` takes this way
//! ([`crate::hf`]'s vocabulary writes [`STEPS_KEY`]).
//!
//! What the steps mean is the documented behaviour of the `tokenizers` library (Apache-2.0). A
//! step or a setting this file does not know is refused by name. Texts with the ids and the
//! text the original tokenizer gave for them can come along: a tokenizer that says otherwise for
//! one of them is refused too.

mod added;
mod change;
mod charsmap;
mod cut;
mod merge;
mod text;
mod unigram;
pub(crate) mod words;

use std::borrow::Cow;
use std::collections::HashMap;

use fancy_regex::Regex;
use serde_json::Value as Json;

use super::{TokenKind, Tokenizer, as_i64, parallel};
use crate::gguf::{GgufFile, Value};
use added::{Added, Part};
use change::Change;
use cut::{Cuts, Words};
use text::Decoder;

/// `tokenizer.ggml.pre` of such a tokenizer.
pub const PRE: &str = "tokenizer.json";
/// Metadata: the JSON object of the file's `normalizer`, `pre_tokenizer`, `decoder` and `model`
/// (its settings, no vocabulary), and
/// - `added_tokens`: the file's and `tokenizer_config.json`'s;
/// - `outside`: ids of added tokens the model's own vocabulary has not;
/// - `zeros`: id -> text of the tokens with a zero byte, which GGUF strings cannot hold;
/// - `first`, `last`: ids around every text;
/// - `checks`: `{text, ids, back}` of the original tokenizer.
pub const STEPS_KEY: &str = "tokenizer.ggml.steps";
/// Metadata: left, right and what they make, for one merge after the other.
pub const MERGES_KEY: &str = "tokenizer.ggml.merge_ids";
/// Metadata: a `Unigram` vocabulary's scores.
pub const SCORES_KEY: &str = "tokenizer.ggml.scores";

#[derive(Debug)]
enum Model {
    Merge(Box<merge::Merge>),
    Unigram(unigram::Unigram),
    Whole(words::Whole),
}

#[derive(Debug)]
pub(super) struct Steps {
    changes: Vec<Change>,
    added: Added,
    cuts: Cuts,
    vocab: Vocab,
    model: Model,
    decoder: Decoder,
    first: Vec<u32>,
    last: Vec<u32>,
}

fn refuse<T>(what: impl std::fmt::Display) -> Result<T, String> {
    Err(format!("tokenizer.json has {what}, which is not supported"))
}

fn kind(j: &Json) -> &str {
    j.get("type").and_then(Json::as_str).unwrap_or_default()
}

fn on(j: &Json, k: &str, default: bool) -> bool {
    j.get(k).and_then(Json::as_bool).unwrap_or(default)
}

fn text(j: &Json, k: &str) -> Result<String, String> {
    (j.get(k).and_then(Json::as_str).map(str::to_string))
        .ok_or_else(|| format!("tokenizer.json: a `{}` without `{k}`", kind(j)))
}

/// `j`, or the steps in it when it is a `Sequence`; nothing for null.
fn list<'j>(j: Option<&'j Json>, inner: &str) -> Vec<&'j Json> {
    match j {
        None | Some(Json::Null) => vec![],
        Some(j) if kind(j) == "Sequence" => (j.get(inner).and_then(Json::as_array).into_iter())
            .flatten()
            .flat_map(|j| list(Some(j), inner))
            .collect(),
        Some(j) => vec![j],
    }
}

fn compile(re: &str) -> Result<Regex, String> {
    (fancy_regex::RegexBuilder::new(re).backtrack_limit(1 << 26))
        .build()
        .or_else(|e| refuse(format!("the expression `{re}` ({e})")))
}

/// An expression written for Oniguruma (the library's engine) with the same meaning here: `^` and
/// `$` are ends of lines there, `\h` a hexadecimal digit, and its `m` is our `s`.
fn onig(re: &str) -> Result<String, String> {
    let mut out = String::with_capacity(re.len() + 8);
    let mut depth = 0usize;
    // Where in `out` the last item starts, and those of the groups around.
    let (mut item, mut groups) = (0, Vec::new());
    let mut it = re.char_indices().peekable();
    while let Some((at, c)) = it.next() {
        // The braces of `\\p{..}` belong to it.
        let named = |out: &mut String, it: &mut std::iter::Peekable<std::str::CharIndices>| {
            if it.peek().is_some_and(|p| p.1 == '{') {
                for (_, x) in it.by_ref() {
                    out.push(x);
                    if x == '}' {
                        break;
                    }
                }
            }
        };
        match c {
            '{' if depth == 0 && count(&re[at..]).is_some() => {
                let n = count(&re[at..]).unwrap_or(1);
                out.push_str(&re[at..at + n]);
                for _ in 1..n {
                    it.next();
                }
                // `+` behind a count is a repetition of it, not a possessive one.
                if it.peek().is_some_and(|p| p.1 == '+') {
                    out.insert_str(item, "(?:");
                    out.push(')');
                }
                continue;
            }
            '*' | '+' | '?' if depth == 0 => {
                out.push(c);
                continue;
            }
            ')' if depth == 0 => {
                item = groups.pop().unwrap_or(0);
                out.push(c);
                continue;
            }
            '(' if depth == 0 => groups.push(out.len()),
            _ if depth == 0 => item = out.len(),
            _ => {}
        }
        match c {
            '\\' => match it.next() {
                Some((_, 'h')) => out.push_str(if depth > 0 {
                    "0-9A-Fa-f"
                } else {
                    "[0-9A-Fa-f]"
                }),
                Some((_, 'w')) => out.push_str(WORD),
                Some((_, 'W')) => out.extend(["[^", WORD, "]"]),
                Some((_, 'Z')) => out.push_str(r"(?=\n?\z)"),
                Some((_, x @ ('H' | 'R' | 'X' | 'y' | 'Y' | 'N' | 'O'))) => {
                    return refuse(format!("the expression `{re}` with `\\{x}`"));
                }
                Some((_, x)) => {
                    out.extend(['\\', x]);
                    if matches!(x, 'p' | 'P' | 'x' | 'u') {
                        named(&mut out, &mut it);
                    }
                }
                None => return refuse(format!("the unfinished expression `{re}`")),
            },
            '[' if re[at..].starts_with("[:") && depth > 0 => {
                return refuse(format!("the expression `{re}` with a named class"));
            }
            '[' => {
                depth += 1;
                out.push(c);
                // A bracket right behind is a character of the class.
                for x in ['^', ']'] {
                    if it.peek().is_some_and(|p| p.1 == x) {
                        it.next();
                        out.push_str(if x == ']' { r"\]" } else { "^" });
                    }
                }
            }
            ']' if depth > 0 => {
                depth -= 1;
                out.push(c);
            }
            '^' if depth == 0 => out.push_str("(?m:^)"),
            '$' if depth == 0 => out.push_str("(?m:$)"),
            '(' if depth == 0 && re[at..].starts_with("(?") => {
                let flags = &re[at + 2..];
                let n = flags.find([':', ')']).unwrap_or(0);
                out.push_str("(?");
                it.next();
                if n > 0
                    && flags[..n]
                        .chars()
                        .all(|c| matches!(c, 'i' | 'm' | 'x' | '-'))
                {
                    out.push_str(&flags[..n].replace('m', "s"));
                    for _ in 0..n {
                        it.next();
                    }
                }
            }
            c => out.push(c),
        }
    }
    Ok(out)
}

/// Oniguruma's `\w`: with the small digits and fractions of Latin-1, without the joiners.
const WORD: &str = r"[[\w²³¹¼½¾]--[\x{200C}\x{200D}]]";

/// The length of a repetition `{n}`, `{n,}`, `{,m}` or `{n,m}` at the start of `re`.
fn count(re: &str) -> Option<usize> {
    let end = re.find('}')?;
    let inside = &re[1..end];
    let digits = inside.bytes().all(|b| b.is_ascii_digit() || b == b',');
    (digits && inside.bytes().any(|b| b.is_ascii_digit())).then_some(end + 1)
}

/// The model's own vocabulary, without the added tokens outside it.
#[derive(Debug)]
struct Vocab(HashMap<Box<str>, u32>);

/// The tokens of single bytes, `<0xXX>`.
#[derive(Debug)]
struct Bytes(Box<[Option<u32>; 256]>);

impl Vocab {
    fn id(&self, t: &str) -> Option<u32> {
        self.0.get(t).copied()
    }

    fn iter(&self) -> impl Iterator<Item = (&str, u32)> {
        self.0.iter().map(|(t, id)| (&**t, *id))
    }

    fn fallback(&self) -> Bytes {
        let mut b = Box::new([None; 256]);
        for (i, id) in b.iter_mut().enumerate() {
            *id = self.id(&format!("<0x{i:02X}>"));
        }
        Bytes(b)
    }
}

impl Bytes {
    /// `t` byte by byte, if there is a token for each.
    fn of(&self, t: &str) -> Option<Vec<u32>> {
        t.bytes().map(|b| self.0[b as usize]).collect()
    }
}

/// The ids of a list in the metadata's JSON.
fn ids(j: &Json, k: &str) -> Vec<u32> {
    let list = j.get(k).and_then(Json::as_array).into_iter().flatten();
    list.filter_map(Json::as_u64).map(|i| i as u32).collect()
}

/// The numbers of a metadata array.
fn array<T>(gguf: &GgufFile, key: &str, one: impl Fn(&Value) -> Option<T>) -> Vec<T> {
    match gguf.get(key) {
        Some(Value::Array(a)) => a.iter().filter_map(one).collect(),
        _ => Vec::new(),
    }
}

/// The metadata's [`STEPS_KEY`], with the texts GGUF could not hold put back into `tokens`.
pub(super) fn stated(json: &str, tokens: &mut [String]) -> Result<Json, String> {
    let j: Json = serde_json::from_str(json).map_err(|e| e.to_string())?;
    for (id, t) in j
        .get("zeros")
        .and_then(Json::as_object)
        .into_iter()
        .flatten()
    {
        let slot = id.parse().ok().and_then(|i: usize| tokens.get_mut(i));
        if let (Some(slot), Some(t)) = (slot, t.as_str()) {
            *slot = t.into();
        }
    }
    Ok(j)
}

impl Steps {
    pub(super) fn read(
        j: &Json,
        gguf: &GgufFile,
        tokens: &[String],
        kinds: &[TokenKind],
    ) -> Result<Self, String> {
        let settings = j.get("model").unwrap_or(&Json::Null);
        let outside: std::collections::HashSet<u32> = ids(j, "outside").into_iter().collect();
        let vocab = Vocab(
            (tokens.iter().zip(kinds).enumerate())
                .filter(|(i, (_, k))| **k != TokenKind::Unused && !outside.contains(&(*i as u32)))
                .map(|(i, (t, _))| (t.as_str().into(), i as u32))
                .collect(),
        );
        let scores = array(gguf, SCORES_KEY, |v| match v {
            Value::F64(x) => Some(*x),
            _ => None,
        });
        let model = if words::is_whole(settings) {
            Model::Whole(words::Whole::read(settings, &vocab)?)
        } else if scores.is_empty() {
            let merges = array(gguf, MERGES_KEY, |v| as_i64(v).map(|i| i as u32));
            Model::Merge(Box::new(merge::Merge::read(settings, &vocab, &merges)?))
        } else {
            Model::Unigram(unigram::Unigram::read(settings, &vocab, scores)?)
        };
        let changes = change::read(j.get("normalizer"))?;
        let added = j.get("added_tokens").and_then(Json::as_array);
        Ok(Steps {
            added: Added::read(added.map_or(&[], Vec::as_slice), &changes),
            changes,
            cuts: Cuts::read(j.get("pre_tokenizer"))?,
            vocab,
            model,
            decoder: Decoder::read(j.get("decoder"))?,
            first: ids(j, "first"),
            last: ids(j, "last"),
        })
    }

    /// The bytes the token `id` of the text `t` writes.
    pub(super) fn piece(&self, id: usize, t: &str) -> Vec<u8> {
        self.decoder
            .piece(self.added.written(id as u32).unwrap_or(t))
    }

    /// The text of the added token `id`.
    pub(super) fn added(&self, id: u32) -> Option<&str> {
        self.added.text(id)
    }

    /// Whether a text starts with `bos`, put there.
    pub(super) fn puts(&self, bos: Option<u32>) -> bool {
        self.first.first().is_some_and(|f| Some(*f) == bos)
    }

    /// `text`'s tokens. `around`: with those the file puts before and behind; `special`: the text
    /// of a special token is that token.
    pub(super) fn encode(&self, text: &str, around: bool, special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 2);
        if around {
            out.extend(&self.first);
        }
        for p in self.added.plain(text, special) {
            let (s, e) = match p {
                Part::Token(id) => {
                    out.push(id);
                    continue;
                }
                Part::Text(s, e) => (s, e),
            };
            // The text's first character, whose place a first word has.
            let first = text[s..e].chars().next().map_or(0, char::len_utf8);
            let first = if s == 0 { first } else { 0 };
            let (t, front) = change::apply_from(&self.changes, &text[s..e], first);
            for p in self.added.changed(&t, special) {
                match p {
                    Part::Token(id) => out.push(id),
                    Part::Text(a, z) => {
                        let front = front.saturating_sub(a);
                        for w in self.cuts.words(Cow::Borrowed(&t[a..z]), front) {
                            self.words(&w, &mut out);
                        }
                    }
                }
            }
        }
        if around {
            out.extend(&self.last);
        }
        out
    }

    /// The tokens of a text's words, a long text's on several threads.
    fn words(&self, w: &Words, out: &mut Vec<u32>) {
        let some = |at: &[(usize, usize)], out: &mut Vec<u32>| {
            let mut s = merge::Scratch::default();
            for &(a, z) in at {
                let word = &w.text[a..z];
                match &self.model {
                    Model::Merge(m) => m.word(&self.vocab, word, w.bytes, &mut s, out),
                    Model::Unigram(u) if w.bytes => {
                        u.word(&self.vocab, &change::byte_letters(word), out);
                    }
                    Model::Unigram(u) => u.word(&self.vocab, word, out),
                    Model::Whole(l) if w.bytes => {
                        l.word(&self.vocab, &change::byte_letters(word), out);
                    }
                    Model::Whole(l) => l.word(&self.vocab, word, out),
                }
            }
        };
        let threads = if w.text.len() < parallel::MIN_BYTES {
            1
        } else {
            let n = std::thread::available_parallelism().map_or(1, |n| n.get());
            n.min(parallel::MAX_THREADS).min(w.at.len())
        };
        if threads < 2 {
            return some(&w.at, out);
        }
        let parts: Vec<Vec<u32>> = std::thread::scope(|sc| {
            let some = &some;
            let jobs: Vec<_> = (w.at.chunks(w.at.len().div_ceil(threads)))
                .map(|at| {
                    sc.spawn(move || {
                        let mut ids = Vec::with_capacity(at.len() * 2);
                        some(at, &mut ids);
                        ids
                    })
                })
                .collect();
            (jobs.into_iter())
                .map(|j| j.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        out.extend(parts.into_iter().flatten());
    }
}

/// How a stream of tokens becomes the text the file's decoder gives.
#[derive(Debug, Default)]
pub(super) struct Flow {
    /// Nothing was written yet, and the text starts here.
    first: bool,
    /// Characters still to drop at the start.
    start: Option<(char, usize)>,
    /// Written, but gone if nothing follows.
    held: String,
}

impl Flow {
    /// `begins`: the first token is the text's first; else the text goes on from another one.
    pub(super) fn new(steps: &Steps, begins: bool) -> Self {
        Flow {
            first: begins,
            start: steps.decoder.start.filter(|_| begins),
            held: String::new(),
        }
    }

    /// The bytes of the next token.
    pub(super) fn piece<'t>(
        &mut self,
        tok: &'t Tokenizer,
        steps: &Steps,
        id: u32,
    ) -> Cow<'t, [u8]> {
        if std::mem::take(&mut self.first)
            && let Some(t) = steps.added.written(id).or(tok.token_text(id))
            && let Some(p) = steps.decoder.first(t)
        {
            return Cow::Owned(p);
        }
        Cow::Borrowed(tok.token_to_piece(id))
    }

    /// What of the finished text `new` can be shown; `end`: nothing follows.
    pub(super) fn pass(&mut self, steps: &Steps, new: String, end: bool) -> String {
        let mut t = new;
        for (c, to) in &steps.decoder.late {
            t = t.replace(*c, to);
        }
        if let Some((c, n)) = self.start
            && !t.is_empty()
        {
            let (from, _) = text::stripped(&t, self.start, None);
            let left = n - from / c.len_utf8();
            // More may come while only such characters did.
            self.start = (from == t.len() && left > 0).then_some((c, left));
            t.drain(..from);
        }
        if steps.decoder.end.is_none() {
            return t;
        }
        t.insert_str(0, &std::mem::take(&mut self.held));
        let (_, to) = text::stripped(&t, None, steps.decoder.end);
        let held = t.split_off(to);
        if !end {
            self.held = held;
        }
        t
    }
}

impl Tokenizer {
    /// Refuses a tokenizer that gives other ids, or another text for them, than the original did
    /// for one of the `checks`.
    pub(super) fn check(&self, j: &Json) -> Result<(), String> {
        for c in j
            .get("checks")
            .and_then(Json::as_array)
            .into_iter()
            .flatten()
        {
            let text = c.get("text").and_then(Json::as_str).unwrap_or_default();
            let want = ids(c, "ids");
            let got = self.encode_with(text, false, true);
            if got != want {
                let at = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
                return Err(format!(
                    "the tokenizer reads {text:?} otherwise than the original one: token {at} is \
                     {:?}, not {:?}",
                    got.get(at),
                    want.get(at)
                ));
            }
            // The model writes no token beyond its last row.
            if let Some(back) = c.get("back").and_then(Json::as_str)
                && self.beyond(&want).is_none()
            {
                let got = self.decode_with(&want, true);
                if got != back {
                    return Err(format!(
                        "the tokenizer writes {got:?} for the tokens of {text:?}, the original \
                         one {back:?}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// [`Tokenizer::decode_with`] by the file's decoder.
    pub(super) fn decode_steps(&self, steps: &Steps, ids: &[u32], special: bool) -> String {
        let mut flow = Flow::new(steps, true);
        let mut out = String::new();
        // Bytes that are tokens of their own, side by side: a text together, or none of them is.
        let mut run: Vec<u8> = Vec::new();
        let mut bytes: Vec<u8> = Vec::new();
        let close = |run: &mut Vec<u8>, bytes: &mut Vec<u8>| {
            match std::str::from_utf8(run) {
                Ok(_) => bytes.append(run),
                Err(_) => bytes.extend("\u{FFFD}".repeat(run.len()).as_bytes()),
            }
            run.clear();
        };
        for &id in ids.iter().filter(|id| special || !self.hides(**id)) {
            let p = flow.piece(self, steps, id);
            if self.token_kind(id) == Some(TokenKind::Byte) {
                run.extend_from_slice(&p);
            } else {
                close(&mut run, &mut bytes);
                bytes.extend_from_slice(&p);
            }
        }
        close(&mut run, &mut bytes);
        out.push_str(&flow.pass(steps, String::from_utf8_lossy(&bytes).into_owned(), true));
        out
    }
}

#[cfg(test)]
mod tests;
