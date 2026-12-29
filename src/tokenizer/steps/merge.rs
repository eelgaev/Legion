//! A word's tokens by merging neighbours (`BPE`), on token ids.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use serde_json::Value as Json;

use super::{Bytes, Vocab, on, refuse};
use crate::tokenizer::byte_to_char_table;

#[derive(Debug)]
pub(super) struct Merge {
    /// The token of a word's byte, where the words' bytes are spelled as letters.
    bytes: [Option<u32>; 256],
    letters: [char; 256],
    /// `<0xXX>`, for a character the vocabulary lacks.
    fallback: Option<Bytes>,
    unknown: Option<u32>,
    /// Unknown characters side by side are one token.
    fuse: bool,
    prefix: String,
    suffix: String,
    /// A word that is a token is that token, whatever its merges make.
    whole: bool,
    /// (left, right) -> (rank, what they make).
    ranks: HashMap<(u32, u32), (u32, u32)>,
}

#[derive(Debug, Clone, Copy)]
struct Symbol {
    id: u32,
    prev: u32,
    next: u32,
    gone: bool,
}

const NONE: u32 = u32::MAX;

/// What one word after the other reuses.
#[derive(Default)]
pub(super) struct Scratch {
    word: String,
    symbols: Vec<Symbol>,
    queue: BinaryHeap<Reverse<(u32, u32, u32)>>,
}

impl Merge {
    /// `merges`: left, right and what they make, one merge after the other.
    pub(super) fn read(model: &Json, vocab: &Vocab, merges: &[u32]) -> Result<Self, String> {
        if (model.get("dropout").and_then(Json::as_f64)).is_some_and(|d| d > 0.0) {
            return refuse("dropout");
        }
        let text = |k: &str| model.get(k).and_then(Json::as_str).unwrap_or_default();
        let letters = byte_to_char_table();
        let mut bytes = [None; 256];
        for (b, c) in letters.iter().enumerate() {
            bytes[b] = vocab.id(c.encode_utf8(&mut [0; 4]));
        }
        let unknown = match model.get("unk_token").and_then(Json::as_str) {
            None => None,
            Some(t) => match vocab.id(t) {
                Some(id) => Some(id),
                // It is never asked for: there is a token for every byte.
                None if bytes.iter().all(Option::is_some) => None,
                None => return refuse(format!("an unknown token `{t}` outside its vocabulary")),
            },
        };
        Ok(Self {
            bytes,
            letters,
            fallback: (on(model, "byte_fallback", false)).then(|| vocab.fallback()),
            unknown,
            fuse: on(model, "fuse_unk", false),
            prefix: text("continuing_subword_prefix").into(),
            suffix: text("end_of_word_suffix").into(),
            whole: on(model, "ignore_merges", false),
            ranks: (merges.as_chunks::<3>().0.iter().enumerate())
                .map(|(i, m)| ((m[0], m[1]), (i as u32, m[2])))
                .collect(),
        })
    }

    /// Appends `word`'s tokens; `bytes`: the vocabulary spells its bytes as letters.
    pub(super) fn word(
        &self,
        vocab: &Vocab,
        word: &str,
        bytes: bool,
        s: &mut Scratch,
        out: &mut Vec<u32>,
    ) {
        let bare = self.prefix.is_empty() && self.suffix.is_empty();
        s.symbols.clear();
        if bytes && bare && !self.whole && self.unknown.is_none() {
            let ids = word.bytes().filter_map(|b| self.bytes[b as usize]);
            s.symbols.extend(ids.map(Symbol::new));
        } else {
            let mut text = std::mem::take(&mut s.word);
            text.clear();
            if bytes {
                text.extend(word.bytes().map(|b| self.letters[b as usize]));
            } else {
                text.push_str(word);
            }
            let whole = self.whole.then(|| vocab.id(&text)).flatten();
            match whole {
                Some(id) => out.push(id),
                None => self.characters(vocab, &text, s),
            }
            s.word = text;
            if whole.is_some() {
                return;
            }
        }
        self.merge(s);
        out.extend(s.symbols.iter().filter(|x| !x.gone).map(|x| x.id));
    }

    /// The tokens of `text`'s single characters.
    fn characters(&self, vocab: &Vocab, text: &str, s: &mut Scratch) {
        let bare = self.prefix.is_empty() && self.suffix.is_empty();
        // An unknown one, not written yet: more may join it.
        let mut open = None;
        for (at, c) in text.char_indices() {
            let end = at + c.len_utf8();
            let one = &text[at..end];
            let marked;
            let one = if bare {
                one
            } else {
                let before = if at > 0 { self.prefix.as_str() } else { "" };
                let after = if end == text.len() {
                    self.suffix.as_str()
                } else {
                    ""
                };
                marked = format!("{before}{one}{after}");
                &marked
            };
            if let Some(id) = vocab.id(one) {
                s.symbols.extend(open.take().map(Symbol::new));
                s.symbols.push(Symbol::new(id));
            } else if let Some(ids) = self.fallback.as_ref().and_then(|f| f.of(one)) {
                s.symbols.extend(ids.into_iter().map(Symbol::new));
            } else if let Some(unk) = self.unknown {
                if !self.fuse {
                    s.symbols.extend(open.take().map(Symbol::new));
                }
                open = Some(unk);
            }
        }
        s.symbols.extend(open.map(Symbol::new));
    }

    fn merge(&self, s: &mut Scratch) {
        let n = s.symbols.len() as u32;
        for (i, x) in s.symbols.iter_mut().enumerate() {
            let i = i as u32;
            x.prev = i.wrapping_sub(1);
            x.next = if i + 1 < n { i + 1 } else { NONE };
        }
        s.queue.clear();
        for i in 1..n {
            self.queue(s, i - 1, i);
        }
        // The smallest rank first, then the leftmost.
        while let Some(Reverse((_, at, new))) = s.queue.pop() {
            let left = s.symbols[at as usize];
            if left.gone || left.next == NONE {
                continue;
            }
            let right = s.symbols[left.next as usize];
            // One side was merged since.
            if self.ranks.get(&(left.id, right.id)).map(|m| m.1) != Some(new) {
                continue;
            }
            s.symbols[left.next as usize].gone = true;
            s.symbols[at as usize].id = new;
            s.symbols[at as usize].next = right.next;
            if right.next != NONE {
                s.symbols[right.next as usize].prev = at;
                self.queue(s, at, right.next);
            }
            if left.prev != NONE {
                self.queue(s, left.prev, at);
            }
        }
    }

    fn queue(&self, s: &mut Scratch, left: u32, right: u32) {
        let pair = (s.symbols[left as usize].id, s.symbols[right as usize].id);
        if let Some(&(rank, new)) = self.ranks.get(&pair) {
            s.queue.push(Reverse((rank, left, new)));
        }
    }
}

impl Symbol {
    fn new(id: u32) -> Self {
        Symbol {
            id,
            prev: NONE,
            next: NONE,
            gone: false,
        }
    }
}
