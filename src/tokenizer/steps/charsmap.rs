//! sentencepiece's table of characters and what each becomes (`Precompiled`): a double-array trie
//! (darts-clone's units) over the characters, and the texts it points into, each ended by a zero.

use base64::Engine;
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug)]
pub(super) struct Charsmap {
    trie: Vec<u32>,
    texts: String,
    /// As sentencepiece itself reads its table: at each place the longest beginning it has, over
    /// the bounds of letters. The `tokenizers` library goes letter by letter instead, and takes the
    /// shortest.
    longest: bool,
}

impl Charsmap {
    /// From the base64 text of a `tokenizer.json`.
    pub(super) fn read(base64: &str, longest: bool) -> Result<Self, &'static str> {
        const BAD: &str = "a damaged `precompiled_charsmap`";
        let b = (base64::engine::general_purpose::STANDARD.decode(base64)).map_err(|_| BAD)?;
        let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let bytes = b.get(..4).map(word).ok_or(BAD)? as usize;
        let trie = b.get(4..4 + bytes).filter(|t| t.len() % 4 == 0);
        let trie: Vec<u32> = trie
            .ok_or(BAD)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| word(w))
            .collect();
        let texts = String::from_utf8(b[4 + bytes..].to_vec()).map_err(|_| BAD)?;
        Ok(Self {
            trie,
            texts,
            longest,
        })
    }

    /// The text for the shortest beginning of `key` the table has.
    fn find(&self, key: &str) -> Option<&str> {
        self.begins(key, false).map(|(_, t)| t)
    }

    /// The shortest or the longest beginning of `key` the table has: its length and its text.
    fn begins(&self, key: &str, longest: bool) -> Option<(usize, &str)> {
        let offset = |u: u32| ((u >> 10) << ((u & (1 << 9)) >> 6)) as usize;
        let mut at = offset(*self.trie.first()?);
        let mut best = None;
        for (i, &c) in (key.as_bytes().iter().enumerate()).take_while(|(_, c)| **c != 0) {
            at ^= c as usize;
            let Some(&u) = self.trie.get(at) else { break };
            if u & (1 << 31 | 0xFF) != c as u32 {
                break;
            }
            at ^= offset(u);
            if u >> 8 & 1 == 1 {
                let from = (self.trie.get(at)? & !(1 << 31)) as usize;
                let t = self.texts.get(from..)?;
                best = Some((i + 1, &t[..t.find('\0').unwrap_or(t.len())]));
                if !longest {
                    break;
                }
            }
        }
        best
    }

    /// Whether the first letter of `t` is looked up together with marks behind it.
    pub(super) fn takes_marks(&self, t: &str) -> bool {
        if self.longest {
            let first = t.chars().next().map_or(0, char::len_utf8);
            return self.begins(t, true).is_some_and(|(n, _)| n > first);
        }
        let first = t.graphemes(true).next().unwrap_or_default();
        first.len() < 6 && first.chars().nth(1).is_some() && self.find(first).is_some()
    }

    /// `t` with every character the table has replaced; letters with their marks are looked up
    /// together first, when they are short.
    pub(super) fn of(&self, t: &str) -> Option<String> {
        let mut out = String::with_capacity(t.len());
        if self.longest {
            let mut at = 0;
            while let Some(c) = t[at..].chars().next() {
                let (n, new) = (self.begins(&t[at..], true))
                    .filter(|(n, _)| t.is_char_boundary(at + n))
                    .unwrap_or((c.len_utf8(), &t[at..at + c.len_utf8()]));
                out.push_str(new);
                at += n;
            }
            return (out != t).then_some(out);
        }
        for g in t.graphemes(true) {
            if g.len() < 6
                && let Some(new) = self.find(g)
            {
                out.push_str(new);
                continue;
            }
            for c in g.chars() {
                let mut buf = [0; 4];
                let c: &str = c.encode_utf8(&mut buf);
                out.push_str(self.find(c).unwrap_or(c));
            }
        }
        (out != t).then_some(out)
    }
}
