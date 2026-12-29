//! sentencepiece's table of characters and what each becomes (`Precompiled`): a double-array trie
//! (darts-clone's units) over the characters, and the texts it points into, each ended by a zero.

use base64::Engine;
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug)]
pub(super) struct Charsmap {
    trie: Vec<u32>,
    texts: String,
}

impl Charsmap {
    /// From the base64 text of a `tokenizer.json`.
    pub(super) fn read(base64: &str) -> Result<Self, &'static str> {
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
        Ok(Self { trie, texts })
    }

    /// The text for the shortest beginning of `key` the table has.
    fn find(&self, key: &str) -> Option<&str> {
        let offset = |u: u32| ((u >> 10) << ((u & (1 << 9)) >> 6)) as usize;
        let mut at = offset(*self.trie.first()?);
        for &c in key.as_bytes().iter().take_while(|c| **c != 0) {
            at ^= c as usize;
            let u = *self.trie.get(at)?;
            if u & (1 << 31 | 0xFF) != c as u32 {
                return None;
            }
            at ^= offset(u);
            if u >> 8 & 1 == 1 {
                let from = (self.trie.get(at)? & !(1 << 31)) as usize;
                let t = self.texts.get(from..)?;
                return Some(&t[..t.find('\0').unwrap_or(t.len())]);
            }
        }
        None
    }

    /// Whether the first letter of `t` is looked up together with marks behind it.
    pub(super) fn takes_marks(&self, t: &str) -> bool {
        let first = t.graphemes(true).next().unwrap_or_default();
        first.len() < 6 && first.chars().nth(1).is_some() && self.find(first).is_some()
    }

    /// `t` with every character the table has replaced; letters with their marks are looked up
    /// together first, when they are short.
    pub(super) fn of(&self, t: &str) -> Option<String> {
        let mut out = String::with_capacity(t.len());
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
