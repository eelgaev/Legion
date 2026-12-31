//! Which special tokens a text holds. Some vocabularies have a thousand of them, and asking for each
//! on its own reads the whole text as often: those are looked for in one pass (#1509).

use std::collections::HashMap;

/// Up to this many texts, searching for one after the other is faster than the one pass.
const FEW: usize = 100;

/// The special tokens' texts by their first two bytes.
pub(super) struct Starts {
    /// A bit for each pair of first bytes.
    pairs: Box<[u64; 1024]>,
    /// The places in the list of the texts that start with each pair.
    by_pair: HashMap<u16, Vec<u32>>,
    /// Texts to search for one by one: those too short for a pair, or all when there are [`FEW`].
    alone: Vec<u32>,
}

fn pair(a: u8, b: u8) -> u16 {
    u16::from_le_bytes([a, b])
}

impl Starts {
    pub(super) fn new<'a>(texts: impl Iterator<Item = &'a str>) -> Self {
        let mut s = Starts {
            pairs: Box::new([0; 1024]),
            by_pair: HashMap::new(),
            alone: Vec::new(),
        };
        let texts: Vec<_> = texts.collect();
        for (i, text) in (0..).zip(&texts) {
            match *text.as_bytes() {
                [a, b, ..] if texts.len() > FEW => {
                    let p = pair(a, b);
                    s.pairs[usize::from(p / 64)] |= 1 << (p % 64);
                    s.by_pair.entry(p).or_default().push(i);
                }
                _ => s.alone.push(i),
            }
        }
        s
    }

    /// The places in the list, in order, of the texts `text` holds (`of` gives the text at a
    /// place).
    pub(super) fn present<'a>(&self, text: &str, of: impl Fn(u32) -> &'a str) -> Vec<u32> {
        let bytes = text.as_bytes();
        let mut found: Vec<u32> = (self.alone.iter().copied())
            .filter(|&i| text.contains(of(i)))
            .collect();
        if self.by_pair.is_empty() {
            return found;
        }
        // What is still to be found.
        let mut left: HashMap<u16, Vec<u32>> = HashMap::new();
        for (at, w) in bytes.windows(2).enumerate() {
            let p = pair(w[0], w[1]);
            if self.pairs[usize::from(p / 64)] >> (p % 64) & 1 == 0 {
                continue;
            }
            let left = (left.entry(p))
                .or_insert_with(|| self.by_pair.get(&p).cloned().unwrap_or_default());
            left.retain(|&i| {
                let here = bytes[at..].starts_with(of(i).as_bytes());
                if here {
                    found.push(i);
                }
                !here
            });
        }
        found.sort_unstable();
        found
    }
}
