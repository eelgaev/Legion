//! The built-in prompt sets of `legion bench --submit` (#1470): pieces of prose or code, picked and
//! filled in differently for every request, so no server answers one from its cache.
//!
//! A set never changes once results with it are published: another text or another way to put it
//! together is a new version (`v2-prose`).

use super::super::workload::SplitMix64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Set {
    Prose,
    Code,
}

const NAMES: &[&str] = &[
    "Mirela", "Anton", "Sefa", "Ilse", "Bram", "Noor", "Tomas", "Greta", "Yusuf", "Lena", "Pavel",
    "Rosa", "Emre", "Hanna", "Milo", "Dalia",
];
const PLACES: &[&str] = &[
    "Varnow",
    "Oldmere",
    "Castelin",
    "Brevik",
    "Sandholm",
    "Tarrow",
    "Miravel",
    "Kestrel Bay",
    "Lower Aske",
    "Dunmarsh",
    "Pellworth",
    "Ostrava Hill",
];
const THINGS: &[&str] = &[
    "copper", "honey", "wool", "lamp oil", "cedar", "ink", "candles", "tea", "rope", "glass",
    "barley", "pepper",
];
const NOUNS: &[&str] = &[
    "order", "invoice", "sensor", "ticket", "parcel", "booking", "vehicle", "station", "recipe",
    "account", "shipment", "device",
];
const FIELDS: &[&str] = &[
    "price", "weight", "score", "distance", "amount", "duration", "level", "volume", "rating",
    "balance",
];

impl Set {
    /// The name in the file, with the version.
    pub fn name(self) -> &'static str {
        match self {
            Self::Prose => "v1-prose",
            Self::Code => "v1-code",
        }
    }

    fn pieces(self) -> Vec<&'static str> {
        match self {
            // One paragraph a line.
            Self::Prose => include_str!("v1-prose.txt")
                .split("\n\n")
                .map(str::trim)
                .collect(),
            // A piece starts at a line without indentation that follows an empty one.
            Self::Code => {
                let text = include_str!("v1-code.txt").trim_end();
                let mut cuts = vec![0];
                cuts.extend(
                    text.match_indices("\n\n")
                        .map(|(i, _)| i + 2)
                        .filter(|&i| text[i..].starts_with(|c: char| !c.is_whitespace())),
                );
                cuts.push(text.len());
                cuts.windows(2)
                    .map(|w| text[w[0]..w[1]].trim_end())
                    .collect()
            }
        }
    }

    fn task(self) -> &'static str {
        match self {
            Self::Prose => "Write the next chapter in the same tone. Bring back two of the people.",
            Self::Code => {
                "Write one more module in the style of the code above, with comments and tests."
            }
        }
    }

    /// A prompt with about `chars` characters of text before the task, different for each `seed`
    /// from its first line on.
    pub fn prompt(self, seed: u64, chars: usize) -> String {
        let mut rng = SplitMix64(seed);
        let id = rng.next();
        let mut text = match self {
            Self::Prose => format!("{id:016x}. Notes for a novel.\n\n"),
            Self::Code => format!("{id:016x}. Files of one project.\n\n"),
        };
        let pieces = self.pieces();
        let mut order: Vec<usize> = Vec::new();
        while text.len() < chars {
            // Every piece once, in another order each time around.
            if order.is_empty() {
                order = (0..pieces.len()).collect();
                for i in (1..order.len()).rev() {
                    order.swap(i, (rng.next() % (i as u64 + 1)) as usize);
                }
            }
            let piece = pieces[order.pop().expect("filled above")];
            text.push_str(&fill(piece, &mut rng));
            text.push_str("\n\n");
        }
        // All ASCII, so any byte is a character; stop between words.
        let end = text[..chars.min(text.len())]
            .rfind(char::is_whitespace)
            .unwrap_or(0);
        text.truncate(end.max(20));
        format!("{text}\n\n{}", self.task())
    }
}

/// `piece` with its blanks filled in; one blank has one value throughout the piece.
fn fill(piece: &str, rng: &mut SplitMix64) -> String {
    let mut pick = |list: &[&'static str]| list[(rng.next() % list.len() as u64) as usize];
    let (name, place, thing) = (pick(NAMES), pick(PLACES), pick(THINGS));
    let (noun, field) = (pick(NOUNS), pick(FIELDS));
    let capital = format!("{}{}", noun[..1].to_ascii_uppercase(), &noun[1..]);
    let n = 3 + rng.next() % 96;
    piece
        .replace("{name}", name)
        .replace("{place}", place)
        .replace("{thing}", thing)
        .replace("{noun}", noun)
        .replace("{Noun}", &capital)
        .replace("{field}", field)
        .replace("{n}", &n.to_string())
}

#[cfg(test)]
mod tests;
