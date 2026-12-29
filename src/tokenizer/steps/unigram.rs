//! A text's tokens by the largest sum of scores (`Unigram`).

use serde_json::Value as Json;

use super::{Bytes, Vocab, on, refuse};
use crate::tokenizer::parse_byte_token;

#[derive(Debug)]
pub(super) struct Unigram {
    /// The vocabulary in the order of its bytes: all that begin alike are side by side.
    sorted: Vec<(Box<str>, u32)>,
    scores: Vec<f64>,
    unknown: Option<u32>,
    /// Of a character no token has.
    unknown_score: f64,
    fallback: Option<Bytes>,
    /// A byte token's spelling in a text is not that token.
    apart: bool,
}

/// How a character's end is reached best: the sum, the token and where it starts.
#[derive(Clone, Copy)]
struct Best {
    sum: f64,
    id: Option<u32>,
    from: usize,
}

impl Unigram {
    pub(super) fn read(model: &Json, vocab: &Vocab, scores: Vec<f64>) -> Result<Self, String> {
        // sentencepiece never finds its byte tokens by their spelling in a text; the library does.
        let apart = on(model, "bytes_apart", false);
        let mut sorted: Vec<(Box<str>, u32)> = (vocab.iter())
            .filter(|(t, _)| !apart || parse_byte_token(t).is_none())
            .map(|(t, id)| (t.into(), id))
            .collect();
        sorted.sort();
        let unknown = model.get("unk_id").and_then(Json::as_u64).map(|i| i as u32);
        let fallback = (on(model, "byte_fallback", false)).then(|| vocab.fallback());
        if unknown.is_none_or(|u| u as usize >= scores.len()) {
            return refuse("a `Unigram` vocabulary without an unknown token");
        }
        Ok(Self {
            sorted,
            unknown_score: scores.iter().copied().fold(f64::INFINITY, f64::min) - 10.0,
            scores,
            unknown,
            fallback,
            apart,
        })
    }

    pub(super) fn word(&self, vocab: &Vocab, text: &str, out: &mut Vec<u32>) {
        let b = text.as_bytes();
        let mut best = vec![None::<Best>; b.len() + 1];
        best[0] = Some(Best {
            sum: 0.0,
            id: None,
            from: 0,
        });
        for (at, c) in text.char_indices() {
            let sum = best[at].map_or(0.0, |x| x.sum);
            let mut alone = false;
            let mut put = |end: usize, score: f64, id| {
                let sum = sum + score;
                if best[end].is_none_or(|x| sum > x.sum) {
                    best[end] = Some(Best { sum, id, from: at });
                }
            };
            // The tokens that go on like the text, narrowed byte by byte.
            let mut left = &self.sorted[..];
            for (i, &x) in b[at..].iter().enumerate() {
                let byte = |t: &(Box<str>, u32)| t.0.as_bytes().get(i).copied();
                left = &left[left.partition_point(|t| byte(t) < Some(x))..];
                left = &left[..left.partition_point(|t| byte(t) == Some(x))];
                let Some((t, id)) = left.first() else { break };
                if t.len() == i + 1 {
                    put(at + i + 1, self.scores[*id as usize], Some(*id));
                    alone |= i + 1 == c.len_utf8();
                }
            }
            if !alone {
                put(at + c.len_utf8(), self.unknown_score, self.unknown);
            }
        }
        // From the end: the pieces, unknown ones side by side as one.
        let mut pieces: Vec<(usize, usize, bool)> = Vec::new();
        let mut end = b.len();
        while end > 0 {
            let Some(x) = best[end] else { break };
            let unknown = x.id == self.unknown;
            match pieces.last_mut() {
                Some(p) if unknown && p.2 => p.0 = x.from,
                _ => pieces.push((x.from, end, unknown)),
            }
            end = x.from;
        }
        for (s, e, unknown) in pieces.into_iter().rev() {
            let t = &text[s..e];
            let id = vocab.id(t).filter(|_| !(unknown && self.apart));
            match (id, self.fallback.as_ref().and_then(|f| f.of(t))) {
                (Some(id), _) => out.push(id),
                (None, Some(ids)) => out.extend(ids),
                (None, None) => out.extend(self.unknown),
            }
        }
    }
}
