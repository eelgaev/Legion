//! A word is one token (`WordLevel`), or the longest pieces from its start on (`WordPiece`).

use serde_json::Value as Json;

use super::{Vocab, kind, refuse};

#[derive(Debug)]
pub(super) struct Whole {
    unknown: u32,
    /// Words of pieces: what is written before each but a word's first, and the most characters
    /// of a word that is cut at all.
    pieces: Option<(String, usize)>,
}

/// Whether `model` is one of these. Files from before the type was written are told by what they
/// hold.
pub(crate) fn is_whole(model: &Json) -> bool {
    match kind(model) {
        "" => model.get("max_input_chars_per_word").is_some(),
        k => matches!(k, "WordPiece" | "WordLevel"),
    }
}

impl Whole {
    pub(super) fn read(model: &Json, vocab: &Vocab) -> Result<Self, String> {
        let said = |k: &str, or: &str| -> String {
            (model.get(k).and_then(Json::as_str).unwrap_or(or)).to_string()
        };
        let level = kind(model) == "WordLevel";
        let unknown = said("unk_token", if level { "<unk>" } else { "[UNK]" });
        let Some(id) = vocab.id(&unknown) else {
            return refuse(format!(
                "the unknown token `{unknown}` that is not in the vocabulary"
            ));
        };
        let most = (model.get("max_input_chars_per_word")).and_then(Json::as_u64);
        let prefix = said("continuing_subword_prefix", "##");
        Ok(Self {
            unknown: id,
            pieces: (!level).then_some((prefix, most.unwrap_or(100) as usize)),
        })
    }

    pub(super) fn word(&self, vocab: &Vocab, word: &str, out: &mut Vec<u32>) {
        let from = out.len();
        let Some((prefix, most)) = &self.pieces else {
            return out.push(vocab.id(word).unwrap_or(self.unknown));
        };
        if word.chars().count() > *most {
            return out.push(self.unknown);
        }
        let mut piece = String::new();
        let mut at = 0;
        while at < word.len() {
            piece.clear();
            if at > 0 {
                piece.push_str(prefix);
            }
            let front = piece.len();
            piece.push_str(&word[at..]);
            let id = loop {
                if piece.len() == front {
                    break None;
                }
                if let Some(id) = vocab.id(&piece) {
                    break Some(id);
                }
                piece.pop();
            };
            // One piece the vocabulary has not: the whole word is unknown.
            let Some(id) = id else {
                out.truncate(from);
                return out.push(self.unknown);
            };
            out.push(id);
            at += piece.len() - front;
        }
    }
}
