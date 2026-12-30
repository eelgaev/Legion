//! `--spec-draft-temperature` for MTP heads (#1504): a draft is drawn from the head's softmax at
//! that temperature instead of being its likeliest token, and the distribution it was drawn from
//! goes to the rejection sampler ([`super::accept`]). A sampled target takes a likeliest-token
//! draft `d` with probability `p(d)`; a draft drawn from `q` with `sum(min(p, q))`, which is more
//! where the head is unsure in the way the target is.
//!
//! The draw is over the row's likeliest tokens only ([`MAX_KEPT`], [`KEEP_WITHIN`]), renormalized,
//! and that is the `q` handed on: rejection sampling is exact for any `q` that is what the draft
//! was really drawn from, and tokens left out come up through the residual.
//!
//! What ends a draft chain must be known before the draft it would drop is drawn (#1495): the
//! head's confidence of a position is the probability of its likeliest token, whatever is drawn
//! there. It may follow the drafts before it: those are judged first, and a chain that ends after
//! them leaves plain sampling to go on from the tokens they became.

use std::collections::HashMap;

use super::SeqId;
use crate::engine::sampling::Rng;

/// Most tokens a draft is drawn from.
pub const MAX_KEPT: usize = 256;
/// Tokens less than `exp(-KEEP_WITHIN)` as likely as the likeliest, at the draft temperature, are
/// never drawn.
pub const KEEP_WITHIN: f32 = 12.0;

/// Draws a token from `softmax(row / temperature)` over the row's likeliest tokens with the
/// uniform `u`. `ids`: the token of each column (`None`: the column itself); `n_vocab`: the width
/// of the distribution returned, the drawn token's `q`. `None` for a row without a finite
/// largest value.
pub fn draw(
    row: &[f32],
    ids: Option<&[u32]>,
    n_vocab: usize,
    temperature: f32,
    u: f64,
) -> Option<(u32, Vec<f32>)> {
    let top = row
        .iter()
        .fold(f32::NEG_INFINITY, |m, &x| if x > m { x } else { m });
    if !top.is_finite() {
        return None;
    }
    let cut = top - KEEP_WITHIN * temperature;
    let mut kept: Vec<(u32, f32)> = Vec::new();
    for (c, chunk) in row.chunks(64).enumerate() {
        // Nearly every chunk has none: one pass without branches first.
        if chunk.iter().fold(false, |any, &x| any | (x >= cut)) {
            let at = c * 64;
            kept.extend(
                (chunk.iter().enumerate())
                    .filter(|&(_, &x)| x >= cut)
                    .map(|(i, &x)| ((at + i) as u32, x)),
            );
        }
    }
    if kept.len() > MAX_KEPT {
        kept.select_nth_unstable_by(MAX_KEPT - 1, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        kept.truncate(MAX_KEPT);
    }
    let weight = |x: f32| f64::from((x - top) / temperature).exp();
    let total: f64 = kept.iter().map(|&(_, x)| weight(x)).sum();
    let mut q = vec![0.0f32; n_vocab];
    let mut left = u * total;
    let mut drawn = None;
    for &(c, x) in &kept {
        let token = ids.map_or(c, |ids| ids[c as usize]);
        let w = weight(x);
        let p = (w / total) as f32;
        q[token as usize] = p;
        // A share too small for an f32 is no candidate: the sampler would see a draft its
        // distribution rules out.
        if p > 0.0 && left >= 0.0 {
            drawn = Some(token);
            left -= w;
        }
    }
    drawn.map(|t| (t, q))
}

/// The draws of an MTP head's drafts: the sequences that sample, each with random numbers of its
/// own.
#[derive(Debug, Default)]
pub struct MtpDraws {
    temperature: f32,
    seqs: HashMap<SeqId, Rng>,
}

impl MtpDraws {
    /// Drafts at `temperature` (0: every draft the head's likeliest token).
    pub fn new(temperature: f32) -> Self {
        Self {
            temperature,
            seqs: HashMap::new(),
        }
    }

    /// Whether any sequence can draw.
    pub fn on(&self) -> bool {
        self.temperature > 0.0
    }

    /// `seq` samples its tokens: its drafts are drawn from now on. Sequences not added (greedy
    /// ones, where a drawn draft could only be accepted less) keep the likeliest token.
    pub fn add(&mut self, seq: SeqId, rng: Rng) {
        if self.on() {
            self.seqs.insert(seq, rng);
        }
    }

    pub fn release(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }

    /// Whether `seq`'s drafts are drawn.
    pub fn draws(&self, seq: SeqId) -> bool {
        self.seqs.contains_key(&seq)
    }

    /// `seq`'s draft from its `row` of logits ([`draw`]); a row without a distribution drafts
    /// `best`, certain. Only for a sequence that [`Self::draws`].
    pub fn draft(
        &mut self,
        seq: SeqId,
        row: &[f32],
        ids: Option<&[u32]>,
        n_vocab: usize,
        best: u32,
    ) -> (u32, Vec<f32>) {
        let rng = self.seqs.get_mut(&seq).expect("a sequence that draws");
        draw(row, ids, n_vocab, self.temperature, rng.next_f64()).unwrap_or_else(|| {
            let mut q = vec![0.0; n_vocab];
            q[best as usize] = 1.0;
            (best, q)
        })
    }
}

#[cfg(test)]
mod tests;
