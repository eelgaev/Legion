//! Exact acceptance of draft tokens against the target model's rows of a verify step.
//!
//! [`verify`] walks the verify rows in order. Row `i` is the target's prediction after the
//! sequence plus drafts `d1..di`; its distribution `p_i` comes from [`Target::dist`], which the
//! caller computes with the sampler state of the tokens appended so far (penalties apply per
//! position). Greedy rows accept a draft while it equals the row's pick; sampled rows use
//! speculative rejection sampling, so the appended tokens are distributed exactly as plain
//! sampling would produce them (Leviathan et al., "Fast Inference from Transformers via
//! Speculative Decoding", 2023, Algorithm 1; Chen et al., "Accelerating Large Language Model
//! Decoding with Speculative Sampling", 2023).

pub use crate::engine::sampling::Dist;

/// The target side of one sequence's verify step.
pub trait Target {
    /// The distribution at verify row `i` (0: after the sequence's last token; `i`: after
    /// draft `i` too), given every token [`Self::push`]ed so far. `None`: the row is poisoned
    /// (NaNs), nothing can be picked from it.
    fn dist(&mut self, i: usize) -> Option<Dist>;
    /// A uniform draw in `[0, 1)`.
    fn uniform(&mut self) -> f64;
    /// A token was appended to the sequence (an accepted draft, or the final pick).
    fn push(&mut self, token: u32);
}

/// What one verify step appended.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Outcome {
    /// Accepted drafts, then the token picked at the first rejected row (or the bonus token
    /// after the last draft), unless the sequence stopped on an accepted draft.
    pub appended: Vec<u32>,
    /// Drafts accepted (a prefix of the drafts).
    pub accepted: usize,
    /// The row after the appended tokens is poisoned ([`Target::dist`]): the sequence cannot go
    /// on (#1496).
    pub poisoned: bool,
}

/// Verifies `drafts` against `target`'s rows `0..=drafts.len()`. `probs` is the drafter's
/// distribution at each draft (full vocabulary rows; empty: point masses). Stops after a token
/// for which `stop` holds (an end-of-generation token: nothing after it is used).
pub fn verify(
    target: &mut impl Target,
    drafts: &[u32],
    probs: &[Vec<f32>],
    stop: impl Fn(u32) -> bool,
) -> Outcome {
    assert!(
        probs.is_empty() || probs.len() == drafts.len(),
        "one draft distribution per draft"
    );
    let mut out = Outcome::default();
    for i in 0..=drafts.len() {
        let Some(p) = target.dist(i) else {
            out.poisoned = true;
            break;
        };
        let draft = drafts.get(i).copied();
        let (token, accepted) = match (&p, draft) {
            (Dist::Greedy(t), d) => (*t, d == Some(*t)),
            (Dist::Probs(p), None) => (draw(p.iter().copied(), target.uniform()), false),
            (Dist::Probs(p), Some(d)) => {
                let q = probs.get(i).map(|q| &q[..]);
                let qd = q.map_or(1.0, |q| {
                    f64::from(q.get(d as usize).copied().unwrap_or(0.0))
                });
                let pd = p
                    .iter()
                    .find(|&&(id, _)| id == d)
                    .map_or(0.0, |&(_, pr)| pr);
                // Accept with probability min(1, p(d) / q(d)).
                if qd > 0.0 && target.uniform() * qd < pd {
                    (d, true)
                } else {
                    (residual(p, q, d, target.uniform()), false)
                }
            }
        };
        target.push(token);
        out.appended.push(token);
        if accepted {
            out.accepted += 1;
        }
        if !accepted || stop(token) {
            break;
        }
    }
    out
}

/// Draws from `norm(max(0, p - q))` with the uniform `u` (`q`: a point mass at `d` when `None`).
/// If that is empty (only when `p <= q` everywhere, in which case the draft is always accepted
/// and this is never reached except by rounding), draws from `p`.
fn residual(p: &[(u32, f64)], q: Option<&[f32]>, d: u32, u: f64) -> u32 {
    let rest = |&(id, pr): &(u32, f64)| {
        let qi = match q {
            Some(q) => f64::from(q.get(id as usize).copied().unwrap_or(0.0)),
            None => f64::from(u8::from(id == d)),
        };
        (id, (pr - qi).max(0.0))
    };
    let total: f64 = p.iter().map(|c| rest(c).1).sum();
    if total > 0.0 {
        draw(p.iter().map(rest).map(|(id, w)| (id, w / total)), u)
    } else {
        draw(p.iter().copied(), u)
    }
}

/// The token at which the cumulative probability passes `u` (the last one with weight on
/// rounding).
pub(super) fn draw(p: impl Iterator<Item = (u32, f64)>, u: f64) -> u32 {
    let mut last = None;
    let mut r = u;
    for (id, pr) in p {
        if pr <= 0.0 {
            continue;
        }
        if r < pr {
            return id;
        }
        r -= pr;
        last = Some(id);
    }
    last.expect("an empty distribution")
}

#[cfg(test)]
mod tests;
