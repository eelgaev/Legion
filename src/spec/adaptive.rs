//! Load and acceptance based draft depth, independent of the executor and drafter.

use super::SpecConfig;

/// Largest draft depth whose last token has at least `p_floor` acceptance probability.
/// The batch gate takes precedence, even for a perfect drafter: at `max_batch` sequences or
/// more at most [`gated_depth`] drafts.
pub fn adaptive_k(alpha: f32, k_max: usize, batch: usize, cfg: &SpecConfig) -> usize {
    let k_max = if batch >= cfg.max_batch {
        k_max.min(gated_depth(cfg))
    } else {
        k_max
    };
    if k_max == 0 {
        return 0;
    }
    if alpha >= 0.999 {
        return k_max;
    }
    if alpha <= 0.0 || !alpha.is_finite() {
        return 0;
    }
    k_max.min((cfg.p_floor.ln() / alpha.ln()).floor().max(0.0) as usize)
}

/// The most drafts a sequence makes at `--spec-max-batch` sequences or more, for drafters whose
/// depth follows acceptance alone ([`adaptive_k`]): `--spec-gated-depth`, 0 (none) where
/// neither it nor the engine's default set it.
pub fn gated_depth(cfg: &SpecConfig) -> usize {
    cfg.gated_depth.unwrap_or(0)
}

/// The batch [`adaptive_k`]'s gate weighs: the `drafting` sequences of the next verify step,
/// and with `gate_queued` (`--spec-gate-queued`, #1377) the `queued` ones still prefilling or
/// waiting for a slot. A burst of more users than `--spec-max-batch` then drafts nothing while
/// it is admitted, as it will once it all decodes: the first prompts' verify steps and draft
/// passes otherwise delay the later prompts (one GB10, Muse Glimmer 30B, 12 and 16 users: the
/// last prompt's first token ~0.2 s later than without drafting).
pub fn gate_batch(drafting: usize, queued: usize, cfg: &SpecConfig) -> usize {
    if cfg.gate_queued {
        drafting + queued
    } else {
        drafting
    }
}

/// Whether a drafter whose depth follows measured costs ([`super::depth`]) drafts nothing at
/// `batch` decoding sequences: the `--spec-max-batch` gate, unless `--spec-gate-cost-model off`
/// lets the cost model weigh large batches itself, and only up to `gate_until` sequences when
/// that is set (#814).
pub fn cost_model_gated(batch: usize, cfg: &SpecConfig) -> bool {
    cfg.gate_cost_model
        && batch >= cfg.max_batch
        && (cfg.gate_until == 0 || batch <= cfg.gate_until)
}

/// Whether the gate leaves a drafter whose depth follows measured costs drafting at large
/// batches, up to a full one of `max_seqs` sequences, so its buffers there must be sized: with
/// `--spec-gate-cost-model off`, or past `gate_until` (see [`cost_model_gated`]).
pub fn cost_model_ungated_large(max_seqs: usize, cfg: &SpecConfig) -> bool {
    !cfg.gate_cost_model || (cfg.gate_until > 0 && max_seqs > cfg.gate_until)
}

/// The deepest draft `batch` drafting sequences may take under `--spec-max-rows` (`max_rows`;
/// 0: no cap) when the depth policy would allow `k`: every sequence's token and its drafts
/// within `max_rows` rows, so `max_rows / batch - 1` (0 once one row each fills it).
pub fn rows_depth_cap(batch: usize, k: usize, max_rows: usize) -> usize {
    if max_rows == 0 {
        return k;
    }
    k.min((max_rows / batch.max(1)).saturating_sub(1))
}

/// Per verify step, the weight the chain estimates ([`AdaptiveState::rate_at`],
/// [`AdaptiveState::gain`]) keep of what they knew before (a position's rate: per step that
/// reached it).
const CHAIN_DECAY: f32 = 0.95;
/// Prior per-position acceptance of a new sequence.
const PRIOR_RATE: f32 = 0.7;
/// Weight of a position's prior (the position before it, [`AdaptiveState::rate_at`]), in
/// steps that reached it.
const PRIOR_TRIES: f32 = 2.0;
/// Deepest cap [`AdaptiveState::gain`] estimates.
pub const MAX_GAIN_DEPTH: usize = 16;

/// Acceptance estimates and consecutive low-acceptance idle steps of one sequence.
#[derive(Debug, Clone)]
pub struct AdaptiveState {
    alpha: f32,
    idle: usize,
    /// Per draft position `j` (index `j - 1`, [`Self::rate_at`]): steps whose chain reached it
    /// (every draft before it accepted, and the cap at least `j`), the ones where it was
    /// accepted, and what is left of its prior's weight, all decayed per step that reached it.
    hits: [f32; MAX_GAIN_DEPTH],
    tries: [f32; MAX_GAIN_DEPTH],
    prior: [f32; MAX_GAIN_DEPTH],
    /// `gains[k]`: tokens a step with a cap of `k` drafts would have gained, averaged (decayed)
    /// over the steps so far ([`Self::gain`]).
    gains: [f32; MAX_GAIN_DEPTH + 1],
}

impl Default for AdaptiveState {
    fn default() -> Self {
        Self {
            alpha: 0.7,
            idle: 0,
            hits: [0.0; MAX_GAIN_DEPTH],
            tries: [0.0; MAX_GAIN_DEPTH],
            prior: [PRIOR_TRIES; MAX_GAIN_DEPTH],
            gains: std::array::from_fn(|k| geometric_gain(PRIOR_RATE, k)),
        }
    }
}

/// `1 + a + a^2 + ... + a^k`: tokens a chain of `k` drafts gains at per-position acceptance `a`.
pub fn geometric_gain(a: f32, k: usize) -> f32 {
    let (mut sum, mut p) = (1.0, 1.0);
    for _ in 0..k {
        p *= a;
        sum += p;
    }
    sum
}

impl AdaptiveState {
    /// Update only after a step with drafts; plain decode steps carry no new evidence.
    pub fn record(&mut self, drafted: usize, accepted: usize) {
        if drafted > 0 {
            self.alpha = 0.8 * self.alpha + 0.2 * (accepted as f32 / drafted as f32);
        }
    }

    /// After verifying `drafted` drafts made under cap `cap`, of which the first `accepted`
    /// were accepted. A chain that ended before its cap (a rejection, or a draft the head was
    /// not confident enough to make) counts one failed position; one that reached its cap
    /// says nothing about the position after it.
    ///
    /// The step also tells what every other cap would have gained: drafts do not depend on the
    /// cap, so a cap `k <= cap` keeps `min(accepted, k)` of them, and a chain that ended before
    /// its cap would have ended there under any larger one. Only a chain that reached its cap
    /// leaves the larger caps unknown: they get the cap's tokens plus a tail at the rates of
    /// the positions past the cap ([`Self::rate_at`], as last seen when a chain reached them),
    /// not at the whole chain's rate, which the first positions dominate (#1366: that priced
    /// deeper caps too high, and the policy climbed into shapes whose drafts the head's
    /// confidence floor cut). So [`Self::gain`] follows how acceptance falls along a chain, and
    /// drafts the head declines to make, from the steps themselves.
    pub fn record_chain(&mut self, cap: usize, drafted: usize, accepted: usize) {
        if cap == 0 {
            return;
        }
        let accepted = accepted.min(drafted);
        // Positions 1..=accepted were accepted; the next one, under the cap, ended the chain.
        let reached = (accepted + usize::from(accepted < cap)).min(MAX_GAIN_DEPTH);
        for j in 0..reached {
            self.hits[j] = CHAIN_DECAY * self.hits[j] + f32::from(u8::from(j < accepted));
            self.tries[j] = CHAIN_DECAY * self.tries[j] + 1.0;
            self.prior[j] *= CHAIN_DECAY;
        }
        let rates = self.rates();
        for (k, g) in self.gains.iter_mut().enumerate() {
            let now = if k <= cap || accepted < cap {
                (accepted.min(k) + 1) as f32
            } else {
                // Each further position is reached with the product of the rates before it.
                let (mut sum, mut p) = (cap as f32 + 1.0, 1.0);
                for &r in &rates[cap..k] {
                    p *= r;
                    sum += p;
                }
                sum
            };
            *g = CHAIN_DECAY * *g + (1.0 - CHAIN_DECAY) * now;
        }
    }

    /// Expected tokens from a step with a cap of `k` drafts, the bonus token included (`k` at
    /// most [`MAX_GAIN_DEPTH`]).
    pub fn gain(&self, k: usize) -> f32 {
        self.gains[k.min(MAX_GAIN_DEPTH)]
    }

    /// The probability that the `j`th draft (from 1) is accepted given the drafts before it
    /// were: the steps that reached position `j`, with a prior worth [`PRIOR_TRIES`] steps
    /// (decayed like them) at the rate of the position before (at [`PRIOR_RATE`] for the
    /// first). A position no chain has reached yet takes the rate of the one before it.
    pub fn rate_at(&self, j: usize) -> f32 {
        self.rates()[j.clamp(1, MAX_GAIN_DEPTH) - 1]
    }

    fn rates(&self) -> [f32; MAX_GAIN_DEPTH] {
        let mut before = PRIOR_RATE;
        std::array::from_fn(|j| {
            let w = self.prior[j];
            before = (self.hits[j] + w * before) / (self.tries[j] + w);
            before
        })
    }

    /// Select once per drafting opportunity. Grammar-constrained sequences must not call
    /// this: their zero depth is unrelated to acceptance and must not advance the probe.
    pub fn select(&mut self, k_max: usize, batch: usize, cfg: &SpecConfig) -> usize {
        if cfg.fixed || (cfg.fixed_below_gate && batch < cfg.max_batch) {
            self.idle = 0;
            return k_max;
        }
        let k = adaptive_k(self.alpha, k_max, batch, cfg);
        if batch >= cfg.max_batch || k_max == 0 || k > 0 {
            self.idle = 0;
            return k;
        }
        self.idle += 1;
        if self.idle == 16 {
            self.idle = 0;
            1
        } else {
            0
        }
    }
}

/// Verify steps [`SharedGains`] remembers (about: a step's weight falls by `1 / 16` a step).
const SHARED_STEPS: f32 = 16.0;

/// How often a drafter's drafts are accepted by position, over every sequence of the batch
/// (`--spec-steady-depth`): one estimate for the one depth they all run, instead of the sum of
/// each sequence's own. It weighs verify steps, not chains: a sequence's estimates, and the ones
/// a new sequence starts from, keep about 20 chains, which at 16 sequences is little more than
/// one step, so 16 users who came together all started from the same few chains (#1456).
#[derive(Debug, Clone, Default)]
pub struct SharedGains {
    hits: [f32; MAX_GAIN_DEPTH],
    tries: [f32; MAX_GAIN_DEPTH],
}

impl SharedGains {
    /// A verify step's chains, each `(cap, accepted)` as [`AdaptiveState::record_chain`] takes
    /// them. A position few of them reached keeps more of what it knew.
    pub fn record_step(&mut self, chains: &[(usize, usize)]) {
        let all = chains.len() as f32;
        for j in 0..MAX_GAIN_DEPTH {
            let reached = chains.iter().filter(|(cap, a)| *cap > j && *a >= j).count() as f32;
            if reached == 0.0 {
                break;
            }
            let passed = chains.iter().filter(|(cap, a)| *cap > j && *a > j).count() as f32;
            let keep = (1.0 - 1.0 / SHARED_STEPS).powf(reached / all);
            self.hits[j] = keep * self.hits[j] + passed;
            self.tries[j] = keep * self.tries[j] + reached;
        }
    }

    /// Expected tokens from a step with a cap of `0..=k_max` drafts ([`AdaptiveState::gain`]).
    pub fn gains(&self, k_max: usize) -> Vec<f32> {
        let (mut rate, mut chance, mut sum) = (PRIOR_RATE, 1.0, 1.0);
        let mut out = vec![1.0];
        for j in 0..k_max.min(MAX_GAIN_DEPTH) {
            rate = (self.hits[j] + PRIOR_TRIES * rate) / (self.tries[j] + PRIOR_TRIES);
            chance *= rate;
            sum += chance;
            out.push(sum);
        }
        out
    }
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self {
            kind: Default::default(),
            k: 0,
            fixed: false,
            fixed_below_gate: false,
            max_batch: super::DEFAULT_MAX_BATCH,
            max_batch_given: false,
            gate_cost_model: true,
            gate_cost_model_given: false,
            gate_until: 0,
            gate_queued: true,
            gated_depth: None,
            row_cost: true,
            pad_longest: false,
            chain_stop: false,
            fast_climb: false,
            block_window: false,
            max_rows: 0,
            max_rows_given: false,
            p_floor: 0.5,
            draft: None,
            token_drafter: None,
            model_drafter: None,
            p_min: 0.0,
            draft_temperature: 0.0,
            min_confidence: None,
            draft_window: 0,
            draft_weights: Default::default(),
            draft_lm_head: Default::default(),
            draft_taps: Default::default(),
            draft_batched_attn: false,
            draft_hold_take_ins: None,
            draft_one_pass: None,
            draft_shared_prior: None,
            steady_depth: false,
            mtp_ngram: 0,
            mtp_ngram_k: 0,
        }
    }
}

#[cfg(test)]
mod tests;
