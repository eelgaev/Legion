//! Recurrent states saved inside a prompt step for prefix caching (#46,
//! [`crate::model::core::capture`]): the save points the caller asks of the next step, put on
//! the groups that can take them, and the ones the step took.

use std::collections::HashMap;

use super::Executor;
use crate::model::core::capture::{self, Capture};
use crate::model::core::{Group, GroupShape, ModelError};

/// The state of the sequence in `slot` after its first `at` tokens, into saved slot `saved`
/// ([`super::Pool::Saved`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateCapture {
    pub slot: usize,
    pub at: usize,
    pub saved: usize,
    /// Only as a copy between the step's micro-chunks ([`Executor::copy_points`]), never in a
    /// graph.
    pub between: bool,
}

impl Executor {
    /// Whether steps can save recurrent states inside a prompt step
    /// ([`Self::set_state_captures`]): an architecture whose graph does it, on this machine
    /// alone, with each stage's saved states where its graphs run (not moved to pinned host
    /// memory beside a GPU, [`Self::saved_states_to_host`]).
    pub fn can_capture_states(&self) -> bool {
        self.model.hp.arch.state_captures()
            && self.tp.is_none()
            && self.remote.is_none()
            && self
                .stages
                .iter()
                .all(|s| s.saved.is_host() == s.rec.is_host() && s.saved.n_slots() > 0)
    }

    /// Asks the next [`Self::step`] to save these states as it runs. A step takes the ones
    /// inside (or at the end of) a prompt group of one text sequence, aligned as
    /// [`capture::offset`] needs; [`Self::take_applied_captures`] lists them after it.
    pub fn set_state_captures(&mut self, captures: Vec<StateCapture>) {
        self.captures = captures;
        self.applied.clear();
    }

    /// The captures the last step took ([`Self::set_state_captures`]).
    pub fn take_applied_captures(&mut self) -> Vec<StateCapture> {
        std::mem::take(&mut self.applied)
    }

    /// Debug (`--prefix-state-digests`): the digests of slot `slot` of `pool` on every stage of
    /// this machine ([`crate::model::core::StatePool::slot_digests`]), once the work queued
    /// has run.
    pub fn state_digests(&mut self, pool: super::Pool, slot: usize) -> Vec<(String, u64)> {
        self.wait_commit();
        for s in &mut self.stages {
            s.backend.synchronize();
        }
        self.stages
            .iter()
            .flat_map(|s| match pool {
                super::Pool::Seq => s.rec.slot_digests(slot),
                super::Pool::Saved => s.saved.slot_digests(slot),
            })
            .collect()
    }

    /// Puts the pending captures on the step's micro-chunks' group shapes, and sets each
    /// captured saved slot's token history (qwen4exp's n-gram hash) as the state's.
    pub(super) fn annotate_captures(
        &mut self,
        micros: &[Vec<Group<'_>>],
        shapes: &mut [Vec<GroupShape>],
    ) {
        let mut pending = std::mem::take(&mut self.captures);
        pending.retain(|c| !c.between);
        if pending.is_empty() || !self.can_capture_states() {
            return;
        }
        // Each slot's tokens in this step, from its first position in it.
        let mut steps: HashMap<usize, (usize, Vec<u32>)> = HashMap::new();
        for g in micros.iter().flatten() {
            if let [seq] = &g.seqs[..] {
                let (_, toks) = steps.entry(g.slot).or_insert((seq.n_past, Vec::new()));
                toks.extend_from_slice(seq.tokens);
            }
        }
        for (groups, shapes) in micros.iter().zip(shapes.iter_mut()) {
            for (g, sh) in groups.iter().zip(shapes.iter_mut()) {
                let [seq] = &g.seqs[..] else { continue };
                if g.verify || seq.media.is_some() {
                    continue;
                }
                for c in pending.iter().filter(|c| c.slot == g.slot) {
                    let Some(o) = capture::offset(seq.n_past, seq.tokens.len(), c.at) else {
                        continue;
                    };
                    sh.captures.retain(|x| x.saved != c.saved);
                    sh.captures.push(Capture {
                        at: o as i64,
                        saved: c.saved,
                    });
                    let (start, toks) = &steps[&g.slot];
                    for s in &self.stages {
                        let before = s.rec.peek_tokens(g.slot);
                        s.saved.set_tokens(c.saved, &before, &toks[..c.at - start]);
                    }
                    self.applied.retain(|x| x.saved != c.saved);
                    self.applied.push(*c);
                }
                sh.captures.sort_by_key(|c| c.at);
            }
        }
    }
}

#[cfg(test)]
mod tests;

/// A saved state taken at a cut of a prompt chunk ([`Executor::set_prompt_cuts`]): once a
/// stage is done with the micro-chunk before `micro`, its states of `slot` are copied into
/// saved slot `saved`, as the copy after a step that ended there did.
#[derive(Debug, Clone)]
pub(super) struct CutCopy {
    /// The first micro-chunk after the cut.
    pub(super) micro: usize,
    pub(super) slot: usize,
    pub(super) saved: usize,
    /// Each stage's token history of `slot` before the step.
    pub(super) before: Vec<Vec<u32>>,
    /// The step's tokens up to the cut.
    pub(super) tokens: Vec<u32>,
}

impl Executor {
    /// Whether this executor's stages can copy their states between a prompt chunk's
    /// micro-chunks ([`Self::copy_points`]), wherever the saved states live: several stages on
    /// this machine, in rounds or as a dataflow step (#649), each running its own layers.
    pub fn stages_copy_states(&self) -> bool {
        self.stages.len() > 1 && self.tp.is_none() && self.remote.is_none() && !self.par.every_step
    }

    /// Whether steps run over several ranks or machines, which save no state inside a step.
    pub fn spans_ranks(&self) -> bool {
        self.tp.is_some() || self.remote.is_some()
    }

    /// The longest prompt chunk that runs in one graph, with no place to copy a state inside it
    /// ([`Self::copy_points`]), where longer ones run as micro-chunks; `None` where none does.
    pub fn copies_past(&self) -> Option<usize> {
        (self.stages_copy_states() && self.pipeline_micro > 0).then_some(self.pipeline_micro)
    }

    /// Where a step of `groups` can save its last group's recurrent states without a cut of
    /// its own (#1434): the token positions at which that prompt chunk's micro-chunks after the
    /// first start. Each stage copies its layers' states there between two of its graphs
    /// ([`Self::cut_copy`]), whatever micro-chunk the other stages are at. Empty where the
    /// chunk runs in one graph ([`Self::copies_past`]).
    pub fn copy_points(&self, groups: &[Group<'_>]) -> Vec<usize> {
        let Some(lead) = groups.last().filter(|_| self.copies_past().is_some()) else {
            return Vec::new();
        };
        let mut starts: Vec<usize> = (self.micro_chunks(groups).iter())
            .filter_map(|m| match &m[..] {
                [g] if g.slot == lead.slot && !g.verify => match &g.seqs[..] {
                    [seq] => Some(seq.n_past),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        if !starts.is_empty() {
            starts.remove(0);
        }
        starts
    }

    /// The asked captures (`set_state_captures`) at a cut of the step's prompt chunk
    /// (`set_prompt_cuts`) or between its micro-chunks ([`StateCapture::between`]), taken out of the captures and listed as taken: each one a copy of
    /// the states at the start of the micro-chunk after the cut ([`Self::cut_copy`]), not a
    /// capture in the graph, so every graph is the one the separate steps ran.
    pub(super) fn cut_copies(&mut self, micros: &[Vec<Group<'_>>]) -> Vec<CutCopy> {
        let cut = !self.prompt_cuts.is_empty();
        if !self.captures.iter().any(|c| cut || c.between) {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut toks: HashMap<usize, Vec<u32>> = HashMap::new();
        for (k, groups) in micros.iter().enumerate() {
            // Decoding sequences and other prompts riding ahead of the chunk save nothing here.
            let [g] = &groups[..] else { continue };
            let [seq] = &g.seqs[..] else { continue };
            let start = seq.n_past;
            let before = toks.entry(g.slot).or_default().clone();
            toks.entry(g.slot)
                .or_default()
                .extend_from_slice(seq.tokens);
            if k == 0 {
                continue;
            }
            let Some(i) = self
                .captures
                .iter()
                .position(|c| (cut || c.between) && c.slot == g.slot && c.at == start)
            else {
                continue;
            };
            let c = self.captures.remove(i);
            out.push(CutCopy {
                micro: k,
                slot: c.slot,
                saved: c.saved,
                before: self
                    .stages
                    .iter()
                    .map(|s| s.rec.peek_tokens(c.slot))
                    .collect(),
                tokens: before,
            });
            self.applied.retain(|x| x.saved != c.saved);
            self.applied.push(c);
        }
        out
    }

    /// Stage `s` starts micro-chunk `micro` of the step: the cut copies due before it
    /// ([`Self::cut_copies`]). The stage is done with the micro-chunks before (its rounds
    /// waited for it, or the dataflow step's host saw its last graph done and gave it nothing
    /// since); the copy waits for the work queued on its stream.
    pub(super) fn cut_copy(
        &mut self,
        s: usize,
        micro: usize,
        copies: &[CutCopy],
    ) -> Result<(), ModelError> {
        for c in copies.iter().filter(|c| c.micro == micro) {
            let super::Stage {
                backend,
                rec,
                saved,
                ..
            } = &mut self.stages[s];
            super::StatePool::copy_slots(backend, &[(&*rec, c.slot, &*saved, c.saved)])
                .map_err(ModelError::Ggml)?;
            saved.set_tokens(c.saved, &c.before[s], &c.tokens);
        }
        Ok(())
    }
}
