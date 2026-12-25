//! `--prefix-cache-interval` save points inside a prompt step (#46).
//!
//! A spaced save point ([`crate::engine::saved_states::save_points`]) used to end its prompt
//! chunk, so the state there could be copied after the step: each point cost a step, ~8-10%
//! of prefill at a 2048-token interval. Where the executor can save recurrent states inside a
//! step ([`Executor::can_capture_states`]), a spaced point no longer cuts the chunk; the step
//! saves the state there itself ([`crate::model::core::capture`]), and the chunks are the ones
//! a run without the interval takes. Anchors (a branch point, a prompt's last full block) still
//! end their chunk, as before.
//!
//! Saved states in pinned host memory (`--experts cache` on discrete GPUs) cannot be written by
//! the graph. Over several GPUs a long prompt's step runs as micro-chunks, and each GPU copies its
//! layers' states out between two of them (#649): a spaced point moves to the nearest
//! micro-chunk start ([`saved_states::spaced_saves`]). It used to cut the step, and a pipeline of
//! six GPUs never filled (a 119K prompt: 30 steps of two micro-chunks, not one of 39). What still
//! cuts steps is said at startup ([`IntervalNote`]).
//!
//! Exactness: the steps are the ones a run without the interval takes, so every state and
//! output is bitwise the same as with no interval. A captured state is not bitwise the state a
//! cut at the same point gives: a matmul's sums depend on the step's token count (stream-k
//! splits), so the cut's shorter step already moves the layer-0 conv history. The cut was never
//! the exact reference; `--prefix-capture-cut` brings it back for such checks, and
//! `--prefix-state-digests` logs saved and resumed states' digests to compare runs.

use super::{Seq, Worker};
use crate::engine::saved_states::{self, Kind as SaveKind};
use crate::model::core::capture;
use crate::model::core::{Group, KV_BLOCK, Pool, StateCapture, fnv1a};

/// How a prompt step saves the state at a spaced point inside its chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Inside {
    /// It cannot: the chunk ends at the point.
    Cut,
    /// In its graph, at the point ([`capture::offset`]).
    Graph,
    /// Between its micro-chunks, near the point, if the chunk is longer than this
    /// ([`crate::model::core::Executor::copies_past`]); a shorter one ends at the point.
    Between(usize),
}

impl Worker {
    /// Whether a step's first prompt runs as micro-chunks of its own when it is longer than one:
    /// alone in its step (`alone`), or leading a long prompt's step the others ride ahead of
    /// (`Executor::set_pipeline_riders`).
    pub(super) fn leads_in_micros(&self, alone: bool) -> bool {
        alone || (self.lent && !self.lent_short && self.exec.kv_ring().is_none())
    }

    /// How `seq`'s spaced save points are saved inside its prompt steps; `lead`: its chunk runs
    /// as micro-chunks ([`Self::leads_in_micros`]).
    pub(super) fn saves_inside(&self, seq: &Seq<'_>, lead: bool) -> Inside {
        if self.prefix_interval == 0 || self.capture_cut || seq.media().is_some() {
            return Inside::Cut;
        }
        if self.exec.can_capture_states() {
            return Inside::Graph;
        }
        // Scored prompt rows may keep the chunk in one graph.
        (self.exec.copies_past())
            .filter(|_| lead && seq.active.prompt_logprobs.is_none())
            .map_or(Inside::Cut, Inside::Between)
    }

    /// Where `seq`'s prompt chunk, planned to end at `end`, ends: at its first save point
    /// before `end` that the step cannot save inside it ([`Self::saves_inside`]); `end` if none.
    pub(super) fn save_cut(&self, seq: &Seq<'_>, end: usize, lead: bool) -> usize {
        chunk_end(&seq.saves, seq.n_past, end, self.saves_inside(seq, lead))
    }

    /// A lone prompt's chunk over several stages that ends at an anchor (`end`, as
    /// [`Self::save_cut`] and the rest of the planning left it, `room` the most a step takes):
    /// the steps after it, each as it would be planned once the one before ran, folded into
    /// this one up to where the last of them ends. Returns that end and the folded steps'
    /// ends as offsets into the chunk ([`crate::model::core::Executor::set_prompt_cuts`]).
    ///
    /// The anchor used to end the step, its state saved after it, and the next step waited
    /// for every stage: a 343-token prompt over two V100s ran 256 tokens on one GPU, then the
    /// other, then the last 87 on each. Here the executor runs the steps' micro-chunks (each
    /// one of the same graph as before) in one pipelined step, the first GPU on the rest while
    /// the second one finishes the anchor's part. Each stage copies its states at the anchor
    /// into the saved slot once it is done with that part, the copy the step's end made, so
    /// the output and the saved state keep their bits (the anchor goes to
    /// [`Self::ask_captures`] and the executor takes it as a cut copy). Only the plain cases: no grid, even or first-cell steps,
    /// no images, prompt logprobs or SLO targets, no `--prefix-capture-cut`, no step of
    /// one token, and no step the executor would run as a dataflow step
    /// ([`crate::model::core::Executor::takes_prompt_cuts`]).
    pub(super) fn anchor_cuts(
        &self,
        seq: &Seq<'_>,
        end: usize,
        room: usize,
    ) -> (usize, Vec<usize>) {
        let plain = !self.prefill_even
            && !self.capture_cut
            && self.prompt_grid == 0
            && self.prompt_first_cell == 0
            && self.slo.is_none()
            && seq.media().is_none()
            && seq.active.prompt_logprobs.is_none()
            && self.exec.takes_prompt_cuts();
        let mut cuts = Vec::new();
        if !plain {
            return (end, cuts);
        }
        // Every folded step takes at least two tokens: a step of one is a decode step to the
        // attention (`--paged-quant-decode` can page it where the prompt step gathers,
        // [`crate::model::core::Model::paged_decode`]), which the folded step's graph is not.
        let (mut start, mut end) = (seq.n_past, end);
        while end >= start + 2
            && end < seq.prompt.len()
            && seq
                .saves
                .iter()
                .any(|&(at, kind)| at == end && kind == SaveKind::Anchor)
        {
            // The next step as planned once this one ran: from the anchor, its room, cut at
            // the save points after it.
            let later: Vec<_> = seq
                .saves
                .iter()
                .copied()
                .filter(|&(at, _)| at > end)
                .collect();
            let limit = (end + room).min(seq.prompt.len());
            let next = chunk_end(&later, end, limit, self.saves_inside(seq, true));
            if next < end + 2 {
                break;
            }
            cuts.push(end - seq.n_past);
            start = end;
            end = next;
        }
        (end, cuts)
    }

    /// Records the save points inside the step's prompt chunks `chunks` (`(prefilling index,
    /// tokens)`, as [`Self::save_cut`] left them) as saved and asks the executor to save them;
    /// returns what it asked for [`Self::settle_captures`], and the spaced points of the last
    /// chunk to save between its micro-chunks ([`Self::ask_spaced_between`]). `alone`: no
    /// other sequence is in the step.
    pub(super) fn ask_captures(
        &mut self,
        prefilling: &mut [Seq<'_>],
        chunks: &[(usize, usize)],
        alone: bool,
    ) -> (Vec<StateCapture>, Vec<usize>) {
        let mut asked: Vec<StateCapture> = Vec::new();
        let mut between = Vec::new();
        for (k, &(i, len)) in chunks.iter().enumerate() {
            let lead = k + 1 == chunks.len() && self.leads_in_micros(alone);
            let how = self.saves_inside(&prefilling[i], lead);
            let seq = &mut prefilling[i];
            let end = seq.n_past + len;
            let n = seq.saves.iter().take_while(|&&(at, _)| at < end).count();
            if n == 0 {
                continue;
            }
            let points: Vec<_> = seq.saves.drain(..n).collect();
            // Spaced points, and anchors at the cuts of a lone prompt's chunk (`anchor_cuts`).
            for (at, kind) in points {
                if kind == SaveKind::Spaced && matches!(how, Inside::Between(_)) {
                    between.push(at);
                    continue;
                }
                if let Some(s) = self.saved.store(&seq.cache_key()[..at], kind, None) {
                    if let Some(b) = s.dropped {
                        self.pool.decref(b);
                    }
                    // A slot taken again in this step holds the later point.
                    asked.retain(|c| c.saved != s.slot);
                    asked.push(StateCapture {
                        slot: seq.slot,
                        at,
                        saved: s.slot,
                        between: false,
                    });
                }
            }
        }
        if !asked.is_empty() {
            self.exec.set_state_captures(asked.clone());
        }
        (asked, between)
    }

    /// The spaced points `points` inside the prompt chunk of `seq` that ends the step's `groups`,
    /// saved where its micro-chunks start (#649, [`saved_states::spaced_saves`]). Adds to `asked`
    /// ([`Self::ask_captures`]).
    pub(super) fn ask_spaced_between(
        &mut self,
        seq: &Seq<'_>,
        points: &[usize],
        groups: &[Group<'_>],
        asked: &mut Vec<StateCapture>,
    ) {
        if points.is_empty() {
            return;
        }
        let starts = self.exec.copy_points(groups);
        for at in saved_states::spaced_saves(points, &starts, KV_BLOCK) {
            let kept = &seq.cache_key()[..at];
            if let Some(s) = self.saved.store(kept, SaveKind::Spaced, None) {
                if let Some(b) = s.dropped {
                    self.pool.decref(b);
                }
                // A slot taken again in this step holds the later point: at most the slots'
                // number of copies, however long the prompt.
                asked.retain(|c| c.saved != s.slot);
                asked.push(StateCapture {
                    slot: seq.slot,
                    at,
                    saved: s.slot,
                    between: true,
                });
            }
        }
        if !asked.is_empty() {
            self.exec.set_state_captures(asked.clone());
        }
    }

    /// The end of a long prompt read in one big step over several stages (#1434): no step ends
    /// inside it ([`saved_states::step_save_due`]), so its states are saved between its last
    /// micro-chunks, which run as they would anyway. `chunk`: the prompt's tokens in the step,
    /// whose groups are `groups`. Adds to `asked` ([`Self::ask_captures`]).
    pub(super) fn ask_inside_saves(
        &mut self,
        seq: &Seq<'_>,
        chunk: usize,
        groups: &[Group<'_>],
        asked: &mut Vec<StateCapture>,
    ) {
        let len = seq.prompt.len();
        // The chunk that ends the prompt, or ends at its last full block.
        let ends = len - (seq.n_past + chunk) < KV_BLOCK;
        if self.radix.is_none()
            || !self.saved.saves_steps()
            || !ends
            // Not in a dataflow step: `--prefix-cache-interval` alone saves inside those.
            || !self.exec.takes_prompt_cuts()
            || len < saved_states::INSIDE_SAVE_MIN
            || seq.media().is_some()
        {
            return;
        }
        let starts = self.exec.copy_points(groups);
        let resumed = seq.active.cached as usize;
        let points = saved_states::inside_saves(&starts, len, resumed, KV_BLOCK);
        let before = asked.len();
        for at in points {
            let kept = &seq.cache_key()[..at];
            if let Some(s) = self.saved.store(kept, SaveKind::Step, None) {
                asked.push(StateCapture {
                    slot: seq.slot,
                    at,
                    saved: s.slot,
                    between: true,
                });
            }
        }
        if asked.len() > before {
            self.exec.set_state_captures(asked.clone());
        }
    }

    /// The latest user message starts inside `seq`'s prompt chunk of `chunk` tokens (#1434): the
    /// state is saved where the last micro-chunk before it starts
    /// ([`saved_states::message_save_inside`]), as in [`Self::ask_inside_saves`].
    pub(super) fn ask_message_save(
        &mut self,
        seq: &Seq<'_>,
        chunk: usize,
        groups: &[Group<'_>],
        asked: &mut Vec<StateCapture>,
    ) {
        if self.radix.is_none()
            || !self.saved.saves_messages()
            || !(seq.n_past + 1..seq.n_past + chunk).contains(&seq.message)
            || !self.exec.takes_prompt_cuts()
            || seq.media().is_some()
        {
            return;
        }
        let starts = self.exec.copy_points(groups);
        let resumed = seq.active.cached as usize;
        let Some(at) = saved_states::message_save_inside(&starts, seq.message, resumed, KV_BLOCK)
        else {
            return;
        };
        // One copy a position: an anchor or a spaced point there saves the same state.
        if asked.iter().any(|c| c.slot == seq.slot && c.at == at) {
            return;
        }
        if let Some(s) = (self.saved).store(&seq.cache_key()[..at], SaveKind::Message, None) {
            asked.push(StateCapture {
                slot: seq.slot,
                at,
                saved: s.slot,
                between: true,
            });
            self.exec.set_state_captures(asked.clone());
        }
    }

    /// After the step: forgets the asked saves the step did not take (or all of them when it
    /// failed), whose slots hold no such state.
    pub(super) fn settle_captures(&mut self, asked: Vec<StateCapture>, ran: bool) {
        if asked.is_empty() {
            return;
        }
        let applied = self.exec.take_applied_captures();
        for c in asked {
            if !ran || !applied.contains(&c) {
                tracing::debug!(at = c.at, "spaced save not taken by the step");
                if let Some(b) = self.saved.take(c.saved) {
                    self.pool.decref(b);
                }
            } else if self.state_digests {
                self.log_state_digest(Pool::Saved, c.saved, c.at, "captured in the step");
            }
        }
    }

    /// `--prefix-state-digests`: logs the digests of slot `slot` of `pool`, the state after
    /// `at` tokens ([`crate::model::core::StatePool::slot_digests`]): their combined digest,
    /// and each tensor's, so two runs show the first layer whose state differs.
    pub(super) fn log_state_digest(&mut self, pool: Pool, slot: usize, at: usize, what: &str) {
        let digests = self.exec.state_digests(pool, slot);
        let all: Vec<u8> = digests.iter().flat_map(|(_, d)| d.to_le_bytes()).collect();
        let parts: Vec<String> = digests
            .iter()
            .map(|(name, d)| format!("{name}={:08x}", d >> 32))
            .collect();
        tracing::info!(
            at,
            what,
            digest = %format!("{:016x}", fnv1a(&all)),
            parts = %parts.join(" "),
            "prefix state digest"
        );
    }
}

/// [`Worker::save_cut`] of a prompt chunk from `n_past` planned to end at `end`, whose save
/// points ahead are `saves` (ascending): the first point before `end` where the chunk must end,
/// an anchor, or a spaced one the step cannot save inside the chunk (`inside`); `end` if none.
pub(super) fn chunk_end(
    saves: &[(usize, SaveKind)],
    n_past: usize,
    mut end: usize,
    inside: Inside,
) -> usize {
    let cut = |end: usize| {
        saves
            .iter()
            .take_while(|&&(at, _)| at < end)
            .find(|&&(at, kind)| {
                let len = end - n_past;
                let saved = match inside {
                    Inside::Cut => false,
                    Inside::Graph => capture::offset(n_past, len, at).is_some_and(|o| o < len),
                    Inside::Between(micro) => len > micro,
                };
                !(kind == SaveKind::Spaced && saved)
            })
            .map(|&(at, _)| at)
    };
    // A cut can make an earlier point too close to the chunk's new end: cut again.
    while let Some(at) = cut(end) {
        end = at;
    }
    end
}

/// What `--prefix-cache-interval` does to prompt steps on this load, for one line at startup.
pub(super) struct IntervalNote {
    /// The interval, in whole blocks (0: off).
    pub interval: usize,
    /// The most tokens a prompt step takes without it.
    pub step: usize,
    /// `--prefix-capture-cut`.
    pub capture_cut: bool,
    /// [`crate::model::core::Executor::can_capture_states`].
    pub graph: bool,
    /// [`crate::model::core::Executor::stages_copy_states`], and long prompts run as
    /// micro-chunks.
    pub between: bool,
    /// The model's graph could save them, were the saved states in VRAM.
    pub host_only: bool,
    /// Tensor parallelism, or layers on another machine.
    pub parallel: bool,
}

impl IntervalNote {
    /// The line, and whether it is a warning: the points cut steps. `None` with nothing to say.
    pub(super) fn line(&self) -> Option<(bool, String)> {
        if self.interval == 0 {
            return None;
        }
        if !self.capture_cut && self.graph {
            return None;
        }
        if !self.capture_cut && self.between {
            return Some((
                false,
                "--prefix-cache-interval: long prompts keep their steps, each state is saved at \
                 the micro-chunk start nearest its point"
                    .into(),
            ));
        }
        if self.step <= self.interval {
            return None;
        }
        let why = if self.capture_cut {
            "--prefix-capture-cut asks for it"
        } else if self.parallel {
            "steps over several ranks or machines save no state inside them"
        } else if self.host_only {
            "the saved states are in host memory, where a step cannot write them; \
             --prefix-states-vram keeps them in VRAM and the steps whole"
        } else {
            "this model's steps save no state inside them here"
        };
        Some((
            true,
            format!(
                "--prefix-cache-interval ends a prompt step at every point: steps of at most {} \
                 tokens instead of up to {}, so long prompts can read several times slower \
                 ({why}). A larger interval costs less",
                self.interval, self.step
            ),
        ))
    }
}

#[cfg(test)]
mod tests;
