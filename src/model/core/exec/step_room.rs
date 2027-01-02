//! VRAM for a step's compute buffer before it is allocated (#1528).
//!
//! The expert cache takes the VRAM the load leaves beside one prompt step's buffer at the end of
//! the context. A long chat needs more: a stage keeps up to three prompt graphs, each in a buffer
//! that grows with the chat (Qwen4-35B-A3B, 512 tokens: 0.3 GiB at 145K tokens, 1.2 at 515K with
//! its host KV blocks copied), beside them the MTP head's buffer, CUDA graphs' captures and what
//! ggml-cuda's pool grew by in the biggest step so far. Follow-ups on such a chat ran the GPU
//! full: allocations failed and were tried again with kept graphs dropped, or went to host memory.
//! The pool, which aborts the process when it cannot grow, had what was left.
//!
//! So a new graph is planned first where VRAM is short, and what is missing is made free in this
//! order: the oldest prompt graphs' buffers, the captures no kept graph holds, and VRAM of the
//! expert cache ([`ExpertResidency::give_tails`]: single layers' least used slots), which has it
//! back once the chats are short again. After a lend the cache takes no more than the chat's
//! steps leave ([`Executor::refill_room`]). Nothing is held for a chat that is not there.
//!
//! [`ExpertResidency::give_tails`]: crate::residency::experts::ExpertResidency::give_tails

use super::{
    Context, Executor, GroupShape, KeptGraph, ModelError, Stage, graph_size, headroom, verify_kept,
};
use crate::ggml::pool_room::{GROWTH_ROOM_MIN, growth_room};
use crate::ggml::{DeviceKind, GgmlError, RowsAt};

#[cfg(test)]
mod tests;

/// The kinds of graphs whose buffers are far apart in size ([`StepRoom::planned`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Decode,
    Verify,
    Prompt,
    Mtp,
}

/// The biggest buffer planned for a [`Kind`] of graph, and the steps it speaks for.
#[derive(Debug, Clone, Copy, Default)]
struct Planned {
    bytes: usize,
    /// The step's tokens.
    tokens: usize,
    /// The longest chat's tokens then.
    longest: usize,
}

impl Planned {
    /// Whether a step of `tokens` tokens needs about [`Self::bytes`] or less: one no bigger, beside
    /// chats about as long. With a chat four times as long the same step took over four times
    /// as much.
    fn covers(&self, tokens: usize, longest: usize) -> bool {
        self.bytes > 0
            && tokens <= self.tokens
            && longest <= self.longest + self.longest / 4
            && longest >= self.longest / 2
    }

    /// A buffer of `bytes` was planned for a step of `tokens` tokens beside `longest`.
    fn note(&mut self, bytes: usize, tokens: usize, longest: usize) {
        if !self.covers(tokens, longest) {
            *self = Self {
                bytes,
                tokens,
                longest,
            };
        }
        self.bytes = self.bytes.max(bytes);
    }
}

/// What the steps took of the expert cache, and what makes a graph worth planning.
#[derive(Debug, Default)]
pub(super) struct StepRoom {
    /// Per [`Kind`].
    planned: [Planned; 4],
    /// The longest running chat's tokens ([`Executor::chats_reach`]).
    longest: usize,
    /// [`Self::longest`] when the cache last gave VRAM (0: it has all of it).
    given_at: usize,
    /// The slots of the cache without VRAM when [`Self::reach`] last looked; none again after a
    /// lend ([`Self::restored`]).
    without: usize,
    /// The rows the last step left on the device ([`StepOutput::hidden_dev`]), in its graph's
    /// buffer: the MTP head may read them until the next step, also after passes that take in
    /// others.
    ///
    /// [`StepOutput::hidden_dev`]: super::super::StepOutput::hidden_dev
    pub(super) unread: Vec<RowsAt>,
    /// An image being read has VRAM of the cache ([`Executor::give_image_room`]): what was free
    /// before.
    image: Option<usize>,
    /// What was free once not all of it came back ([`StepRoom::image_back`]).
    image_tried: Option<usize>,
}

impl StepRoom {
    /// What the cache leaves free when it takes back what an image had, with `free` bytes free
    /// now: `room`, or what was free before the image where that was less. `None`: a try left
    /// slots out and no more is free since, so another one would stop the steps for nothing.
    fn image_back(&self, free: usize, room: usize) -> Option<usize> {
        let grew = (self.image_tried).is_none_or(|t| free >= t.saturating_add(GROWTH_ROOM_MIN));
        grew.then(|| self.image.map_or(room, |before| room.min(before)))
    }

    /// Whether the buffer of a `kind` step of `tokens` tokens surely fits `free` bytes beside
    /// `room`: twice what such steps took would. Then it is not planned, so steps with VRAM to
    /// spare do not pay for it.
    fn surely_fits(&self, kind: Kind, tokens: usize, free: usize, room: usize) -> bool {
        let p = &self.planned[kind as usize];
        p.covers(tokens, self.longest) && free >= 2 * p.bytes + room
    }

    /// Notes a planned buffer ([`Planned::note`]).
    fn note(&mut self, kind: Kind, bytes: usize, tokens: usize) {
        self.planned[kind as usize].note(bytes, tokens, self.longest);
    }

    /// The longest running chat has `longest` tokens now, and `given_slots` slots of the cache have
    /// no VRAM. Whether the cache takes it back ([`Self::short_again`]).
    fn reach(&mut self, longest: usize, given_slots: usize) -> bool {
        let before = std::mem::replace(&mut self.longest, longest);
        // A refill had no room for as many slots as before ([`Executor::refill_room`]): also where
        // the cache still lacks some of an earlier long chat's.
        if self.image.is_none() {
            if given_slots > self.without {
                self.given_at = self.given_at.max(before).max(longest);
            }
            self.without = given_slots;
        }
        self.image.is_none() && self.short_again()
    }

    /// A lend is over: the slots its refill leaves out are the running chats', however many an
    /// earlier chat left without VRAM.
    pub(super) fn restored(&mut self) {
        self.without = 0;
    }

    /// Whether a graph in `buffers` holds rows of [`Self::unread`].
    fn holds_unread(&self, buffers: &[usize]) -> bool {
        self.unread.iter().any(|r| r.is_in(buffers))
    }

    /// Whether rows of [`Self::unread`] are in `graph`'s buffers.
    fn reads(&self, graph: &KeptGraph) -> bool {
        self.holds_unread(graph.used_buffers())
    }

    /// Whether the cache takes its VRAM back: the longest chat is less than half as long as when
    /// it gave it. Not between two turns of a chat, when none runs.
    fn short_again(&self) -> bool {
        self.longest > 0 && self.longest < self.given_at / 2
    }
}

/// The bytes missing for a buffer of `need` bytes that takes over one of `reuse` bytes, with
/// `free` bytes free, `room` of them to stay so.
fn missing(need: usize, reuse: usize, free: usize, room: usize) -> usize {
    // One that fits the buffer it takes over allocates nothing.
    let new = need.saturating_sub(reuse);
    (new + room).saturating_sub(free)
}

/// Which of a stage's kept graphs [`Executor::free_room`] drops next, each as whether it is a
/// verify step's and whether its rows are still to be read ([`StepRoom::unread`]): the oldest
/// prompt graph that nothing reads.
fn next_dropped(graphs: impl IntoIterator<Item = (bool, bool)>) -> Option<usize> {
    (graphs.into_iter()).position(|(verify, read)| !verify && !read)
}

/// Whether the expert cache may have taken slots out of its tables, as it `gave` some bytes or failed
/// on the way: the graphs that read slots alone go before the next step, also the one after an
/// error.
fn slots_went(gave: &Result<u64, String>) -> bool {
    !matches!(gave, Ok(0))
}

/// The bytes in `stage`'s VRAM of the buffer that [`Executor::build_kept`]'s next graph takes over.
fn taken_over(stage: &Stage, kind: Kind, mixed_kept: usize) -> usize {
    let oldest = match kind {
        Kind::Decode => (stage.decode.len() >= super::DECODE_KEPT).then(|| &stage.decode[0].1),
        _ => {
            let kinds: Vec<bool> = (stage.mixed.iter())
                .map(|(x, _)| verify_kept::is_verify(x))
                .collect();
            let verify = kind == Kind::Verify;
            verify_kept::evict(&kinds, verify, mixed_kept, verify_kept::kept())
                .map(|i| &stage.mixed[i].1)
        }
    };
    oldest
        .filter(|g| g.allocator_type() == Some(stage.backend.buffer_type()))
        .map_or(0, |g| stage.graph_bytes(g))
}

/// What the decode and verify steps' buffers take beyond what the expert cache was sized beside,
/// as chats fill the KV cache's part in system memory: they list the blocks that all of a batch's
/// chats hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepsGrow {
    /// The blocks the cache was sized for, and all there are.
    pub from: usize,
    pub all: usize,
    /// Per stage: the bytes more with all of them in use.
    pub bytes: Vec<usize>,
}

impl StepsGrow {
    /// The bytes more on stage `s` with `blocks` blocks in use.
    pub(super) fn at(&self, s: usize, blocks: usize) -> usize {
        let more = blocks.min(self.all).saturating_sub(self.from) as u128;
        let of = self.bytes.get(s).copied().unwrap_or(0) as u128;
        (of * more).div_ceil(self.all.saturating_sub(self.from).max(1) as u128) as usize
    }
}

impl Executor {
    /// The expert cache leaves room for steps over fewer blocks than the KV cache has: it gives
    /// the rest with the index keys' ([`Self::back_kv_host`]).
    pub fn set_steps_grow(&mut self, grow: Option<StepsGrow>) {
        self.steps_grow = grow;
    }

    /// The CUDA device of stage `s` where its steps' buffers can have VRAM of the expert cache: a
    /// discrete GPU of a layer split or alone.
    fn room_device(&self, s: usize) -> Option<usize> {
        let b = &self.stages[s].backend;
        if b.is_meta()
            || b.device().kind() != DeviceKind::Gpu
            || self.tp.is_some()
            || self.par.every_step
            || self.exact_steps
            || self.model.experts().is_none()
        {
            return None;
        }
        b.device().discrete_cuda()
    }

    /// Before stage `s` builds its graph for `shape`: frees the VRAM its buffer needs, as far as
    /// it can. What is still missing, the build handles as before.
    pub(super) fn make_step_room(
        &mut self,
        s: usize,
        shape: &[GroupShape],
    ) -> Result<(), ModelError> {
        let Some(cuda) = self.room_device(s) else {
            return Ok(());
        };
        // A lend freed all there is, but for the slot tails a lean one left.
        if self.cache_lent && !self.model.experts().is_some_and(|r| r.lean_left()) {
            return Ok(());
        }
        let kind = if shape.iter().all(|g| g.n_tok == 1) {
            Kind::Decode
        } else if verify_kept::is_verify(shape) {
            Kind::Verify
        } else {
            Kind::Prompt
        };
        let tokens = super::step_tokens(shape);
        // Always planned in a lean lend: its steps are few and leave more free than others.
        let free = self.stage_free(s);
        if !self.cache_lent
            && self
                .room
                .surely_fits(kind, tokens, free, growth_room(tokens))
        {
            return Ok(());
        }
        let (need, pool) = self.plan_shape(s, shape)?;
        self.room.note(kind, need, tokens);
        // ggml-cuda's pool grows as the step runs, from the most a graph took before.
        let ran = self.pool_ran[s.min(super::MAX_STAGES - 1)];
        let room = if self.cache_lent {
            headroom::lent_free(pool, ran, self.take_in_room(shape))
        } else {
            growth_room(tokens).max(pool.saturating_sub(ran) + GROWTH_ROOM_MIN)
        };
        self.free_room(s, cuda, tokens, room, |x| {
            let reuse = taken_over(&x.stages[s], kind, x.mixed_kept);
            (need, reuse)
        })
    }

    /// What the expert cache's refill after a lend leaves free per GPU
    /// ([`ExpertResidency::set_refill_room`]): the next writing steps' buffers beside the least
    /// ggml-cuda's pool grows by. `None` where the steps take nothing of the cache.
    ///
    /// [`ExpertResidency::set_refill_room`]: crate::residency::experts::ExpertResidency::set_refill_room
    pub fn refill_room(&self) -> Option<usize> {
        let all = (0..self.stages.len()).all(|s| self.room_device(s).is_some());
        let planned = |k: Kind| self.room.planned[k as usize].bytes;
        all.then(|| GROWTH_ROOM_MIN + planned(Kind::Decode) + planned(Kind::Verify))
    }

    /// [`Self::make_step_room`] for an MTP pass of `shape`, on the last stage's GPU.
    pub(super) fn make_mtp_room(&mut self, shape: &[GroupShape]) -> Result<(), ModelError> {
        let s = self.stages.len() - 1;
        let Some(cuda) = self.room_device(s).filter(|_| !self.cache_lent) else {
            return Ok(());
        };
        let decode = shape.iter().all(|g| g.n_tok == 1);
        let tokens = super::step_tokens(shape);
        let slot = if decode {
            &self.mtp_decode
        } else {
            &self.mtp_mixed
        };
        let room = growth_room(tokens);
        if slot.get(shape).is_some()
            || (self.room).surely_fits(Kind::Mtp, tokens, self.stage_free(s), room)
        {
            return Ok(());
        }
        let need = {
            let stage = &self.stages[s];
            let kv = match &self.mtp_kv {
                Some(kv) if !self.model.hp.arch.mtp_shares_kv() => kv,
                _ => &stage.kv,
            };
            let size = graph_size(shape.len());
            let ctx = Context::new(size, size);
            let (graph, _) = self.model.build_mtp(&ctx, kv, &stage.rec, shape)?;
            crate::ggml::graph_buffer_size(stage.backend.buffer_type(), &graph)
        };
        self.room.note(Kind::Mtp, need, tokens);
        self.free_room(s, cuda, tokens, room, |x| {
            let slot = if decode { &x.mtp_decode } else { &x.mtp_mixed };
            (need, slot.buffer_size())
        })
    }

    /// Frees VRAM on stage `s`'s GPU `cuda` until a buffer has what it misses beside `room`
    /// ([`missing`]); `buffer` gives its bytes and those of the one it takes over. The graph that
    /// holds [`StepRoom::unread`] rows stays: they are read after this.
    fn free_room(
        &mut self,
        s: usize,
        cuda: usize,
        tokens: usize,
        room: usize,
        buffer: impl Fn(&Self) -> (usize, usize),
    ) -> Result<(), ModelError> {
        let short = |x: &Self| {
            let (need, reuse) = buffer(x);
            missing(need, reuse, x.stage_free(s), room)
        };
        let first = short(self);
        if first == 0 {
            return Ok(());
        }
        // Beside a running step nothing is freed: its own step builds the graph.
        if super::verify_ahead::building_ahead() {
            return Err(ModelError::BuildAheadGrows);
        }
        // The graphs the last restore hands its thread to drop.
        if self.freeing.wait() && short(self) == 0 {
            return Ok(());
        }
        if self.cache_lent {
            let freed = self.lend_rest()?;
            tracing::debug!(
                stage = s,
                tokens,
                short_mib = first >> 20,
                freed_mib = freed >> 20,
                "a step's compute buffer has the slot tails a short prompt's lend left"
            );
            return Ok(());
        }
        let mut dropped = 0;
        while short(self) > 0 {
            let kept = self.stages[s].mixed.iter();
            let kept = kept.map(|(x, g)| (verify_kept::is_verify(x), self.room.reads(g)));
            let Some(i) = next_dropped(kept) else {
                break;
            };
            self.stages[s].mixed.remove(i);
            dropped += 1;
        }
        let mut captures = 0;
        if short(self) > 0 {
            let (sets, spares) = self.stages[s].backend.release_captures();
            captures = sets + spares;
        }
        let left = short(self);
        let mut given = 0;
        // The graph that holds unread rows would go with the slots its layers read.
        let held = self.any_home(s) && self.keeps_unread(s);
        if left > 0 && !held {
            // What the last step routed is learned while its experts still have their slots.
            self.flush_deferred()?;
            let slots;
            (given, slots) = self.give_slots(s, cuda, left)?;
            if given > 0 {
                self.room.given_at = self.room.longest.max(self.room.given_at);
                tracing::info!(
                    device = cuda,
                    given_mib = given >> 20,
                    slots,
                    longest_chat = self.room.longest,
                    free_mib = self.stage_free(s) >> 20,
                    "expert cache: gave VRAM to the steps of a long chat"
                );
            }
        }
        tracing::debug!(
            stage = s,
            tokens,
            short_mib = first >> 20,
            dropped,
            captures,
            given_mib = given >> 20,
            left_mib = short(self) >> 20,
            "made room for a step's compute buffer"
        );
        Ok(())
    }

    /// Whether a kept graph of stage `s` holds rows still to be read ([`StepRoom::unread`]): a
    /// prompt's last step may be one token, a decode step's graph.
    fn keeps_unread(&self, s: usize) -> bool {
        let st = &self.stages[s];
        let mut kept = st.decode.iter().chain(&st.mixed);
        kept.any(|(_, g)| self.room.reads(g))
    }

    /// Before a lend: where the cache gave the steps VRAM, its slots' own is less than the staging
    /// buffers need, so what the decode graphs hold goes too (a lend keeps them otherwise), and
    /// the captures no graph holds then. Not a graph with rows still to be read.
    pub(super) fn drop_over_given(&mut self) {
        if self.room.given_at == 0 {
            return;
        }
        for st in &mut self.stages {
            st.decode.retain(|(_, g)| self.room.reads(g));
            st.backend.release_captures();
        }
        self.mtp_decode.clear();
    }

    /// Whether a layer of stage `s` has every expert in a slot: graphs built then may read slots
    /// alone.
    fn any_home(&self, s: usize) -> bool {
        let mut layers = self.stages[s].layers.clone().into_iter();
        (self.model.experts())
            .is_some_and(|x| layers.any(|il| x.layer(il).is_some_and(|l| l.home())))
    }

    /// The expert cache gives `bytes` of stage `s`'s GPU `cuda` ([`ExpertResidency::give_tails`]):
    /// the bytes given, and the slots without VRAM now.
    ///
    /// [`ExpertResidency::give_tails`]: crate::residency::experts::ExpertResidency::give_tails
    fn give_slots(
        &mut self,
        s: usize,
        cuda: usize,
        bytes: usize,
    ) -> Result<(u64, usize), ModelError> {
        let home = self.any_home(s);
        let Some(experts) = self.model.experts_mut() else {
            return Ok((0, 0));
        };
        let gave = experts.give_tails(cuda, bytes as u64);
        let slots = experts.given_slots();
        if home && slots_went(&gave) {
            let st = &mut self.stages[s];
            st.decode.clear();
            st.mixed.clear();
            st.verify_lanes.clear();
        }
        let given =
            gave.map_err(|e| ModelError::Ggml(GgmlError::External(format!("expert cache: {e}"))))?;
        Ok((given, slots))
    }

    /// Before KV blocks up to `blocks` in system memory are pinned: the expert cache gives the VRAM
    /// that their index keys take ([`ExpertResidency::sell_tails`]), and what steps over that many
    /// blocks take more ([`StepsGrow`]), for good.
    ///
    /// [`ExpertResidency::sell_tails`]: crate::residency::experts::ExpertResidency::sell_tails
    pub(super) fn give_key_room(&mut self, blocks: usize) -> Result<(), ModelError> {
        if self.model.experts().is_none() {
            return Ok(());
        }
        self.quiesce()?;
        for s in 0..self.stages.len() {
            let (want, has) = self.keys_at(s, blocks);
            let upto = self.stages[s].kv.keys_upto(blocks);
            let steps = (self.steps_grow.as_ref()).map_or(0, |g| g.at(s, upto));
            let cuda = self.stages[s].backend.device().discrete_cuda();
            let (Some(cuda), true) = (cuda, want + steps > has) else {
                continue;
            };
            let r = self.model.experts_mut().expect("checked above");
            let gave = r.sell_tails(cuda, (want + steps) as u64).map(u64::from);
            // Graphs built while every expert of a layer had a slot may read slots alone.
            if slots_went(&gave) {
                let st = &mut self.stages[s];
                st.decode.clear();
                st.mixed.clear();
                st.verify_lanes.clear();
            }
            gave.map_err(|e| ModelError::Ggml(GgmlError::External(e)))?;
        }
        Ok(())
    }

    /// The expert cache's lends leave room beside the KV pools' lent `tail` (bytes per stage) for
    /// the index keys of only the next `blocks` blocks in system memory: for the others' the tail
    /// gives way ([`Self::kv_tail_room`]). What of all keys is more than the tail has room too.
    pub fn set_keys_ahead(&mut self, blocks: usize, tail: &[usize]) {
        let upto = self.kv_backed_blocks() + blocks;
        let ahead = (tail.iter().enumerate().take(self.stages.len()))
            .map(|(s, &tail)| {
                let left = |blocks: usize| {
                    let (then, now) = self.keys_at(s, blocks);
                    then.saturating_sub(now)
                };
                left(upto).max(left(usize::MAX).saturating_sub(tail))
            })
            .collect();
        self.keys_ahead = Some(ahead);
    }

    /// The bytes per stage of index keys to come that the expert cache's lends leave room for.
    pub fn kv_keys_ahead(&self) -> Vec<usize> {
        let come = self.kv_keys_to_come();
        match &self.keys_ahead {
            Some(ahead) => come.iter().zip(ahead).map(|(&c, &a)| c.min(a)).collect(),
            None => come,
        }
    }

    /// Per CUDA device where index keys come with the chats: the VRAM the KV pools' lent tail may
    /// hold, which is what the expert cache can give less what keys and step buffers take of it once
    /// `ahead` more blocks of the host tier have memory ([`Self::give_key_room`]); and what those
    /// of the blocks that have it took of the tail's share.
    pub fn kv_tail_room(&self, ahead: usize) -> Vec<(usize, usize, usize)> {
        let Some(x) = self.model.experts() else {
            return Vec::new();
        };
        let now = self.kv_backed_blocks();
        (self.stages.iter().enumerate())
            .filter_map(|(s, st)| {
                let cuda = st.backend.device().discrete_cuda()?;
                let taken = |blocks: usize| {
                    let steps =
                        (self.steps_grow.as_ref()).map_or(0, |g| g.at(s, st.kv.keys_upto(blocks)));
                    self.keys_at(s, blocks).0 + steps
                };
                let room = (x.tail_room(cuda) as usize).saturating_sub(taken(now + ahead));
                let ahead = (self.keys_ahead.as_ref()).map_or(0, |a| a[s]);
                Some((cuda, room, taken(now).saturating_sub(ahead)))
            })
            .collect()
    }

    /// Before an image is read (#1527): the expert cache gives VRAM until `want` bytes are free on
    /// the first stage's GPU, where the vision tower is. Between steps, while the cache is not
    /// lent. The bytes given; the image does without what is missing.
    pub fn give_image_room(&mut self, want: usize) -> Result<usize, ModelError> {
        let Some(cuda) = self.stages[0].backend.device().discrete_cuda() else {
            return Ok(0);
        };
        let left = want.saturating_sub(self.stage_free(0));
        if left == 0 || self.cache_lent {
            return Ok(0);
        }
        self.quiesce()?;
        let gave = self.give_slots(0, cuda, left);
        // Also one that failed on the way: [`Self::take_image_room`] gives those slots theirs back.
        if !matches!(gave, Ok((0, _))) {
            self.room.image.get_or_insert(want - left);
            self.room.image_tried = None;
        }
        Ok(gave?.0 as usize)
    }

    /// After the last image: the expert cache has back what [`Self::give_image_room`] took, as far
    /// as that leaves `room` bytes free. Whether it has all of it.
    pub fn take_image_room(&mut self, room: usize) -> Result<bool, ModelError> {
        if self.room.image.is_none() {
            return Ok(true);
        }
        // A lend's restore gives the slots their VRAM.
        if self.cache_lent {
            return Ok(false);
        }
        let Some(room) = self.room.image_back(self.stage_free(0), room) else {
            return Ok(false);
        };
        self.quiesce()?;
        let mut left = 0;
        if let Some(r) = self.model.experts_mut() {
            r.set_refill_room(Some(room));
            r.take_tails()
                .map_err(|e| ModelError::Ggml(GgmlError::External(format!("expert cache: {e}"))))?;
            left = r.given_slots();
        }
        if left == 0 {
            self.room.image = None;
        } else {
            self.room.image_tried = Some(self.stage_free(0));
        }
        Ok(left == 0)
    }

    /// Whether [`Self::chats_reach`] with `longest` takes VRAM back for the expert cache. It must
    /// not beside steps in flight ([`Self::pipe_round`]): they finish first.
    pub fn cache_waits(&mut self, longest: usize) -> bool {
        let given = self.model.experts().map_or(0, |r| r.given_slots());
        self.room.reach(longest, given) && !self.cache_lent
    }

    /// Before a step: the longest running chat has `longest` tokens. Once it is short again
    /// ([`StepRoom::short_again`]) the expert cache takes back the VRAM it gave, as far as that
    /// leaves the steps [`Self::refill_room`].
    pub fn chats_reach(&mut self, longest: usize) -> Result<(), ModelError> {
        if !self.cache_waits(longest) {
            return Ok(());
        }
        self.wait_commit();
        self.flush_deferred()?;
        // The long chat's prompt graphs, in buffers of its size.
        self.drop_mixed();
        let room = self.refill_room();
        let t = std::time::Instant::now();
        let mut left = 0;
        if let Some(r) = self.model.experts_mut() {
            let given = r.given_slots();
            r.set_refill_room(room);
            r.take_tails()
                .map_err(|e| ModelError::Ggml(GgmlError::External(format!("expert cache: {e}"))))?;
            left = r.given_slots();
            tracing::info!(
                slots = given - left.min(given),
                left,
                longest_chat = longest,
                ms = t.elapsed().as_secs_f64() * 1e3,
                "expert cache: has the VRAM back it gave to a long chat's steps"
            );
        }
        // The rest is tried again once the chats are half as long as now.
        self.room.given_at = if left > 0 { longest } else { 0 };
        self.room.without = left;
        Ok(())
    }
}
