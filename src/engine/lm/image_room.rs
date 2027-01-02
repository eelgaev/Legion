//! What images may take of the VRAM the chats' history lives in, under tensor parallelism on
//! this machine's GPUs (#1488). With a tower and no image in use the history keeps what it has
//! without one: the rings are the text's (`ring_image`), the tower's weights are in host memory
//! (`--mmproj-mode`), and no room is held for an image's scratch: the slots' shared chunks give
//! it up while images are read ([`Desk`]), and what they cannot give goes to host memory
//! ([`crate::vision::place`]). A step that runs a large image deep in a chat needs more than the
//! prompt steps the cache was sized beside (its masks: image tokens x context); the shared
//! chunks give that up when such a step comes ([`StepRoom::chunks`]).

use std::sync::{Condvar, Mutex};
use std::time::Duration;

use crate::ggml::pool_room::{BACK_TO_VRAM_ROOM, GROWTH_ROOM_MIN, growth_room};
use crate::vision::Projector;
use crate::vision::hold::MmprojMode;

/// Whether images take as little VRAM as they can: tensor parallelism on this machine's GPUs
/// (`local_tp`), a tower whose weights are not in VRAM between images (`mode`) loaded before
/// the cache (`early`), and images that run whole (`image_step` tokens; Gemma 4, whose slots
/// share their VRAM).
pub(crate) fn lean(local_tp: bool, early: bool, image_step: usize, mode: MmprojMode) -> bool {
    local_tp && early && image_step > 0 && mode != MmprojMode::Vram
}

/// Longest an image waits for the chats' history to give up VRAM: the step under way ends
/// first. Past it the image is read with what is free.
const PATIENCE: Duration = Duration::from_secs(5);

/// [`PATIENCE`] where the expert cache gives the VRAM (#1527): one step of a long prompt may take
/// longer than that, and an image read from host memory beside it slows it many times over (a
/// GPU pair took that for a rank that stopped, and the server ended).
const PATIENCE_CACHED: Duration = Duration::from_secs(60);

/// How often an idle worker looks at the desk.
pub(crate) const LOOK: Duration = Duration::from_millis(20);

/// How often the worker tries again to give the history the VRAM it could not have back at once
/// (each try asks the GPUs for their free memory).
pub(crate) const RETRY: Duration = Duration::from_millis(250);

/// Where an image about to be read asks the engine's worker for free VRAM: only the worker may
/// move the chats' blocks.
#[derive(Debug, Default)]
pub(crate) struct Desk {
    order: Mutex<Order>,
    answered: Condvar,
    /// The expert cache gives the VRAM ([`PATIENCE_CACHED`]).
    cached: bool,
}

#[derive(Debug, Default)]
struct Order {
    /// Free bytes wanted on the tower's GPU (0: no image is read any more).
    want: usize,
    /// Orders placed, and the last one answered.
    placed: u64,
    done: u64,
    /// No step runs beside the image answered last.
    clear: bool,
    /// What `want` counts for the steps' buffers.
    steps: usize,
    /// An image waits for the answer: not one whose patience ended, which is read while its order
    /// still stands.
    asking: bool,
    /// A prompt sits out its steps for an image.
    prompt_waits: bool,
}

impl Desk {
    fn lock(&self) -> std::sync::MutexGuard<'_, Order> {
        self.order.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Asks for `want` free bytes, `steps` of them for the steps' buffers, and waits until the
    /// worker did what it can, at most `patience`: whether it answered.
    fn ask_within(&self, want: usize, steps: usize, patience: Duration) -> bool {
        let mut o = self.lock();
        (o.want, o.steps, o.asking) = (want, steps, true);
        o.placed += 1;
        let mine = o.placed;
        let (mut o, _) = (self.answered)
            .wait_timeout_while(o, patience, |o| o.done < mine)
            .unwrap_or_else(|e| e.into_inner());
        o.asking = false;
        o.done >= mine
    }

    pub fn ask(&self, want: usize, steps: usize) -> bool {
        self.ask_within(
            want,
            steps,
            if self.cached {
                PATIENCE_CACHED
            } else {
                PATIENCE
            },
        )
    }

    /// A desk for an expert cache (`cached`) or for slots that share their VRAM.
    pub fn new(cached: bool) -> Self {
        Self {
            cached,
            ..Self::default()
        }
    }

    /// Whether an image waits for the worker's answer, so that it is not read yet.
    pub fn asks(&self) -> bool {
        let o = self.lock();
        o.asking && o.done < o.placed
    }

    /// The worker's: whether a prompt sits out its steps for an image.
    pub fn set_prompt_waits(&self, waits: bool) {
        self.lock().prompt_waits = waits;
    }

    /// Whether a prompt sits out its steps for an image: the next one asks, also for VRAM that is
    /// free, as the prompt goes ahead of it.
    pub fn prompt_waits(&self) -> bool {
        self.lock().prompt_waits
    }

    /// The worker's: `want` of the order that waits with `steps` bytes for the steps' buffers
    /// instead of what it counted for them.
    pub fn want_beside(&self, want: usize, steps: usize) -> usize {
        want.saturating_sub(self.lock().steps).saturating_add(steps)
    }

    /// The worker's, before [`Self::done`]: whether it runs no step until the image is read.
    pub fn clear(&self, clear: bool) {
        self.lock().clear = clear;
    }

    /// Whether the image just answered has the GPU to itself.
    pub fn is_clear(&self) -> bool {
        self.lock().clear
    }

    /// No image is read any more: the chats may have the VRAM back.
    pub fn give_back(&self) {
        let mut o = self.lock();
        if o.placed > 0 && o.want > 0 {
            o.want = 0;
            o.placed += 1;
        }
    }

    /// The worker's: the order not answered yet, and its number.
    pub fn order(&self) -> Option<(usize, u64)> {
        let o = self.lock();
        (o.done < o.placed).then_some((o.want, o.placed))
    }

    /// The worker's: no image is being read or waits for memory.
    pub fn idle(&self) -> bool {
        let o = self.lock();
        o.want == 0 && o.done >= o.placed
    }

    /// The worker's: did what it could for order `n`.
    pub fn done(&self, n: u64) {
        self.lock().done = n;
        self.answered.notify_all();
    }
}

/// The chunks of `chunk` bytes per GPU the shared VRAM gives up for `want` free bytes where
/// `free` are.
pub(crate) fn chunks_for(want: usize, free: usize, chunk: usize) -> usize {
    want.saturating_sub(free).div_ceil(chunk.max(1))
}

/// Of `given` chunks images took, those that go back to the shared VRAM with `free` bytes free,
/// `steps` of them the step buffers' ([`StepRoom::kept`]).
pub(crate) fn chunks_back(given: usize, free: usize, steps: usize, chunk: usize) -> usize {
    given.min(free.saturating_sub(steps + GROWTH_ROOM_MIN) / chunk.max(1))
}

/// What stays free per GPU, past [`GROWTH_ROOM_MIN`], when the history takes owed chunks back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Keeps {
    /// What the step buffers may still take ([`StepRoom::kept`]).
    pub steps: usize,
    /// What the load would have left them (0: nothing is owed since the load).
    pub load: usize,
    /// Bytes of step buffers that spilled and the tokens of their largest step (#1523): they
    /// come first.
    pub spilled: (usize, usize),
}

impl Keeps {
    pub fn most(self) -> usize {
        let spilled = match self.spilled {
            (0, _) => 0,
            // What `pool_room::goes_back` asks for.
            (b, tokens) => b + growth_room(tokens).max(BACK_TO_VRAM_ROOM),
        };
        self.steps.max(self.load).max(spilled)
    }
}

/// The bytes per GPU that file cache keeps from the slots' shared VRAM: what it has `now`, after
/// the load, or, where they share none (`lend` blocks), what it had `at_fit` if that was more.
/// Cache that went in between is free memory already, which only slots that share some took.
pub(crate) fn cache_owed(at_fit: usize, now: usize, lend: usize) -> usize {
    if lend == 0 { now.max(at_fit) } else { now }
}

/// Whether the history's `owed` chunks are tried again: no image needs them (`idle`), and the
/// last try was at least [`RETRY`] ago (`since`; `None`: never).
pub(crate) fn tries_again(owed: usize, idle: bool, since: Option<Duration>) -> bool {
    owed > 0 && idle && since.is_none_or(|s| s >= RETRY)
}

/// How long an idle worker waits before it tries again what did not work: a step buffer that
/// stays (`drop_failed`), chunks `owed` to the history, a slot whose move failed part-way
/// (`half`). `None`: nothing is left to do.
pub(crate) fn idle_retry(drop_failed: bool, owed: usize, half: bool) -> Option<Duration> {
    (drop_failed || owed > 0 || half).then_some(RETRY)
}

/// Of the `extra` bytes an image's step takes past the `compute` bytes of the others', those a
/// cache without shared slots leaves free: all where the context's `kv` bytes still fit beside
/// them in `free`, else what is left. The step takes host memory for the rest, so an image
/// never keeps a text server from starting.
pub(crate) fn image_held(extra: usize, free: usize, compute: usize, kv: usize) -> usize {
    extra.min(free.saturating_sub(compute.saturating_add(kv)))
}

/// The blocks of VRAM the slots get and whether an image's room stays free beside them, from
/// what fits with that room (`with`) and without (`without`): the room is held where all
/// (`all`) slots fit beside it. Slots that share give it up when an image comes; without a
/// host tier (`tiered`) slots that only fit without it get all, and the image's step takes
/// host memory.
pub(crate) fn slots_beside_image(
    (with, without): (usize, usize),
    all: usize,
    shares: bool,
    tiered: bool,
) -> (usize, bool) {
    if with >= all {
        (with, true)
    } else if shares || (!tiered && without >= all) {
        (without, false)
    } else {
        (with, true)
    }
}

/// What the tensor-parallel fit holds free for the tower's scratch at the largest image.
pub(crate) fn scratch_held(lean: bool, scratch: usize) -> usize {
    if lean { 0 } else { scratch }
}

/// What the expert cache of a GPU pair's rank keeps free for the tower's scratch at the largest
/// image (#1489). For a Pixtral tower (NemoChonk's) with `--mmproj-mode ram` nothing, so the
/// experts have the VRAM they have without a tower: an image takes what the steps leave free when
/// it comes ([`CacheSteps`]), VRAM of the cache's slots ([`Desk`], #1527) and host memory for the
/// rest. Other towers keep their room.
pub(crate) fn cache_scratch(
    pair: bool,
    tower: Option<Projector>,
    mode: MmprojMode,
    scratch: usize,
) -> usize {
    if pair && tower == Some(Projector::Pixtral) && mode == MmprojMode::Ram {
        0
    } else {
        scratch
    }
}

/// What the step buffers of a GPU whose expert cache kept nothing for images may take
/// ([`cache_scratch`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CacheSteps {
    /// Beside the cache.
    pub planned: usize,
    /// While the cache is lent to a long prompt: its step's buffer, and the reserve the lend
    /// keeps free for what that was measured short of.
    pub lent: usize,
}

impl CacheSteps {
    /// What they may still take, `held` bytes of them allocated.
    pub fn left(&self, lent: bool, held: usize) -> usize {
        let most = if lent {
            self.lent.max(self.planned)
        } else {
            self.planned
        };
        most.saturating_sub(held)
    }
}

/// A step buffer's bytes over the context, about a line: measured at two contexts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ImageLine {
    at: (usize, usize),
    slope: f64,
}

impl ImageLine {
    /// Through `(context, bytes)` at `a` and at the longer `b`.
    pub fn through(a: (usize, usize), b: (usize, usize)) -> Self {
        let slope = match b.0.saturating_sub(a.0) {
            0 => 0.0,
            d => b.1.saturating_sub(a.1) as f64 / d as f64,
        };
        Self { at: b, slope }
    }

    pub fn bytes(&self, ctx: usize) -> usize {
        let d = ctx as f64 - self.at.0 as f64;
        (self.at.1 as f64 + self.slope * d).max(0.0) as usize
    }
}

/// The step buffers with prompt steps' copies of their chats' spans (#1153) over the span, and
/// what the fit planned for each: past the span that fits there, a prompt borrows the rest from
/// the slots' shared chunks while it is read (#1409).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CopyRoom {
    /// Each buffer (mixed, decode, MTP decode, MTP mixed) with the copies; `None`: a buffer
    /// whose steps copy nothing.
    pub with: [Option<ImageLine>; 4],
    /// Each buffer's planned bytes.
    pub planned: [usize; 4],
    /// The longest span copied without borrowing.
    pub upto: usize,
}

impl CopyRoom {
    /// Bytes past the plan that a copy of a span of `span` tokens takes.
    pub fn extra(&self, span: usize) -> usize {
        if span <= self.upto {
            return 0;
        }
        (self.with.iter().zip(&self.planned))
            .filter_map(|(w, &p)| w.map(|w| w.bytes(span).saturating_sub(p)))
            .sum()
    }

    /// The longest span up to `want` tokens whose copy fits with `given` bytes borrowed (whole
    /// steps of `step` tokens), never below [`Self::upto`].
    pub fn reach(&self, want: usize, given: usize, step: usize) -> usize {
        let mut span = want;
        while span > self.upto && self.extra(span) > given {
            span = span.saturating_sub(step.max(1));
        }
        span.max(self.upto)
    }
}

/// The step buffers' room per GPU as the fit planned it, and what images and long prompts
/// added since.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StepRoom {
    /// Every step buffer at the asked context.
    pub compute: usize,
    /// The mixed steps' among them, which an image's step shares.
    pub mixed: usize,
    /// The largest image's step (`None`: no image runs whole, or its room is in `compute`).
    pub image: Option<ImageLine>,
    /// The prompt steps' copies (`None`: the slots share no VRAM, or nothing is copied).
    pub copies: Option<CopyRoom>,
    /// Bytes the shared chunks gave up so far.
    pub given: usize,
}

impl StepRoom {
    /// What a step takes past the planned mixed buffer: images ending at `depths`, beside
    /// other prompt chunks or not.
    pub fn extra(&self, depths: &[usize], others: bool) -> usize {
        let Some(line) = self.image.filter(|_| !depths.is_empty()) else {
            return 0;
        };
        let images: usize = depths.iter().map(|&d| line.bytes(d)).sum();
        let all = images + if others { self.mixed } else { 0 };
        all.saturating_sub(self.mixed)
    }

    /// The chunks of `chunk` bytes per GPU the slots still have to give up for `extra` bytes.
    pub fn chunks(&self, extra: usize, chunk: usize) -> usize {
        extra.saturating_sub(self.given).div_ceil(chunk.max(1))
    }

    /// Of the chunks given up, those that go back with `free` bytes free once the image's
    /// buffer is gone and `held` bytes of step buffers are left: what the plan without images
    /// has not taken yet stays free, and the pool's growth in a step of `tokens` tokens.
    pub fn back(&self, free: usize, held: usize, tokens: usize, chunk: usize) -> usize {
        let plan = Self { given: 0, ..*self };
        let given = self.given / chunk.max(1);
        chunks_back(given, free, plan.kept(held, tokens), chunk)
    }

    /// What the step buffers may still take, `held` bytes of them allocated.
    pub fn left(&self, held: usize) -> usize {
        (self.compute + self.given).saturating_sub(held)
    }

    /// What an image being read leaves free past [`GROWTH_ROOM_MIN`]: [`Self::left`], and the
    /// room ggml's pool may grow by in a step of `tokens` tokens beside it, which ends the
    /// process when it finds none.
    pub fn kept(&self, held: usize, tokens: usize) -> usize {
        self.left(held) + (growth_room(tokens) - GROWTH_ROOM_MIN)
    }
}

/// How `device` blocks of VRAM go to `n_seqs` slots of `slot_blocks`: each slot's own first
/// blocks (whole rounds of `round`), or, where they do not all fit and the slots can share
/// (`shares`), the blocks they share. A state still partly in host memory (`spilled`) leaves
/// nothing to share: its rings took the room.
pub(crate) fn slot_share(
    device: usize,
    n_seqs: usize,
    slot_blocks: usize,
    round: usize,
    spilled: bool,
    shares: bool,
) -> (usize, usize) {
    let fixed = (device / n_seqs.max(1) / round * round).min(slot_blocks);
    if !spilled && fixed < slot_blocks && shares {
        let lend = (device / round * round).min(n_seqs * slot_blocks);
        if lend > 0 {
            return (0, lend);
        }
    }
    (fixed, 0)
}

/// Whether a load goes on with none of the slots' history in VRAM: only with a host tier
/// (`auto`) to hold it all, where the decode state had spilled already or where images take the
/// room (`image_step` tokens, 0: none). `--mmproj-mode vram` beside a long context is such a
/// load. Without images a load that finds no room stops with an error.
pub(crate) fn host_only(auto: bool, was_spilled: bool, image_step: usize) -> bool {
    auto && (was_spilled || image_step > 0)
}

/// Whether sliding-window rings that are all in VRAM may spill after all: the history gets no
/// part there (`share`, [`slot_share`]), and a host tier (`auto`) can hold it. They give up what
/// the step buffers are short of, if anything. Where images take the room ([`host_only`]) only
/// if the buffers are short (`room` blocks fit beside them).
pub(crate) fn spills_late(
    auto: bool,
    image_step: usize,
    room: usize,
    share: (usize, usize),
) -> bool {
    auto && share == (0, 0) && (image_step == 0 || room == 0)
}

/// Whether the step buffers go after an image's step: when the image grew them (`before`: their
/// bytes ahead of its first step) or the slots' history gave VRAM up for them (`given`).
/// Nothing of an image stays in VRAM once its tokens are read.
pub(crate) fn drops_steps(before: Option<usize>, now: usize, given: usize) -> bool {
    given > 0 || before.is_some_and(|b| now > b)
}

/// Whether a decode state that spilled beside the load's reserve is wholly in VRAM once its
/// rings had all but the step buffers' room: rings that ran short leave none, so `room` blocks
/// left over, at least one chunk of `round`, mean every ring fits.
pub(crate) fn rings_fit(room: usize, round: usize) -> bool {
    room >= round
}

#[cfg(test)]
mod tests;
