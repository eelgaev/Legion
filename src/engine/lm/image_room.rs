//! What images may take of the VRAM the chats' history lives in, under tensor parallelism on
//! this machine's GPUs (#1488). With a tower and no image in use the history keeps what it has
//! without one: the rings are the text's (`ring_image`), Gemma 4's tower leaves its matrices in
//! host memory, and no room is held for its scratch, which goes where it fits
//! ([`crate::vision::place`]). A step that runs a large image deep in a chat needs more than the
//! prompt steps the cache was sized beside (its masks: image tokens x context); the slots'
//! shared chunks give that up when such a step comes ([`StepRoom::chunks`]). Pure.

/// Whether images take as little VRAM as they can: tensor parallelism on this machine's GPUs
/// (`local_tp`), a GPU tower loaded before the cache (`early`), and images that run whole
/// (`image_step` tokens; Gemma 4).
pub(crate) fn lean(local_tp: bool, early: bool, image_step: usize) -> bool {
    local_tp && early && image_step > 0
}

/// What the tensor-parallel fit holds free for the tower's scratch at the largest image.
pub(crate) fn scratch_held(lean: bool, scratch: usize) -> usize {
    if lean { 0 } else { scratch }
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

/// The step buffers' room per GPU as the fit planned it, and what images added since.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StepRoom {
    /// Every step buffer at the asked context.
    pub compute: usize,
    /// The mixed steps' among them, which an image's step shares.
    pub mixed: usize,
    /// The largest image's step (`None`: no image runs whole, or its room is in `compute`).
    pub image: Option<ImageLine>,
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

    /// What the step buffers may still take, `held` bytes of them allocated: a tower's scratch
    /// leaves it free.
    pub fn left(&self, held: usize) -> usize {
        (self.compute + self.given).saturating_sub(held)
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

/// Whether a decode state that spilled beside the load's reserve is wholly in VRAM once its
/// rings had all but the step buffers' room: rings that ran short leave none, so `room` blocks
/// left over, at least one chunk of `round`, mean every ring fits.
pub(crate) fn rings_fit(room: usize, round: usize) -> bool {
    room >= round
}

#[cfg(test)]
mod tests;
