//! Which bytes of a spilled decode state get the VRAM (#1131).
//!
//! A decode state that does not fit beside the weights spills its sliding-window rings into
//! pinned host memory (`residency::cuda::spill_type_keeping`). Mapped back to back, VRAM first,
//! the buffer's first tensors (whole layers, every sequence's ring) were in VRAM and the rest in
//! host memory: a sequence's sliding-window layers read their keys mostly over the link,
//! whichever ring it had. Gemma 4 31B on two V100s at 16 sequences: 92 of a verify step's 100
//! ring gathers came from host memory, ~17.5 us each instead of ~4.5 us from VRAM.
//!
//! Sequences take free rings lowest first, so one or a few users run on the first rings. With a
//! [`RingPlan`] of the pool's tensors the spill buffer gives its VRAM by ring instead: the
//! layers an MTP head reads in every draft pass whole (as before), then ring 0 of every layer,
//! ring 1, and so on; tensors without rings last. Only where the bytes live changes: the same
//! tensors, the same addresses, the same kernels, so outputs are the same.

use std::sync::Mutex;

#[cfg(test)]
mod tests;

/// One tensor of a KV pool's buffer, in allocation order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanTensor {
    /// The whole tensor's bytes (every GPU's share together under tensor parallelism).
    pub bytes: usize,
    /// Rings it holds back to back (0: not a ring tensor).
    pub rings: usize,
    /// Read in every MTP draft pass: all of it before any ring of the others.
    pub hot: bool,
}

/// A KV pool's tensors as its buffer allocates them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RingPlan {
    pub tensors: Vec<PlanTensor>,
}

static PLAN: Mutex<Option<RingPlan>> = Mutex::new(None);

/// Sets the plan the next decode-state spill buffers follow, until [`clear`]. The pool sets
/// it around its allocation only.
pub fn set(plan: RingPlan) {
    *PLAN.lock().unwrap() = Some(plan);
}

/// Drops the plan: spill buffers are VRAM first again.
pub fn clear() {
    *PLAN.lock().unwrap() = None;
}

/// The plan set now.
pub fn current() -> Option<RingPlan> {
    PLAN.lock().unwrap().clone()
}

/// The byte ranges of one GPU's buffer in the order they get VRAM, under `plan`: each tensor
/// is `1/share` of its bytes on this GPU, packed from 0 at `align` (as ggml allocates a
/// context's tensors). `None` when the plan does not describe a buffer of `total` bytes (its
/// tensors would end past it, or a ring tensor does not split evenly).
pub fn ranges(
    plan: &RingPlan,
    share: usize,
    align: usize,
    total: usize,
) -> Option<Vec<(usize, usize)>> {
    let (share, align) = (share.max(1), align.max(1));
    let mut placed = Vec::with_capacity(plan.tensors.len());
    let mut off = 0usize;
    for t in &plan.tensors {
        let bytes = if t.rings > 0 {
            if t.bytes % share != 0 || (t.bytes / share) % t.rings != 0 {
                return None;
            }
            t.bytes / share
        } else {
            t.bytes.div_ceil(share)
        };
        placed.push((off, bytes, *t));
        off = (off + bytes).div_ceil(align) * align;
    }
    if placed.iter().any(|&(o, b, _)| o + b > total) {
        return None;
    }
    let mut out = Vec::new();
    for &(o, b, t) in &placed {
        if t.hot && b > 0 {
            out.push((o, b));
        }
    }
    let max_rings = placed.iter().map(|p| p.2.rings).max().unwrap_or(0);
    for r in 0..max_rings {
        for &(o, b, t) in &placed {
            if !t.hot && r < t.rings {
                let per = b / t.rings;
                if per > 0 {
                    out.push((o + r * per, per));
                }
            }
        }
    }
    for &(o, b, t) in &placed {
        if !t.hot && t.rings == 0 && b > 0 {
            out.push((o, b));
        }
    }
    Some(out)
}

/// Per granule of a `total`-byte buffer (`gran` bytes each), whether it is VRAM: `ranges` in
/// order take the granules they touch while `budget` bytes (whole granules) last.
pub fn granules(ranges: &[(usize, usize)], total: usize, gran: usize, budget: usize) -> Vec<bool> {
    let gran = gran.max(1);
    let n = total.div_ceil(gran);
    let mut left = budget / gran;
    let mut vram = vec![false; n];
    'outer: for &(off, len) in ranges {
        if len == 0 {
            continue;
        }
        let (g0, g1) = (off / gran, (off + len).div_ceil(gran).min(n));
        for v in &mut vram[g0..g1] {
            if !*v {
                if left == 0 {
                    break 'outer;
                }
                *v = true;
                left -= 1;
            }
        }
    }
    vram
}

/// Runs of equal granules: `(first granule, granules, vram)`.
pub fn runs(vram: &[bool]) -> Vec<(usize, usize, bool)> {
    let mut out: Vec<(usize, usize, bool)> = Vec::new();
    for (i, &v) in vram.iter().enumerate() {
        match out.last_mut() {
            Some(last) if last.2 == v => last.1 += 1,
            _ => out.push((i, 1, v)),
        }
    }
    out
}
