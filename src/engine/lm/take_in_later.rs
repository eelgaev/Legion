//! The MTP head's take-in of a prompt's earlier chunks after the prompt's first token (#1375,
//! `legion serve --mtp-take-in-later`, on by default on an integrated GPU).
//!
//! A chunk's take-in ran right after its step (`--mtp-take-in-now`, #1183), so every chunk of a
//! prompt but its last added the head's pieces to the time to the first token: on a GB10 about
//! 2.5 us a token (10 ms per 4,096-token chunk, ~0.3 s of a 123K prompt), for passes whose only
//! output, the head's K/V, the first drafts read after that token. A step of one prompt's chunk
//! alone now leaves its rows in the executor's stash ([`Executor::mtp_stash_rows`], a device
//! copy) instead; the chunk's take-in runs once the prompt's first token is out, before the
//! head's first drafts: the same passes over the same rows in the same order, so the same
//! drafts and output. A prompt that ends at its first token (and whose blocks no later prompt
//! can reuse: no prefix cache, no warm sequences) never runs them.
//!
//! Any other step (another prompt's chunk, decoding sequences, a chunk that does not fit) takes
//! the stashed chunks in first, so no other pass of the head runs between a chunk and its
//! take-in but this prompt's own later chunks', which write other positions.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::{Drafting, Seq, Worker, spec};
use crate::ggml::RowsAt;
use crate::model::core::Executor;
use crate::spec::{DeviceHidden, Draft, DraftRequest};

#[cfg(test)]
mod tests;

/// See the module docs; set at load ([`take_in_later_default`]) and by
/// `--mtp-take-in-later` / `--no-mtp-take-in-later`.
static TAKE_IN_LATER: AtomicBool = AtomicBool::new(false);

/// Sets [`TAKE_IN_LATER`] for the steps run from now on.
pub fn set_take_in_later(on: bool) {
    TAKE_IN_LATER.store(on, Ordering::Relaxed);
}

/// [`TAKE_IN_LATER`] by default: on an integrated GPU (the GB10), whose rows the stash holds in
/// the same memory as everything else. A discrete GPU would hold them in VRAM.
pub fn take_in_later_default(integrated: bool) -> bool {
    integrated
}

fn take_in_later() -> bool {
    TAKE_IN_LATER.load(Ordering::Relaxed)
}

/// Free bytes the stash never takes: the runtime's own on-demand allocations (prompt and
/// verify graph buffers, KV slot backing, the host's share of a unified memory) were sized at
/// load against the free memory then, with [`crate::residency::CACHE_RESERVE`] spare; the
/// stash stays well clear of that.
pub(super) const STASH_FLOOR: usize = 4 << 30;

/// The bytes of rows one prompt may keep in the stash, of the device's `free` bytes now: an
/// eighth, and never below [`STASH_FLOOR`] free after it (a 123K-token prompt's rows on
/// Qwen4-35B-A3B are 4 GB; a GB10 has ~47 GB free with the docs command loaded). A prompt
/// longer than that keeps only the chunks of its last part, the earlier ones are taken in at
/// once; with too little free memory nothing is kept (the take-in runs as before).
pub(super) fn stash_budget(free: usize) -> usize {
    (free / 8).min(free.saturating_sub(STASH_FLOOR))
}

/// Whether a chunk of `len` positions from `start` (of a `prompt`-token prompt) keeps its rows
/// for later, `w` floats a row: its rows to the prompt's end fit `budget` bytes. The rows of the
/// rest of the prompt go into the stash after it, so it must hold them all.
pub(super) fn fits(prompt: usize, start: usize, w: usize, budget: usize) -> bool {
    (prompt - start)
        .saturating_mul(w)
        .saturating_mul(std::mem::size_of::<f32>())
        <= budget
}

/// [`fits`] against the budget of `free` bytes plus the `held` bytes of an empty stash buffer
/// (one the step reserved for this chunk, [`Worker::reserve_stash`]): the buffer the chunk's
/// rows go into counts as free, so a chunk that fit when its step reserved the buffer still
/// fits after the allocation took those bytes.
pub(super) fn keeps(prompt: usize, start: usize, w: usize, free: usize, held: usize) -> bool {
    fits(prompt, start, w, stash_budget(free.saturating_add(held)))
}

/// A prompt chunk whose take-in waits for the prompt's first token.
pub(super) struct StashedTakeIn {
    /// The chunk's first position, and its length.
    start: usize,
    ran: usize,
    /// Its first row in the stash.
    at: usize,
    /// Its last [`spec::TAKE_IN_TAIL`] + 1 rows (or all, if fewer), the rows the head's
    /// take-in reads on the host ([`spec::take_in_host_from`]).
    tail: Vec<f32>,
}

impl Worker {
    /// Whether the rows of `seq`'s chunk of `len` positions from `start` (a step of it alone,
    /// with its rows left on the device, not the prompt's last) may go into the stash
    /// ([`take_in_later`]).
    fn may_stash(&self, seq: &Seq<'_>, start: usize, len: usize) -> bool {
        if !take_in_later()
            || !matches!(self.drafting, Drafting::Mtp(_))
            || !self.exec.mtp_stash_ok()
            || seq.take_in.is_some()
            || len <= spec::TAKE_IN_TAIL + 1
            || start + len >= seq.prompt.len()
        {
            return false;
        }
        if !seq.stashed.is_empty() {
            return true;
        }
        let w = self.exec.mtp_width();
        self.exec.mtp_stash_free()
            && keeps(
                seq.prompt.len(),
                start,
                w,
                self.exec.mtp_stash_device_free(),
                self.exec.mtp_stash_idle_bytes(),
            )
    }

    /// Before a step of `seq`'s chunk of `len` positions alone that leaves its rows on the
    /// device: if they will go into the stash as its first chunk there, the step allocates the
    /// stash while it computes ([`Executor::mtp_stash_reserve`]).
    pub(super) fn reserve_stash(&mut self, seq: &Seq<'_>, len: usize) {
        if seq.stashed.is_empty() && self.may_stash(seq, seq.n_past, len) {
            let w = self.exec.mtp_width();
            self.exec
                .mtp_stash_reserve(w, seq.prompt.len() - seq.n_past);
        }
    }

    /// Keeps the rows of the chunk `seq` just ran (`len` positions; `dev` the rows the step left
    /// on the device, `host` their host copy whose last rows the step read back) for the head's
    /// take-in after the prompt's first token, if it may: returns whether it did (then nothing
    /// takes the chunk in now). Called after a step of that chunk alone.
    pub(super) fn stash_take_in(
        &mut self,
        seq: &mut Seq<'_>,
        len: usize,
        dev: &RowsAt,
        host: &[f32],
    ) -> bool {
        let start = seq.n_past - len;
        if !self.may_stash(seq, start, len) {
            return false;
        }
        let w = self.exec.mtp_width();
        let at = seq.stashed.iter().map(|s| s.ran).sum::<usize>();
        // The stash holds the rows from the prompt's first stashed chunk to its end.
        if self
            .exec
            .mtp_stash_rows(dev, seq.prompt.len() - start)
            .is_none()
        {
            return false;
        }
        let keep = len.min(spec::TAKE_IN_TAIL + 1);
        seq.stashed.push(StashedTakeIn {
            start,
            ran: len,
            at,
            tail: host[(len - keep) * w..len * w].to_vec(),
        });
        true
    }

    /// Runs `seq`'s stashed take-ins, in order ([`Self::stash_take_in`]), and frees the stash.
    pub(super) fn take_in_stashed(&mut self, seq: &mut Seq<'_>) -> Result<(), String> {
        let stashed = std::mem::take(&mut seq.stashed);
        if stashed.is_empty() {
            return Ok(());
        }
        let t = Instant::now();
        let r = run_stashed(&mut self.drafting, &mut self.exec, seq, &stashed);
        self.exec.mtp_stash_done();
        tracing::debug!(
            positions = stashed.iter().map(|s| s.ran).sum::<usize>(),
            chunks = stashed.len(),
            ms = t.elapsed().as_secs_f64() * 1e3,
            "mtp take-in after the first token"
        );
        r
    }

    /// Whether a later prompt may read a finished prompt's head K/V through its blocks (the
    /// radix tree or a warm sequence): a prompt ending at its first token still takes its
    /// stashed chunks in then.
    pub(super) fn blocks_outlive_prompts(&self) -> bool {
        self.radix.is_some() || self.warm_on
    }
}

/// The take-ins of `stashed` for `seq`, one after another, each as the step after its chunk
/// would have run it ([`spec::MtpDrafter::step_rows`] with the rows on the device).
fn run_stashed(
    drafting: &mut Drafting,
    exec: &mut Executor,
    seq: &Seq<'_>,
    stashed: &[StashedTakeIn],
) -> Result<(), String> {
    let Drafting::Mtp(d) = drafting else {
        return Ok(());
    };
    for s in stashed {
        let rows = exec
            .mtp_stash_at(s.at, s.ran)
            .ok_or("an MTP take-in's stashed rows are gone")?;
        let mut scratch = Draft::default();
        let mut one = [DraftRequest {
            seq: seq.id,
            tokens: &seq.history,
            start: s.start,
            ran: s.ran,
            hidden: vec![&s.tail[..]],
            max: 0,
            out: &mut scratch,
        }];
        let layers = [rows];
        let dev = DeviceHidden {
            layers: &layers,
            first: &[0],
            paths: &[],
        };
        d.step_rows(exec, &mut one, &[&seq.blocks], &[seq.ring], Some(&dev))?;
    }
    Ok(())
}
