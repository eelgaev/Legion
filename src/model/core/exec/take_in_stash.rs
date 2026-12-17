//! The rows of a prompt's earlier chunks, kept on the device for the MTP head's take-in after
//! the prompt's first token (#1375, `legion serve --mtp-take-in-later`).
//!
//! A chunk's take-in (the head's pieces over its rows) ran right after the chunk's step, inside
//! the time to the first token: on a GB10 ~2.5 us a token, 10 ms of an 8K prompt's 4,096-token
//! chunk and ~0.3 s of a 123K prompt. Its input, the step's captured rows, is gone once the next
//! step runs, so the engine copies a chunk's rows here instead (a device copy, ~0.3 us a token)
//! and runs the same take-ins, in the same order and from the same rows, once the prompt's first
//! token is out: before the head's first drafts, or before any other pass of the head.
//!
//! One prompt holds the stash at a time; it is one buffer on the last stage's device, sized at
//! the prompt's first stashed chunk for the rows up to the prompt's end.

use crate::ggml::{Context, RowsAt, types};

use super::Executor;

/// The stash buffer and its rows.
#[derive(Default)]
pub(super) struct TakeInStash {
    /// One F32 tensor `[width, cap]`, named "stash".
    ctx: Option<Context>,
    /// Rows written so far by the prompt holding it (0: free).
    used: usize,
    /// The buffer the next one-stage step allocates while it computes, `(width, rows)`
    /// ([`Executor::mtp_stash_reserve`]).
    want: Option<(usize, usize)>,
}

impl TakeInStash {
    /// The stash tensor's rows, if allocated.
    fn rows(&self) -> Option<RowsAt> {
        self.ctx.as_ref()?.tensor("stash")?.rows_at()
    }

    /// Whether it holds a buffer of `rows` rows of `width` at least.
    fn holds(&self, width: usize, rows: usize) -> bool {
        self.rows()
            .is_some_and(|r| r.width == width && rows <= r.rows)
    }

    /// Whether the next step allocates a buffer while it computes.
    pub(super) fn wanted(&self) -> bool {
        self.want.is_some()
    }
}

impl Executor {
    /// Asks the next step, a prompt chunk whose rows go into the empty stash, to allocate a
    /// buffer of `rows` rows of `width` floats for them while it computes, where the stash holds
    /// none that big: on a GB10 an allocation takes ~30 ms a GB, which the first chunk's
    /// [`Self::mtp_stash_rows`] would add to the prompt's time otherwise.
    pub fn mtp_stash_reserve(&mut self, width: usize, rows: usize) {
        let st = &mut self.take_in_stash;
        st.want = (st.used == 0 && !st.holds(width, rows)).then_some((width, rows));
    }

    /// Allocates the buffer [`Self::mtp_stash_reserve`] asked for, if any (a step calls it
    /// after its launch).
    pub(super) fn mtp_stash_alloc_wanted(&mut self) {
        if let Some((width, rows)) = self.take_in_stash.want.take() {
            self.mtp_stash_alloc(width, rows);
        }
    }

    /// A stash buffer of `rows` rows of `width` floats in place of the one held, which holds no
    /// rows (the stash is empty whenever it allocates) and goes first, so the two never take
    /// memory together. False if the allocation failed (then there is none).
    fn mtp_stash_alloc(&mut self, width: usize, rows: usize) -> bool {
        debug_assert_eq!(self.take_in_stash.used, 0);
        self.take_in_stash.ctx = None;
        let t = std::time::Instant::now();
        let ctx = Context::new(1, 0);
        ctx.new_tensor(types::F32, &[width as i64, rows as i64])
            .named("stash");
        let buft = self.last().backend.buffer_type();
        if let Err(e) = ctx.alloc_tensors(buft) {
            tracing::debug!(error = %e, "no MTP take-in stash: taking chunks in now");
            return false;
        }
        self.take_in_stash.ctx = Some(ctx);
        tracing::debug!(
            mib = (width * rows * 4) >> 20,
            ms = t.elapsed().as_secs_f64() * 1e3,
            "mtp take-in stash allocated"
        );
        true
    }

    /// Copies `src` (a chunk's rows a step left on the device, [`Self::set_hidden_on_device`])
    /// into the stash after the rows it holds, on the last stage's stream before anything else
    /// queued there runs (the next step overwrites `src`). `cap`: the rows the stash must hold
    /// for its prompt, counted from its first stashed row; used when the stash is empty, which
    /// allocates it (or a bigger one) then, if the step did not. Returns the rows the copy
    /// fills; `None` (nothing queued): no room or no buffer, take the chunk in now.
    pub fn mtp_stash_rows(&mut self, src: &RowsAt, cap: usize) -> Option<RowsAt> {
        self.take_in_stash.want = None;
        let at = self.take_in_stash.used;
        // A prompt's first chunk: room for every row to its end.
        let need = if at == 0 {
            cap.max(src.rows)
        } else {
            at + src.rows
        };
        if !self.take_in_stash.holds(src.width, need)
            && (at > 0 || !self.mtp_stash_alloc(src.width, need))
        {
            return None;
        }
        let dst = self.take_in_stash.rows()?.slice(at, src.rows);
        // SAFETY: `src` holds the step's rows until the next step on this stream writes them,
        // which runs after the copy; `dst` is the stash's, which only take-ins read, after the
        // stage's stream is synchronized (`mtp_pass_fly`) or on that stream.
        unsafe { self.last().backend.copy_rows(src, &dst) };
        self.take_in_stash.used = at + src.rows;
        Some(dst)
    }

    /// The stash's rows `at..at + n` ([`Self::mtp_stash_rows`] returned them before).
    pub fn mtp_stash_at(&self, at: usize, n: usize) -> Option<RowsAt> {
        let r = self.take_in_stash.rows()?;
        (at + n <= self.take_in_stash.used).then(|| r.slice(at, n))
    }

    /// Whether the stash holds no prompt's rows.
    pub fn mtp_stash_free(&self) -> bool {
        self.take_in_stash.used == 0
    }

    /// The bytes of the stash buffer while it holds no prompt's rows (a step's reservation,
    /// [`Self::mtp_stash_reserve`]); 0 when it holds rows or there is none.
    pub fn mtp_stash_idle_bytes(&self) -> usize {
        match self.take_in_stash.used {
            0 => self.take_in_stash.rows().map_or(0, |r| r.nbytes()),
            _ => 0,
        }
    }

    /// The free bytes of the device the stash is on (the last stage's).
    pub fn mtp_stash_device_free(&self) -> usize {
        self.last().backend.device().memory().0
    }

    /// Whether a prompt's chunk rows may go into the stash at all: the head takes them in from
    /// the device ([`Self::mtp_rows_device`]) on this machine alone (over machines every rank
    /// would keep its own).
    pub fn mtp_stash_ok(&self) -> bool {
        self.tp.is_none() && self.remote.is_none() && self.mtp_rows_device().is_some()
    }

    /// The stash's prompt is done with it (taken in or dropped): its buffer goes back to the
    /// device, so between prompts the stash holds no memory the load-time sizing did not plan
    /// for.
    pub fn mtp_stash_done(&mut self) {
        self.take_in_stash.used = 0;
        self.take_in_stash.want = None;
        if self.take_in_stash.ctx.is_some() {
            // Its copies and readers are queued on the stage's stream: done before it goes.
            (self.stages.last_mut().expect("at least one stage"))
                .backend
                .synchronize();
            self.take_in_stash.ctx = None;
        }
    }

    /// A buffer a step allocated ([`Self::mtp_stash_reserve`]) that no chunk's rows went into
    /// (nothing was queued on it): back to the device.
    pub fn mtp_stash_drop_idle(&mut self) {
        if self.take_in_stash.used == 0 {
            self.take_in_stash.want = None;
            self.take_in_stash.ctx = None;
        }
    }
}
