//! The logits of a scored prompt tail ([`Logits::Tail`], prompt log probabilities), computed after
//! the step a few rows at a time (#1468).
//!
//! In the step's graph they took memory the load never saw. On a V100 ggml-cuda multiplies a
//! quantized head by 64 columns or more through cuBLAS, over an F16 copy of the whole weight in its
//! memory pool, and the pool keeps what it once took: 1,536 MiB in one allocation for
//! NemoChonk's head (262,144 x 3,072), where the expert cache had left some 700 MiB. ggml aborts the
//! process when its pool cannot grow. The logits themselves are a vocabulary of F32 a row, 512
//! MiB for a 512-token prompt chunk, on any GPU.
//!
//! From [`TAIL_PIECE`] output rows on, a step's graph now ends in the tail's head input
//! (`[n_embd, rows]`, 6 MiB for that chunk), which goes to the host. After the step the head
//! runs over [`TAIL_PIECE`] of those rows at a time (or [`volta_rows`]), on a V100 over [`VOCAB_PIECE`] vocabulary rows at
//! a time too, in a buffer that lives until the step returns, and each row of logits goes to the
//! reader the engine set ([`Executor::set_tail_use`]), which keeps the scores, not the row.
//!
//! The scores keep their bits: see [`Head`]. A head whose bits may depend on the pieces runs over all
//! the rows at once, as in the step's graph, and in smaller pieces only when even unified
//! memory does not hold that.
//!
//! The pieces' memory comes from where a step's does: the free VRAM, less the room ggml-cuda's
//! pool may want ([`pool_room`]); then the steps' kept compute buffers
//! ([`Executor::release_compute`]); then unified memory.
//! Should all of that fail, the step still stands and only the scored requests get the error
//! ([`StepOutput::tail_error`]).
//!
//! [`Logits::Tail`]: crate::model::core::Logits::Tail

use std::sync::Arc;

use super::{Executor, Stage, read_rows, spill_type};
use crate::ggml::{ComputeAllocator, Context, DeviceKind, GgmlError, pool_room, types};
use crate::hw::per_device;
use crate::model::cluster_select::argmax_row;
use crate::model::core::{GroupShape, Model, ModelError, StepOutput, TAIL_PIECE, dense_twins};
use crate::model::tu_mmq::ggml_unsplit;

#[cfg(test)]
mod tests;

/// A tail of this many rows finds no memory (0: none), for the engine's tests.
#[cfg(test)]
pub(crate) static FAIL_TAIL_ROWS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Reads one row of a tail: its place among the step's logits rows and its values. Returns
/// whether the row itself is wanted too ([`StepOutput::rows`]). Called from several threads.
pub type TailRead = Arc<dyn Fn(usize, &[f32]) -> bool + Send + Sync>;

/// What becomes of the logits of a long scored tail.
#[derive(Clone, Default)]
pub enum TailUse {
    /// Every row comes back whole, as any other row.
    #[default]
    Whole,
    /// Nobody reads them (a rank that does not sample): not computed.
    Unread,
    Read(TailRead),
}

/// The head input of one micro-chunk's tail rows, on the host until the step is over.
pub(super) struct TailRows {
    /// Every row's place among the step's logits rows.
    pub at: Vec<usize>,
    /// `[rows][n_embd]`.
    pub x: Vec<f32>,
    /// The step's tokens, and whether they were a prompt's: what picks the head's copy
    /// (`--head-fp8`).
    pub tokens: usize,
    pub prompt: bool,
}

/// How the bits of a row's logits depend on the pieces the head runs in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Head {
    /// Not at all from [`ALIKE_MIN`] rows a piece on: a GGUF-quantized matmul whose MMQ tiles each
    /// run whole on a CTA ([`ggml_unsplit`]), one sum over the weight's blocks in order.
    Alike,
    /// The same on a V100, where [`TAIL_PIECE`] rows or more go through cuBLAS over an F16 copy of
    /// the weight and fewer through MMQ. cuBLAS changes kernels, and with them the last bits, with
    /// the shape: pieces of exactly `rows` rows ([`volta_rows`]) by [`VOCAB_PIECE`] rows of the
    /// weight have the bits of 96 to 512 rows by the whole weight.
    Volta { rows: usize },
    /// They may: cuBLAS or a kernel of Legion's chosen by the number of rows, an
    /// architecture's own head.
    Other,
}

/// One way to run the head over a tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rung {
    /// Rows at a time.
    rows: usize,
    /// Vocabulary rows at a time (0: all).
    vocab: usize,
    /// The logits in unified memory instead of VRAM.
    spill: bool,
    /// After the steps' compute buffers were released ([`Executor::release_compute`]).
    drop_kept: bool,
}

/// The fewest rows of a piece of a [`Head::Alike`] head: past the 8 ggml-cuda runs as matvecs.
const ALIKE_MIN: usize = 16;

/// Vocabulary rows of a [`Head::Volta`] head at a time: their F16 copy takes 48 MiB of
/// ggml-cuda's pool at 3,072 values a row, as much as a prompt step's own widest matrices.
const VOCAB_PIECE: usize = 8192;

/// Rows of a [`Head::Volta`] piece of a head of `k` values a row: 64, but 128 past 4,096 values,
/// where cuBLAS runs 64 on another kernel. Compared bit for bit with 512 rows by the whole of
/// Q8_0 heads of 1,024 to 6,144 values and 131,072 to 262,144 rows. (At 5,376 by 262,144, Gemma 4
/// 31B's, the whole weight takes that other kernel up to 95 rows: such short tails differ from
/// it in the last bits.)
fn volta_rows(k: usize) -> usize {
    if k > 4096 { 128 } else { 64 }
}

/// The ways to run a head over `n` rows, best first. `spill`: the stage has unified memory to
/// spill into.
fn rungs(n: usize, head: Head, spill: bool) -> Vec<Rung> {
    let halves = |from: usize, least: usize| {
        std::iter::successors(Some(from), move |&r| {
            (r > least).then(|| (r / 2).max(least))
        })
    };
    let vram = |rows, vocab, drop_kept| Rung {
        rows,
        vocab,
        spill: false,
        drop_kept,
    };
    let spilled = |rows, vocab| {
        spill.then_some(Rung {
            rows,
            vocab,
            spill: true,
            drop_kept: true,
        })
    };
    let mut v = Vec::new();
    match head {
        Head::Alike => {
            v.extend(halves(TAIL_PIECE, ALIKE_MIN).map(|r| vram(r, 0, false)));
            v.extend(halves(TAIL_PIECE, ALIKE_MIN).map(|r| vram(r, 0, true)));
            v.extend(spilled(ALIKE_MIN, 0));
        }
        Head::Volta { rows } => {
            v.push(vram(rows, VOCAB_PIECE, false));
            v.push(vram(rows, VOCAB_PIECE, true));
            v.extend(spilled(rows, VOCAB_PIECE));
            // MMQ's logits: a little apart from the others', better than none.
            v.push(vram(ALIKE_MIN, 0, true));
            v.extend(spilled(ALIKE_MIN, 0));
        }
        Head::Other => {
            // As the step's graph ran it, wherever that fits; then what did not run before.
            v.extend([vram(n, 0, false), vram(n, 0, true)]);
            v.extend(spilled(n, 0));
            v.extend(halves(n, 8.min(n)).skip(1).map(|r| vram(r, 0, true)));
            v.extend(spilled(8.min(n), 0));
        }
    }
    v
}

/// The pieces of `n` rows, `per` at a time: each one's first row, and how many of its rows an
/// earlier piece had. All are `per` rows long (one graph): the last one starts early, and fewer
/// rows than one piece are followed by rows of zeros.
fn pieces(n: usize, per: usize) -> Vec<(usize, usize)> {
    (0..n.div_ceil(per))
        .map(|i| {
            let first = (i * per).min(n.saturating_sub(per));
            (first, i * per - first)
        })
        .collect()
}

/// What ggml-cuda's pool holds besides the head's input while it runs a head of `k` values a row,
/// `vocab` rows at a time, over `rows` rows on a V100 (elsewhere: nothing to speak of): the
/// weight's F16 copy and the input's from [`TAIL_PIECE`] rows on for a quantized head; for a
/// BF16 one its F32 copy past 8 rows, 512 MiB of it at a time.
fn pool_copy(quantized: bool, bf16: bool, k: usize, vocab: usize, rows: usize) -> usize {
    if quantized && rows >= TAIL_PIECE {
        2 * k * (vocab + rows)
    } else if bf16 && rows > 8 {
        (4 * k * vocab).min(512 << 20) + 4 * k * rows
    } else {
        0
    }
}

/// `f` of `0..n` on up to 16 threads, in order.
fn on_threads<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |p| p.get())
        .min(16)
        .min(n);
    if threads <= 1 {
        return (0..n).map(f).collect();
    }
    let pin = &crate::hw::host_core::off_host_core(&[]);
    std::thread::scope(|scope| {
        let f = &f;
        let runs: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    crate::hw::host_core::pin_helper(pin);
                    (n * t / threads..n * (t + 1) / threads)
                        .map(f)
                        .collect::<Vec<T>>()
                })
            })
            .collect();
        (runs.into_iter())
            .flat_map(|r| r.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    })
}

/// A micro-chunk's output rows were read into `out` from `first_row` on, but for its long tails'
/// (whose head input is `x`): opens their places among them, empty rows whose pick (0) says nothing yet.
pub(super) fn leave_room(
    shape: &[GroupShape],
    first_row: usize,
    x: Vec<f32>,
    out: &mut StepOutput,
) -> TailRows {
    let mut argmax = out.argmax.split_off(first_row).into_iter();
    let mut rows = out.rows.split_off(first_row).into_iter();
    let mut at = Vec::new();
    for g in shape {
        for _ in 0..g.out_rows() {
            let (t, row) = if g.tail_apart {
                at.push(out.rows.len());
                (0, Vec::new())
            } else {
                (
                    argmax.next().expect("an argmax per row"),
                    rows.next().expect("a row per output"),
                )
            };
            out.argmax.push(t);
            out.rows.push(row);
        }
    }
    TailRows {
        at,
        x,
        tokens: shape.iter().map(GroupShape::tokens).sum(),
        prompt: dense_twins::prompt_rows(shape.iter().map(|g| (g.n_tok, g.verify))),
    }
}

impl Executor {
    /// What the steps from now on do with the logits of the scored tails
    /// ([`Logits::Tail`](crate::model::core::Logits::Tail)) of steps of [`TAIL_PIECE`] output
    /// rows or more; other steps return their rows whole.
    pub fn set_tail_use(&mut self, u: TailUse) {
        self.tail_use = u;
    }

    /// The end of a step: the logits of the tails its graphs left out (`Self::tails`), read as
    /// [`Self::set_tail_use`] says. A failure is the scored requests' alone
    /// ([`StepOutput::tail_error`]).
    pub(super) fn run_tails(&mut self, out: &mut StepOutput) {
        for t in std::mem::take(&mut self.tails) {
            if matches!(self.tail_use, TailUse::Unread) || out.tail_error.is_some() {
                continue;
            }
            if let Err(e) = self.run_tail(&t, out) {
                tracing::warn!(rows = t.at.len(), error = %e, "prompt log probabilities failed");
                out.tail_error = Some(e.to_string());
            }
        }
    }

    /// The kind of head the last stage has for `n` rows, and whether a V100 runs it.
    fn tail_head(&self, n: usize) -> (Head, bool) {
        let backend = &self.stages[self.stages.len() - 1].backend;
        if backend.device().kind() == DeviceKind::Cpu {
            return (Head::Other, false);
        }
        // Tensor parallelism in one process: every GPU of it, which hold the head whole each or
        // their rows of it. Devices of no known index: any GPU there is.
        let mut devs: Vec<usize> = (backend.devices().into_iter())
            .filter_map(|d| d.discrete_cuda())
            .collect();
        if devs.len() < backend.n_devices() {
            devs = (0..).take_while(|&d| per_device::cc(d).is_some()).collect();
        }
        let volta = (devs.iter()).any(|&d| matches!(per_device::cc(d), Some((7, 0..=4))));
        let Some(w) = self.model.plain_head() else {
            return (Head::Other, volta);
        };
        if volta {
            let rows = volta_rows(w.ne()[0] as usize);
            return (Head::Volta { rows }, true);
        }
        let rows = (w.ne()[1] as u64 / backend.n_devices() as u64).next_multiple_of(128) as i64;
        let whole_tiles = |&d: &usize| {
            let sms = per_device::sm_count(d) as i64;
            [n, TAIL_PIECE, TAIL_PIECE / 2, ALIKE_MIN]
                .into_iter()
                .all(|n| ggml_unsplit(rows, n as i64, sms))
        };
        let alike = !devs.is_empty() && devs.iter().all(whole_tiles);
        (if alike { Head::Alike } else { Head::Other }, false)
    }

    fn run_tail(&mut self, t: &TailRows, out: &mut StepOutput) -> Result<(), ModelError> {
        let s = self.stages.len() - 1;
        let (head, volta) = self.tail_head(t.at.len());
        #[cfg(test)]
        if t.at.len() == FAIL_TAIL_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(ModelError::TailOutOfMemory {
                device: self.stages[s].backend.name(),
                free_mib: 0,
                error: "a test's".into(),
            });
        }
        let ways = rungs(t.at.len(), head, spill_type(&self.stages[s]).is_some());
        // Rows left on the device are in a kept graph's buffer.
        let may_drop = out.hidden_dev.is_empty();
        let mut last = None;
        let mut released = false;
        for w in ways.into_iter().filter(|w| may_drop || !w.drop_kept) {
            if w.drop_kept && !std::mem::replace(&mut released, true) {
                // As an idle engine gives them back (`--auto-recover-memory`): the graphs and
                // the buffers they share. The next steps build theirs again.
                let bytes = self.release_compute()?.bytes;
                tracing::debug!(
                    mib = bytes >> 20,
                    "prompt log probabilities: the steps' compute buffers released"
                );
            }
            match self.tail_pieces(s, t, w, volta, out) {
                Err(ModelError::Ggml(
                    e @ (GgmlError::Alloc { .. } | GgmlError::PoolFull { .. }),
                )) => {
                    tracing::debug!(rows = w.rows, spill = w.spill, error = %e, "prompt log probabilities: no room");
                    last = Some(e);
                }
                r => return r,
            }
        }
        let free = self.stages[s].backend.free_per_gpu();
        Err(ModelError::TailOutOfMemory {
            device: self.stages[s].backend.name(),
            free_mib: free.into_iter().min().unwrap_or(0) >> 20,
            error: last.map_or_else(String::new, |e| e.to_string()),
        })
    }

    /// Runs the head over `t` as `w` says. An out-of-memory error comes before any row was
    /// read.
    fn tail_pieces(
        &mut self,
        s: usize,
        t: &TailRows,
        w: Rung,
        volta: bool,
        out: &mut StepOutput,
    ) -> Result<(), ModelError> {
        let t0 = std::time::Instant::now();
        let model = &self.model;
        let n = t.at.len();
        let e = t.x.len() / n;
        let _twins = model.dense_twins.step(t.tokens as i64, t.prompt);
        let n_vocab = model.hp.n_vocab as usize;
        let ctx = Context::new(512, 512);
        let x = ctx
            .new_tensor(types::F32, &[e as i64, w.rows as i64])
            .named("tail_in")
            .as_input();
        let mut graph = ctx.new_graph(512);
        // The logits by vocabulary rows: `(first, logits)`.
        let mut parts = Vec::new();
        let mut argmax = None;
        if w.vocab > 0 {
            // The last part starts early too: cuBLAS takes another kernel for a thin one.
            for (first, _) in pieces(n_vocab, w.vocab) {
                let part = model.head_part(&ctx, x, first..(first + w.vocab).min(n_vocab));
                parts.push((first, part.expect("a plain head").as_output()));
            }
        } else {
            let (logits, a) = model.head_of(&ctx, x, 0)?;
            parts.push((0, logits.as_output()));
            argmax = Some(a.as_output());
        }
        for t in parts.iter().map(|p| p.1).chain(argmax) {
            graph.expand(t);
        }
        let buft = (w.spill.then(|| spill_type(&self.stages[s])).flatten())
            .unwrap_or_else(|| self.stages[s].backend.buffer_type());
        let stage = &mut self.stages[s];
        ctx.alloc_graph(&graph, ComputeAllocator::new(buft))?;
        room_left(stage, model, &w, volta, ctx.allocator_size())?;
        let mut whole = Vec::new();
        for (first, had) in pieces(n, w.rows) {
            let here = &t.x[first * e..(first + w.rows).min(n) * e];
            if here.len() == w.rows * e {
                x.set_f32(here);
            } else {
                let mut padded = here.to_vec();
                padded.resize(w.rows * e, 0.0);
                x.set_f32(&padded);
            }
            stage.backend.compute(&graph)?;
            let picks = argmax.map(|a| a.to_i32());
            let mut read = |t| {
                read_rows(
                    &mut stage.bounce,
                    &mut stage.bounce_small,
                    &mut self.spare_rows,
                    &stage.backend,
                    t,
                )
            };
            if let [(_, logits)] = parts[..] {
                whole = read(logits);
            } else {
                whole.resize(w.rows * n_vocab, 0.0);
                for &(first, t) in &parts {
                    let m = t.ne()[0] as usize;
                    for (row, part) in whole.chunks_mut(n_vocab).zip(read(t).chunks(m)) {
                        row[first..first + m].copy_from_slice(part);
                    }
                }
            }
            let count = w.rows.min(n) - had;
            let done = on_threads(count, |i| {
                let row = &whole[(had + i) * n_vocab..(had + i + 1) * n_vocab];
                let keep = match &self.tail_use {
                    TailUse::Read(read) => read(t.at[first + had + i], row),
                    TailUse::Whole => true,
                    TailUse::Unread => false,
                };
                keep.then(|| {
                    let pick = match &picks {
                        Some(p) => p[had + i],
                        None => argmax_row(row),
                    };
                    (pick as u32, row.to_vec())
                })
            });
            for (i, kept) in done.into_iter().enumerate() {
                if let Some((pick, row)) = kept {
                    let at = t.at[first + had + i];
                    (out.argmax[at], out.rows[at]) = (pick, row);
                }
            }
        }
        tracing::debug!(
            rows = n,
            piece = w.rows,
            vocab = w.vocab,
            spill = w.spill,
            kept_graphs_dropped = w.drop_kept,
            buffer_mib = ctx.allocator_size() >> 20,
            free_mib = stage.backend.device().memory().0 >> 20,
            ms = t0.elapsed().as_secs_f64() * 1e3,
            "prompt log probabilities"
        );
        Ok(())
    }
}

/// After the pieces' buffer of `held` bytes was allocated: the out-of-memory error it would have
/// been when it leaves ggml-cuda's pool no room on some GPU ([`pool_room::growth_room`], or
/// what the head takes there: [`pool_copy`]). Not on memory shared with the host. A buffer in
/// unified memory took no VRAM: there only the head's own share must fit.
fn room_left(
    stage: &Stage,
    model: &Model,
    w: &Rung,
    volta: bool,
    held: usize,
) -> Result<(), GgmlError> {
    let backend = &stage.backend;
    if !cfg!(feature = "cuda") || !(backend.is_meta() || backend.device().kind() == DeviceKind::Gpu)
    {
        return Ok(());
    }
    let copy = match model.head_weight().filter(|_| volta) {
        Some((_, h)) => {
            // SAFETY: a type query.
            let quantized = unsafe { crate::ggml::ffi::ggml_is_quantized(h.ty()) };
            let vocab = match w.vocab {
                0 => h.ne()[1] as usize,
                v => v,
            };
            let k = h.ne()[0] as usize;
            pool_copy(quantized, h.ty() == types::BF16, k, vocab, w.rows)
        }
        None => 0,
    };
    let need = if w.spill {
        copy
    } else {
        copy.max(pool_room::growth_room(w.rows))
    };
    let free = backend.free_per_gpu().into_iter().min().unwrap_or(0);
    if free >= need {
        return Ok(());
    }
    Err(GgmlError::Alloc {
        bytes: held + need,
        buffer: backend.buffer_type().name(),
    })
}
