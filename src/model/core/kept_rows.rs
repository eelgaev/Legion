//! Sampled rows without the tokens min-p drops anyway (#1537).
//!
//! A sampled row used to come back whole (0.5-1 MB) and one host thread scanned it, row after
//! row. With a min-p, only tokens whose logit is within `temperature * ln(min_p)` of the largest
//! one can be drawn, a few dozen as a rule. So for such a row ([`Logits::Kept`],
//! [`Logits::FirstKept`]) the GPU looks for them (`src/cuda/ptx/min_p_rows.ptx`) and their ids
//! and logits come back. The cut is a little lower than min-p's, by more than rounding can
//! move, and the host applies the temperature and the exact test to what is left
//! ([`Sampler::sample_kept`]): the same tokens with the same probabilities, bit for bit, as from
//! the whole row.
//!
//! The row comes back whole, as before, when more than [`CAP`] tokens are above the cut, when it
//! has a NaN or no finite maximum, when its largest logit is a stop token that `min_tokens`
//! masks, and wherever the kernel does not run (the CPU, a tensor split over GPUs, a step
//! pipelined over GPUs, another machine's rows).
//!
//! The kernel runs after the step's graph, not in it: a graph with one more output lays its
//! memory out differently, which can move greedy text (#472).
//!
//! [`Sampler::sample_kept`]: crate::engine::sampling::Sampler::sample_kept

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use super::Logits;
use crate::ggml::{Backend, Tensor};

/// The most tokens that come back of a row.
pub(crate) const CAP: usize = 256;

static ON: AtomicBool = AtomicBool::new(true);

/// Whether sampled rows may come back without what min-p drops (`--no-device-min-p`: whole).
pub fn set_device_min_p(on: bool) {
    ON.store(on, Relaxed);
}

/// The temperature and filters a row is sampled with, as bits (a [`Logits`] is hashed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Keep {
    temperature: u32,
    min_p: u32,
    top_k: u32,
    top_p: u32,
}

impl Keep {
    pub fn new(temperature: f32, min_p: f32, top_k: u32, top_p: f32) -> Self {
        Self {
            temperature: temperature.to_bits(),
            min_p: min_p.to_bits(),
            top_k,
            top_p: top_p.to_bits(),
        }
    }

    pub(crate) fn temperature(self) -> f32 {
        f32::from_bits(self.temperature)
    }

    pub(crate) fn min_p(self) -> f32 {
        f32::from_bits(self.min_p)
    }

    pub(crate) fn top_k(self) -> u32 {
        self.top_k
    }

    pub(crate) fn top_p(self) -> f32 {
        f32::from_bits(self.top_p)
    }

    /// Whether min-p alone tells which tokens can be drawn (no top-k; top-p only takes from
    /// those), the cut's margin covers the values, and this is not switched off.
    pub(crate) fn by_min_p(self) -> bool {
        let (t, p) = (self.temperature(), self.min_p());
        let covered = (1e-30..=1000.0).contains(&t) && p > 0.0 && p <= 1.0;
        covered && self.top_k == 0 && ON.load(Relaxed)
    }

    /// How far below the row's largest logit its cut is (at most 0).
    ///
    /// The host keeps `l` when `exp(l * inv - max * inv) >= min_p` with `inv = 1 / temperature`,
    /// the products in F32. Their rounding moves the threshold by less than `2e-7 * (|max| +
    /// |drop|)`, the kernel's own sums by as much again: a millionth of both is below it.
    fn drop(self) -> f32 {
        let (t, p) = (self.temperature(), self.min_p());
        let drop = f64::from(t) * f64::from(p).ln();
        ((drop - drop.abs() * 1e-6 - 1e-6) as f32).next_down()
    }
}

/// What came back of a row: ids, ascending, and their logits.
pub(crate) type Kept = (Vec<u32>, Vec<f32>);

/// A row for the kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct Ask {
    row: u32,
    argmax: u32,
    drop: f32,
}

/// Row `i` of a sequence's rows of kind `logits`: how it is sampled, and whether the stop tokens
/// are masked there. `None`: not a row min-p alone cuts.
fn asked(logits: Logits, i: usize) -> Option<(Keep, bool)> {
    match logits {
        Logits::Kept(k, masked) => Some((k, masked)),
        Logits::FirstKept(_, m, k) => Some((k, i < m)),
        _ => None,
    }
    .filter(|(k, _)| k.by_min_p())
}

/// How often rows came back whole all the same, for the log.
struct Counts {
    rows: AtomicU64,
    masked: AtomicU64,
    doubt: AtomicU64,
    over: AtomicU64,
    /// Rows by their tokens above the cut: up to 1, 2, 4, ...
    sizes: [AtomicU64; 20],
}

static COUNTS: Counts = Counts {
    rows: AtomicU64::new(0),
    masked: AtomicU64::new(0),
    doubt: AtomicU64::new(0),
    over: AtomicU64::new(0),
    sizes: [const { AtomicU64::new(0) }; 20],
};

/// Rows between two lines of the log.
const LOG_EVERY: u64 = 2048;

impl Counts {
    fn add(&self, rows: usize) {
        let before = self.rows.fetch_add(rows as u64, Relaxed);
        if before / LOG_EVERY != (before + rows as u64) / LOG_EVERY {
            let sizes: Vec<u64> = self.sizes.iter().map(|s| s.load(Relaxed)).collect();
            tracing::debug!(
                rows = before + rows as u64,
                whole_stop_token = self.masked.load(Relaxed),
                whole_nan = self.doubt.load(Relaxed),
                whole_too_many = self.over.load(Relaxed),
                ?sizes,
                "min-p on the GPU: rows so far, and those that came back whole"
            );
        }
    }
}

/// Reads a row's kept tokens from its head (tokens above the cut, whether the row is in doubt)
/// and pairs. `None`: the whole row is needed.
fn read(head: [u32; 2], pairs: &[[u32; 2]], masked: bool, stop: &[u32]) -> Option<Kept> {
    let [n, doubt] = head;
    // No token, not even the largest: the largest is infinite.
    if doubt != 0 || n == 0 {
        COUNTS.doubt.fetch_add(1, Relaxed);
        return None;
    }
    let size = n.next_power_of_two().trailing_zeros() as usize;
    COUNTS.sizes[size.min(COUNTS.sizes.len() - 1)].fetch_add(1, Relaxed);
    let Some(pairs) = pairs.get(..n as usize) else {
        COUNTS.over.fetch_add(1, Relaxed);
        return None;
    };
    let mut pairs = pairs.to_vec();
    pairs.retain(|[id, _]| !(masked && stop.contains(id)));
    pairs.sort_unstable_by_key(|&[id, _]| id);
    Some(
        (pairs.into_iter())
            .map(|[id, l]| (id, f32::from_bits(l)))
            .unzip(),
    )
}

/// The kernel's work on one row, on the host: its head and pairs.
#[cfg(test)]
fn scan(row: &[f32], argmax: usize, drop: f32) -> ([u32; 2], Vec<[u32; 2]>) {
    let max = row[argmax];
    let cut = (max + drop) - max.abs() * 1e-6;
    let (mut head, mut pairs) = ([0; 2], Vec::new());
    for (id, &l) in row.iter().enumerate() {
        head[1] |= u32::from(l.is_nan() || l > max);
        if l >= cut {
            head[0] += 1;
            pairs.push([id as u32, l.to_bits()]);
        }
    }
    pairs.truncate(CAP);
    (head, pairs)
}

/// What [`take`] gives for a row on a GPU, on the host.
#[cfg(test)]
pub(crate) fn keep_on_cpu(row: &[f32], keep: Keep, masked: bool, stop: &[u32]) -> Option<Kept> {
    let argmax = crate::model::cluster_select::argmax_row(row);
    let argmax = usize::try_from(argmax).ok()?;
    if masked && stop.contains(&(argmax as u32)) {
        return None;
    }
    let (head, pairs) = scan(row, argmax, keep.drop());
    read(head, &pairs, masked, stop)
}

/// What the GPU keeps of the rows of a finished step, by their numbers in `logits`: `rows` gives
/// each row's kind, its number in its sequence and its device argmax. Reads through pinned host
/// tensor `via`. Rows that are not in the result are read as if they were not asked for here.
pub(super) fn take(
    backend: &Backend,
    logits: Tensor<'_>,
    via: Option<Tensor<'_>>,
    rows: impl Iterator<Item = (Logits, usize, u32)>,
    stop: &[u32],
) -> Vec<(usize, Kept)> {
    let mut asks = Vec::new();
    let mut masks = Vec::new();
    let n_vocab = logits.ne()[0] as usize;
    let mut stopped = 0;
    for (row, (kind, i, argmax)) in rows.enumerate() {
        let Some((keep, masked)) = asked(kind, i) else {
            continue;
        };
        if argmax as usize >= n_vocab {
            continue;
        }
        if masked && stop.contains(&argmax) {
            stopped += 1;
            continue;
        }
        asks.push(Ask {
            row: row as u32,
            argmax,
            drop: keep.drop(),
        });
        masks.push(masked);
    }
    if asks.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(asks.len());
    #[cfg(feature = "cuda")]
    if let Some(via) = via {
        let got = |i: usize, head, pairs: &[[u32; 2]]| {
            if let Some(kept) = read(head, pairs, masks[i], stop) {
                out.push((asks[i].row as usize, kept));
            }
        };
        match cuda::run(backend, logits, via, &asks, got) {
            Ok(true) => {
                COUNTS.masked.fetch_add(stopped, Relaxed);
                COUNTS.add(asks.len() + stopped as usize);
            }
            Ok(false) => {}
            Err(e) => {
                // The whole rows do as well.
                tracing::warn!(error = %e, "min-p on the GPU failed: off from here on");
                set_device_min_p(false);
                out.clear();
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (backend, via, &mut out, stopped, &masks);
    out
}

#[cfg(feature = "cuda")]
pub(super) mod cuda {
    use std::os::raw::{c_int, c_void};
    use std::sync::Mutex;

    use super::{Ask, CAP};
    use crate::ggml::{Backend, Tensor};
    use crate::model::core::scratch_mem;

    static MODULE: crate::ptx::Module =
        crate::ptx::Module::new("min_p_rows", include_str!("../../cuda/ptx/min_p_rows.ptx"));

    /// The most rows of a launch (the kernel's parameter array), and the columns of a CTA.
    const ROWS: usize = 128;
    const COLS: usize = 4096;

    /// A row's head and pairs.
    const ROW_BYTES: usize = 8 + CAP * 8;

    /// Per stream: its result buffer and the bytes it has room for.
    static BUFFERS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

    unsafe extern "C" {
        pub(in crate::model::core) fn cudaMemsetAsync(
            p: *mut c_void,
            v: c_int,
            n: usize,
            s: *mut c_void,
        ) -> c_int;
        pub(in crate::model::core) fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            n: usize,
            kind: c_int,
            s: *mut c_void,
        ) -> c_int;
        pub(in crate::model::core) fn cudaStreamSynchronize(s: *mut c_void) -> c_int;
    }

    pub(in crate::model::core) fn ok(e: c_int, what: &str) -> Result<(), String> {
        (e == 0)
            .then_some(())
            .ok_or_else(|| format!("{what}: CUDA error {e}"))
    }

    /// The result buffer of `stream` with room for `bytes`. Whoever used it has waited for the
    /// stream, so a smaller one can go.
    pub(in crate::model::core) fn buffer(
        stream: *mut c_void,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        let mut all = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = all.iter().position(|b| b.0 == stream as usize) {
            if all[at].2 >= bytes {
                return Ok(all[at].1 as *mut c_void);
            }
            let (_, old, _) = all.swap_remove(at);
            // SAFETY: from `alloc`, and nothing queued uses it.
            ok(unsafe { scratch_mem::free(old as *mut c_void) }, "free")?;
        }
        let bytes = bytes.next_power_of_two().max(16 * ROW_BYTES);
        // SAFETY: a plain allocation on the stream's device, current here.
        let p = unsafe { scratch_mem::alloc(bytes, "sampled rows") }?;
        all.push((stream as usize, p as usize, bytes));
        Ok(p)
    }

    /// Runs the kernel over `asks` and gives each one's head and pairs to `got`. `false` where it
    /// cannot run: nothing was given.
    pub(super) fn run(
        backend: &Backend,
        logits: Tensor<'_>,
        via: Tensor<'_>,
        asks: &[Ask],
        mut got: impl FnMut(usize, [u32; 2], &[[u32; 2]]),
    ) -> Result<bool, String> {
        let most = asks.len().min(ROWS);
        let Some(at) = logits.rows_at().filter(|r| r.device.is_some()) else {
            return Ok(false);
        };
        let whole = at.width * 4;
        if whole <= ROW_BYTES || !via.is_host() || via.nbytes() < most * ROW_BYTES {
            return Ok(false);
        }
        assert!(asks.iter().all(|a| (a.row as usize) < at.rows));
        let Some(stream) = backend.cuda_launch_stream() else {
            return Ok(false);
        };
        let f = crate::ptx::function(&MODULE, "legion_min_p_rows")?;
        let buffer = buffer(stream, most * ROW_BYTES)?;
        // SAFETY: live, allocated tensors.
        let (x, host) = unsafe { ((*logits.raw()).data, (*via.raw()).data) };
        for (c, part) in asks.chunks(ROWS).enumerate() {
            let n = part.len();
            let mut a = [Ask::default(); ROWS];
            a[..n].copy_from_slice(part);
            // The heads, then the pairs.
            let pairs = buffer.cast::<u8>().wrapping_add(n * 8);
            let (mut x, mut head, mut to) = (x as u64, buffer as u64, pairs as u64);
            let (mut width, mut cap) = (at.width as u32, CAP as u32);
            let mut args = [
                (&raw mut x).cast::<c_void>(),
                (&raw mut head).cast(),
                (&raw mut to).cast(),
                (&raw mut width).cast(),
                (&raw mut cap).cast(),
                a.as_mut_ptr().cast(),
            ];
            let grid = [at.width.div_ceil(COLS) as u32, n as u32, 1];
            let bytes = n * ROW_BYTES;
            // SAFETY: the kernel's six parameters; it reads the asked rows of the logits and
            // writes `n` heads and `n * CAP` pairs into the buffer. Commands of a stream run in
            // order, and the copy into the pinned `via` is done when the stream is.
            unsafe {
                ok(cudaMemsetAsync(buffer, 0, n * 8, stream), "memset")?;
                crate::ptx::launch(f, grid, [256, 1, 1], 0, stream, &mut args)?;
                // 2: device to host.
                ok(cudaMemcpyAsync(host, buffer, bytes, 2, stream), "copy")?;
                ok(cudaStreamSynchronize(stream), "wait")?;
            }
            // SAFETY: `bytes` of the host tensor, just written, aligned (ggml aligns tensors to
            // 32 bytes or more); any bits are `u32`s.
            let words = unsafe { std::slice::from_raw_parts(host.cast::<[u32; 2]>(), bytes / 8) };
            let (heads, pairs) = words.split_at(n);
            for (i, (&head, pairs)) in heads.iter().zip(pairs.chunks(CAP)).enumerate() {
                got(c * ROWS + i, head, pairs);
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests;
