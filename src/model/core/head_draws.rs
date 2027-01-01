//! Sampled rows of a split output head (`--tp-head-split`, [`super::head_split`], #1540).
//!
//! Each rank has the logits of its half of the vocabulary. Of a sampled row it tells rank 0 the
//! sum of `e^(logit / temperature)` over its half and its top tokens ([`Half`]), found on the GPU
//! after the step (`src/cuda/ptx/head_draws.ptx`), and rank 0 makes of the two halves what the
//! whole row gives ([`join`]): the same tokens with the same probabilities, bit for bit.
//!
//! A half lists every token down to a level of its own ([`Half::floor`]), so above the higher of
//! the two floors nothing is missing. The cut is certain when it lies above that:
//!
//! - min-p: its threshold does.
//! - top-k: at least `k` tokens do. Each half lists its best `k`, so as a rule they do.
//! - top-p alone: the token where the running sum passes `top_p` of the total does. The total is
//!   the two sums', close enough to the one the host would add up to tell
//!   ([`crate::engine::sampling::top_p_listed`]).
//!
//! When it is not certain (a flat row with more than [`CAP`] tokens in reach, a NaN), when every
//! token can be drawn (no filter), and for a top-k above [`MAX_K`], rank 0 asks for the other
//! half of the row ([`crate::node::Request::TpHeadRows`]) and samples from the whole row, as
//! without the split. Nothing is ever cut that the whole row would keep.

use super::kept_rows::{Keep, Kept};
use super::{Group, Logits};
use crate::engine::sampling::{approx_exp, min_p_cut, top_p_listed};
use crate::ggml::{Backend, RowsAt, Tensor};

/// The most tokens a half lists.
pub(crate) const CAP: usize = 1024;

/// The largest top-k the lists serve ([`crate::engine::sampling`]'s own small one).
pub(crate) const MAX_K: u32 = 256;

/// Bins of a half's tokens by how far below its best they are ([`Ask::scale`]; the last one: all
/// the rest).
const BINS: usize = 256;

/// How deep a half looks for top-p alone: 12 below its best, where tokens are e^-12 as likely.
const TOP_P_DEPTH: u32 = 12 * 8;

/// The most rows of a launch (the kernels' parameter array), and the bytes of a row's head and
/// its pairs.
const ROWS: usize = 128;
const HEAD: usize = 16;
const PAIRS: usize = CAP * 8;

/// The pinned host memory [`Draws::take`] reads `rows` rows through.
pub(super) fn via_bytes(rows: usize) -> usize {
    rows.min(ROWS) * (HEAD + PAIRS)
}

/// How a row is sampled, as far as a rank must know: a temperature (its bits; 0: the row is not
/// sampled), the bins to look at (0: no list, rank 0 reads the whole row), the tokens wanted (0:
/// all down to there) and whether the stop tokens are left out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Ask {
    temperature: u32,
    depth: u32,
    want: u32,
    masked: bool,
}

impl Ask {
    fn new(keep: Keep, masked: bool) -> Self {
        let (t, min_p) = (keep.temperature(), keep.min_p());
        let scale = Self::scale_of(t, keep.top_k());
        let depth = if !(1e-30..=1000.0).contains(&t) || keep.top_k() > MAX_K || min_p > 1.0 {
            0
        } else if min_p > 0.0 {
            ((-min_p.ln() * scale).ceil() as u32)
                .saturating_add(2)
                .min(BINS as u32 - 1)
        } else if keep.top_k() > 0 {
            BINS as u32 - 1
        } else if keep.top_p() < 1.0 {
            TOP_P_DEPTH
        } else {
            0
        };
        Self {
            temperature: t.to_bits(),
            depth,
            want: keep.top_k(),
            masked,
        }
    }

    pub(crate) fn wire(self) -> [u32; 4] {
        let masked = u32::from(self.masked);
        [self.temperature, self.depth, self.want, masked]
    }

    pub(crate) fn from_wire([temperature, depth, want, masked]: [u32; 4]) -> Self {
        Self {
            temperature,
            depth: depth.min(BINS as u32 - 1),
            want,
            masked: masked != 0,
        }
    }

    fn sampled(self) -> bool {
        self.temperature != 0
    }

    fn inv(self) -> f32 {
        1.0 / f32::from_bits(self.temperature)
    }

    /// Bins per 1 of a logit over the temperature: eighths. With a top-k quarters of the logit
    /// itself: its `k`-th token can be far below the best, the more at a low temperature.
    fn scale_of(temperature: f32, top_k: u32) -> f32 {
        if top_k == 0 { 8.0 } else { 4.0 * temperature }
    }

    fn scale(self) -> f32 {
        Self::scale_of(f32::from_bits(self.temperature), self.want)
    }
}

/// Per output row of `groups`, how it is sampled; `None` for a greedy one.
fn sampled(groups: &[Group<'_>]) -> impl Iterator<Item = Option<(Keep, bool)>> {
    (groups.iter().flat_map(|g| &g.seqs)).flat_map(|s| {
        let logits = s.logits;
        (0..logits.rows(s.tokens.len())).map(move |i| match logits {
            Logits::Kept(k, masked) => Some((k, masked)),
            Logits::FirstKept(_, m, k) => Some((k, i < m)),
            _ => None,
        })
    })
}

/// What every rank is asked about the output rows of `groups`, in order; empty when none is
/// sampled.
pub(crate) fn asks(groups: &[Group<'_>]) -> Vec<Ask> {
    let ask = |s: Option<(Keep, bool)>| s.map_or(Ask::default(), |(k, m)| Ask::new(k, m));
    let asks: Vec<Ask> = sampled(groups).map(ask).collect();
    if asks.iter().any(|a| a.sampled()) {
        asks
    } else {
        Vec::new()
    }
}

/// What a rank tells of its half of a row.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Half {
    /// The largest logit of the half, a stop token's too (`-f32::MAX`: none).
    top: f32,
    /// The sum of `e^((logit - top) / temperature)`, within 1e-11 of it; a NaN when the
    /// row has one.
    sum: f64,
    /// Every token in the bins before this one is listed.
    bins: u32,
    /// The listed tokens (columns of the whole vocabulary) in any order, and their logits.
    ids: Vec<u32>,
    logits: Vec<f32>,
}

impl Half {
    /// `top` over the temperature.
    fn top(&self, inv: f32) -> f64 {
        f64::from(self.top * inv)
    }

    /// A level (a logit over the temperature) above which every token is listed: a token left
    /// out is in a bin from `bins` on, so at least `bins / scale` below the top, but for the
    /// rounding of that difference and of its product (6e-8 of it each).
    fn floor(&self, inv: f32, scale: f32) -> f64 {
        self.top(inv) - f64::from(self.bins) / f64::from(scale) * (1.0 - 2e-7)
    }
}

/// The bin a list stops at, from the tokens in each.
fn stop_bin(counts: &[u32; BINS], ask: Ask) -> u32 {
    let mut n = 0;
    for (b, &c) in counts.iter().enumerate().take(ask.depth as usize) {
        n += c;
        if (ask.want != 0 && n - c >= ask.want) || n > CAP as u32 {
            return b as u32;
        }
    }
    ask.depth
}

/// The kernels' work on one row, on the host: `row` the half's logits, `off` its first column,
/// `top` its largest logit.
pub(crate) fn scan(row: &[f32], off: u32, top: f32, ask: Ask, stops: &[u32]) -> Half {
    let inv = ask.inv();
    let best = top * inv;
    let (mut sum, mut counts) = (0.0, [0; BINS]);
    let taken = |c: usize| !(ask.masked && stops.contains(&(off + c as u32)));
    let bin = |l: f32| ((best - l * inv) * ask.scale()) as u32;
    for (_, &l) in row.iter().enumerate().filter(|&(c, _)| taken(c)) {
        let t = l * inv;
        sum += if t <= best {
            approx_exp(f64::from(t) - f64::from(best))
        } else {
            f64::NAN
        };
        if bin(l) < ask.depth {
            counts[bin(l) as usize] += 1;
        }
    }
    let bins = stop_bin(&counts, ask);
    let (ids, logits) = (row.iter().enumerate())
        .filter(|&(c, &l)| taken(c) && bin(l) < bins)
        .map(|(c, &l)| (off + c as u32, l))
        .unzip();
    Half {
        top,
        sum,
        bins,
        ids,
        logits,
    }
}

/// The tokens the sampler draws a row from, of its two halves, and their logits: those top-p
/// keeps, most likely first, where top-p alone cuts; else, ascending, all the lists have, which
/// the sampler filters as it would the row. `None`: the whole row is needed.
pub(crate) fn join(keep: Keep, halves: [&Half; 2]) -> Option<Kept> {
    let inv = 1.0 / keep.temperature();
    let scale = Ask::scale_of(keep.temperature(), keep.top_k());
    let floor = halves[0].floor(inv, scale).max(halves[1].floor(inv, scale));
    let mut all: Vec<(u32, f32)> = (halves.iter())
        .flat_map(|h| h.ids.iter().copied().zip(h.logits.iter().copied()))
        .collect();
    let over = |l: f32| f64::from(l * inv);
    let max = all.iter().map(|c| over(c.1)).fold(f64::MIN, f64::max);
    let total: f64 = (halves.iter())
        .map(|h| h.sum * (h.top(inv) - max).exp())
        .sum();
    if !(max > floor && max.is_finite() && total.is_finite()) {
        return None;
    }
    let (min_p, k) = (keep.min_p(), keep.top_k() as usize);
    if min_p <= 0.0 && k == 0 {
        let top_p = f64::from(keep.top_p());
        return top_p_listed(&all, inv, max, floor, total, top_p);
    }
    let by_min_p = min_p > 0.0 && f64::from(min_p_cut(max, f64::from(min_p))) > floor;
    let by_k = k > 0 && all.iter().filter(|c| over(c.1) > floor).count() >= k;
    if !(by_min_p || by_k) {
        return None;
    }
    all.sort_unstable_by_key(|c| c.0);
    Some(all.into_iter().unzip())
}

/// A split step's sampled rows on one rank ([`super::Executor`]).
#[derive(Default)]
pub(crate) struct Draws {
    /// Per output row of the step ([`asks`]); empty without sampled rows.
    pub asks: Vec<Ask>,
    /// The rows with a list, by their numbers.
    pub halves: Vec<(usize, Half)>,
    /// The step's logits on the device, until the executor runs anything again.
    at: Option<RowsAt>,
    /// The sampled rows of a step of several micro-chunks, whose graphs write over each other's
    /// logits.
    whole: Vec<(usize, Vec<f32>)>,
}

impl Draws {
    /// After a graph that computed the output rows from `first` on: what it tells of the sampled
    /// ones. `tops`: each row's largest logit, `off`: the half's first column, `via`: pinned
    /// host memory. `alone`: the step has no other graph.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn take(
        &mut self,
        backend: &Backend,
        logits: Tensor<'_>,
        via: Option<Tensor<'_>>,
        first: usize,
        tops: &[f32],
        off: u32,
        stops: &[u32],
        alone: bool,
    ) {
        let asks = self.asks.get(first..).unwrap_or_default();
        let rows: Vec<(usize, Ask, f32)> = (asks.iter().zip(tops).enumerate())
            .filter(|(_, (a, _))| a.sampled())
            .map(|(r, (&a, &top))| (r, a, top))
            .collect();
        if rows.is_empty() {
            return;
        }
        let width = logits.ne()[0] as usize;
        if alone {
            self.at = logits.rows_at();
        }
        if self.at.is_none() {
            let row = |r: usize| logits.f32_range(r * width, width);
            (self.whole).extend(rows.iter().map(|&(r, ..)| (first + r, row(r))));
        }
        let listed: Vec<_> = rows.into_iter().filter(|r| r.1.depth > 0).collect();
        #[cfg(feature = "cuda")]
        if let Some(via) = via {
            match cuda::run(backend, logits, via, &listed, off, stops) {
                Ok(Some(halves)) => {
                    let at = listed.iter().map(|r| first + r.0);
                    self.halves.extend(at.zip(halves));
                    return;
                }
                Ok(None) => {}
                Err(e) => tracing::warn!(error = %e, "a split head's sampled rows: on the host"),
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (backend, via);
        for (r, ask, top) in listed {
            let row = logits.f32_range(r * width, width);
            (self.halves).push((first + r, scan(&row, off, top, ask, stops)));
        }
    }

    /// The bytes of a row [`Self::read`] reads through `via` (0: none is).
    pub(super) fn row_bytes(&self) -> usize {
        self.at.map_or(0, |at| at.width * 4)
    }

    /// This rank's half of output rows `rows` of the last step, through pinned memory `via`
    /// ([`Self::row_bytes`]). `None` when the step does not have them.
    pub(super) fn read(&self, rows: &[usize], via: Option<Tensor<'_>>) -> Option<Vec<Vec<f32>>> {
        let Some(at) = self.at else {
            let row = |r: &usize| self.whole.iter().find(|w| w.0 == *r).map(|w| w.1.clone());
            return rows.iter().map(row).collect();
        };
        if rows.iter().any(|&r| r >= at.rows) {
            return None;
        }
        let ctx = crate::ggml::Context::new(1, 0);
        // SAFETY: the last step's logits: nothing ran on this executor since.
        let logits = unsafe { ctx.over_rows(&at) };
        let row = |&r: &usize| match via {
            Some(via) => logits.f32_range_via(via, r * at.width, at.width),
            None => logits.f32_range(r * at.width, at.width),
        };
        Some(rows.iter().map(row).collect())
    }

    /// Rank 1's answer to a split step: its candidates `cols` and `vals`
    /// ([`super::head_split`]), then per listed row its bin, number of tokens, sum (two words)
    /// and tokens, whose logits are a row each after `vals`.
    pub fn pack(&mut self, mut cols: Vec<u32>, vals: Vec<f32>) -> (Vec<u32>, Vec<Vec<f32>>) {
        let mut rows = vec![vals];
        for (_, h) in self.halves.drain(..) {
            let sum = h.sum.to_bits();
            cols.extend([h.bins, h.ids.len() as u32, sum as u32, (sum >> 32) as u32]);
            cols.extend(h.ids);
            rows.push(h.logits);
        }
        (cols, rows)
    }

    /// Takes the sampled rows of `groups` from this rank's halves and the other's answer
    /// (`words` and `logits`: [`Self::pack`]'s after the candidates, `tops` their values): per
    /// sampled row what [`join`] gives. `None` when the answer is not one to this step.
    pub(super) fn join(
        &mut self,
        groups: &[Group<'_>],
        mut words: &[u32],
        mut logits: &[Vec<f32>],
        tops: &[f32],
    ) -> Option<Vec<(usize, Option<Kept>)>> {
        let mut mine = std::mem::take(&mut self.halves).into_iter().peekable();
        let mut out = Vec::new();
        for (r, keep) in sampled(groups).enumerate() {
            let Some((keep, _)) = keep else { continue };
            if self.asks.get(r)?.depth == 0 {
                out.push((r, None));
                continue;
            }
            let (_, a) = mine.next_if(|m| m.0 == r)?;
            let (&[bins, n, lo, hi], rest) = words.split_first_chunk()?;
            let (ids, rest) = rest.split_at_checked(n as usize)?;
            let (l, more) = logits.split_first()?;
            (words, logits) = (rest, more);
            if l.len() != ids.len() {
                return None;
            }
            let b = Half {
                top: *tops.get(r)?,
                sum: f64::from_bits(u64::from(lo) | u64::from(hi) << 32),
                bins,
                ids: ids.to_vec(),
                logits: l.clone(),
            };
            out.push((r, join(keep, [&a, &b])));
        }
        (words.is_empty() && logits.is_empty()).then_some(out)
    }
}

/// Counts a step's sampled rows and those read whole, for the log.
pub(super) fn count(rows: usize, whole: usize) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ROWS: AtomicU64 = AtomicU64::new(0);
    static WHOLE: AtomicU64 = AtomicU64::new(0);
    let whole = WHOLE.fetch_add(whole as u64, Relaxed) + whole as u64;
    let before = ROWS.fetch_add(rows as u64, Relaxed);
    let rows = before + rows as u64;
    if before / 2048 != rows / 2048 {
        tracing::debug!(
            rows,
            whole,
            "--tp-head-split: sampled rows, and those read whole"
        );
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::c_void;

    use super::{Ask, BINS, CAP, HEAD, Half, PAIRS, ROWS, via_bytes};
    use crate::ggml::{Backend, Tensor};
    use crate::model::core::kept_rows::cuda::{
        buffer, cudaMemcpyAsync, cudaMemsetAsync, cudaStreamSynchronize, ok,
    };

    static MODULE: crate::ptx::Module =
        crate::ptx::Module::new("head_draws", include_str!("../../cuda/ptx/head_draws.ptx"));

    /// The most stop tokens (the kernels' parameter array), and the columns of a CTA.
    const STOPS: usize = 32;
    const COLS: usize = 4096;

    /// A row's counts.
    const COUNTS: usize = BINS * 4;

    /// A row for the kernels.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Row {
        row: u32,
        masked: u32,
        best: f32,
        inv: f32,
        depth: u32,
        want: u32,
        scale: f32,
    }

    /// Runs the kernels over `rows` (number, ask, largest logit): a [`super::scan`] of each.
    /// `None` where they cannot run.
    pub(super) fn run(
        backend: &Backend,
        logits: Tensor<'_>,
        via: Tensor<'_>,
        rows: &[(usize, Ask, f32)],
        off: u32,
        stops: &[u32],
    ) -> Result<Option<Vec<Half>>, String> {
        let Some(at) = logits.rows_at().filter(|r| r.device.is_some()) else {
            return Ok(None);
        };
        let mut stop = [0u32; STOPS];
        let mut n_stops = 0u32;
        for s in stops.iter().filter_map(|s| s.checked_sub(off)) {
            if (s as usize) < at.width {
                let Some(p) = stop.get_mut(n_stops as usize) else {
                    return Ok(None);
                };
                *p = s;
                n_stops += 1;
            }
        }
        let most = rows.len().min(ROWS);
        if !via.is_host() || via.nbytes() < via_bytes(most) {
            return Ok(None);
        }
        assert!(rows.iter().all(|r| r.0 < at.rows));
        let Some(stream) = backend.cuda_launch_stream() else {
            return Ok(None);
        };
        let sums = crate::ptx::function(&MODULE, "legion_head_sums")?;
        let tops = crate::ptx::function(&MODULE, "legion_head_tops")?;
        // The counts, the heads, the pairs.
        let buffer = buffer(stream, most * (COUNTS + HEAD + PAIRS))?;
        // SAFETY: live, allocated tensors.
        let (x, host) = unsafe { ((*logits.raw()).data, (*via.raw()).data) };
        let mut out = Vec::with_capacity(rows.len());
        for part in rows.chunks(ROWS) {
            let n = part.len();
            let mut a = [Row::default(); ROWS];
            for (a, &(row, ask, top)) in a.iter_mut().zip(part) {
                *a = Row {
                    row: row as u32,
                    masked: u32::from(ask.masked),
                    best: top * ask.inv(),
                    inv: ask.inv(),
                    depth: ask.depth,
                    want: ask.want,
                    scale: ask.scale(),
                };
            }
            let heads = buffer.cast::<u8>().wrapping_add(n * COUNTS);
            let (mut x, mut counts, mut head) = (x as u64, buffer as u64, heads as u64);
            let mut pairs = head + (n * HEAD) as u64;
            let (mut width, mut cap) = (at.width as u32, CAP as u32);
            let mut args = [
                (&raw mut x).cast::<c_void>(),
                (&raw mut counts).cast(),
                (&raw mut head).cast(),
                (&raw mut pairs).cast(),
                (&raw mut width).cast(),
                (&raw mut cap).cast(),
                (&raw mut n_stops).cast(),
                stop.as_mut_ptr().cast(),
                a.as_mut_ptr().cast(),
            ];
            let grid = [at.width.div_ceil(COLS) as u32, n as u32, 1];
            let bytes = via_bytes(n);
            // SAFETY: the kernels' nine parameters; they read the asked rows of the logits and
            // write `n` rows' counts, heads and pairs into the buffer. Commands of a stream run
            // in order, and the copy into the pinned `via` is done when the stream is.
            unsafe {
                ok(
                    cudaMemsetAsync(buffer, 0, n * (COUNTS + HEAD), stream),
                    "memset",
                )?;
                crate::ptx::launch(sums, grid, [256, 1, 1], 0, stream, &mut args)?;
                crate::ptx::launch(tops, grid, [256, 1, 1], 0, stream, &mut args)?;
                // 2: device to host.
                ok(
                    cudaMemcpyAsync(host, heads.cast(), bytes, 2, stream),
                    "copy",
                )?;
                ok(cudaStreamSynchronize(stream), "wait")?;
            }
            // SAFETY: `bytes` of the host tensor, just written, aligned (ggml aligns tensors to
            // 32 bytes or more); any bits are `u32`s.
            let words = unsafe { std::slice::from_raw_parts(host.cast::<[u32; 2]>(), bytes / 8) };
            let (heads, pairs) = words.split_at(2 * n);
            for ((h, pairs), &(_, _, top)) in
                (heads.as_chunks::<2>().0.iter().zip(pairs.chunks(CAP))).zip(part)
            {
                let [[lo, hi], [n, bins]] = *h;
                let listed = &pairs[..(n as usize).min(CAP)];
                out.push(Half {
                    top,
                    sum: f64::from_bits(u64::from(lo) | u64::from(hi) << 32),
                    bins,
                    ids: listed.iter().map(|p| off + p[0]).collect(),
                    logits: listed.iter().map(|p| f32::from_bits(p[1])).collect(),
                });
            }
        }
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests;
