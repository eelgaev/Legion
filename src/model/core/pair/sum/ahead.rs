//! Sums beside the compute stream (`--tp-overlap-sums`): in a big prompt step the two GPUs' sums
//! through host memory take about as long as the layer's matmuls, and each waited for the
//! other. Here a sum runs on a side stream, the lane, in pieces of whole tokens, and the matmuls
//! of the tokens whose sum is in go on beside it.
//!
//! [`all_reduce`] forks the lane at its place in the graph and launches one message (or more)
//! per piece there, each with an event of its own; [`ready`] makes the compute stream wait for
//! one piece. The pieces' messages keep the order of the graph on both GPUs, as the counters of
//! [`super::PairSum`] need: a sum on the compute stream must come after a [`ready`] of every
//! piece before it. The same values are added, so the same bits as [`super::all_reduce`].

use std::ops::Range;
use std::sync::atomic::{AtomicI64, Ordering};

use super::{Context, ExternalOp, Kind, PairSum, Tensor, cpu_sum, ffi, types};

/// Blocks of a sum on the lane. A block that waits keeps its SM from the matmuls' (one of theirs takes
/// all of an SM's registers), fewer leave the link idle. Two L40S on PCIe 4 x16, BF16 sums, Muse
/// Glimmer 1.5 30B reading 8K: 4,107 tok/s with 16, 4,697 with 24, 4,628 with 32, 4,484 with 80.
#[cfg(feature = "cuda")]
const BLOCKS: usize = 24;

/// Tokens of a piece, 0: off.
static PIECE: AtomicI64 = AtomicI64::new(0);

/// Whether graphs built from now on may overlap their sums, and in pieces of how many tokens
/// (`legion serve --tp-overlap-sums`; 0: not).
pub fn set_piece(tokens: i64) {
    PIECE.store(tokens, Ordering::Relaxed);
}

/// Most pieces of a step (more tokens: bigger pieces).
pub(crate) const MAX_PIECES: i64 = 8;
/// Events of a lane: the pieces of an attention's sum and of an FFN's.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const EVENTS: usize = 2 * MAX_PIECES as usize;

/// The tokens of each piece of a step of `n` ([`set_piece`]); fewer than two: no overlap.
pub(crate) fn pieces(n: i64) -> Vec<Range<i64>> {
    match PIECE.load(Ordering::Relaxed) {
        0 => Vec::new(),
        piece => split(n, piece),
    }
}

/// `n` tokens in as few pieces of about `piece` as they take (at most [`MAX_PIECES`], bigger in
/// longer steps), alike but for the last, rounded up to whole tiles of 128. Decode and verify steps are smaller than a piece.
fn split(n: i64, piece: i64) -> Vec<Range<i64>> {
    let count = ((n + piece - 1) / piece).clamp(1, MAX_PIECES);
    let per = (n + count - 1) / count;
    let per = (per + 127) / 128 * 128;
    (0..n)
        .step_by(per as usize)
        .map(|a| a..(a + per).min(n))
        .collect()
}

static GATHER: ExternalOp = ExternalOp {
    name: "pair_sum_gather",
    cpu: cpu_gather,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::gather),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// The columns of `parts` (contiguous, rows alike) one after the other: one copy each, where
/// nested concats copy the first ones again and again.
pub(crate) fn gather<'a>(ctx: &'a Context, parts: &[Tensor<'a>]) -> Tensor<'a> {
    let [row, _, a, b] = parts[0].ne();
    assert!((a, b) == (1, 1));
    assert!(
        parts
            .iter()
            .all(|t| t.is_contiguous() && t.ty() == parts[0].ty() && t.ne()[0] == row)
    );
    let cols = parts.iter().map(|t| t.ne()[1]).sum();
    ctx.external(&GATHER, parts[0].ty(), [row, cols, 1, 1], parts)
}

/// Each source of a [`gather`]: its data, its bytes and where they go.
///
/// # Safety
/// `dst` is a node of [`gather`], allocated.
unsafe fn copies(dst: &ffi::ggml_tensor) -> Vec<(*const u8, usize, *mut u8)> {
    let mut at = 0;
    dst.src
        .iter()
        .take_while(|s| !s.is_null())
        .map(|&s| {
            // SAFETY: the caller's: a valid tensor whose bytes lie in `dst` from `at` on.
            unsafe {
                let n = ffi::ggml_nbytes(s);
                let c = ((*s).data as *const u8, n, (dst.data as *mut u8).add(at));
                at += n;
                c
            }
        })
        .collect()
}

unsafe fn cpu_gather(dst: &ffi::ggml_tensor, ith: usize, _: usize) {
    if ith == 0 {
        // SAFETY: a node of ours in host memory; its sources are other tensors.
        unsafe {
            for (from, n, to) in copies(dst) {
                std::ptr::copy_nonoverlapping(from, to, n);
            }
        }
    }
}

static SUM_AHEAD: ExternalOp = ExternalOp {
    name: "pair_sum_ahead",
    cpu: cpu_sum,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::start),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static READY: ExternalOp = ExternalOp {
    name: "pair_sum_ready",
    cpu: cpu_ready,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::ready),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

unsafe fn cpu_ready(_: &ffi::ggml_tensor, _: usize, _: usize) {}

/// Where a node keeps its pieces' tokens and the first piece's event.
const P_PER: usize = super::P_HALF + 1;
const P_EVENT: usize = P_PER + 1;
const _: () = assert!(P_EVENT < crate::ggml::EXTERNAL_PARAMS);

/// [`super::all_reduce`] of `x` (F32 `[row, tokens]`) on the lane, in pieces of `per` tokens, whose
/// events start at `event`. Read a piece only behind its [`ready`].
pub(crate) fn all_reduce<'a>(
    ctx: &'a Context,
    sum: &PairSum,
    me: usize,
    x: Tensor<'a>,
    per: i64,
    event: usize,
) -> Tensor<'a> {
    assert!(me < 2 && x.ty() == types::F32 && x.is_contiguous() && per > 0);
    assert!(event + (x.ne()[1] as u64).div_ceil(per as u64) as usize <= 2 * MAX_PIECES as usize);
    let p = sum as *const PairSum as u64;
    let mut params = [0i32; P_EVENT + 1];
    params[super::P_ME] = me as i32;
    params[super::P_SUM] = p as u32 as i32;
    params[super::P_SUM + 1] = (p >> 32) as u32 as i32;
    params[super::P_KIND] = Kind::Sum as i32;
    params[super::P_HALF] = super::half() as i32;
    params[P_PER] = per as i32;
    params[P_EVENT] = event as i32;
    ctx.external_with(&SUM_AHEAD, x.ty(), x.ne(), &[x], &params)
}

/// A node behind which the piece of event `event` of `sum` ([`all_reduce`] of `x`) is in. It keeps
/// both tensors: nothing between takes their memory.
pub(crate) fn ready<'a>(
    ctx: &'a Context,
    sum: Tensor<'a>,
    x: Tensor<'a>,
    event: usize,
) -> Tensor<'a> {
    ctx.external_with(&READY, types::F32, [1, 1, 1, 1], &[sum, x], &[event as i32])
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::{c_int, c_uint, c_void};

    use super::super::external_params;
    use super::super::{after, before, launch_parts, parts_of};
    use super::{BLOCKS, EVENTS, P_EVENT, P_PER, copies, ffi};

    unsafe extern "C" {
        fn cudaGetDevice(device: *mut c_int) -> c_int;
        fn cudaStreamCreateWithFlags(s: *mut *mut c_void, flags: c_uint) -> c_int;
        fn cudaEventCreateWithFlags(e: *mut *mut c_void, flags: c_uint) -> c_int;
        fn cudaEventRecord(e: *mut c_void, s: *mut c_void) -> c_int;
        fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            kind: c_int,
            stream: *mut c_void,
        ) -> c_int;
        fn cudaStreamWaitEvent(s: *mut c_void, e: *mut c_void, flags: c_uint) -> c_int;
    }

    /// A device's lane: its stream, the fork event and an event per piece.
    #[derive(Clone, Copy)]
    struct Lane {
        dev: c_int,
        stream: *mut c_void,
        fork: *mut c_void,
        done: [*mut c_void; EVENTS],
    }

    // SAFETY: CUDA streams and events may be used from any host thread.
    unsafe impl Send for Lane {}

    static LANES: std::sync::Mutex<Vec<Lane>> = std::sync::Mutex::new(Vec::new());

    fn rt(e: c_int, what: &str) -> Result<(), String> {
        match e {
            0 => Ok(()),
            e => Err(format!("pair_sum lane: {what}: CUDA error {e}")),
        }
    }

    fn lane() -> Result<Lane, String> {
        let mut dev = 0;
        // SAFETY: an out pointer.
        rt(unsafe { cudaGetDevice(&mut dev) }, "device")?;
        let mut lanes = LANES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(l) = lanes.iter().find(|l| l.dev == dev) {
            return Ok(*l);
        }
        let event = || {
            let mut e = std::ptr::null_mut();
            // SAFETY: an out pointer; 2 = cudaEventDisableTiming.
            rt(unsafe { cudaEventCreateWithFlags(&mut e, 2) }, "event").map(|()| e)
        };
        let mut stream = std::ptr::null_mut();
        // SAFETY: an out pointer; 1 = cudaStreamNonBlocking.
        rt(
            unsafe { cudaStreamCreateWithFlags(&mut stream, 1) },
            "stream",
        )?;
        let mut done = [std::ptr::null_mut(); EVENTS];
        for d in &mut done {
            *d = event()?;
        }
        let l = Lane {
            dev,
            stream,
            fork: event()?,
            done,
        };
        lanes.push(l);
        Ok(l)
    }

    pub(super) unsafe fn start(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        let l = lane()?;
        let params = external_params(dst);
        let (per, event) = (params[P_PER] as usize, params[P_EVENT] as usize);
        let piece = per * dst.ne[0] as usize * 4;
        // SAFETY: a node made by `all_reduce` on the stream's device, whose thread this is.
        unsafe {
            before(dst, 1)?;
            let queued = (|| {
                rt(cudaEventRecord(l.fork, stream), "fork")?;
                rt(cudaStreamWaitEvent(l.stream, l.fork, 0), "fork")?;
                let all = parts_of(dst);
                for (i, at) in (all.send.clone()).step_by(piece).enumerate() {
                    let mut p = all.clone();
                    p.send = at..(at + piece).min(all.send.end);
                    p.recv = p.send.clone();
                    p.add = Some(at);
                    launch_parts(dst, l.stream, p, BLOCKS)?;
                    rt(cudaEventRecord(l.done[event + i], l.stream), "done")?;
                }
                Ok::<_, String>(())
            })();
            let met = after(dst, 1, queued.is_ok());
            queued?;
            met
        }
    }

    pub(super) unsafe fn gather(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node of `super::gather` on the stream's device; 3 = cudaMemcpyDeviceToDevice.
        unsafe {
            for (from, n, to) in copies(dst) {
                rt(
                    cudaMemcpyAsync(to.cast(), from.cast(), n, 3, stream),
                    "gather",
                )?;
            }
        }
        Ok(())
    }

    pub(super) unsafe fn ready(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        let l = lane()?;
        let event = external_params(dst)[0] as usize;
        // SAFETY: a live event, recorded by the sum's node ahead in the same graph.
        rt(
            unsafe { cudaStreamWaitEvent(stream, l.done[event], 0) },
            "ready",
        )
    }
}

#[cfg(test)]
mod tests;
