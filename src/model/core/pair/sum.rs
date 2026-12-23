//! Local all-reduce. For two GPUs the protocol is the original NVLink pair
//! (`--tp-per-gpu`, #691): an external op ([`all_reduce`]) each GPU's graph runs where a
//! layer's partial sums meet, over NVLink peer writes with the kernel of [`super::link`].
//! Model-neutral: any F32 tensor, the same on both GPUs.
//!
//! **Memory.** Each inbox has two flags and two slots. A message goes into slot `v %
//! 2` of the receiver's inbox, `v` its value: the count of messages its sender has sent, one per
//! piece of a sum (a sum bigger than a slot goes in pieces). Both GPUs make the same sums in the
//! same order, so both count the same `v` for a piece, and each sends and receives one message
//! per piece.
//!
//! **Protocol.** Per piece, each GPU writes its part into the other's slot, then raises the
//! other's flag of that slot to `v`, then waits for its own flag of the slot to read `v` and
//! adds the other's part to its own. Two slots are enough: a GPU writes slot `v % 2` again with
//! message `v + 2` only after it took message `v + 1`, which the other sent after it took `v`.
//! An F32 sum of two terms is the same bits in either order, so both GPUs hold the same sum.
//!
//! With more ranks each follower sends to rank 0, which adds in rank order
//! and replies to each. Each link has its own inboxes, in pinned host memory
//! if the GPUs cannot reach each other. Slot reuse follows the same rule.
//!
//! **Host order.** Each GPU's graph launches on its own thread. Before either thread enqueues
//! a sum's kernels, both have queued everything before it (`arrived`), and neither goes past
//! it before the other has queued its kernels too (`queued`). A GPU therefore only ever waits
//! in this kernel for work already queued on the other GPU, never for a host thread that might
//! itself wait for the GPU (a CUDA graph's instantiation, a module load or a copy waits behind
//! a spinning kernel). CUDA graphs stay on: the op launches between captured segments.
//!
//! A wait that times out (a GPU that never sent) sets the error word: the step fails, and every
//! later sum fails at once (the counts no longer pair up).

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::ggml::{
    BufferType, Context, EXTERNAL_PARAMS, ExternalOp, GgmlError, Tensor, external_params, ffi,
    types,
};

static SUM: ExternalOp = ExternalOp {
    name: "pair_sum",
    cpu: cpu_sum,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_sum),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// The inbox header's size.
const HDR: usize = 512;
/// Where each slot's flag (u64) is in the header.
const FLAG_AT: [usize; 2] = [0, 128];
pub const MAX_RANKS: usize = 8;
/// How long a GPU waits for the other's part: the other has queued it, so it only runs what
/// it queued before (a sublayer at most).
const TIMEOUT: Duration = Duration::from_secs(10);
/// How long a thread waits for the other GPU's thread to reach the same sum: it may be building
/// a graph or allocating its compute buffer first.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const HOST_TIMEOUT: Duration = Duration::from_secs(120);
/// The default slot: a 512-token prompt chunk of a 5376-wide model (11 MB) in one piece.
pub const SLOT_BYTES: usize = 16 << 20;

/// One GPU's inbox.
struct Inbox {
    _ctx: Context,
    hdr: usize,
    slots: usize,
}

enum Action {
    Send(usize),
    Add(usize),
    Copy(usize),
}
pub struct PairSum {
    #[cfg(test)]
    pub(crate) probe: Option<tests::Probe>,
    slot: usize,
    inbox: Vec<Inbox>,
    // Send counters stay on the issuing GPU even for host inboxes.
    done: Vec<(Option<Context>, usize)>,
    /// Holds the error word (u32 at its start).
    _status: Context,
    err: usize,
    /// Per rank: the messages it has sent (pieces).
    sent: [AtomicU64; MAX_RANKS],
    /// Per rank: the sums it has started ([`Self::all_reduces`]).
    issued: [AtomicU32; MAX_RANKS],
    /// Per rank: the sums its thread has reached, and has queued (GPU sums).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    arrived: [AtomicU64; MAX_RANKS],
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    queued: [AtomicU64; MAX_RANKS],
}

// SAFETY: the contexts are only read after construction (their tensors' addresses); the
// inboxes are memory the GPUs (or threads) synchronize on through the flags; the rest is atomics.
unsafe impl Send for PairSum {}
unsafe impl Sync for PairSum {}

fn data(t: Tensor<'_>, buft: BufferType) -> Result<usize, GgmlError> {
    // ggml may fall back to pageable CPU memory when pinning fails.
    // SAFETY: an allocated tensor of ours.
    unsafe {
        let t = &*t.raw();
        if ffi::ggml_backend_buffer_get_type(t.buffer) != buft.raw() {
            return Err(GgmlError::External("all-reduce buffer type changed".into()));
        }
        Ok(t.data as usize)
    }
}

impl PairSum {
    /// The inboxes of ranks 0 and 1 in `bufts` (each GPU's own memory; host memory for graphs
    /// on the CPU), slots of `slot_bytes` (a multiple of 16). `status`: memory the host and
    /// both GPUs reach (the error word).
    pub fn new(
        bufts: [BufferType; 2],
        status: BufferType,
        slot_bytes: usize,
    ) -> Result<Self, GgmlError> {
        Self::group(&bufts, &bufts, status, slot_bytes)
    }

    pub(crate) fn group(
        own: &[BufferType],
        links: &[BufferType],
        status: BufferType,
        slot_bytes: usize,
    ) -> Result<Self, GgmlError> {
        assert!((2..=MAX_RANKS).contains(&own.len()));
        assert_eq!(links.len(), 2 * (own.len() - 1));
        assert!(slot_bytes >= 16 && slot_bytes.is_multiple_of(16));
        let mut inbox = Vec::new();
        for &buft in links {
            let ctx = Context::new(2, 0);
            let hdr = ctx.new_tensor(types::I8, &[HDR as i64]).named("hdr");
            let slots = ctx
                .new_tensor(types::I8, &[2 * slot_bytes as i64])
                .named("slots");
            ctx.alloc_tensors(buft)?;
            ctx.clear_buffers(0);
            inbox.push(Inbox {
                hdr: data(hdr, buft)?,
                slots: data(slots, buft)?,
                _ctx: ctx,
            });
        }
        let mut done = Vec::new();
        for (r, &buft) in own.iter().enumerate() {
            if own.len() == 2 && buft == links[r] {
                done.push((None, inbox[r].hdr + 256));
                continue;
            }
            let ctx = Context::new(1, 0);
            let counter = ctx.new_tensor(types::I32, &[1]);
            ctx.alloc_tensors(buft)?;
            ctx.clear_buffers(0);
            let addr = data(counter, buft)?;
            done.push((Some(ctx), addr));
        }
        let st = Context::new(1, 0);
        let word = st.new_tensor(types::I32, &[64]);
        st.alloc_tensors(status)?;
        st.clear_buffers(0);
        Ok(Self {
            #[cfg(test)]
            probe: None,
            slot: slot_bytes,
            inbox,
            done,
            err: data(word, status)?,
            _status: st,
            sent: Default::default(),
            issued: Default::default(),
            arrived: Default::default(),
            queued: Default::default(),
        })
    }

    pub fn ranks(&self) -> usize {
        self.done.len()
    }

    // Each link has consecutive inboxes for rank 0 and the follower.
    fn exchange(
        &self,
        me: usize,
        mut run: impl FnMut(Action) -> Result<(), String>,
    ) -> Result<(), String> {
        use Action::*;
        if self.ranks() == 2 {
            run(Send(1 - me))?;
            return run(Add(me));
        }
        if me != 0 {
            let i = 2 * (me - 1);
            run(Send(i))?;
            return run(Copy(i + 1));
        }
        for i in (0..self.inbox.len()).step_by(2) {
            run(Add(i))?;
        }
        for i in (1..self.inbox.len()).step_by(2) {
            run(Send(i))?;
        }
        Ok(())
    }

    /// The bytes of one slot: a bigger sum goes in pieces of this.
    pub fn slot_bytes(&self) -> usize {
        self.slot
    }

    /// Whether a wait timed out: every sum since has failed.
    pub fn failed(&self) -> bool {
        self.err_word().load(Ordering::Relaxed) != 0
    }

    /// The failure, if any, as an error message.
    pub fn error(&self) -> Option<String> {
        self.failed().then(|| {
            if self.ranks() > 2 {
                return "local all-reduce aborted (rank failure or timeout)".into();
            }
            "the GPUs' all-reduce timed out (one GPU stopped sending its partial sums)".into()
        })
    }

    /// The sums rank `rank` has started so far.
    pub fn all_reduces(&self, rank: usize) -> u32 {
        self.issued[rank].load(Ordering::Acquire)
    }

    /// Fails every sum from now on, the other rank's waiting one included.
    pub fn abort(&self) {
        self.err_word().store(1, Ordering::Release);
    }

    fn err_word(&self) -> &AtomicU32 {
        // SAFETY: the start of the status tensor (`self._status`), which lives as long as self.
        unsafe { &*(self.err as *const AtomicU32) }
    }

    fn flag(&self, inbox: usize, v: u64) -> *mut u64 {
        (self.inbox[inbox].hdr + FLAG_AT[(v & 1) as usize]) as *mut u64
    }

    /// Rank `rank`'s slot for message `v`.
    fn slot_of(&self, rank: usize, v: u64) -> usize {
        self.inbox[rank].slots + (v & 1) as usize * self.slot
    }

    /// The next message's value of `rank`.
    fn next(&self, rank: usize) -> u64 {
        self.sent[rank].fetch_add(1, Ordering::Relaxed) + 1
    }

    /// The pieces of a sum of `bytes`: `(offset, bytes)`.
    fn pieces(&self, bytes: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..bytes)
            .step_by(self.slot)
            .map(move |off| (off, self.slot.min(bytes - off)))
    }

    /// Rank `me`'s thread is at its `k`-th sum in `at` (`arrived` or `queued`): waits until the
    /// other's thread is too.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn meet(&self, at: &[AtomicU64; MAX_RANKS], me: usize, k: u64) -> Result<(), String> {
        at[me].store(k, Ordering::Release);
        let peers = &at[..self.ranks()];
        let t0 = Instant::now();
        let mut spins = 0u32;
        while peers.iter().any(|p| p.load(Ordering::Acquire) < k) {
            if self.failed() {
                return Err(self.error().unwrap_or_default());
            }
            if t0.elapsed() > HOST_TIMEOUT {
                self.err_word().store(1, Ordering::Relaxed);
                return Err(format!(
                    "the other GPU's thread did not reach all-reduce {k} in {HOST_TIMEOUT:?}"
                ));
            }
            spins += 1;
            if spins < 4096 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        Ok(())
    }
}

const P_ME: usize = 0;
const P_SUM: usize = 1;
const _: () = assert!(P_SUM + 2 <= EXTERNAL_PARAMS);

/// The sum of all ranks' partials at this graph node. `sum` must outlive every graph built with it.
pub fn all_reduce<'a>(ctx: &'a Context, sum: &PairSum, me: usize, x: Tensor<'a>) -> Tensor<'a> {
    assert!(
        me < sum.ranks() && x.ty() == types::F32,
        "pair_sum: rank {me}, F32"
    );
    let x = if x.is_contiguous() { x } else { ctx.cont(x) };
    let p = sum as *const PairSum as u64;
    let mut params = [0i32; P_SUM + 2];
    params[P_ME] = me as i32;
    params[P_SUM] = p as u32 as i32;
    params[P_SUM + 1] = (p >> 32) as u32 as i32;
    ctx.external_with(&SUM, types::F32, x.ne(), &[x], &params)
}

/// # Safety
/// `dst` is a node made by [`all_reduce`], its sum alive.
unsafe fn node_of(dst: &ffi::ggml_tensor) -> (&'static PairSum, usize) {
    let p = external_params(dst);
    let addr = (p[P_SUM] as u32 as u64) | ((p[P_SUM + 1] as u32 as u64) << 32);
    // SAFETY: the address the builder stored; the engine keeps the sum alive while graphs using
    // it exist.
    (
        unsafe { &*(addr as usize as *const PairSum) },
        p[P_ME] as usize,
    )
}

/// The CPU op (tests, and a CPU twin of the protocol): one thread does it all.
unsafe fn cpu_sum(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    if ith != 0 {
        return;
    }
    // SAFETY: a node of ours; its source, its data and the inboxes are host memory.
    unsafe {
        let (s, me) = node_of(dst);
        s.issued[me].fetch_add(1, Ordering::AcqRel);
        let x = (*dst.src[0]).data as *const u8;
        let out = dst.data as *mut u8;
        for (off, bytes) in s.pieces(ffi::ggml_nbytes(dst)) {
            let v = s.next(me);
            let mut own = x.add(off);
            let o = out.add(off);
            #[cfg(test)]
            if let Some(t) = &s.probe {
                t.put(s, me, v, std::slice::from_raw_parts(own.cast(), bytes / 4));
                if t.slow {
                    let want = t.reference(s, v, bytes / 4);
                    std::ptr::copy_nonoverlapping(want.as_ptr(), o.cast(), bytes / 4);
                    continue;
                }
            }
            let result = s.exchange(me, |action| {
                if s.failed() {
                    return Err(String::new());
                }
                let i = match action {
                    Action::Send(i) => {
                        std::ptr::copy_nonoverlapping(own, s.slot_of(i, v) as *mut u8, bytes);
                        AtomicU64::from_ptr(s.flag(i, v)).store(v, Ordering::Release);
                        return Ok(());
                    }
                    Action::Add(i) | Action::Copy(i) => i,
                };
                let t0 = Instant::now();
                while AtomicU64::from_ptr(s.flag(i, v)).load(Ordering::Acquire) != v {
                    if s.failed() || t0.elapsed() > TIMEOUT {
                        s.abort();
                        return Err(String::new());
                    }
                    if s.ranks() == 2 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
                let part = s.slot_of(i, v) as *const f32;
                if matches!(action, Action::Copy(_)) {
                    std::ptr::copy_nonoverlapping(part.cast(), o, bytes);
                } else {
                    for j in 0..bytes / 4 {
                        *o.cast::<f32>().add(j) = *own.cast::<f32>().add(j) + *part.add(j);
                    }
                    own = o;
                }
                Ok(())
            });
            if result.is_err() {
                std::ptr::write_bytes(o, 0, bytes);
            }
            #[cfg(test)]
            if let Some(t) = &s.probe
                && !s.failed()
            {
                t.check(s, v, std::slice::from_raw_parts(o.cast(), bytes / 4));
            }
        }
    }
}

#[cfg(feature = "cuda")]
const MAX_BLOCKS: u32 = 80;

#[cfg(feature = "cuda")]
unsafe fn cuda_sum(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    use super::link::{Kernel, THREADS};
    let blocks = |values: usize, per_thread: usize| -> u32 {
        let per_block = THREADS as usize * per_thread;
        (values.div_ceil(per_block) as u32).clamp(1, MAX_BLOCKS)
    };
    // SAFETY: a node of ours on the stream's device; its source and data are device memory,
    // the inboxes peer-accessible VRAM or pinned host memory.
    unsafe {
        let (s, me) = node_of(dst);
        if let Some(e) = s.error() {
            return Err(e);
        }
        s.issued[me].fetch_add(1, Ordering::AcqRel);
        let k = s.arrived[me].load(Ordering::Relaxed) + 1;
        s.meet(&s.arrived, me, k)?;
        let x = (*dst.src[0]).data as *const u8;
        let out = dst.data as *mut u8;
        let err = s.err as *mut u32;
        let mut queued = Ok(());
        for (off, bytes) in s.pieces(ffi::ggml_nbytes(dst)) {
            let v = s.next(me);
            let mut own = x.add(off);
            queued = s.exchange(me, |action| {
                let mut op = Kernel::empty(v, err, TIMEOUT);
                match action {
                    Action::Send(i) => {
                        op.seg_dst[0] = s.slot_of(i, v) as *mut u8;
                        op.seg_src[0] = own;
                        op.seg_bytes[0] = bytes as i64;
                        op.flag = s.flag(i, v);
                        op.done = s.done[me].1 as *mut u32;
                        op.launch(blocks(bytes, 64), stream)
                    }
                    Action::Add(i) | Action::Copy(i) => {
                        op.mode = 1 + i32::from(matches!(action, Action::Add(_)));
                        op.flag = s.flag(i, v);
                        op.from = s.slot_of(i, v) as *const u8;
                        op.own = own.cast();
                        op.dst = out.add(off);
                        op.n = (bytes / 4) as i64;
                        own = op.dst;
                        op.launch(blocks(bytes / 4, 4), stream)
                    }
                }
            });
            if queued.is_err() {
                s.abort();
                break;
            }
        }
        // Even after a failed launch: the other thread must not wait here for two minutes.
        let met = s.meet(&s.queued, me, k);
        queued.map_err(|e| format!("pair_sum: {e}"))?;
        met
    }
}

#[cfg(test)]
pub(crate) mod tests;
