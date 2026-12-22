//! The all-reduce of tensor parallelism over the GPUs of one process, one rank each
//! (`--tp-per-gpu`, #691): an external op ([`all_reduce`]) each GPU's graph runs where a
//! layer's partial sums meet, with the kernel of [`super::link`]. Model-neutral: any F32
//! tensor, the same on every GPU.
//!
//! **Rounds.** The two GPUs of an NVLink pair swap their parts and each adds them. With four
//! ranks (#1437) a second round follows: rank `r` swaps its pair's sum with rank `r ^ 2` of the
//! other pair. Ranks 0,1 and 2,3 are the pairs, so on an AC922 the first round is over NVLink
//! and only the second crosses the sockets, one exchange a GPU. In general `log2(ranks)`
//! rounds, round `k` with rank `r ^ (1 << k)`: every rank adds the same two terms in some order,
//! so all of them hold the same bits.
//!
//! **Memory.** Every GPU has an inbox per round: a header (a flag per slot) and two slots of
//! [`PairSum::slot_bytes`] each, in its own VRAM where its partner of the round can write there
//! (a peer over NVLink), else in host memory both reach. Its sends' block counter is in its
//! VRAM. A message goes into slot `v % 2` of the receiver's inbox of the round, `v` its value:
//! the count of messages its sender has sent in that round, one per piece of a sum (a sum bigger
//! than a slot goes in pieces). The GPUs make the same sums in the same order, so both ends
//! count the same `v` for a piece, and each sends and receives one message per piece and round.
//!
//! **Protocol.** Per piece, each GPU writes its part into the other's slot, then raises the
//! other's flag of that slot to `v`, then waits for its own flag of the slot to read `v` and
//! adds the other's part to its own. Two slots are enough: a GPU writes slot `v % 2` again with
//! message `v + 2` only after it took message `v + 1`, which the other sent after it took `v`.
//! An F32 sum of two terms is the same bits in either order.
//!
//! **Host order.** Each GPU's graph launches on its own thread. Before any thread enqueues
//! a sum's kernels, all have queued everything before it (`arrived`), and none goes past
//! it before the others have queued their kernels too (`queued`). A GPU therefore only ever
//! waits in this kernel for work already queued on another GPU, never for a host thread that might
//! itself wait for the GPU (a CUDA graph's instantiation, a module load or a copy waits behind
//! a spinning kernel). With ggml's CUDA graphs the op launches between captured segments.
//!
//! **In a stage graph** (`--tp-stage-graphs`, #1437): on the GPU a message's value comes from a
//! count in the GPU's own memory, which the add moves on, so the sum's launches depend on the
//! node alone and a capture may hold them ([`crate::ggml::stage_graph`]). The threads then meet
//! once per launched capture instead of at each of its sums ([`gate`]): before the launch, with
//! everything before it queued on every GPU (its own capture made and instantiated), and after
//! it. A rank that runs the same graph directly meets at each sum as before, and finds the other
//! already past them.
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
/// Where round 0's message count (u64) is in a rank's own memory, after its block counter; the
/// other rounds' follow.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const SEQ_AT: usize = 64;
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

/// Where a rank's block counter and its inbox of each round are.
pub struct RankMemory {
    /// The GPU's own memory (the CPU's for graphs on the CPU).
    pub own: BufferType,
    /// Per round: memory this rank reads and its partner of the round writes.
    pub inbox: Vec<BufferType>,
}

/// The inboxes and counts of the ranks.
pub struct PairSum {
    slot: usize,
    ranks: usize,
    rounds: usize,
    /// Per rank and round (`rank * rounds + round`).
    inbox: Vec<Inbox>,
    /// Per rank: its sends' block counter (u32), in its own memory.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    done: Vec<(Context, usize)>,
    /// Holds the error word (u32 at its start).
    _status: Context,
    err: usize,
    /// Per rank and round, as `inbox`: the messages it has sent (pieces).
    sent: Vec<AtomicU64>,
    /// Per rank: the sums it has started ([`Self::all_reduces`]).
    issued: Vec<AtomicU32>,
    /// Per rank: the sums its thread has reached, and has queued (GPU sums).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    arrived: Vec<AtomicU64>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    queued: Vec<AtomicU64>,
}

// SAFETY: the contexts are only read after construction (their tensors' addresses); the
// inboxes are memory the GPUs (or threads) synchronize on through the flags; the rest is atomics.
unsafe impl Send for PairSum {}
unsafe impl Sync for PairSum {}

fn data(t: Tensor<'_>) -> usize {
    // SAFETY: an allocated tensor of ours.
    unsafe { (*t.raw()).data as usize }
}

impl PairSum {
    /// The inboxes of the ranks in `memory` (a power of two of them, each with an inbox per
    /// round), slots of `slot_bytes` (a multiple of 16). `status`: memory the host and every
    /// GPU reach (the error word).
    pub fn new(
        memory: &[RankMemory],
        status: BufferType,
        slot_bytes: usize,
    ) -> Result<Self, GgmlError> {
        assert!(slot_bytes >= 16 && slot_bytes.is_multiple_of(16));
        let ranks = memory.len();
        assert!(ranks >= 2 && ranks.is_power_of_two(), "{ranks} ranks");
        let rounds = ranks.ilog2() as usize;
        let mut inbox = Vec::with_capacity(ranks * rounds);
        let mut done = Vec::with_capacity(ranks);
        for m in memory {
            assert_eq!(m.inbox.len(), rounds, "an inbox per round");
            for &buft in &m.inbox {
                let ctx = Context::new(2, 0);
                let hdr = ctx.new_tensor(types::I8, &[HDR as i64]).named("hdr");
                let slots = ctx
                    .new_tensor(types::I8, &[2 * slot_bytes as i64])
                    .named("slots");
                ctx.alloc_tensors(buft)?;
                ctx.clear_buffers(0);
                inbox.push(Inbox {
                    hdr: data(hdr),
                    slots: data(slots),
                    _ctx: ctx,
                });
            }
            let ctx = Context::new(1, 0);
            let count = ctx.new_tensor(types::I32, &[64]);
            ctx.alloc_tensors(m.own)?;
            ctx.clear_buffers(0);
            let at = data(count);
            done.push((ctx, at));
        }
        let st = Context::new(1, 0);
        let word = st.new_tensor(types::I32, &[64]);
        st.alloc_tensors(status)?;
        st.clear_buffers(0);
        let zeros = |n: usize| (0..n).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();
        Ok(Self {
            slot: slot_bytes,
            ranks,
            rounds,
            inbox,
            done,
            err: data(word),
            _status: st,
            sent: zeros(ranks * rounds),
            issued: (0..ranks).map(|_| AtomicU32::new(0)).collect(),
            arrived: zeros(ranks),
            queued: zeros(ranks),
        })
    }

    /// The ranks that sum.
    pub fn ranks(&self) -> usize {
        self.ranks
    }

    /// Rank `me`'s partner in round `k`.
    fn partner(me: usize, k: usize) -> usize {
        me ^ (1 << k)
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
            "the GPUs' all-reduce timed out (one GPU stopped sending its partial sums)".into()
        })
    }

    /// The sums rank `rank` has started so far.
    pub fn all_reduces(&self, rank: usize) -> u32 {
        self.issued[rank].load(Ordering::Acquire)
    }

    /// Fails every sum from now on, the other rank's waiting one included.
    pub fn abort(&self) {
        self.err_word().store(1, Ordering::Relaxed);
    }

    fn err_word(&self) -> &AtomicU32 {
        // SAFETY: the start of the status tensor (`self._status`), which lives as long as self.
        unsafe { &*(self.err as *const AtomicU32) }
    }

    fn flag(&self, rank: usize, k: usize, v: u64) -> &AtomicU64 {
        let hdr = self.inbox[rank * self.rounds + k].hdr;
        // SAFETY: inside the header, 8-byte aligned; host memory whenever the CPU op runs.
        unsafe { &*((hdr + FLAG_AT[(v & 1) as usize]) as *const AtomicU64) }
    }

    /// Rank `rank`'s slot for message `v` of round `k`.
    fn slot_of(&self, rank: usize, k: usize, v: u64) -> usize {
        self.inbox[rank * self.rounds + k].slots + (v & 1) as usize * self.slot
    }

    /// The next message's value of `rank` in round `k`.
    fn next(&self, rank: usize, k: usize) -> u64 {
        self.sent[rank * self.rounds + k].fetch_add(1, Ordering::Relaxed) + 1
    }

    /// The pieces of a sum of `bytes`: `(offset, bytes)`.
    fn pieces(&self, bytes: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..bytes)
            .step_by(self.slot)
            .map(move |off| (off, self.slot.min(bytes - off)))
    }

    /// Rank `me`'s thread is at its sum `to` in `at` (`arrived` or `queued`): waits until every
    /// other rank's thread is at sum `k` or past it.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn meet(&self, at: &[AtomicU64], me: usize, k: u64, to: u64) -> Result<(), String> {
        at[me].store(to, Ordering::Release);
        let t0 = Instant::now();
        let mut spins = 0u32;
        while at.iter().any(|r| r.load(Ordering::Acquire) < k) {
            if self.failed() {
                return Err(self.error().unwrap_or_default());
            }
            if t0.elapsed() > HOST_TIMEOUT {
                self.err_word().store(1, Ordering::Relaxed);
                return Err(format!(
                    "another GPU's thread did not reach all-reduce {k} in {HOST_TIMEOUT:?}"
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

/// Rank `me`'s `x` (F32) plus the other ranks' at the same point of their graphs: the same bits
/// on all. `sum` must outlive every graph built with it.
pub fn all_reduce<'a>(ctx: &'a Context, sum: &PairSum, me: usize, x: Tensor<'a>) -> Tensor<'a> {
    assert!(
        me < sum.ranks && x.ty() == types::F32,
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
            // Each round adds the partner's part to what the rounds before gave.
            let mut own = x.add(off);
            for k in 0..s.rounds {
                let other = PairSum::partner(me, k);
                let v = s.next(me, k);
                std::ptr::copy_nonoverlapping(own, s.slot_of(other, k, v) as *mut u8, bytes);
                s.flag(other, k, v).store(v, Ordering::Release);
                let t0 = Instant::now();
                while s.flag(me, k, v).load(Ordering::Acquire) != v {
                    if s.failed() || t0.elapsed() > TIMEOUT {
                        s.err_word().store(1, Ordering::Relaxed);
                        break;
                    }
                    std::hint::spin_loop();
                }
                let part = s.slot_of(me, k, v) as *const f32;
                let (o, own_f) = (out.add(off) as *mut f32, own as *const f32);
                for i in 0..bytes / 4 {
                    *o.add(i) = *own_f.add(i) + *part.add(i);
                }
                own = out.add(off);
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
    // the inboxes VRAM of this GPU and of its peer (peer access on).
    unsafe {
        let (s, me) = node_of(dst);
        if let Some(e) = s.error() {
            return Err(e);
        }
        // Recorded into a stage graph: nothing runs now, the launch meets ([`gate`]).
        let recording = capturing(stream);
        let k = s.arrived[me].load(Ordering::Relaxed) + 1;
        if !recording {
            s.issued[me].fetch_add(1, Ordering::AcqRel);
            s.meet(&s.arrived, me, k, k)?;
        }
        let x = (*dst.src[0]).data as *const u8;
        let out = dst.data as *mut u8;
        let err = s.err as *mut u32;
        let mut queued = Ok(());
        'sum: for (off, bytes) in s.pieces(ffi::ggml_nbytes(dst)) {
            // Each round adds the partner's part to what the rounds before gave.
            let mut own = x.add(off);
            for round in 0..s.rounds {
                let other = PairSum::partner(me, round);
                // The value, and with it the slot, is the kernel's (`seq`).
                let mut k = Kernel::empty(0, err, TIMEOUT);
                k.done = s.done[me].1 as *mut u32;
                k.seq = (s.done[me].1 + SEQ_AT + 8 * round) as *mut u64;
                k.slot_bytes = s.slot as i64;
                let mut send = k;
                send.seg_dst[0] = s.slot_of(other, round, 0) as *mut u8;
                send.seg_src[0] = own;
                send.seg_bytes[0] = bytes as i64;
                send.flag = s.flag(other, round, 0).as_ptr();
                // 16 bytes a thread, a few loads each.
                queued = send.launch(blocks(bytes, 64), stream);
                if queued.is_err() {
                    break 'sum;
                }
                let mut add = k;
                add.mode = 2;
                add.flag = s.flag(me, round, 0).as_ptr();
                add.from = s.slot_of(me, round, 0) as *const u8;
                add.own = own as *const f32;
                add.dst = out.add(off);
                add.n = (bytes / 4) as i64;
                queued = add.launch(blocks(bytes / 4, 4), stream);
                if queued.is_err() {
                    break 'sum;
                }
                own = out.add(off);
            }
        }
        // Even after a failed launch: the other thread must not wait here for two minutes.
        let met = if recording {
            Ok(())
        } else {
            s.meet(&s.queued, me, k, k)
        };
        queued.map_err(|e| format!("pair_sum: {e}"))?;
        met
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn cudaStreamIsCapturing(stream: *mut c_void, status: *mut i32) -> i32;
}

/// Whether `stream` records a CUDA graph now.
#[cfg(feature = "cuda")]
fn capturing(stream: *mut c_void) -> bool {
    let mut status = 0;
    // SAFETY: a live stream; the call writes its out-parameter.
    let e = unsafe { cudaStreamIsCapturing(stream, &mut status) };
    e == 0 && status != 0
}

/// Whether captures may hold the sum ([`crate::model::core::stage_ops`]).
static CAPTURED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--tp-stage-graphs`: lets stage graphs from now on hold the sums, met at once per capture.
pub fn set_captured(on: bool) {
    CAPTURED.store(on, Ordering::Relaxed);
    if on {
        crate::ggml::stage_graph::set_launch_gate(gate);
    }
}

/// See [`set_captured`].
pub(crate) fn captured() -> bool {
    CAPTURED.load(Ordering::Relaxed)
}

/// Around the launch of a capture that holds the sums `nodes` (in order): with every thread at
/// the first of them before it (`before`), and past the last of them after it, as [`all_reduce`]
/// launched directly does around each one.
fn gate(nodes: &[&ffi::ggml_tensor], before: bool) -> Result<(), String> {
    let mut sums = nodes.iter().filter(|n| {
        // SAFETY: live nodes of the graph about to launch.
        unsafe { crate::ggml::op_of(**n) }.is_some_and(|op| op.name == SUM.name)
    });
    let Some(first) = sums.next() else {
        return Ok(());
    };
    let n = 1 + sums.count() as u64;
    // SAFETY: a node of `all_reduce`, its sum alive while its graph is.
    let (s, me) = unsafe { node_of(first) };
    if let Some(e) = s.error() {
        return Err(e);
    }
    if before {
        s.issued[me].fetch_add(n as u32, Ordering::AcqRel);
        let k = s.arrived[me].load(Ordering::Relaxed);
        s.meet(&s.arrived, me, k + 1, k + n)
    } else {
        let k = s.arrived[me].load(Ordering::Relaxed);
        s.meet(&s.queued, me, k, k)
    }
}

#[cfg(test)]
mod tests;
