//! The all-reduce of tensor parallelism over the two GPUs of an NVLink pair in one process
//! (`--tp-per-gpu`, #691): an external op ([`all_reduce`]) each GPU's graph runs where a
//! layer's partial sums meet, over NVLink peer writes (`src/cuda/pair_sum.cu`).
//! Model-neutral: any F32 tensor, the same on both GPUs.
//!
//! **Memory.** Every GPU has an inbox in its own VRAM: a header (a flag per slot, the count of
//! messages it has finished, its kernel's block counters) and two slots of [`PairSum::slot_bytes`] each. A message goes into slot `v %
//! 2` of the receiver's inbox, `v` its value: the count of messages its sender has sent, one per
//! piece of a sum (a sum bigger than a slot goes in pieces). Both GPUs make the same sums in the
//! same order, so both count the same `v` for a piece, and each sends and receives one message
//! per piece.
//!
//! **Protocol.** Per piece, one kernel on each GPU: it reads `v` from the GPU's own count, writes
//! its part into the other's slot, then raises the other's flag of that slot to `v`, then waits
//! for its own flag of the slot to read `v` and adds the other's part to its own. Two slots are enough: a GPU writes slot `v % 2` again with
//! message `v + 2` only after it took message `v + 1`, which the other sent after it took `v`.
//! An F32 sum of two terms is the same bits in either order, so both GPUs hold the same sum.
//!
//! # Through host memory
//!
//! Two GPUs without peer access (two PCIe cards behind a host that doesn't route between them,
//! #1467) have their inboxes in pinned host memory ([`PairSum::through_host`]). The same
//! protocol with a flag per 16 KB chunk instead of one per message: block `c` writes chunk `c`,
//! raises its flag, waits for the other's chunk `c` and adds it. No block waits for another of
//! its own GPU, a small sum is one block, and in a big one both directions of the link are busy
//! at once. The counters stay in each GPU's own memory, so these sums are captured too. With
//! [`set_half`] the values cross as BF16.
//!
//! **Host order.** Each GPU's graph launches on its own thread. Before either thread enqueues
//! a sum's kernels, both have queued everything before it (`arrived`), and neither goes past
//! it before the other has queued its kernels too (`queued`). A GPU therefore only ever waits
//! in this kernel for work already queued on the other GPU, never for a host thread that might
//! itself wait for the GPU (a CUDA graph's instantiation, a module load or a copy waits behind
//! a spinning kernel). CUDA graphs stay on: the op launches between captured segments.
//!
//! In a stage graph the kernels are part of the capture ([`MEETING`]): the count is in device
//! memory, so a replay needs nothing from the host, and the threads meet once per captured piece
//! instead of once per sum: before it is launched (the other has queued everything before the
//! piece's first sum) and after (it has queued the piece's last one). In between this thread only
//! launches. The other may still be queuing the same sums one by one: what its GPU waits for is
//! queued here, so its thread always gets on.
//!
//! **Shares.** Two more exchanges run over the same messages, for steps whose per-token work each
//! GPU does for its own share of the tokens only (`--tp-prefill tokens`, #1465): [`reduce_scatter`]
//! gives a GPU the sum of its share's columns, [`all_gather`] both shares' columns on both. A
//! message then holds what the other GPU needs, and one share may be longer than the other: both
//! GPUs send as many messages as the longer one takes, the last ones possibly empty.
//!
//! **Two pairs.** With `--tp 2 --gpus 4` each rank has two GPUs, half of the layers on each, and every
//! NVLink pair sums its own layers: one [`PairSum`] per pair, with counts of its own, since the
//! pairs may be at different pieces of a prompt. The first pair's holds the other's
//! ([`PairSum::with_later`]) and stops both when one stops.
//!
//! A wait that times out (a GPU that never sent) sets the error word: the step fails, and every
//! later sum fails at once (the counts no longer pair up).

use std::ops::Range;
#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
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
/// Where the kernel's block counters (u32: blocks that have sent, that have added) and its count
/// of finished messages (u64) are in the header.
#[cfg(feature = "cuda")]
const SENT_AT: usize = 256;
#[cfg(feature = "cuda")]
const DONE_AT: usize = 320;
#[cfg(feature = "cuda")]
const COUNT_AT: usize = 384;
/// How long a GPU waits for the other's part: the other has queued it, so it only runs what
/// it queued before (a sublayer at most).
/// (Tests: past the limit at which [`watch`] says where the ranks wait.)
const TIMEOUT: Duration = Duration::from_secs(if cfg!(test) { 90 } else { 10 });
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
    /// Its GPU's own words (block counters, count of finished messages) at [`SENT_AT`] and so on:
    /// the header itself, or a block of the GPU's memory when the header is in host memory.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    own: usize,
    _own: Option<Context>,
}

/// Host inboxes: the bytes handed over at a time, each chunk with a flag of its own.
pub const HOST_CHUNK: usize = 16 << 10;
/// Host inboxes: the chunk flags of one slot are this far apart (a cache line each).
const HOST_FLAG_STRIDE: usize = 64;

/// See [`set_half`].
static HALF: AtomicBool = AtomicBool::new(false);

/// Whether the sums of a layer's activations ([`all_reduce_layer`]) that go through host memory
/// send BF16 (`legion serve --tp-sum-bf16`): half the bytes. Each GPU rounds its own part the same way
/// before it adds, in F32, so both still hold the same sum. Set before the first graph is built.
pub fn set_half(on: bool) {
    HALF.store(on, Ordering::Relaxed);
}

/// The inboxes and counts of the two GPUs (ranks 0 and 1).
pub struct PairSum {
    slot: usize,
    inbox: [Inbox; 2],
    /// The inboxes are in pinned host memory ([`Self::through_host`]).
    host: bool,
    /// Holds the error word (u32 at its start).
    _status: Context,
    err: usize,
    /// Per rank: the messages it has sent (pieces) through the CPU op; a GPU counts its own.
    sent: [AtomicU64; 2],
    /// Per rank: the sums its thread has reached (GPU sums), and has queued (the CPU op counts its
    /// own here too, [`Self::all_reduces`]).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    arrived: [AtomicU64; 2],
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    queued: [AtomicU64; 2],
    /// Why the pair stopped, where a rank said so ([`Self::abort`]).
    why: OnceLock<String>,
    /// The sums of the GPU pairs with the later layers ([`Self::with_later`]).
    later: Vec<PairSum>,
    /// Where the ranks are (tests).
    #[cfg(test)]
    pub(crate) trace: watch::Trace,
    /// Rank 0's next step fails (tests).
    #[cfg(test)]
    pub(crate) fail_step: std::sync::atomic::AtomicBool,
    /// Per rank: its next KV block copy fails (tests).
    #[cfg(test)]
    pub(crate) fail_copy: [std::sync::atomic::AtomicBool; 2],
}

// SAFETY: the contexts are only read after construction (their tensors' addresses); the
// inboxes are memory the GPUs (or threads) synchronize on through the flags; the rest is atomics.
unsafe impl Send for PairSum {}
unsafe impl Sync for PairSum {}

fn data(t: Tensor<'_>) -> usize {
    // SAFETY: an allocated tensor of ours.
    unsafe { (*t.raw()).data as usize }
}

/// `t` is really in `buft`'s memory.
fn pinned(t: Tensor<'_>, buft: BufferType) -> Result<(), GgmlError> {
    // SAFETY: an allocated tensor of ours.
    let got = unsafe { ffi::ggml_backend_buffer_get_type((*t.raw()).buffer) };
    if got == buft.raw() {
        Ok(())
    } else {
        Err(GgmlError::External(
            "no pinned host memory for the GPUs' all-reduce".into(),
        ))
    }
}

/// The header of a host inbox: both slots' chunk flags.
fn host_hdr(slot_bytes: usize) -> usize {
    2 * slot_bytes.div_ceil(HOST_CHUNK) * HOST_FLAG_STRIDE
}

/// The blocks of a sum of `bytes` through host memory: one per chunk, up to the kernel's most.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn host_blocks(bytes: usize, most: usize) -> u32 {
    bytes.div_ceil(HOST_CHUNK).clamp(1, most) as u32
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
        Self::with(bufts, None, status, slot_bytes)
    }

    /// Two GPUs without peer access: the inboxes in `host`, pinned memory both reach, each GPU's
    /// counters in its own (`gpus`), so captured sums replay as over NVLink.
    pub fn through_host(
        gpus: [BufferType; 2],
        host: BufferType,
        slot_bytes: usize,
    ) -> Result<Self, GgmlError> {
        Self::with([host, host], Some(gpus), host, slot_bytes)
    }

    fn with(
        bufts: [BufferType; 2],
        gpus: Option<[BufferType; 2]>,
        status: BufferType,
        slot_bytes: usize,
    ) -> Result<Self, GgmlError> {
        assert!(slot_bytes >= 16 && slot_bytes.is_multiple_of(16));
        let host = gpus.is_some();
        let hdr_bytes = if host { host_hdr(slot_bytes) } else { HDR };
        let inbox = [0, 1].map(|r| {
            let buft = bufts[r];
            let ctx = Context::new(2, 0);
            let hdr = ctx.new_tensor(types::I8, &[hdr_bytes as i64]).named("hdr");
            let slots = ctx
                .new_tensor(types::I8, &[2 * slot_bytes as i64])
                .named("slots");
            ctx.alloc_tensors(buft)?;
            ctx.clear_buffers(0);
            let own = gpus
                .map(|g| {
                    // ggml hands out pageable memory when pinning fails: no GPU reaches that.
                    pinned(slots, buft)?;
                    let own = Context::new(1, 0);
                    let words = own.new_tensor(types::I8, &[HDR as i64]);
                    own.alloc_tensors(g[r])?;
                    own.clear_buffers(0);
                    Ok::<_, GgmlError>((data(words), own))
                })
                .transpose()?;
            let hdr = data(hdr);
            Ok::<_, GgmlError>(Inbox {
                hdr,
                slots: data(slots),
                _ctx: ctx,
                own: own.as_ref().map_or(hdr, |o| o.0),
                _own: own.map(|o| o.1),
            })
        });
        let [a, b] = inbox;
        let inbox = [a?, b?];
        let st = Context::new(1, 0);
        let word = st.new_tensor(types::I32, &[64]);
        st.alloc_tensors(status)?;
        st.clear_buffers(0);
        // Here, so that a process without such sums never looks for them in its captures.
        crate::ggml::stage_graph::set_meeting(&MEETING);
        Ok(Self {
            slot: slot_bytes,
            inbox,
            host,
            err: data(word),
            _status: st,
            sent: Default::default(),
            arrived: Default::default(),
            queued: Default::default(),
            why: OnceLock::new(),
            later: Vec::new(),
            #[cfg(test)]
            trace: Default::default(),
            #[cfg(test)]
            fail_step: Default::default(),
            #[cfg(test)]
            fail_copy: Default::default(),
        })
    }

    /// This sum for the first layers, `later` for the GPU pairs with the ones after them, in the
    /// order of the layers.
    pub fn with_later(mut self, later: Vec<PairSum>) -> Self {
        self.later = later;
        self
    }

    /// The GPU pairs the layers are split over.
    pub fn pairs(&self) -> usize {
        1 + self.later.len()
    }

    /// The sum of the `i`-th GPU pair.
    pub fn pair(&self, i: usize) -> &PairSum {
        if i == 0 { self } else { &self.later[i - 1] }
    }

    /// Whether the parts meet in pinned host memory instead of the GPUs' own.
    pub fn over_host(&self) -> bool {
        self.host
    }

    /// Whether rank `rank`'s KV block copy fails now ([`Self::fail_copy`]).
    #[cfg(test)]
    pub(crate) fn fails_copy(&self, rank: usize) -> bool {
        self.fail_copy[rank].swap(false, Ordering::AcqRel)
    }

    /// The bytes of one slot: a bigger sum goes in pieces of this.
    pub fn slot_bytes(&self) -> usize {
        self.slot
    }

    /// Whether a wait timed out or a rank gave up ([`Self::abort`]), here or on a later pair: every
    /// sum since has failed.
    pub fn failed(&self) -> bool {
        self.err_word().load(Ordering::Acquire) != 0 || self.later.iter().any(Self::failed)
    }

    /// A rank's step failed: the ranks' counts may no longer pair up, so every sum fails from
    /// here on, and whoever waits for that rank (thread or kernel) stops waiting. Without this
    /// the failed rank's next step could meet the other's old one, each adding the other's wrong
    /// sum with no error. The server then ends ([`crate::engine::Engine::stopped`]) with the
    /// first `why`. The later pairs stop too.
    pub fn abort(&self, why: impl Into<String>) {
        let why = why.into();
        for s in &self.later {
            s.abort(&why[..]);
        }
        let _ = self.why.set(why);
        self.err_word().store(1, Ordering::Release);
    }

    /// The failure, if any, as an error message.
    pub fn error(&self) -> Option<String> {
        self.failed().then(|| {
            let why = (std::iter::once(self).chain(&self.later))
                .find_map(|s| s.why.get())
                .map_or("a GPU stopped sending its partial sums", |w| w);
            format!("the GPUs' all-reduce stopped, the server has to restart: {why}")
        })
    }

    /// The sums rank `rank` has queued (on the CPU: run) so far on this pair.
    pub fn all_reduces(&self, rank: usize) -> u64 {
        self.queued[rank].load(Ordering::Acquire)
    }

    fn err_word(&self) -> &AtomicU32 {
        // SAFETY: the start of the status tensor (`self._status`), which lives as long as self.
        unsafe { &*(self.err as *const AtomicU32) }
    }

    fn flag(&self, rank: usize, v: u64) -> &AtomicU64 {
        // SAFETY: inside the header, 8-byte aligned; host memory whenever the CPU op runs.
        unsafe { &*((self.inbox[rank].hdr + FLAG_AT[(v & 1) as usize]) as *const AtomicU64) }
    }

    /// Rank `rank`'s slot for message `v`.
    fn slot_of(&self, rank: usize, v: u64) -> usize {
        self.inbox[rank].slots + (v & 1) as usize * self.slot
    }

    /// The next message's value of `rank`.
    fn next(&self, rank: usize) -> u64 {
        self.sent[rank].fetch_add(1, Ordering::Relaxed) + 1
    }

    /// The messages of an exchange that sends `send` bytes and receives `recv`: the part of each
    /// a message holds, `(offset, bytes)` of what is sent and of what is received. As many on both
    /// GPUs, which see the two numbers the other way round.
    fn pieces(&self, send: usize, recv: usize) -> impl Iterator<Item = [(usize, usize); 2]> + '_ {
        (0..send.max(recv)).step_by(self.slot).map(move |off| {
            [send, recv].map(|n| (off.min(n), self.slot.min(n.saturating_sub(off))))
        })
    }

    /// Rank `me`'s thread is at its `k`-th sum in `at` (`arrived` or `queued`): waits until the
    /// other's thread is too.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn meet(&self, at: &[AtomicU64; 2], me: usize, k: u64) -> Result<(), String> {
        at[me].store(k, Ordering::Release);
        let other = &at[1 - me];
        let t0 = Instant::now();
        let mut spins = 0u32;
        while other.load(Ordering::Acquire) < k {
            if self.failed() {
                return Err(self.error().unwrap_or_default());
            }
            if t0.elapsed() > HOST_TIMEOUT {
                let why = format!(
                    "the other GPU's thread did not reach all-reduce {k} in {HOST_TIMEOUT:?}"
                );
                self.abort(&why[..]);
                return Err(why);
            }
            spins += 1;
            if spins < 4096 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        // The other may have got here before the ranks gave up.
        self.error().map_or(Ok(()), Err)
    }
}

const P_ME: usize = 0;
const P_SUM: usize = 1;
/// The node's [`Kind`].
const P_KIND: usize = 3;
/// The columns of rank 0's share ([`Kind::Scatter`], [`Kind::Gather`]).
const P_CUT: usize = 4;
/// Whether the values cross as BF16.
const P_HALF: usize = 5;
const _: () = assert!(P_HALF < EXTERNAL_PARAMS);

/// What a node exchanges with the other rank's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// [`all_reduce`].
    Sum = 0,
    /// [`reduce_scatter`].
    Scatter = 1,
    /// [`all_gather`].
    Gather = 2,
}

/// The bytes of a node's exchange.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Parts {
    /// Of the source: what the other rank gets.
    send: Range<usize>,
    /// Of the output: what the other rank's bytes make.
    recv: Range<usize>,
    /// Where the source's values start that are added to the received ones; `None`: copied.
    add: Option<usize>,
    /// Where in the output the bytes sent also go.
    keep: Option<usize>,
}

/// The exchange of rank `me` over a tensor of `cols` columns of `row` bytes, the first `cut` of
/// them rank 0's share.
fn parts(kind: Kind, me: usize, row: usize, cols: usize, cut: usize) -> Parts {
    let shares = [0..cut * row, cut * row..cols * row];
    let (mine, theirs) = (shares[me].clone(), shares[1 - me].clone());
    match kind {
        Kind::Sum => Parts {
            send: 0..cols * row,
            recv: 0..cols * row,
            add: Some(0),
            keep: None,
        },
        Kind::Scatter => Parts {
            send: theirs,
            recv: 0..mine.len(),
            add: Some(mine.start),
            keep: None,
        },
        Kind::Gather => Parts {
            send: 0..mine.len(),
            recv: theirs,
            add: None,
            keep: Some(mine.start),
        },
    }
}

/// A node of `kind` for rank `me` from `x`, `ne` its output's shape.
fn node<'a>(
    ctx: &'a Context,
    sum: &PairSum,
    me: usize,
    x: Tensor<'a>,
    kind: Kind,
    ne: [i64; 4],
    cut: usize,
) -> Tensor<'a> {
    let x = if x.is_contiguous() { x } else { ctx.cont(x) };
    let p = sum as *const PairSum as u64;
    let mut params = [0i32; P_HALF + 1];
    params[P_ME] = me as i32;
    params[P_SUM] = p as u32 as i32;
    params[P_SUM + 1] = (p >> 32) as u32 as i32;
    params[P_KIND] = kind as i32;
    params[P_CUT] = i32::try_from(cut).expect("pair_sum: the cut");
    ctx.external_with(&SUM, x.ty(), ne, &[x], &params)
}

/// Rank `me`'s `x` (F32) plus the other rank's at the same point of its graph: the same bits on
/// both. `sum` must outlive every graph built with it.
pub fn all_reduce<'a>(ctx: &'a Context, sum: &PairSum, me: usize, x: Tensor<'a>) -> Tensor<'a> {
    assert!(me < 2 && x.ty() == types::F32, "pair_sum: rank {me}, F32");
    node(ctx, sum, me, x, Kind::Sum, x.ne(), 0)
}

/// [`all_reduce`] of a layer's activations, which may cross as BF16 ([`set_half`]). Not for a sum
/// that carries anything exact: a split DFlash drafter's lost its drafts that way.
pub(crate) fn all_reduce_layer<'a>(
    ctx: &'a Context,
    sum: &PairSum,
    me: usize,
    x: Tensor<'a>,
) -> Tensor<'a> {
    let t = all_reduce(ctx, sum, me, x);
    // SAFETY: a fresh node of ours; its params lie behind ggml's custom-op header.
    unsafe { crate::ggml::set_external_param(t.raw(), P_HALF, half() as i32) };
    t
}

/// Whether the node `t` of a sum sends BF16, for tests.
#[cfg(test)]
pub(crate) fn sends_half(t: Tensor<'_>) -> bool {
    // SAFETY: a node made by [`node`], whose params lie behind ggml's custom-op header.
    external_params(unsafe { &*t.raw() })[P_HALF] != 0
}

/// [`set_half`]'s setting.
fn half() -> bool {
    #[cfg(test)]
    if let Some(on) = HALF_HERE.get() {
        return on;
    }
    HALF.load(Ordering::Relaxed)
}

#[cfg(test)]
std::thread_local! {
    /// [`set_half`] for the graphs one test builds: others run beside it and compare exact values.
    pub(crate) static HALF_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Rank `me`'s share of the sum of both ranks' `x` (F32 `[row, cols]`, each rank's part of every
/// column): the first `cut` columns on rank 0, the rest on rank 1. The bits [`all_reduce`] gives
/// those columns.
pub fn reduce_scatter<'a>(
    ctx: &'a Context,
    sum: &PairSum,
    me: usize,
    x: Tensor<'a>,
    cut: usize,
) -> Tensor<'a> {
    let [row, cols, a, b] = x.ne();
    assert!(me < 2 && x.ty() == types::F32 && (a, b) == (1, 1));
    let cut64 = cut as i64;
    assert!(0 < cut64 && cut64 < cols, "pair reduce-scatter: the cut");
    let mine = if me == 0 { cut64 } else { cols - cut64 };
    node(ctx, sum, me, x, Kind::Scatter, [row, mine, 1, 1], cut)
}

/// All `cols` columns on both ranks from each one's share `x` (F32 or I32 `[row, share]`, copied
/// exactly), split as in [`reduce_scatter`].
pub fn all_gather<'a>(
    ctx: &'a Context,
    sum: &PairSum,
    me: usize,
    x: Tensor<'a>,
    cols: i64,
    cut: usize,
) -> Tensor<'a> {
    let [row, share, a, b] = x.ne();
    assert!(me < 2 && (x.ty() == types::F32 || x.ty() == types::I32) && (a, b) == (1, 1));
    let cut64 = cut as i64;
    assert!(0 < cut64 && cut64 < cols, "pair all-gather: the cut");
    let mine = if me == 0 { cut64 } else { cols - cut64 };
    assert_eq!(share, mine, "pair all-gather: this rank's share");
    node(ctx, sum, me, x, Kind::Gather, [row, cols, 1, 1], cut)
}

/// # Safety
/// `dst` is a node made by [`node`], its sum alive.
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

/// The exchange of the node `dst`.
///
/// # Safety
/// `dst` is a node made by [`node`].
unsafe fn parts_of(dst: &ffi::ggml_tensor) -> Parts {
    let p = external_params(dst);
    let kind = match p[P_KIND] {
        1 => Kind::Scatter,
        2 => Kind::Gather,
        _ => Kind::Sum,
    };
    // The tensor of all the columns; a sum's may have any shape.
    let whole = if kind == Kind::Scatter {
        // SAFETY: the caller's: the node's source.
        unsafe { &*dst.src[0] }
    } else {
        dst
    };
    let row = whole.ne[0] as usize * 4;
    // SAFETY: a valid tensor.
    let cols = unsafe { ffi::ggml_nelements(whole) } as usize * 4 / row.max(1);
    parts(kind, p[P_ME] as usize, row, cols, p[P_CUT] as usize)
}

/// The CPU op (tests, and a CPU twin of the protocol): one thread does it all.
unsafe fn cpu_sum(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    if ith != 0 {
        return;
    }
    // SAFETY: a node of ours; its source, its data and the inboxes are host memory.
    unsafe {
        let (s, me) = node_of(dst);
        let other = 1 - me;
        s.queued[me].fetch_add(1, Ordering::AcqRel);
        let x = (*dst.src[0]).data as *const u8;
        let out = dst.data as *mut u8;
        let p = parts_of(dst);
        for [(at, bytes), (to, got)] in s.pieces(p.send.len(), p.recv.len()) {
            let v = s.next(me);
            let from = x.add(p.send.start + at);
            std::ptr::copy_nonoverlapping(from, s.slot_of(other, v) as *mut u8, bytes);
            if let Some(keep) = p.keep {
                std::ptr::copy_nonoverlapping(from, out.add(keep + at), bytes);
            }
            s.flag(other, v).store(v, Ordering::Release);
            let t0 = Instant::now();
            let mut ready = true;
            let mut spins = 0u32;
            #[cfg(test)]
            s.trace.waits[me].store(v, Ordering::Release);
            while s.flag(me, v).load(Ordering::Acquire) != v {
                if s.failed() || t0.elapsed() > TIMEOUT {
                    s.abort(format!(
                        "rank {me} waited {:?} for message {v}, in its sum {}",
                        t0.elapsed(),
                        s.queued[me].load(Ordering::Relaxed)
                    ));
                    ready = false;
                    break;
                }
                // More ranks and stages than CPUs (tests): let the one waited for run.
                spins += 1;
                if spins < 4096 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
            #[cfg(test)]
            s.trace.waits[me].store(0, Ordering::Release);
            let part = s.slot_of(me, v) as *const u8;
            let o = out.add(p.recv.start + to);
            if !ready {
                // As the kernel: a slot that was never sent is not added.
                std::ptr::write_bytes(o, 0, got);
                continue;
            }
            let Some(add) = p.add else {
                std::ptr::copy_nonoverlapping(part, o, got);
                continue;
            };
            let (own, part, o) = (
                x.add(add + to) as *const f32,
                part as *const f32,
                o as *mut f32,
            );
            for i in 0..got / 4 {
                *o.add(i) = *own.add(i) + *part.add(i);
            }
        }
    }
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const MAX_BLOCKS: usize = 80;
#[cfg(feature = "cuda")]
const THREADS: u32 = 256;
/// Bytes a block sends and adds, up to [`MAX_BLOCKS`] of them.
#[cfg(feature = "cuda")]
const BLOCK_BYTES: usize = 8 << 10;

/// `legion_pair_sum` (`src/cuda/pair_sum.cu`).
#[cfg(feature = "cuda")]
#[repr(C)]
struct Kernel {
    send: *const f32,
    keep: *mut f32,
    n_send: i64,
    own: *const f32,
    dst: *mut f32,
    n_recv: i64,
    peer_slots: *mut u8,
    slots: *const u8,
    slot_bytes: i64,
    peer_flags: *mut u8,
    flags: *mut u8,
    flag_stride: i64,
    count: *mut u64,
    sent: *mut u32,
    done: *mut u32,
    err: *mut u32,
    timeout_ns: i64,
    half: i64,
}

/// `dim3`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Dim3 {
    x: u32,
    y: u32,
    z: u32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    static legion_pair_sum_kernel: *const c_void;
    static legion_pair_sum_host_kernel: *const c_void;
    fn cudaLaunchKernel(
        func: *const c_void,
        grid: Dim3,
        block: Dim3,
        args: *mut *mut c_void,
        shared: usize,
        stream: *mut c_void,
    ) -> i32;
}

/// Launches (or, during a capture, records) the kernels of the sum at `dst`, one per piece.
///
/// # Safety
/// As for [`cuda_sum`].
#[cfg(feature = "cuda")]
unsafe fn launch(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: the caller's.
    unsafe { launch_parts(dst, stream, parts_of(dst), MAX_BLOCKS) }
}

/// [`launch`] of the exchange `p` of the node `dst`, through host memory on up to `blocks` blocks.
///
/// # Safety
/// As for [`cuda_sum`]; `p`'s ranges lie in the node's source and output.
#[cfg(feature = "cuda")]
unsafe fn launch_parts(
    dst: &ffi::ggml_tensor,
    stream: *mut c_void,
    p: Parts,
    blocks: usize,
) -> Result<(), String> {
    // SAFETY: a node of ours on the stream's device; its source and data are device memory,
    // the inboxes VRAM of this GPU and of its peer (peer access on).
    unsafe {
        let (s, me) = node_of(dst);
        let (mine, peer) = (&s.inbox[me], &s.inbox[1 - me]);
        let x = (*dst.src[0]).data as *const u8;
        let out = dst.data as *mut u8;
        if s.host && (p.send != p.recv || p.keep.is_some()) {
            return Err("pair_sum: shares of the tokens need peer access between the GPUs".into());
        }
        for [(at, bytes), (to, got)] in s.pieces(p.send.len(), p.recv.len()) {
            let mut k = Kernel {
                send: x.add(p.send.start + at).cast(),
                keep: p
                    .keep
                    .map_or(std::ptr::null_mut(), |keep| out.add(keep + at).cast()),
                n_send: (bytes / 4) as i64,
                own: p.add.map_or(std::ptr::null(), |add| x.add(add + to).cast()),
                dst: out.add(p.recv.start + to).cast(),
                n_recv: (got / 4) as i64,
                peer_slots: peer.slots as *mut u8,
                slots: mine.slots as *const u8,
                slot_bytes: s.slot as i64,
                peer_flags: (peer.hdr + FLAG_AT[0]) as *mut u8,
                flags: (mine.hdr + FLAG_AT[0]) as *mut u8,
                flag_stride: if s.host {
                    HOST_FLAG_STRIDE
                } else {
                    FLAG_AT[1] - FLAG_AT[0]
                } as i64,
                count: (mine.own + COUNT_AT) as *mut u64,
                sent: (mine.own + SENT_AT) as *mut u32,
                done: (mine.own + DONE_AT) as *mut u32,
                err: s.err as *mut u32,
                timeout_ns: TIMEOUT.as_nanos() as i64,
                half: external_params(dst)[P_HALF] as i64,
            };
            let (kernel, grid) = if s.host {
                (legion_pair_sum_host_kernel, host_blocks(bytes, blocks))
            } else {
                let grid = bytes.max(got).div_ceil(BLOCK_BYTES).clamp(1, MAX_BLOCKS) as u32;
                (legion_pair_sum_kernel, grid)
            };
            let one = |x: u32| Dim3 { x, y: 1, z: 1 };
            let mut args = [(&raw mut k).cast::<c_void>()];
            // The runtime copies the parameter block at launch.
            let e = cudaLaunchKernel(
                kernel,
                one(grid),
                one(THREADS),
                args.as_mut_ptr(),
                0,
                stream,
            );
            if e != 0 {
                return Err(format!("pair_sum: CUDA error {e}"));
            }
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_sum(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: the caller's.
    unsafe {
        // Recorded, not run: the launch of the capture meets the other thread ([`MEETING`]).
        if crate::ggml::stage_graph::capturing() {
            return launch(dst, stream);
        }
        before(dst, 1)?;
        let queued = launch(dst, stream);
        let met = after(dst, 1, queued.is_ok());
        queued?;
        met
    }
}

/// How a captured piece of a graph with sums in it launches
/// ([`crate::ggml::stage_graph::set_meeting`]): as one sum does, its first sum's meeting before
/// and its last one's after.
pub static MEETING: crate::ggml::stage_graph::Meeting = crate::ggml::stage_graph::Meeting {
    op: "pair_sum",
    before,
    after,
};

/// Before the kernels of this GPU's next `sums` sums (the first at `dst`) are queued: waits until
/// the other thread has queued everything before the first of them.
///
/// # Safety
/// `dst` is a node made by [`all_reduce`], its sum alive.
unsafe fn before(dst: &ffi::ggml_tensor, _sums: u64) -> Result<(), String> {
    // SAFETY: the caller's.
    let (s, me) = unsafe { node_of(dst) };
    if let Some(e) = s.error() {
        return Err(e);
    }
    let k = s.queued[me].load(Ordering::Relaxed) + 1;
    s.meet(&s.arrived, me, k)
}

/// After the kernels of `sums` sums were queued: waits until the other thread has queued its own
/// of them, so this thread makes no CUDA call that might wait behind a kernel of this GPU that
/// waits for work not queued yet. Not `launched`: they were not queued, so they count for
/// nothing and the ranks give up ([`PairSum::abort`]).
///
/// # Safety
/// As for [`before`].
unsafe fn after(dst: &ffi::ggml_tensor, sums: u64, launched: bool) -> Result<(), String> {
    // SAFETY: the caller's.
    let (s, me) = unsafe { node_of(dst) };
    if !launched {
        s.abort(format!("a launch failed on rank {me}"));
        return Err("pair_sum: the launch failed".into());
    }
    let k = s.queued[me].load(Ordering::Relaxed) + sums;
    // The other thread may launch these sums one by one: it need not wait for this one again.
    s.arrived[me].store(k, Ordering::Release);
    s.meet(&s.queued, me, k)
}

pub mod ahead;
#[cfg(feature = "cuda")]
pub mod bench;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod watch;
