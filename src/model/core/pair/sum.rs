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
//! at once. The counters stay in each GPU's own memory, so these sums are captured too.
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
//! A wait that times out (a GPU that never sent) sets the error word: the step fails, and every
//! later sum fails at once (the counts no longer pair up).

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::OnceLock;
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
fn host_blocks(bytes: usize) -> u32 {
    bytes.div_ceil(HOST_CHUNK).clamp(1, MAX_BLOCKS) as u32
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
            #[cfg(test)]
            fail_step: Default::default(),
            #[cfg(test)]
            fail_copy: Default::default(),
        })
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

    /// Whether a wait timed out or a rank gave up ([`Self::abort`]): every sum since has failed.
    pub fn failed(&self) -> bool {
        self.err_word().load(Ordering::Acquire) != 0
    }

    /// A rank's step failed: the ranks' counts may no longer pair up, so every sum fails from
    /// here on, and whoever waits for that rank (thread or kernel) stops waiting. Without this
    /// the failed rank's next step could meet the other's old one, each adding the other's wrong
    /// sum with no error. The server then ends ([`crate::engine::Engine::stopped`]) with the
    /// first `why`.
    pub fn abort(&self, why: impl Into<String>) {
        let _ = self.why.set(why.into());
        self.err_word().store(1, Ordering::Release);
    }

    /// The failure, if any, as an error message.
    pub fn error(&self) -> Option<String> {
        self.failed().then(|| {
            let why = self
                .why
                .get()
                .map_or("a GPU stopped sending its partial sums", |w| w);
            format!("the GPUs' all-reduce stopped, the server has to restart: {why}")
        })
    }

    /// The sums rank `rank` has queued (on the CPU: run) so far.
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

    /// The pieces of a sum of `bytes`: `(offset, bytes)`.
    fn pieces(&self, bytes: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..bytes)
            .step_by(self.slot)
            .map(move |off| (off, self.slot.min(bytes - off)))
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
const _: () = assert!(P_SUM + 2 <= EXTERNAL_PARAMS);

/// Rank `me`'s `x` (F32) plus the other rank's at the same point of its graph: the same bits on
/// both. `sum` must outlive every graph built with it.
pub fn all_reduce<'a>(ctx: &'a Context, sum: &PairSum, me: usize, x: Tensor<'a>) -> Tensor<'a> {
    assert!(me < 2 && x.ty() == types::F32, "pair_sum: rank {me}, F32");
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
        let other = 1 - me;
        s.queued[me].fetch_add(1, Ordering::AcqRel);
        let x = (*dst.src[0]).data as *const u8;
        let out = dst.data as *mut u8;
        for (off, bytes) in s.pieces(ffi::ggml_nbytes(dst)) {
            let v = s.next(me);
            std::ptr::copy_nonoverlapping(x.add(off), s.slot_of(other, v) as *mut u8, bytes);
            s.flag(other, v).store(v, Ordering::Release);
            let t0 = Instant::now();
            let mut ready = true;
            while s.flag(me, v).load(Ordering::Acquire) != v {
                if s.failed() || t0.elapsed() > TIMEOUT {
                    s.abort("a rank stopped sending its partial sums");
                    ready = false;
                    break;
                }
                std::hint::spin_loop();
            }
            if !ready {
                // As the kernel: a slot that was never sent is not added.
                std::ptr::write_bytes(out.add(off), 0, bytes);
                continue;
            }
            let own = x.add(off) as *const f32;
            let part = s.slot_of(me, v) as *const f32;
            let o = out.add(off) as *mut f32;
            for i in 0..bytes / 4 {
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
    x: *const f32,
    dst: *mut f32,
    n: i64,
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
    // SAFETY: a node of ours on the stream's device; its source and data are device memory,
    // the inboxes VRAM of this GPU and of its peer (peer access on).
    unsafe {
        let (s, me) = node_of(dst);
        let (mine, peer) = (&s.inbox[me], &s.inbox[1 - me]);
        let x = (*dst.src[0]).data as *const u8;
        let out = dst.data as *mut u8;
        for (off, bytes) in s.pieces(ffi::ggml_nbytes(dst)) {
            let mut k = Kernel {
                x: x.add(off).cast(),
                dst: out.add(off).cast(),
                n: (bytes / 4) as i64,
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
            };
            let (kernel, grid) = if s.host {
                (legion_pair_sum_host_kernel, host_blocks(bytes))
            } else {
                let grid = bytes.div_ceil(BLOCK_BYTES).clamp(1, MAX_BLOCKS) as u32;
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

#[cfg(feature = "cuda")]
pub mod bench;
#[cfg(test)]
mod tests;
