//! A decode step's weight read-ahead into L2 (#1427; kernel in `src/cuda/read_ahead.cu`).
//!
//! Ported from NInfer-all (Apache-2.0, github.com/iamwavecut/ninfer-all at 655036002:
//! `src/models/weight_read_ahead.{h,cpp}`, `src/ops/moe_experts/moe_expert_prefetch.cu`
//! `read_ahead_kernel`, the Qwen4 executor's `run_segment` / `read_ahead_spans`; their
//! docs/qwen4-execution.md "Weight read-ahead"). A one-user decode step on an RTX 4090 streams
//! each layer's dense weights (mixers, projections, router, shared expert) through matvecs at
//! ~600 GB/s, and between them runs ~30 small kernels a layer with DRAM mostly idle. So at a
//! layer's start a [`fork`] node launches a small grid on a lane beside the compute stream that
//! reads the weights the layer's next kernels come to, then the next layer's first ones, as far as
//! L2 holds them (the device's L2 size, [`budget`]); each matvec then finds its rows in L2. The
//! reads are discarded, so every output keeps its bits.
//!
//! Launches alternate between two lanes (side streams of their own, not the router's or the
//! DeltaNet prefetch's side stream, so nothing on the compute stream ever waits behind one), and
//! each writes its id into a turn word as it starts; an earlier one still running stops reading
//! once it sees that. A [`join`] node later in the next layer makes the compute stream wait for a
//! lane, by when it has stopped. A stage graph's capture holds forks and joins as a forked branch
//! of the same capture; where a capture ends between a fork and its join (a unit it may not hold),
//! [`settle`] joins the open lanes at the capture's end (and an eager fork before a capture
//! begins), so every capture stays joined.
//!
//! `legion serve --read-ahead` / `--no-read-ahead` ([`set_mode`]); automatic: on where it was
//! measured, one GPU visible and that GPU of compute capability 8.9, for the steps that gain
//! there ([`auto_rows`]): one token, and up to [`MAX_TOKENS`] where the GPU's memory is as fast as
//! an RTX 4090's. On an L40S (#1476, Qwen4-35B-A3B) one user writes 13% faster with it and 2-8 users
//! 6-20% slower: likely their matmuls keep the slower DRAM busy by themselves, and the read-ahead
//! competes with them. Each stage decides by its own GPU (the one holding its weights): its
//! compute capability, memory bandwidth and L2 ([`wanted_on`]), so a stage on a GPU that does not
//! qualify never reads ahead.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

#[cfg(any(test, feature = "cuda"))]
use crate::ggml::external_params;
use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

#[cfg(test)]
mod tests;

static READ_AHEAD: ExternalOp = ExternalOp {
    name: "read_ahead",
    cpu: cpu_nothing,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_read_ahead),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static READ_JOIN: ExternalOp = ExternalOp {
    name: "read_join",
    cpu: cpu_nothing,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_read_join),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Most spans one launch reads (`MAX_SPANS` in `read_ahead.cu`).
pub const MAX_SPANS: usize = 16;

/// Most tokens a step may have to read ahead: a one-user verify step of up to 8 rows, as NInfer
/// reads ahead in decode calls of up to eight tokens.
pub const MAX_TOKENS: i64 = 8;

/// A device's L2 under this many bytes reads nothing ahead (NInfer's floor: an RTX 3090's 6 MiB
/// gained nothing).
pub const MIN_L2: usize = 16 << 20;

const MODE_AUTO: u8 = 0;
const MODE_ON: u8 = 1;
const MODE_OFF: u8 = 2;
static MODE: AtomicU8 = AtomicU8::new(MODE_AUTO);

/// Forces the read-ahead on or off for graphs built from now on (`--read-ahead` /
/// `--no-read-ahead`); `None` is automatic ([`auto_rows`]).
pub fn set_mode(on: Option<bool>) {
    let m = match on {
        Some(true) => MODE_ON,
        Some(false) => MODE_OFF,
        None => MODE_AUTO,
    };
    MODE.store(m, Ordering::Relaxed);
}

/// The memory bandwidth in GB/s from which steps of several tokens read ahead by themselves:
/// halfway between the two GPUs measured, an RTX 4090 (1008, one user's MTP steps gained, #1427)
/// and an L40S (864, every step of 2-8 tokens lost, #1476).
pub const FAST_GB_S: i32 = 936;

/// The facts of a GPU the automatic mode goes by.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gpu {
    /// Compute capability, `10 * major + minor`.
    pub cc: Option<i32>,
    /// L2 bytes.
    pub l2: usize,
    /// Peak memory bandwidth in GB/s (0: unknown).
    pub gb_s: i32,
}

impl Gpu {
    /// CUDA device `dev`'s, each asked once.
    fn of(dev: usize) -> Self {
        use crate::hw::per_device;
        Self {
            cc: per_device::compute_capability(dev),
            l2: budget(dev),
            gb_s: per_device::memory_gb_s(dev),
        }
    }
}

/// The most tokens of a step that reads ahead on `gpu` unless forced: none but on compute
/// capability 8.9, where it was measured; there one, or [`MAX_TOKENS`] from [`FAST_GB_S`] on.
pub fn auto_rows(gpu: Gpu) -> i64 {
    match gpu.cc {
        Some(89) if gpu.gb_s >= FAST_GB_S => MAX_TOKENS,
        Some(89) => 1,
        _ => 0,
    }
}

/// Whether the mode and a stage's GPU say yes to a step of `n` tokens, with `gpus` CUDA devices
/// visible: automatic only with one GPU (the scope it was measured in) and up to [`auto_rows`]
/// tokens, forced on with any count and up to [`MAX_TOKENS`]; never with L2 under [`MIN_L2`].
pub fn wanted(mode_on: Option<bool>, gpu: Gpu, gpus: usize, n: i64) -> bool {
    let most = match mode_on {
        Some(true) => MAX_TOKENS,
        None if gpus == 1 => auto_rows(gpu),
        _ => 0,
    };
    gpu.l2 >= MIN_L2 && (1..=most).contains(&n)
}

/// [`wanted`] for a stage on CUDA device `dev` (`None`: its weights are on no GPU, so no), by
/// that device's facts `gpu_of(dev)` (the tests' fake boxes give their own).
pub fn wanted_on(
    mode_on: Option<bool>,
    dev: Option<usize>,
    gpus: usize,
    n: i64,
    gpu_of: impl FnOnce(usize) -> Gpu,
) -> bool {
    dev.is_some_and(|d| wanted(mode_on, gpu_of(d), gpus, n))
}

fn mode() -> Option<bool> {
    match MODE.load(Ordering::Relaxed) {
        MODE_ON => Some(true),
        MODE_OFF => Some(false),
        _ => None,
    }
}

/// Whether a step of `n` tokens of a stage on CUDA device `dev` (the device of the stage's
/// weights) reads ahead: a CUDA build with stage graphs on, `n` up to [`MAX_TOKENS`], the mode
/// ([`set_mode`]) and that GPU ([`wanted_on`]).
pub fn on(n: i64, dev: Option<usize>) -> bool {
    cfg!(feature = "cuda")
        && (1..=MAX_TOKENS).contains(&n)
        && crate::ggml::stage_graph::enabled()
        && wanted_on(mode(), dev, crate::ggml::cuda_device_count(), n, Gpu::of)
}

/// The bytes one launch on CUDA device `dev` reads at most: its L2, asked once (0 without CUDA).
pub fn budget(dev: usize) -> usize {
    #[cfg(feature = "cuda")]
    {
        lanes::l2(dev)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = dev;
        0
    }
}

/// The spans of each fork node, by the index its parameters carry (a weight list's spans are the
/// same in every step, so a graph built again finds the same index and compares equal).
static SPANS: Mutex<Vec<Vec<(usize, usize)>>> = Mutex::new(Vec::new());

/// The prefix of `spans` ((address, bytes)) that fits `budget` bytes, at most [`MAX_SPANS`],
/// leaving out spans under one 128-byte line.
pub fn fit(spans: &[(usize, usize)], budget: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut total = 0usize;
    for &(p, b) in spans.iter().filter(|s| s.1 >= 128) {
        if out.len() == MAX_SPANS || total + b > budget {
            break;
        }
        total += b;
        out.push((p, b));
    }
    out
}

/// The index of `spans` in the table, added if new.
fn intern(spans: Vec<(usize, usize)>) -> usize {
    let mut t = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = t.iter().position(|s| *s == spans) {
        return i;
    }
    t.push(spans);
    t.len() - 1
}

/// A node that, once `after` has run, reads `weights` (in order, those in the memory of CUDA
/// device `dev`, the stage's GPU, as far as its [`budget`] holds them) into L2 on lane `seq & 1`,
/// with turn id `seq % 64`. `None` when nothing would be read. Its F32 `[1]` result holds nothing: expand it into the graph right
/// after `after` is built, and put a [`join`] of it later in the same graph.
pub fn fork<'a>(
    ctx: &'a Context,
    after: Tensor<'a>,
    weights: &[Tensor<'a>],
    dev: usize,
    seq: usize,
) -> Option<Tensor<'a>> {
    let spans: Vec<(usize, usize)> = weights
        .iter()
        .filter(|w| !w.is_host() && !w.is_meta() && w.cuda_device() == Some(dev))
        // SAFETY: a valid tensor; its data pointer is read, not followed.
        .map(|w| (unsafe { (*w.raw()).data } as usize, w.nbytes()))
        .filter(|&(p, _)| p != 0)
        .collect();
    let spans = fit(&spans, budget(dev));
    if spans.is_empty() {
        return None;
    }
    let id = intern(spans);
    Some(ctx.external_with(
        &READ_AHEAD,
        types::F32,
        [1, 1, 1, 1],
        &[after],
        &[id as i32, (seq & 1) as i32, (seq % 64) as i32],
    ))
}

/// A node after which the compute stream waits for the lane of fork node `ra`, placed after
/// `after` (expanded, it pulls in `after`'s chain first). Its F32 `[1]` result holds nothing;
/// it launches nothing when the lane has nothing open (joined already, see [`settle`]).
pub fn join<'a>(ctx: &'a Context, after: Tensor<'a>, ra: Tensor<'a>) -> Tensor<'a> {
    ctx.external(&READ_JOIN, types::F32, [1, 1, 1, 1], &[after, ra])
}

/// Joins every open lane of the current device into `stream`: a stage graph calls it as a
/// capture begins (an eager fork before it) and before it ends, so no capture ends with a lane
/// forked and not joined.
#[cfg(feature = "cuda")]
pub fn settle(stream: *mut std::os::raw::c_void) {
    lanes::settle(stream);
}

unsafe fn cpu_nothing(_dst: &ffi::ggml_tensor, _ith: usize, _nth: usize) {
    // Nothing to compute: the result is never read.
}

/// A fork node's (span index, lane, turn id).
#[cfg(any(test, feature = "cuda"))]
fn params(dst: &ffi::ggml_tensor) -> (usize, usize, u32) {
    let [id, lane, turn, ..] = external_params(dst);
    (id as usize, (lane & 1) as usize, (turn as u32) & 63)
}

#[cfg(feature = "cuda")]
unsafe fn cuda_read_ahead(
    dst: &ffi::ggml_tensor,
    stream: *mut std::os::raw::c_void,
) -> Result<(), String> {
    let (id, lane, turn) = params(dst);
    let spans = {
        let t = SPANS.lock().unwrap_or_else(|e| e.into_inner());
        t.get(id).cloned().unwrap_or_default()
    };
    if spans.is_empty() {
        return Ok(());
    }
    lanes::launch(stream, lane, turn, &spans)
}

#[cfg(feature = "cuda")]
unsafe fn cuda_read_join(
    dst: &ffi::ggml_tensor,
    stream: *mut std::os::raw::c_void,
) -> Result<(), String> {
    // SAFETY: a node made by `join`: src[1] a node made by `fork`.
    let (_, lane, _) = params(unsafe { &*dst.src[1] });
    lanes::join(stream, lane)
}

/// The two lanes of each device, their events, the turn word and the kernel's launch.
#[cfg(feature = "cuda")]
mod lanes {
    use std::os::raw::{c_int, c_uint, c_void};

    unsafe extern "C" {
        fn cudaGetDevice(device: *mut c_int) -> c_int;
        fn cudaDeviceGetAttribute(v: *mut c_int, attr: c_int, device: c_int) -> c_int;
        fn cudaStreamCreateWithFlags(s: *mut *mut c_void, flags: c_uint) -> c_int;
        fn cudaEventCreateWithFlags(e: *mut *mut c_void, flags: c_uint) -> c_int;
        fn cudaEventRecord(e: *mut c_void, s: *mut c_void) -> c_int;
        fn cudaStreamWaitEvent(s: *mut c_void, e: *mut c_void, flags: c_uint) -> c_int;
        fn cudaMalloc(p: *mut *mut c_void, bytes: usize) -> c_int;
        fn cudaMemset(p: *mut c_void, v: c_int, bytes: usize) -> c_int;
        fn cudaFree(p: *mut c_void) -> c_int;
        fn cudaStreamDestroy(s: *mut c_void) -> c_int;
        fn cudaEventDestroy(e: *mut c_void) -> c_int;
        fn cudaGetLastError() -> c_int;
        static legion_read_ahead_kernels: [*const c_void; 1];
        fn cudaLaunchKernelExC(
            config: *const LaunchConfig,
            func: *const c_void,
            args: *mut *mut c_void,
        ) -> c_int;
    }

    /// `cudaDevAttrMultiProcessorCount`, `cudaDevAttrL2CacheSize`.
    const ATTR_SMS: c_int = 16;
    const ATTR_L2: c_int = 38;

    /// Threads a CTA (`__launch_bounds__` in the kernel).
    const THREADS: u32 = 128;
    /// A CTA per this many SMs: on an RTX 4090 NInfer measured 32 CTAs of its 128 SMs 12-18%
    /// faster and 64 slower.
    const GRID_SHARE: u32 = 4;

    /// CTAs a launch: `LEGION_DEBUG_READ_AHEAD_GRID=<ctas>` (an A/B probe, 1-1024, read once),
    /// else one per [`GRID_SHARE`] SMs.
    fn grid(sms: u32) -> u32 {
        static V: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        V.get_or_init(|| {
            std::env::var("LEGION_DEBUG_READ_AHEAD_GRID")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .filter(|n| (1..=1024).contains(n))
        })
        .unwrap_or(sms.div_ceil(GRID_SHARE))
    }

    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    /// `cudaLaunchConfig_t` without attributes.
    #[repr(C)]
    pub(super) struct LaunchConfig {
        grid: Dim3,
        block: Dim3,
        dynamic_smem: usize,
        stream: *mut c_void,
        attrs: *mut c_void,
        num_attrs: u32,
    }

    /// The kernel's `Spans` argument.
    #[repr(C)]
    struct Spans {
        data: [*const u8; super::MAX_SPANS],
        lines: [i64; super::MAX_SPANS],
    }

    /// A device's lanes and facts.
    #[derive(Clone, Copy)]
    pub(super) struct Facts {
        dev: c_int,
        sms: u32,
        lanes: [*mut c_void; 2],
        fork: *mut c_void,
        done: [*mut c_void; 2],
        turn: *mut c_void,
        sink: *mut c_void,
    }

    // SAFETY: CUDA streams, events and device pointers may be used from any host thread.
    unsafe impl Send for Facts {}

    struct Dev {
        f: Facts,
        open: [bool; 2],
    }

    static DEVS: std::sync::Mutex<Vec<Dev>> = std::sync::Mutex::new(Vec::new());

    fn rt(e: c_int, what: &str) -> Result<(), String> {
        match e {
            0 => Ok(()),
            e => Err(format!("read_ahead: {what}: CUDA error {e}")),
        }
    }

    fn current() -> Option<c_int> {
        let mut dev = 0;
        // SAFETY: an out pointer.
        (unsafe { cudaGetDevice(&mut dev) } == 0).then_some(dev)
    }

    /// Device `dev`'s L2 bytes, asked once per device (0 when it cannot be asked).
    pub(super) fn l2(dev: usize) -> usize {
        static L2: crate::hw::per_device::PerDevice = crate::hw::per_device::PerDevice::new();
        let v = L2.get(dev, |dev| {
            let Ok(dev) = c_int::try_from(dev) else {
                return 0;
            };
            let mut v = 0;
            // SAFETY: a plain query of device `dev` (an error for one that does not exist).
            match unsafe { cudaDeviceGetAttribute(&mut v, ATTR_L2, dev) } {
                0 => v.max(0),
                _ => {
                    // SAFETY: clears the error the failed query left.
                    unsafe { cudaGetLastError() };
                    0
                }
            }
        });
        v.max(0) as usize
    }

    /// The memory, streams and events [`make`] has made so far: dropped on a failure before
    /// they are handed over, it frees each (null ones are not made yet).
    struct Made {
        words: *mut c_void,
        lanes: [*mut c_void; 2],
        events: [*mut c_void; 3],
    }

    impl Drop for Made {
        fn drop(&mut self) {
            // SAFETY: each non-null handle was made by `make` on the current device and is not
            // in use yet (no launch saw it).
            unsafe {
                for &e in self.events.iter().filter(|e| !e.is_null()) {
                    cudaEventDestroy(e);
                }
                for &s in self.lanes.iter().filter(|s| !s.is_null()) {
                    cudaStreamDestroy(s);
                }
                if !self.words.is_null() {
                    cudaFree(self.words);
                }
            }
        }
    }

    fn make(dev: c_int) -> Result<Facts, String> {
        let mut sms = 0;
        let mut m = Made {
            words: std::ptr::null_mut(),
            lanes: [std::ptr::null_mut(); 2],
            events: [std::ptr::null_mut(); 3],
        };
        // SAFETY: out pointers; plain queries; allocations of the current device, made while
        // graphs are built (before any capture). On an error `m` frees what was made.
        unsafe {
            rt(cudaDeviceGetAttribute(&mut sms, ATTR_SMS, dev), "sms")?;
            rt(cudaMalloc(&mut m.words, 256), "turn word")?;
            rt(cudaMemset(m.words, 0, 256), "turn word")?;
            for s in &mut m.lanes {
                // 1 = cudaStreamNonBlocking.
                rt(cudaStreamCreateWithFlags(s, 1), "stream")?;
            }
            for e in &mut m.events {
                // 2 = cudaEventDisableTiming.
                rt(cudaEventCreateWithFlags(e, 2), "event")?;
            }
        }
        // Everything made: the facts own it from here on (kept for the process).
        let m = std::mem::ManuallyDrop::new(m);
        Ok(Facts {
            dev,
            sms: sms.max(1) as u32,
            lanes: m.lanes,
            fork: m.events[0],
            done: [m.events[1], m.events[2]],
            turn: m.words,
            // SAFETY: within the 256 bytes allocated.
            sink: unsafe { m.words.cast::<u8>().add(128).cast() },
        })
    }

    /// The current device's facts and lanes, made on first use.
    pub(super) fn facts() -> Option<Facts> {
        let dev = current()?;
        let mut devs = DEVS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = devs.iter().find(|d| d.f.dev == dev) {
            return Some(d.f);
        }
        match make(dev) {
            Ok(f) => {
                devs.push(Dev {
                    f,
                    open: [false; 2],
                });
                Some(f)
            }
            Err(e) => {
                // SAFETY: clears the error the failed call left.
                unsafe { cudaGetLastError() };
                tracing::warn!("{e}: no weight read-ahead");
                None
            }
        }
    }

    fn with_dev<R>(f: impl FnOnce(&mut Dev) -> R) -> Option<R> {
        let dev = current()?;
        let mut devs = DEVS.lock().unwrap_or_else(|e| e.into_inner());
        devs.iter_mut().find(|d| d.f.dev == dev).map(f)
    }

    /// Joins `lane` into `stream` if it is open.
    fn join_lane(d: &mut Dev, stream: *mut c_void, lane: usize) -> Result<(), String> {
        if !d.open[lane] {
            return Ok(());
        }
        d.open[lane] = false;
        // SAFETY: live events and streams of the current device.
        unsafe {
            rt(cudaEventRecord(d.f.done[lane], d.f.lanes[lane]), "done")?;
            rt(cudaStreamWaitEvent(stream, d.f.done[lane], 0), "join")
        }
    }

    pub(super) fn join(stream: *mut c_void, lane: usize) -> Result<(), String> {
        with_dev(|d| join_lane(d, stream, lane)).unwrap_or(Ok(()))
    }

    pub(super) fn settle(stream: *mut c_void) {
        let _ = with_dev(|d| {
            for lane in 0..2 {
                if join_lane(d, stream, lane).is_err() {
                    // SAFETY: clears the error.
                    unsafe { cudaGetLastError() };
                }
            }
        });
    }

    /// Forks `lane` off `stream` here and launches the read of `spans` on it.
    pub(super) fn launch(
        stream: *mut c_void,
        lane: usize,
        turn: u32,
        spans: &[(usize, usize)],
    ) -> Result<(), String> {
        let Some(f) = facts() else { return Ok(()) };
        let mut s = Spans {
            data: [std::ptr::null(); super::MAX_SPANS],
            lines: [0; super::MAX_SPANS],
        };
        let mut count = 0i32;
        for &(p, b) in spans.iter().take(super::MAX_SPANS) {
            // Whole 128-byte lines within the span.
            let first = p.div_ceil(128) * 128;
            let last = (p + b) / 128 * 128;
            if last <= first {
                continue;
            }
            s.data[count as usize] = first as *const u8;
            s.lines[count as usize] = ((last - first) / 128) as i64;
            count += 1;
        }
        if count == 0 {
            return Ok(());
        }
        let ls = f.lanes[lane];
        with_dev(|d| {
            // Open until joined. An earlier launch on the lane not joined yet needs no join of
            // its own: the lane runs in order, so joining this one joins both.
            d.open[lane] = true;
        });
        // SAFETY: live events and streams of the current device.
        unsafe {
            rt(cudaEventRecord(f.fork, stream), "fork")?;
            rt(cudaStreamWaitEvent(ls, f.fork, 0), "fork")?;
        }
        let mut turn_p = f.turn;
        let mut id = turn;
        let mut sink = f.sink;
        let mut argv = [
            (&mut s as *mut Spans).cast::<c_void>(),
            (&mut count as *mut i32).cast::<c_void>(),
            (&mut turn_p as *mut *mut c_void).cast::<c_void>(),
            (&mut id as *mut u32).cast::<c_void>(),
            (&mut sink as *mut *mut c_void).cast::<c_void>(),
        ];
        let config = LaunchConfig {
            grid: Dim3 {
                x: grid(f.sms),
                y: 1,
                z: 1,
            },
            block: Dim3 {
                x: THREADS,
                y: 1,
                z: 1,
            },
            dynamic_smem: 0,
            stream: ls,
            attrs: std::ptr::null_mut(),
            num_attrs: 0,
        };
        // SAFETY: the table's kernel takes (Spans, int32_t, unsigned *, uint32_t, unsigned *),
        // given by pointers to the launch's copies; the spans are device memory of this GPU.
        rt(
            unsafe {
                cudaLaunchKernelExC(&config, legion_read_ahead_kernels[0], argv.as_mut_ptr())
            },
            "launch",
        )?;
        // In a capture the lane's kernel keeps the least priority (`stage_graph::prio`).
        crate::ggml::stage_graph::prio::mark_side(ls);
        Ok(())
    }
}
