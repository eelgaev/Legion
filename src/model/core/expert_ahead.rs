//! `--expert-prefetch` (#1371): over one GPU's expert cache, the next layer's likely uncached
//! routed experts copied into VRAM while a layer computes, so that a decode step's misses need
//! not cross the host link inside the layer that reads them.
//!
//! The pieces are GLM's `--glm-prefetch` (#747, [`crate::model::glm5next::par::prefetch`]):
//! at MoE layer `m - 1`, [`Model::expert_ahead_launch`] adds a node that applies layer `m`'s
//! router (its F32 matrix) to layer `m - 1`'s FFN input and takes the top `n_used` per token
//! (`route_kernel` in src/cuda/glm_prefetch.cu, no bias: the softmax's order is the logits'),
//! and posts that guess to a mailbox in the device's staging ring ([`RingLayout`]). A copier
//! (`copier_kernel`, one CTA on a side stream for the whole step) takes the newest request,
//! copies up to `cap` of the guessed experts the cache does not hold from host memory into half
//! `m % 2` of the ring, and then sets the half's landed flag to the layer's tag. At layer `m`,
//! [`Model::expert_ahead_match`] gives each of the step's real pairs the slot its expert was
//! staged in, but only if the flag holds the layer's tag; else every pair reads in place as
//! without the prefetch. The expert matvec reads staged experts from VRAM
//! ([`super::expert_mv::ahead`]): the same bytes, the same code, the same bits as reading them
//! in place. The guess only decides which experts are copied, never what the step computes.
//!
//! Nothing waits for the copies. The copier is launched (and the previous step's stopped and
//! joined) by a node at the step's first prefetching layer that a stage graph never captures, so
//! no capture holds a fork it does not join. It also clears the flags, which then only hold this
//! step's tags. The guess runs on the device's side stream beside the layer's routed experts and
//! is joined after them, inside the layer ([`super::l2_prefetch::on_side`], as `--router-side`).
//! A request's half is only rewritten by the guess two layers on, forked after the layer's
//! match, so a flag the match sees set means the copies of that layer's own guess are in.
//!
//! Only one-token steps (one user's plain decode) are predicted: see [`Model::expert_ahead_plan`].

// The parameters' indices serve the CUDA ops only.
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

#[cfg(test)]
mod tests;

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::expert_mv::ahead::Ahead;
use super::{Model, ModelError};
use crate::ggml::{Context, ExternalOp, Graph, Tensor, ffi, types};
use crate::residency::ep_prefetch::{self, RingLayout};

/// Experts staged ahead per layer, 0 off (`legion serve --expert-prefetch`).
static CAP: AtomicUsize = AtomicUsize::new(0);

/// Most experts staged ahead per layer (the copier's limit).
pub const MAX_CAP: usize = 16;

/// Sets how many of the next layer's guessed uncached experts each layer copies ahead (0: off,
/// at most [`MAX_CAP`]).
pub fn set_cap(n: usize) {
    CAP.store(n.min(MAX_CAP), Ordering::Relaxed);
}

/// See [`set_cap`].
pub fn cap() -> usize {
    CAP.load(Ordering::Relaxed)
}

/// The tag a half's landed flag holds once layer `m`'s copies are in (never 0, the cleared flag).
pub fn tag(m: usize) -> u32 {
    m as u32 + 1
}

/// Where the mailbox's words are in the ring (bytes from its start): each half's landed flag
/// (past the route kernel's counter, which is at the half's `done`), the requests posted and the
/// copier's stop word (in half 0), and the two request records (in half 0's unused `x` area).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mailbox {
    pub flag: [usize; 2],
    pub seq: usize,
    pub stop: usize,
    pub rec: usize,
    /// `LEGION_DEBUG_EXPERT_AHEAD`'s eight counters.
    pub stats: usize,
}

/// A request record's `i64` words (`REC` in src/cuda/glm_prefetch.cu).
pub const REC: usize = 9;

impl Mailbox {
    pub fn of(l: &RingLayout) -> Self {
        Self {
            flag: [l.done + 64, l.half + l.done + 64],
            seq: l.done + 128,
            stop: l.done + 132,
            rec: l.x,
            stats: l.done + 160,
        }
    }
}

/// How long the copier waits for a request before it ends (the next step's start stops it
/// earlier).
const IDLE_NS: i64 = 20_000_000;

// The start node's parameters (the ring's shape: [`RingLayout::new`]'s).
const S_CAP: usize = 0;
const S_SLOT: usize = 1;
const S_K: usize = 2;
const S_EXPERTS: usize = 3;

// The guess node's parameters.
const P_HALF: usize = 0;
const P_USED: usize = 1;
const P_VRAM: usize = 2;
const P_CAP: usize = 3;
const P_SLOT: usize = 4;
const P_LAYER: usize = 5;

// The match node's parameters.
const Q_HALF: usize = 0;
const Q_CAP: usize = 1;
const Q_SLOT: usize = 2;
const Q_K: usize = 3;
const Q_EXPERTS: usize = 4;
const Q_VRAM: usize = 5;
const Q_TAG: usize = 6;

/// Stops and joins the previous step's copier, clears the mailbox and launches this step's. Not
/// in [`super::stage_ops::PURE`]: it runs between a stage graph's captures.
static START: ExternalOp = ExternalOp {
    name: "expert_ahead_start",
    cpu: cpu_nothing,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::start),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static PREDICT: ExternalOp = ExternalOp {
    name: "expert_ahead",
    cpu: cpu_nothing,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::predict),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static MATCH: ExternalOp = ExternalOp {
    name: "expert_ahead_match",
    cpu: cpu_nothing,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::matched),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// On the CPU nothing is staged (no ring): every expert reads as before.
unsafe fn cpu_nothing(_dst: &ffi::ggml_tensor, _ith: usize, _nth: usize) {}

/// Where layer `m`'s prefetch goes, decided alike by layer `m - 1` (which launches it) and
/// layer `m` (which reads it).
#[derive(Clone, Copy)]
pub(crate) struct Plan<'a> {
    ring: Tensor<'a>,
    layout: RingLayout,
    /// Layer `m`'s router (F32 `[k, n_expert]`).
    router: Tensor<'a>,
    /// A slot's offsets of the gate, up and down rows.
    off: [usize; 3],
}

impl Model {
    /// Layer `m`'s prefetch in a step of `n` tokens: `None` when `--expert-prefetch` is off,
    /// `m` or the layer before it is not a tiered MoE layer of the same CUDA device, the step is
    /// not one token, or the router is not one F32 matrix.
    fn expert_ahead_plan(&self, m: usize, n: i64) -> Option<Plan<'_>> {
        if cap() == 0 || m == 0 || m >= self.hp.n_layer {
            return None;
        }
        let r = self.experts.as_ref()?;
        let used = self.hp.n_expert_used as usize;
        // One-token steps only: with 4 users decoding (4-token steps) the staged matvecs did
        // not give the plain path's bits (#1371 round 4), so longer steps read as without this.
        if n != 1 || !ep_prefetch::predicts(n as usize, used) {
            return None;
        }
        r.layer(m - 1)?;
        if r.layer_device(m - 1) != r.layer_device(m) {
            return None;
        }
        let t = r.layer(m)?;
        let (ring, layout) = t.prefetch_ring()?;
        if t.gathers(n) || t.bounded() {
            return None;
        }
        let router = self.lw(m, "ffn_gate_inp.weight").ok()?;
        let [up, gate, down] = [t.weight(0), t.weight(1), t.weight(2)];
        let (g, u, d) = (gate.nb()[2], up.nb()[2], down.nb()[2]);
        let fits = router.ty() == types::F32
            && router.is_contiguous()
            && !router.is_host()
            && router.ne()[0] % 4 == 0
            && router.ne()[1] as usize <= 512
            && router.ne()[1] as usize == t.n_expert()
            && [g, u, d].iter().all(|b| b % 16 == 0)
            && g + u + d <= layout.slot
            && (1..=MAX_CAP).contains(&layout.cap);
        fits.then_some(Plan {
            ring,
            layout,
            router,
            off: [0, g, g + u],
        })
    }

    /// At MoE layer `il` over its FFN input `x` (`[n_embd, n]`): the guess of layer `il + 1`'s
    /// experts posted to the copier (see the module docs), and at the step's first prefetching
    /// layer the copier's start before it. The guess runs on the device's side stream
    /// ([`super::l2_prefetch::on_side`]): the caller puts a [`super::l2_prefetch::side_join`]
    /// keeping the returned node and `x` after the layer's routed experts. `None` (nothing
    /// added) when [`Self::expert_ahead_plan`] says no.
    pub(crate) fn expert_ahead_launch<'a>(
        &'a self,
        ctx: &'a Context,
        graph: &std::cell::RefCell<Graph<'a>>,
        il: usize,
        x: Tensor<'a>,
        n: i64,
    ) -> Result<Option<Tensor<'a>>, ModelError> {
        let m = il + 1;
        let Some(p) = self.expert_ahead_plan(m, n) else {
            return Ok(None);
        };
        let r = self.experts.as_ref().expect("a plan");
        let t = r.layer(m).expect("a plan");
        let shape = [
            p.layout.cap as i32,
            p.layout.slot as i32,
            p.router.ne()[0] as i32,
            p.router.ne()[1] as i32,
        ];
        if self.expert_ahead_plan(il, n).is_none() {
            let start = ctx.external_with(&START, types::I32, [1, 1, 1, 1], &[p.ring], &shape);
            graph.borrow_mut().expand(start);
        }
        let x = ctx.reshape_2d(
            if x.is_contiguous() { x } else { ctx.cont(x) },
            x.ne()[0],
            n,
        );
        let params = [
            (m % 2) as i32,
            self.hp.n_expert_used as i32,
            t.n_slots() as i32,
            p.layout.cap as i32,
            p.layout.slot as i32,
            m as i32,
        ];
        let node = ctx.external_with(
            &PREDICT,
            types::I32,
            [1, 1, 1, 1],
            &[
                x,
                p.router,
                t.table_view(ctx),
                t.weight(1),
                t.weight(0),
                t.weight(2),
                p.ring,
            ],
            &params,
        );
        graph.borrow_mut().expand(node);
        Ok(Some(node))
    }

    /// At MoE layer `il`, with the step's tiered ids `ids` (`[n_used, n]` I32): where the
    /// copier staged them for the expert matvec's ahead ops (all `-1` unless the copies of
    /// this layer's guess are in). `None` when no guess was made for this layer.
    pub(crate) fn expert_ahead_match<'a>(
        &'a self,
        ctx: &'a Context,
        graph: &std::cell::RefCell<Graph<'a>>,
        il: usize,
        ids: Tensor<'a>,
        n: i64,
    ) -> Option<Ahead<'a>> {
        let p = self.expert_ahead_plan(il, n)?;
        let t = self.experts.as_ref()?.layer(il)?;
        let half = il % 2;
        let params = [
            half as i32,
            p.layout.cap as i32,
            p.layout.slot as i32,
            p.router.ne()[0] as i32,
            p.router.ne()[1] as i32,
            t.n_slots() as i32,
            tag(il) as i32,
        ];
        let ids = if ids.is_contiguous() {
            ids
        } else {
            ctx.cont(ids)
        };
        let after = ctx.external_with(&MATCH, types::I32, [1, 1, 1, 1], &[ids, p.ring], &params);
        graph.borrow_mut().expand(after);
        let base = half * p.layout.half;
        Some(Ahead {
            ring: p.ring,
            after,
            table: base + p.layout.real,
            slots: base + p.layout.slots,
            slot: p.layout.slot,
            off: p.off,
        })
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::{c_int, c_uint};

    use super::*;
    use crate::ggml::external_params;

    /// `dim3`.
    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    unsafe extern "C" {
        static legion_glm_prefetch_route_kernel: *const c_void;
        static legion_glm_prefetch_match_kernel: *const c_void;
        static legion_glm_prefetch_copier_kernel: *const c_void;
        fn cudaLaunchKernel(
            func: *const c_void,
            grid: Dim3,
            block: Dim3,
            args: *mut *mut c_void,
            shared: usize,
            stream: *mut c_void,
        ) -> i32;
        fn cudaGetDevice(d: *mut c_int) -> c_int;
        fn cudaStreamCreateWithFlags(s: *mut *mut c_void, flags: c_uint) -> c_int;
        fn cudaEventCreateWithFlags(e: *mut *mut c_void, flags: c_uint) -> c_int;
        fn cudaEventRecord(e: *mut c_void, s: *mut c_void) -> c_int;
        fn cudaStreamWaitEvent(s: *mut c_void, e: *mut c_void, flags: c_uint) -> c_int;
        fn cudaMemsetAsync(dst: *mut c_void, value: c_int, n: usize, s: *mut c_void) -> c_int;
        fn cudaStreamSynchronize(s: *mut c_void) -> c_int;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, n: usize, kind: c_int) -> c_int;
    }

    /// `LEGION_DEBUG_EXPERT_AHEAD=1`: the match and copier kernels count into the mailbox, and
    /// every [`REPORT_EVERY`]th start logs and clears the counts (a stream sync: debug only).
    fn debug() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("LEGION_DEBUG_EXPERT_AHEAD").is_ok_and(|v| v == "1"))
    }

    const REPORT_EVERY: usize = 128;

    fn debug_stats(ring: *mut u8, mb: &Mailbox) -> *mut u32 {
        if debug() {
            // SAFETY: inside the ring's half 0 `done` area (`Mailbox::stats`).
            unsafe { ring.add(mb.stats).cast() }
        } else {
            std::ptr::null_mut()
        }
    }

    /// See [`debug`].
    ///
    /// # Safety
    /// `ring` is the device's ring of `mb`'s layout, `stream` its compute stream.
    unsafe fn report_stats(ring: *mut u8, mb: &Mailbox, stream: *mut c_void) -> Result<(), String> {
        static STARTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if !debug() || STARTS.fetch_add(1, Ordering::Relaxed) % REPORT_EVERY != REPORT_EVERY - 1 {
            return Ok(());
        }
        let mut v = [0u32; 8];
        // SAFETY: as the caller promises; 2 = cudaMemcpyDeviceToHost.
        unsafe {
            rt(cudaStreamSynchronize(stream), "sync")?;
            let at = ring.add(mb.stats);
            rt(cudaMemcpy(v.as_mut_ptr().cast(), at.cast(), 32, 2), "stats")?;
            rt(cudaMemsetAsync(at.cast(), 0, 32, stream), "stats")?;
        }
        tracing::info!(
            matches = v[0],
            landed = v[1],
            missed_pairs = v[2],
            staged = v[3],
            read_staged = v[4],
            requests = v[5],
            copied = v[6],
            "expert prefetch, last {REPORT_EVERY} steps"
        );
        Ok(())
    }

    /// `route_kernel`'s parameters (`Route` in src/cuda/glm_prefetch.cu).
    #[repr(C)]
    struct Route {
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        table: *const i32,
        logits: *mut f32,
        raw: *mut i32,
        tiered: *mut i32,
        done: *mut u32,
        k: i32,
        n_expert: i32,
        n_used: i32,
        n: i32,
        lo: i32,
        hi: i32,
        seq: *mut u32,
        rec: *mut i64,
        src: [*const u8; 3],
        nb2: [i64; 3],
        vram_below: i32,
        layer: i32,
    }

    /// `copier_kernel`'s (`Copier`).
    #[repr(C)]
    struct Copier {
        seq: *const u32,
        rec: *const i64,
        stop: *const u32,
        ring: *mut u8,
        half: i64,
        guess: i64,
        table: i64,
        slots: i64,
        slot: i64,
        flag_at: i64,
        cap: i32,
        idle_ns: i64,
        stats: *mut u32,
    }

    /// `match_kernel`'s (`Match`).
    #[repr(C)]
    struct Match {
        ids: *const i32,
        ids_nb1: i64,
        n_used: i32,
        n_tok: i32,
        guess: *mut i32,
        slot: *mut i32,
        n_guess: i32,
        vram_below: i32,
        out: *mut i32,
        flag: *const u32,
        tag: u32,
        stats: *mut u32,
    }

    /// A device's copier stream, the fork event and the copier's end event.
    #[derive(Clone, Copy)]
    struct Side {
        dev: c_int,
        stream: usize,
        fork: usize,
        ended: usize,
    }

    static SIDES: std::sync::Mutex<Vec<Side>> = std::sync::Mutex::new(Vec::new());

    fn rt(e: c_int, what: &str) -> Result<(), String> {
        match e {
            0 => Ok(()),
            e => Err(format!("expert prefetch: {what}: CUDA error {e}")),
        }
    }

    /// The current device's copier stream and events, made on first use (kept for the process's
    /// life).
    fn side() -> Result<Side, String> {
        let mut dev = 0;
        // SAFETY: an out pointer.
        rt(unsafe { cudaGetDevice(&mut dev) }, "device")?;
        let mut sides = SIDES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = sides.iter().find(|s| s.dev == dev) {
            return Ok(*s);
        }
        let event = || {
            let mut e = std::ptr::null_mut();
            // SAFETY: an out pointer; 2 = cudaEventDisableTiming.
            rt(unsafe { cudaEventCreateWithFlags(&mut e, 2) }, "event")?;
            Ok::<_, String>(e as usize)
        };
        let mut stream = std::ptr::null_mut();
        // SAFETY: an out pointer; 1 = cudaStreamNonBlocking.
        rt(
            unsafe { cudaStreamCreateWithFlags(&mut stream, 1) },
            "stream",
        )?;
        let s = Side {
            dev,
            stream: stream as usize,
            fork: event()?,
            ended: event()?,
        };
        sides.push(s);
        Ok(s)
    }

    /// Launches `kernel` with its one by-value parameter struct `arg`.
    ///
    /// # Safety
    /// `kernel` takes one parameter of type `T`, whose pointers are live device memory.
    unsafe fn launch<T>(
        kernel: *const c_void,
        (grid, block): (u32, u32),
        arg: &mut T,
        stream: *mut c_void,
        what: &str,
    ) -> Result<(), String> {
        let mut args = [(arg as *mut T).cast::<c_void>()];
        let d = |x: u32| Dim3 { x, y: 1, z: 1 };
        // SAFETY: as the caller promises; the launch copies the argument.
        rt(
            unsafe { cudaLaunchKernel(kernel, d(grid), d(block), args.as_mut_ptr(), 0, stream) },
            what,
        )
    }

    fn layout(p: &[i32], cap: usize, slot: usize, k: usize, n_expert: usize) -> RingLayout {
        RingLayout::new(
            p[cap] as usize,
            p[slot] as usize,
            p[k] as usize,
            p[n_expert] as usize,
        )
    }

    /// The start node ([`Model::expert_ahead_launch`]): the previous copier stopped and joined,
    /// the mailbox cleared, this step's copier launched. Never captured (not a pure op).
    pub(super) unsafe fn start(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        let p = external_params(dst);
        let l = layout(&p, S_CAP, S_SLOT, S_K, S_EXPERTS);
        let mb = Mailbox::of(&l);
        // SAFETY: a node of `expert_ahead_launch`: its source is the device's ring of this
        // layout; the copier reads and writes only the ring and the host stacks its requests
        // name, which outlive the process's steps.
        unsafe {
            let ring = (*dst.src[0]).data as *mut u8;
            let s = side()?;
            let (side, fork, ended) = (
                s.stream as *mut c_void,
                s.fork as *mut c_void,
                s.ended as *mut c_void,
            );
            rt(
                cudaMemsetAsync(ring.add(mb.stop).cast(), 1, 4, stream),
                "stop",
            )?;
            rt(cudaStreamWaitEvent(stream, ended, 0), "join")?;
            report_stats(ring, &mb, stream)?;
            for at in [mb.flag[0], mb.flag[1], mb.seq, mb.stop] {
                rt(cudaMemsetAsync(ring.add(at).cast(), 0, 4, stream), "clear")?;
            }
            rt(cudaEventRecord(fork, stream), "fork")?;
            rt(cudaStreamWaitEvent(side, fork, 0), "fork")?;
            let mut c = Copier {
                seq: ring.add(mb.seq).cast(),
                rec: ring.add(mb.rec).cast(),
                stop: ring.add(mb.stop).cast(),
                ring,
                half: l.half as i64,
                guess: l.guess as i64,
                table: l.copy_table as i64,
                slots: l.slots as i64,
                slot: l.slot as i64,
                flag_at: (mb.flag[0]) as i64,
                cap: l.cap as i32,
                idle_ns: IDLE_NS,
                stats: debug_stats(ring, &mb),
            };
            launch(
                legion_glm_prefetch_copier_kernel,
                (1, 1024),
                &mut c,
                side,
                "copier",
            )?;
            rt(cudaEventRecord(ended, side), "ended")
        }
    }

    /// The guess node ([`Model::expert_ahead_launch`]), on the side stream forked here.
    pub(super) unsafe fn predict(
        dst: &ffi::ggml_tensor,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let p = external_params(dst);
        // SAFETY: a node of `expert_ahead_launch` on the stream's device: its sources are
        // allocated, the ring of the layout its parameters give.
        unsafe {
            let src = |i: usize| &*dst.src[i];
            let (x, w, table) = (src(0), src(1), src(2));
            let mats = [src(3), src(4), src(5)];
            let ring = src(6).data as *mut u8;
            let (k, n, n_expert) = (x.ne[0], x.ne[1], w.ne[1]);
            // The route kernel reads x as F32 by 16 bytes: else no guess (the flag stays clear).
            let readable = x.type_ == types::F32
                && k == w.ne[0]
                && x.nb[0] == 4
                && x.nb[1] == k as usize * 4
                && (x.data as usize) % 16 == 0;
            if !readable {
                return crate::model::core::l2_prefetch::on_side(stream, |_| Ok(()));
            }
            let l = RingLayout::new(
                p[P_CAP] as usize,
                p[P_SLOT] as usize,
                k as usize,
                n_expert as usize,
            );
            let mb = Mailbox::of(&l);
            let base = ring.add(p[P_HALF] as usize * l.half);
            let mut r = Route {
                x: x.data as *const f32,
                w: w.data as *const f32,
                bias: std::ptr::null(),
                table: table.data as *const i32,
                logits: base.add(l.logits).cast(),
                raw: base.add(l.raw).cast(),
                tiered: base.add(l.guess).cast(),
                done: base.add(l.done).cast(),
                k: k as i32,
                n_expert: n_expert as i32,
                n_used: p[P_USED],
                n: n as i32,
                lo: 0,
                hi: n_expert as i32,
                seq: ring.add(mb.seq).cast(),
                rec: ring.add(mb.rec).cast(),
                src: mats.map(|m| m.data as *const u8),
                nb2: mats.map(|m| m.nb[2] as i64),
                vram_below: p[P_VRAM],
                layer: p[P_LAYER],
            };
            crate::model::core::l2_prefetch::on_side(stream, |side| {
                launch(
                    legion_glm_prefetch_route_kernel,
                    ((n_expert as u32).div_ceil(8), 256),
                    &mut r,
                    side,
                    "route",
                )
            })
        }
    }

    /// The match node ([`Model::expert_ahead_match`]).
    pub(super) unsafe fn matched(
        dst: &ffi::ggml_tensor,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let p = external_params(dst);
        let l = layout(&p, Q_CAP, Q_SLOT, Q_K, Q_EXPERTS);
        let mb = Mailbox::of(&l);
        // SAFETY: a node of `expert_ahead_match` on this device: the step's ids and the ring of
        // this layout.
        unsafe {
            let (ids, ring) = (&*dst.src[0], (*dst.src[1]).data as *mut u8);
            let h = p[Q_HALF] as usize;
            let base = ring.add(h * l.half);
            let mut m = Match {
                ids: ids.data as *const i32,
                ids_nb1: ids.nb[1] as i64,
                n_used: ids.ne[0] as i32,
                n_tok: ids.ne[1] as i32,
                guess: base.add(l.guess).cast(),
                slot: base.add(l.copy_table).cast(),
                n_guess: (ids.ne[0] * ids.ne[1]) as i32,
                vram_below: p[Q_VRAM],
                out: base.add(l.real).cast(),
                flag: ring.add(mb.flag[h]).cast(),
                tag: p[Q_TAG] as u32,
                stats: debug_stats(ring, &mb),
            };
            launch(
                legion_glm_prefetch_match_kernel,
                (1, 256),
                &mut m,
                stream,
                "match",
            )
        }
    }
}
