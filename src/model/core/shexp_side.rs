//! `--shexp-side` (#1456): a MoE layer's shared expert at steps of 1 to [`MAX_TOKENS`] tokens
//! as one op of two kernels on a side stream beside the routed experts, from the FP8 copies of
//! its matrices (`--dense-fp8`).
//!
//! The routed experts keep the DRAM busy for ~250 us of a one-user verify step's MoE layer on a
//! GB10, then the shared expert's gate, up, SwiGLU, down and gate logit ran after them as six
//! launches too small to fill it (~30 us for 2.4 MB on each of two ranks). Here they start with
//! the routed experts ([`super::l2_prefetch::on_side`]) and a [`super::l2_prefetch::side_join`]
//! after those brings the side stream back, so they cost about their bytes. The idea is vLLM's
//! (Apache-2.0), which runs the shared expert on a stream of its own.
//!
//! Gate, up and down keep the bits of `--fp8-small-batch-gemv`'s GEMV; the gate logit is summed
//! in another order than ggml's dot product, so output can move: opt-in. The CPU implementation
//! is the reference (plain F32 sums).
//!
//! Steps of 10 to [`WIDE_TOKENS`] tokens from FP8 copies (`--shexp-side-max`, [`set_max`]; several
//! users' verify steps): the kernels `mul_mat` gives those steps ([`crate::model::fp8::Gemm`]) and
//! ggml's SwiGLU, launched on the side stream ([`wide`]) at the node's own place, before the
//! router's matmul: beside the routed experts the SwiGLU and the down matmul waited until those had
//! left the GPU. The gate logit stays on the compute stream, on ggml's kernel. So only the launch
//! order changes: the same bits.

#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicBool, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, external_params, ffi, types};
use crate::model::fp8::{self, SmallBatch};

static ON: AtomicBool = AtomicBool::new(false);

/// Whether graphs built from now on run the shared expert this way where [`fits`] (off by
/// default; `legion serve --shexp-side`).
pub fn set_shexp_side(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub(crate) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Most tokens of a step the op of two kernels takes (`MAX_TOK` in `src/cuda/shexp.cu`).
pub(crate) const MAX_TOKENS: i64 = 16;

/// Most tokens a step from FP8 copies: past them the down matmul rounds its input to BF16.
const MAX_TOKENS_FP8: i64 = 9;

/// Most tokens of a step [`wide`] takes: past them the GEMMs read BF16 rows they would share.
pub(crate) const WIDE_TOKENS: i64 = 32;

/// Most tokens of a step from FP8 copies that runs beside the routed experts ([`set_max`]).
static MAX: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(MAX_TOKENS_FP8);

/// Steps of up to `n` tokens, at most [`WIDE_TOKENS`], from FP8 copies run the shared expert this
/// way in graphs built from now on (`legion serve --shexp-side-max`; [`MAX_TOKENS_FP8`] by default).
pub fn set_max(n: i64) {
    MAX.store(n.min(WIDE_TOKENS), Ordering::Relaxed);
}

pub(crate) fn max() -> i64 {
    MAX.load(Ordering::Relaxed)
}

/// The op's name.
pub(crate) const NAME: &str = "shexp_side";

static SHEXP_SIDE: ExternalOp = ExternalOp {
    name: NAME,
    cpu: cpu_shexp,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::fork),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// The name of [`start`]'s op.
pub(crate) const START: &str = "shexp_start";

static SHEXP_START: ExternalOp = ExternalOp {
    name: START,
    cpu: cpu_start,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::start),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// An FP8 copy: E4M3 codes (I8 `[k, m]`) and F32 row scales (`[m]`); or a BF16 matrix (#1375), given
/// twice ([`plain`]).
pub(crate) type Copy<'a> = (Tensor<'a>, Tensor<'a>);

/// A BF16 matrix as the op takes it.
pub(crate) fn plain(w: Tensor<'_>) -> Copy<'_> {
    (w, w)
}

/// Whether [`shexp`] takes the shared expert's copies, its gate row `gi` and the block input `h`
/// (F32 `[k, n]`): shapes and types, everything in one memory.
pub(crate) fn fits(
    gate: Copy<'_>,
    up: Copy<'_>,
    down: Copy<'_>,
    gi: Tensor<'_>,
    h: Tensor<'_>,
) -> bool {
    let [k, n, _, _] = h.ne();
    let most = match gate.0.ty() {
        types::BF16 => MAX_TOKENS,
        _ => MAX_TOKENS_FP8,
    };
    (1..=most).contains(&n)
        && shapes_fit(gate, up, down, h)
        && gi.ty() == types::F32
        && gi.ne() == [k, 1, 1, 1]
        && gi.is_contiguous()
}

/// What [`fits`] and [`fits_wide`] ask of the copies and `h`.
fn shapes_fit(gate: Copy<'_>, up: Copy<'_>, down: Copy<'_>, h: Tensor<'_>) -> bool {
    let [k, _, n2, n3] = h.ne();
    let ff = gate.0.ne()[1];
    let copy = |(w, s): Copy<'_>, k: i64| {
        let ty = gate.0.ty();
        w.ty() == ty
            && w.is_contiguous()
            && !w.is_meta()
            && w.is_host() == h.is_host()
            && w.ne()[0] == k
            && w.ne()[2..] == [1, 1]
            && if ty == types::BF16 {
                s.raw() == w.raw()
            } else {
                ty == types::I8
                    && s.ty() == types::F32
                    && s.is_contiguous()
                    && s.elements() as i64 == w.ne()[1]
            }
    };
    k % 32 == 0
        && ff % 32 == 0
        && [n2, n3] == [1, 1]
        && h.ty() == types::F32
        && h.is_contiguous()
        && copy(gate, k)
        && copy(up, k)
        && up.0.ne()[1] == ff
        && copy(down, ff)
        && down.0.ne()[1] % 4 == 0
}

/// Whether [`wide`] takes the shared expert's copies and the block input `h` (F32 `[k, n]`) with the
/// matmuls' kernels `small` picks: [`fits`]'s shapes at 10 to [`WIDE_TOKENS`] tokens, and a down matmul
/// that reads the activations as they are (not the sliced-K GEMM, which takes BF16 rows).
pub(crate) fn fits_wide(
    gate: Copy<'_>,
    up: Copy<'_>,
    down: Copy<'_>,
    h: Tensor<'_>,
    small: SmallBatch,
) -> bool {
    let n = h.ne()[1];
    (MAX_TOKENS_FP8 + 1..=WIDE_TOKENS).contains(&n)
        && gate.0.ty() == types::I8
        && small.sliced_k_tile.is_none()
        && !fp8::sliced_k_takes(small, n, down.0.ne()[0])
        && shapes_fit(gate, up, down, h)
}

/// The shared expert of `h` ([`fits_wide`]): `(node, output [m, n], the rows the node reads)`. As
/// [`shexp`]'s node, but the join keeps `node` and the rows (`h`, or its BF16 copy). The node holds the
/// output, the activations, and gate's and up's outputs.
pub(crate) fn wide<'a>(
    ctx: &'a Context,
    gate: Copy<'a>,
    up: Copy<'a>,
    down: Copy<'a>,
    h: Tensor<'a>,
    small: SmallBatch,
) -> (Tensor<'a>, Tensor<'a>, Tensor<'a>) {
    let [k, n, _, _] = h.ne();
    let (ff, m) = (gate.0.ne()[1], down.0.ne()[1]);
    let sliced = !gate.0.is_host_view() && fp8::sliced_k_takes(small, n, k) && fp8::bf16_mma();
    // As `mul_mat` rounds them: once for every matmul of `h`.
    let x = if sliced {
        ctx.cast_shared(h, types::BF16)
    } else {
        h
    };
    let node = ctx.external_with(
        &SHEXP_SIDE,
        types::F32,
        [(m + 3 * ff) * n, 1, 1, 1],
        &[gate.0, gate.1, up.0, up.1, down.0, down.1, x],
        &[WIDE, sliced as i32],
    );
    (node, ctx.view_2d(node, [m, n], m as usize * 4, 0), x)
}

/// [`wide`]'s nodes' first parameter ([`shexp`]'s have none: 0).
const WIDE: i32 = 1;

/// Whether `node`, one of this op's, is [`wide`]'s.
fn is_wide(node: &ffi::ggml_tensor) -> bool {
    external_params(node)[0] == WIDE
}

/// The shared expert of `h` ([`fits`]): `(node, output [m, n], gate logits [1, n])`. The node holds
/// the output, the activations and last the logits: the kernels read the activations 16 bytes at a
/// time, so nothing of an odd length may come before them. On CUDA it
/// runs on the side stream from its place in the graph on: put `node` into the graph, then the
/// work that may run beside it, then [`start`], then a [`super::l2_prefetch::side_join`] that
/// keeps `node` and `h`, and only then read the views. The matrices and `gi` must not lie in the
/// graph's own buffer, which may give their memory away before [`start`]: a model's never do.
pub(crate) fn shexp<'a>(
    ctx: &'a Context,
    gate: Copy<'a>,
    up: Copy<'a>,
    down: Copy<'a>,
    gi: Tensor<'a>,
    h: Tensor<'a>,
) -> (Tensor<'a>, Tensor<'a>, Tensor<'a>) {
    let n = h.ne()[1];
    let (ff, m) = (gate.0.ne()[1], down.0.ne()[1]);
    let node = ctx.external(
        &SHEXP_SIDE,
        types::F32,
        [(m + 1 + ff) * n, 1, 1, 1],
        &[gate.0, gate.1, up.0, up.1, down.0, down.1, gi, h],
    );
    let out = ctx.view_2d(node, [m, n], m as usize * 4, 0);
    let g = ctx.view_2d(node, [1, n], 4, ((m + ff) * n) as usize * 4);
    (node, out, g)
}

/// Launches `node` ([`shexp`]'s) after `after` was, to start where `node` stands in the graph
/// ([`super::l2_prefetch::on_forked`]): the routed experts then go on without a change of stream.
/// [`wide`]'s node was launched at its own place: just `after` then.
pub(crate) fn start<'a>(ctx: &'a Context, node: Tensor<'a>, after: Tensor<'a>) -> Tensor<'a> {
    // SAFETY: a node of the live context.
    if is_wide(unsafe { &*node.raw() }) {
        return after;
    }
    ctx.external(&SHEXP_START, types::F32, [1, 1, 1, 1], &[node, after])
}

unsafe fn cpu_start(_dst: &ffi::ggml_tensor, _ith: usize, _nth: usize) {
    // The node itself computed it.
}

/// The sources of a node of [`shexp`].
///
/// # Safety
/// `dst` is such a node; the tensors live as long as it.
#[cfg(feature = "cuda")]
unsafe fn sources(dst: &ffi::ggml_tensor) -> [&ffi::ggml_tensor; 8] {
    // SAFETY: the caller's.
    std::array::from_fn(|i| unsafe { &*dst.src[i] })
}

unsafe fn cpu_shexp(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    if ith != 0 {
        return;
    }
    // SAFETY: a node made by `shexp` or `wide`, host tensors of the shapes their checks passed.
    unsafe {
        let is_wide = is_wide(dst);
        let [gw, gs, uw, us, dw, ds] = std::array::from_fn(|i| &*dst.src[i]);
        // `wide` has no gate row, and on the host its rows are F32.
        let (gi, h) = if is_wide {
            (None, &*dst.src[6])
        } else {
            (Some(&*dst.src[6]), &*dst.src[7])
        };
        let (k, n) = (h.ne[0] as usize, h.ne[1] as usize);
        let (ff, m) = (gw.ne[1] as usize, dw.ne[1] as usize);
        let floats = |t: &ffi::ggml_tensor, len: usize| {
            std::slice::from_raw_parts(t.data as *const f32, len)
        };
        let row = |w: &ffi::ggml_tensor, s: &ffi::ggml_tensor, r: usize, k: usize, x: &[f32]| {
            if w.type_ == types::BF16 {
                let row = std::slice::from_raw_parts((w.data as *const u16).add(r * k), k);
                return (row.iter().zip(x))
                    .map(|(&b, x)| f32::from_bits((b as u32) << 16) * x)
                    .sum();
            }
            let codes = std::slice::from_raw_parts((w.data as *const u8).add(r * k), k);
            let dot: f32 = (codes.iter().zip(x))
                .map(|(&c, x)| crate::model::fp8::e4m3_to_f32(c) * x)
                .sum();
            dot * *(s.data as *const f32).add(r)
        };
        let len = if is_wide { m + 3 * ff } else { m + 1 + ff } * n;
        let out = std::slice::from_raw_parts_mut(dst.data as *mut f32, len);
        let (sh, rest) = out.split_at_mut(m * n);
        let (act, logit) = rest.split_at_mut(ff * n);
        for t in 0..n {
            let x = &floats(h, k * n)[t * k..][..k];
            if let Some(gi) = gi {
                logit[t] = floats(gi, k).iter().zip(x).map(|(a, b)| a * b).sum();
            }
            let act = &mut act[t * ff..][..ff];
            for (r, a) in act.iter_mut().enumerate() {
                let g = row(gw, gs, r, k, x);
                *a = g / (1.0 + (-g).exp()) * row(uw, us, r, k, x);
            }
            for (r, o) in sh[t * m..][..m].iter_mut().enumerate() {
                *o = row(dw, ds, r, ff, act);
            }
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::c_void;

    use super::{ffi, sources, types};

    /// `legion_shexp_act` of `src/cuda/shexp.cu`.
    #[repr(C)]
    struct Act {
        gate: *const u8,
        gate_s: *const f32,
        up: *const u8,
        up_s: *const f32,
        gi: *const f32,
        x: *const f32,
        act: *mut f32,
        logit: *mut f32,
        k: i32,
        ff: i32,
        n: i32,
    }

    /// `legion_shexp_down16` of `src/cuda/shexp.cu`.
    #[repr(C)]
    struct Down16 {
        w: *const u16,
        act: *const f32,
        out: *mut f32,
        ff: i32,
        m: i32,
        n: i32,
    }

    unsafe extern "C" {
        fn legion_shexp_act_launch(p: *const Act, stream: *mut c_void) -> i32;
        fn legion_shexp_down16_launch(p: *const Down16, stream: *mut c_void) -> i32;
        fn legion_shexp_swiglu_launch(
            gate: *const f32,
            up: *const f32,
            dst: *mut f32,
            count: i64,
            stream: *mut c_void,
        ) -> i32;
    }

    /// The down matmul from an FP8 copy or the BF16 matrix.
    enum Down {
        Fp8(crate::model::fp8::Gemv),
        Bf16(Down16),
    }

    /// [`super::wide`]'s node: gate and up, the SwiGLU, down.
    ///
    /// # Safety
    /// A node made by `wide`, device tensors of the stream's device; the join keeps them allocated
    /// until the side stream is done.
    unsafe fn launch_wide(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        use crate::model::fp8::{Gemm, Gemv};
        // SAFETY: the caller's; the node's size is `wide`'s.
        let (gate, up, down, act, count) = unsafe {
            let [gw, gs, uw, us, dw, ds, x] = std::array::from_fn(|i| &*dst.src[i]);
            let (n, m, ff) = (x.ne[1], dw.ne[1], gw.ne[1]);
            let out = dst.data as *mut f32;
            let at = |values: i64| out.add((values * n) as usize);
            let (act, g, u) = (at(m), at(m + ff), at(m + 2 * ff));
            let mm =
                |w: &ffi::ggml_tensor, s: &ffi::ggml_tensor, x: *const f32, dst: *mut f32| Gemv {
                    w: w.data as *const u8,
                    scale: s.data as *const f32,
                    x,
                    dst,
                    k: w.ne[0],
                    m: w.ne[1],
                    n,
                };
            let sliced = super::external_params(dst)[1] != 0;
            let rows = x.data as *const f32;
            (
                Gemm {
                    mm: mm(gw, gs, rows, g),
                    sliced,
                },
                Gemm {
                    mm: mm(uw, us, rows, u),
                    sliced,
                },
                Gemm {
                    mm: mm(dw, ds, act, out),
                    sliced: false,
                },
                act,
                ff * n,
            )
        };
        super::super::l2_prefetch::on_side(stream, |s| {
            // SAFETY: as above, on a stream of the same device.
            unsafe {
                gate.launch(s)?;
                up.launch(s)?;
                match legion_shexp_swiglu_launch(gate.mm.dst, up.mm.dst, act, count, s) {
                    0 => {}
                    e => return Err(format!("shexp_side: CUDA error {e}")),
                }
                down.launch(s)
            }
        })
    }

    pub(super) unsafe fn fork(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        if super::is_wide(dst) {
            // SAFETY: a node made by `wide`.
            return unsafe { launch_wide(dst, stream) };
        }
        super::super::l2_prefetch::fork_here(stream)
    }

    pub(super) unsafe fn start(dst: &ffi::ggml_tensor, _: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `start`: src[0] a node made by `shexp`.
        let dst = unsafe { &*dst.src[0] };
        // SAFETY: a node made by `shexp`, device tensors of the stream's device; the join keeps
        // them allocated until the side stream is done.
        let (act, down) = unsafe {
            let [gw, gs, uw, us, dw, ds, gi, h] = sources(dst);
            let (n, m, ff) = (h.ne[1], dw.ne[1], gw.ne[1]);
            let out = dst.data as *mut f32;
            let act = out.add((m * n) as usize);
            // A BF16 matrix is given in place of its scales too.
            let bf16 = dw.type_ == types::BF16;
            let scales = |s: &ffi::ggml_tensor| {
                if bf16 {
                    std::ptr::null()
                } else {
                    s.data as *const f32
                }
            };
            (
                Act {
                    gate: gw.data as *const u8,
                    gate_s: scales(gs),
                    up: uw.data as *const u8,
                    up_s: scales(us),
                    gi: gi.data as *const f32,
                    x: h.data as *const f32,
                    act,
                    logit: out.add(((m + ff) * n) as usize),
                    k: h.ne[0] as i32,
                    ff: ff as i32,
                    n: n as i32,
                },
                if bf16 {
                    Down::Bf16(Down16 {
                        w: dw.data as *const u16,
                        act,
                        out,
                        ff: ff as i32,
                        m: m as i32,
                        n: n as i32,
                    })
                } else {
                    Down::Fp8(crate::model::fp8::Gemv {
                        w: dw.data as *const u8,
                        scale: ds.data as *const f32,
                        x: act,
                        dst: out,
                        k: ff,
                        m,
                        n,
                    })
                },
            )
        };
        super::super::l2_prefetch::on_forked(|s| {
            // SAFETY: as above, on a stream of the same device.
            match unsafe { legion_shexp_act_launch(&act, s) } {
                0 => {}
                e => return Err(format!("shexp_side: CUDA error {e}")),
            }
            // SAFETY: as above.
            match &down {
                Down::Fp8(d) => unsafe { d.launch(s) },
                Down::Bf16(d) => match unsafe { legion_shexp_down16_launch(d, s) } {
                    0 => Ok(()),
                    e => Err(format!("shexp_side: CUDA error {e}")),
                },
            }
        })
    }
}
