//! The routed experts' whole SwiGLU FFN of a step of 2-8 tokens in one launch (#1375):
//! `mul_mat_id(down, silu(gate(x)) * up(x), ids)` of NVFP4 expert stacks, each matmul times its
//! per-expert scale when the checkpoint has one, with the bits of ggml-cuda's chain at those
//! sizes (quantize_q8_1 of x, MMVQ of gate and up, `silu` and `mul`, quantize_q8_1 of their
//! product, MMVQ of down). `src/cuda/nvfp4_ffn.cu` runs it in one kernel: every CTA quantizes x
//! and builds the routing plan itself, the gate/up items hand each expert's SwiGLU outputs to
//! its down items through global memory (the block that finishes them quantizes them), and the
//! down items load their weights before they wait for them. So a layer's experts take one
//! launch instead of ggml's four or five, and down starts on an expert while gate and up still
//! run on others.
//!
//! On compute capability 12.x (GB10, RTX 50), `legion serve --nvfp4-ffn` /
//! `--no-nvfp4-ffn` ([`set_nvfp4_ffn`]). `legion nvfp4-once-bench` checks its bits against
//! ggml's chain and times it (the `ffn` variants).

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use super::{
    BLOCK_BYTES, MAX_PAIRS, MAX_TOKENS, MIN_TOKENS, QK, fits_shape, glu_pair_fits, gpu_ok,
    scale_fits,
};
use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

#[cfg(test)]
mod tests;

static NVFP4_FFN: ExternalOp = ExternalOp {
    name: "nvfp4_ffn",
    cpu: cpu_nvfp4_ffn,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_nvfp4_ffn),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Widest experts the op takes (the kernel's `FFN_MAX_F`: its global buffers of the SwiGLU's
/// outputs per pair).
pub const FFN_MAX_F: i64 = 1024;

/// Most bytes of x's Q8_1 blocks a CTA keeps in shared memory (`n * k / 32` blocks of 36 bytes).
pub const MAX_X_SMEM: i64 = 48 * 1024;

/// 0 by default ([`default_on`]), 1 on, 2 off.
static MODE: AtomicU8 = AtomicU8::new(0);

/// Whether graphs built from now on run the routed experts of 2-8 token steps on the op (`legion
/// serve --nvfp4-ffn`) or not (`--no-nvfp4-ffn`).
pub fn set_nvfp4_ffn(on: bool) {
    MODE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

/// Back to the default: for tests.
#[doc(hidden)]
pub fn reset_nvfp4_ffn() {
    MODE.store(0, Ordering::Relaxed);
}

/// Whether the op is on when neither switch is given.
pub const fn default_on() -> bool {
    false
}

fn switched_on() -> bool {
    match MODE.load(Ordering::Relaxed) {
        0 => default_on(),
        m => m == 1,
    }
}

/// Whether [`ffn_id`] takes the experts `(weight, scale)` gate, up and down of `x` (`[k, 1, n]`)
/// and `ids`: switched on, a GPU that takes the ops, and [`ffn_fits`].
pub fn ffn_usable(
    gate: (Tensor<'_>, Option<Tensor<'_>>),
    up: (Tensor<'_>, Option<Tensor<'_>>),
    down: (Tensor<'_>, Option<Tensor<'_>>),
    x: Tensor<'_>,
    ids: Tensor<'_>,
) -> bool {
    switched_on() && ffn_fits(gate, up, down, x, ids) && gpu_ok(down.0) && gpu_ok(gate.0)
}

/// [`ffn_usable`]'s shape checks: gate and up as the SwiGLU op of `--nvfp4-once` takes them
/// ([`super::glu_fits`]) with x shared by the slots, a step of 2-8 tokens, down an NVFP4 stack
/// `[f, rows, n_expert]` of experts at most [`FFN_MAX_F`] wide (one K step of the kernel's down
/// warps: at most 16 blocks), rows a multiple of 32 (a down item's most), its scale fitting,
/// and x's blocks within [`MAX_X_SMEM`].
pub fn ffn_fits(
    gate: (Tensor<'_>, Option<Tensor<'_>>),
    up: (Tensor<'_>, Option<Tensor<'_>>),
    down: (Tensor<'_>, Option<Tensor<'_>>),
    x: Tensor<'_>,
    ids: Tensor<'_>,
) -> bool {
    let [k, f, n_expert, _] = gate.0.ne();
    let [df, rows, dn_expert, d3] = down.0.ne();
    let [_, n_x, n, _] = x.ne();
    let dnb = down.0.nb();
    glu_pair_fits(gate, up)
        && fits_shape(gate.0, x, ids)
        && fits_shape(up.0, x, ids)
        && n_x == 1
        && (MIN_TOKENS..=MAX_TOKENS).contains(&n)
        && ids.ne()[0] * n <= MAX_PAIRS
        && n * (k / 32) * 36 <= MAX_X_SMEM
        && down.0.ty() == types::NVFP4
        && df == f
        && f % QK == 0
        && f <= FFN_MAX_F
        && dn_expert == n_expert
        && d3 == 1
        && rows > 0
        && rows % 32 == 0
        && rows <= i32::MAX as i64
        && dnb[0] == BLOCK_BYTES
        && dnb[1].is_multiple_of(BLOCK_BYTES)
        && dnb[2].is_multiple_of(BLOCK_BYTES)
        && dnb[1] / BLOCK_BYTES * rows as usize <= i32::MAX as usize
        && !down.0.is_host()
        && !down.0.is_meta()
        && scale_fits(down.0, down.1)
}

/// The experts' FFN `mul_mat_id(down, silu(gate(x)) * up(x), ids)`, each matmul times its scale
/// (F32 `[rows, n_used, n]`, one row per pair as ggml's `mul_mat_id` gives it); the caller
/// checked [`ffn_usable`].
pub fn ffn_id<'a>(
    ctx: &'a Context,
    gate: (Tensor<'a>, Option<Tensor<'a>>),
    up: (Tensor<'a>, Option<Tensor<'a>>),
    down: (Tensor<'a>, Option<Tensor<'a>>),
    x: Tensor<'a>,
    ids: Tensor<'a>,
) -> Tensor<'a> {
    let rows = down.0.ne()[1];
    let [n_used, n, _, _] = ids.ne();
    let mut args = vec![up.0, x, ids, gate.0, down.0];
    // Which scales follow, in the order up, gate, down.
    let mut mask = 0;
    for (i, s) in [up.1, gate.1, down.1].into_iter().enumerate() {
        if let Some(s) = s {
            args.push(s);
            mask |= 1 << i;
        }
    }
    ctx.external_with(&NVFP4_FFN, types::F32, [rows, n_used, n, 1], &args, &[mask])
}

/// A fused kernel (`ffn<16, 4, GR, HALF, DRPW>`, 16 warps a CTA): gate/up items of `gate_rows`
/// rows; down items on half warps (rows of at most 8 blocks) of `down_rows` rows each, or on
/// whole warps of 8 rows. Every one gives the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ffn {
    /// Rows of a gate/up item: 2 or 4.
    pub gate_rows: u32,
    /// Rows of each half warp of a down item: 8 or 16; 0: whole warps of 8 rows.
    pub down_rows: u32,
}

/// Warps a CTA of the [`Ffn`] kernels (one CTA an SM by the registers).
pub const FFN_WARPS: u32 = 16;

/// Kernels of `legion_nvfp4_ffn_kernels`.
pub const FFN_KERNELS: usize = 6;

/// The [`Ffn`] kernels, in table order.
pub fn ffns() -> Vec<Ffn> {
    [2, 4]
        .into_iter()
        .flat_map(|gate_rows| {
            [8, 16, 0].into_iter().map(move |down_rows| Ffn {
                gate_rows,
                down_rows,
            })
        })
        .collect()
}

impl Ffn {
    /// Its kernel in `legion_nvfp4_ffn_kernels`.
    pub fn kernel(self) -> usize {
        let d = match self.down_rows {
            8 => 0,
            16 => 1,
            _ => 2,
        };
        3 * usize::from(self.gate_rows == 4) + d
    }

    /// Down rows of a work item.
    pub fn item_down_rows(self) -> usize {
        match self.down_rows {
            0 => 8,
            r => 2 * r as usize,
        }
    }

    /// The kernel it launches for experts `f` wide: half warps only for rows of at most 8
    /// blocks.
    pub fn launched(self, f: usize) -> Ffn {
        if f / QK as usize <= 8 {
            self
        } else {
            Ffn {
                down_rows: 0,
                ..self
            }
        }
    }

    /// Short name for the bench: `ffn g2 d16` (`d0`: whole warps).
    pub fn name(self) -> String {
        format!("ffn g{} d{}", self.gate_rows, self.down_rows)
    }
}

/// The kernel when none is forced.
pub fn default_ffn() -> Ffn {
    Ffn {
        gate_rows: 2,
        down_rows: 8,
    }
}

/// The kernel every launch takes from now on (1 + index into [`ffns`]; 0: [`default_ffn`]).
static FORCED: AtomicUsize = AtomicUsize::new(0);

/// Launches every op from now on on kernel `Some(f)`, or the default: for the bench and tests
/// (the same bits either way).
#[doc(hidden)]
pub fn force_ffn(f: Option<Ffn>) {
    FORCED.store(
        f.map_or(0, |f| 1 + ffns().iter().position(|&x| x == f).unwrap_or(0)),
        Ordering::Relaxed,
    );
}

/// The kernel of a launch for experts `f` wide: forced or the default.
pub fn ffn_kernel(f: usize) -> Ffn {
    match FORCED.load(Ordering::Relaxed) {
        0 => default_ffn(),
        i => ffns().get(i - 1).copied().unwrap_or_else(default_ffn),
    }
    .launched(f)
}

struct Operands {
    wu: *const u8,
    wg: *const u8,
    wd: *const u8,
    w_nb: [usize; 4],
    wd_nb: [usize; 4],
    x: *const u8,
    x_nb: [usize; 4],
    ids: *const u8,
    ids_nb1: usize,
    s: [*const u8; 3],
    dst: *mut u8,
    dst_nb: [usize; 4],
    k: usize,
    f: usize,
    rows: usize,
    n_used: usize,
    n_tok: usize,
    n_expert: usize,
}

impl Operands {
    /// # Safety
    /// `dst` is a node made by [`ffn_id`].
    unsafe fn of(dst: &ffi::ggml_tensor) -> Self {
        let [mask, ..] = crate::ggml::external_params(dst);
        unsafe {
            let (wu, x, ids, wd) = (&*dst.src[0], &*dst.src[1], &*dst.src[2], &*dst.src[4]);
            let mut s = [std::ptr::null(); 3];
            let mut next = 5;
            for (i, s) in s.iter_mut().enumerate() {
                if mask & (1 << i) != 0 {
                    *s = (*dst.src[next]).data as *const u8;
                    next += 1;
                }
            }
            Self {
                wu: wu.data as *const u8,
                wg: (*dst.src[3]).data as *const u8,
                wd: wd.data as *const u8,
                w_nb: wu.nb,
                wd_nb: wd.nb,
                x: x.data as *const u8,
                x_nb: x.nb,
                ids: ids.data as *const u8,
                ids_nb1: ids.nb[1],
                s,
                dst: dst.data as *mut u8,
                dst_nb: dst.nb,
                k: wu.ne[0] as usize,
                f: wu.ne[1] as usize,
                rows: wd.ne[1] as usize,
                n_used: ids.ne[0] as usize,
                n_tok: ids.ne[1] as usize,
                n_expert: wu.ne[2] as usize,
            }
        }
    }
}

/// # Safety
/// `dst` is a node made by [`ffn_id`], all tensors in host memory.
unsafe fn cpu_nvfp4_ffn(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `ffn_id`, all tensors in host memory.
    let o = unsafe { Operands::of(dst) };
    let (row_k, row_f) = (
        crate::ggml::row_size(types::NVFP4, o.k),
        crate::ggml::row_size(types::NVFP4, o.f),
    );
    for pair in (ith..o.n_used * o.n_tok).step_by(nth) {
        let (t, j) = (pair / o.n_used, pair % o.n_used);
        // SAFETY: in-bounds reads of ids, x, the scales and the expert's rows; writes to dst's
        // row.
        unsafe {
            let e = *(o.ids.add(t * o.ids_nb1 + j * 4) as *const i32);
            let Some(e) = usize::try_from(e).ok().filter(|&e| e < o.n_expert) else {
                continue;
            };
            let out = o.dst.add(t * o.dst_nb[2] + j * o.dst_nb[1]) as *mut f32;
            let x = std::slice::from_raw_parts(o.x.add(t * o.x_nb[2]) as *const f32, o.k);
            let scale = |i: usize| (!o.s[i].is_null()).then(|| *(o.s[i] as *const f32).add(e));
            let dot =
                |w: *const u8, nb: [usize; 4], bytes: usize, n: usize, r: usize, x: &[f32]| {
                    let row = std::slice::from_raw_parts(w.add(e * nb[2] + r * nb[1]), bytes);
                    let w = crate::ggml::dequantize(types::NVFP4, row, n);
                    w.iter().zip(x).map(|(a, b)| a * b).sum::<f32>()
                };
            let act: Vec<f32> = (0..o.f)
                .map(|r| {
                    let u = dot(o.wu, o.w_nb, row_k, o.k, r, x);
                    let u = scale(0).map_or(u, |s| u * s);
                    let g = dot(o.wg, o.w_nb, row_k, o.k, r, x);
                    let g = scale(1).map_or(g, |s| g * s);
                    u * (g / (1.0 + (-g).exp()))
                })
                .collect();
            for r in 0..o.rows {
                let v = dot(o.wd, o.wd_nb, row_f, o.f, r, &act);
                *out.add(r) = scale(2).map_or(v, |s| v * s);
            }
        }
    }
}

/// `legion_nvfp4_ffn` of `src/cuda/nvfp4_ffn.cu`.
#[cfg(feature = "cuda")]
#[repr(C)]
pub(super) struct Params {
    x: *const f32,
    x_nb2: i64,
    wu: *const c_void,
    wg: *const c_void,
    wu_nb1: i64,
    wu_nb2: i64,
    s_u: *const f32,
    s_g: *const f32,
    wd: *const c_void,
    wd_nb1: i64,
    wd_nb2: i64,
    s_d: *const f32,
    ids: *const i32,
    ids_nb1: i64,
    dst: *mut f32,
    dst_nb1: i64,
    dst_nb2: i64,
    k: i32,
    f: i32,
    rows: i32,
    n_used: i32,
    n_tok: i32,
    n_expert: i32,
}

/// # Safety
/// `dst` is a node made by [`ffn_id`] (its shapes passed [`ffn_fits`]), its tensors in device
/// memory of the stream's device; `stream` is the compute stream.
#[cfg(feature = "cuda")]
unsafe fn cuda_nvfp4_ffn(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `ffn_id`.
    let o = unsafe { Operands::of(dst) };
    let bl = BLOCK_BYTES;
    let mut p = Params {
        x: o.x as *const f32,
        x_nb2: (o.x_nb[2] / 4) as i64,
        wu: o.wu as *const c_void,
        wg: o.wg as *const c_void,
        wu_nb1: (o.w_nb[1] / bl) as i64,
        wu_nb2: (o.w_nb[2] / bl) as i64,
        s_u: o.s[0] as *const f32,
        s_g: o.s[1] as *const f32,
        wd: o.wd as *const c_void,
        wd_nb1: (o.wd_nb[1] / bl) as i64,
        wd_nb2: (o.wd_nb[2] / bl) as i64,
        s_d: o.s[2] as *const f32,
        ids: o.ids as *const i32,
        ids_nb1: (o.ids_nb1 / 4) as i64,
        dst: o.dst as *mut f32,
        dst_nb1: (o.dst_nb[1] / 4) as i64,
        dst_nb2: (o.dst_nb[2] / 4) as i64,
        k: o.k as i32,
        f: o.f as i32,
        rows: o.rows as i32,
        n_used: o.n_used as i32,
        n_tok: o.n_tok as i32,
        n_expert: o.n_expert as i32,
    };
    let kernel = ffn_kernel(o.f);
    let threads = 32 * FFN_WARPS;
    let smem = o.n_tok * (o.k / 32) * 36;
    // Work items: (expert, 2 rows) of gate/up and (expert, rows) of down, at most one expert
    // per pair; at most one wave of resident CTAs (the kernel's down items wait for gate/up
    // items that the first wave's warps hold).
    let pairs = o.n_used * o.n_tok;
    let items = pairs * (o.f / kernel.gate_rows as usize + o.rows / kernel.item_down_rows());
    let grid = items
        .div_ceil(FFN_WARPS as usize)
        .min(super::launch::resident_ffn(
            kernel.kernel(),
            threads,
            smem,
            o.n_tok,
        ))
        .max(1) as u32;
    super::launch::launch_ffn(kernel.kernel(), grid, threads, smem, &mut p, stream)
}
