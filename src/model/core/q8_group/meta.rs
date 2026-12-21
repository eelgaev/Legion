//! Q4_0 matvecs of one input as one launch on a meta device (#1359, `legion serve
//! --meta-group-mv`): a decode or verify step's attention Q, K and V (and the FFN's gate and up)
//! under `--tp` on one machine.
//!
//! At 9-16 columns (MTP verify steps of 3-4 users) ggml-cuda runs those matmuls as MMQ instead
//! (`quantize_mmq_q8_1` + `mul_mat_q`, stream-k): [`run`] then quantizes the input once as
//! MMQ does and runs MMQ's per-output chains for every weight in one launch (`mv_q40_mmq`),
//! again with each output's bits.
//!
//! On a meta device every matmul runs on each GPU as ggml-cuda's own `mul_mat`, which for a
//! Q4_0 weight and 1-8 columns on a V100 is a `quantize_q8_1` + `mul_mat_vec_q` pair per
//! weight: Gemma 4 31B over two V100s quantizes each layer's normed input three times (Q, K, V
//! of 4,096 + 2,048 + 2,048 rows a GPU) and launches three small matvecs whose last waves leave
//! the GPU half idle. Here [`run_len`] finds, in a GPU's piece of the graph, consecutive
//! `mul_mat` nodes of Q4_0 weights over the same F32 input of 1-8 columns, and [`run`] computes
//! them as [`super`]'s two kernels: the input quantized once (ggml's `quantize_q8_1`), then
//! ggml's `mul_mat_vec_q<Q4_0, n>` for every weight in one launch, its warps, rows per CTA, K
//! loop, `vec_dot_q4_0_q8_1` and sums (`mv_q40` in `src/cuda/q8_group.cu`): every output has the
//! bits of the node's own matmul. The nodes stay in the graph as they were (ggml-backend-meta
//! cannot split a custom op's weights); [`crate::ggml::meta_ext`] runs ggml-cuda around them.
//!
//! The graph puts a layer's Q, K and V side by side where this is on (Gemma 4,
//! `crate::model::gemma4`); the FFN's gate and up are side by side already. One column where the
//! node after the run could be fused with it by ggml-cuda (the gate / up / GeGLU matvec it runs
//! at one column, a bias add) stays on ggml, as do weights ggml would run on its small-K
//! variant. Compute capability 7.x only (the V100 table, where it was measured).

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ggml::{ffi, types};

#[cfg(test)]
mod tests;

static ON: AtomicBool = AtomicBool::new(false);

/// Bytes of a Q4_0 block: an F16 scale, 16 bytes of nibbles.
pub(super) const Q4_0_BYTES: usize = 18;

/// Values per Q4_0 / Q8_1 block.
const QK: i64 = 32;

/// ggml's mmvq Q4_0 blocks per warp and K step (`vdr * warp_size / qi` = 2 * 32 / 4): with
/// fewer blocks per row than its CTA's warps take in one step, ggml runs one column on its
/// small-K variant, which the kernel does not have.
pub(super) const Q4_0_BLOCKS_PER_WARP_STEP: i64 = 16;

/// Most values a run's input may hold over its columns: a Q8_1 slot's blocks (8 columns of
/// 16,384 values, `META_SLOT_BLOCKS` in the kernels).
pub const MAX_VALUES: i64 = 8 * 16_384;

/// Most columns a run takes: ggml's matvec of 1 to [`super::MAX_TOKENS`], its MMQ above that
/// (one 16-column tile, `mv_q40_mmq` in `src/cuda/q8_group.cu`).
pub const MAX_COLUMNS: i64 = 16;

/// ggml's MMQ tile height for Q4_0 on a V100 (`I` of mmq-config-ampere.cuh, which compute
/// capability 7.0 takes).
pub const MMQ_TILE_ROWS: i64 = 128;

/// Values of an MMQ K iteration (`MMQ_ITER_K`: 8 Q4_0 blocks).
pub const MMQ_ITER_K: i64 = 256;

/// Whether `mv_q40_mmq` computes a weight of `k` values a row, `rows` rows, `row_bytes` bytes
/// between rows, over an input of `x_col_bytes` between columns, as ggml's MMQ does: whole
/// tiles (ggml's launch without its out-of-bounds variant), whole K iterations, rows of whole
/// 16-byte words (8 blocks of 18 bytes, `w_ld` a multiple of 8) and 16-byte input columns
/// (ggml's quantization reads 4 floats at once).
pub fn mmq_fits(k: i64, rows: i64, row_bytes: usize, x_col_bytes: usize) -> bool {
    k % MMQ_ITER_K == 0
        && rows % MMQ_TILE_ROWS == 0
        && row_bytes.is_multiple_of(8 * Q4_0_BYTES)
        && x_col_bytes.is_multiple_of(16)
}

/// Sets whether meta backends run such runs as one launch (graphs built from now on put the
/// projections side by side; meta backends made from now on run external work).
pub fn set_meta_group_mv(on: bool) {
    ON.store(on, Ordering::Relaxed);
    if on {
        crate::ggml::meta_ext::set_enabled(true);
    }
}

/// Whether [`set_meta_group_mv`] is on.
pub fn enabled() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Whether a model of architecture `arch` takes [`set_meta_group_mv`] where neither
/// `--meta-group-mv` nor `--no-meta-group-mv` is given: Gemma 4 (#1359).
pub fn default_on(arch: &str) -> bool {
    arch == "gemma4"
}

/// Applies [`default_on`] for `arch` where the switch is not given (`given` `None`), before
/// the meta backends are made.
pub fn apply_default(arch: &str, given: Option<bool>) {
    if given.is_none() && default_on(arch) {
        set_meta_group_mv(true);
    }
}

/// What [`fits`] reads of a `mul_mat` node: its weight's type, shape and strides and whether it
/// is a weight (not in a compute buffer), its input's type, shape, strides and address, its
/// output's type, shape and strides, and whether its op parameters are [`plain_params`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MvNode {
    pub w: (ffi::ggml_type, [i64; 4], [usize; 4]),
    pub w_is_weight: bool,
    pub x: (ffi::ggml_type, [i64; 4], [usize; 4], usize),
    pub dst: (ffi::ggml_type, [i64; 4], [usize; 4]),
    pub plain: bool,
}

/// Whether a `mul_mat` node's op parameters leave ggml-cuda's Q4_0 matvec as is: no
/// accumulator precision (0) or hint (1), and an input precision (3) of none or
/// `GGML_PREC_Q8`, the mark Legion puts on every matmul (ggml-cuda reads it for FP4 weights
/// only; Q4_0 always takes Q8_1 activations).
pub fn plain_params(p: &[i32]) -> bool {
    p.iter()
        .enumerate()
        .all(|(i, &v)| v == 0 || (i == 3 && v == ffi::ggml_prec_GGML_PREC_Q8 as i32))
}

/// Whether one launch computes the node as ggml-cuda's `quantize_q8_1` + `mul_mat_vec_q` pair
/// does: a Q4_0 weight matrix (`[k, rows]`, whole blocks between rows, `rows` a multiple of
/// ggml's rows per CTA), an F32 input of 1-8 columns (values contiguous, `[k, n]`), a
/// contiguous F32 output `[rows, n]`, `k` a multiple of 32, one column only where ggml would
/// not take its small-K variant, and the input's blocks within a slot ([`MAX_VALUES`]). Or, at
/// 9 to [`MAX_COLUMNS`] columns, as its MMQ does, where [`mmq_fits`].
pub fn fits(m: &MvNode) -> bool {
    let (wt, [k, rows, w2, w3], wnb) = m.w;
    let (xt, [xk, n, x2, x3], xnb, _) = m.x;
    let (dt, dne, dnb) = m.dst;
    wt == types::Q4_0
        && m.w_is_weight
        && m.plain
        && w2 == 1
        && w3 == 1
        && k > 0
        && k % QK == 0
        && k <= i32::MAX as i64
        && rows > 0
        && rows <= i32::MAX as i64
        && wnb[0] == Q4_0_BYTES
        && wnb[1].is_multiple_of(Q4_0_BYTES)
        && wnb[1] >= k as usize / QK as usize * Q4_0_BYTES
        && xt == types::F32
        && xk == k
        && (1..=MAX_COLUMNS).contains(&n)
        && (n <= super::MAX_TOKENS || mmq_fits(k, rows, wnb[1], xnb[1]))
        && x2 == 1
        && x3 == 1
        && xnb[0] == 4
        && xnb[1].is_multiple_of(4)
        && k * n <= MAX_VALUES
        && rows % super::ggml_rows_per_block(n) == 0
        && (n > 1 || k / QK >= super::ggml_warps(1) * Q4_0_BLOCKS_PER_WARP_STEP)
        && dt == types::F32
        && dne == [rows, n, 1, 1]
        && dnb[0] == 4
        && dnb[1] == 4 * rows as usize
}

/// Whether `a` and `b` read the same input (type, shape, strides and address).
pub fn same_input(a: &MvNode, b: &MvNode) -> bool {
    a.x == b.x
}

/// How many nodes from the first of `nodes` (consecutive graph nodes, `None` for a node that is
/// not a `mul_mat`) one launch computes: [`super::MIN_WEIGHTS`] to [`super::MAX_WEIGHTS`] that
/// each [`fits`] and all read the first one's input; 0 for none. `next_fuses`: the node after
/// the run, at one column, is one ggml-cuda would fuse with the matmuls before it (its
/// gate / up / GLU matvec, a bias add): then 0, so ggml keeps its fused kernel.
pub fn run_len(nodes: &[Option<MvNode>], next_fuses: impl Fn(usize) -> bool) -> usize {
    let Some(Some(first)) = nodes.first() else {
        return 0;
    };
    if !fits(first) {
        return 0;
    }
    let len = nodes
        .iter()
        .take(super::MAX_WEIGHTS)
        .take_while(|m| m.as_ref().is_some_and(|m| fits(m) && same_input(first, m)))
        .count();
    if len < super::MIN_WEIGHTS || (first.x.1[1] == 1 && next_fuses(len)) {
        return 0;
    }
    len
}

/// Columns from which [`run`] reads its input in the lane order (`quantize_lane` and
/// `mv_q40_lane` in `src/cuda/q8_group.cu`): the same products and sums, so the same bits, but
/// the input's loads no longer bound a V100's L1 (one V100 alone, 5376 x 21504 at 4 columns
/// 614 -> 756 GB/s; at 2 about the same, at one column the plain kernel is faster). One weight
/// alone (the attention output, the FFN's down) stays on ggml: its own launch would split the
/// graph segment it sits in, and that costs more than it gains.
pub const LANE_COLUMNS: i64 = 2;

/// Whether ggml-cuda may fuse `next` with the `mul_mat` nodes `run` before it at one column:
/// a GLU, a bias add or a scale (`MUL`) that reads one of them.
///
/// # Safety
/// `next` and `run`'s entries are live tensors.
#[cfg(feature = "cuda")]
unsafe fn fuses(next: *const ffi::ggml_tensor, run: &[*mut ffi::ggml_tensor]) -> bool {
    // SAFETY: the caller's.
    unsafe {
        matches!(
            (*next).op,
            ffi::ggml_op_GGML_OP_GLU
                | ffi::ggml_op_GGML_OP_ADD
                | ffi::ggml_op_GGML_OP_ADD_ID
                | ffi::ggml_op_GGML_OP_MUL
        ) && (*next)
            .src
            .iter()
            .any(|&s| !s.is_null() && run.contains(&s))
    }
}

/// [`MvNode`] of `t` if it is a `mul_mat` node to compute (else `None`).
///
/// # Safety
/// `t` is a live tensor of an allocated graph.
#[cfg(feature = "cuda")]
unsafe fn mv_node(t: *const ffi::ggml_tensor) -> Option<MvNode> {
    // SAFETY: the caller's; the sources of a mul_mat node are live tensors.
    unsafe {
        let t = &*t;
        if t.op != ffi::ggml_op_GGML_OP_MUL_MAT
            || t.flags & ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_COMPUTE as i32 == 0
            || t.src[0].is_null()
            || t.src[1].is_null()
            || t.data.is_null()
        {
            return None;
        }
        let (w, x) = (&*t.src[0], &*t.src[1]);
        if w.data.is_null() || x.data.is_null() || w.buffer.is_null() {
            return None;
        }
        let w_is_weight = ffi::ggml_backend_buffer_get_usage(w.buffer)
            != ffi::ggml_backend_buffer_usage_GGML_BACKEND_BUFFER_USAGE_COMPUTE;
        Some(MvNode {
            w: (w.type_, w.ne, w.nb),
            w_is_weight,
            x: (x.type_, x.ne, x.nb, x.data as usize),
            dst: (t.type_, t.ne, t.nb),
            plain: plain_params(&t.op_params),
        })
    }
}

/// How many nodes from node `i` of `g` (of `n` nodes) [`run`] computes as one launch: 0 when
/// the switch is off, the current GPU is not compute capability 7.x, or [`run_len`] finds none.
///
/// # Safety
/// `g` is a live, allocated graph of the current device; `i < n`, `n` its node count.
#[cfg(feature = "cuda")]
pub(crate) unsafe fn run_at(g: *mut ffi::ggml_cgraph, i: i32, n: i32) -> i32 {
    if !enabled() {
        return 0;
    }
    // SAFETY: the caller's; node indices in range.
    unsafe {
        if mv_node(ffi::ggml_graph_node(g, i)).is_none_or(|m| !fits(&m)) {
            return 0;
        }
        let end = (i + super::MAX_WEIGHTS as i32).min(n);
        let raw: Vec<*mut ffi::ggml_tensor> =
            (i..end).map(|j| ffi::ggml_graph_node(g, j)).collect();
        let nodes: Vec<Option<MvNode>> = raw.iter().map(|&t| mv_node(t)).collect();
        let next_fuses = |len: usize| {
            let at = i + len as i32;
            at < n && fuses(ffi::ggml_graph_node(g, at), &raw[..len])
        };
        let len = run_len(&nodes, next_fuses);
        if len == 0 || !super::launch::compute_capability().is_some_and(|cc| (70..80).contains(&cc))
        {
            return 0;
        }
        len as i32
    }
}

/// The Q8_1 slot of `stream` on the current device: the streams of each device take slots in
/// the order they first run a group, up to `META_SLOTS`; `None` past that (the run stays on
/// ggml).
#[cfg(feature = "cuda")]
fn slot_of(stream: *mut c_void) -> Option<*mut c_void> {
    use std::sync::Mutex;
    static SLOTS: Mutex<Vec<(i32, usize)>> = Mutex::new(Vec::new());
    let dev = super::launch::device()?;
    let slot = {
        let mut s = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        let mine = |&&(d, _): &&(i32, usize)| d == dev;
        match s
            .iter()
            .filter(mine)
            .position(|&(_, st)| st == stream as usize)
        {
            Some(k) => k,
            None => {
                let k = s.iter().filter(mine).count();
                if k >= super::launch::META_SLOTS {
                    return None;
                }
                s.push((dev, stream as usize));
                k
            }
        }
    };
    super::launch::meta_slot(slot)
}

/// Enqueues nodes `i .. i + len` of `g` ([`run_at`] gave `len`) on `stream`: their input
/// quantized once into the stream's slot, then every weight's matvec in one launch. `Ok(false)`:
/// nothing enqueued (no slot for the stream), run the nodes on ggml.
///
/// # Safety
/// As for [`run_at`]; `stream` is the current device's stream the graph runs on.
#[cfg(feature = "cuda")]
pub(crate) unsafe fn run(
    g: *mut ffi::ggml_cgraph,
    i: i32,
    len: i32,
    stream: *mut c_void,
) -> Result<bool, String> {
    let Some(xq) = slot_of(stream) else {
        return Ok(false);
    };
    // SAFETY: the caller's; `run_at` checked the nodes' shapes.
    unsafe {
        let first = &*ffi::ggml_graph_node(g, i);
        let x = &*first.src[1];
        let mut p = super::params(x, xq);
        p.nw = len;
        for m in 0..len as usize {
            let t = &*ffi::ggml_graph_node(g, i + m as i32);
            let w = &*t.src[0];
            p.w[m] = w.data as *const c_void;
            p.w_ld[m] = (w.nb[1] / Q4_0_BYTES) as i64;
            p.dst[m] = t.data as *mut f32;
            p.rows[m] = w.ne[1] as i32;
        }
        if x.ne[1] > super::MAX_TOKENS {
            // 16-byte loads of the weights' rows and the input's columns.
            let aligned = |a: usize| a.is_multiple_of(16);
            if !aligned(x.data as usize)
                || p.w[..len as usize].iter().any(|&w| !aligned(w as usize))
            {
                return Ok(false);
            }
            super::launch::mmq(&mut p, x.ne[1], stream)?;
        } else if x.ne[1] >= LANE_COLUMNS {
            super::launch::quantize_lane(&mut p, x.ne[1], stream)?;
            super::launch::mv(&mut p, x.ne[1], super::launch::Io::Q40Lane, stream)?;
        } else {
            super::launch::quantize(&mut p, x.ne[1], stream)?;
            super::launch::mv(&mut p, x.ne[1], super::launch::Io::Q40, stream)?;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            tracing::info!(
                matvecs = len,
                columns = x.ne[1],
                "Q4_0 matvecs of one input run as one launch on the meta device"
            );
        });
        if x.ne[1] > super::MAX_TOKENS {
            static MMQ: std::sync::Once = std::sync::Once::new();
            MMQ.call_once(|| {
                tracing::info!(
                    matmuls = len,
                    columns = x.ne[1],
                    "Q4_0 MMQ matmuls of one input run as one launch on the meta device"
                );
            });
        }
    }
    Ok(true)
}
