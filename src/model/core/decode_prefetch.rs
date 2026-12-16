//! The next ggml matvec's weights asked into L2 by the small Legion kernel ahead of it (#1375):
//! decode steps on a compute capability 12.x GPU (GB10, RTX 50).
//!
//! In a one-user decode step the ggml matvecs (`mul_mat_vec_f`, MMVQ) read their weights from
//! DRAM and the small Legion kernels between them (the hyper-connection combine and norm, the
//! gate's activation, the mix, the DeltaNet recurrence) read almost nothing, so DRAM idles while
//! they run and while the next matvec ramps up. Those kernels are programmatic dependent
//! launches (`src/cuda/launch_pdl.cuh`): each is resident before the kernel ahead of it ends and
//! waits for it in `griddepcontrol.wait`. With a target, such a kernel first issues bulk L2
//! prefetches of the next matvec's first bytes (`pdl_enter_pf`), then waits: DRAM streams the
//! rows the matvec reads first while the kernels in between run. The same idea as the GLM
//! decode kernels' loads before the wait (#594) and the Q8_0 mixer prefetch of `combine_rms`
//! (#1371). A prefetch reads nothing back and writes nothing, so every value keeps its bits.
//!
//! After a CUDA graph is allocated, [`plan`] finds for each such op node ([`OPS`]) the first
//! ggml `MUL_MAT` after it, within [`WINDOW`] nodes, that reads a weight of at least
//! [`MIN_BYTES`] for at most [`MAX_TOKENS`] columns, and puts that weight in the node's source
//! [`PF_SRC`] (none of the ops reads that many sources); the op's launch reads it back
//! ([`target`]). `legion serve --decode-l2-prefetch <KiB>` sets how many bytes (0: off).

use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::ggml::{ffi, op_of};

#[cfg(test)]
mod tests;

/// The node source that holds the prefetch target: the last one.
pub const PF_SRC: usize = ffi::GGML_MAX_SRC as usize - 1;

/// The ops whose kernels take a target (`pdl_enter_pf` at their top).
pub const OPS: &[&str] = &["hc_combine_rms", "hc_lo_act", "hc_mix16", "gdn"];

/// Most nodes (views and nodes fused away not counted) between an op and its target.
pub const WINDOW: usize = 6;

/// The smallest weight worth a prefetch (smaller matvecs are over before it helps).
pub const MIN_BYTES: usize = 1 << 20;

/// Most columns (tokens) of a target matmul: decode and verify steps.
pub const MAX_TOKENS: i64 = 16;

/// The default size, in KiB.
pub const DEFAULT_KIB: usize = 0;

/// Bytes a target gets at most (0: off).
static BYTES: AtomicUsize = AtomicUsize::new(DEFAULT_KIB << 10);

/// Sets how many bytes of the next matvec's weights the small decode kernels ask into L2, in
/// KiB (0: none). For graphs allocated from now on.
pub fn set_decode_l2_prefetch(kib: usize) {
    BYTES.store(kib << 10, Ordering::Relaxed);
}

/// [`set_decode_l2_prefetch`]'s value in bytes.
pub fn bytes() -> usize {
    BYTES.load(Ordering::Relaxed)
}

/// The bytes asked of a weight of `nbytes` under the size `cap`: the smaller, rounded down to
/// 16 (the bulk prefetch's granule).
pub fn span(nbytes: usize, cap: usize) -> usize {
    nbytes.min(cap) & !15
}

/// Whether op `name` takes a target: one of [`OPS`], and of those listed in
/// `LEGION_DEBUG_DECODE_PF_OPS` (a comma-separated A/B probe, read once) when it is set.
pub fn takes(name: &str) -> bool {
    static ONLY: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    let only = ONLY.get_or_init(|| {
        std::env::var("LEGION_DEBUG_DECODE_PF_OPS")
            .ok()
            .map(|v| v.split(',').map(|s| s.trim().to_string()).collect())
    });
    OPS.contains(&name) && only.as_ref().is_none_or(|o| o.iter().any(|s| s == name))
}

/// The prefetch the op node `dst` makes: the target's address and bytes, or null and 0.
pub fn target(dst: &ffi::ggml_tensor) -> (*const c_void, i64) {
    let w = dst.src[PF_SRC];
    let cap = bytes();
    if w.is_null() || cap == 0 {
        return (std::ptr::null(), 0);
    }
    // SAFETY: set by `plan` to a weight of the graph, which outlives it.
    let (data, n) = unsafe { ((*w).data as *const c_void, ffi::ggml_nbytes(w)) };
    match span(n, cap) {
        0 => (std::ptr::null(), 0),
        b => (data, b as i64 | mode() << 60),
    }
}

/// How the kernels issue the prefetch, carried in bits 60-61 of the bytes
/// (`LEGION_DEBUG_DECODE_PF_MODE`, an A/B probe, read once): 0 bulk prefetches before the wait
/// (the default), 1 one 128-byte line at a time before the wait, 2 bulk prefetches after it.
fn mode() -> i64 {
    static V: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LEGION_DEBUG_DECODE_PF_MODE")
            .ok()
            .and_then(|v| v.trim().parse::<i64>().ok())
            .filter(|m| (0..=2).contains(m))
            .unwrap_or(0)
    })
}

/// Whether the matmul source `w` is a weight the GPU reads at `data`: no op of its own (a leaf,
/// or a view of one), allocated, not in a meta buffer (tensor parallelism: its data are the
/// devices' slices), 16-byte aligned. (The matmul runs on the GPU, so `data` is an address the
/// GPU reads, device or host memory.)
///
/// # Safety
/// `w` is a valid tensor.
unsafe fn is_weight(w: *const ffi::ggml_tensor) -> bool {
    // SAFETY: the caller's; a view's `view_src` is a valid tensor.
    unsafe {
        let root = if (*w).view_src.is_null() {
            w
        } else {
            (*w).view_src.cast_const()
        };
        (*root).op == ffi::ggml_op_GGML_OP_NONE
            && !(*w).data.is_null()
            && !(*w).buffer.is_null()
            && !ffi::ggml_backend_buffer_is_meta((*w).buffer)
            && ((*w).data as usize).is_multiple_of(16)
    }
}

/// Whether node `t` runs no kernel: fused away, or a view.
fn passes(op: ffi::ggml_op) -> bool {
    matches!(
        op,
        ffi::ggml_op_GGML_OP_NONE
            | ffi::ggml_op_GGML_OP_VIEW
            | ffi::ggml_op_GGML_OP_RESHAPE
            | ffi::ggml_op_GGML_OP_PERMUTE
            | ffi::ggml_op_GGML_OP_TRANSPOSE
    )
}

/// What one plan found (logged for the first graphs).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Plan {
    /// Ops given a target, by op name, with the targets' total bytes (before the size cap).
    pub set: Vec<(&'static str, usize, usize)>,
    /// Decode matvecs of at least [`MIN_BYTES`] no op prefetches, by the node right before
    /// (its op): how many, their MiB, one weight's name.
    pub missed: Vec<(String, usize, usize, String)>,
}

/// How many graphs' plans were logged.
static LOGGED: AtomicUsize = AtomicUsize::new(0);

/// Whether the plan runs on this process's GPU (compute capability 12.x, or 9.0 under
/// `--hopper-pdl`: where the ops are programmatic dependent launches), read once.
fn gpu_takes() -> bool {
    static CHECKED: AtomicBool = AtomicBool::new(false);
    static ON: AtomicBool = AtomicBool::new(false);
    if !CHECKED.load(Ordering::Relaxed) {
        let on = crate::model::dense_mv::compute_capability().is_some_and(super::router_mv::pdl_cc);
        ON.store(on, Ordering::Relaxed);
        CHECKED.store(true, Ordering::Relaxed);
    }
    ON.load(Ordering::Relaxed)
}

/// Gives each op node of the allocated CUDA graph `graph` ([`OPS`]) its target (see the module
/// doc), or none.
///
/// # Safety
/// As [`crate::ggml::post_alloc::Rewrite`].
pub unsafe fn plan(graph: *mut ffi::ggml_cgraph) {
    if bytes() == 0 || !gpu_takes() {
        return;
    }
    // SAFETY: the caller's: a live graph whose node array holds `n` valid tensors.
    let p = unsafe {
        let n = ffi::ggml_graph_n_nodes(graph) as usize;
        let nodes = std::slice::from_raw_parts(ffi::ggml_graph_nodes(graph), n);
        plan_nodes(nodes)
    };
    if (!p.set.is_empty() || !p.missed.is_empty()) && LOGGED.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!(
            set = ?p.set,
            missed = ?p.missed,
            kib = bytes() >> 10,
            "decode L2 prefetch: ops asking the next matvec's weights into L2 (--decode-l2-prefetch)"
        );
    }
}

/// The name of tensor `t`.
///
/// # Safety
/// `t` is a valid tensor.
unsafe fn name(t: *const ffi::ggml_tensor) -> String {
    // SAFETY: the caller's; ggml's names are NUL-terminated.
    unsafe { std::ffi::CStr::from_ptr((*t).name.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// [`plan`] over `nodes`.
///
/// # Safety
/// `nodes` are valid tensors of an allocated graph none of whose nodes has run.
unsafe fn plan_nodes(nodes: &[*mut ffi::ggml_tensor]) -> Plan {
    let mut out = Plan::default();
    let mut covered = std::collections::HashSet::new();
    // SAFETY: the caller's.
    unsafe {
        for (i, &node) in nodes.iter().enumerate() {
            let Some(op) = op_of(node).filter(|op| takes(op.name)) else {
                continue;
            };
            let mut found = std::ptr::null_mut();
            let mut steps = 0;
            for &t in &nodes[i + 1..] {
                let k = (*t).op;
                if passes(k) {
                    continue;
                }
                if op_of(t).is_some_and(|o| takes(o.name))
                    || k == ffi::ggml_op_GGML_OP_MUL_MAT_ID
                    || steps == WINDOW
                {
                    break;
                }
                steps += 1;
                if k != ffi::ggml_op_GGML_OP_MUL_MAT {
                    continue;
                }
                let (w, x) = ((*t).src[0], (*t).src[1]);
                if x.is_null() || (*x).ne[1] * (*x).ne[2] * (*x).ne[3] > MAX_TOKENS {
                    break;
                }
                if is_weight(w) && ffi::ggml_nbytes(w) >= MIN_BYTES {
                    found = w;
                    covered.insert(t as usize);
                    break;
                }
            }
            (*node).src[PF_SRC] = found;
            if !found.is_null() {
                let b = ffi::ggml_nbytes(found);
                match out.set.iter_mut().find(|s| s.0 == op.name) {
                    Some(s) => {
                        s.1 += 1;
                        s.2 += b;
                    }
                    None => out.set.push((op.name, 1, b)),
                }
            }
        }
        // The decode matvecs nothing prefetches, for the log.
        for (i, &t) in nodes.iter().enumerate() {
            if (*t).op != ffi::ggml_op_GGML_OP_MUL_MAT || covered.contains(&(t as usize)) {
                continue;
            }
            let (w, x) = ((*t).src[0], (*t).src[1]);
            if x.is_null()
                || (*x).ne[1] * (*x).ne[2] * (*x).ne[3] > MAX_TOKENS
                || !is_weight(w)
                || ffi::ggml_nbytes(w) < MIN_BYTES
            {
                continue;
            }
            let before = nodes[..i]
                .iter()
                .rev()
                .find(|&&b| !passes((*b).op))
                .map(|&b| match op_of(b) {
                    Some(o) => o.name.to_string(),
                    None => format!("ggml op {}", (*b).op),
                })
                .unwrap_or_default();
            let mib = ffi::ggml_nbytes(w) >> 20;
            match out.missed.iter_mut().find(|m| m.0 == before) {
                Some(m) => {
                    m.1 += 1;
                    m.2 += mib;
                }
                None => out.missed.push((before, 1, mib, name(w))),
            }
        }
    }
    out
}
