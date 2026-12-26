//! External ops on a meta device (tensor parallelism on one machine, [`super::meta`], #1131).
//!
//! The meta backend computes a graph by handing each GPU's piece of every subgraph (the nodes
//! between two all-reduces) to that GPU's ggml-cuda backend, which cannot run a custom op. With
//! [`set_enabled`] on, a meta backend made from then on routes its GPU backends' graph computes
//! through [`compute`]: a piece without external ops goes to ggml-cuda as before; one with them
//! runs as ggml-cuda segments around the ops' kernels, all on the GPU's stream in node order,
//! as a plain CUDA backend runs such a graph (see `super::external`). Each segment keeps the
//! piece's graph id, so ggml-cuda still replays its captured CUDA graph without comparing the
//! nodes. The ops see the per-GPU tensors, so an op is only for tensors the meta mirrors (each
//! GPU computes the whole result) or splits in a way the op itself handles.
//!
//! An external op right after an all-reduce (the first node of a piece) adds one plain kernel
//! launch per GPU and no graph launch; elsewhere it splits ggml-cuda's capture in two.
//!
//! ggml's own flash attention over a span of keys that moves every step runs through here too,
//! each run of such nodes as a segment that is never captured ([`span`]).

#[cfg(feature = "cuda")]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(feature = "cuda")]
use super::ffi;

pub(crate) mod span;

/// Whether meta backends made from now on take external ops ([`set_enabled`]).
static ON: AtomicBool = AtomicBool::new(false);

/// Lets the meta backends made from now on run external ops (off by default: model code that
/// puts one in a meta graph turns it on before the load, see `crate::model::gemma4::meta_ops`).
pub fn set_enabled(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Whether meta backends made from now on run external ops ([`set_enabled`]).
pub fn enabled() -> bool {
    ON.load(Ordering::Relaxed)
}

/// ggml-cuda's graph compute, which every CUDA backend's interface holds.
#[cfg(feature = "cuda")]
type GraphCompute =
    unsafe extern "C" fn(ffi::ggml_backend_t, *mut ffi::ggml_cgraph) -> ffi::ggml_status;

#[cfg(feature = "cuda")]
static CUDA_COMPUTE: OnceLock<usize> = OnceLock::new();

/// Routes the graph computes of the meta backend `meta`'s GPU backends through [`compute`]
/// (once per backend), if [`enabled`].
///
/// # Safety
/// `meta` is a live meta backend that is not computing.
#[cfg(feature = "cuda")]
pub(crate) unsafe fn attach(meta: ffi::ggml_backend_t) {
    if !enabled() {
        return;
    }
    // SAFETY: the caller's; the simple backends live as long as the meta backend, and their
    // interface is written while nothing computes on them.
    unsafe {
        for j in 0..ffi::ggml_backend_meta_n_backends(meta) {
            let b = ffi::ggml_backend_meta_simple_backend(meta, j);
            if b.is_null() || !ffi::ggml_backend_is_cuda(b) {
                continue;
            }
            let iface = &mut (*b).iface;
            let Some(cur) = iface.graph_compute else {
                continue;
            };
            if cur as usize == compute as GraphCompute as usize {
                continue;
            }
            let orig = *CUDA_COMPUTE.get_or_init(|| cur as usize);
            assert_eq!(
                orig, cur as usize,
                "meta_ext: GPU backends compute differently"
            );
            iface.graph_compute = Some(compute);
        }
    }
}

/// A GPU backend's graph compute under a meta backend: ggml-cuda's, in segments around the
/// external ops' kernels when the piece has any.
#[cfg(feature = "cuda")]
unsafe extern "C" fn compute(
    backend: ffi::ggml_backend_t,
    g: *mut ffi::ggml_cgraph,
) -> ffi::ggml_status {
    use super::external::{cuda, op_of};
    // SAFETY: set in `attach` from the backend's own interface before routing it here.
    let orig: GraphCompute = unsafe {
        std::mem::transmute::<usize, GraphCompute>(*CUDA_COMPUTE.get().expect("meta_ext: unset"))
    };
    use crate::model::core::q8_group::meta as group;
    // SAFETY: ggml passes a live backend and graph; node indices in range.
    unsafe {
        let n = ffi::ggml_graph_n_nodes(g);
        let grouping = group::enabled();
        if grouping {
            // `group::run_at` reads the current device's compute capability.
            cuda::legion_cuda_set_device(backend);
        }
        let spanned = |i: i32| span::start_of(ffi::ggml_graph_node(g, i)).is_some();
        let unit = |i: i32| -> Option<Unit> {
            if op_of(ffi::ggml_graph_node(g, i)).is_some() {
                return Some(Unit::External);
            }
            if spanned(i) {
                // The step's other groups' too, with only views in between.
                let mut end = i + 1;
                for j in i + 1..n {
                    if spanned(j) {
                        end = j + 1;
                    } else if !no_op(ffi::ggml_graph_node(g, j)) {
                        break;
                    }
                }
                return Some(Unit::Spans(end - i));
            }
            let len = if grouping { group::run_at(g, i, n) } else { 0 };
            (len > 0).then_some(Unit::Matvecs(len))
        };
        let first = (0..n).find(|&i| unit(i).is_some());
        let Some(first) = first else {
            return orig(backend, g);
        };
        cuda::legion_cuda_set_device(backend);
        let stream = cuda::legion_cuda_stream(backend);
        let _scope = cuda::BackendScope::enter(backend, g);
        let segment = |i0: i32, i1: i32| -> ffi::ggml_status {
            // Nodes ggml-cuda computes nothing for (views, reshapes; e.g. the views of an
            // external op's output before a matvec run) need no graph launch of their own.
            if (i0..i1).all(|i| no_op(ffi::ggml_graph_node(g, i))) {
                return ffi::ggml_status_GGML_STATUS_SUCCESS;
            }
            let mut v = super::graph_uid::View::of(g, i0, i1);
            orig(backend, v.raw())
        };
        let mut start = 0;
        let mut i = first;
        while i < n {
            let Some(unit) = unit(i) else {
                i += 1;
                continue;
            };
            let s = segment(start, i);
            if s != ffi::ggml_status_GGML_STATUS_SUCCESS {
                return s;
            }
            if let Unit::Spans(len) = unit {
                for j in i..i + len {
                    let node = ffi::ggml_graph_node(g, j);
                    if let Some(start) = span::start_of(node) {
                        span::place(node, start);
                    }
                }
                // Without the graph's id ggml-cuda compares the nodes, finds them changed
                // (`span::place`) and launches them as they are now.
                let mut v = super::graph_uid::View::of(g, i, i + len);
                super::graph_uid::set_uid(v.raw(), 0);
                let s = orig(backend, v.raw());
                if s != ffi::ggml_status_GGML_STATUS_SUCCESS {
                    return s;
                }
                start = i + len;
                i += len;
                continue;
            }
            if let Unit::Matvecs(len) = unit {
                match group::run(g, i, len, stream) {
                    Ok(true) => {
                        start = i + len;
                        i += len;
                    }
                    // No slot for this stream: ggml runs the nodes.
                    Ok(false) => {
                        start = i;
                        i += len;
                    }
                    Err(e) => {
                        tracing::error!("matvec run on a meta device: {e}");
                        return ffi::ggml_status_GGML_STATUS_FAILED;
                    }
                }
                continue;
            }
            let node = ffi::ggml_graph_node(g, i);
            let op = op_of(node).expect("an external op");
            start = i + 1;
            i += 1;
            if (*node).flags & ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_COMPUTE as i32 == 0 {
                continue;
            }
            let Some(launch) = op.cuda else {
                tracing::error!("{}: no CUDA kernel (meta device)", op.name);
                return ffi::ggml_status_GGML_STATUS_FAILED;
            };
            if let Err(e) = launch(&*node, stream) {
                tracing::error!("{} on a meta device: {e}", op.name);
                return ffi::ggml_status_GGML_STATUS_FAILED;
            }
        }
        segment(start, n)
    }
}

/// What node `i` of a piece starts that does not run with the nodes around it.
#[cfg(feature = "cuda")]
enum Unit {
    External,
    /// So many matvecs of one input that one launch computes (#1359).
    Matvecs(i32),
    /// So many nodes from the first to the last flash attention over moving spans ([`span`]).
    Spans(i32),
}

/// Whether ggml-cuda computes nothing for `node` (as its graph compute skips it): no compute
/// flag, no elements, or a view, reshape, permute, transpose or leaf-like `NONE`.
///
/// # Safety
/// `node` is a live tensor.
#[cfg(feature = "cuda")]
unsafe fn no_op(node: *const ffi::ggml_tensor) -> bool {
    // SAFETY: the caller's.
    unsafe {
        (*node).flags & ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_COMPUTE as i32 == 0
            || ffi::ggml_is_empty(node)
            || matches!(
                (*node).op,
                ffi::ggml_op_GGML_OP_NONE
                    | ffi::ggml_op_GGML_OP_VIEW
                    | ffi::ggml_op_GGML_OP_RESHAPE
                    | ffi::ggml_op_GGML_OP_PERMUTE
                    | ffi::ggml_op_GGML_OP_TRANSPOSE
            )
    }
}

#[cfg(test)]
mod tests;
