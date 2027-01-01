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
//! An op over split tensors is a node made with `Context::external_split`, which carries another
//! operation code for the meta's split rules; each device's copy gets its own back before the
//! piece computes, on CPU devices too.
//!
//! An external op right after an all-reduce (the first node of a piece) adds one plain kernel
//! launch per GPU and no graph launch; elsewhere it splits ggml-cuda's capture in two.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use super::ffi;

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

/// A backend's graph compute, as its interface holds it.
type GraphCompute =
    unsafe extern "C" fn(ffi::ggml_backend_t, *mut ffi::ggml_cgraph) -> ffi::ggml_status;

#[cfg(feature = "cuda")]
static CUDA_COMPUTE: OnceLock<usize> = OnceLock::new();

/// ggml-cpu's graph compute.
static CPU_COMPUTE: OnceLock<usize> = OnceLock::new();

/// [`attach`] for the CPU backends of `meta` (always: ggml-cpu runs custom ops itself, only
/// their operation codes change).
///
/// # Safety
/// As [`attach`].
unsafe fn attach_cpu(meta: ffi::ggml_backend_t) {
    // SAFETY: as in `attach`.
    unsafe {
        for j in 0..ffi::ggml_backend_meta_n_backends(meta) {
            let b = ffi::ggml_backend_meta_simple_backend(meta, j);
            if b.is_null() || !ffi::ggml_backend_is_cpu(b) {
                continue;
            }
            let iface = &mut (*b).iface;
            if let Some(cur) = iface.graph_compute
                && cur as usize != cpu_compute as GraphCompute as usize
            {
                CPU_COMPUTE.get_or_init(|| cur as usize);
                iface.graph_compute = Some(cpu_compute);
            }
        }
    }
}

/// A CPU backend's graph compute under a meta backend: ggml-cpu's.
unsafe extern "C" fn cpu_compute(
    backend: ffi::ggml_backend_t,
    g: *mut ffi::ggml_cgraph,
) -> ffi::ggml_status {
    // SAFETY: ggml passes a live backend and graph; `CPU_COMPUTE` is set in `attach_cpu` from
    // the backend's own interface before routing it here.
    unsafe {
        uncarry_all(g);
        let orig = *CPU_COMPUTE.get().expect("meta_ext: unset");
        std::mem::transmute::<usize, GraphCompute>(orig)(backend, g)
    }
}

/// Gives the split external ops of a device's graph their operation code back.
///
/// # Safety
/// `g` is a live graph of one device that is not computing.
unsafe fn uncarry_all(g: *mut ffi::ggml_cgraph) {
    // SAFETY: the caller's; node indices in range.
    unsafe {
        for i in 0..ffi::ggml_graph_n_nodes(g) {
            super::external::uncarry(ffi::ggml_graph_node(g, i));
        }
    }
}

/// Routes the graph computes of the meta backend `meta`'s GPU backends through [`compute`]
/// (once per backend), if [`enabled`].
///
/// # Safety
/// `meta` is a live meta backend that is not computing.
pub(crate) unsafe fn attach(meta: ffi::ggml_backend_t) {
    // SAFETY: the caller's.
    unsafe { attach_cpu(meta) };
    #[cfg(feature = "cuda")]
    if !enabled() {
        return;
    }
    // SAFETY: the caller's; the simple backends live as long as the meta backend, and their
    // interface is written while nothing computes on them.
    #[cfg(feature = "cuda")]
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
    // SAFETY: ggml passes a live backend and graph.
    let status = unsafe { compute_units(backend, g) };
    if status != ffi::ggml_status_GGML_STATUS_SUCCESS {
        // What the piece put on the device's side stream may still run, its join not reached.
        // SAFETY: a CUDA backend.
        unsafe { super::external::cuda::legion_cuda_set_device(backend) };
        crate::model::core::l2_prefetch::drain();
    }
    status
}

/// [`compute`], a failed piece's side stream left running.
///
/// # Safety
/// `backend` is a live CUDA backend and `g` a graph allocated for it.
#[cfg(feature = "cuda")]
unsafe fn compute_units(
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
        uncarry_all(g);
        let n = ffi::ggml_graph_n_nodes(g);
        let grouping = group::enabled();
        if grouping {
            // `group::run_at` reads the current device's compute capability.
            cuda::legion_cuda_set_device(backend);
        }
        // Node `i` starts an external op (`Some(0)`) or a run of `len` matvecs of one input
        // that one launch computes (`Some(len)`, #1359).
        let unit = |i: i32| -> Option<i32> {
            if op_of(ffi::ggml_graph_node(g, i)).is_some() {
                return Some(0);
            }
            let len = if grouping { group::run_at(g, i, n) } else { 0 };
            (len > 0).then_some(len)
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
            let Some(len) = unit(i) else {
                i += 1;
                continue;
            };
            let s = segment(start, i);
            if s != ffi::ggml_status_GGML_STATUS_SUCCESS {
                return s;
            }
            if len > 0 {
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
