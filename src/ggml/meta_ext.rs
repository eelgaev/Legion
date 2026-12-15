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

#[cfg(feature = "cuda")]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(feature = "cuda")]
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
    // SAFETY: ggml passes a live backend and graph; node indices in range.
    unsafe {
        let n = ffi::ggml_graph_n_nodes(g);
        let first = (0..n).find(|&i| op_of(ffi::ggml_graph_node(g, i)).is_some());
        let Some(first) = first else {
            return orig(backend, g);
        };
        cuda::legion_cuda_set_device(backend);
        let stream = cuda::legion_cuda_stream(backend);
        let _scope = cuda::BackendScope::enter(backend, g);
        let segment = |i0: i32, i1: i32| -> ffi::ggml_status {
            if i0 >= i1 {
                return ffi::ggml_status_GGML_STATUS_SUCCESS;
            }
            let mut v = super::graph_uid::View::of(g, i0, i1);
            orig(backend, v.raw())
        };
        let mut start = 0;
        for i in first..n {
            let node = ffi::ggml_graph_node(g, i);
            let Some(op) = op_of(node) else {
                continue;
            };
            let s = segment(start, i);
            if s != ffi::ggml_status_GGML_STATUS_SUCCESS {
                return s;
            }
            start = i + 1;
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

#[cfg(test)]
mod tests;
