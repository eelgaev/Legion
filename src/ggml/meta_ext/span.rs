//! Flash attention over a span of keys that starts elsewhere every step (#1485).
//!
//! A sequence's sliding window moves along its ring by a cell per token. In a ring mapped twice
//! (`crate::model::core::KvRing::twice`) the window is one span of cells wherever it starts, so
//! ggml's flash attention can read it where it lies; but a kept graph's K and V are views at a
//! fixed place. The graph therefore views the ring tensors from their first cell and
//! [`mark`]s the attention node with where the step's start cell is kept (a leaf tensor's
//! `op_params`, on the host: [`set_start`], written with the step's inputs). On a meta device,
//! `super::compute` moves the K and V views of each GPU's node there right before ggml-cuda
//! launches it. ggml-cuda replays a captured CUDA graph with the addresses it was captured
//! with, so marked nodes run as segments of their own that are never captured: the nodes
//! around them keep their captures.

use crate::ggml::Tensor;
use crate::ggml::ffi;

/// `op_params` of a marked flash attention node, past ggml's own four: two words that tell it
/// apart, the leaf's `op_params` (an address, two words), and a count that differs at every
/// launch (so ggml-cuda, which compares a node with its last launch, captures none).
const MARK: usize = 8;
const MAGIC: [i32; 2] = [0x5249_4e47, 0x5350_414e];
const AT: usize = MARK + 2;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const COUNT: usize = MARK + 4;

/// Sets the cell the span starts at, for the next run of the graph whose marked nodes read
/// `start`.
pub(crate) fn set_start(start: Tensor<'_>, cell: usize) {
    let cell = i32::try_from(cell).expect("a KV cell fits i32");
    // SAFETY: a live leaf tensor that no op reads; its `op_params` are unused by ggml.
    unsafe { (*start.raw()).op_params[0] = cell }
}

/// Marks flash attention node `attn`, whose K and V are (permuted) views from their pools'
/// first cell, to read them from the cell in `start` on ([`set_start`]). `start`
/// must be of the node's context, which outlives the graph.
pub(crate) fn mark(attn: Tensor<'_>, start: Tensor<'_>) {
    // SAFETY: live tensors of a graph being built; ggml's flash attention uses `op_params`
    // 0..4 only.
    unsafe {
        let n = &mut *attn.raw();
        assert_eq!(n.op, ffi::ggml_op_GGML_OP_FLASH_ATTN_EXT, "ring spans");
        let at = (*start.raw()).op_params.as_ptr() as u64;
        n.op_params[MARK..AT].copy_from_slice(&MAGIC);
        n.op_params[AT] = at as u32 as i32;
        n.op_params[AT + 1] = (at >> 32) as u32 as i32;
    }
}

/// The start cell a [`mark`]ed node reads its keys from now; `None` for any other node.
///
/// # Safety
/// `node` is a live tensor, and the context of the graph it was marked in lives.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) unsafe fn start_of(node: *const ffi::ggml_tensor) -> Option<usize> {
    // SAFETY: the caller's; the address was a live leaf's `op_params` in `mark`.
    unsafe {
        let n = &*node;
        if n.op != ffi::ggml_op_GGML_OP_FLASH_ATTN_EXT || n.op_params[MARK..AT] != MAGIC {
            return None;
        }
        let at = u64::from(n.op_params[AT] as u32) | u64::from(n.op_params[AT + 1] as u32) << 32;
        Some(*(at as *const i32) as usize)
    }
}

/// Moves a marked node's K and V to `start` ([`start_of`]).
///
/// # Safety
/// `node` is one GPU's allocated copy of a marked node, not running, and the ring tensors hold
/// the keys from `start` on.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) unsafe fn place(node: *mut ffi::ggml_tensor, start: usize) {
    // SAFETY: the caller's; K and V are views of whole pools (`mark`), `[d, cells, heads]`.
    unsafe {
        for i in [1, 2] {
            let t = &mut *(*node).src[i];
            let pool = (*t.view_src).data as *mut u8;
            t.data = pool.add(t.view_offs + start * t.nb[1]) as *mut std::ffi::c_void;
        }
        let count = &mut (*node).op_params[COUNT];
        *count = count.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests;
