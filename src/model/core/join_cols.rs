//! The groups' outputs of a step joined along the token dimension in one node (#1375).
//!
//! A step of several prompts runs a layer's mixer per group and joins the groups' rows for the
//! shared output projection. ggml joins two tensors at a time, so a chain of `k` groups copied
//! the first group's rows `k - 1` times (11% of the GPU time of 16 prompts of 2K on an L40S);
//! this op copies every part once. The same bytes.

use std::ffi::c_void;

use crate::ggml::{Context, ExternalOp, Tensor, ffi};

#[cfg(test)]
mod tests;

/// Most parts of one node (ggml's sources of a node, one kept free as `ggml_custom_4d` needs).
pub(super) const MAX_PARTS: usize = ffi::GGML_MAX_SRC as usize - 1;

static JOIN_COLS: ExternalOp = ExternalOp {
    name: "join_cols",
    cpu: cpu_join_cols,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_join_cols),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Whether `parts` (`[x, n_g]` each) can be joined by the op: three or more (ggml's concat
/// already copies two once), contiguous, of one plain type and width, in memory a node can copy
/// from.
pub(super) fn fits(parts: &[Tensor<'_>]) -> bool {
    parts.len() > 2
        && parts.iter().all(|t| {
            t.is_contiguous()
                && t.ty() == parts[0].ty()
                // SAFETY: a valid type.
                && unsafe { ffi::ggml_blck_size(t.ty()) } == 1
                && t.ne()[0] == parts[0].ne()[0]
                && t.ne()[2..] == [1, 1]
        })
}

/// `parts` one after another along dimension 1. Only where [`fits`].
pub(super) fn join_cols<'a>(ctx: &'a Context, parts: &[Tensor<'a>]) -> Tensor<'a> {
    assert!(fits(parts), "join_cols: shapes");
    let mut parts = parts.to_vec();
    while parts.len() > 1 {
        parts = parts
            .chunks(MAX_PARTS)
            .map(|p| match p {
                [one] => *one,
                p => {
                    let n = p.iter().map(|t| t.ne()[1]).sum();
                    ctx.external(&JOIN_COLS, p[0].ty(), [p[0].ne()[0], n, 1, 1], p)
                }
            })
            .collect();
    }
    parts[0]
}

/// The node's parts as (source, offset into the result, bytes).
///
/// # Safety
/// `dst` must be a node made by [`join_cols`].
unsafe fn copies(dst: &ffi::ggml_tensor) -> impl Iterator<Item = (*const c_void, usize, usize)> {
    let mut at = 0;
    dst.src.iter().take_while(|s| !s.is_null()).map(move |&s| {
        // SAFETY: the caller's: a valid contiguous tensor.
        let (data, bytes) = unsafe { ((*s).data, ffi::ggml_nbytes(s)) };
        at += bytes;
        (data.cast_const(), at - bytes, bytes)
    })
}

unsafe fn cpu_join_cols(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `join_cols`, host tensors; the parts fill `dst` exactly, and each
    // is copied by one thread.
    unsafe {
        for (i, (src, at, n)) in copies(dst).enumerate() {
            if i % nth == ith {
                std::ptr::copy_nonoverlapping(src.cast::<u8>(), dst.data.cast::<u8>().add(at), n);
            }
        }
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_join_cols(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    unsafe extern "C" {
        fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            n: usize,
            kind: std::ffi::c_int,
            stream: *mut c_void,
        ) -> std::ffi::c_int;
    }
    const DEVICE_TO_DEVICE: std::ffi::c_int = 3;
    // SAFETY: a node made by `join_cols`, device tensors of the stream's device; the parts fill
    // `dst` exactly.
    unsafe {
        for (src, at, n) in copies(dst) {
            let to = dst.data.cast::<u8>().add(at).cast();
            let e = cudaMemcpyAsync(to, src, n, DEVICE_TO_DEVICE, stream);
            if e != 0 {
                return Err(format!("join_cols: CUDA error {e}"));
            }
        }
    }
    Ok(())
}
