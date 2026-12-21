//! NemoChonk's soft-clamped squared ReLU `relu(c · tanh(x / c))²` (llama.cpp's `build_relu_clamp`
//! then `sqr`) as one node (#1414): the graph's five nodes (scale, tanh, scale, relu, sqr) are two
//! kernels in ggml-cuda (its fused softcap and relu_sqr), each reading and writing the activation.
//! The CUDA kernel (`src/cuda/relu_clamp.cu`) computes the same chain per value with ggml-cuda's
//! functions and flags, so the bits are ggml's; where the matmul making `x` is Legion's few-row
//! MMQ, its epilogue applies the chain instead
//! ([`crate::model::core::mmq_few::fuse_relu_clamp_sqr`]), the same bits again.
//!
//! On by default (`legion serve --relu-clamp-ggml` keeps ggml's five nodes).

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

static RELU_CLAMP_SQR: ExternalOp = ExternalOp {
    name: "relu_clamp_sqr",
    cpu: cpu_relu_clamp_sqr,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_relu_clamp_sqr),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static FUSED: AtomicBool = AtomicBool::new(true);

/// Whether graphs built from now on run the chain as one node (the default) or as ggml's five
/// (`legion serve --relu-clamp-ggml`).
pub fn set_fused(on: bool) {
    FUSED.store(on, Ordering::Relaxed);
}

/// Whether the one node takes `x`: switched on, an F32 contiguous tensor.
pub fn takes(x: Tensor<'_>) -> bool {
    FUSED.load(Ordering::Relaxed) && x.ty() == types::F32 && x.is_contiguous()
}

/// `relu(c · tanh(x / c))²` of `x` (`c <= 0`: `relu(x)²`) in one node; the caller checked
/// [`takes`]. `inv` is the `1 / c` ggml's first scale node would take.
pub fn relu_clamp_sqr<'a>(ctx: &'a Context, x: Tensor<'a>, inv: f32, c: f32) -> Tensor<'a> {
    ctx.external_with(
        &RELU_CLAMP_SQR,
        types::F32,
        x.ne(),
        &[x],
        &[inv.to_bits() as i32, c.to_bits() as i32],
    )
}

fn params(dst: &ffi::ggml_tensor) -> (f32, f32) {
    let p = crate::ggml::external_params(dst);
    (f32::from_bits(p[0] as u32), f32::from_bits(p[1] as u32))
}

/// The chain on one value, in the separate ops' order.
pub(crate) fn reference(x: f32, inv: f32, c: f32) -> f32 {
    let x = if c > 0.0 { c * (inv * x).tanh() } else { x };
    let r = x.max(0.0);
    r * r
}

/// # Safety
/// `dst` is a node made by [`relu_clamp_sqr`], its tensors in host memory.
unsafe fn cpu_relu_clamp_sqr(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    let (inv, c) = params(dst);
    // SAFETY: a node made by `relu_clamp_sqr`: F32 contiguous source and destination of the
    // same shape.
    unsafe {
        let n = (0..4).map(|i| dst.ne[i] as usize).product::<usize>();
        let per = n.div_ceil(nth.max(1));
        let (a, b) = ((ith * per).min(n), ((ith + 1) * per).min(n));
        // Each worker borrows only its own range: the workers run at once, so a slice over the
        // whole output on each would be overlapping `&mut`s.
        let x = std::slice::from_raw_parts(((*dst.src[0]).data as *const f32).add(a), b - a);
        let y = std::slice::from_raw_parts_mut((dst.data as *mut f32).add(a), b - a);
        for (y, &x) in y.iter_mut().zip(x) {
            *y = reference(x, inv, c);
        }
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_relu_clamp_sqr(
        x: *const f32,
        y: *mut f32,
        n: i64,
        inv: f32,
        c: f32,
        stream: *mut c_void,
    ) -> i32;
}

/// # Safety
/// `dst` is a node made by [`relu_clamp_sqr`], its tensors in device memory; `stream` is the
/// compute stream.
#[cfg(feature = "cuda")]
unsafe fn cuda_relu_clamp_sqr(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    let (inv, c) = params(dst);
    let n: i64 = dst.ne.iter().product();
    // SAFETY: a node made by `relu_clamp_sqr`: F32 contiguous tensors of `n` values.
    match unsafe {
        legion_relu_clamp_sqr(
            (*dst.src[0]).data as *const f32,
            dst.data as *mut f32,
            n,
            inv,
            c,
            stream,
        )
    } {
        0 => Ok(()),
        e => Err(format!("CUDA error {e} (relu_clamp_sqr, {n} values)")),
    }
}
