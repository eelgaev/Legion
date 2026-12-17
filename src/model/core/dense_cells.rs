//! Dense BF16 prompt matmuls in grid cells on a GB10 (#1375): with a prompt-step grid
//! ([`super::router_cells::cell`], e.g. qwen4exp's 4K cells under its 16K steps) a step of two
//! cells or more runs the listed weights' ggml-cuda cuBLAS GEMM once per cell ([`cuts`]), each
//! writing its columns of the one output in place. No join, no copy.
//!
//! Each cell's call is the one ggml-cuda makes for those tokens in a step of the grid's size
//! (`ggml_cuda_mul_mat_cublas_impl`: `cublasGemmEx` of the BF16 weight and the BF16 cast of the
//! activations, F32 out, `CUBLAS_COMPUTE_32F`, the default tensor-op algorithm, on a handle set
//! up as ggml-cuda sets up its own). On a GB10 cuBLAS runs these shapes on the same kernel at a
//! cell and at a whole 16K step (CUTLASS's 128 x 256 BF16 tile, no split-K: every output one
//! chain over `k` in order), so the bits are the same as the one big call's ([`BITWISE`],
//! checked with `legion dense-mv-bench --cells`). The big call is slower per token though:
//! ~44 TFLOP/s at 16K tokens against ~58 at 4K for `[2048, 8192]`.
//!
//! On by default for the listed shapes on a GB10; `legion serve --no-dense-cells` keeps the one
//! GEMM per matmul.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

pub mod bench;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(test)]
mod tests;

/// Whether graphs built from now on take [`BITWISE`]'s matmuls in cells ([`set_dense_cells`]).
static ON: AtomicBool = AtomicBool::new(true);

/// Graphs built from now on run the listed dense BF16 prompt matmuls once per grid cell
/// (`on`, the default) or as one GEMM each (`legion serve --no-dense-cells`).
pub fn set_dense_cells(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// See [`set_dense_cells`].
pub fn enabled() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The compute capability (10 * major + minor) [`BITWISE`] was measured on: a GB10.
pub const CC: i32 = 121;

/// The BF16 weight shapes `(k, m)` (`w` is `[k, m]`) whose cuBLAS GEMM gives the same bits per
/// grid cell as over a whole step on a GB10 ([`CC`]), and runs faster that way. Qwen4-35B-A3B
/// (NVFP4 checkpoints): a DeltaNet layer's `in_proj_qkv` and a full-attention layer's
/// query + gate, key and value as one run (`joined::RUNS`).
pub const BITWISE: &[(i64, i64)] = &[(2048, 8192), (2048, 9216)];

/// Whether `(k, m)` is one of [`BITWISE`]'s shapes.
pub fn listed(k: i64, m: i64) -> bool {
    BITWISE.contains(&(k, m))
}

/// Whether `w @ x` fits the op by shape for a grid of `cell` tokens: a listed weight
/// ([`listed`]) of [`fits_shape`].
pub fn fits(w: Tensor<'_>, x: Tensor<'_>, cell: usize) -> bool {
    fits_shape(w, x, cell) && listed(w.ne()[0], w.ne()[1])
}

/// Whether the op computes `w @ x` for a grid of `cell` tokens, listed or not (the bench's
/// other shapes): a BF16 weight `[k, m]` with contiguous rows, and `x` (`[k, n]`, F32 or BF16,
/// contiguous) of at least two cells' tokens.
pub fn fits_shape(w: Tensor<'_>, x: Tensor<'_>, cell: usize) -> bool {
    let [k, _, w2, w3] = w.ne();
    let [xk, n, x2, x3] = x.ne();
    cell > 0
        && w.ty() == types::BF16
        && (x.ty() == types::F32 || x.ty() == types::BF16)
        && [w2, w3, x2, x3] == [1, 1, 1, 1]
        && xk == k
        && n >= 2 * cell as i64
        && w.nb()[0] == 2
        && w.nb()[1] as i64 == 2 * k
        && x.is_contiguous()
}

/// Whether [`super::Linear::mul_mat`] runs the plain BF16 matmul `w @ x` (F32 `x`) in cells
/// ([`mul_mat`]): the op on, a grid set, [`fits`], `w` in a GPU's memory, a GB10, and ggml-cuda's
/// cuBLAS computing BF16 matmuls as BF16 (the bits [`BITWISE`] was checked against).
pub fn takes(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    enabled()
        && cfg!(feature = "cuda")
        && x.ty() == types::F32
        && fits(w, x, super::router_cells::cell())
        && !w.is_host()
        && !w.is_meta()
        && crate::model::dense_mv::compute_capability() == Some(CC)
        && crate::model::dense_mv::cublas_computes_bf16()
}

static OP: ExternalOp = ExternalOp {
    name: "dense_cells",
    cpu: cpu_op,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::launch),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// The token ranges `(first, count)` a step of `n` tokens runs its GEMMs in on a grid of `cell`
/// tokens: whole cells from the first token, the last one taking the rest too, so every GEMM
/// has `cell` to `2 * cell - 1` tokens (no small tail, whose GEMM cuBLAS may sum in another
/// order); one range where `cell` is 0 or `n` is below two cells.
pub fn cuts(n: usize, cell: usize) -> Vec<(usize, usize)> {
    if cell == 0 || n < 2 * cell {
        return vec![(0, n)];
    }
    let whole = n / cell;
    (0..whole)
        .map(|i| {
            let c = if i + 1 == whole { n - i * cell } else { cell };
            (i * cell, c)
        })
        .collect()
}

/// `w @ xb` (`xb` the BF16 cast of the activations, `[k, n]`), F32 `[m, n]`, one cuBLAS GEMM
/// per cell ([`cuts`]) into its columns of the output.
pub fn mul_mat<'a>(ctx: &'a Context, w: Tensor<'a>, xb: Tensor<'a>, cell: usize) -> Tensor<'a> {
    assert!(
        xb.ty() == types::BF16 && fits_shape(w, xb, cell),
        "dense_cells: shapes"
    );
    ctx.external_with(
        &OP,
        types::F32,
        [w.ne()[1], xb.ne()[1], 1, 1],
        &[xb, w],
        &[cell as i32],
    )
}

/// The value of BF16 bits.
fn bf16_value(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// [`OP`] on the CPU: F32 sums of the BF16 products in k order (the reference for tests), rows
/// split over the threads.
///
/// # Safety
/// A node made by [`mul_mat`], host tensors.
unsafe fn cpu_op(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: the caller's.
    unsafe {
        let (x, w) = (&*dst.src[0], &*dst.src[1]);
        let (k, m, n) = (x.ne[0] as usize, w.ne[1] as usize, x.ne[1] as usize);
        let out = dst.data as *mut f32;
        for r in (ith..m).step_by(nth) {
            let row = (w.data as *const u8).add(r * w.nb[1]) as *const u16;
            for t in 0..n {
                let col = (x.data as *const u8).add(t * x.nb[1]) as *const u16;
                let mut s = 0f32;
                for c in 0..k {
                    s += bf16_value(*row.add(c)) * bf16_value(*col.add(c));
                }
                *out.add(t * m + r) = s;
            }
        }
    }
}
