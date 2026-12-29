//! Prompt steps' matmuls of [`super`]'s int8 copies with int8 activations (`legion serve
//! --dense-int8-prompt`, #1375), on Ada GPUs: an SM there multiplies int8 faster than BF16, and
//! the weights are half the bytes.
//!
//! The activations get codes and a scale per 64 values of a token ([`quantized`], shared by the
//! matmuls of one input), as the copies have them per 64 values of a row. A sum over 64 values
//! is exact; the scaled sums add in F32. On normally distributed inputs the result is 0.9% from
//! the exact one, where BF16's rounding gives 0.2% and FP8's 2.5-4%.

#[cfg(feature = "cuda")]
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{BLOCK, TILE, is_copy, scale_at};
use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

/// Fewest tokens of a step that takes these matmuls: a tile holds 128.
pub const MIN_TOKENS: i64 = 256;

/// Most copies [`mul_mats`] reads as one matrix.
pub const MAX_PARTS: usize = 4;

static ON: AtomicBool = AtomicBool::new(false);

/// Sets whether prompt steps on Ada GPUs take the int8 copies (`--dense-int8-prompt`).
pub fn set_on(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Whether [`set_on`] is.
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

static QUANT: ExternalOp = ExternalOp {
    name: "dense_i8_quant",
    cpu: cpu_quant,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::quant),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static GEMM: ExternalOp = ExternalOp {
    name: "dense_i8_gemm",
    cpu: cpu_gemm,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::gemm),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Whether [`mul_mats`] takes the copies `ws` for an input of `k` values a token and `n` tokens.
pub fn takes(ws: &[(Tensor<'_>, Tensor<'_>)], k: i64, n: i64) -> bool {
    n >= MIN_TOKENS
        && (1..=MAX_PARTS).contains(&ws.len())
        && ws.iter().all(|&(w, s)| {
            is_copy(w, s) && w.ne()[0] == k && w.is_contiguous() && s.is_contiguous()
        })
}

/// Rows of `k` bytes the scales of `n` tokens take after their codes.
fn scale_rows(k: usize, n: usize) -> usize {
    (n.next_multiple_of(TILE) * (k / BLOCK) * 4).div_ceil(k)
}

/// The codes of `x` (`[k, n]`, F32 or BF16, contiguous): I8 `[k, n + r]`, the tokens' codes, then
/// their scales as [`scale_at`] orders them (tokens in the rows' place).
pub fn quantized<'a>(ctx: &'a Context, x: Tensor<'a>) -> Tensor<'a> {
    let [k, n, n2, n3] = x.ne();
    assert!(
        [n2, n3] == [1, 1]
            && x.is_contiguous()
            && k > 0
            && k % BLOCK as i64 == 0
            && [types::F32, types::BF16].contains(&x.ty()),
        "dense_i8 codes of {:?} {:?}",
        x.ty(),
        x.ne()
    );
    let rows = n + scale_rows(k as usize, n as usize) as i64;
    ctx.external(&QUANT, types::I8, [k, rows, 1, 1], &[x])
}

/// The copies `ws` ([`takes`]), one below the other, times the `n` tokens whose codes `x` holds
/// ([`quantized`]): F32 `[rows of all, n]`.
pub fn mul_mats<'a>(
    ctx: &'a Context,
    ws: &[(Tensor<'a>, Tensor<'a>)],
    x: Tensor<'a>,
    n: i64,
) -> Tensor<'a> {
    let k = x.ne()[0];
    assert!(
        takes(ws, k, n) && x.ne()[1] == n + scale_rows(k as usize, n as usize) as i64,
        "dense_i8 gemm: shapes"
    );
    let rows: i64 = ws.iter().map(|w| w.0.ne()[1]).sum();
    let mut src = vec![x];
    src.extend(ws.iter().flat_map(|&(w, s)| [w, s]));
    ctx.external(&GEMM, types::F32, [rows, n, 1, 1], &src)
}

unsafe fn cpu_quant(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `quantized`, host tensors; threads write disjoint tokens.
    unsafe {
        let x = &*dst.src[0];
        let (k, n) = (x.ne[0] as usize, x.ne[1] as usize);
        let scales = (dst.data as *mut u8).add(n * k) as *mut f32;
        for t in (ith..n).step_by(nth) {
            let row: Vec<f32> = if x.type_ == types::BF16 {
                std::slice::from_raw_parts((x.data as *const u16).add(t * k), k)
                    .iter()
                    .map(|&b| f32::from_bits((b as u32) << 16))
                    .collect()
            } else {
                std::slice::from_raw_parts((x.data as *const f32).add(t * k), k).to_vec()
            };
            let out = std::slice::from_raw_parts_mut((dst.data as *mut u8).add(t * k), k);
            for (b, (v, o)) in row.chunks(BLOCK).zip(out.chunks_mut(BLOCK)).enumerate() {
                // As the kernel computes them: BF16 values often lie halfway between two codes.
                let max = v.iter().fold(0f32, |m, v| m.max(v.abs()));
                let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
                for (o, v) in o.iter_mut().zip(v) {
                    *o = (v * inv).round_ties_even() as i8 as u8;
                }
                scales
                    .add(scale_at(t, b, k / BLOCK))
                    .write(max * (1.0 / 127.0));
            }
        }
    }
}

unsafe fn cpu_gemm(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mats`, host tensors; threads write disjoint rows' outputs.
    unsafe {
        let x = &*dst.src[0];
        let (k, m, n) = (x.ne[0] as usize, dst.ne[0] as usize, dst.ne[1] as usize);
        let blocks = k / BLOCK;
        let codes = x.data as *const i8;
        let xs = codes.add(n * k) as *const f32;
        for (w, sc, at) in super::parts(dst) {
            // `parts` counts in values of `[m, n]` results one after another.
            let first = at / n;
            for r in (ith..w.ne[1] as usize).step_by(nth) {
                let row = std::slice::from_raw_parts((w.data as *const i8).add(r * k), k);
                for t in 0..n {
                    let tok = std::slice::from_raw_parts(codes.add(t * k), k);
                    let mut sum = 0f32;
                    for b in 0..blocks {
                        let at = b * BLOCK..(b + 1) * BLOCK;
                        let d: i32 = (row[at.clone()].iter().zip(&tok[at]))
                            .map(|(&a, &b)| a as i32 * b as i32)
                            .sum();
                        let xs = *xs.add(scale_at(t, b, blocks));
                        let ws = *(sc.data as *const f32).add(scale_at(r, b, blocks));
                        sum = (d as f32 * xs).mul_add(ws, sum);
                    }
                    (dst.data as *mut f32).add(t * m + first + r).write(sum);
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;

    /// `legion_dense_i8_quant` of `src/cuda/dense_i8_gemm.cu`.
    #[repr(C)]
    struct Quant {
        x: *const c_void,
        codes: *mut i8,
        scale: *mut f32,
        x_ld: i64,
        bf16: i32,
        k: i32,
        n: i32,
    }

    /// `legion_dense_i8_gemm_part`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Part {
        w: *const i8,
        scale: *const f32,
        m: i64,
    }

    /// `legion_dense_i8_gemm`.
    #[repr(C)]
    struct Gemm {
        part: [Part; MAX_PARTS],
        x: *const i8,
        xscale: *const f32,
        dst: *mut f32,
        parts: i32,
        k: i32,
        m: i32,
        n: i32,
    }

    unsafe extern "C" {
        fn legion_dense_i8_quant_launch(p: *const Quant, stream: *mut c_void) -> i32;
        fn legion_dense_i8_gemm_launch(p: *const Gemm, stream: *mut c_void) -> i32;
    }

    fn done(name: &str, e: i32) -> Result<(), String> {
        match e {
            0 => Ok(()),
            e => Err(format!("{name}: CUDA error {e}")),
        }
    }

    pub(super) unsafe fn quant(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `quantized`, device tensors of the stream's device.
        unsafe {
            let x = &*dst.src[0];
            let p = Quant {
                x: x.data,
                codes: dst.data as *mut i8,
                scale: (dst.data as *mut u8).add((x.ne[0] * x.ne[1]) as usize) as *mut f32,
                x_ld: x.ne[0],
                bf16: (x.type_ == types::BF16) as i32,
                k: x.ne[0] as i32,
                n: x.ne[1] as i32,
            };
            done("dense_i8_quant", legion_dense_i8_quant_launch(&p, stream))
        }
    }

    pub(super) unsafe fn gemm(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        let none = Part {
            w: std::ptr::null(),
            scale: std::ptr::null(),
            m: 0,
        };
        // SAFETY: a node made by `mul_mats`, device tensors of the stream's device.
        unsafe {
            let x = &*dst.src[0];
            let (k, n) = (x.ne[0], dst.ne[1]);
            let mut p = Gemm {
                part: [none; MAX_PARTS],
                x: x.data as *const i8,
                xscale: (x.data as *const u8).add((k * n) as usize) as *const f32,
                dst: dst.data as *mut f32,
                parts: 0,
                k: k as i32,
                m: dst.ne[0] as i32,
                n: n as i32,
            };
            for (w, sc, _) in super::super::parts(dst) {
                p.part[p.parts as usize] = Part {
                    w: w.data as *const i8,
                    scale: sc.data as *const f32,
                    m: w.ne[1],
                };
                p.parts += 1;
            }
            done("dense_i8_gemm", legion_dense_i8_gemm_launch(&p, stream))
        }
    }
}

#[cfg(test)]
mod tests;
