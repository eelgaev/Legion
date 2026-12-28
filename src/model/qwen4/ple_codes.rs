//! The n-gram table's FP8 rows decoded on the GPU (#1375).
//!
//! A big prompt step's rows went to the GPU as F32, dequantized on the host: 100 MiB for 12,288
//! tokens, 5.6 ms on an L40S's link with the GPU waiting, after a gather as large. Where the
//! table is FP8 (E4M3 codes and one scale, the NVFP4 checkpoints) such a step's input holds the
//! codes, and this op makes the same F32 values from them ([`super::ple_row_f32`]'s, through a
//! table of the 256 codes' values).

#[cfg(feature = "cuda")]
use std::ffi::c_void;

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

#[cfg(test)]
mod tests;

/// Fewest tokens of a step whose rows go as codes: smaller ones copy little, and decode steps
/// keep their graph.
pub(super) const MIN_TOKENS: i64 = 256;

static PLE_CODES: ExternalOp = ExternalOp {
    name: "ple_codes",
    cpu: cpu_ple_codes,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_ple_codes),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// The rows `codes` (I8 `[w, n]`, `w` a multiple of 4) as F32: `E4M3[code] * scale`.
pub(super) fn ple_codes<'a>(ctx: &'a Context, codes: Tensor<'a>, scale: f32) -> Tensor<'a> {
    assert!(
        codes.ty() == types::I8 && codes.is_contiguous() && codes.ne()[0] % 4 == 0,
        "ple_codes: shapes"
    );
    ctx.external_with(
        &PLE_CODES,
        types::F32,
        codes.ne(),
        &[codes],
        &[scale.to_bits() as i32],
    )
}

/// Every code's value.
fn lut(dst: &ffi::ggml_tensor) -> [f32; 256] {
    let scale = f32::from_bits(crate::ggml::external_params(dst)[0] as u32);
    std::array::from_fn(|c| super::E4M3[c] * scale)
}

unsafe fn cpu_ple_codes(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    let lut = lut(dst);
    let n = dst.ne.iter().product::<i64>() as usize;
    let per = n.div_ceil(nth);
    let (a, b) = ((ith * per).min(n), ((ith + 1) * per).min(n));
    // SAFETY: a node made by `ple_codes`, host tensors of `n` elements; threads write disjoint
    // ranges.
    unsafe {
        let codes = (*dst.src[0]).data as *const u8;
        let out = dst.data as *mut f32;
        for i in a..b {
            out.add(i).write(lut[*codes.add(i) as usize]);
        }
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_ple_codes(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    unsafe extern "C" {
        fn legion_ple_codes_launch(
            codes: *const c_void,
            out: *mut f32,
            n_codes: i64,
            lut: *const f32,
            stream: *mut c_void,
        ) -> std::ffi::c_int;
    }
    let lut = lut(dst);
    // SAFETY: a node made by `ple_codes`, device tensors of the stream's device; the launch
    // copies the table.
    let e = unsafe {
        legion_ple_codes_launch(
            (*dst.src[0]).data,
            dst.data as *mut f32,
            dst.ne.iter().product(),
            lut.as_ptr(),
            stream,
        )
    };
    match e {
        0 => Ok(()),
        e => Err(format!("ple_codes: CUDA error {e}")),
    }
}
