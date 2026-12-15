//! `legion serve --hc-down-fp8` (#1392): the hyper-connection mixer's down matmul of a Basalt
//! pack's prompt steps on FP8 tensor cores, from the pack's own FP8 down matrices, as Basalt
//! runs it (jesdga95/basalt, MIT: its `hc_read_kernel<F8>` writes an FP8 E4M3 image of the
//! normed streams with one scale per token, `amax / 448`, and `fp8_a8_tma_mma_kernel` multiplies
//! it by the pack's FP8 `hc_fp8` weights).
//!
//! Without it, the pack's `hc_fp8` matrices load as BF16 (code times row scale, rounded once)
//! and prompt steps with BF16 streams (`--hc-bf16`) run [`super::hc_down::mul_mat`], an exact
//! BF16 GEMM that rebuilds `xn` from the streams. With it, the loader also maps the down
//! matrices' E4M3 codes as stored (`I8 [k, rank]`, in place) and their row scales widened to F32
//! (exact) under [`names`]; the norm writes `xn`'s FP8 image in the place of the BF16 `xn` it
//! does not write ([`super::hc_norm::hc_post_norm_b16_fp8`]) and the down matmul is Legion's
//! W8A8 GEMM with per-token activation scales ([`crate::model::fp8::mul_mat_a8_dynamic`]): each
//! output `(w_r · xq_t) · (s_t · ws_r)`, with the weights' exact values (no BF16 rounding of
//! code times scale) and `xn` rounded to E4M3. Output-moving, so opt-in; the default loads
//! nothing more and keeps every bit. The BF16 copies stay loaded (the other steps, decode and
//! the up-mix read them): the codes and scales add ~0.16 GiB of VRAM on Qwen4-35B-A3B.
//!
//! Taken where [`super::hc_down::takes`] takes the step (a GB10-class GPU, 2,048 or more tokens,
//! BF16 streams), the GPU has E4M3 tensor cores ([`crate::model::fp8::fp8_mma`]) and the layer
//! has the codes ([`fits`]).

use crate::ggml::{Context, Tensor, types};

/// The names the loader gives the FP8 codes and the F32 row scales of the down matrix `name`
/// (`<base>.weight`): `<base>.hcf8.weight` and `<base>.hcf8.scale`. Not
/// [`crate::hf::dense_fp8::copy_names`]': those copies are read by decode steps' mixer op
/// (`--hc-fp8`), these by prompt steps only.
pub fn names(name: &str) -> (String, String) {
    let base = name.strip_suffix(".weight").unwrap_or(name);
    (format!("{base}.hcf8.weight"), format!("{base}.hcf8.scale"))
}

/// Whether `name` is a mixer's down matrix whose FP8 codes the loader maps with
/// `--hc-down-fp8`: a layer's attention or FFN mixer (`blk.<il>.hc_attn_down.weight`,
/// `blk.<il>.hc_ffn_down.weight`) or the final one (`output_hc_down.weight`).
pub fn takes_name(name: &str) -> bool {
    name == "output_hc_down.weight"
        || name.strip_prefix("blk.").is_some_and(|r| {
            r.split_once('.').is_some_and(|(il, rest)| {
                !il.is_empty()
                    && il.bytes().all(|c| c.is_ascii_digit())
                    && matches!(rest, "hc_attn_down.weight" | "hc_ffn_down.weight")
            })
        })
}

/// Whether the FP8 down matmul takes the codes `codes` (I8 `[k, rank]`) with row scales
/// `scale` (F32, `rank` values) for `n` tokens of `k` values: the shapes, `k` a multiple of 64
/// (the W8A8 GEMM's), contiguous tensors in one GPU's memory, more than 64 tokens (the
/// large-batch GEMM) and E4M3 tensor cores.
pub fn fits(codes: Tensor<'_>, scale: Tensor<'_>, k: i64, n: i64) -> bool {
    let [ck, rank, c2, c3] = codes.ne();
    codes.ty() == types::I8
        && scale.ty() == types::F32
        && ck == k
        && k % 64 == 0
        && [c2, c3] == [1, 1]
        && rank > 0
        && scale.elements() as i64 == rank
        && codes.is_contiguous()
        && scale.is_contiguous()
        && !codes.is_host()
        && !scale.is_host()
        && !codes.is_meta()
        && n > 64
        && crate::model::fp8::fp8_mma()
}

/// `lo = down @ xn` (F32 `[rank, n]`) from `xn`'s FP8 image `xq` (from
/// [`super::hc_norm::hc_post_norm_b16_fp8`], `k` values a token, `n` tokens) and the down
/// matrix's codes and row scales. Needs [`fits`].
pub fn mul_mat<'a>(
    ctx: &'a Context,
    (codes, scale): (Tensor<'a>, Tensor<'a>),
    xq: Tensor<'a>,
    k: i64,
    n: i64,
) -> Tensor<'a> {
    crate::model::fp8::mul_mat_a8_dynamic(ctx, codes, xq, [k, n, 1, 1], Some(scale))
}

#[cfg(test)]
mod tests;
