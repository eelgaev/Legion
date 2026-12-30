//! Q4_K and Q5_K prompt matmuls on a GB10 with ggml-cuda's MMQ bits (#1460), as external ops
//! ([`crate::ggml::ExternalOp`]): the Q4_K sibling of [`crate::model::q40_mm`].
//!
//! ggml-cuda runs a prompt step's matmuls of these types as MMQ, a CTA per 128 x 128 tile that
//! loads a piece of K, waits for it and multiplies. The op (`src/cuda/q4k_mm.cu`) runs 64 x 128 tiles
//! from a two-stage `cp.async` ring, which loads the next piece meanwhile: most of its gain, the
//! same at every step size.
//!
//! ggml also walks all column tiles of one row tile before the next, so every 128 weight rows
//! read the whole quantized input again. At 4096 tokens Muse Glimmer 1.5 30B's is 30 MB (the
//! FFN's down matmul's 92 MB), more than a GB10's L2, and ggml's time per token goes up. The op
//! runs groups of a few column tiles over all the weight's rows ([`group`]). Its input is
//! quantized by a node of its own ([`quantize`]), which every matmul of that input reads, with
//! the RMS norm before it in the same pass ([`quantize_norm`]); an FFN's gate and up matmuls are
//! one kernel that writes the quantization of their SwiGLU for the down matmul
//! ([`mul_mat_swiglu_q`]), so neither the two outputs nor the SwiGLU go through memory as F32.
//!
//! The same bits as ggml's: each output's sums run over the K sub-blocks in ggml's order from 0 in
//! one thread, as in ggml's CTA per tile. From [`MIN_TOKENS`] columns only plans on which ggml runs
//! a CTA per tile are taken ([`takes_shape`]).
//!
//! Large Q4_K weights also take the op at [`MIN_FEW`] to 511 columns where it is faster
//! ([`few_pays`]; the verify steps of several users' drafts,
//! #1514). There the weights' reads are most of the time, so it prefetches them
//! into L2 ahead of the loop, and where ggml's stream-k split cuts a tile into pieces
//! ([`split_ctas`]) it sums the same pieces and adds them in the order of ggml's fixup.
//!
//! Every model's dense matmuls of these sizes take the op in
//! [`Linear::mul_mat`](crate::model::core::linear::Linear::mul_mat) ([`takes`]); the norm and the
//! gate and up pair need the model's graph, which Muse Glimmer's ([`crate::model::muse`]) gives
//! them. `legion serve --q4k-mm-ggml` keeps ggml's MMQ. Q5_K differs from Q4_K only in its block
//! ([`block_bytes`]): ggml's sums and its quantization of the input are the same. The CPU
//! implementations are references for the tests.

use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

use super::q40_mm::{get_col, n_padded, put_col, quant_bytes, zero_pad_cols};
use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

pub mod check;
#[cfg(test)]
mod tests;

/// The quantization of the matmuls' input: of an F32 `x`, or of `mul(rms_norm(x, eps), w)`.
static Q4K_QUANT: ExternalOp = ExternalOp {
    name: "q4k_mm_quant",
    cpu: cpu_quant,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::quant),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// One weight's matmul over a quantized input.
static Q4K_MM: ExternalOp = ExternalOp {
    name: "q4k_mm",
    cpu: cpu_mm,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::mm),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// A gate and an up matmul over one quantized input, their SwiGLU quantized as the down
/// matmul's input.
static Q4K_SWIGLU: ExternalOp = ExternalOp {
    name: "q4k_mm_swiglu",
    cpu: cpu_swiglu,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::swiglu),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Fewest columns of a prompt step: from here on the op takes the plans ggml doesn't split.
pub const MIN_TOKENS: i64 = 512;

/// Fewest columns the op takes at all (#1514): up to 32 a Q4_K weight runs
/// [`crate::model::core::q4k_mmq`]. Below [`MIN_TOKENS`] the pieces ggml splits its tiles into are
/// summed in its fixup's order.
pub const MIN_FEW: i64 = crate::model::core::q4k_mmq::MAX_COLS + 1;

/// Below [`MIN_TOKENS`] only weights of more bytes than a GB10's L2 take the op: smaller ones, read
/// again for every row tile from L2, gain nothing.
const MIN_FEW_BYTES: i64 = 24 << 20;

/// Most columns of one column tile (up to 128) at which a weight whose tiles ggml splits takes the
/// op, which then still beats it if the weight has more rows than columns ([`few_pays`]).
const MAX_SPLIT_COLS: i64 = 96;

/// CTAs an SM runs at a time.
#[cfg(feature = "cuda")]
const CTAS_PER_SM: i64 = 2;

/// Tile columns, and the multiple a weight's rows are of.
const TILE: i64 = 128;

/// Fewest values of a column [`quantize_norm`] takes.
const MIN_NORM: i64 = 1024;

/// Values of a block.
const QK: i64 = 256;

/// Bytes of a block of a weight type the op takes: 16 of scales and mins, Q5_K's 32 of fifth
/// bits, 128 of nibbles.
pub fn block_bytes(ty: ffi::ggml_type) -> Option<usize> {
    match ty {
        types::Q4_K => Some(144),
        types::Q5_K => Some(176),
        _ => None,
    }
}

/// Values of a q8_1 block.
const SUB: usize = 32;

/// Most bytes of quantized input a node takes.
const MAX_QUANT_BYTES: usize = 256 << 20;

/// The matmuls' dynamic shared memory, two stages of half a Q4_K block or a whole Q5_K one: 64
/// rows of its header and codes and, for each of its 4 or 8 sub-blocks of 32 values, 128 columns
/// of 32 quants and 4 rows of 32 scales 36 words apart.
#[cfg(feature = "cuda")]
fn smem_bytes(q5: bool) -> usize {
    let (row, subs) = if q5 { (176, 8) } else { (80, 4) };
    2 * (64 * row + subs * (128 * 32 + 4 * 36 * 4))
}

/// Shared memory of a Q4_K stage in tiles of `cols` columns (below [`MIN_TOKENS`]).
#[cfg(feature = "cuda")]
fn stage_bytes(cols: usize) -> usize {
    64 * 80 + 4 * (cols * 32 + 4 * 36 * 4)
}

/// The quantized input of a group of column tiles that stays in a GB10's 24 MB of L2 beside the
/// weight tiles in flight.
const GROUP_BYTES: usize = 12 << 20;

/// Whether the op runs where it applies.
static ON: AtomicBool = AtomicBool::new(true);

/// Column tiles of a group, for [`check`]: 0, [`group`]'s own.
static GROUP: AtomicI64 = AtomicI64::new(0);

/// Units (256 values) of a row a step below [`MIN_TOKENS`] prefetches into L2 at a time.
#[cfg(feature = "cuda")]
static WINDOW: AtomicI64 = AtomicI64::new(4);

/// The columns a column tile holds of `n`: 128, or below [`MIN_TOKENS`] ggml's tile width, so that
/// no tile spans two of ggml's, which it may split at other places.
fn tile_cols(n: i64) -> i64 {
    if n < MIN_TOKENS {
        crate::model::q8_mmq::tile_width(TILE, n)
    } else {
        TILE
    }
}

/// Column `c`'s place among the padded ones: tiles of 128 that hold `tw` columns each.
fn place(c: usize, tw: i64) -> usize {
    c / tw as usize * TILE as usize + c % tw as usize
}

/// `false` (`legion serve --q4k-mm-ggml`) keeps ggml's MMQ for all (the same output).
pub fn set_q4k_mm(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Column tiles of a raster group for an input of `k` values a column.
pub fn group(k: i64) -> i64 {
    match GROUP.load(Ordering::Relaxed) {
        0 => (GROUP_BYTES / quant_bytes(k, TILE)).max(1) as i64,
        g => g,
    }
}

/// Whether the matmul of the weight `w` over `n` contiguous F32 columns runs on the op: a
/// compute capability 12.1 GPU (GB10) holding `w` in its memory, a shape the op takes ([`fits`]), and
/// ggml's plan a CTA per tile (the types' MMQ configs have Q8_0's row tiles and
/// widest column tile, so the same grids from [`MIN_TOKENS`] columns).
pub fn takes_shape(w: Tensor<'_>, n: i64) -> bool {
    if !(ON.load(Ordering::Relaxed) && cfg!(feature = "cuda")) || w.is_host() || w.is_meta() {
        return false;
    }
    let sms = w
        .cuda_device()
        .map_or(0, |dev| match crate::hw::per_device::cc(dev) {
            Some((12, 1)) => crate::hw::per_device::sm_count(dev) as i64,
            _ => 0,
        });
    // SAFETY: a valid tensor's data pointer (null before allocation).
    let data = unsafe { (*w.raw()).data } as usize;
    sms > 0
        && data != 0
        && data.is_multiple_of(16)
        && fits(w.ty(), w.ne(), w.nb(), n)
        && if n < MIN_TOKENS {
            let [k, rows, ..] = w.ne();
            w.ty() == types::Q4_K && few_pays(k, rows, n, split_ctas_on(k, rows, n, sms) > 0)
        } else {
            !crate::model::q8_mmq::plan(w.ne()[1], w.ne()[0], n, sms).split()
        }
}

/// Whether a Q4_K weight of `rows` rows of `k` values runs on the op over `n` columns, fewer than
/// [`MIN_TOKENS`], if ggml's plan is `split` or not: where it was faster than ggml's MMQ on a
/// GB10 (#1514, Muse Glimmer 1.5 30B's weights). Whole tiles always; split ones where ggml walks
/// the weight for a second column tile, or in few columns if the weight is wide.
fn few_pays(k: i64, rows: i64, n: i64, split: bool) -> bool {
    rows * (k / QK) * 144 > MIN_FEW_BYTES
        && (!split
            // Rows that don't fill ggml's tiles have it cut the columns at other places.
            || rows % TILE == 0 && (n > TILE || n <= MAX_SPLIT_COLS && rows > k))
}

/// ggml's CTAs for `w` over `n` columns where it splits tiles over them, else 0.
fn split_ctas(w: Tensor<'_>, n: i64) -> i64 {
    let sms = w
        .cuda_device()
        .map_or(0, |dev| crate::hw::per_device::sm_count(dev) as i64);
    split_ctas_on(w.ne()[0], w.ne()[1], n, sms)
}

/// [`split_ctas`] of a weight of `rows` rows of `k` values on a GPU with `sms` SMs.
fn split_ctas_on(k: i64, rows: i64, n: i64, sms: i64) -> i64 {
    if n >= MIN_TOKENS || sms == 0 {
        return 0;
    }
    let p = crate::model::q8_mmq::plan(rows, k, n, sms);
    if p.split() { p.ctas } else { 0 }
}

/// Whether ggml's `mul_mat(w, x)` runs on the op ([`mul_mat`]).
pub fn takes(w: Tensor<'_>, x: Tensor<'_>) -> bool {
    block_bytes(w.ty()).is_some() && input_fits(x) && takes_shape(w, x.ne()[1])
}

/// The fewest columns the op takes for a weight of the type `ty`: only Q4_K has kernels below
/// [`MIN_TOKENS`].
pub fn min_cols(ty: ffi::ggml_type) -> i64 {
    if ty == types::Q4_K {
        MIN_FEW
    } else {
        MIN_TOKENS
    }
}

/// [`takes_shape`]'s shapes: a Q4_K or Q5_K weight `[k, rows]` with rows 16 bytes aligned,
/// `rows` a multiple of 128, and `n` columns, [`min_cols`] or more.
pub fn fits(ty: ffi::ggml_type, ne: [i64; 4], nb: [usize; 4], n: i64) -> bool {
    let [k, rows, w2, w3] = ne;
    let Some(block) = block_bytes(ty) else {
        return false;
    };
    dims_fit(k, rows, n)
        && n >= min_cols(ty)
        && (w2, w3) == (1, 1)
        && nb[0] == block
        && nb[1].is_multiple_of(16)
        && nb[1] >= (k / QK) as usize * block
}

/// The sizes [`fits`] takes: a weight of `rows` rows of `k` values times `n` columns.
pub fn dims_fit(k: i64, rows: i64, n: i64) -> bool {
    (1..1 << 24).contains(&k)
        && k % QK == 0
        && (1..1 << 24).contains(&rows)
        && rows % if n < MIN_TOKENS { TILE / 2 } else { TILE } == 0
        && (MIN_FEW..1 << 24).contains(&n)
        && quant_bytes(k, n) <= MAX_QUANT_BYTES
}

/// Whether [`quantize`] takes `x`: F32 `[k, n]` with contiguous columns.
pub fn input_fits(x: Tensor<'_>) -> bool {
    let [k, _, x2, x3] = x.ne();
    x.ty() == types::F32
        && k % QK == 0
        && (x2, x3) == (1, 1)
        && x.nb()[0] == 4
        && x.nb()[1].is_multiple_of(4)
        && !x.is_host()
        && !x.is_meta()
}

/// Whether [`quantize_norm`] takes `mul(rms_norm(x, eps), w)`.
pub fn norm_fits(x: Tensor<'_>, w: Tensor<'_>) -> bool {
    super::q40_mm::norm_fits(x, w) && x.ne()[0] >= MIN_NORM
}

fn quant_node<'a>(ctx: &'a Context, srcs: &[Tensor<'a>], eps: f32) -> Tensor<'a> {
    let [k, n, _, _] = srcs[0].ne();
    assert!(
        k > 0 && k % QK == 0 && n > 0 && quant_bytes(k, n) <= MAX_QUANT_BYTES,
        "q4k_mm_quant: shapes"
    );
    let bytes = quant_bytes(k, n) as i64;
    let params = [eps.to_bits() as i32];
    ctx.external_with(&Q4K_QUANT, types::I8, [bytes, 1, 1, 1], srcs, &params)
}

/// ggml's MMQ quantization of the F32 `x` (`[k, n]`, [`input_fits`]).
pub fn quantize<'a>(ctx: &'a Context, x: Tensor<'a>) -> Tensor<'a> {
    assert!(x.ty() == types::F32 && x.nb()[0] == 4, "q4k_mm_quant: x");
    quant_node(ctx, &[x], 0.0)
}

/// [`quantize`] of ggml's `mul(rms_norm(x, eps), w)` ([`norm_fits`]) in one pass over `x`.
pub fn quantize_norm<'a>(ctx: &'a Context, x: Tensor<'a>, w: Tensor<'a>, eps: f32) -> Tensor<'a> {
    assert!(
        x.ty() == types::F32 && w.ty() == types::F32 && w.ne() == [x.ne()[0], 1, 1, 1],
        "q4k_mm_quant: norm shapes"
    );
    quant_node(ctx, &[x, w], eps)
}

/// What [`quantize`]'s node of a tensor is shared under ([`Context::shared_node`]).
const SHARED: &str = "q4k_mm";

/// `x`'s quantization, made once for all its readers.
pub fn shared<'a>(ctx: &'a Context, x: Tensor<'a>) -> Tensor<'a> {
    ctx.shared_node(x, SHARED, || quantize(ctx, x))
}

/// Makes [`quantize_norm`] of `x` and `w` the [`shared`] quantization of `h`, their
/// `mul(rms_norm(x, eps), w)`.
pub fn share_norm<'a>(ctx: &'a Context, h: Tensor<'a>, x: Tensor<'a>, w: Tensor<'a>, eps: f32) {
    ctx.shared_node(h, SHARED, || quantize_norm(ctx, x, w, eps));
}

/// ggml's `mul_mat(w, x)` ([`takes`]) over `x`'s [`shared`] quantization.
pub fn mul_mat<'a>(ctx: &'a Context, w: Tensor<'a>, x: Tensor<'a>) -> Tensor<'a> {
    mul_mat_q(ctx, w, shared(ctx, x), x.ne()[1])
}

/// `w` over the `n` columns quantized in `xq`: ggml's `mul_mat`, F32 `[rows, n]`.
pub fn mul_mat_q<'a>(ctx: &'a Context, w: Tensor<'a>, xq: Tensor<'a>, n: i64) -> Tensor<'a> {
    let k = w.ne()[0];
    assert!(
        fits(w.ty(), w.ne(), w.nb(), n)
            && xq.ty() == types::I8
            && xq.ne()[0] as usize == quant_bytes(k, n),
        "q4k_mm: shapes"
    );
    mul_mat_as(ctx, w, xq, n, split_ctas(w, n))
}

/// [`mul_mat_q`] in the pieces of a grid of `ctas` CTAs (0: whole tiles).
fn mul_mat_as<'a>(
    ctx: &'a Context,
    w: Tensor<'a>,
    xq: Tensor<'a>,
    n: i64,
    ctas: i64,
) -> Tensor<'a> {
    let ne = [w.ne()[1], n, 1, 1];
    ctx.external_with(&Q4K_MM, types::F32, ne, &[xq, w], &[ctas as i32])
}

/// Whether [`mul_mat_swiglu_q`] takes the weights `gate` and `up` over `n` columns: ggml splits
/// none of their tiles.
pub fn pair_fits(gate: Tensor<'_>, up: Tensor<'_>, n: i64) -> bool {
    split_ctas(gate, n) == 0
        && gate.ty() == up.ty()
        && gate.ne() == up.ne()
        && gate.nb() == up.nb()
        && gate.cuda_device() == up.cuda_device()
        && gate.ne()[1] % QK == 0
}

/// [`quantize`] of ggml's `swiglu_split(gate @ x, up @ x)` over the `n` columns quantized in `xq`,
/// as one kernel ([`pair_fits`]).
pub fn mul_mat_swiglu_q<'a>(
    ctx: &'a Context,
    gate: Tensor<'a>,
    up: Tensor<'a>,
    xq: Tensor<'a>,
    n: i64,
) -> Tensor<'a> {
    let [k, rows, _, _] = gate.ne();
    let bytes = quant_bytes(rows, n);
    assert!(
        fits(gate.ty(), gate.ne(), gate.nb(), n)
            && pair_fits(gate, up, n)
            && xq.ty() == types::I8
            && xq.ne()[0] as usize == quant_bytes(k, n)
            && bytes <= MAX_QUANT_BYTES,
        "q4k_mm_swiglu: shapes"
    );
    let ne = [bytes as i64, 1, 1, 1];
    ctx.external_with(&Q4K_SWIGLU, types::I8, ne, &[xq, gate, up], &[n as i32])
}

/// A column quantized as ggml-cuda's `quantize_mmq_q8_1` does (layout DS4): per 32 values the
/// quants and, as the bits of an F32, the F16 pair (scale, sum).
fn quantize_col(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let (q, d) = super::q40_mm::quantize_col(x);
    let ds = x.chunks(SUB).zip(&d).map(|(v, &d)| {
        let four: Vec<f32> = v.chunks(4).map(|c| c[0] + c[1] + c[2] + c[3]).collect();
        // The GPU's exchange order: values 16 apart, 8, then 4.
        let s = |i: usize| four[i] + four[i + 4];
        let sum = (s(0) + s(2)) + (s(1) + s(3));
        // SAFETY: plain conversions.
        let (d, s) = unsafe { (ffi::ggml_fp32_to_fp16(d), ffi::ggml_fp32_to_fp16(sum)) };
        f32::from_bits(d as u32 | (s as u32) << 16)
    });
    let ds = ds.collect();
    (q, ds)
}

/// [`row_dot`] in ggml's `pieces` of the row's blocks, added in its fixup's order.
fn row_dot_pieces(
    (row, block): (&[u8], usize),
    q: &[i8],
    ds: &[f32],
    pieces: &[(i64, i64)],
) -> f32 {
    let one = |&(s, e): &(i64, i64)| {
        let (s, e) = (s as usize, e as usize);
        let values = s * QK as usize..e * QK as usize;
        row_dot(
            (&row[s * block..e * block], block),
            &q[values],
            &ds[s * 8..e * 8],
        )
    };
    match pieces {
        [] => 0.0,
        [all] => one(all),
        [before @ .., last] => one(last) + before.iter().rev().fold(0.0, |sum, p| sum + one(p)),
    }
}

/// A row (its blocks, and the bytes of one) times a column of [`quantize_col`]: ggml's chain.
fn row_dot((row, block): (&[u8], usize), q: &[i8], ds: &[f32]) -> f32 {
    // SAFETY: plain conversions.
    let (to32, to16) = unsafe {
        (
            |h: u16| ffi::ggml_fp16_to_fp32(h),
            |f: f32| ffi::ggml_fp32_to_fp16(f),
        )
    };
    let mut sum = 0f32;
    for (b, wb) in row.chunks(block).enumerate() {
        let half = |i: usize| to32(u16::from_le_bytes([wb[i], wb[i + 1]]));
        let (d, dmin, sc) = (half(0), half(2), &wb[4..16]);
        let (high, low) = wb[16..].split_at(block - 144);
        for s in 0..8 {
            // The 6-bit scales then mins, eight each: four bytes of low bits with the high
            // two of the other half's in theirs.
            let six = |at: usize| {
                if s < 4 {
                    sc[at + s] & 0x3F
                } else {
                    ((sc[4 + s] >> at) & 0x0F) | ((sc[at + s - 4] >> 6) << 4)
                }
            };
            let da = to32(to16(d * six(0) as f32));
            let ma = to32(to16(-dmin * six(4) as f32));
            let kb = b * 8 + s;
            let c: i32 = (0..SUB)
                .map(|i| {
                    let nib = (low[s / 2 * 32 + i] >> (4 * (s % 2))) & 0xF;
                    let fifth = high.get(i).map_or(0, |b| (b >> s) & 1);
                    (nib | fifth << 4) as i32 * q[kb * SUB + i] as i32
                })
                .sum();
            let bits = ds[kb].to_bits();
            let (db, sb) = (to32(bits as u16), to32((bits >> 16) as u16));
            sum = (da * db).mul_add(c as f32, sum);
            sum = ma.mul_add(sb, sum);
        }
    }
    sum
}

/// Row `r` of `w` and its bytes a block.
unsafe fn weight_row(w: &ffi::ggml_tensor, r: usize) -> (&[u8], usize) {
    let block = w.nb[0];
    let bytes = (w.ne[0] / QK) as usize * block;
    // SAFETY: the caller's: a host weight the op takes, of more than `r` rows.
    let row = unsafe { std::slice::from_raw_parts((w.data as *const u8).add(r * w.nb[1]), bytes) };
    (row, block)
}

/// Zeros in the padding columns this thread writes ([`zero_pad_cols`], with `n`'s [`place`]s).
///
/// # Safety
/// As [`put_col`].
unsafe fn zero_pads(buf: *mut u8, k: usize, n: usize, n_pad: usize, ith: usize, nth: usize) {
    let tw = tile_cols(n as i64);
    if tw == TILE {
        // SAFETY: the caller's.
        return unsafe { zero_pad_cols(buf, k, n, n_pad, ith, nth) };
    }
    let (q, d) = (vec![0i8; k], vec![0f32; k / SUB]);
    let (tile, tw) = (TILE as usize, tw as usize);
    let free = (0..n_pad).filter(|c| c % tile >= tw || c / tile * tw + c % tile >= n);
    for c in free.skip(ith).step_by(nth) {
        // SAFETY: the caller's.
        unsafe { put_col(buf, k, n_pad, c, &q, &d) };
    }
}

unsafe fn cpu_quant(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    let eps = f32::from_bits(crate::ggml::external_params(dst)[0] as u32);
    let out = dst.data as *mut u8;
    // SAFETY: a node made by `quant_node`: host tensors of the shapes it checked.
    unsafe {
        let x = &*dst.src[0];
        let (k, n) = (x.ne[0] as usize, x.ne[1] as usize);
        let n_pad = n_padded(n as i64) as usize;
        for c in (ith..n).step_by(nth) {
            let col = (x.data as *const u8).add(c * x.nb[1]) as *const f32;
            let col = std::slice::from_raw_parts(col, k);
            let (q, d) = if dst.src[1].is_null() {
                quantize_col(col)
            } else {
                let w = std::slice::from_raw_parts((*dst.src[1]).data as *const f32, k);
                let ss = col.iter().fold(0f32, |s, v| v.mul_add(*v, s));
                let scale = 1.0 / (ss / k as f32 + eps).sqrt();
                let v: Vec<f32> = col.iter().zip(w).map(|(x, w)| scale * x * w).collect();
                quantize_col(&v)
            };
            put_col(out, k, n_pad, place(c, tile_cols(n as i64)), &q, &d);
        }
        zero_pads(out, k, n, n_pad, ith, nth);
    }
}

unsafe fn cpu_mm(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat_q`, host tensors.
    unsafe {
        let (xq, w) = (&*dst.src[0], &*dst.src[1]);
        let (k, rows, n) = (w.ne[0] as usize, dst.ne[0] as usize, dst.ne[1] as usize);
        let xb = std::slice::from_raw_parts(xq.data as *const u8, xq.ne[0] as usize);
        let (tw, nb) = (tile_cols(n as i64), k as i64 / QK);
        let ctas = crate::ggml::external_params(dst)[0] as i64;
        let ntx = n_padded(n as i64) / TILE;
        // The pieces of row tile `it` of column tile `jt`.
        let pieces = |it: i64, jt: i64| match ctas {
            0 => vec![(0, nb)],
            _ => {
                let tiles = (rows as i64 + TILE - 1) / TILE * ntx;
                let plan = crate::model::core::q4k_mmq::Plan { tiles, nb, ctas };
                plan.pieces(it * ntx + jt)
            }
        };
        for c in (ith..n).step_by(nth) {
            let (q, d) = get_col(xb, k, n_padded(n as i64) as usize, place(c, tw));
            let mut of = Vec::new();
            for r in 0..rows {
                if r % TILE as usize == 0 {
                    of = pieces(r as i64 / TILE, c as i64 / tw);
                }
                *(dst.data as *mut f32).add(c * rows + r) =
                    row_dot_pieces(weight_row(w, r), &q, &d, &of);
            }
        }
    }
}

unsafe fn cpu_swiglu(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    let n = crate::ggml::external_params(dst)[0] as usize;
    // SAFETY: a node made by `mul_mat_swiglu_q`, host tensors.
    unsafe {
        let (xq, gate, up) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let (k, rows) = (gate.ne[0] as usize, gate.ne[1] as usize);
        let n_pad = n_padded(n as i64) as usize;
        let xb = std::slice::from_raw_parts(xq.data as *const u8, xq.ne[0] as usize);
        for c in (ith..n).step_by(nth) {
            let (q, d) = get_col(xb, k, n_pad, place(c, tile_cols(n as i64)));
            let v: Vec<f32> = (0..rows)
                .map(|r| {
                    let g = row_dot(weight_row(gate, r), &q, &d);
                    g / (1.0 + (-g).exp()) * row_dot(weight_row(up, r), &q, &d)
                })
                .collect();
            let (vq, vd) = quantize_col(&v);
            let at = place(c, tile_cols(n as i64));
            put_col(dst.data as *mut u8, rows, n_pad, at, &vq, &vd);
        }
        zero_pads(dst.data as *mut u8, rows, n, n_pad, ith, nth);
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::{c_int, c_void};
    use std::sync::atomic::{AtomicI8, Ordering};

    use super::*;

    /// `legion_q4k_mm` of `src/cuda/q4k_mm.cu`.
    #[repr(C)]
    struct Params {
        w: *const c_void,
        w2: *const c_void,
        yq: *const c_void,
        yd: *const c_void,
        dst: *mut c_void,
        oq: *mut c_void,
        od: *mut c_void,
        w_nb1: i64,
        dst_ld: i64,
        k: i32,
        n: i32,
        n_pad: i32,
        ntx: i32,
        nty: i32,
        group: i32,
        tw: i32,
        ctas: i32,
        window: i32,
        next: i32,
    }

    /// `legion_q4k_quant` of `src/cuda/q4k_mm.cu`.
    #[repr(C)]
    struct QuantParams {
        x: *const c_void,
        w: *const c_void,
        yq: *mut c_void,
        yd: *mut c_void,
        x_ld: i64,
        eps: f32,
        k: i32,
        n: i32,
        n_pad: i32,
        tw: i32,
    }

    /// `dim3`.
    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    unsafe extern "C" {
        /// The quantization, the norm's, the matmul and the FFN pair of Q4_K weights, then of Q5_K;
        /// below [`MIN_TOKENS`] the matmuls of tiles of 64, 96 and 128 columns, the pairs of 96
        /// and 128.
        static legion_q4k_mm_kernels: [*const c_void; 11];
        fn cudaLaunchKernel(
            func: *const c_void,
            grid: Dim3,
            block: Dim3,
            args: *mut *mut c_void,
            shared: usize,
            stream: *mut c_void,
        ) -> c_int;
        fn cudaGetDevice(device: *mut c_int) -> c_int;
        fn cudaFuncSetAttribute(func: *const c_void, attr: c_int, value: c_int) -> c_int;
        fn cudaGetLastError() -> c_int;
    }

    const FUNC_ATTR_MAX_DYNAMIC_SHARED: c_int = 8;
    const FUNC_ATTR_PREFERRED_SHARED_CARVEOUT: c_int = 9;
    const DEVICES: usize = 64;

    /// The matmuls' shared-memory opt-in on each device: 0 not yet, 1 done, -1 refused.
    static SMEM: [[AtomicI8; 9]; DEVICES] = [const { [const { AtomicI8::new(0) }; 9] }; DEVICES];

    fn kernel(i: usize) -> *const c_void {
        // SAFETY: a constant of src/cuda/q4k_mm.cu.
        unsafe { legion_q4k_mm_kernels[i] }
    }

    fn launch<P>(
        func: *const c_void,
        grid: (i64, i64),
        threads: u32,
        shared: usize,
        p: &mut P,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let grid = Dim3 {
            x: grid.0 as u32,
            y: grid.1 as u32,
            z: 1,
        };
        let block = Dim3 {
            x: threads,
            y: 1,
            z: 1,
        };
        let mut argv = [(p as *mut P).cast::<c_void>()];
        // SAFETY: a kernel of src/cuda/q4k_mm.cu taking the struct `p` is of by value; its
        // pointers are device memory of the stream's device.
        match unsafe { cudaLaunchKernel(func, grid, block, argv.as_mut_ptr(), shared, stream) } {
            0 => Ok(()),
            e => Err(format!("q4k_mm: CUDA error {e}")),
        }
    }

    /// Launches the matmul (or the `pair`) of weights of `block`-byte blocks with its shared memory.
    fn gemm(block: usize, pair: bool, p: &mut Params, stream: *mut c_void) -> Result<(), String> {
        let q5 = block == 176;
        let few = (p.n as i64) < MIN_TOKENS;
        // The narrowest tile that holds the columns of a column tile.
        let cols = p.n.min(p.tw);
        let (shared, i) = match cols {
            _ if !few => (smem_bytes(q5), usize::from(pair) + 2 * usize::from(q5)),
            ..=64 if !pair => (3 * stage_bytes(64), 4),
            ..=96 => (2 * stage_bytes(96), if pair { 7 } else { 5 }),
            _ => (2 * stage_bytes(128), if pair { 8 } else { 6 }),
        };
        let mut dev: c_int = 0;
        // SAFETY: a plain query.
        if unsafe { cudaGetDevice(&mut dev) } != 0 || !(0..DEVICES as c_int).contains(&dev) {
            return Err("q4k_mm: no current device".into());
        }
        let func = kernel(2 + i);
        let slot = &SMEM[dev as usize][i];
        if slot.load(Ordering::Relaxed) == 0 {
            let bytes = shared as c_int;
            // SAFETY: a matmul of src/cuda/q4k_mm.cu and its shared memory; the carveout is a hint.
            let ok = unsafe {
                let ok = cudaFuncSetAttribute(func, FUNC_ATTR_MAX_DYNAMIC_SHARED, bytes) == 0;
                if !ok || cudaFuncSetAttribute(func, FUNC_ATTR_PREFERRED_SHARED_CARVEOUT, 100) != 0
                {
                    cudaGetLastError();
                }
                ok
            };
            slot.store(if ok { 1 } else { -1 }, Ordering::Relaxed);
        }
        if slot.load(Ordering::Relaxed) < 0 {
            return Err(format!("q4k_mm: {shared} bytes of shared memory"));
        }
        let grid = (p.ntx as i64 * p.nty as i64, 1);
        if few {
            // ggml's grid (a CTA per tile where it splits none), the L2 window, and the CTAs in
            // flight.
            let ggml_rows = if pair { 4 } else { 2 };
            if p.ctas == 0 {
                p.ctas = (p.nty + ggml_rows - 1) / ggml_rows * p.ntx;
            }
            p.window = WINDOW.load(Ordering::Relaxed) as i32;
            p.next = CTAS_PER_SM as i32 * crate::hw::per_device::sm_count(dev as usize) as i32;
        }
        launch(func, grid, 128, shared, p, stream)
    }

    /// The quants and the scales of a quantization of `k` x `n` at `data`.
    fn parts(data: *mut c_void, k: i64, n: i64) -> Result<[*mut c_void; 2], String> {
        if !(data as usize).is_multiple_of(16) {
            return Err("q4k_mm: quantized values not 16-byte aligned".into());
        }
        let quants = quant_bytes(k, n) / 36 * 32;
        Ok([data, data.wrapping_byte_add(quants)])
    }

    pub(super) unsafe fn quant(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `quant_node`: device tensors of the shapes it checked.
        unsafe {
            let x = &*dst.src[0];
            let (k, n) = (x.ne[0], x.ne[1]);
            let norm = !dst.src[1].is_null();
            let [yq, yd] = parts(dst.data, k, n)?;
            let mut p = QuantParams {
                x: x.data,
                w: if norm {
                    (*dst.src[1]).data
                } else {
                    std::ptr::null()
                },
                yq,
                yd,
                x_ld: (x.nb[1] / 4) as i64,
                eps: f32::from_bits(crate::ggml::external_params(dst)[0] as u32),
                k: k as i32,
                n: n as i32,
                n_pad: n_padded(n) as i32,
                tw: tile_cols(n) as i32,
            };
            if norm {
                launch(kernel(1), (n, 1), 256, 0, &mut p, stream)
            } else {
                launch(kernel(0), (n, k / QK), 64, 0, &mut p, stream)
            }
        }
    }

    pub(super) unsafe fn mm(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: a node made by `mul_mat_q`: device tensors of the shapes it checked.
        unsafe {
            let (xq, w) = (&*dst.src[0], &*dst.src[1]);
            let (k, rows, n) = (w.ne[0], w.ne[1], dst.ne[1]);
            let [yq, yd] = parts(xq.data, k, n)?;
            let mut p = Params {
                w: w.data,
                w2: std::ptr::null(),
                yq,
                yd,
                dst: dst.data,
                oq: std::ptr::null_mut(),
                od: std::ptr::null_mut(),
                w_nb1: w.nb[1] as i64,
                dst_ld: (dst.nb[1] / 4) as i64,
                k: k as i32,
                n: n as i32,
                n_pad: n_padded(n) as i32,
                ntx: (n_padded(n) / TILE) as i32,
                nty: (rows / 64) as i32,
                group: group(k) as i32,
                tw: tile_cols(n) as i32,
                ctas: crate::ggml::external_params(dst)[0],
                window: 0,
                next: 0,
            };
            gemm(w.nb[0], false, &mut p, stream)
        }
    }

    pub(super) unsafe fn swiglu(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        let n = crate::ggml::external_params(dst)[0] as i64;
        // SAFETY: a node made by `mul_mat_swiglu_q`: device tensors of the shapes it checked.
        unsafe {
            let (xq, gate, up) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
            let (k, rows) = (gate.ne[0], gate.ne[1]);
            let [yq, yd] = parts(xq.data, k, n)?;
            let [oq, od] = parts(dst.data, rows, n)?;
            let mut p = Params {
                w: gate.data,
                w2: up.data,
                yq,
                yd,
                dst: std::ptr::null_mut(),
                oq,
                od,
                w_nb1: gate.nb[1] as i64,
                dst_ld: 0,
                k: k as i32,
                n: n as i32,
                n_pad: n_padded(n) as i32,
                ntx: (n_padded(n) / TILE) as i32,
                nty: (rows / 32) as i32,
                group: group(k) as i32,
                tw: tile_cols(n) as i32,
                ctas: 0,
                window: 0,
                next: 0,
            };
            gemm(gate.nb[0], true, &mut p, stream)
        }
    }
}
