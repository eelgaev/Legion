//! BF16 weights packed losslessly to 12 bits a value, and the matmuls of 1 to 16 tokens that read
//! them (#1422).
//!
//! A trained matrix's BF16 exponents carry ~2.6 bits of information (DFloat11, arXiv
//! 2504.11651, Huffman-codes them). Here every value takes a fixed 12 bits: its sign and
//! mantissa byte as it is, and a 4-bit code, the exponent less the row's lowest one. A value
//! whose exponent does not fit a row's 15 has code 15, and its byte is the value's index in the
//! row's list of exceptions (the 16 bits as they are). So each value sits at a known place and
//! comes back bit for bit, zeros and subnormals too.
//!
//! A one-token step is bound by reading its weights, and reads 3/4 of the bytes here. The kernel
//! (`src/cuda/bf16_pack.cu`) does ggml-cuda's `mul_mat_vec_f` arithmetic in its order, so every
//! output has its bits. Steps of 2 to 16 tokens (MTP verify steps, a few users) read the same
//! bytes, once for all their tokens, with the bits of its `mul_mat_f` ([`mul_mats`],
//! `src/cuda/sm80/bf16_pack_mm.cuh`).
//!
//! The packed bytes ([`pack`]): the row headers (`u32` each: the lowest exponent, and from bit 8
//! the row's first exception), padded to 128 bytes; per row `k` sign-and-mantissa bytes, then
//! `k / 2` bytes of codes; the exceptions (`u16` each). Both row parts are ordered by the thread
//! that reads them ([`place`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ggml::{BufferType, Context, ExternalOp, Tensor, external_params, ffi, types};
use crate::model::dense_mv;

#[doc(hidden)]
pub mod bench;
#[cfg(test)]
mod tests;

static BF16_PACK: ExternalOp = ExternalOp {
    name: "bf16_pack",
    cpu: cpu_bf16_pack,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_bf16_pack),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static BF16_PACK_MM: ExternalOp = ExternalOp {
    name: "bf16_pack_mm",
    cpu: cpu_bf16_pack_mm,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_bf16_pack_mm),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Exponents a row's codes cover; code 15 is an exception.
const SPAN: usize = 15;
/// Exceptions a row can have (their index is a byte).
const MAX_ROW_EXCEPTIONS: usize = 256;

/// The row lengths the kernel is built for: powers of two (Qwen4-35B-A3B), and those of
/// Qwen3.8-Flash-Next (320, 640, 2560, 6144, 10240) and Gemma 4 31B (5376, 8192, 16384).
pub const ROW_LENGTHS: [usize; 13] = [
    256, 320, 512, 640, 1024, 2048, 2560, 4096, 5376, 6144, 8192, 10240, 16384,
];

/// The block size of ggml-cuda's `mul_mat_vec_f` for rows of `k` values: the smallest multiple
/// of 32 up to 256 with the fewest pairs of values a thread.
fn block_size(k: usize) -> usize {
    (1..=8)
        .map(|w| w * 32)
        .min_by_key(|bs| (k / 2).div_ceil(*bs))
        .expect("not empty")
}

/// Where value `c` of a row of `k` is stored: its position among the row's bytes and among its
/// codes. A thread reads pairs of values `block_size` pairs apart: four of them at once while it
/// has as many, then two, then one; the pairs of a last round that not every thread has a part
/// in come one by one.
fn place(k: usize, c: usize) -> usize {
    let bs = block_size(k);
    let full = k / 2 / bs;
    let pair = c / 2;
    let (tid, iter) = (pair % bs, pair / bs);
    // The first round of the group `iter` is read in, and the group's rounds.
    let (first, g) = match iter {
        i if i < full / 4 * 4 => (i / 4 * 4, 4),
        i if i < full / 2 * 2 => (full / 4 * 4, 2),
        i => (i, 1),
    };
    ((first * bs + tid * g) + iter - first) * 2 + c % 2
}

/// Bytes of the row headers before the rows.
fn header_bytes(rows: usize) -> usize {
    (rows * 4).next_multiple_of(128)
}

/// Bytes of the headers and rows, before the exceptions.
fn fixed_bytes(k: usize, rows: usize) -> usize {
    header_bytes(rows) + rows * (k + k / 2)
}

/// The packed form of a `[k, rows]` BF16 matrix (`w`: its values, row by row), or `None` when it
/// does not fit: a row length the kernel is not built for, or too many exceptions.
pub fn pack(k: usize, w: &[u16]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    pack_into(k, w, &mut out)?;
    Some(out)
}

/// [`pack`] into `out`, whose old contents go and whose memory is used again.
fn pack_into(k: usize, w: &[u16], out: &mut Vec<u8>) -> Option<()> {
    if !ROW_LENGTHS.contains(&k) || w.is_empty() || !w.len().is_multiple_of(k) {
        return None;
    }
    let rows = w.len() / k;
    let head = header_bytes(rows);
    let places: Vec<usize> = (0..k).map(|c| place(k, c)).collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = rows.div_ceil(threads);
    out.clear();
    out.resize(fixed_bytes(k, rows), 0);
    let (heads, body) = out.split_at_mut(head);
    // Each thread's rows: the lowest exponents and exception counts, and the exceptions.
    let parts: Vec<Option<(Vec<(u8, usize)>, Vec<u16>)>> = std::thread::scope(|s| {
        let jobs: Vec<_> = w
            .chunks(per * k)
            .zip(body.chunks_mut(per * (k + k / 2)))
            .map(|(w, body)| {
                let places = &places;
                s.spawn(move || {
                    let mut exc = Vec::new();
                    let mut heads = Vec::new();
                    for (row, out) in w.chunks(k).zip(body.chunks_mut(k + k / 2)) {
                        let (base, n) = pack_row(row, places, out, &mut exc)?;
                        heads.push((base, n));
                    }
                    Some((heads, exc))
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap()).collect()
    });
    let mut exc = Vec::new();
    let mut slots = heads.chunks_exact_mut(4);
    for part in parts {
        let (rows, e) = part?;
        let mut first = exc.len();
        for (base, n) in rows {
            if first >> 24 != 0 {
                return None;
            }
            slots
                .next()?
                .copy_from_slice(&(u32::from(base) | (first as u32) << 8).to_le_bytes());
            first += n;
        }
        exc.extend(e);
    }
    out.extend(exc.iter().flat_map(|v| v.to_le_bytes()));
    out.resize(out.len().next_multiple_of(4), 0);
    Some(())
}

/// Packs one row into `out` (its bytes, then its codes), its exceptions appended to `exc`: the
/// row's lowest exponent and how many exceptions it has.
fn pack_row(
    row: &[u16],
    places: &[usize],
    out: &mut [u8],
    exc: &mut Vec<u16>,
) -> Option<(u8, usize)> {
    let mut hist = [0usize; 256];
    for v in row {
        hist[usize::from(v >> 7 & 255)] += 1;
    }
    // The window of SPAN exponents that holds the most values.
    let mut sum: usize = hist[..SPAN].iter().sum();
    let (mut base, mut best) = (0, sum);
    for b in 1..=256 - SPAN {
        sum = sum + hist[b + SPAN - 1] - hist[b - 1];
        if sum > best {
            (base, best) = (b, sum);
        }
    }
    let n = row.len() - best;
    if n > MAX_ROW_EXCEPTIONS {
        return None;
    }
    let (bytes, codes) = out.split_at_mut(row.len());
    codes.fill(0);
    let mut i = 0;
    for (&v, &p) in row.iter().zip(places) {
        let e = usize::from(v >> 7 & 255).wrapping_sub(base);
        let (byte, code) = if e < SPAN {
            ((v >> 8 & 0x80 | v & 0x7f) as u8, e as u8)
        } else {
            exc.push(v);
            i += 1;
            ((i - 1) as u8, SPAN as u8)
        };
        bytes[p] = byte;
        codes[p / 2] |= code << (4 * (p % 2));
    }
    Some((base as u8, n))
}

/// Value `c` of row `r` of the packed `[k, rows]` matrix `p`: the BF16 bits that were packed.
fn value(p: &[u8], k: usize, rows: usize, r: usize, c: usize) -> u16 {
    let head = u32::from_le_bytes(p[r * 4..r * 4 + 4].try_into().unwrap());
    let row = &p[header_bytes(rows) + r * (k + k / 2)..];
    let at = place(k, c);
    let byte = u16::from(row[at]);
    let code = u16::from(row[k + at / 2] >> (4 * (at % 2)) & 15);
    if usize::from(code) == SPAN {
        let i = fixed_bytes(k, rows) + ((head >> 8) as usize + usize::from(byte)) * 2;
        return u16::from_le_bytes([p[i], p[i + 1]]);
    }
    (byte & 0x80) << 8 | ((head & 255) as u16 + code) << 7 | byte & 0x7f
}

/// The values of the packed `[k, rows]` matrix `p`, row by row.
pub fn unpack(p: &[u8], k: usize, rows: usize) -> Vec<u16> {
    (0..rows * k)
        .map(|i| value(p, k, rows, i / k, i % k))
        .collect()
}

/// Whether models loaded from now on get packed copies ([`set_bf16_pack`]).
static ON: AtomicBool = AtomicBool::new(false);

/// Whether models loaded from now on keep a packed copy of their large BF16 weights beside the
/// plain ones, for steps of 1 to 16 tokens (`legion serve --bf16-pack`; off by default: the copies take
/// 3/4 of the weights' bytes more).
pub fn set_bf16_pack(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// See [`set_bf16_pack`].
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Smaller weights keep ggml's matvec: one of 2-3 MiB ran 0-10% faster packed on a GB10 by
/// itself, and in a step ggml fuses a shared expert's gate and up with their SwiGLU and the
/// routers have a kernel of their own.
const MIN_BYTES: usize = 4 << 20;

/// Row lengths steps of 2 to 16 tokens read packed; the others' copies serve one-token steps. A
/// hyper-connection mixer's way down (256 rows of 8,192) is 16 CTAs there, which wait on each
/// load: no faster packed when it runs alone, and slower in a step.
const MM_ROW_LENGTHS: [usize; 5] = [256, 512, 1024, 2048, 4096];

/// Row lengths the kernel for 2 to 16 tokens is built for: [`MM_ROW_LENGTHS`], and 8,192 for
/// tests and the bench.
fn mm_built_for(k: usize) -> bool {
    k == 8192 || MM_ROW_LENGTHS.contains(&k)
}

/// Whether the weight `w` may get a packed copy: a contiguous BF16 matrix in a GPU's memory
/// with rows the kernel takes, of at least [`MIN_BYTES`].
fn candidate(w: Tensor<'_>) -> bool {
    let [k, rows, w2, w3] = w.ne();
    w.ty() == types::BF16
        && ROW_LENGTHS.contains(&(k as usize))
        && rows % 2 == 0
        && w2 == 1
        && w3 == 1
        && w.nbytes() >= MIN_BYTES
        && w.is_contiguous()
        && !w.is_host()
        && !w.is_meta()
        // Not a view: one of a weight's first rows has its address.
        // SAFETY: a live tensor; reads a field.
        && unsafe { (*w.raw()).view_src.is_null() }
}

/// The rows a CTA computes for rows of `k` values: the faster of 1 and 2 on a GB10.
fn rows_per_cta(k: usize) -> i32 {
    if k <= 512 || k == 10240 { 2 } else { 1 }
}

/// The address of `t`'s bytes.
fn addr(t: Tensor<'_>) -> usize {
    // SAFETY: a live tensor; reads a field.
    unsafe { (*t.raw()).data as usize }
}

/// The packed copies of a model's weights, each beside its weight (same buffer type), by the
/// weight's address.
pub(super) struct Packs {
    copies: HashMap<usize, Context>,
}

/// The name of the one tensor of a copy's context.
const COPY: &str = "bf16_pack";

impl Packs {
    /// Packs every weight of `ws` that is a [`candidate`] and fits; `None` if none does. A
    /// weight whose copy cannot be allocated keeps its BF16 reads.
    pub(super) fn build<'w>(ws: impl Iterator<Item = Tensor<'w>>) -> Option<Self> {
        let mut copies = HashMap::new();
        let (mut plain, mut packed) = (0, 0);
        let ws: Vec<_> = ws.filter(|w| candidate(*w)).collect();
        // One set of host buffers for all the weights: Linux keeps the pages of buffers freed one
        // by one in per-CPU lists (2 GiB here) that MemAvailable, and so the KV sizing, does not
        // count.
        let largest = ws.iter().map(|w| w.nbytes()).max().unwrap_or(0);
        let (mut bytes, mut p) = (Vec::with_capacity(largest), Vec::with_capacity(largest));
        let mut values: Vec<u16> = Vec::with_capacity(largest / 2);
        for w in ws {
            w.bytes_into(&mut bytes);
            values.clear();
            values.extend((bytes.chunks_exact(2)).map(|v| u16::from_le_bytes([v[0], v[1]])));
            if pack_into(w.ne()[0] as usize, &values, &mut p).is_none() {
                tracing::debug!(tensor = %w.name(), "BF16 pack: too many exceptions, not packed");
                continue;
            }
            // SAFETY: an allocated weight's buffer; reads its type.
            let buft = unsafe {
                std::ptr::NonNull::new(ffi::ggml_backend_buffer_get_type((*w.raw()).buffer))
                    .map(BufferType)
            };
            let Some(buft) = buft else { continue };
            let ctx = Context::new(1, 0);
            ctx.new_tensor(types::I32, &[p.len() as i64 / 4])
                .named(COPY);
            if let Err(e) = ctx.alloc_tensors(buft) {
                tracing::warn!(tensor = %w.name(), "BF16 pack: {e}; the rest is read as BF16");
                break;
            }
            ctx.tensor(COPY).expect("created above").set_bytes(&p);
            plain += w.nbytes();
            packed += p.len();
            copies.insert(addr(w), ctx);
        }
        if copies.is_empty() {
            return None;
        }
        tracing::info!(
            weights = copies.len(),
            plain_mb = plain / 1_000_000,
            packed_mb = packed / 1_000_000,
            "--bf16-pack: steps of 1 to 16 tokens read packed copies"
        );
        Some(Self { copies })
    }

    /// `w @ x` from `w`'s packed copy with ggml's bits, where it has one and `x` is one token's
    /// row; `None`: run the plain weight.
    pub(super) fn mul_mat<'a>(
        &'a self,
        ctx: &'a Context,
        w: Tensor<'a>,
        x: Tensor<'a>,
    ) -> Option<Tensor<'a>> {
        let k = w.ne()[0];
        if x.ne() != [k, 1, 1, 1] || x.ty() != types::F32 || x.nb()[0] != 4 {
            return None;
        }
        let p = self.copy(w)?;
        let rows = w.ne()[1] as usize;
        Some(mul_mat(ctx, p, rows, x, rows_per_cta(k as usize)))
    }

    /// `w @ x` for each of `ws` in a step of 2 to 16 tokens, with the bits of ggml's `mul_mat_f`
    /// ([`dense_mv::mul_mat`]'s): those with a packed copy from it, in one launch, the rest
    /// together from the plain weights. `None` where none has a copy, one is no weight
    /// [`dense_mv::fits`] takes with `x`, or the rows are none of [`MM_ROW_LENGTHS`]:
    /// run the plain weights.
    pub(super) fn mul_mats<'a>(
        &'a self,
        ctx: &'a Context,
        ws: &[Tensor<'a>],
        x: Tensor<'a>,
    ) -> Option<Vec<Tensor<'a>>> {
        let fits = |w: Tensor<'_>| w.ty() == types::BF16 && dense_mv::fits(w, x);
        if !MM_ROW_LENGTHS.contains(&(x.ne()[0] as usize))
            || ws.len() > dense_mv::MAX_WEIGHTS
            || !ws.iter().all(|&w| fits(w))
        {
            return None;
        }
        let copies: Vec<_> = ws.iter().map(|&w| self.copy(w)).collect();
        let packed: Vec<_> = (ws.iter().zip(&copies))
            .filter_map(|(w, p)| Some(((*p)?, w.ne()[1] as usize)))
            .collect();
        if packed.is_empty() {
            return None;
        }
        let plain: Vec<_> = (ws.iter().zip(&copies))
            .filter(|(_, p)| p.is_none())
            .map(|(&w, _)| w)
            .collect();
        let mut packed = mul_mats(ctx, &packed, x).into_iter();
        let mut plain = match plain[..] {
            [] => vec![],
            _ => dense_mv::mul_mat(ctx, &plain, x),
        }
        .into_iter();
        copies
            .iter()
            .map(|p| {
                if p.is_some() {
                    packed.next()
                } else {
                    plain.next()
                }
            })
            .collect()
    }

    /// Whether every weight of `ws` has a packed copy that steps of 2 to 16 tokens read.
    pub(super) fn has_copies(&self, ws: &[Tensor<'_>]) -> bool {
        (ws.iter())
            .all(|&w| MM_ROW_LENGTHS.contains(&(w.ne()[0] as usize)) && self.copy(w).is_some())
    }

    /// The packed copy of the weight `w`.
    fn copy(&self, w: Tensor<'_>) -> Option<Tensor<'_>> {
        if !candidate(w) {
            return None;
        }
        self.copies.get(&addr(w))?.tensor(COPY)
    }

    /// The copies (for counting what graphs read of the weights).
    pub(super) fn tensors(&self) -> impl Iterator<Item = Tensor<'_>> + '_ {
        self.copies.values().filter_map(|c| c.tensor(COPY))
    }
}

/// Whether the current GPU runs the op: compute capability 9.0 or newer (false without CUDA).
pub fn device_supported() -> bool {
    #[cfg(feature = "cuda")]
    {
        unsafe extern "C" {
            fn legion_bf16_pack_supported() -> i32;
        }
        // SAFETY: queries the current device.
        unsafe { legion_bf16_pack_supported() != 0 }
    }
    #[cfg(not(feature = "cuda"))]
    false
}

/// `w @ x` for the packed form `p` (an I32 tensor of [`pack`]'s bytes) of a `[k, rows]` weight
/// and one token's F32 `x`: F32 `[rows, 1]`. `rpc`: rows a CTA computes (1 or 2, a divisor
/// of `rows`; the same bits).
pub fn mul_mat<'a>(
    ctx: &'a Context,
    p: Tensor<'a>,
    rows: usize,
    x: Tensor<'a>,
    rpc: i32,
) -> Tensor<'a> {
    let k = x.ne()[0] as usize;
    assert!(
        ROW_LENGTHS.contains(&k)
            && x.ne()[1..] == [1, 1, 1]
            && x.ty() == types::F32
            && p.ty() == types::I32
            && p.nbytes() >= fixed_bytes(k, rows),
        "bf16_pack: shapes"
    );
    ctx.external_with(
        &BF16_PACK,
        types::F32,
        [rows as i64, 1, 1, 1],
        &[x, p],
        &[rpc],
    )
}

/// `w @ x` for each packed weight `(its bytes, its rows)` of `ps` (1 to
/// [`dense_mv::MAX_WEIGHTS`]) and an F32 `x` of 2 to 16 tokens in one op, with the bits of ggml's
/// `mul_mat_f`: F32 `[rows, n]` each, contiguous.
pub fn mul_mats<'a>(
    ctx: &'a Context,
    ps: &[(Tensor<'a>, usize)],
    x: Tensor<'a>,
) -> Vec<Tensor<'a>> {
    let n = x.ne()[1];
    let total: usize = ps.iter().map(|p| p.1).sum();
    if let &[(_, rows)] = ps {
        return vec![mm_node(ctx, ps, x, [rows as i64, n, 1, 1])];
    }
    let node = mm_node(ctx, ps, x, [total as i64 * n, 1, 1, 1]);
    let mut off = 0;
    ps.iter()
        .map(|&(_, rows)| {
            let v = ctx.view_2d(node, [rows as i64, n], rows * 4, off);
            off += rows * n as usize * 4;
            v
        })
        .collect()
}

fn mm_node<'a>(
    ctx: &'a Context,
    ps: &[(Tensor<'a>, usize)],
    x: Tensor<'a>,
    ne: [i64; 4],
) -> Tensor<'a> {
    let k = x.ne()[0] as usize;
    assert!(
        (1..=dense_mv::MAX_WEIGHTS).contains(&ps.len())
            && mm_built_for(k)
            && (2..=dense_mv::MAX_TOKENS).contains(&x.ne()[1])
            && x.ne()[2..] == [1, 1]
            && x.ty() == types::F32
            && x.nb()[0] == 4
            && x.nb()[1] % 8 == 0
            && ps.iter().all(|&(p, rows)| {
                rows % 16 == 0 && p.ty() == types::I32 && p.nbytes() >= fixed_bytes(k, rows)
            }),
        "bf16_pack_mm: shapes"
    );
    let rows: Vec<i32> = ps.iter().map(|p| p.1 as i32).collect();
    let mut args = vec![x];
    args.extend(ps.iter().map(|p| p.0));
    ctx.external_with(&BF16_PACK_MM, types::F32, ne, &args, &rows)
}

/// The rows of each weight of a [`BF16_PACK_MM`] node.
fn mm_rows(dst: &ffi::ggml_tensor) -> Vec<usize> {
    let p = &external_params(dst)[..dense_mv::MAX_WEIGHTS];
    let rows = p.iter().take_while(|&&r| r != 0);
    rows.map(|&r| r as usize).collect()
}

unsafe fn cpu_bf16_pack_mm(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mm_node`, contiguous host weights and results.
    unsafe {
        let x = &*dst.src[0];
        let (k, n) = (x.ne[0] as usize, x.ne[1] as usize);
        let weights = mm_rows(dst);
        let mut out = dst.data as *mut f32;
        for (i, &rows) in weights.iter().enumerate() {
            let w = &*dst.src[1 + i];
            let p = std::slice::from_raw_parts(w.data as *const u8, w.ne[0] as usize * 4);
            for r in (ith..rows).step_by(nth) {
                for t in 0..n {
                    let col = (x.data as *const u8).add(t * x.nb[1]) as *const f32;
                    let mut s = 0f32;
                    for c in 0..k {
                        s += f32::from_bits(u32::from(value(p, k, rows, r, c)) << 16) * *col.add(c);
                    }
                    *out.add(t * rows + r) = s;
                }
            }
            out = out.add(rows * n);
        }
    }
}

unsafe fn cpu_bf16_pack(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `mul_mat`, contiguous host tensors.
    unsafe {
        let (x, w) = (&*dst.src[0], &*dst.src[1]);
        let (k, rows) = (x.ne[0] as usize, dst.ne[0] as usize);
        let p = std::slice::from_raw_parts(w.data as *const u8, w.ne[0] as usize * 4);
        let x = std::slice::from_raw_parts(x.data as *const f32, k);
        for r in (ith..rows).step_by(nth) {
            let mut s = 0f32;
            for (c, x) in x.iter().enumerate() {
                s += f32::from_bits(u32::from(value(p, k, rows, r, c)) << 16) * x;
            }
            *(dst.data as *mut f32).add(r) = s;
        }
    }
}

/// `legion_bf16_pack` of `src/cuda/bf16_pack.cu`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Params {
    hdr: *const u8,
    body: *const u8,
    exc: *const u8,
    x: *const f32,
    dst: *mut f32,
    k: i32,
    rows: i32,
    rows_per_cta: i32,
}

/// `legion_bf16_pack_mm` of `src/cuda/bf16_pack.cu`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct MmParams {
    hdr: [*const u8; dense_mv::MAX_WEIGHTS],
    body: [*const u8; dense_mv::MAX_WEIGHTS],
    exc: [*const u8; dense_mv::MAX_WEIGHTS],
    dst: [*mut f32; dense_mv::MAX_WEIGHTS],
    rows: [i64; dense_mv::MAX_WEIGHTS],
    x: *const f32,
    x_ld: i64,
    k: i32,
    n: i32,
    nw: i32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_bf16_pack_launch(p: *const Params, stream: *mut std::os::raw::c_void) -> i32;
    fn legion_bf16_pack_mm_launch(p: *const MmParams, stream: *mut std::os::raw::c_void) -> i32;
}

#[cfg(feature = "cuda")]
unsafe fn cuda_bf16_pack(
    dst: &ffi::ggml_tensor,
    stream: *mut std::os::raw::c_void,
) -> Result<(), String> {
    // SAFETY: a node made by `mul_mat`, device tensors of the stream's device.
    unsafe {
        let (x, w) = (&*dst.src[0], &*dst.src[1]);
        let (k, rows) = (x.ne[0] as usize, dst.ne[0] as usize);
        let hdr = w.data as *const u8;
        let p = Params {
            hdr,
            body: hdr.add(header_bytes(rows)),
            exc: hdr.add(fixed_bytes(k, rows)),
            x: x.data as *const f32,
            dst: dst.data as *mut f32,
            k: k as i32,
            rows: rows as i32,
            rows_per_cta: external_params(dst)[0],
        };
        match legion_bf16_pack_launch(&p, stream) {
            0 => Ok(()),
            e => Err(format!("bf16_pack: error {e}")),
        }
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_bf16_pack_mm(
    dst: &ffi::ggml_tensor,
    stream: *mut std::os::raw::c_void,
) -> Result<(), String> {
    // SAFETY: a node made by `mm_node`, device tensors of the stream's device.
    unsafe {
        let x = &*dst.src[0];
        let (k, n) = (x.ne[0] as usize, x.ne[1] as usize);
        let weights = mm_rows(dst);
        let mut p = MmParams {
            hdr: [std::ptr::null(); dense_mv::MAX_WEIGHTS],
            body: [std::ptr::null(); dense_mv::MAX_WEIGHTS],
            exc: [std::ptr::null(); dense_mv::MAX_WEIGHTS],
            dst: [std::ptr::null_mut(); dense_mv::MAX_WEIGHTS],
            rows: [0; dense_mv::MAX_WEIGHTS],
            x: x.data as *const f32,
            x_ld: (x.nb[1] / 4) as i64,
            k: k as i32,
            n: n as i32,
            nw: weights.len() as i32,
        };
        let mut out = dst.data as *mut f32;
        for (i, &rows) in weights.iter().enumerate() {
            let hdr = (*dst.src[1 + i]).data as *const u8;
            p.hdr[i] = hdr;
            p.body[i] = hdr.add(header_bytes(rows));
            p.exc[i] = hdr.add(fixed_bytes(k, rows));
            p.dst[i] = out;
            p.rows[i] = rows as i64;
            out = out.add(rows * n);
        }
        match legion_bf16_pack_mm_launch(&p, stream) {
            0 => Ok(()),
            e => Err(format!("bf16_pack_mm: error {e}")),
        }
    }
}
