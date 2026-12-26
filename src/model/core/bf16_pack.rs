//! BF16 weights packed losslessly to 12 bits a value, and the one-token matvec that reads them
//! (#1422).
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
//! output has its bits.
//!
//! The packed bytes ([`pack`]): the row headers (`u32` each: the lowest exponent, and from bit 8
//! the row's first exception), padded to 128 bytes; per row `k` sign-and-mantissa bytes, then
//! `k / 2` bytes of codes; the exceptions (`u16` each). Both row parts are ordered by the thread
//! that reads them ([`place`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(feature = "cuda")]
use crate::ggml::external_params;
use crate::ggml::{BufferType, Context, ExternalOp, Tensor, ffi, types};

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

/// Exponents a row's codes cover; code 15 is an exception.
const SPAN: usize = 15;
/// Exceptions a row can have (their index is a byte).
const MAX_ROW_EXCEPTIONS: usize = 256;

/// The row lengths the kernel is built for.
pub const ROW_LENGTHS: [usize; 6] = [256, 512, 1024, 2048, 4096, 8192];

/// The block size of ggml-cuda's `mul_mat_vec_f` for rows of `k` values ([`ROW_LENGTHS`]).
fn block_size(k: usize) -> usize {
    (k / 2).min(256)
}

/// Where value `c` of a row of `k` is stored: its position among the row's bytes and among its
/// codes. A thread reads pairs of values `block_size` pairs apart, up to four of them at once.
fn place(k: usize, c: usize) -> usize {
    let bs = block_size(k);
    let g = (k / 2 / bs).min(4);
    let pair = c / 2;
    let (tid, iter) = (pair % bs, pair / bs);
    ((iter / g * bs + tid) * g + iter % g) * 2 + c % 2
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
/// plain ones, for one-token steps (`legion serve --bf16-pack`; off by default: the copies take
/// 3/4 of the weights' bytes more).
pub fn set_bf16_pack(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// See [`set_bf16_pack`].
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Weights of this size or less keep ggml's matvec: a 512-row one ran no faster packed on a
/// GB10, and ggml fuses a shared expert's gate and up with their SwiGLU.
const MIN_BYTES: usize = 2 << 20;

/// Whether the weight `w` may get a packed copy: a contiguous BF16 matrix in a GPU's memory
/// with rows the kernel takes, larger than [`MIN_BYTES`].
fn candidate(w: Tensor<'_>) -> bool {
    let [k, rows, w2, w3] = w.ne();
    w.ty() == types::BF16
        && ROW_LENGTHS.contains(&(k as usize))
        && rows % 2 == 0
        && w2 == 1
        && w3 == 1
        && w.nbytes() > MIN_BYTES
        && w.is_contiguous()
        && !w.is_host()
        && !w.is_meta()
        // Not a view: one of a weight's first rows has its address.
        // SAFETY: a live tensor; reads a field.
        && unsafe { (*w.raw()).view_src.is_null() }
}

/// The rows a CTA computes for rows of `k` values: the faster of 1 and 2 on a GB10.
fn rows_per_cta(k: usize) -> i32 {
    if k <= 512 { 2 } else { 1 }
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
            "--bf16-pack: one-token steps read packed copies"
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
        if x.ne() != [k, 1, 1, 1] || x.ty() != types::F32 || x.nb()[0] != 4 || !candidate(w) {
            return None;
        }
        let p = self.copies.get(&addr(w))?.tensor(COPY)?;
        let rows = w.ne()[1] as usize;
        Some(mul_mat(ctx, p, rows, x, rows_per_cta(k as usize)))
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

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_bf16_pack_launch(p: *const Params, stream: *mut std::os::raw::c_void) -> i32;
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
