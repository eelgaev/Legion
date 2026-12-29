//! How large an image unpacks, read from its file's header before anything is decoded, and the
//! limits on it (#1503): a file of a few KB can claim gigabytes.

use std::ffi::c_int;

use super::heic;

unsafe extern "C" {
    fn stbi_info_from_memory(
        buffer: *const u8,
        len: c_int,
        x: *mut c_int,
        y: *mut c_int,
        comp: *mut c_int,
    ) -> c_int;
}

/// `--max-image-megapixels` unless given: above any phone's or medium format camera's photo.
pub const DEFAULT_MEGAPIXELS: u32 = 256;

/// The most `--max-image-megapixels` takes, and what [`super::preprocess`] refuses whoever calls
/// it. stb computes sizes in 32-bit ints, so a four-channel JPEG ends a little above.
pub const MAX_MEGAPIXELS: u32 = 500;

/// All images of one request together may have this many times the limit of one.
const REQUEST_FACTOR: u64 = 2;

const MEGA: u64 = 1_000_000;

/// An image's size in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Size {
    pub width: u32,
    pub height: u32,
}

impl Size {
    pub fn pixels(self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    pub(super) fn over(self, megapixels: u32) -> bool {
        self.pixels() > u64::from(megapixels) * MEGA
    }
}

impl std::fmt::Display for Size {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { width, height } = self;
        write!(
            f,
            "{width} x {height} pixels ({} megapixels)",
            megapixels(self.pixels())
        )
    }
}

/// Rounded up to a tenth, so that a size over a limit never reads as the limit.
fn megapixels(pixels: u64) -> f64 {
    pixels.div_ceil(MEGA / 10) as f64 / 10.0
}

/// Refuses an image larger than `limit` megapixels, and a request whose images are larger than
/// [`REQUEST_FACTOR`] times that together. An image whose header holds no size passes: the
/// decoder refuses it before it takes memory.
pub fn check<'a>(images: impl IntoIterator<Item = &'a [u8]>, limit: u32) -> Result<(), String> {
    let sizes: Vec<_> = images.into_iter().map(unpacked).collect();
    let mut total = 0;
    for (i, size) in sizes.iter().enumerate() {
        let Some(size) = size else { continue };
        if size.over(limit) {
            return Err(format!(
                "image {} of {} is {size}, more than the {limit} megapixels an image may have \
                 (--max-image-megapixels)",
                i + 1,
                sizes.len()
            ));
        }
        total += size.pixels();
    }
    let most = u64::from(limit) * REQUEST_FACTOR;
    if total > most * MEGA {
        return Err(format!(
            "the request's {} images are {} megapixels together, more than the {most} megapixels \
             a request may have (twice --max-image-megapixels)",
            sizes.len(),
            megapixels(total)
        ));
    }
    Ok(())
}

pub(super) fn is_webp(bytes: &[u8]) -> bool {
    bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP")
}

/// The size the image in `bytes` unpacks to; `None` where the header holds none. The format is
/// told by the content, as the decoder does, not by the MIME type.
pub fn unpacked(bytes: &[u8]) -> Option<Size> {
    if is_webp(bytes) {
        return webp(&bytes[12..], 0);
    }
    if heic::is_heif(bytes) {
        return heic::size(bytes).ok();
    }
    if let Some(chunks) = bytes.strip_prefix(b"\x89PNG\r\n\x1a\n") {
        return png(chunks);
    }
    // JPEG, GIF and BMP: stb's own reading, so it is the size stb decodes.
    let len = c_int::try_from(bytes.len()).ok()?;
    let (mut width, mut height, mut channels) = (0, 0, 0);
    // SAFETY: bytes holds len readable bytes, and each output points to a live c_int.
    let ok = unsafe {
        stbi_info_from_memory(bytes.as_ptr(), len, &mut width, &mut height, &mut channels)
    };
    // A BMP stored top down has a negative height.
    (ok != 0).then(|| Size {
        width: width.unsigned_abs(),
        height: height.unsigned_abs(),
    })
}

/// Read here and not by stb, which names no size for what it finds too large itself.
fn png(mut chunks: &[u8]) -> Option<Size> {
    let be = |b: &[u8], at: usize| Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?));
    // Apple's variant puts a chunk of its own before the header.
    while chunks.get(4..8)? == b"CgBI" {
        chunks = chunks.get((be(chunks, 0)? as usize).checked_add(12)?..)?;
    }
    if chunks.get(4..8)? != b"IHDR" {
        return None;
    }
    Some(Size {
        width: be(chunks, 8)?,
        height: be(chunks, 12)?,
    })
}

/// The largest size any chunk of a WebP claims: the decoder compares a frame with its canvas
/// only after unpacking it.
fn webp(mut chunks: &[u8], depth: u32) -> Option<Size> {
    let le = |b: &[u8], at: usize, n: usize| {
        let bytes = b.get(at..at + n)?;
        Some(bytes.iter().rev().fold(0, |v, &x| v << 8 | u32::from(x)))
    };
    let mut largest: Option<Size> = None;
    while let Some(len) = le(chunks, 4, 4) {
        let len = len as usize;
        let data = &chunks[8..];
        let data = &data[..len.min(data.len())];
        let size = |width: Option<u32>, height: Option<u32>| {
            Some(Size {
                width: width?,
                height: height?,
            })
        };
        let found = match &chunks[..4] {
            b"VP8 " => size(
                le(data, 6, 2).map(|w| w & 0x3fff),
                le(data, 8, 2).map(|h| h & 0x3fff),
            ),
            b"VP8L" => {
                let bits = le(data, 1, 4);
                size(
                    bits.map(|b| (b & 0x3fff) + 1),
                    bits.map(|b| (b >> 14 & 0x3fff) + 1),
                )
            }
            b"VP8X" => size(le(data, 4, 3).map(|w| w + 1), le(data, 7, 3).map(|h| h + 1)),
            // A frame of an animation: its place, size and duration, then chunks.
            b"ANMF" if depth == 0 => data.get(16..).and_then(|frame| webp(frame, depth + 1)),
            _ => None,
        };
        largest = largest.into_iter().chain(found).max_by_key(|s| s.pixels());
        let Some(rest) = chunks.get(8 + len + len % 2..) else {
            break;
        };
        chunks = rest;
    }
    largest
}

#[cfg(test)]
pub(super) mod tests;
