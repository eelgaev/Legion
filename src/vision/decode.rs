use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::io::Cursor;
use std::ptr::{NonNull, null_mut};

use super::VisionError;
use super::heic;
use super::size::{self, MAX_MEGAPIXELS, Size};

unsafe extern "C" {
    fn stbi_load_from_memory(
        buffer: *const u8,
        len: c_int,
        x: *mut c_int,
        y: *mut c_int,
        channels_in_file: *mut c_int,
        desired_channels: c_int,
    ) -> *mut u8;
    fn stbi_image_free(data: *mut c_void);
}

struct StbImage(NonNull<u8>);

impl Drop for StbImage {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner of an allocation returned by stb.
        unsafe { stbi_image_free(self.0.as_ptr().cast()) };
    }
}

/// What stb may have allocated at a time for an image of `size` in a file of `len` bytes. Its
/// worst case is 30 bytes per pixel (an interlaced 16-bit RGBA PNG; a progressive CMYK JPEG takes
/// 15, a GIF 12), over a JPEG's sides rounded up to whole blocks, beside the PNG's joined data.
fn budget(size: Size, len: usize) -> usize {
    let side = |n: u32| (n as usize).next_multiple_of(32);
    (side(size.width) * side(size.height) * 32)
        .saturating_add(2 * len)
        .saturating_add(BUDGET_SLACK)
}

/// For tables and small images.
const BUDGET_SLACK: usize = 16 << 20;

thread_local! {
    /// What stb may still allocate on this thread, and whether it was refused some.
    static LEFT: Cell<(usize, bool)> = const { Cell::new((usize::MAX, false)) };
}

/// An allocation's size stands before it, in as many bytes as keep malloc's alignment.
const HEAD: usize = 16;

/// SAFETY: `ptr` is null or a live allocation of [`legion_stb_realloc`].
unsafe fn allocated(ptr: *mut c_void) -> (*mut c_void, usize) {
    if ptr.is_null() {
        return (null_mut(), 0);
    }
    // SAFETY: the allocation starts HEAD bytes before, with its size.
    unsafe {
        let base = ptr.byte_sub(HEAD);
        (base, base.cast::<usize>().read())
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn legion_stb_malloc(size: usize) -> *mut c_void {
    // SAFETY: null is a new allocation.
    unsafe { legion_stb_realloc(null_mut(), size) }
}

/// SAFETY: as C's `realloc`, for what these functions returned.
#[unsafe(no_mangle)]
unsafe extern "C" fn legion_stb_realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
    // SAFETY: the caller's.
    let (base, old) = unsafe { allocated(ptr) };
    let (left, refused) = LEFT.get();
    let left = left.saturating_add(old);
    let Some(whole) = size.checked_add(HEAD).filter(|_| size <= left) else {
        LEFT.set((left - old, true));
        return null_mut();
    };
    // SAFETY: base is null or malloc's; the new allocation has room for its size.
    unsafe {
        let base = libc::realloc(base, whole);
        if base.is_null() {
            return base;
        }
        base.cast::<usize>().write(size);
        LEFT.set((left - size, refused));
        base.byte_add(HEAD)
    }
}

/// SAFETY: as C's `free`, for what these functions returned.
#[unsafe(no_mangle)]
unsafe extern "C" fn legion_stb_free(ptr: *mut c_void) {
    // SAFETY: the caller's.
    unsafe {
        let (base, size) = allocated(ptr);
        let (left, refused) = LEFT.get();
        LEFT.set((left.saturating_add(size), refused));
        libc::free(base);
    }
}

pub(super) fn decode(bytes: &[u8]) -> Result<image::RgbImage, VisionError> {
    if heic::is_heif(bytes) {
        return heic::decode(bytes);
    }
    let size = size::unpacked(bytes);
    if let Some(size) = size.filter(|s| s.over(MAX_MEGAPIXELS)) {
        return Err(VisionError::TooLarge(size));
    }
    if size::is_webp(bytes) {
        // stb has no WebP support. This path has no llama.cpp parity requirement.
        let mut reader =
            image::ImageReader::with_format(Cursor::new(bytes), image::ImageFormat::WebP);
        // Room for the size just checked; the crate's own limit is 512 MiB.
        let mut limits = image::Limits::default();
        limits.max_alloc = Some(size.map_or(0, |s| s.pixels() * 4));
        reader.limits(limits);
        return Ok(reader.decode()?.to_rgb8());
    }
    let size = size.ok_or(VisionError::StbDecode)?;
    stb_decode(bytes, budget(size, bytes.len()))
}

/// Decodes with stb, which may have `budget` bytes allocated at a time: a PNG's data can unpack
/// to far more than its header says.
fn stb_decode(bytes: &[u8], budget: usize) -> Result<image::RgbImage, VisionError> {
    let len = c_int::try_from(bytes.len()).map_err(|_| VisionError::Dimensions)?;
    if len == 0 {
        return Err(VisionError::StbDecode);
    }
    let (mut width, mut height, mut channels) = (0, 0, 0);
    LEFT.set((budget, false));
    // Same call as llama.cpp's tools/mtmd/mtmd-helper.cpp (MIT):
    // force RGB, discard alpha and decode only the first GIF frame.
    // SAFETY: bytes holds len readable bytes, and each output points to a live
    // c_int. stb retains none of these pointers after returning.
    let ptr = unsafe {
        stbi_load_from_memory(
            bytes.as_ptr(),
            len,
            &mut width,
            &mut height,
            &mut channels,
            3,
        )
    };
    let (_, refused) = LEFT.replace((usize::MAX, false));
    let data = StbImage(NonNull::new(ptr).ok_or(if refused {
        VisionError::MoreThanHeader
    } else {
        VisionError::StbDecode
    })?);
    let width = u32::try_from(width).map_err(|_| VisionError::Dimensions)?;
    let height = u32::try_from(height).map_err(|_| VisionError::Dimensions)?;
    let size = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .filter(|&n| n > 0 && n <= isize::MAX as usize)
        .ok_or(VisionError::Dimensions)?;
    // SAFETY: a successful stb decode allocates width*height*desired_channels
    // initialized bytes. The allocation remains alive until after this copy.
    let pixels = unsafe { std::slice::from_raw_parts(data.0.as_ptr(), size) }.to_vec();
    image::RgbImage::from_raw(width, height, pixels).ok_or(VisionError::Dimensions)
}

#[cfg(test)]
mod tests;
