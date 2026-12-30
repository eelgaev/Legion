//! The wrappers of ggml's buffer allocations (see the parent module): GNU ld `--wrap` sends the
//! references from other object files here and `__real_*` to ggml's own functions.

use std::cell::Cell;

use crate::ggml::{ffi, unbacked};

type Buft = ffi::ggml_backend_buffer_type_t;
type Buffer = ffi::ggml_backend_buffer_t;

unsafe extern "C" {
    fn __real_ggml_backend_buft_alloc_buffer(buft: Buft, size: usize) -> Buffer;
    fn __real_ggml_backend_alloc_ctx_tensors_from_buft(
        ctx: *mut ffi::ggml_context,
        buft: Buft,
    ) -> Buffer;
}

/// The meta buffer this thread is putting together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Meta {
    /// None.
    No,
    /// Every part so far has its memory.
    Whole,
    /// A part found none.
    Short,
}

thread_local! {
    static META: Cell<Meta> = const { Cell::new(Meta::No) };
}

/// A part of `buft` for the meta buffer under way: what `alloc` gives, else a stand-in of
/// `size` bytes of address space that is never read or written.
fn part(buft: Buft, size: usize, alloc: impl FnOnce() -> Buffer) -> Buffer {
    if META.get() == Meta::Whole {
        // A type of Legion's over a CUDA one allocates that one's buffer on its way: no part.
        META.set(Meta::No);
        let forced = super::forced();
        #[cfg(test)]
        let forced = forced || super::tests::fails();
        let b = if forced {
            std::ptr::null_mut()
        } else {
            alloc()
        };
        META.set(Meta::Whole);
        if !b.is_null() {
            return b;
        }
        META.set(Meta::Short);
    }
    // SAFETY: a live buffer type; its stand-in is address space only and freed with the meta
    // buffer.
    unsafe { __real_ggml_backend_buft_alloc_buffer(unbacked::over(buft), size.max(1)) }
}

/// A meta buffer from `alloc`; null, its parts freed, if one of them found no memory.
fn whole(alloc: impl FnOnce() -> Buffer) -> (Buffer, bool) {
    let before = META.replace(Meta::Whole);
    let b = alloc();
    (b, META.replace(before) == Meta::Short)
}

/// # Safety
/// As `ggml_backend_buft_alloc_buffer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __wrap_ggml_backend_buft_alloc_buffer(buft: Buft, size: usize) -> Buffer {
    // SAFETY: the caller's arguments, passed on; the buffer freed is the one just made.
    unsafe {
        let real = || __real_ggml_backend_buft_alloc_buffer(buft, size);
        if size > 0 && !buft.is_null() && ffi::ggml_backend_buft_is_meta(buft) {
            let (b, short) = whole(real);
            if short {
                ffi::ggml_backend_buffer_free(b);
                return std::ptr::null_mut();
            }
            return b;
        }
        if size > 0 && META.get() != Meta::No {
            return part(buft, size, real);
        }
        real()
    }
}

/// # Safety
/// As `ggml_backend_alloc_ctx_tensors_from_buft`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __wrap_ggml_backend_alloc_ctx_tensors_from_buft(
    ctx: *mut ffi::ggml_context,
    buft: Buft,
) -> Buffer {
    // SAFETY: as above; `ctx`'s tensors placed in the buffer that is freed have no memory
    // again, as before the call.
    unsafe {
        let real = || __real_ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if ffi::ggml_backend_buft_is_meta(buft) {
            let (b, short) = whole(real);
            if short {
                let mut t = ffi::ggml_get_first_tensor(ctx);
                while !t.is_null() {
                    if (*t).buffer == b {
                        (*t).buffer = std::ptr::null_mut();
                        (*t).data = std::ptr::null_mut();
                    }
                    t = ffi::ggml_get_next_tensor(ctx, t);
                }
                ffi::ggml_backend_buffer_free(b);
                return std::ptr::null_mut();
            }
            return b;
        }
        if META.get() != Meta::No {
            // Asked only for tensors that take memory: null is a failure.
            return part(buft, 1, real);
        }
        real()
    }
}
