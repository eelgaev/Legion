//! IQ1_S on a POWER CPU: ggml's scalar dot product in place of its VSX one (#1492).
//!
//! IQ1_S adds `±delta` times the sum of each 32 activations. ggml's `ggml_vec_dot_iq1_s_q8_K` for
//! POWER9 (`ggml-cpu/arch/powerpc/quants.c`) negates that sum with an XOR of `0x8000`, which moves
//! it by 32,768 instead: 5 becomes -32,763. Every IQ1_S matmul on the CPU backend is then wrong by
//! orders of magnitude. The pinned ggml stays as it is: GNU ld's `--wrap` (build.rs, on POWER only)
//! sends ggml-cpu's references here, and this calls ggml's own `_generic` version, which is right.
//!
//! Remove it once the pinned ggml has the fix (ggml-org/llama.cpp#35781).

#[cfg(test)]
mod tests;

#[cfg(target_arch = "powerpc64")]
mod wrap {
    use std::ffi::{c_int, c_void};

    unsafe extern "C" {
        fn ggml_vec_dot_iq1_s_q8_K_generic(
            n: c_int,
            s: *mut f32,
            bs: usize,
            x: *const c_void,
            bx: usize,
            y: *const c_void,
            by: usize,
            nrc: c_int,
        );
    }

    /// ggml-cpu's `ggml_vec_dot_iq1_s_q8_K`.
    ///
    /// # Safety
    ///
    /// As ggml's `vec_dot`: `n` values (whole 256-value blocks) at `x` (IQ1_S) and `y` (Q8_K), one
    /// F32 at `s`.
    #[unsafe(no_mangle)]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    pub unsafe extern "C" fn __wrap_ggml_vec_dot_iq1_s_q8_K(
        n: c_int,
        s: *mut f32,
        bs: usize,
        x: *const c_void,
        bx: usize,
        y: *const c_void,
        by: usize,
        nrc: c_int,
    ) {
        // SAFETY: the caller's arguments, passed on.
        unsafe { ggml_vec_dot_iq1_s_q8_K_generic(n, s, bs, x, bx, y, by, nrc) }
    }
}
