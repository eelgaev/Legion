//! ggml's CPU dot product of an IQ1_S row against the same integers summed here.

use crate::ggml::{dequantize, ffi, types};

/// ggml's `block_q8_K`.
#[repr(C)]
struct Q8K {
    d: f32,
    qs: [i8; 256],
    bsums: [i16; 16],
}

/// Two blocks of IQ1_S with every 32-value group's shift bit at `negative`, times activations of
/// one sign (so the shift's part of the sum is large): F32 rounding apart from the f64 sum.
#[test]
fn iq1_s_dot_product_takes_both_shift_signs() {
    // SAFETY: type traits are static.
    let vec_dot = unsafe { (*ffi::ggml_get_type_traits_cpu(types::IQ1_S)).vec_dot }.unwrap();
    for negative in [false, true] {
        let mut w = Vec::new();
        for b in 0..2usize {
            w.extend_from_slice(&0x211Fu16.to_le_bytes()); // the block scale: 0.01 in F16
            w.extend((0..32).map(|i| (i * 37 + b * 11) as u8));
            for g in 0..8u16 {
                let h = (g * 0x1357) & 0x7FFF | if negative { 0x8000 } else { 0 };
                w.extend_from_slice(&h.to_le_bytes());
            }
        }
        let y: Vec<Q8K> = (0..2)
            .map(|b| {
                let qs: [i8; 256] = std::array::from_fn(|i| ((i * 29 + b * 7) % 100) as i8 + 20);
                let bsums =
                    std::array::from_fn(|i| qs[i * 16..][..16].iter().map(|&q| q as i16).sum());
                Q8K { d: 0.02, qs, bsums }
            })
            .collect();
        let want: f64 = dequantize(types::IQ1_S, &w, 512)
            .iter()
            .enumerate()
            .map(|(i, &v)| v as f64 * y[i / 256].d as f64 * y[i / 256].qs[i % 256] as f64)
            .sum();
        let mut got = 0f32;
        // SAFETY: 512 values each side, as the types lay them out; one row.
        unsafe {
            vec_dot(
                512,
                &mut got,
                0,
                w.as_ptr().cast(),
                0,
                y.as_ptr().cast(),
                0,
                1,
            )
        };
        assert!(
            (got as f64 - want).abs() < 1e-4 * want.abs(),
            "negative shift {negative}: {got} against {want}"
        );
    }
}
