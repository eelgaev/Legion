use super::{PART, noise, rows, xorshift};

#[test]
fn rows_keep_their_order() {
    let want: Vec<usize> = (0..1000).flat_map(|i| [i, 2 * i]).collect();
    assert_eq!(rows(1000, |i| vec![i, 2 * i]), want);
    assert!(rows(0, |i| vec![i]).is_empty());
}

#[test]
fn threaded_quantizing_keeps_the_bytes() {
    use crate::ggml::{quantize, quantize_threaded, types};
    let mut x = 1u64;
    let w: Vec<f32> = (0..512 * 301)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect();
    for ty in [
        types::Q4_K,
        types::Q5_1,
        types::Q8_0,
        types::IQ3_XXS,
        types::IQ4_XS,
    ] {
        assert_eq!(
            quantize_threaded(ty, &w, 512),
            quantize(ty, &w, 512),
            "type {ty}"
        );
    }
}

/// The threaded stream is the one a single thread draws, over part boundaries too.
#[test]
fn noise_is_one_xorshift_stream() {
    let n = 2 * PART + 77;
    let mut x = 5u64.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let want: Vec<f32> = (0..n)
        .map(|_| {
            x = xorshift(x);
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect();
    assert_eq!(noise(n, 5), want);
}
