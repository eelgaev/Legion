//! For the tests' CPU references: independent rows over the machine's threads, each computed as
//! on one thread, so the reference has the same bits and a GPU test does not wait minutes for it.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::ggml::ffi;

/// `f(0)`, `f(1)`, ... `f(n - 1)`, one after the other in the result.
pub(crate) fn rows<T: Send>(n: usize, f: impl Fn(usize) -> Vec<T> + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let next = AtomicUsize::new(0);
    let mut parts: Vec<(usize, Vec<T>)> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.min(n))
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            return mine;
                        }
                        mine.push((i, f(i)));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("a reference row panicked"))
            .collect()
    });
    parts.sort_unstable_by_key(|p| p.0);
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.1.len()).sum());
    for (_, part) in parts {
        out.extend(part);
    }
    out
}

/// One step of the tests' random generator (xorshift64).
fn xorshift(mut x: u64) -> u64 {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    x
}

/// `f` over the parts of one xorshift stream from `state`, on [`rows`]' threads: `f(i, s)` gets
/// the state after `i * draws` draws, so parts that take `draws` draws each give what one thread
/// drawing on would. A step is linear over GF(2): `draws` of them are a 64 x 64 bit matrix.
pub(crate) fn xorshift_parts<T: Send>(
    state: u64,
    parts: usize,
    draws: usize,
    f: impl Fn(usize, u64) -> Vec<T> + Sync,
) -> Vec<T> {
    let apply =
        |m: &[u64; 64], x: u64| (0..64).filter(|b| x >> b & 1 == 1).fold(0, |y, b| y ^ m[b]);
    let (mut jump, mut power) = (
        std::array::from_fn::<u64, 64, _>(|b| 1 << b),
        std::array::from_fn::<u64, 64, _>(|b| xorshift(1 << b)),
    );
    let mut n = draws;
    while n > 0 {
        if n & 1 == 1 {
            jump = jump.map(|x| apply(&power, x));
        }
        power = power.map(|x| apply(&power, x));
        n >>= 1;
    }
    let states: Vec<u64> = std::iter::successors(Some(state), |&s| Some(apply(&jump, s)))
        .take(parts)
        .collect();
    rows(parts, |i| f(i, states[i]))
}

/// Deterministic values in [-1, 1).
pub(crate) fn noise(n: usize, seed: u64) -> Vec<f32> {
    let state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    xorshift_parts(state, n.div_ceil(PART), PART, |i, mut x| {
        (i * PART..n.min((i + 1) * PART))
            .map(|_| {
                x = xorshift(x);
                (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    })
}

/// Values a thread makes or converts at a time.
const PART: usize = 1 << 16;

/// `v` as F16 bytes.
pub(crate) fn f16_bytes(v: &[f32]) -> Vec<u8> {
    rows(v.len().div_ceil(PART), |i| {
        let v = &v[i * PART..v.len().min((i + 1) * PART)];
        let mut h = vec![0u16; v.len()];
        // SAFETY: equal lengths.
        unsafe { ffi::ggml_fp32_to_fp16_row(v.as_ptr(), h.as_mut_ptr(), v.len() as i64) };
        h.iter().flat_map(|x| x.to_ne_bytes()).collect()
    })
}

/// Every value rounded to F16 and back.
pub(crate) fn round_pool_f16(x: &mut [f32]) {
    let y = rows(x.len().div_ceil(PART), |i| {
        let mut y = x[i * PART..x.len().min((i + 1) * PART)].to_vec();
        let mut h = vec![0u16; y.len()];
        // SAFETY: equal lengths.
        unsafe {
            ffi::ggml_fp32_to_fp16_row(y.as_ptr(), h.as_mut_ptr(), y.len() as i64);
            ffi::ggml_fp16_to_fp32_row(h.as_ptr(), y.as_mut_ptr(), y.len() as i64);
        }
        y
    });
    x.copy_from_slice(&y);
}

mod tests;
