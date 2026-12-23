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
    parts.into_iter().flat_map(|p| p.1).collect()
}

/// Values a thread converts at a time, below.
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
