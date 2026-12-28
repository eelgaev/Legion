//! Random expert weights for the expert matvec tests, made over the machine's threads.

use legion::ggml::{quantize, row_size, types};

/// `n_expert` experts of `rows` x `k` random weights, quantized to `ty` (random blocks for the
/// formats whose ggml quantizers want an importance matrix). Every expert has a random stream of
/// its own, so the bytes do not depend on the number of threads.
pub fn experts(ty: u32, k: usize, rows: usize, n_expert: usize, seed: u64) -> Vec<u8> {
    let per = row_size(ty, k) * rows;
    let mut out = vec![0u8; per * n_expert];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let part = n_expert.div_ceil(threads).max(1);
    // With fewer experts than threads, each expert's rows go over the threads left.
    let per_expert = threads.div_ceil(n_expert);
    std::thread::scope(|s| {
        for (i, out) in out.chunks_mut(per * part).enumerate() {
            s.spawn(move || {
                for (j, out) in out.chunks_mut(per).enumerate() {
                    let n = (i * part + j) as u64 + 1;
                    let seed = (seed << 32 | n).wrapping_mul(MIX);
                    expert(ty, k, rows, seed, per_expert, out);
                }
            });
        }
    });
    out
}

/// Spreads neighbouring seeds over the generator's state.
const MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// One expert into `out`, quantized over `threads` threads (rows do not read each other).
fn expert(ty: u32, k: usize, rows: usize, seed: u64, threads: usize, out: &mut [u8]) {
    let mut x = seed | 1;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let block = match ty {
        types::IQ2_XXS => Some(66),
        types::IQ2_S => Some(82),
        types::IQ1_S => Some(50),
        types::IQ2_XS => Some(74),
        _ => None,
    };
    if let Some(bytes) = block {
        // Any codes are valid; every F16 scale (at the block's start) set to 0.01.
        for (i, out) in out.iter_mut().enumerate() {
            *out = match i % bytes {
                0 => 0x1f,
                1 => 0x21,
                _ => next() as u8,
            };
        }
        return;
    }
    let w: Vec<f32> = (0..k * rows)
        .map(|_| (((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * 0.05)
        .collect();
    let part = rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (w, out) in w
            .chunks(part * k)
            .zip(out.chunks_mut(part * row_size(ty, k)))
        {
            s.spawn(move || out.copy_from_slice(&quantize(ty, w, k)));
        }
    });
}
