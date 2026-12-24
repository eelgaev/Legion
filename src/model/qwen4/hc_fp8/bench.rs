//! `legion hc-fp8-bench` (#1467): the mixer after its norm on its FP8 copies, by kernel, on one GPU: the
//! F32 kernels (steps over [`super::MAX_TOKENS`] tokens as several nodes) and the tensor-core ones (16
//! rows a block, and the wide ones at every size), each
//! mixer with weights of its own, so that none is in L2 when its turn comes.

use super::{
    HC, Kernels, MAX_TOKENS, MMA_MAX_TOKENS, TILE16_MAX_TOKENS, mix_on, mma_shape, mma_supported,
    wide_shape,
};
use crate::ggml::{Backend, ComputeAllocator, Context, types};

/// One kernel pair at one step size.
#[derive(Debug, Clone)]
pub struct Row {
    pub kernel: &'static str,
    pub tokens: usize,
    /// Best mean seconds a mixer.
    pub secs: f64,
    /// Largest difference from the F32 kernels' output, over the largest output.
    pub err: f32,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Random E4M3 codes without the NaNs.
fn codes(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n)
        .map(|_| {
            let b = (rng.next() >> 24) as u8;
            if b & 0x7f == 0x7f { b ^ 1 } else { b }
        })
        .collect()
}

/// Times both kernel pairs for mixers of `HC` streams of `e` values and a gate of rank `rank`, `copies`
/// of them a graph, at each of `tokens` (1 to [`MMA_MAX_TOKENS`]).
pub fn run(
    gpu: &mut Backend,
    e: usize,
    rank: usize,
    tokens: &[usize],
    copies: usize,
    rounds: usize,
) -> Result<Vec<Row>, String> {
    let hc = HC as usize;
    let k = hc * e;
    let shapes_ok = e.is_multiple_of(16) && rank.is_multiple_of(64) && (64..=512).contains(&rank);
    if !shapes_ok
        || tokens
            .iter()
            .any(|n| !(1..=MMA_MAX_TOKENS as usize).contains(n))
    {
        return Err("widths a multiple of 16, ranks of 64-512 in 64s, 1-128 tokens".into());
    }
    let err = |e: &dyn std::fmt::Display| e.to_string();
    let weights = Context::new(4 * copies, 0);
    let w: Vec<_> = (0..copies)
        .map(|_| {
            let down = weights.new_tensor(types::I8, &[k as i64, rank as i64]);
            let down_s = weights.new_tensor(types::F32, &[rank as i64]);
            let up = weights.new_tensor(types::I8, &[rank as i64, k as i64]);
            let up_s = weights.new_tensor(types::F32, &[k as i64]);
            ((down, down_s), (up, up_s))
        })
        .collect();
    weights
        .alloc_tensors(gpu.buffer_type())
        .map_err(|e| err(&e))?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for ((down, down_s), (up, up_s)) in &w {
        down.set_bytes(&codes(&mut rng, k * rank));
        up.set_bytes(&codes(&mut rng, k * rank));
        // Gates of a few units either way, so that the sigmoids do not saturate.
        let mut scales = |n: usize, s: f32| -> Vec<f32> {
            (0..n)
                .map(|_| s * (0.5 + (rng.next() % 1000) as f32 / 1000.0))
                .collect()
        };
        down_s.set_f32(&scales(rank, 6e-4));
        up_s.set_f32(&scales(k, 1.4e-3));
    }
    let scale = 1.0 / hc as f32;
    let mut rows = Vec::new();
    for &n in tokens {
        let xs: Vec<f32> = (0..k * n)
            .map(|_| ((rng.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
            .collect();
        let (k64, rank64, n64) = (k as i64, rank as i64, n as i64);
        let tile16 = n64 <= TILE16_MAX_TOKENS && mma_shape(k64, rank64, n64).is_some();
        let kernels: Vec<(&'static str, Kernels)> = [
            (true, "fp8", Kernels::F32),
            (tile16 && mma_supported(), "mma", Kernels::Tile16),
            (
                wide_shape(k64, rank64, n64) && mma_supported(),
                "wide",
                Kernels::Wide,
            ),
        ]
        .into_iter()
        .filter_map(|(takes, name, k)| takes.then_some((name, k)))
        .collect();
        let mut reference: Vec<f32> = Vec::new();
        for (name, kernels) in kernels {
            // At most 8 tensors a part, and the F32 kernels take a part per MAX_TOKENS tokens.
            let size = 8 * copies * n.div_ceil(MAX_TOKENS as usize) + 8;
            let ctx = Context::new(size, size);
            let x = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
            let mut graph = ctx.new_graph(size);
            // Per mixer its outputs, tokens in order.
            let mut outs = Vec::new();
            for &(down, up) in &w {
                let step = if kernels == Kernels::F32 {
                    MAX_TOKENS as usize
                } else {
                    n
                };
                for t in (0..n).step_by(step) {
                    let part = ctx.view_2d(x, [k as i64, step.min(n - t) as i64], k * 4, t * k * 4);
                    let y = mix_on(&ctx, down, up, part, HC, scale, kernels);
                    let y = ctx.cont(y).as_output();
                    graph.expand(y);
                    outs.push(y);
                }
            }
            ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                .map_err(|e| err(&e))?;
            let mut best = f64::MAX;
            let mut worst = 0f32;
            for round in 0..=rounds.max(1) {
                x.set_f32(&xs);
                let t = std::time::Instant::now();
                gpu.compute(&graph).map_err(|e| err(&e))?;
                if round > 0 {
                    best = best.min(t.elapsed().as_secs_f64() / copies as f64);
                    continue;
                }
                let got: Vec<f32> = outs.iter().flat_map(|o| o.to_f32()).collect();
                if reference.is_empty() {
                    reference = got;
                    continue;
                }
                let top = reference.iter().fold(1e-9f32, |m, v| m.max(v.abs()));
                // A NaN counts as the largest difference.
                worst = got.iter().zip(&reference).fold(0f32, |m, (a, b)| {
                    let d = (a - b).abs() / top;
                    if d.is_nan() { f32::INFINITY } else { m.max(d) }
                });
            }
            rows.push(Row {
                kernel: name,
                tokens: n,
                secs: best,
                err: worst,
            });
        }
    }
    Ok(rows)
}
