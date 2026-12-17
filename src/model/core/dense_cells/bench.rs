//! Dense BF16 prompt matmuls as ggml's `mul_mat` (one cuBLAS GEMM over the step) against the
//! op in grid cells ([`super::mul_mat`]) on one GPU: the bits of every output (both in one
//! graph) and the best time of each alone. For the hidden `legion dense-mv-bench --cells`
//! (a build tree's binary on the GPU box).

use crate::ggml::{Backend, ComputeAllocator, Context, types};

/// One weight shape at one step size.
#[derive(Clone, Debug)]
pub struct Row {
    pub k: usize,
    pub m: usize,
    pub n_tok: usize,
    /// Outputs whose bits differ between ggml's `mul_mat` and the op.
    pub differing: usize,
    /// Best time of ggml's `mul_mat` (seconds).
    pub whole_secs: f64,
    /// Best time of the op.
    pub cells_secs: f64,
}

/// BF16 bits of deterministic values in [-1, 1).
fn bf16_noise(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .flat_map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let v = (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
            ((v.to_bits() >> 16) as u16).to_ne_bytes()
        })
        .collect()
}

/// Every shape `(k, m)` of `shapes` at every step size of `toks` (more tokens than `cell`) on
/// `gpu`: bits, then `rounds` timed runs of each (the best counts).
pub fn run(
    gpu: &mut Backend,
    shapes: &[(usize, usize)],
    toks: &[usize],
    cell: usize,
    rounds: usize,
) -> Result<Vec<Row>, String> {
    let mut out = Vec::new();
    for &(k, m) in shapes {
        for &n in toks.iter().filter(|&&n| n >= 2 * cell) {
            let differing = {
                let ctx = Context::new(16, 16);
                let w = ctx
                    .new_tensor(types::BF16, &[k as i64, m as i64])
                    .as_input();
                let x = ctx
                    .new_tensor(types::BF16, &[k as i64, n as i64])
                    .as_input();
                let whole = ctx.mul_mat(w, x).as_output();
                let cells = super::mul_mat(&ctx, w, x, cell).as_output();
                let mut both = ctx.new_graph(16);
                both.expand(whole);
                both.expand(cells);
                ctx.alloc_graph(&both, ComputeAllocator::new(gpu.buffer_type()))
                    .map_err(|e| e.to_string())?;
                w.set_bytes(&bf16_noise(k * m, 7 + m as u64));
                x.set_bytes(&bf16_noise(k * n, 11 + n as u64));
                gpu.compute(&both)
                    .map_err(|e| format!("{k}:{m} n {n}: {e}"))?;
                let (a, b) = (whole.to_f32(), cells.to_f32());
                a.iter()
                    .zip(&b)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count()
            };
            // Each alone in a graph of its own, taking turns.
            let ctxs = [Context::new(16, 16), Context::new(16, 16)];
            let mut graphs = Vec::new();
            for (i, c) in ctxs.iter().enumerate() {
                let w = c.new_tensor(types::BF16, &[k as i64, m as i64]).as_input();
                let x = c.new_tensor(types::BF16, &[k as i64, n as i64]).as_input();
                let y = if i == 0 {
                    c.mul_mat(w, x)
                } else {
                    super::mul_mat(c, w, x, cell)
                };
                let mut g = c.new_graph(16);
                g.expand(y.as_output());
                c.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
                    .map_err(|e| e.to_string())?;
                w.set_bytes(&bf16_noise(k * m, 7 + m as u64));
                x.set_bytes(&bf16_noise(k * n, 11 + n as u64));
                graphs.push(g);
            }
            let mut best = [f64::MAX; 2];
            for round in 0..=rounds {
                for (i, g) in graphs.iter().enumerate() {
                    let t = std::time::Instant::now();
                    gpu.compute(g).map_err(|e| format!("{k}:{m} n {n}: {e}"))?;
                    if round > 0 {
                        best[i] = best[i].min(t.elapsed().as_secs_f64());
                    }
                }
            }
            out.push(Row {
                k,
                m,
                n_tok: n,
                differing,
                whole_secs: best[0],
                cells_secs: best[1],
            });
        }
    }
    Ok(out)
}
