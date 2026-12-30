//! The op's bits and time against ggml's `mul_mat` on one GPU (#1460): one matmul per weight
//! shape, and an FFN from its norm to its down matmul. Used by the hidden `legion q4k-mm-check`
//! subcommand (a build tree's binary on the GPU box) and the CUDA test.

use std::sync::atomic::Ordering;

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// One case: outputs, those whose bits differ, and the best times (seconds).
#[derive(Clone, Debug)]
pub struct Check {
    pub name: String,
    pub cols: i64,
    pub group: i64,
    pub outputs: usize,
    pub differing: usize,
    /// Whether the server runs this case on the op ([`takes_shape`]); ggml's bits are only
    /// promised there.
    pub taken: bool,
    pub ggml_secs: f64,
    pub op_secs: f64,
}

/// xorshift64*, seeded.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// In [-1, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// `blocks` blocks of `bytes` bytes: small scales, every bit of the 6-bit scales, mins and codes
/// random.
pub(super) fn weights(blocks: usize, bytes: usize, seed: u64) -> Vec<u8> {
    let mut r = Rng::new(seed);
    let mut out = Vec::with_capacity(blocks * bytes);
    for _ in 0..blocks {
        for v in [0.0001 + 0.00005 * r.unit(), 0.0008 + 0.0004 * r.unit()] {
            // SAFETY: a plain conversion.
            out.extend_from_slice(&unsafe { ffi::ggml_fp32_to_fp16(v) }.to_le_bytes());
        }
        while !out.len().is_multiple_of(bytes) {
            out.extend_from_slice(&((r.next() >> 24) as u32).to_le_bytes());
        }
    }
    out
}

/// `n` columns of `k` values of several magnitudes, one of zeros, with one large value.
pub(super) fn input(k: usize, n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed);
    let mut xs: Vec<f32> = (0..k * n)
        .map(|i| r.unit() * 4f32.powi((i / k % 5) as i32 - 2))
        .collect();
    xs[32..64].fill(0.0);
    xs[k..2 * k].fill(0.0);
    xs[k / 2 + 7] = 300.0;
    xs
}

fn err(e: impl ToString) -> String {
    e.to_string()
}

/// ggml's output and the op's for the F32 input `xs`, and the best time of each over `rounds`.
fn run(
    gpu: &mut Backend,
    dims: [i64; 2],
    xs: &[f32],
    rounds: usize,
    build: impl for<'c> Fn(&'c Context, Tensor<'c>, bool) -> Tensor<'c>,
) -> Result<(usize, usize, [f64; 2]), String> {
    let mut outs: Vec<Vec<f32>> = Vec::new();
    let mut best = [f64::MAX; 2];
    for op in [false, true] {
        let ctx = Context::new(32, 32);
        // An output too: the allocator would give an input's memory to `y`, and the next round
        // would read the last one's sums.
        let x = ctx.new_tensor(types::F32, &dims).as_input().as_output();
        let y = build(&ctx, x, op).as_output();
        let mut graph = ctx.new_graph(32);
        graph.expand(y);
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .map_err(err)?;
        x.set_f32(xs);
        for _ in 0..rounds + 1 {
            let t = std::time::Instant::now();
            gpu.compute(&graph).map_err(err)?;
            best[op as usize] = best[op as usize].min(t.elapsed().as_secs_f64());
        }
        outs.push(y.to_f32());
    }
    let differing = (outs[0].iter().zip(&outs[1]))
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    Ok((outs[0].len(), differing, best))
}

/// Every weight shape of `shapes` (`(k, rows)`) of the type `ty` and the FFN of `ffn` (`(n_embd, n_ff)`) at every
/// step size of `cols` and group of `groups` column tiles (0: the op's own).
pub fn check(
    gpu: &mut Backend,
    ty: ffi::ggml_type,
    shapes: &[(i64, i64)],
    ffn: Option<(i64, i64)>,
    cols: &[i64],
    groups: &[i64],
    rounds: usize,
) -> Result<Vec<Check>, String> {
    let block = block_bytes(ty).ok_or("not a weight type of the op")?;
    // Before a weight is allocated.
    let min = min_cols(ty);
    if let Some(n) = cols.iter().find(|&&n| n < min) {
        return Err(format!(
            "{n} columns: the op takes {min} or more of this type"
        ));
    }
    let ffn_shapes = ffn.map_or(vec![], |(embd, ff)| vec![(embd, ff), (ff, embd)]);
    for &(k, rows) in shapes.iter().chain(&ffn_shapes) {
        if let Some(n) = cols.iter().find(|&&n| !dims_fit(k, rows, n)) {
            return Err(format!("{k} x {rows}, {n} columns: past the op's limits"));
        }
    }
    if ffn.is_some_and(|(embd, _)| embd < MIN_NORM) {
        return Err(format!("the FFN's norm takes {MIN_NORM} values or more"));
    }
    if let Some(g) = groups.iter().find(|&&g| !(0..1 << 24).contains(&g)) {
        return Err(format!("a group of {g} column tiles"));
    }
    let mut out = Vec::new();
    let mut each = |gpu: &mut Backend,
                    name: String,
                    k: i64,
                    taken: &dyn Fn(i64) -> bool,
                    build: &dyn for<'c> Fn(&'c Context, Tensor<'c>, bool) -> Tensor<'c>|
     -> Result<(), String> {
        for &n in cols {
            let xs = input(k as usize, n as usize, (k + n) as u64);
            for &g in groups {
                // One of all the step's column tiles is the largest there is (and times the row
                // tiles, the grid's size, it fits the kernel's integers).
                GROUP.store(g.min(n_padded(n) / TILE), Ordering::Relaxed);
                let r = run(gpu, [k, n], &xs, rounds, build);
                let used = group(k);
                GROUP.store(0, Ordering::Relaxed);
                let (outputs, differing, [ggml_secs, op_secs]) = r?;
                out.push(Check {
                    name: name.clone(),
                    cols: n,
                    group: used,
                    outputs,
                    differing,
                    taken: taken(n),
                    ggml_secs,
                    op_secs,
                });
            }
        }
        Ok(())
    };
    let load = |gpu: &Backend, ctx: &Context, ws: &[Tensor<'_>]| -> Result<(), String> {
        ctx.alloc_tensors(gpu.buffer_type()).map_err(err)?;
        for (i, w) in ws.iter().enumerate() {
            let blocks = (w.ne()[0] / QK * w.ne()[1]) as usize;
            w.set_bytes(&weights(blocks, block, 2000 + i as u64));
        }
        Ok(())
    };
    for &(k, rows) in shapes {
        let ctx = Context::new(2, 0);
        let w = ctx.new_tensor(ty, &[k, rows]);
        load(gpu, &ctx, &[w])?;
        // The weight outlives every graph of this block; `wrap` names the graph's context.
        let taken = |n| takes_shape(w, n);
        let w = w.raw();
        each(gpu, format!("{k}x{rows}"), k, &taken, &move |c, x, op| {
            let w = c.wrap(w);
            if op {
                mul_mat_q(c, w, quantize(c, x), x.ne()[1])
            } else {
                c.mul_mat(w, x)
            }
        })?;
    }
    if let Some((embd, ff)) = ffn {
        let ctx = Context::new(5, 0);
        let up = |k, rows| ctx.new_tensor(ty, &[k, rows]);
        let ws = [up(embd, ff), up(embd, ff), up(ff, embd)];
        let nw = ctx.new_tensor(types::F32, &[embd]);
        load(gpu, &ctx, &ws)?;
        let mut r = Rng::new(7);
        nw.set_f32(&(0..embd).map(|_| 1.0 + 0.5 * r.unit()).collect::<Vec<_>>());
        let raw = [ws[0].raw(), ws[1].raw(), ws[2].raw(), nw.raw()];
        let taken = |n| ws.iter().all(|&w| takes_shape(w, n));
        each(
            gpu,
            format!("ffn {embd}-{ff}"),
            embd,
            &taken,
            &move |c, x, op| {
                let [gate, up, down, nw] = raw.map(|t| c.wrap(t));
                let n = x.ne()[1];
                if op {
                    let xq = quantize_norm(c, x, nw, 1e-5);
                    let act = if pair_fits(gate, up, n) {
                        mul_mat_swiglu_q(c, gate, up, xq, n)
                    } else {
                        let of = |w| mul_mat_q(c, w, xq, n);
                        quantize(c, c.swiglu_split(of(gate), of(up)))
                    };
                    mul_mat_q(c, down, act, n)
                } else {
                    let h = c.mul(c.rms_norm(x, 1e-5), nw);
                    let act = c.swiglu_split(c.mul_mat(gate, h), c.mul_mat(up, h));
                    c.mul_mat(down, act)
                }
            },
        )?;
    }
    Ok(out)
}
