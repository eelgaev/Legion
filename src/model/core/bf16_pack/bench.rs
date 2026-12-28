//! The packed matmuls against ggml's `mul_mat` and Legion's kernel for the plain weights
//! ([`dense_mv`]) on a checkpoint's own BF16 matrices (#1422), steps of 1 to 16 tokens on one
//! GPU: every output's bits compared, and all timed per matrix. Used by `legion
//! bf16-pack-bench` (a build tree's binary on the GPU box).

use super::{MIN_CC, ROW_LENGTHS, mul_mat, mul_mats, pack, unpack};
use crate::ggml::{Backend, ComputeAllocator, Context, Tensor, types};
use crate::model::dense_mv;
use crate::safetensors::Checkpoint;

/// The variants for `n` tokens: ggml's matmul, then for one token the op with 1 and 2 rows a CTA,
/// for more what a step runs on the plain weights, and the op.
pub fn variants(n: usize) -> [&'static str; 3] {
    match n {
        1 => ["ggml", "pack r1", "pack r2"],
        _ => ["ggml", "plain", "pack"],
    }
}

/// The matrices of one name pattern.
#[derive(Clone, Debug)]
pub struct Row {
    pub k: usize,
    pub rows: usize,
    pub tensors: usize,
    /// Tokens in the step.
    pub tokens: usize,
    /// BF16 bytes and packed bytes of all of them.
    pub bytes: usize,
    pub packed: usize,
    /// Per variant: best and median seconds of a round over all the matrices.
    pub best: [f64; 3],
    pub median: [f64; 3],
    /// Outputs whose bits differ from ggml's, per variant, of `outputs`.
    pub differ: [usize; 3],
    pub outputs: usize,
}

/// xorshift values in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// An error where CUDA device `dev` cannot run the packed kernels: they trap instead of falling
/// back.
fn supported(dev: usize) -> Result<(), String> {
    if !crate::hw::per_device::cc(dev).is_some_and(|cc| cc >= MIN_CC) {
        return Err("the packed matmuls need a GPU of compute capability 9.0 or newer".into());
    }
    crate::hw::cuda_arch::check(dev, || format!("CUDA{dev}")).map_or(Ok(()), Err)
}

/// Every BF16 matrix of `ck` whose name ends in `suffix` (language model layers and head only),
/// for each token count of `tokens`: `rounds` timed rounds over the [`variants`], forth and back
/// (A B C C B A). `gpu` is CUDA device 0.
pub fn run(
    gpu: &mut Backend,
    ck: &Checkpoint,
    suffix: &str,
    tokens: &[usize],
    rounds: usize,
) -> Result<Vec<Row>, String> {
    supported(0)?;
    let infos: Vec<_> = ck
        .tensors()
        .into_iter()
        .filter(|t| {
            t.name.ends_with(suffix)
                && t.shape.len() == 2
                && t.dtype.name() == "BF16"
                && !t.name.contains("visual")
                && !t.name.starts_with("mtp.")
        })
        .collect();
    let first = infos.first().ok_or(format!("no BF16 matrix {suffix}"))?;
    let (rows, k) = (first.shape[0] as usize, first.shape[1] as usize);
    if !ROW_LENGTHS.contains(&k) || infos.iter().any(|t| t.shape[..] != first.shape[..]) {
        return Err(format!("{suffix}: shapes"));
    }
    let n = infos.len();
    let mut raws = Vec::new();
    let mut packs = Vec::new();
    for t in &infos {
        let raw = ck.data(&t.name).map_err(|e| e.to_string())?;
        let w: Vec<u16> = raw
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        let p = pack(k, &w).ok_or(format!("{} does not pack", t.name))?;
        if unpack(&p, k, rows) != w {
            return Err(format!("{}: unpacked values differ", t.name));
        }
        raws.push(raw);
        packs.push(p);
    }
    let wctx = Context::new(2 * n + 2, 0);
    let ws: Vec<(Tensor<'_>, Tensor<'_>)> = packs
        .iter()
        .map(|p| {
            (
                wctx.new_tensor(types::BF16, &[k as i64, rows as i64]),
                wctx.new_tensor(types::I32, &[p.len() as i64 / 4]),
            )
        })
        .collect();
    wctx.alloc_tensors(gpu.buffer_type())
        .map_err(|e| e.to_string())?;
    for ((w, p), (raw, pack)) in ws.iter().zip(raws.iter().zip(&packs)) {
        w.set_bytes(raw);
        p.set_bytes(pack);
    }
    let packed = packs.iter().map(Vec::len).sum();
    (tokens.iter())
        .map(|&t| run_tokens(gpu, &ws, [k, rows, t], packed, rounds))
        .collect()
}

/// [`run`] for the matrices `ws` (plain and packed) of `rows` rows of `k` values and `nt` tokens.
fn run_tokens(
    gpu: &mut Backend,
    ws: &[(Tensor<'_>, Tensor<'_>)],
    [k, rows, nt]: [usize; 3],
    packed: usize,
    rounds: usize,
) -> Result<Row, String> {
    let n = ws.len();
    let ctxs = [(); 3].map(|_| Context::new(2 * n + 8, 2 * n + 8));
    let mut graphs = Vec::new();
    for (vi, ctx) in ctxs.iter().enumerate() {
        let x = ctx.new_tensor(types::F32, &[k as i64, nt as i64]);
        // Read again by every run of the graph: its memory may not be given to an output.
        let x = x.as_input().as_output();
        let mut graph = ctx.new_graph(2 * n + 4);
        let mut outs = Vec::new();
        for &(w, p) in ws {
            let y = match (vi, nt) {
                (0, _) => ctx.mul_mat(w, x),
                (1, 2..) if dense_mv::fits(w, x) => dense_mv::mul_mat(ctx, &[w], x)[0],
                (_, 2..) if dense_mv::fits(w, x) => mul_mats(ctx, &[(p, rows)], x)[0],
                (_, 2..) => return Err(format!("{nt} tokens: shapes")),
                _ => mul_mat(ctx, p, rows, x, [1, 1, 2][vi]),
            };
            let y = y.as_output();
            graph.expand(y);
            // A short node behind it that starts after it ends, as in a step: without one the
            // matmuls overlap (they start early and need nothing of each other).
            graph.expand(ctx.scale(y, 1.5).as_output());
            outs.push(y);
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .map_err(|e| e.to_string())?;
        graphs.push((x, graph, outs));
    }
    let mut row = Row {
        k,
        rows,
        tensors: n,
        bytes: n * k * rows * 2,
        packed,
        tokens: nt,
        best: [0.0; 3],
        median: [0.0; 3],
        differ: [0; 3],
        outputs: 0,
    };
    // The bits, over inputs of small and large spread.
    for seed in 0..4u64 {
        let xs: Vec<f32> = noise(k * nt, 11 + seed)
            .iter()
            .map(|v| if seed % 2 == 0 { *v } else { v * v * v * 40.0 })
            .collect();
        let mut want: Vec<u32> = Vec::new();
        for (vi, (x, graph, outs)) in graphs.iter().enumerate() {
            x.set_f32(&xs);
            gpu.compute(graph).map_err(|e| e.to_string())?;
            let got: Vec<u32> = outs
                .iter()
                .flat_map(|o| o.to_f32())
                .map(f32::to_bits)
                .collect();
            if vi == 0 {
                want = got;
                row.outputs += want.len();
            } else {
                row.differ[vi] += got.iter().zip(&want).filter(|(a, b)| a != b).count();
            }
        }
    }
    let mut times: [Vec<f64>; 3] = Default::default();
    for _ in 0..rounds.max(1) {
        for vi in (0..3).chain((0..3).rev()) {
            let t = std::time::Instant::now();
            gpu.compute(&graphs[vi].1).map_err(|e| e.to_string())?;
            times[vi].push(t.elapsed().as_secs_f64());
        }
    }
    for (vi, t) in times.iter_mut().enumerate() {
        t.sort_by(f64::total_cmp);
        row.best[vi] = t[0];
        row.median[vi] = t[t.len() / 2];
    }
    Ok(row)
}
