//! `legion fp8-gemv-bench`: the FP8 W8A16 matmuls of decode and verify steps on one GPU, by kernel
//! (#1467): at 1-3 tokens the row-at-once kernel against the plain one, whose bits it must give; at
//! 5-9 tokens the default GEMM against `--fp8-small-batch-gemv`'s and `--fp8-sliced-k`'s kernels,
//! whose sums round in other orders (a development tool; pick the GPU with `CUDA_VISIBLE_DEVICES`).

use clap::Args;
use legion::ggml::{ComputeAllocator, Context, types};
use legion::model::fp8::{self, SmallBatch};

#[derive(Args)]
pub struct Fp8GemvBenchArgs {
    /// Tokens per step, comma separated (1-16, but 4 runs one kernel only).
    #[arg(long, value_delimiter = ',', default_values_t = [1usize, 2, 3, 5, 7, 8])]
    tokens: Vec<usize>,
    /// Weight shapes as `k x rows`, comma separated.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "2560x640,2560x2560,2560x4096,2560x8192,320x2560,2048x2560,4096x2560,2560x248320"
    )]
    shapes: Vec<String>,
    /// Timed calls per kernel and round, each with a weight of its own (big weights: fewer).
    #[arg(long, default_value_t = 48)]
    layers: usize,
    /// Rounds (the best counts; the kernels take turns within a round).
    #[arg(long, default_value_t = 7)]
    rounds: usize,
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

/// The kernels of a step of `n` tokens: name, whether weights load ahead, the small-batch choice.
fn kernels(n: usize) -> Vec<(&'static str, bool, SmallBatch)> {
    let off = SmallBatch::default();
    if n <= 4 {
        return vec![("plain", false, off), ("ahead", true, off)];
    }
    let gemv = SmallBatch { gemv: true, ..off };
    let sliced = SmallBatch {
        sliced_k: true,
        ..off
    };
    vec![
        ("gemm", false, off),
        ("gemv", false, gemv),
        ("sliced", false, sliced),
    ]
}

pub fn run(args: Fp8GemvBenchArgs) -> anyhow::Result<()> {
    anyhow::ensure!(
        args.tokens.iter().all(|n| (1..=16).contains(n)),
        "--tokens takes 1 to 16"
    );
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    println!(
        "{:>6} {:>7} {:>3} {:>7} {:>9} {:>7} {:>7} {:>8}",
        "k", "rows", "n", "kernel", "us/mm", "GB/s", "vs 1st", "differ"
    );
    let mut bad = 0;
    for s in &args.shapes {
        let (k, m) = s
            .split_once('x')
            .ok_or_else(|| anyhow::anyhow!("shape {s:?} is not `k x rows`"))?;
        let (k, m): (usize, usize) = (k.trim().parse()?, m.trim().parse()?);
        // At most 2 GiB of weights.
        let layers = args.layers.clamp(1, ((2usize << 30) / (k * m)).max(1));
        let wctx = Context::new(layers + 1, 0);
        let ws: Vec<_> = (0..layers)
            .map(|_| wctx.new_tensor(types::I8, &[k as i64, m as i64]))
            .collect();
        let sc = wctx.new_tensor(types::F32, &[m as i64]);
        wctx.alloc_tensors(gpu.buffer_type())
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (k * 31 + m) as u64);
        for w in &ws {
            // E4M3 codes without the NaNs (0x7f, 0xff).
            let bytes: Vec<u8> = (0..k * m)
                .map(|_| {
                    let b = (rng.next() >> 24) as u8;
                    if b & 0x7f == 0x7f { b ^ 0x01 } else { b }
                })
                .collect();
            w.set_bytes(&bytes);
        }
        let scales: Vec<f32> = (0..m)
            .map(|j| 2f32.powi(j as i32 % 7 - 3) * (1.0 + (j % 5) as f32 / 4.0))
            .collect();
        sc.set_f32(&scales);
        for &n in &args.tokens {
            let xs: Vec<f32> = (0..k * n)
                .map(|_| ((rng.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
                .collect();
            let kernels = kernels(n);
            let ctxs: Vec<Context> = kernels
                .iter()
                .map(|_| Context::new(4 * layers + 8, 4 * layers + 8))
                .collect();
            let mut graphs = Vec::new();
            for (ctx, &(_, _, small)) in ctxs.iter().zip(&kernels) {
                let x = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
                let mut graph = ctx.new_graph(4 * layers + 8);
                let outs: Vec<_> = ws
                    .iter()
                    .map(|&w| {
                        let y = fp8::mul_mat_small(ctx, w, x, Some(sc), small).as_output();
                        graph.expand(y);
                        y
                    })
                    .collect();
                ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                graphs.push((x, graph, outs));
            }
            let mut reference: Vec<u32> = Vec::new();
            let mut differ = vec![0usize; kernels.len()];
            let mut best = vec![f64::MAX; kernels.len()];
            for round in 0..=args.rounds.max(1) {
                for (vi, (x, graph, outs)) in graphs.iter().enumerate() {
                    fp8::set_gemv_ahead(kernels[vi].1);
                    x.set_f32(&xs);
                    let t = std::time::Instant::now();
                    gpu.compute(graph).map_err(|e| anyhow::anyhow!("{e}"))?;
                    let secs = t.elapsed().as_secs_f64() / layers as f64;
                    if round > 0 {
                        best[vi] = best[vi].min(secs);
                        continue;
                    }
                    let got: Vec<u32> = outs
                        .iter()
                        .flat_map(|o| o.to_f32())
                        .map(f32::to_bits)
                        .collect();
                    if vi == 0 {
                        reference = got;
                    } else {
                        differ[vi] = got.iter().zip(&reference).filter(|(a, b)| a != b).count();
                    }
                }
            }
            for (vi, (name, ..)) in kernels.iter().enumerate() {
                if n <= 4 {
                    bad += usize::from(differ[vi] > 0);
                }
                println!(
                    "{:>6} {:>7} {:>3} {:>7} {:>9.2} {:>7.1} {:>7.3} {:>8}",
                    k,
                    m,
                    n,
                    name,
                    best[vi] * 1e6,
                    (k * m) as f64 / best[vi] / 1e9,
                    best[vi] / best[0],
                    differ[vi],
                );
            }
        }
    }
    anyhow::ensure!(
        bad == 0,
        "{bad} rows at 1-3 tokens differ from the plain kernel"
    );
    println!("1-3 tokens: the plain kernel's bits (from 5 on other sums, \"differ\" is expected)");
    Ok(())
}
