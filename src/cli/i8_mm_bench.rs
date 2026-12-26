//! `legion i8-mm-bench`: the W8A8 prompt GEMMs of int8-row weights (#1392), the cp.async GEMMs
//! against the TMA GEMMs over a Basalt pack's projection shapes, timed on one GPU with their
//! bits compared (a development tool, so a build tree's release binary can measure the box it
//! runs on; pick the GPU with `CUDA_VISIBLE_DEVICES`).

use clap::Args;
use legion::model::i8_mm::{
    TMA_MIN_N,
    bench::{self, Config},
};

use super::bench_gpu::{Needs, require};

#[derive(Args)]
pub struct I8MmBenchArgs {
    /// Token counts of the step, comma separated (default 4096; with --gemv 1,2,4,8; with --few
    /// 9,12,16,24,32).
    #[arg(long, value_delimiter = ',')]
    tokens: Vec<i64>,
    /// Weight shapes as MxK (output rows x inputs), comma separated (default: Qwen4-35B-A3B's
    /// 8192x2048, 4096x2048, 2048x4096, 2048x512, 512x2048).
    #[arg(long, value_delimiter = ',')]
    shapes: Vec<String>,
    /// GEMMs per timed graph, each with a weight of its own.
    #[arg(long, default_value_t = 6)]
    copies: usize,
    /// Timed rounds (the best counts; the variants take turns within a round).
    #[arg(long, default_value_t = 10)]
    rounds: usize,
    /// Time the F32 GEMV of 1-8 tokens (decode and verify steps) at one, two and four rows a
    /// warp instead (#1394), its bits compared with one row a warp's.
    #[arg(long)]
    gemv: bool,
    /// Time the W8A8 GEMM of 1-32 tokens (verify steps of 9-16 rows) instead: the skinny
    /// cp.async GEMM against the register-fed one with 1, 2 and 4 warps a tile and its pick
    /// (#1394), its bits compared with the skinny GEMM's.
    #[arg(long, conflicts_with = "gemv")]
    few: bool,
}

pub fn run(args: I8MmBenchArgs) -> anyhow::Result<()> {
    // The F32 GEMV runs everywhere, the GEMMs on int8 tensor cores; the default mode forces the
    // TMA GEMMs too in steps they take (4,096 tokens without --tokens).
    if !args.gemv {
        let tma = args.tokens.is_empty() || args.tokens.iter().any(|&n| n >= TMA_MIN_N);
        let min = if tma && !args.few { 90 } else { 80 };
        require("i8-mm-bench", Needs::AtLeast(min))?;
    }
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    let mut cfg = Config {
        copies: args.copies,
        rounds: args.rounds,
        ..Config::default()
    };
    if !args.tokens.is_empty() {
        cfg.tokens = args.tokens.clone();
    } else if args.gemv {
        cfg.tokens = vec![1, 2, 4, 8];
    } else if args.few {
        cfg.tokens = vec![9, 12, 16, 24, 32];
    }
    if !args.shapes.is_empty() {
        cfg.shapes = args
            .shapes
            .iter()
            .map(|s| {
                let (m, k) = s
                    .split_once('x')
                    .ok_or_else(|| anyhow::anyhow!("shape {s}: MxK"))?;
                Ok((m.trim().parse()?, k.trim().parse()?))
            })
            .collect::<anyhow::Result<_>>()?;
    }
    let rows = if args.gemv {
        bench::gemv(&mut gpu, &cfg)
    } else if args.few {
        bench::few(&mut gpu, &cfg)
    } else {
        bench::run(&mut gpu, &cfg)
    }
    .map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        !rows.is_empty(),
        "no token count of {:?} is one this mode times",
        cfg.tokens
    );
    // The reference each variant is timed and compared against.
    let base = if args.gemv {
        "rows1"
    } else if args.few {
        "skinny"
    } else {
        "cpasync"
    };
    println!(
        "{:>6} {:>6} {:>6} {:<8} {:>9} {:>7} {:>8} {:>9}",
        "m", "k", "tokens", "variant", "µs", "TOPS", "vs ref", "differ"
    );
    let mut bad = 0;
    for r in &rows {
        let cp = rows
            .iter()
            .find(|c| c.m == r.m && c.k == r.k && c.tokens == r.tokens && c.variant == base)
            .map_or(f64::NAN, |c| c.secs);
        let ops = 2.0 * (r.m * r.k * r.tokens) as f64;
        println!(
            "{:>6} {:>6} {:>6} {:<8} {:>9.1} {:>7.1} {:>8.3} {:>9}",
            r.m,
            r.k,
            r.tokens,
            r.variant,
            r.secs * 1e6,
            ops / r.secs / 1e12,
            r.secs / cp,
            r.differing
        );
        bad += r.differing;
    }
    anyhow::ensure!(bad == 0, "{bad} outputs differ from the {base} variant's");
    println!("every variant gives the {base} variant's bits");
    Ok(())
}
