//! `legion pair-sum-bench`: the all-reduce between GPUs 0 and 1 that `--tp 2`'s ranks sum
//! through (#1467), alone: microseconds a sum by size, launched one by one and captured, with
//! every value checked (a development tool).

use clap::Args;

#[derive(Args)]
pub struct PairSumBenchArgs {
    /// Bytes per sum, comma separated (one Flash-Next token is 10240).
    #[arg(long, value_delimiter = ',', default_values_t = [10240, 40960, 71680, 163840, 1146880, 5242880, 20971520])]
    bytes: Vec<usize>,
    /// Sums per graph.
    #[arg(long, default_value_t = 96)]
    sums: usize,
    /// Timed rounds.
    #[arg(long, default_value_t = 40)]
    rounds: usize,
    /// Through pinned host memory even where the GPUs reach each other.
    #[arg(long)]
    host: bool,
}

#[cfg(feature = "cuda")]
pub fn run(args: PairSumBenchArgs) -> anyhow::Result<()> {
    use legion::model::core::pair::sum::bench::{self, Config};
    anyhow::ensure!(
        args.sums > 0 && args.rounds > 0 && args.bytes.iter().all(|&b| b >= 4),
        "--sums, --rounds and --bytes need positive values"
    );
    // SAFETY: before CUDA starts, no other thread runs yet: captures need ggml's own graphs off.
    unsafe { std::env::set_var("GGML_CUDA_DISABLE_GRAPHS", "1") };
    legion::engine::switches::Switches {
        stage_graphs: Some(true),
        ..Default::default()
    }
    .apply();
    let (host, rows) = bench::run(&Config {
        bytes: args.bytes,
        sums: args.sums,
        rounds: args.rounds,
        host: args.host,
    })?;
    println!(
        "over {}",
        if host {
            "pinned host memory"
        } else {
            "peer access"
        }
    );
    println!(
        "{:>9} {:<8} {:>10} {:>10} {:>8} {:>9}",
        "bytes", "launch", "median us", "best us", "GB/s", "differing"
    );
    for r in &rows {
        println!(
            "{:>9} {:<8} {:>10.2} {:>10.2} {:>8.2} {:>9}",
            r.bytes,
            if r.captured { "captured" } else { "single" },
            r.median_us,
            r.best_us,
            r.bytes as f64 / r.median_us / 1e3,
            r.differing
        );
    }
    let bad: usize = rows.iter().map(|r| r.differing).sum();
    anyhow::ensure!(bad == 0, "{bad} values differ");
    Ok(())
}

#[cfg(not(feature = "cuda"))]
pub fn run(_: PairSumBenchArgs) -> anyhow::Result<()> {
    anyhow::bail!("needs a CUDA build")
}
