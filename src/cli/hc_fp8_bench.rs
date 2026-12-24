//! `legion hc-fp8-bench`: qwen4exp's hyper-connection mixer after its norm on its FP8 copies
//! (`--hc-fp8`), the F32 kernels against `--hc-fp8-mma`'s tensor-core ones, timed on one GPU (#1467; a
//! development tool; pick the GPU with `CUDA_VISIBLE_DEVICES`). "err" is the largest difference from
//! the F32 kernels over the largest output: BF16 activations give about 0.01, a wrong kernel far more.

use clap::Args;
use legion::model::qwen4::hc_fp8::bench;

#[derive(Args)]
pub struct HcFp8BenchArgs {
    /// Tokens per step, comma separated (1-128; past 8 the F32 kernels run once per 8).
    #[arg(long, value_delimiter = ',', default_values_t = [1usize, 2, 3, 4, 5, 7, 8, 12, 16, 24, 28, 32, 48, 64, 80, 112])]
    tokens: Vec<usize>,
    /// The model's width (Qwen3.8-Flash-Next's 2560; Qwen4-35B-A3B: 2048).
    #[arg(long, default_value_t = 2560)]
    width: usize,
    /// The gate's rank (Flash-Next's 320; Qwen4-35B-A3B: 256).
    #[arg(long, default_value_t = 320)]
    rank: usize,
    /// Mixers per timed graph, each with weights of its own.
    #[arg(long, default_value_t = 97)]
    copies: usize,
    /// Timed rounds (the best counts).
    #[arg(long, default_value_t = 10)]
    rounds: usize,
}

pub fn run(args: HcFp8BenchArgs) -> anyhow::Result<()> {
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    let rows = bench::run(
        &mut gpu,
        args.width,
        args.rank,
        &args.tokens,
        args.copies.max(1),
        args.rounds,
    )
    .map_err(anyhow::Error::msg)?;
    // Both matrices, one byte a value.
    let bytes = (2 * 4 * args.width * args.rank) as f64;
    println!(
        "{:>6} {:<6} {:>9} {:>7} {:>8} {:>10}",
        "tokens", "kernel", "us/mixer", "GB/s", "vs fp8", "err"
    );
    let mut first = 1.0;
    for r in &rows {
        if r.kernel == "fp8" {
            first = r.secs;
        }
        println!(
            "{:>6} {:<6} {:>9.2} {:>7.1} {:>8.3} {:>10.2e}",
            r.tokens,
            r.kernel,
            r.secs * 1e6,
            bytes / r.secs / 1e9,
            r.secs / first,
            r.err
        );
    }
    let bad = rows.iter().filter(|r| r.err > 0.05).count();
    anyhow::ensure!(
        bad == 0,
        "{bad} step sizes are too far from the F32 kernels"
    );
    Ok(())
}
