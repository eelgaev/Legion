//! `legion router-tf32-bench`: an F32 MoE router's prompt-step logits as ggml's matmul (cuBLAS,
//! per `--cell` grid cell) and as Legion's TF32 chain on its BF16 copy, timed on one GPU (#1402;
//! a development tool, so a build tree's release binary can measure the box it runs on; pick
//! the GPU with `CUDA_VISIBLE_DEVICES`). `--check` compares every logit's bits instead, for each
//! of the chain's TF32 roundings.

use clap::Args;
use legion::model::core::router_tf32::bench::{self, Config};

#[derive(Args)]
pub struct RouterTf32BenchArgs {
    /// Values per expert row (Qwen4-35B-A3B: 2,048).
    #[arg(long, default_value_t = 2048)]
    k: usize,
    /// Experts (Qwen4-35B-A3B: 256).
    #[arg(long, default_value_t = 256)]
    m: usize,
    /// Step sizes (tokens), comma separated.
    #[arg(long, value_delimiter = ',', default_values_t = [4096, 16384])]
    cols: Vec<usize>,
    /// The grid ggml's matmuls are cut at (`--prompt-step-grid`; 0: one matmul per step).
    #[arg(long, default_value_t = 4096)]
    cell: usize,
    /// Timed rounds (the best counts; ggml and the op take turns within a round).
    #[arg(long, default_value_t = 10)]
    rounds: usize,
    /// The chain's tile shape (0: its own pick, 1: 128 x 128 of 8 warps, 2: 64 x 64, 3: 128 x
    /// 128 of 4 warps, 4: 256 x 64).
    #[arg(long, default_value_t = 0)]
    shape: i32,
    /// Compare the chain's logits with ggml's for each TF32 rounding instead of timing.
    #[arg(long)]
    check: bool,
}

pub fn run(args: RouterTf32BenchArgs) -> anyhow::Result<()> {
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    let cfg = Config {
        k: args.k,
        m: args.m,
        cols: args.cols,
        cell: args.cell,
        rounds: args.rounds,
        shape: args.shape,
    };
    if args.check {
        let checks = bench::check(&mut gpu, &cfg).map_err(anyhow::Error::msg)?;
        println!(
            "{:>6} {:>5} {:>6} {:>5} {:>10} {:>10}",
            "cols", "round", "kslice", "cases", "logits", "differing"
        );
        for c in &checks {
            println!(
                "{:>6} {:>5} {:>6} {:>5} {:>10} {:>10}",
                c.cols, c.round, c.kslice, c.cases, c.logits, c.differing
            );
        }
        return Ok(());
    }
    let rows = bench::run(&mut gpu, &cfg).map_err(anyhow::Error::msg)?;
    let flops = |n: usize| 2.0 * (cfg.k * cfg.m * n) as f64;
    println!(
        "{:>6} {:>9} {:>9} {:>11} {:>11} {:>7}",
        "cols", "ggml µs", "op µs", "ggml TFLOPS", "op TFLOPS", "ratio"
    );
    for r in &rows {
        println!(
            "{:>6} {:>9.1} {:>9.1} {:>11.1} {:>11.1} {:>7.3}",
            r.cols,
            r.ggml_secs * 1e6,
            r.op_secs * 1e6,
            flops(r.cols) / r.ggml_secs / 1e12,
            flops(r.cols) / r.op_secs / 1e12,
            r.op_secs / r.ggml_secs,
        );
    }
    Ok(())
}
