//! `legion mmq-few-bench`: the few-row MMQ expert op (#1414) against ggml's `mul_mat_id` on one GPU
//! (a development tool, so a build tree's release binary can check and time it on the box it runs
//! on; pick the GPU with `CUDA_VISIBLE_DEVICES`).

use clap::Args;
use legion::model::core::mmq_few::bench::{self, Config};

#[derive(Args)]
pub struct MmqFewBenchArgs {
    /// Tokens per step, comma separated (1-24).
    #[arg(long, value_delimiter = ',', default_values_t = [2, 4, 8, 12, 16, 24])]
    tokens: Vec<usize>,
    /// Timed rounds (the best counts; the two take turns within a round).
    #[arg(long, default_value_t = 5)]
    rounds: usize,
    /// Copies of the expert stacks a graph holds, one op each.
    #[arg(long, default_value_t = 4)]
    layers: usize,
    /// Cases to run, by a part of their name (e.g. MXFP4); all when not given.
    #[arg(long, value_delimiter = ',')]
    cases: Vec<String>,
}

pub fn run(args: MmqFewBenchArgs) -> anyhow::Result<()> {
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    let cfg = Config {
        layers: args.layers,
        toks: args.tokens,
        rounds: args.rounds,
        cases: args.cases,
        ..Config::default()
    };
    let rows = bench::run(&mut gpu, &cfg).map_err(anyhow::Error::msg)?;
    // GB/s: the distinct experts' bytes over each kernel's time; err: RMS error against the f32
    // reference over its RMS.
    println!(
        "{:<11} {:>6} {:>8} {:>9} {:>9} {:>8} {:>6} {:>6} {:>10} {:>10}",
        "case", "tokens", "MB", "ggml µs", "op µs", "op/ggml", "ggml", "op", "ggml err", "op err"
    );
    for r in &rows {
        let gbs = |s: f64| r.bytes / s / 1e9;
        println!(
            "{:<11} {:>6} {:>8.1} {:>9.1} {:>9.1} {:>8.3} {:>6.0} {:>6.0} {:>10.2e} {:>10.2e}",
            r.case,
            r.n_tok,
            r.bytes / 1e6,
            r.secs[0] * 1e6,
            r.secs[1] * 1e6,
            r.secs[1] / r.secs[0],
            gbs(r.secs[0]),
            gbs(r.secs[1]),
            r.err[0],
            r.err[1],
        );
    }
    Ok(())
}
