//! `legion bf16-pack-bench`: matmuls of 1 to 16 tokens over a checkpoint's BF16 matrices, plain
//! and packed to 12 bits a value, timed on one GPU with every output's bits compared
//! (#1422; a development tool).

use clap::Args;
use legion::model::core::bf16_pack::bench::{run as bench, variants};

#[derive(Args)]
pub struct Bf16PackBenchArgs {
    /// The safetensors checkpoint's directory.
    #[arg(long)]
    model: std::path::PathBuf,
    /// Name endings of the matrices to run, comma separated (each: all its layers' matrices).
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "linear_attn.in_proj_qkv.weight"
    )]
    tensors: Vec<String>,
    /// Tokens a step, comma separated (1 to 16).
    #[arg(long, value_delimiter = ',', default_value = "1",
        value_parser = clap::value_parser!(u8).range(1..=16))]
    tokens: Vec<u8>,
    /// Timed rounds, each every variant forth and back.
    #[arg(long, default_value_t = 10)]
    rounds: usize,
}

pub fn run(args: Bf16PackBenchArgs) -> anyhow::Result<()> {
    let ck = legion::safetensors::Checkpoint::open(&args.model)?;
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    let tokens: Vec<usize> = args.tokens.iter().map(|&t| t.into()).collect();
    let mut differ = 0;
    for t in &args.tensors {
        let rows = bench(&mut gpu, &ck, t, &tokens, args.rounds).map_err(anyhow::Error::msg)?;
        for r in rows {
            println!(
                "{t}: {} x [{}, {}], {} tokens, {:.1} MB, packed {:.1} MB ({:.3} bits a value)",
                r.tensors,
                r.k,
                r.rows,
                r.tokens,
                r.bytes as f64 / 1e6,
                r.packed as f64 / 1e6,
                16.0 * r.packed as f64 / r.bytes as f64
            );
            // What a step runs on the plain weights: ggml's matmul at one token.
            let today = r.median[usize::from(r.tokens > 1)];
            for (i, v) in variants(r.tokens).iter().enumerate() {
                let us = |s: f64| s * 1e6 / r.tensors as f64;
                println!(
                    "  {v:<8} best {:>8.1} us, median {:>8.1} us a matrix ({:.3} of the plain step's), \
                     as BF16 {:>6.1} GB/s, {} of {} outputs differ",
                    us(r.best[i]),
                    us(r.median[i]),
                    r.median[i] / today,
                    r.bytes as f64 / 1e9 / r.median[i],
                    r.differ[i],
                    r.outputs
                );
                differ += r.differ[i];
            }
        }
    }
    anyhow::ensure!(differ == 0, "{differ} outputs differ from ggml's bits");
    Ok(())
}
