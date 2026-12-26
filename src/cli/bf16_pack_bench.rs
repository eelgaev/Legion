//! `legion bf16-pack-bench`: one-token matvecs over a checkpoint's BF16 matrices, as ggml's
//! `mul_mat` and packed to 12 bits a value, timed on one GPU with every output's bits compared
//! (#1422; a development tool).

use clap::Args;
use legion::model::core::bf16_pack::bench::{VARIANTS, run as bench};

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
    /// Timed rounds, each every variant forth and back.
    #[arg(long, default_value_t = 10)]
    rounds: usize,
}

pub fn run(args: Bf16PackBenchArgs) -> anyhow::Result<()> {
    let ck = legion::safetensors::Checkpoint::open(&args.model)?;
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    let mut differ = 0;
    for t in &args.tensors {
        let r = bench(&mut gpu, &ck, t, args.rounds).map_err(anyhow::Error::msg)?;
        println!(
            "{t}: {} x [{}, {}], {:.1} MB, packed {:.1} MB ({:.3} bits a value)",
            r.tensors,
            r.k,
            r.rows,
            r.bytes as f64 / 1e6,
            r.packed as f64 / 1e6,
            16.0 * r.packed as f64 / r.bytes as f64
        );
        for (i, v) in VARIANTS.iter().enumerate() {
            let us = |s: f64| s * 1e6 / r.tensors as f64;
            let read = if i == 0 { r.bytes } else { r.packed } as f64 / 1e9;
            println!(
                "  {v:<8} best {:>8.1} us, median {:>8.1} us a matrix ({:.3} of ggml's), reads {:>6.1} GB/s, \
                 as BF16 {:>6.1} GB/s, {} of {} outputs differ",
                us(r.best[i]),
                us(r.median[i]),
                r.median[i] / r.median[0],
                read / r.median[i],
                r.bytes as f64 / 1e9 / r.median[i],
                r.differ[i],
                r.outputs
            );
            differ += r.differ[i];
        }
    }
    anyhow::ensure!(differ == 0, "{differ} outputs differ from ggml's bits");
    Ok(())
}
