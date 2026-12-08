//! `legion q40-wmma-bench`: Q4_0 matmuls of 1-64 columns as ggml's `mul_mat` (MMVQ up to 8
//! columns, MMQ above) and as Legion's tensor-core op, timed on one GPU (#1362; a development
//! tool, so a build tree's release binary can measure the box it runs on; pick the GPU with
//! `CUDA_VISIBLE_DEVICES`). `--check` reports both paths' errors against an F64 reference.

use clap::Args;
use legion::model::core::q40_wmma::bench::{self, Config};

#[derive(Args)]
pub struct Q40WmmaBenchArgs {
    /// Weight shapes as KxROWS (K a multiple of 128, ROWS of 128), comma separated; default:
    /// Gemma 4 31B's matmuls per GPU of two, then its whole FFN.
    #[arg(long, value_delimiter = ',')]
    shapes: Vec<String>,
    /// Columns per step (1-64), comma separated.
    #[arg(long, value_delimiter = ',', default_values_t = [1, 4, 8, 12, 16, 32, 64])]
    cols: Vec<usize>,
    /// Timed rounds (the best counts; the two paths take turns within a round).
    #[arg(long, default_value_t = 5)]
    rounds: usize,
    /// Report each path's error against an F64 reference instead of timing.
    #[arg(long)]
    check: bool,
}

pub fn run(args: Q40WmmaBenchArgs) -> anyhow::Result<()> {
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    let mut cfg = Config {
        cols: args.cols,
        rounds: args.rounds,
        ..Config::default()
    };
    if !args.shapes.is_empty() {
        cfg.shapes = args
            .shapes
            .iter()
            .map(|s| {
                let (k, rows) = s
                    .split_once('x')
                    .ok_or_else(|| anyhow::anyhow!("shape {s}: KxROWS"))?;
                Ok((k.parse()?, rows.parse()?))
            })
            .collect::<anyhow::Result<_>>()?;
    }
    if args.check {
        let rows = bench::accuracy(&mut gpu, &cfg).map_err(anyhow::Error::msg)?;
        println!(
            "{:>6} {:>6} {:>5} {:>10} {:>10} {:>10} {:>10} {:>10} {:>6}",
            "k", "rows", "cols", "ggml rms", "ggml max", "op rms", "op max", "op-ggml", "colinv"
        );
        for a in &rows {
            println!(
                "{:>6} {:>6} {:>5} {:>10.2e} {:>10.2e} {:>10.2e} {:>10.2e} {:>10.2e} {:>6}",
                a.k,
                a.rows,
                a.cols,
                a.ggml_rms,
                a.ggml_max,
                a.op_rms,
                a.op_max,
                a.op_vs_ggml_max,
                a.column_invariant
            );
        }
        return Ok(());
    }
    let rows = bench::run(&mut gpu, &cfg).map_err(anyhow::Error::msg)?;
    println!(
        "{:>6} {:>6} {:>5} {:<5} {:>9} {:>7} {:>8} {:>7}",
        "k", "rows", "cols", "path", "µs", "GB/s", "TFLOPS", "vs ggml"
    );
    let mut reference = 0.0;
    for r in &rows {
        if !r.op {
            reference = r.secs;
        }
        let flops = 2.0 * r.k as f64 * r.rows as f64 * r.cols as f64;
        println!(
            "{:>6} {:>6} {:>5} {:<5} {:>9.1} {:>7.1} {:>8.2} {:>7.3}",
            r.k,
            r.rows,
            r.cols,
            if r.op {
                format!("op/{}", r.splits)
            } else {
                "ggml".to_string()
            },
            r.secs * 1e6,
            r.bytes / r.secs / 1e9,
            flops / r.secs / 1e12,
            r.secs / reference,
        );
    }
    Ok(())
}
