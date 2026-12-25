//! `legion q4k-mmq-check`: the streaming Q4_K op of 9-128 columns (#1460), its bits and time
//! against ggml's `mul_mat` on one GPU (a development tool, so a build tree's release binary can
//! check the box it runs on; pick the GPU with `CUDA_VISIBLE_DEVICES`).

use clap::Args;
use legion::model::core::q4k_mmq::{ROWS, STAGES, Variant, check};

#[derive(Args)]
pub struct Q4kMmqCheckArgs {
    /// Q4_K weight shapes `k x rows`, comma separated; default: Muse Glimmer 1.5 30B's (gate/up,
    /// down, Q and the attention gate, the attention output, K and V, the head).
    #[arg(
        long,
        value_delimiter = ',',
        default_values = ["6656x19968", "19968x6656", "6656x4096", "4096x6656", "6656x256", "6656x202048"]
    )]
    weights: Vec<String>,
    /// Columns (tokens) per step, comma separated (9-128).
    #[arg(long, value_delimiter = ',', default_values_t = [9, 16, 24, 32, 48, 64, 96, 128])]
    cols: Vec<usize>,
    /// CTAs per SM, comma separated; default: the variant the server runs.
    #[arg(long, value_delimiter = ',')]
    warps: Vec<usize>,
    /// Weight rows of a CTA (16: one warp, up to 32 columns; 64: from 17 columns; 128: 17-64; both
    /// two or three stages), comma separated; with --warps, which skips the pairs that are not built.
    #[arg(long, value_delimiter = ',', default_values_t = [16])]
    rows: Vec<usize>,
    /// Ring depths (2-4), comma separated; with --warps.
    #[arg(long, value_delimiter = ',', default_values_t = [2])]
    stages: Vec<usize>,
    /// L2 prefetches, comma separated: units (256 values) of a warp's rows at a time, 0 none, -1
    /// a block's whole rows when it starts, -2 also the next block's; with --warps.
    #[arg(long, value_delimiter = ',', default_values_t = [4], allow_hyphen_values = true)]
    ahead: Vec<i32>,
    /// Timed rounds per case (0: bits only).
    #[arg(long, default_value_t = 10)]
    rounds: usize,
    /// Weight bytes per timed graph (copies of the weight up to this).
    #[arg(long, default_value_t = 512 << 20)]
    min_bytes: usize,
}

fn gpu_sms() -> i64 {
    #[cfg(feature = "cuda")]
    if let Some(c) = legion::residency::cuda::caps(0) {
        return c.sms as i64;
    }
    0
}

pub fn run(args: Q4kMmqCheckArgs) -> anyhow::Result<()> {
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    if std::env::var_os("GGML_CUDA_DISABLE_GRAPHS").is_some() {
        legion::ggml::stage_graph::set_safe_ops(legion::model::core::stage_ops::capture_safe);
        legion::ggml::stage_graph::set_enabled(true);
    }
    let sms = gpu_sms();
    anyhow::ensure!(sms > 0, "cannot query the GPU's SM count");
    anyhow::ensure!(
        args.stages.iter().all(|s| STAGES.contains(s))
            && args.rows.iter().all(|r| ROWS.contains(r))
            && !args.warps.contains(&0),
        "--stages: {STAGES:?}; --rows: {ROWS:?}; --warps: 1 or more"
    );
    let mut variants = Vec::new();
    for &warps in &args.warps {
        for &rows in &args.rows {
            for &stages in &args.stages {
                variants.extend(args.ahead.iter().map(|&ahead| Variant {
                    warps,
                    rows,
                    stages,
                    ahead,
                }));
            }
        }
    }
    let weights = args
        .weights
        .iter()
        .map(|s| {
            let (k, rows) = s
                .split_once('x')
                .ok_or_else(|| anyhow::anyhow!("weight {s}: want KxROWS"))?;
            Ok((k.trim().parse::<usize>()?, rows.trim().parse::<usize>()?))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let rows = check::check(
        &mut gpu,
        sms,
        &variants,
        &weights,
        &args.cols,
        args.rounds,
        args.min_bytes,
    )
    .map_err(anyhow::Error::msg)?;
    println!(
        "{:>6} {:>7} {:>4} {:>8} {:>5} {:>9} {:>9} {:>9} {:>9} {:>7} {:>9} {:>9}",
        "k",
        "rows",
        "cols",
        "shape",
        "ahead",
        "outputs",
        "differing",
        "ggml us",
        "op us",
        "ratio",
        "ggml GB/s",
        "op GB/s"
    );
    let gbs = |bytes: usize, s: f64| if s > 0.0 { bytes as f64 / s / 1e9 } else { 0.0 };
    for c in &rows {
        println!(
            "{:>6} {:>7} {:>4} {:>8} {:>5} {:>9} {:>9} {:>9.2} {:>9.2} {:>7.3} {:>9.1} {:>9.1}",
            c.k,
            c.rows,
            c.cols,
            format!(
                "{}x{}x{}",
                c.variant.warps, c.variant.rows, c.variant.stages
            ),
            c.variant.ahead,
            c.outputs,
            c.differing,
            c.ggml_secs * 1e6,
            c.op_secs * 1e6,
            if c.ggml_secs > 0.0 {
                c.op_secs / c.ggml_secs
            } else {
                0.0
            },
            gbs(c.bytes, c.ggml_secs),
            gbs(c.bytes, c.op_secs),
        );
    }
    let bad = rows.iter().filter(|c| c.differing > 0).count();
    anyhow::ensure!(bad == 0, "{bad} cases differ from ggml's bits");
    println!("all bits equal to ggml's ({sms} SMs)");
    Ok(())
}
