//! `legion q4k-mm-check`: the Q4_K prompt op (#1460), its bits and time against ggml's
//! `mul_mat` on one GPU (a development tool, so a build tree's release binary can check the box
//! it runs on; pick the GPU with `CUDA_VISIBLE_DEVICES`).

use anyhow::Context as _;
use clap::Args;
use legion::model::q4k_mm::check;

#[derive(Args)]
pub struct Q4kMmCheckArgs {
    /// Q4_K weight shapes `k x rows`, comma separated; default: Muse Glimmer 1.5 30B's.
    #[arg(
        long,
        value_delimiter = ',',
        default_values = ["6656x19968", "19968x6656", "6656x4096", "4096x6656"]
    )]
    weights: Vec<String>,
    /// The FFN's `n_embd x n_ff`, from its norm to its down matmul.
    #[arg(long, default_value = "6656x19968")]
    ffn: String,
    /// Columns (tokens) per step, comma separated (512 or more).
    #[arg(long, value_delimiter = ',', default_values_t = [1024, 4095, 4096])]
    cols: Vec<i64>,
    /// Column tiles per raster group, comma separated (0: the op's own).
    #[arg(long, value_delimiter = ',', default_values_t = [0])]
    groups: Vec<i64>,
    /// Timed rounds per case.
    #[arg(long, default_value_t = 3)]
    rounds: usize,
}

fn shape(s: &str) -> anyhow::Result<(i64, i64)> {
    let (k, rows) = s.split_once('x').context("want KxROWS")?;
    Ok((k.trim().parse()?, rows.trim().parse()?))
}

pub fn run(args: Q4kMmCheckArgs) -> anyhow::Result<()> {
    super::bench_gpu::require("q4k-mm-check", super::bench_gpu::Needs::AtLeast(80))?;
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    let shapes = (args.weights.iter())
        .map(|s| shape(s))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let ffn = Some(shape(&args.ffn)?);
    let cases = check::check(
        &mut gpu,
        &shapes,
        ffn,
        &args.cols,
        &args.groups,
        args.rounds,
    )
    .map_err(anyhow::Error::msg)?;
    println!(
        "{:>16} {:>5} {:>5} {:>10} {:>9} {:>9} {:>9} {:>6} {:>5}",
        "weight", "cols", "group", "outputs", "differing", "ggml ms", "op ms", "ratio", "taken"
    );
    for c in &cases {
        println!(
            "{:>16} {:>5} {:>5} {:>10} {:>9} {:>9.3} {:>9.3} {:>6.3} {:>5}",
            c.name,
            c.cols,
            c.group,
            c.outputs,
            c.differing,
            c.ggml_secs * 1e3,
            c.op_secs * 1e3,
            c.op_secs / c.ggml_secs,
            c.taken,
        );
    }
    let bad = cases.iter().filter(|c| c.taken && c.differing > 0).count();
    anyhow::ensure!(bad == 0, "{bad} cases differ from ggml's bits");
    let taken = cases.iter().filter(|c| c.taken).count();
    anyhow::ensure!(
        taken > 0,
        "the server takes none of these cases on this GPU"
    );
    println!("all bits equal to ggml's in the {taken} cases the server takes");
    Ok(())
}
