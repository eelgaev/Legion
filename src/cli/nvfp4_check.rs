//! `legion nvfp4-check`: the NVFP4 matmul ops (dense and expert, plain and SwiGLU) on one GPU
//! against an F64 host reference of the decoded weights (#1405: the sm_70 kernels; a development
//! tool, so a build tree's release binary can check the box it runs on; pick the GPU with
//! `CUDA_VISIBLE_DEVICES`).

use clap::Args;
use legion::model::nvfp4_mm::check;

#[derive(Args)]
pub struct Nvfp4CheckArgs {
    /// Dense weight shapes `k x rows`, comma separated; default: GLM-5.3-Flash's dense FFN (gate
    /// and up 4096 x 12288, down 12288 x 4096).
    #[arg(long, value_delimiter = ',', default_values = ["4096x12288", "12288x4096"])]
    dense: Vec<String>,
    /// The experts' gate and up shape `k x rows` (down: the transpose); default: GLM-5.3-Flash's.
    #[arg(long, default_value = "4096x2048")]
    experts: String,
    /// Experts per layer (GLM-5.3-Flash has 288; fewer keep the host reference small).
    #[arg(long, default_value_t = 64)]
    n_expert: usize,
    /// Experts per token.
    #[arg(long, default_value_t = 8)]
    n_used: usize,
    /// Tokens per step, comma separated.
    #[arg(long, value_delimiter = ',', default_values_t = [1, 2, 4, 8, 9, 32, 33, 128, 512])]
    tokens: Vec<usize>,
    /// Timed runs per graph (0: the check alone).
    #[arg(long, default_value_t = 10)]
    rounds: usize,
}

fn shape(s: &str) -> anyhow::Result<(usize, usize)> {
    let (k, m) = s
        .split_once('x')
        .ok_or_else(|| anyhow::anyhow!("shape {s}: want KxROWS"))?;
    Ok((k.trim().parse()?, m.trim().parse()?))
}

pub fn run(args: Nvfp4CheckArgs) -> anyhow::Result<()> {
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    let dense = args
        .dense
        .iter()
        .map(|s| shape(s))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let experts = shape(&args.experts)?;
    let rows = check::check(
        &mut gpu,
        &dense,
        Some(experts),
        args.n_expert,
        args.n_used,
        &args.tokens,
        args.rounds,
    )
    .map_err(anyhow::Error::msg)?;
    println!(
        "{:<11} {:>6} {:>6} {:>6} {:>9} {:>6} {:>10} {:>10} {:>16}",
        "op", "k", "rows", "tokens", "outputs", "bad", "max err", "us", "hash"
    );
    let mut bad = 0;
    for r in &rows {
        println!(
            "{:<11} {:>6} {:>6} {:>6} {:>9} {:>6} {:>10.2e} {:>10.1} {:016x}",
            r.op, r.k, r.m, r.tokens, r.outputs, r.bad, r.max_err, r.us, r.hash
        );
        bad += r.bad;
    }
    anyhow::ensure!(
        bad == 0,
        "{bad} outputs past the tolerance ({:e} of the products' absolute sum)",
        check::TOL
    );
    println!("all outputs within {:e} of the reference", check::TOL);
    Ok(())
}
