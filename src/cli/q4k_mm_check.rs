//! `legion q4k-mm-check`: the Q4_K (33 columns or more) and Q5_K (512 or more) op (#1460, #1514),
//! its bits and time against ggml's `mul_mat` on one GPU (a development tool, so a build tree's release binary can check the box
//! it runs on; pick the GPU with `CUDA_VISIBLE_DEVICES`).

use anyhow::Context as _;
use clap::Args;
use legion::ggml::types;
use legion::model::q4k_mm::check;

/// Dense weights `(k, rows)` but K and V, the FFN's gate and up first.
const MUSE: &[(i64, i64)] = &[(6656, 19968), (19968, 6656), (6656, 4096), (4096, 6656)];
const QWEN: &[(i64, i64)] = &[
    (5120, 17408),
    (17408, 5120),
    (5120, 10240),
    (5120, 6144),
    (6144, 5120),
    (5120, 12288),
];

#[derive(Args)]
pub struct Q4kMmCheckArgs {
    /// Whose weights: `muse` (Muse Glimmer 1.5 30B, Q4_K), `qwen` (Qwen3.8-27B's Q4_K), `qwen-q5k`
    /// (its Q5_K); comma separated.
    #[arg(long, value_delimiter = ',', default_values = ["muse", "qwen", "qwen-q5k"])]
    models: Vec<String>,
    /// Weight shapes `k x rows` in place of the models', comma separated.
    #[arg(long, value_delimiter = ',')]
    weights: Vec<String>,
    /// The FFN's `n_embd x n_ff`, from its norm to its down matmul, in place of the models'.
    #[arg(long)]
    ffn: Option<String>,
    /// Columns (tokens) per step, comma separated (33 or more for Q4_K, 512 or more for Q5_K).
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
    let mut cases = Vec::new();
    for model in &args.models {
        let (ty, own) = match model.as_str() {
            "muse" => (types::Q4_K, MUSE),
            "qwen" => (types::Q4_K, QWEN),
            "qwen-q5k" => (types::Q5_K, QWEN),
            _ => anyhow::bail!("no model {model}"),
        };
        let shapes = match &args.weights[..] {
            [] => own.to_vec(),
            ws => ws.iter().map(|s| shape(s)).collect::<anyhow::Result<_>>()?,
        };
        let ffn = args.ffn.as_deref().map_or(Ok(own[0]), shape)?;
        let rounds = args.rounds;
        let of = check::check(
            &mut gpu,
            ty,
            &shapes,
            Some(ffn),
            &args.cols,
            &args.groups,
            rounds,
        )
        .map_err(anyhow::Error::msg)?;
        cases.extend(of.into_iter().map(|c| (model, c)));
    }
    println!(
        "{:>8} {:>16} {:>5} {:>5} {:>10} {:>9} {:>9} {:>9} {:>6} {:>5}",
        "model",
        "weight",
        "cols",
        "group",
        "outputs",
        "differing",
        "ggml ms",
        "op ms",
        "ratio",
        "taken"
    );
    for (model, c) in &cases {
        println!(
            "{model:>8} {:>16} {:>5} {:>5} {:>10} {:>9} {:>9.3} {:>9.3} {:>6.3} {:>5}",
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
    let bad = cases
        .iter()
        .filter(|(_, c)| c.taken && c.differing > 0)
        .count();
    anyhow::ensure!(bad == 0, "{bad} cases differ from ggml's bits");
    let taken = cases.iter().filter(|(_, c)| c.taken).count();
    anyhow::ensure!(
        taken > 0,
        "the server takes none of these cases on this GPU"
    );
    println!("all bits equal to ggml's in the {taken} cases the server takes");
    Ok(())
}
