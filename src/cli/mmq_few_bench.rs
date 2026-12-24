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
    /// The Q8_0 dense projections (`--dense-mmq-few`) against ggml's `mul_mat` instead, with the
    /// clamped squared ReLU's bit checks.
    #[arg(long)]
    dense: bool,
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
    let (rows, acts) = if args.dense {
        let d = bench::run_dense(&mut gpu, &cfg).map_err(anyhow::Error::msg)?;
        let acts = d
            .iter()
            .map(|r| Some((r.act_node_bits, r.act_fold_bits)))
            .collect();
        (d.into_iter().map(|r| r.row).collect::<Vec<_>>(), acts)
    } else {
        let rows = bench::run(&mut gpu, &cfg).map_err(anyhow::Error::msg)?;
        let acts = vec![None; rows.len()];
        (rows, acts)
    };
    // GB/s: the distinct experts' bytes (dense: the weight's) over each kernel's time; err: RMS
    // error against the f32 reference over its RMS; act (dense): the clamped squared ReLU's one
    // node == ggml's five nodes, folded == op + node, bit for bit.
    println!(
        "{:<11} {:>6} {:>8} {:>9} {:>9} {:>8} {:>6} {:>6} {:>10} {:>10}",
        "case", "tokens", "MB", "ggml µs", "op µs", "op/ggml", "ggml", "op", "ggml err", "op err"
    );
    for (r, a) in rows.iter().zip(&acts) {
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
        if let Some((node, fold)) = a {
            println!(
                "{:<11} {:>6} act node==ggml {node} folded==node {fold}",
                r.case, r.n_tok
            );
        }
    }
    let bad: Vec<String> = rows
        .iter()
        .zip(&acts)
        .filter_map(|(r, a)| match a {
            Some((node, fold)) if !(*node && *fold) => {
                Some(format!("{} at {} tokens", r.case, r.n_tok))
            }
            _ => None,
        })
        .collect();
    if !bad.is_empty() {
        anyhow::bail!("clamped squared ReLU bit check failed: {}", bad.join(", "));
    }
    Ok(())
}
