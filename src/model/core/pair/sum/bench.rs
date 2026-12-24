//! The all-reduce alone between two GPUs (`legion pair-sum-bench`, #1467): a chain of sums with
//! one small kernel before each, launched one by one and as captured pieces, the values compared
//! with the same chain computed here. The time of a sum is the chain's less the chain's without
//! sums.

use std::sync::Barrier;
use std::time::Instant;

use super::{PairSum, SLOT_BYTES, all_reduce};
use crate::ggml::{ComputeAllocator, Context, GgmlError, backend_by_name, stage_graph, types};

#[derive(Clone, Debug)]
pub struct Config {
    /// Bytes per sum.
    pub bytes: Vec<usize>,
    /// Sums a graph chains (a Flash-Next step has 96).
    pub sums: usize,
    pub rounds: usize,
    /// Through pinned host memory even where the GPUs reach each other.
    pub host: bool,
}

pub struct Row {
    pub bytes: usize,
    pub captured: bool,
    /// Median and best microseconds a sum, the slower rank's.
    pub median_us: f64,
    pub best_us: f64,
    /// Values of either rank that differ from the expected ones.
    pub differing: usize,
}

/// What each rank multiplies its input by before sum `l`: exact products, a different message
/// at every sum, the values bounded.
fn factor(rank: usize, l: usize) -> f32 {
    match (rank, l % 2) {
        (0, 0) => 0.5,
        (_, 0) => 1.5,
        (0, _) => 0.125,
        _ => 0.375,
    }
}

fn input(n: usize) -> Vec<f32> {
    let v = |i: usize| (i.wrapping_mul(2_654_435_761) % 65_521) as f32 / 65_521.0 - 0.5;
    (0..n).map(v).collect()
}

fn expected(n: usize, sums: usize) -> Vec<f32> {
    let mut x = input(n);
    for l in 0..sums {
        for v in &mut x {
            *v = *v * factor(0, l) + *v * factor(1, l);
        }
    }
    x
}

/// Rank `me`'s run times in seconds and how many of its values differ from `want` (after every
/// run). `sum`: none for the chain without sums.
fn rank(
    sum: Option<&PairSum>,
    me: usize,
    n: usize,
    cfg: &Config,
    want: &[f32],
    start: &Barrier,
) -> Result<(Vec<f64>, usize), GgmlError> {
    let mut gpu = backend_by_name(&format!("CUDA{me}"))?;
    let ctx = Context::new(4 * cfg.sums + 8, 4 * cfg.sums + 8);
    let own = Context::new(1, 0);
    let x0 = own.new_tensor(types::F32, &[n as i64]);
    own.alloc_tensors(gpu.buffer_type())?;
    x0.set_f32(&input(n));
    let mut x = x0;
    for l in 0..cfg.sums {
        x = ctx.scale(x, factor(me, l));
        if let Some(sum) = sum {
            x = all_reduce(&ctx, sum, me, x);
        }
    }
    let out = x.as_output();
    let mut graph = ctx.new_graph(4 * cfg.sums + 8);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))?;
    let mut secs = Vec::with_capacity(cfg.rounds);
    let mut differing = 0;
    // The first runs launch directly and capture.
    for round in 0..cfg.rounds + 4 {
        start.wait();
        let t = Instant::now();
        gpu.compute(&graph)?;
        if round >= 4 {
            secs.push(t.elapsed().as_secs_f64());
        }
        if sum.is_some() {
            let got = out.to_f32();
            let bad = |(a, b): (&f32, &f32)| a.to_bits() != b.to_bits();
            differing += got.iter().zip(want).filter(|&p| bad(p)).count();
        }
    }
    Ok((secs, differing))
}

/// The slower rank's time in every round, sorted, and both ranks' differing values.
fn both(
    sum: Option<&PairSum>,
    n: usize,
    cfg: &Config,
    want: &[f32],
) -> Result<(Vec<f64>, usize), GgmlError> {
    let start = Barrier::new(2);
    let run = |me| {
        let r = rank(sum, me, n, cfg, want, &start);
        if r.is_err() {
            // The other rank waits at the barrier for good.
            tracing::error!(rank = me, "pair-sum-bench: a rank failed, stopping");
            if let Err(e) = &r {
                eprintln!("rank {me}: {e}");
            }
            std::process::exit(1);
        }
        r
    };
    let (a, b) = std::thread::scope(|s| {
        let other = s.spawn(|| run(1));
        (run(0), other.join().expect("rank 1"))
    });
    let ((a, bad0), (b, bad1)) = (a?, b?);
    let mut t: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a.max(*b)).collect();
    t.sort_by(f64::total_cmp);
    Ok((t, bad0 + bad1))
}

/// Times `cfg`'s sums between GPUs 0 and 1. The caller has set the stage graphs up.
pub fn run(cfg: &Config) -> Result<(bool, Vec<Row>), GgmlError> {
    use super::super::link::{can_access, enable_peers};
    let gpus = [backend_by_name("CUDA0")?, backend_by_name("CUDA1")?];
    let own = [gpus[0].buffer_type(), gpus[1].buffer_type()];
    let host = (gpus[0].device().host_buffer_type())
        .ok_or_else(|| GgmlError::External("no pinned host memory".into()))?;
    let through_host = cfg.host || !(can_access(0, 1) && can_access(1, 0));
    let sum = if through_host {
        PairSum::through_host(own, host, SLOT_BYTES)?
    } else {
        enable_peers(&[(0, 1)]).map_err(GgmlError::External)?;
        PairSum::new(own, host, SLOT_BYTES)?
    };
    let mut rows = Vec::new();
    for &bytes in &cfg.bytes {
        let n = bytes / 4;
        let want = expected(n, cfg.sums);
        for captured in [false, true] {
            stage_graph::set_enabled(captured);
            let (none, _) = both(None, n, cfg, &want)?;
            let (with, differing) = both(Some(&sum), n, cfg, &want)?;
            let mid = cfg.rounds / 2;
            // One baseline for both, or a quick round without sums makes the best look slow.
            let per = |t: f64| (t - none[mid]) * 1e6 / cfg.sums as f64;
            rows.push(Row {
                bytes,
                captured,
                median_us: per(with[mid]),
                best_us: per(with[0]),
                differing,
            });
        }
    }
    Ok((through_host, rows))
}
