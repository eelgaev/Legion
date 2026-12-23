//! `--tp-moe-ep-balance`: the ranks' shares of a step on the CPU (and on a GPU against it).

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

#[test]
fn owners_deal_out_back_and_forth() {
    // Most pairs first (3, then 0, 5, then 1, 2, 6), the unused expert 4 by its id.
    let own = owners(&[2, 1, 1, 7, 0, 2, 1], 2);
    assert_eq!(own, [1, 0, 0, 0, 0, 1, 1]);
    for ranks in 1..5 {
        for used in 0..60 {
            let count: Vec<u32> = (0..64).map(|e| u32::from(e * 7 % 64 < used)).collect();
            let own = owners(&count, ranks);
            let per: Vec<usize> = (0..ranks)
                .map(|r| (0..64).filter(|&e| count[e] > 0 && own[e] == r).count())
                .collect();
            let (lo, hi) = (per.iter().min().unwrap(), per.iter().max().unwrap());
            assert!(
                hi - lo <= 1,
                "{used} used experts on {ranks} ranks: {per:?}"
            );
        }
    }
}

/// `n` tokens' `used` distinct experts of `n_expert`, from a small set as a step's are.
fn ids(n_expert: usize, used: usize, n: usize) -> Vec<i32> {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut out = Vec::new();
    for _ in 0..n {
        let mut row: Vec<i32> = Vec::new();
        while row.len() < used {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let e = ((x >> 20) as usize % n_expert) as i32;
            if !row.contains(&e) {
                row.push(e);
            }
        }
        out.extend(row);
    }
    out
}

type Share = (Vec<i32>, Vec<f32>);

fn run(
    b: &mut Backend,
    ids: &[i32],
    w: &[f32],
    rows: Option<&[i32]>,
    e: usize,
    n: usize,
    at: (usize, usize),
) -> Share {
    let used = ids.len() / n;
    let ctx = Context::new(32, 32);
    // The ids as rows of a wider tensor, as a view of the router's top-k may be.
    let i = ctx
        .new_tensor(types::I32, &[used as i64 + 3, n as i64])
        .as_input();
    let v = ctx.view_2d(i, [used as i64, n as i64], i.nb()[1], 0);
    let wt = ctx
        .new_tensor(types::F32, &[used as i64, n as i64])
        .as_input();
    let r = rows.map(|_| ctx.new_tensor(types::I32, &[n as i64]).as_input());
    let (oi, ow) = share(&ctx, v, wt, r, e, at);
    let (oi, ow) = (ctx.cont(oi).as_output(), ctx.cont(ow).as_output());
    let mut graph = ctx.new_graph(32);
    graph.expand(oi);
    graph.expand(ow);
    ctx.alloc_graph(&graph, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    let mut wide = vec![-7i32; (used + 3) * n];
    for t in 0..n {
        wide[t * (used + 3)..][..used].copy_from_slice(&ids[t * used..][..used]);
    }
    i.set_i32(&wide);
    wt.set_f32(w);
    if let (Some(r), Some(rows)) = (r, rows) {
        r.set_i32(rows);
    }
    b.compute(&graph).unwrap();
    (oi.to_i32(), ow.to_f32())
}

/// Every pair goes to exactly one rank with its own weight, and the ranks' counts of the
/// experts that real rows use differ by one at most.
fn check(shares: &[Share], ids: &[i32], w: &[f32], rows: Option<&[i32]>, n: usize) {
    let used = ids.len() / n;
    for p in 0..ids.len() {
        let mine: Vec<usize> = (0..shares.len()).filter(|&r| shares[r].0[p] >= 0).collect();
        assert_eq!(mine.len(), 1, "pair {p}: ranks {mine:?}");
        for (r, s) in shares.iter().enumerate() {
            let (id, wt) = if r == mine[0] {
                (ids[p], w[p])
            } else {
                (-1, 0.0)
            };
            assert_eq!(
                (s.0[p], s.1[p].to_bits()),
                (id, wt.to_bits()),
                "pair {p} rank {r}"
            );
        }
    }
    let distinct = |s: &Share| {
        let real = |p: usize| rows.is_none_or(|m| m[p / used] == (p / used) as i32);
        let set: std::collections::BTreeSet<i32> = (0..ids.len())
            .filter(|&p| real(p) && s.0[p] >= 0)
            .map(|p| s.0[p])
            .collect();
        set.len()
    };
    let per: Vec<usize> = shares.iter().map(distinct).collect();
    assert!(
        per.iter().max().unwrap() - per.iter().min().unwrap() <= 1,
        "{per:?}"
    );
}

fn cases(mut on: impl FnMut(&[i32], &[f32], Option<&[i32]>, usize, usize, usize)) {
    for (e, used, n) in [
        (512, 10, 1),
        (512, 10, 8),
        (512, 10, 33),
        (16, 3, 5),
        (512, 10, 4096),
    ] {
        let i = ids(e, used, n);
        let w: Vec<f32> = (0..used * n).map(|p| 1.0 / (p + 2) as f32).collect();
        // Two sequences' rows, the second's tail padding rows of its first.
        let pad: Vec<i32> = (0..n)
            .map(|t| {
                if t > n * 3 / 4 {
                    (n / 2) as i32
                } else {
                    t as i32
                }
            })
            .collect();
        for ranks in [2, 3] {
            on(&i, &w, None, e, n, ranks);
            on(&i, &w, Some(&pad), e, n, ranks);
        }
    }
}

#[test]
fn every_pair_goes_to_one_rank() {
    let mut b = Backend::cpu().unwrap();
    b.set_threads(3);
    cases(|i, w, rows, e, n, ranks| {
        let shares: Vec<Share> = (0..ranks)
            .map(|r| run(&mut b, i, w, rows, e, n, (r, ranks)))
            .collect();
        check(&shares, i, w, rows, n);
    });
}

#[test]
fn the_kernel_shares_as_the_cpu() {
    let Some(dev) = crate::ggml::gpu_device() else {
        eprintln!("skipped: no CUDA device");
        return;
    };
    let mut gpu = dev.init().unwrap();
    let mut cpu = Backend::cpu().unwrap();
    cases(|i, w, rows, e, n, ranks| {
        for r in 0..ranks {
            assert_eq!(
                run(&mut gpu, i, w, rows, e, n, (r, ranks)),
                run(&mut cpu, i, w, rows, e, n, (r, ranks)),
                "{e} experts, {n} tokens, rank {r} of {ranks}"
            );
        }
    });
}
