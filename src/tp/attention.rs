//! Contiguous query shares for ordinary paged attention.

use std::collections::{BTreeMap, BTreeSet};

use super::proof::Held;
use super::{Check, Id, Limit, Program, Run};
use crate::model::core::paged;

#[cfg(test)]
mod tests;

// Estimates to measure: one round trip per follower and the cost of keeping
// one extra KV copy in units of F16 cache reads. Preserve the pair's prices.
const FOLLOWER_NS: u64 = 1_000;
const CACHE_TOKENS: u64 = 16;

pub(super) fn sum_ns(ranks: usize) -> u64 {
    if ranks <= 2 {
        0
    } else {
        (ranks as u64 - 1) * FOLLOWER_NS
    }
}

pub(super) fn replica_ns(g: &Program, held: &Held, limits: &[Limit]) -> u64 {
    if limits.len() <= 2 {
        return 0;
    }
    let mut extra = 0;
    for &(kv, width) in g.attention.values() {
        let copies = (0..limits.len()).map(|r| {
            held.axis(kv, r % held.ranks)
                .iter()
                .map(|x| x.len)
                .sum::<u64>()
        });
        extra += (copies.sum::<u64>() - g.axes[kv as usize].size) * width * 4;
    }
    let speed = limits.iter().map(|l| l.speed).min().unwrap().max(1);
    extra * CACHE_TOKENS * 1000 / speed
}

/// The contiguous KV range, provided local head division reproduces every global lookup.
fn parents(q: Run, group: u64) -> Option<Run> {
    let at = q.at / group;
    let len = (q.at + q.len).div_ceil(group) - at;
    if !paged::supported_group(q.len as i64, len as i64) {
        return None;
    }
    // The two end groups can be partial. Any group between them is full.
    let each = q.len / len;
    if len > 1 && (group - q.at % group != each || (len > 2 && each != group)) {
        return None;
    }
    Some(Run { at, len })
}

pub(super) fn validate(g: &Program, held: &Held, include_whole: bool) -> Check<()> {
    for (&q, &(kv, _)) in &g.attention {
        if !include_whole && !held.is_cut(q) {
            continue;
        }
        let (n, k) = (g.axes[q as usize].size, g.axes[kv as usize].size);
        for rank in 0..held.ranks {
            let queries = held.axis(q, rank);
            let keys = held.axis(kv, rank);
            match (&queries[..], &keys[..]) {
                ([r], [key]) if parents(*r, n / k) == Some(*key) => continue,
                _ => {
                    return Err(format!(
                        "rank {rank}: no uniform paged attention for {n} queries over {k} KV heads with these cuts"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// For each number of copies, minimize the slowest rank's projection reads.
/// A boundary inside a group adds exactly one KV copy.
pub(super) fn splits(
    g: &Program,
    axes: &[Id],
    edges: &BTreeSet<u64>,
    limits: &[Limit],
) -> Vec<Vec<Vec<Run>>> {
    let q = axes[0];
    if !edges.contains(&0) {
        return vec![];
    }
    let total = g.axes[q as usize].size;
    let bytes = |ids: BTreeSet<Id>, size| {
        g.nodes
            .iter()
            .flat_map(|n| &n.parts)
            .filter(|p| p.axes.iter().any(|id| ids.contains(id)))
            .map(|p| g.params[p.param as usize].bytes)
            .sum::<u64>()
            / size
    };
    let query = bytes(axes.iter().copied().collect(), total);
    // A scalar query count can span layers with different KV counts.
    let mut by_size: BTreeMap<u64, BTreeSet<Id>> = BTreeMap::new();
    for &(kv, _) in axes.iter().filter_map(|a| g.attention.get(a)) {
        by_size
            .entry(g.axes[kv as usize].size)
            .or_default()
            .insert(kv);
    }
    let groups: Vec<_> = by_size
        .into_iter()
        .map(|(k, ids)| (total / k, bytes(ids, k)))
        .collect();
    // (queries assigned, extra KV copies) to the best prefix at that boundary.
    let mut before = BTreeMap::from([((0, 0), (0, 0, Vec::new()))]);
    for (rank, limit) in limits.iter().enumerate() {
        let mut now = BTreeMap::new();
        let left = (limits.len() - rank - 1) as u64;
        for ((at, copies), (slow, squares, runs)) in before {
            for &end in edges.range(at + 1..) {
                if total - end < left || (left == 0 && end != total) {
                    continue;
                }
                let run = Run { at, len: end - at };
                let mut extra = 0;
                let Some(work) = groups
                    .iter()
                    .try_fold(query * run.len, |work, &(group, cost)| {
                        extra += u64::from(!end.is_multiple_of(group));
                        Some(work + cost * parents(run, group)?.len)
                    })
                else {
                    continue;
                };
                let time = work as u128 * 1000 / limit.speed.max(1) as u128;
                let score = (slow.max(time), squares + time * time);
                let state = (end, copies + extra);
                let best = now.entry(state).or_insert((u128::MAX, u128::MAX, vec![]));
                if score < (best.0, best.1) {
                    *best = (score.0, score.1, runs.clone());
                    best.2.push(vec![run]);
                }
            }
        }
        before = now;
    }
    let mut fastest = u128::MAX;
    let mut options = Vec::new();
    for (slow, _, runs) in before.into_values() {
        if slow < fastest {
            options.push(runs);
            fastest = slow;
        }
    }
    options
}
