//! Finds how to cut a program over ranks of given speeds and memories: which axes, and where.
//! Every cut offered has whole quantization blocks and passes [`super::proof::derive`].

use std::collections::{BTreeMap, BTreeSet};

use super::attention;
use super::program::{Check, Id, Program, Relation};
use super::proof::{Held, Join, Maps, Run, derive};

#[cfg(test)]
mod tests;

/// What a rank has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limit {
    /// Bytes of device memory for weights.
    pub vram: u64,
    /// Bytes of weights read in a microsecond.
    pub speed: u64,
    /// What a sum over the ranks costs it, in nanoseconds.
    pub sum_ns: u64,
}

/// What a cut costs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Cost {
    /// Nanoseconds of work between two sums, by rank.
    pub intervals: Vec<Vec<u64>>,
    /// Bytes of weights, by rank.
    pub bytes: Vec<u64>,
    pub sums_ns: u64,
    pub replica_ns: u64,
}

impl Cost {
    /// Every interval lasts as long as its slowest rank.
    pub fn time(&self) -> u64 {
        let slowest = |i: &Vec<u64>| i.iter().max().copied().unwrap_or(0);
        self.intervals.iter().map(slowest).sum::<u64>() + self.sums_ns + self.replica_ns
    }
}

/// A way to cut a program.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Candidate {
    pub maps: Maps,
    pub cost: Cost,
    pub joins: Vec<Join>,
}

/// Units tried around each rank's proportional share when there are more than this.
const WINDOW: u64 = 512;

/// `total` entries in units of `granule` over `ranks`, each taking one run: the least time for
/// the slowest rank, and of those the most even. `legal` says whether rank `r` can run a share;
/// an empty one always can.
pub fn partitions(
    total: u64,
    granule: u64,
    ranks: &[Limit],
    legal: impl Fn(usize, Run) -> bool,
) -> Check<Vec<Vec<Run>>> {
    if granule == 0 || !total.is_multiple_of(granule) {
        return Err(format!("{total} entries in units of {granule}"));
    }
    let units = total / granule;
    let speeds: u64 = ranks.iter().map(|r| r.speed).sum();
    if ranks.is_empty() || ranks.iter().any(|r| r.speed == 0) {
        return Err("a rank without speed".into());
    }
    // Per rank, the best way to give the first ranks the units before `end`: (time of the
    // slowest, sum of squared times, units of this rank).
    type Best = BTreeMap<u64, (u128, u128, u64)>;
    let mut table: Vec<Best> = vec![];
    let mut before: Best = BTreeMap::from([(0, (0, 0, 0))]);
    let mut share = 0u64;
    for (r, limit) in ranks.iter().enumerate() {
        share += limit.speed;
        let middle = (units as u128 * share as u128 / speeds as u128) as u64;
        let ends = match r + 1 == ranks.len() {
            true => units..=units,
            false => middle.saturating_sub(WINDOW)..=(middle + WINDOW).min(units),
        };
        let mut now = Best::new();
        for end in ends {
            let ways = before
                .range(..=end)
                .filter_map(|(&at, &(slow, squares, _))| {
                    let len = end - at;
                    let run = Run {
                        at: at * granule,
                        len: len * granule,
                    };
                    if len > 0 && !legal(r, run) {
                        return None;
                    }
                    let time = len as u128 * speeds as u128 / limit.speed as u128;
                    Some((slow.max(time), squares + time * time, len))
                });
            now.extend(ways.min().map(|w| (end, w)));
        }
        table.push(std::mem::replace(&mut before, now.clone()));
        before = now;
    }
    table.push(before);
    let mut end = units;
    let mut out = Vec::new();
    for by_end in table[1..].iter().rev() {
        let none = || {
            format!(
                "no legal shares of {units} units over {} ranks",
                ranks.len()
            )
        };
        let len = by_end.get(&end).ok_or_else(none)?.2;
        end -= len;
        let run = Run {
            at: end * granule,
            len: len * granule,
        };
        out.push(if len == 0 { vec![] } else { vec![run] });
    }
    out.reverse();
    Ok(out)
}

/// The cuts of one decision: axes that have the same runs because a count in the metadata is
/// one number for all of them, or because they follow from one axis.
struct Choice {
    axes: Vec<Id>,
    size: u64,
}

/// Every single cut of `g` over `limits`, each proved, and why the others are none.
pub fn candidates(g: &Program, limits: &[Limit]) -> Check<(Vec<Candidate>, Vec<String>)> {
    if !g.attention.is_empty() {
        g.check()?;
    }
    let (mut found, mut refused) = (Vec::new(), Vec::new());
    for c in choices(g) {
        let ok = edges(g, &c);
        let make = |runs: Vec<Vec<Run>>| {
            let maps = c.axes.iter().map(|&a| (a, runs.clone())).collect();
            candidate(g, maps, limits)
        };
        let query = g.attention.contains_key(&c.axes[0]);
        if !query || limits.len() <= 2 {
            let inside = |x: u64| ok.contains(&x);
            let granule = granule(&ok, c.size);
            let one = partitions(c.size, granule, limits, |_, r| {
                inside(r.at) && inside(r.at + r.len)
            })
            .and_then(make);
            match one {
                Ok(c) => {
                    found.push(c);
                    continue;
                }
                Err(e) if !query => {
                    refused.push(format!("axes {:?}: {e}", c.axes));
                    continue;
                }
                Err(_) => {}
            }
        }
        let options = attention::splits(g, &c.axes, &ok, limits);
        if options.is_empty() {
            refused.push(format!("axes {:?}: no uniform paged query split", c.axes));
        }
        for runs in options {
            match make(runs) {
                Ok(c) => found.push(c),
                Err(e) => refused.push(format!("axes {:?}: {e}", c.axes)),
            }
        }
    }
    Ok((found, refused))
}

/// `maps` with its proof and cost.
pub fn candidate(g: &Program, maps: Maps, limits: &[Limit]) -> Check<Candidate> {
    let joins = derive(g, &maps)?;
    attention::validate(g, &Held::part(&g.axes, &maps), false)?;
    let cost = cost(g, &maps, &joins, limits)?;
    Ok(Candidate { maps, cost, joins })
}

/// The least time that fits the ranks' memories: starts whole and takes the cut that saves the
/// most as long as one saves time, or bytes while a rank has too many. Two cuts of one
/// parameter exclude each other.
pub fn choose(g: &Program, limits: &[Limit], options: &[Candidate]) -> Check<Candidate> {
    let over = |c: &Candidate| -> u64 {
        let by_rank = c.cost.bytes.iter().zip(limits);
        by_rank.map(|(b, l)| b.saturating_sub(l.vram)).sum()
    };
    let mut best = candidate(g, Maps::new(), limits)?;
    // An unsupported global ratio may still have a legal split.
    if attention::validate(g, &Held::part(&g.axes, &best.maps), true).is_err()
        && let Some(c) = options
            .iter()
            .filter(|c| attention::validate(g, &Held::part(&g.axes, &c.maps), true).is_ok())
            .min_by_key(|c| (over(c), c.cost.time()))
    {
        best = c.clone();
    }
    let mut left: Vec<&Candidate> = options.iter().collect();
    while !left.is_empty() {
        let cut: BTreeSet<Id> = touched(g, &best.maps);
        left.retain(|c| touched(g, &c.maps).is_disjoint(&cut));
        let next = (left.iter())
            .filter_map(|c| {
                let mut maps = best.maps.clone();
                maps.extend(c.maps.clone());
                candidate(g, maps, limits).ok()
            })
            .min_by_key(|c| (over(c), c.cost.time()));
        match next {
            Some(c) if (over(&c), c.cost.time()) < (over(&best), best.cost.time()) => best = c,
            _ => break,
        }
    }
    attention::validate(g, &Held::part(&g.axes, &best.maps), true)?;
    match over(&best) {
        0 => Ok(best),
        n => Err(format!("{n} bytes of weights too many, however cut")),
    }
}

/// The axes that may be cut, those that share a count together.
fn choices(g: &Program) -> Vec<Choice> {
    let free = |a: Id| g.axes[a as usize].relation == Relation::Free;
    // Heads can be cut within their groups too, a group's owner then being on several ranks.
    let group = |a: Id| match g.axes[a as usize].relation {
        Relation::Group(p, _) => free(p),
        _ => false,
    };
    let mut tied: Vec<Vec<Id>> = Vec::new();
    let mut keys: BTreeMap<(u32, &str, Option<usize>, u64), usize> = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for d in &g.dims {
        for &a in d.axes.iter().filter(|&&a| free(a) || group(a)) {
            let size = g.axes[a as usize].size;
            let i = *keys
                .entry((d.file, &d.key, d.element, size))
                .or_insert_with(|| {
                    tied.push(vec![]);
                    tied.len() - 1
                });
            if seen.insert(a) {
                tied[i].push(a);
            }
        }
    }
    let alone = g.axes.iter().map(|a| a.id).filter(|&a| free(a) || group(a));
    tied.extend(alone.filter(|a| !seen.contains(a)).map(|a| vec![a]));
    tied.retain(|t| !t.is_empty());
    let size = |t: &Vec<Id>| g.axes[t[0] as usize].size;
    let choice = |axes: Vec<Id>| Choice {
        size: size(&axes),
        axes,
    };
    tied.into_iter().map(choice).collect()
}

/// The entries of `c` at which a share may start or end: where that is a whole block of every
/// parameter, in all the places it is in.
fn edges(g: &Program, c: &Choice) -> BTreeSet<u64> {
    let mut ok: BTreeSet<u64> = (0..=c.size).collect();
    let parts = g.nodes.iter().flat_map(|n| &n.parts).filter(|p| p.dim == 0);
    let mut seen = BTreeSet::new();
    for p in parts {
        let block = block(g.params[p.param as usize].ty);
        if block == 1 || !seen.insert((block, p.base % block, &p.axes)) {
            continue;
        }
        // The axes of the choice that cut this part: of a model's layers, its own one.
        let cut = |x: u64, axes: &[Id]| -> Maps {
            let first = vec![vec![Run { at: 0, len: x }]];
            axes.iter().map(|&a| (a, first.clone())).collect()
        };
        let cuts = |a: &Id| {
            let maps = cut(c.size, &[*a]);
            let held = Held::part(&g.axes, &maps);
            p.axes.iter().any(|&x| held.is_cut(x))
        };
        let own: Vec<Id> = c.axes.iter().copied().filter(cuts).collect();
        let blocks = |x: u64| {
            let maps = cut(x, &own);
            let runs = Held::part(&g.axes, &maps).dim(&[p.axes.clone()], 0);
            let whole = |x: u64| (p.base + x).is_multiple_of(block);
            runs.iter().all(|r| whole(r.at) && whole(r.at + r.len))
        };
        match own.is_empty() {
            // The same wherever the choice is cut.
            true if blocks(0) => {}
            true => ok.clear(),
            false => ok.retain(|&x| blocks(x)),
        }
    }
    ok
}

/// The largest unit all of `edges` are multiples of.
fn granule(edges: &BTreeSet<u64>, size: u64) -> u64 {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    edges.iter().fold(size, |g, &e| gcd(g, e))
}

fn block(ty: u32) -> u64 {
    crate::ggml::block_size(ty) as u64
}

/// The parameters that `maps` cuts.
fn touched(g: &Program, maps: &Maps) -> BTreeSet<Id> {
    let held = Held::part(&g.axes, maps);
    let parts = g.nodes.iter().flat_map(|n| &n.parts);
    let cut = parts.filter(|p| p.axes.iter().any(|&a| held.is_cut(a)));
    cut.map(|p| p.param).collect()
}

/// The bytes of weights each rank keeps and reads between sums.
fn cost(g: &Program, maps: &Maps, joins: &[Join], limits: &[Limit]) -> Check<Cost> {
    let held = Held::part(&g.axes, maps);
    if !maps.is_empty() && held.ranks != limits.len() {
        return Err(format!(
            "cut over {} ranks, not {}",
            held.ranks,
            limits.len()
        ));
    }
    let mut out = Cost {
        intervals: vec![vec![0; limits.len()]],
        bytes: vec![0; limits.len()],
        replica_ns: attention::replica_ns(g, &held, limits),
        sums_ns: limits.iter().map(|l| l.sum_ns).max().unwrap_or(0) * joins.len() as u64,
    };
    let ends: BTreeSet<Id> = joins.iter().map(|j| j.producer).collect();
    let mut kept = BTreeSet::new();
    // Picks of a few of many entries never fall evenly: a quarter more for the busiest rank.
    let picks: BTreeSet<Id> = g.nodes.iter().flat_map(|n| n.ports.picks.clone()).collect();
    let picked =
        |p: &super::program::Part| (p.axes.iter()).any(|a| picks.contains(a) && held.is_cut(*a));
    for (n, i) in g.nodes.iter().zip(0..) {
        let params: BTreeSet<Id> = n.parts.iter().map(|p| p.param).collect();
        for id in params {
            let p = &g.params[id as usize];
            let of = || n.parts.iter().filter(|x| x.param == id);
            let uneven = if of().any(picked) { 5 } else { 4 };
            let entries: u64 = p.shape.iter().product::<u64>().max(1);
            for (r, limit) in limits.iter().enumerate() {
                let mut mine = 1u128;
                for (d, &size) in p.shape.iter().enumerate() {
                    let of = n
                        .parts
                        .iter()
                        .filter(|x| x.param == id && x.dim as usize == d);
                    let here = |x: &super::program::Part| -> u64 {
                        let runs = held.dim(&[x.axes.clone()], if maps.is_empty() { 0 } else { r });
                        runs.iter().map(|x| x.len).sum()
                    };
                    let parts: Vec<u64> = of.map(here).collect();
                    // A dim nothing is said of is whole.
                    let n = if parts.is_empty() {
                        size
                    } else {
                        parts.iter().sum()
                    };
                    mine *= n as u128;
                }
                let bytes = (p.bytes as u128 * mine / entries as u128) as u64;
                let last = out.intervals.last_mut().expect("an interval");
                last[r] += bytes * 250 * uneven / limit.speed.max(1);
                if !kept.contains(&id) {
                    out.bytes[r] += bytes;
                }
            }
            kept.insert(id);
        }
        if ends.contains(&i) {
            out.intervals.push(vec![0; limits.len()]);
        }
    }
    Ok(out)
}
