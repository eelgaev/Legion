//! Whether a cut computes what the whole model does: every reader finds the entries it needs in
//! the order it needs them, every term of a sum is on one rank, and partial results are summed
//! before anything that needs their value.

use std::collections::{BTreeMap, BTreeSet};

use super::program::{Axis, Check, Id, NONE, Program, Relation};

#[cfg(test)]
mod tests;

/// Consecutive entries of an axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Run {
    pub at: u64,
    pub len: u64,
}

/// The entries each rank holds of the axes that are cut, in the order it stores them. An axis
/// that is not here follows from the one it is related to, or is whole.
pub type Maps = BTreeMap<Id, Vec<Vec<Run>>>;

/// The dims of a value, each one or more segments one after another, each a product of axes,
/// the fastest-varying first.
pub type Dims = Vec<Vec<Vec<Id>>>;

/// Which inputs an operation takes as partial sums, its result then being one too.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Linear {
    /// None: it needs the values.
    #[default]
    No,
    /// `f(a + b) = f(a) + f(b)` over all its inputs at once: every one partial, or none.
    Joint,
    /// Linear in each input alone: one partial, the others values.
    Each,
    /// In its first input only.
    First,
}

/// What an operation's inputs and outputs are made of, and what it does with partial sums.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Ports {
    pub inputs: Vec<Dims>,
    pub outputs: Vec<Dims>,
    /// Dims it sums over: cut, its result is a partial sum.
    pub sums: Vec<Vec<Vec<Id>>>,
    /// Axes whose entries it picks by indices every rank has (experts): cut, a rank computes
    /// the picks it holds and gives zeros for the others.
    pub picks: Vec<Id>,
    pub linear: Linear,
    /// Zero in, zero out, entry by entry.
    pub keeps_zeros: bool,
    /// Every rank needs all entries of the inputs.
    pub full: bool,
}

/// A value on the ranks: a partial sum over `terms`, or the value (or a rank's part of it) if
/// there are none.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Place {
    /// The node and the axis of every sum still to be done.
    pub terms: BTreeSet<(Id, Id)>,
    /// Every entry is on one rank and zero on the others.
    pub apart: bool,
}

/// Input `port` of node `node`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Use {
    pub node: Id,
    pub port: u16,
}

/// A sum over the ranks, done as soon as `producer` has made `value`: all of `uses`, which is
/// every reader, get the sum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Join {
    pub producer: Id,
    pub value: Id,
    pub uses: Vec<Use>,
}

/// Whether the ranks' runs cover the entries `0..n` once.
pub fn cover(n: u64, by_rank: &[Vec<Run>]) -> Check<()> {
    let mut all: Vec<Run> = by_rank.iter().flatten().copied().collect();
    all.retain(|r| r.len > 0);
    all.sort_unstable();
    let mut at = 0u64;
    for r in all {
        if r.at != at {
            let what = if r.at < at {
                "more than one rank"
            } else {
                "no rank"
            };
            return Err(format!("entry {} of {n} is on {what}", r.at.min(at)));
        }
        at = at.checked_add(r.len).ok_or("too many entries")?;
    }
    match at == n {
        true => Ok(()),
        false => Err(format!("entry {} of {n} is on no rank", at.min(n))),
    }
}

/// Adds `r` to `runs`, as one with the last if it goes on from it.
fn append(runs: &mut Vec<Run>, r: Run) {
    match runs.last_mut() {
        Some(l) if l.at + l.len == r.at => l.len += r.len,
        _ if r.len > 0 => runs.push(r),
        _ => {}
    }
}

/// What each rank holds of a program's axes.
pub struct Held<'a> {
    axes: &'a [Axis],
    maps: &'a Maps,
    pub ranks: usize,
    /// Axes in groups that are cut within them: the axis they are groups of, and one of them.
    readers: BTreeMap<Id, (Id, u64)>,
}

impl<'a> Held<'a> {
    /// Checks that `maps` cuts axes that may be cut, and those related to each other alike.
    pub fn new(axes: &'a [Axis], maps: &'a Maps) -> Check<Self> {
        let ranks = maps.values().next().map_or(1, Vec::len);
        let mut h = Held {
            axes,
            maps,
            ranks,
            readers: BTreeMap::new(),
        };
        for (&id, by_rank) in maps {
            let a = axes.get(id as usize).ok_or(format!("no axis {id}"))?;
            if by_rank.len() != ranks {
                return Err(format!("axis {id}: cut over {} ranks", by_rank.len()));
            }
            cover(a.size, by_rank).map_err(|e| format!("axis {id}: {e}"))?;
            match a.relation {
                Relation::Whole => return Err(format!("axis {id} must stay whole")),
                Relation::Group(p, n) if !h.is_cut(p) => {
                    let other = h.readers.insert(p, (id, n));
                    if other.is_some_and(|(o, m)| m != n || maps[&o] != *by_rank) {
                        return Err(format!("axis {p}: two different cuts of its groups"));
                    }
                }
                Relation::Free => {}
                // Given though it follows from another one: it must be the same, in order.
                _ => {
                    for (r, given) in by_rank.iter().enumerate() {
                        let mut runs = Vec::new();
                        given.iter().for_each(|&x| append(&mut runs, x));
                        if h.follow(a, r) != runs {
                            return Err(format!("axis {id}: other entries than its parent's"));
                        }
                    }
                }
            }
        }
        Ok(h)
    }

    /// As [`Self::new`] for maps that are known to be right, or that say where one rank's share
    /// ends and not who has the rest.
    pub fn part(axes: &'a [Axis], maps: &'a Maps) -> Self {
        let mut readers = BTreeMap::new();
        for &id in maps.keys() {
            if let Relation::Group(p, n) = axes[id as usize].relation {
                readers.insert(p, (id, n));
            }
        }
        readers.retain(|p, _| !maps.contains_key(p));
        Held {
            axes,
            maps,
            ranks: maps.values().next().map_or(1, Vec::len),
            readers,
        }
    }

    /// Whether some rank holds less than all of axis `id`.
    pub fn is_cut(&self, id: Id) -> bool {
        let a = &self.axes[id as usize];
        self.maps.contains_key(&id)
            || self.readers.contains_key(&id)
            || match a.relation {
                Relation::Free | Relation::Whole => false,
                Relation::Same(p)
                | Relation::Group(p, _)
                | Relation::Mod(p, _)
                | Relation::Repeat(p, _) => self.is_cut(p),
            }
    }

    /// The entries of axis `id` that rank `r` holds, in order.
    pub fn axis(&self, id: Id, r: usize) -> Vec<Run> {
        let mut out = Vec::new();
        if let Some(runs) = self.maps.get(&id) {
            runs[r].iter().for_each(|&x| append(&mut out, x));
            return out;
        }
        self.follow(&self.axes[id as usize], r)
    }

    /// The entries of `a` that follow from the axis it is related to.
    fn follow(&self, a: &Axis, r: usize) -> Vec<Run> {
        let mut out: Vec<Run> = Vec::new();
        // The groups that rank's members are in, each once: several ranks may hold one.
        if let Some(&(reader, n)) = self.readers.get(&a.id) {
            for x in self.axis(reader, r) {
                let (first, last) = (x.at / n, (x.at + x.len - 1) / n);
                let at = match out.last() {
                    Some(l) if l.at + l.len - 1 == first => first + 1,
                    _ => first,
                };
                let len = (last + 1).saturating_sub(at);
                append(&mut out, Run { at, len });
            }
            return out;
        }
        match a.relation {
            Relation::Free | Relation::Whole => append(&mut out, Run { at: 0, len: a.size }),
            Relation::Same(p) => return self.axis(p, r),
            Relation::Group(p, n) => {
                for x in self.axis(p, r) {
                    let (at, len) = (x.at * n, x.len * n);
                    append(&mut out, Run { at, len });
                }
            }
            Relation::Mod(p, _) | Relation::Repeat(p, _) => {
                let of = self.axes[p as usize].size;
                for tile in 0..a.size / of {
                    for x in self.axis(p, r) {
                        let at = x.at + tile * of;
                        append(&mut out, Run { at, ..x });
                    }
                }
            }
        }
        out
    }

    /// The entries of a dim made of `segments` that rank `r` holds, in order.
    pub fn dim(&self, segments: &[Vec<Id>], r: usize) -> Vec<Run> {
        let (mut out, mut base) = (Vec::new(), 0);
        for axes in segments {
            // From the slowest factor in: each entry of it is a run of the faster ones.
            let mut runs = vec![Run { at: 0, len: 1 }];
            let mut unit = 1;
            for &a in axes {
                let size = self.axes[a as usize].size;
                let mine = self.axis(a, r);
                let all = runs == [Run { at: 0, len: unit }];
                let mut wide = Vec::new();
                for x in mine {
                    if all {
                        let (at, len) = (x.at * unit, x.len * unit);
                        append(&mut wide, Run { at, len });
                        continue;
                    }
                    for i in x.at..x.at + x.len {
                        for f in &runs {
                            let at = f.at + i * unit;
                            append(&mut wide, Run { at, ..*f });
                        }
                    }
                }
                runs = wide;
                unit *= size;
            }
            for x in runs {
                let at = x.at + base;
                append(&mut out, Run { at, ..x });
            }
            base += unit;
        }
        out
    }

    fn cuts(&self, segments: &[Vec<Id>]) -> bool {
        segments.iter().flatten().any(|&a| self.is_cut(a))
    }

    fn size(&self, segments: &[Vec<Id>]) -> u64 {
        let one = |s: &Vec<Id>| {
            s.iter()
                .map(|&a| self.axes[a as usize].size)
                .product::<u64>()
        };
        segments.iter().map(one).sum()
    }
}

/// The sums `g` needs with its axes cut as `maps` says. Fails with the operation where the cut
/// does not compute the whole model's result.
pub fn derive(g: &Program, maps: &Maps) -> Check<Vec<Join>> {
    follow(g, maps).map(|x| x.1)
}

/// [`derive`], with what every node leaves on the ranks before its sum.
pub(crate) fn follow(g: &Program, maps: &Maps) -> Check<(Vec<Place>, Vec<Join>)> {
    let held = Held::new(&g.axes, maps)?;
    // Who makes and who reads each value.
    let mut made = BTreeMap::new();
    let mut uses: BTreeMap<Id, Vec<Use>> = BTreeMap::new();
    for (n, i) in g.nodes.iter().zip(0..) {
        made.extend(n.outputs.iter().zip(0..).map(|(&v, o)| (v, (i, o))));
        for (&v, port) in n.inputs.iter().zip(0..).filter(|x| *x.0 != NONE) {
            uses.entry(v).or_default().push(Use { node: i, port });
        }
    }
    for n in &g.nodes {
        entries(g, &held, n, &made).map_err(|e| format!("{}: {e}", n.site))?;
    }
    let mut places: Vec<Place> = Vec::new();
    let mut full: BTreeSet<Id> = BTreeSet::new();
    while places.len() < g.nodes.len() {
        let i = places.len();
        let n = &g.nodes[i];
        let open = |v: &Id| {
            let (from, _) = *made.get(v)?;
            let p: &Place = &places[from as usize];
            (!p.terms.is_empty() && !full.contains(v)).then_some((*v, p))
        };
        let parts: Vec<(Id, &Place)> = n.inputs.iter().filter_map(open).collect();
        match combine(g, &held, i as Id, &parts) {
            Some(p) => places.push(p),
            None => {
                // The earliest one is summed where it is made; everything after that is
                // followed again with the value.
                let v = parts.iter().map(|p| (made[&p.0].0, p.0)).min();
                let (from, v) = v.ok_or("no partial input")?;
                full.retain(|v| made[v].0 < from || made[v].0 == from && full_of(g, from, *v));
                full.insert(v);
                places.truncate(from as usize + 1);
            }
        }
    }
    let mut joins = Vec::new();
    for (n, (p, i)) in g.nodes.iter().zip(places.iter().zip(0..)) {
        for (&value, dims) in n.outputs.iter().zip(&n.ports.outputs) {
            let uses = uses.get(&value).cloned().unwrap_or_default();
            // What nothing reads is an output of the graph.
            if p.terms.is_empty() || !full.contains(&value) && !uses.is_empty() {
                continue;
            }
            if dims.iter().any(|d| held.cuts(d)) {
                return Err(format!("{}: a sum of other entries on every rank", n.site));
            }
            joins.push(Join {
                producer: i,
                value,
                uses,
            });
        }
    }
    Ok((places, joins))
}

/// Whether `v` is an output of node `from`.
fn full_of(g: &Program, from: Id, v: Id) -> bool {
    g.nodes[from as usize].outputs.contains(&v)
}

/// Whether every rank has the entries `n` reads, in order, and each term it sums or picks is on
/// one rank.
fn entries(
    g: &Program,
    held: &Held<'_>,
    n: &super::program::Node,
    made: &BTreeMap<Id, (Id, usize)>,
) -> Check<()> {
    for (v, want) in n.inputs.iter().zip(&n.ports.inputs) {
        let Some(&(from, port)) = made.get(v) else {
            continue;
        };
        let have = &g.nodes[from as usize].ports.outputs[port];
        if have.len() != want.len() {
            return Err(format!(
                "value {v} has {} dims, not {}",
                have.len(),
                want.len()
            ));
        }
        for (d, (h, w)) in have.iter().zip(want).enumerate() {
            if held.size(h) != held.size(w) {
                return Err(format!("value {v}: dim {d} is of another size"));
            }
            if n.ports.full && held.cuts(h) {
                return Err(format!("needs all of value {v}, whose dim {d} is cut"));
            }
            // Of a value a rank has all of it takes what it needs.
            let other = |r| held.dim(h, r) != held.dim(w, r);
            if h != w && held.cuts(h) && (0..held.ranks).any(other) {
                return Err(format!(
                    "value {v}: dim {d} has other entries, or another order"
                ));
            }
        }
    }
    let picks = n.ports.picks.iter().map(|&a| vec![vec![a]]);
    for dim in n.ports.sums.iter().cloned().chain(picks) {
        if held.cuts(&dim) {
            let all: Vec<_> = (0..held.ranks).map(|r| held.dim(&dim, r)).collect();
            cover(held.size(&dim), &all)?;
        }
    }
    Ok(())
}

/// What node `i` makes of its inputs, of which `parts` are partial. `None`: it needs a value.
fn combine(g: &Program, held: &Held<'_>, i: Id, parts: &[(Id, &Place)]) -> Option<Place> {
    let n = &g.nodes[i as usize];
    let p = &n.ports;
    let cut = |axes: &mut dyn Iterator<Item = Id>| -> BTreeSet<(Id, Id)> {
        axes.filter(|&a| held.is_cut(a)).map(|a| (i, a)).collect()
    };
    let sums = cut(&mut p.sums.iter().flatten().flatten().copied());
    let picks = cut(&mut p.picks.iter().copied());
    let Some(&(first, place)) = parts.first() else {
        return Some(Place {
            apart: sums.is_empty() && !picks.is_empty(),
            terms: sums.union(&picks).copied().collect(),
        });
    };
    let inputs = n.inputs.iter().filter(|&&v| v != NONE).count();
    let linear = match p.linear {
        Linear::No => false,
        Linear::Joint => parts.len() == inputs,
        Linear::Each => parts.len() == 1,
        Linear::First => parts.len() == 1 && first == n.inputs[0],
    };
    // Entries that are each on one rank stay so where zeros do, and in the product with
    // matrices picked alike.
    let axes = |t: &BTreeSet<(Id, Id)>| t.iter().map(|t| t.1).collect::<BTreeSet<_>>();
    let alike = parts
        .iter()
        .all(|(_, q)| q.apart && axes(&q.terms) == axes(&place.terms));
    let apart = alike
        && sums.is_empty()
        && match picks.is_empty() {
            true => p.keeps_zeros && (p.linear != Linear::Joint || linear),
            false => axes(&picks) == axes(&place.terms),
        };
    let goes_on = apart || linear && sums.is_empty() && picks.is_empty();
    goes_on.then(|| Place {
        terms: parts.iter().flat_map(|(_, q)| q.terms.clone()).collect(),
        apart,
    })
}
