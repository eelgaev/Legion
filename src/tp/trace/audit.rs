//! Whether a model's real graph allows a cut its builder describes.

use std::collections::{BTreeMap, BTreeSet};

use super::lower::Model;
use crate::tp::program::{Check, Id, Program};
use crate::tp::proof::{Held, Maps, Run};
use crate::tp::search::candidate;
use crate::tp::{Candidate, Limit};

/// An axis in a parameter: the dim, the first entry of its segment, the entries one step along
/// it skips and its size.
type Spot = (String, u8, u64, u64, u64);

/// Where every axis of `p` is in its parameters.
fn spots(p: &Program) -> BTreeMap<Spot, Id> {
    let mut out = BTreeMap::new();
    for part in p.nodes.iter().flat_map(|n| &n.parts) {
        let name = &p.params[part.param as usize].name;
        let mut stride = 1;
        for &a in &part.axes {
            let size = p.axes[a as usize].size;
            if size > 1 {
                out.insert((name.clone(), part.dim, part.base, stride, size), a);
            }
            stride *= size;
        }
    }
    out
}

/// The entries of every parameter's dims that each rank holds.
fn shares(p: &Program, maps: &Maps, ranks: usize) -> BTreeMap<(String, u8), Vec<Vec<Run>>> {
    let held = Held::part(&p.axes, maps);
    let mut dims: BTreeMap<(String, u8), BTreeMap<u64, Vec<Id>>> = BTreeMap::new();
    for part in p.nodes.iter().flat_map(|n| &n.parts) {
        let name = p.params[part.param as usize].name.clone();
        let d = dims.entry((name, part.dim)).or_default();
        d.insert(part.base, part.axes.clone());
    }
    let cut = |parts: &BTreeMap<u64, Vec<Id>>| parts.values().flatten().any(|&a| held.is_cut(a));
    let runs = |parts: BTreeMap<u64, Vec<Id>>| {
        let segments: Vec<Vec<Id>> = parts.into_values().collect();
        (0..ranks).map(|r| held.dim(&segments, r)).collect()
    };
    let cut = dims.into_iter().filter(|x| cut(&x.1));
    cut.map(|(k, parts)| (k, runs(parts))).collect()
}

/// Makes the cut `maps` of the description `said` in the model's traced graph `real`. Fails
/// where the graph needs whole what is cut, has the entries in another order, sums them
/// elsewhere, or leaves whole what the description cuts.
pub fn audit(said: &Program, maps: &Maps, real: &Model, limits: &[Limit]) -> Check<Candidate> {
    let real = &real.program;
    let there = spots(real);
    let held = Held::new(&said.axes, maps)?;
    let mut same = Maps::new();
    for (spot, a) in spots(said).into_iter().filter(|x| held.is_cut(x.1)) {
        // What the description cuts: only axes given themselves, the others follow.
        if !maps.contains_key(&a) {
            continue;
        }
        let missing = || format!("{spot:?} is cut, and is no axis of the graph");
        let &b = there.get(&spot).ok_or_else(missing)?;
        let runs: Vec<Vec<Run>> = (0..held.ranks).map(|r| held.axis(a, r)).collect();
        if same.insert(b, runs.clone()).is_some_and(|x| x != runs) {
            return Err(format!("{spot:?}: cut in two ways"));
        }
    }
    let c = candidate(real, same, limits)?;
    let (want, got) = (
        shares(said, maps, limits.len()),
        shares(real, &c.maps, limits.len()),
    );
    let known: BTreeSet<&String> = said.params.iter().map(|p| &p.name).collect();
    for (k, runs) in &got {
        if known.contains(&k.0) && want.get(k) != Some(runs) {
            return Err(format!(
                "{k:?}: the graph has {runs:?}, not {:?}",
                want.get(k)
            ));
        }
    }
    if let Some(k) = want.keys().find(|k| !got.contains_key(*k)) {
        return Err(format!("{k:?} is whole in the graph"));
    }
    Ok(c)
}
