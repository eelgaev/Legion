//! A chosen cut as each rank loads it: its part of every tensor, its counts in the metadata,
//! and a [`GgufFile`] with both, which opens as an ordinary smaller model.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use super::codecs::{companion, repack};
use super::program::{Check, Dim, Id, Program};
use super::proof::{Held, Join, Maps, Run};
use super::ranges::Cut;
use super::search::{Candidate, Limit, candidates, choose};
use crate::engine::lm::conv_tier::Sha256;
use crate::gguf::{GgufFile, GgufWriter, TensorInfo, Value};
use crate::model::core::Hparams;

#[cfg(test)]
mod tests;

/// The layout of [`canonical`]'s bytes.
const VERSION: u32 = 1;

/// What one rank has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankPlan {
    pub rank: usize,
    /// By parameter; one that is not here is whole.
    pub cuts: BTreeMap<Id, Cut>,
    /// Its value of each of [`Program::dims`].
    pub dims: Vec<u64>,
}

/// A cut of a model over ranks, the same on all of them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub global: Program,
    /// A digest of each file.
    pub files: Vec<[u8; 32]>,
    pub maps: Maps,
    pub joins: Vec<Join>,
    pub ranks: Vec<RankPlan>,
    /// Of [`canonical`]: ranks with the same one do the same.
    pub digest: [u8; 32],
    /// Counts left whole and why.
    pub whole: BTreeMap<String, String>,
}

/// The fastest plan of `g` that fits `limits` and that every rank can load.
pub fn compile(g: Program, files: &[[u8; 32]], limits: &[Limit]) -> Check<Plan> {
    g.check()?;
    let (mut options, _) = candidates(&g, limits)?;
    // What no rank could load is no option, however fast.
    options.retain(|c| bind_parts(g.clone(), c.clone(), files).is_ok());
    let best = choose(&g, limits, &options)?;
    if best.maps.is_empty() && limits.len() > 1 {
        return Err("no cut that helps".into());
    }
    let mut plan = bind(g, best, files)?;
    let held = Held::part(&plan.global.axes, &plan.maps);
    for d in &plan.global.dims {
        let a = d.axes[0];
        if held.is_cut(a) || plan.whole.contains_key(&d.key) {
            continue;
        }
        let size = plan.global.axes[a as usize].size;
        let reason = if size == 1 {
            "one indivisible entry"
        } else if size < limits.len() as u64 {
            "fewer entries than ranks"
        } else if options
            .iter()
            .any(|c| Held::part(&plan.global.axes, &c.maps).is_cut(a))
        {
            "estimated savings do not pay for the sum and replicas"
        } else if plan.global.attention.contains_key(&a) {
            "no loadable uniform paged split on block boundaries"
        } else {
            "no loadable cut with these tied counts and block sizes"
        };
        plan.whole.insert(d.key.clone(), reason.into());
    }
    Ok(plan)
}

/// Works out what each rank of `c` loads.
pub fn bind(g: Program, c: Candidate, files: &[[u8; 32]]) -> Check<Plan> {
    super::attention::validate(&g, &Held::new(&g.axes, &c.maps)?, true)?;
    bind_parts(g, c, files)
}

// A single FFN option may still need an attention cut to launch.
fn bind_parts(g: Program, c: Candidate, files: &[[u8; 32]]) -> Check<Plan> {
    let held = Held::new(&g.axes, &c.maps)?;
    let ranks = (0..held.ranks)
        .map(|rank| {
            Ok(RankPlan {
                rank,
                cuts: cuts(&g, &held, rank)?,
                dims: (g.dims.iter())
                    .map(|d| count(&held, d, rank))
                    .collect::<Check<_>>()?,
            })
        })
        .collect::<Check<Vec<_>>>()?;
    let mut keys = BTreeMap::new();
    for (i, d) in g.dims.iter().enumerate() {
        for r in &ranks {
            let first = keys.entry((r.rank, d.file, &d.key, d.element));
            let first = *first.or_insert(r.dims[i]);
            if first != r.dims[i] {
                let (key, n) = (&d.key, r.dims[i]);
                return Err(format!("rank {}: {key} is {first} and {n}", r.rank));
            }
        }
    }
    let mut plan = Plan {
        global: g,
        files: files.to_vec(),
        maps: c.maps,
        joins: c.joins,
        ranks,
        digest: [0; 32],
        whole: BTreeMap::new(),
    };
    let mut h = Sha256::new();
    h.update(&canonical(&plan)?);
    plan.digest = h.finish();
    Ok(plan)
}

/// The entries of `d`'s axes that rank `r` has, times its unit; every axis must say the same.
fn count(held: &Held<'_>, d: &Dim, r: usize) -> Check<u64> {
    let len = |a: &Id| held.axis(*a, r).iter().map(|x| x.len).sum::<u64>();
    let all: Vec<u64> = d.axes.iter().map(len).collect();
    match all[..] {
        [n, ref rest @ ..] if rest.iter().all(|&m| m == n) => n
            .checked_mul(d.unit)
            .ok_or_else(|| format!("{}: too many", d.key)),
        _ => Err(format!("rank {r}: {} would be {all:?} at once", d.key)),
    }
}

fn cuts(g: &Program, held: &Held<'_>, r: usize) -> Check<BTreeMap<Id, Cut>> {
    let mut out: BTreeMap<Id, Cut> = BTreeMap::new();
    for n in &g.nodes {
        // Per dim, its segments in order.
        let mut dims: BTreeMap<(Id, u8), Vec<(u64, Vec<Id>)>> = BTreeMap::new();
        for p in &n.parts {
            let d = dims.entry((p.param, p.dim)).or_default();
            d.push((p.base, p.axes.clone()));
        }
        let mut mine: BTreeMap<Id, Cut> = BTreeMap::new();
        for ((param, dim), mut parts) in dims {
            parts.sort();
            let segments: Vec<Vec<Id>> = parts.into_iter().map(|p| p.1).collect();
            let name = &g.params[param as usize].name;
            let whole = !segments.iter().flatten().any(|&a| held.is_cut(a));
            let runs: Vec<Run> = held.dim(&segments, r);
            let cut = match runs.is_empty() {
                true => return Err(format!("rank {r} has nothing of {name}")),
                false if whole => continue,
                false => Cut::Along { dim, runs },
            };
            if mine.insert(param, cut).is_some() {
                return Err(format!("{name} is cut along two dims"));
            }
        }
        for p in n.parts.iter().map(|p| p.param) {
            let cut = mine.get(&p).cloned().unwrap_or(Cut::All);
            if *out.entry(p).or_insert_with(|| cut.clone()) != cut {
                let name = &g.params[p as usize].name;
                return Err(format!("{name} is cut in two ways ({})", n.site));
            }
        }
    }
    for b in &g.companions {
        let of = out.get(&b.base).cloned().unwrap_or(Cut::All);
        let info = |id: Id| info(g, id);
        let cut = companion(b.kind, &info(b.base), &info(b.child), &of)?;
        out.insert(b.child, cut);
    }
    out.retain(|_, c| *c != Cut::All);
    // The bytes are there: whole blocks, within the tensor.
    for (&p, c) in &out {
        let t = info(g, p);
        let (shape, _) = super::ranges::slices(&t, c)?;
        // The FP8 kernel takes a multiple of 32 after joining the value-head tiles.
        if t.ggml_type == crate::ggml::types::I8
            && matches!(
                g.sources.get(&p).map(|s| &**s),
                Some(crate::gguf::SourceRecipe::Fp8 { .. })
            )
            && !shape[0].is_multiple_of(32)
        {
            return Err(format!("{}: FP8 needs a multiple of 32 columns", t.name));
        }
    }
    Ok(out)
}

fn info(g: &Program, id: Id) -> TensorInfo {
    let p = &g.params[id as usize];
    TensorInfo {
        name: p.name.clone(),
        ggml_type: p.ty,
        shape: p.shape.clone(),
        file_index: 0,
        offset: p.offset,
        size: p.bytes,
    }
}

/// Rank `rank`'s share of `g`, file `file` of `p`'s model. Reads no weights.
pub fn view(g: &GgufFile, file: u32, p: &Plan, rank: usize) -> Check<GgufFile> {
    let mine = p.ranks.get(rank).ok_or("no such rank")?;
    let mut meta: BTreeMap<String, Value> = g.metadata().into_iter().collect();
    for (_, key, n) in p.global.facts.iter().filter(|f| f.0 == file) {
        let small = u32::try_from(*n).map_err(|e| format!("{key}: {e}"))?;
        meta.entry(key.clone()).or_insert(Value::U32(small));
    }
    for (d, &n) in p.global.dims.iter().zip(&mine.dims) {
        if d.file != file {
            continue;
        }
        let missing = || format!("{}: not in the metadata", d.key);
        let v = meta.get_mut(&d.key).ok_or_else(missing)?;
        let v = match (d.element, v) {
            (Some(i), Value::Array(all)) => all.get_mut(i).ok_or_else(missing)?,
            (_, v) => v,
        };
        *v = with_count(v, n).ok_or_else(|| format!("{}: {n} does not fit", d.key))?;
    }
    let by_name: HashMap<&str, Id> = (p.global.params.iter().zip(0..))
        .filter(|(x, _)| x.file == file)
        .map(|(x, i)| (x.name.as_str(), i))
        .collect();
    let (mut tensors, mut recipes) = (Vec::new(), HashMap::new());
    for t in g.tensors() {
        let cut = by_name.get(t.name.as_str()).and_then(|i| mine.cuts.get(i));
        tensors.push(repack(g, &t, cut.unwrap_or(&Cut::All), &mut recipes)?);
    }
    let mut w = GgufWriter::new();
    for (k, v) in &meta {
        w.set(k, v).map_err(|e| format!("{k}: {e}"))?;
    }
    let paths: Vec<PathBuf> = g.shard_paths().map(|p| p.to_path_buf()).collect();
    let mut out = GgufFile::synthetic(w, g.path().to_path_buf(), paths, tensors, recipes)
        .map_err(|e| e.to_string())?;
    out.set_checkpoint(g.checkpoint());
    if file == 0 {
        same_model(g, &out)?;
    }
    Ok(out)
}

/// `v` with the count `n`, in its own type.
fn with_count(v: &Value, n: u64) -> Option<Value> {
    Some(match v {
        Value::U32(_) => Value::U32(n.try_into().ok()?),
        Value::I32(_) => Value::I32(n.try_into().ok()?),
        Value::U64(_) => Value::U64(n),
        Value::I64(_) => Value::I64(n.try_into().ok()?),
        _ => return None,
    })
}

/// Whether the share parses to the same model but for its counts: what is per head, per token
/// or per layer is the whole model's.
fn same_model(whole: &GgufFile, share: &GgufFile) -> Check<()> {
    let of = |g| Hparams::from_gguf(g).map_err(|e| format!("the share does not parse: {e}"));
    let (a, b) = (of(whole)?, of(share)?);
    let facts = |h: &Hparams| {
        [
            ("layers", h.n_layer as i64),
            ("embedding", h.n_embd),
            ("head size", h.head_dim),
            ("rotary dims", h.n_rot as i64),
            ("vocabulary", h.n_vocab),
            ("experts", h.n_expert),
            ("experts used", h.n_expert_used),
            ("key head size", h.arch.recurrent_key_width(h)),
            ("conv width", h.ssm_d_conv),
            ("value head size", h.ssm_d_inner / h.ssm_dt_rank.max(1)),
        ]
    };
    for ((what, x), (_, y)) in facts(&a).into_iter().zip(facts(&b)) {
        if x != y {
            return Err(format!("the share has {what} {y}, not {x}"));
        }
    }
    Ok(())
}

/// What the ranks must agree on, in a fixed order and layout: the files, the cuts, the counts
/// and the sums.
pub fn canonical(p: &Plan) -> Check<Vec<u8>> {
    let mut out = Vec::new();
    let mut put = |n: u64| out.extend_from_slice(&n.to_le_bytes());
    put(VERSION as u64);
    put(p.files.len() as u64);
    for f in &p.files {
        for b in f.as_chunks::<8>().0 {
            put(u64::from_le_bytes(*b));
        }
    }
    put(p.maps.len() as u64);
    for (&axis, by_rank) in &p.maps {
        put(axis as u64);
        put(by_rank.len() as u64);
        for runs in by_rank {
            put(runs.len() as u64);
            for r in runs {
                put(r.at);
                put(r.len);
            }
        }
    }
    for r in &p.ranks {
        // By file and place in it: the order of the description does not matter.
        let place = |id: &Id| {
            let x = &p.global.params[*id as usize];
            (x.file, x.tensor)
        };
        let mut cuts: Vec<_> = r.cuts.iter().map(|(id, c)| (place(id), c)).collect();
        cuts.sort_by_key(|c| c.0);
        put(cuts.len() as u64);
        for ((file, tensor), cut) in cuts {
            let Cut::Along { dim, runs } = cut else {
                return Err("a whole tensor among the cuts".into());
            };
            [file as u64, tensor as u64, *dim as u64, runs.len() as u64]
                .into_iter()
                .for_each(&mut put);
            for x in runs {
                put(x.at);
                put(x.len);
            }
        }
        put(r.dims.len() as u64);
        r.dims.iter().for_each(|&n| put(n));
    }
    put(p.joins.len() as u64);
    for j in &p.joins {
        let s = p.global.nodes[j.producer as usize].site;
        let site = [
            s.space as u64,
            s.slot as u64,
            s.op as u64,
            s.occurrence as u64,
        ];
        site.into_iter().for_each(&mut put);
        put(j.value as u64);
    }
    Ok(out)
}
