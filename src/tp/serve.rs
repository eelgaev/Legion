//! `--tp-plan` (#1444): the plan of a model as `legion serve` makes it, and what it says.

use std::collections::BTreeMap;
use std::fmt::Write;

use super::{Check, Cut, Describe, Limit, Plan};
use crate::engine::lm::conv_tier::Sha256;
use crate::gguf::GgufFile;
use crate::model::core::Hparams;

#[cfg(test)]
mod tests;

/// What `--tp-plan` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Mode {
    /// Prints the plan and exits; loads no weights.
    Check,
    /// Serves from the plan.
    Run,
}

/// The plan of the model `files[0]`, with its MTP head if that is in a file of its own
/// (`files[1]`), over `ranks` equal GPUs. Every rank makes it on its own from the files'
/// headers.
pub fn plan(files: &[&GgufFile], ranks: usize) -> Check<Plan> {
    plan_for(files, &vec![1000; ranks], false)
}

pub(crate) fn plan_for(files: &[&GgufFile], speeds: &[u64], whole_groups: bool) -> Check<Plan> {
    let (model, heads) = files.split_first().ok_or("no model")?;
    let hp = Hparams::from_gguf(model).map_err(|e| e.to_string())?;
    let mut d = Describe::new(model, 0);
    hp.arch.describe(&hp, &mut d)?;
    for (head, file) in heads.iter().zip(1u8..) {
        d.next_file(head, file);
        hp.arch.describe_mtp(&hp, &mut d, file as u32)?;
    }
    let digests: Vec<_> = files.iter().map(|g| identity(g)).collect();
    let gpu = Limit {
        vram: u64::MAX,
        speed: 1000,
        sum_ns: 0,
    };
    let limits: Vec<_> = speeds.iter().map(|&speed| Limit { speed, ..gpu }).collect();
    super::binding::compile_for(d.finish()?, &digests, &limits, whole_groups)
}

/// A digest of `g`'s metadata and of its tensors' names, types, shapes and places. Not of the
/// weights: two files that differ only there have the same one.
fn identity(g: &GgufFile) -> [u8; 32] {
    let mut h = Sha256::new();
    for (k, v) in g.metadata() {
        h.update(format!("{k}={v:?}\n").as_bytes());
    }
    for t in g.tensors() {
        let at = (t.file_index, t.offset, t.size);
        h.update(format!("{} {} {:?} {at:?}\n", t.name, t.ggml_type, t.shape).as_bytes());
    }
    h.finish()
}

/// The first bytes of a digest, for people.
pub fn short(digest: &[u8; 32]) -> String {
    digest[..6].iter().map(|b| format!("{b:02x}")).collect()
}

/// What `p`, made of `files`, cuts and where, the counts each rank's model has, its bytes of
/// weights and the sums per step.
pub fn report(files: &[&GgufFile], p: &Plan) -> String {
    let ranks = p.ranks.len();
    let mut out = format!(
        "tensor-parallel plan over {ranks} GPUs, digest {}\n\ncut (entries per GPU):\n",
        short(&p.digest)
    );
    let row = |all: Vec<String>| all.join(" | ");
    // Layers cut alike are one line.
    let mut lines: BTreeMap<(String, String), usize> = BTreeMap::new();
    for id in p.ranks[0].cuts.keys() {
        let mut name: Vec<&str> = p.global.params[*id as usize].name.split('.').collect();
        if name.len() > 2 && name[0] == "blk" {
            name[1] = "*";
        }
        let kept = |r: usize| match &p.ranks[r].cuts.get(id) {
            Some(Cut::Along { runs, .. }) => {
                let runs = runs.iter().map(|x| format!("{}..{}", x.at, x.at + x.len));
                runs.collect::<Vec<_>>().join("+")
            }
            _ => "all".into(),
        };
        let what = match &p.ranks[0].cuts[id] {
            Cut::Along { .. } if p.global.params[*id as usize].shape.len() < 2 => "entries",
            Cut::Along { dim: 0, .. } => "columns",
            Cut::Along { dim: 1, .. } => "rows",
            _ => "matrices",
        };
        let kept = format!("{what} {}", row((0..ranks).map(kept).collect()));
        *lines.entry((name.join("."), kept)).or_default() += 1;
    }
    for ((name, kept), n) in lines {
        let _ = writeln!(out, "  {name} x{n}: {kept}");
    }
    out += "counts:\n";
    let mut seen = BTreeMap::new();
    for (i, d) in p.global.dims.iter().enumerate() {
        let mine = p.ranks.iter().map(|r| r.dims[i].to_string()).collect();
        seen.insert(&d.key, row(mine));
    }
    for (key, n) in seen {
        let _ = writeln!(out, "  {key}: {n}");
    }
    let gib = |b: u64| format!("{:.2}", b as f64 / (1u64 << 30) as f64);
    let whole: u64 = files.iter().flat_map(|g| g.tensors()).map(|t| t.size).sum();
    let mine = |r: &super::RankPlan| {
        let left = r.cuts.iter().map(|(&id, c)| {
            let x = &p.global.params[id as usize];
            match c {
                Cut::Along { dim, runs } => {
                    let kept: u64 = runs.iter().map(|r| r.len).sum();
                    let size = x.shape[*dim as usize];
                    x.bytes - (x.bytes as u128 * kept as u128 / size as u128) as u64
                }
                Cut::All => 0,
            }
        });
        whole - left.sum::<u64>()
    };
    let bytes = row(p.ranks.iter().map(|r| gib(mine(r))).collect());
    let _ = writeln!(out, "weights: {bytes} GiB of {}", gib(whole));
    let head = |j: &&super::Join| p.global.nodes[j.producer as usize].site.space > 0;
    let drafts = p.joins.iter().filter(head).count();
    let _ = write!(out, "sums: {} a step", p.joins.len() - drafts);
    if drafts > 0 {
        let _ = write!(out, ", {drafts} a drafted token");
    }
    out
}
