//! `--tp-plan` (#1444): the plan of a model as `legion serve` makes it, and what it says.

use std::collections::BTreeMap;
use std::fmt::Write;

use super::{Check, Cut, Describe, Limit, Plan};
use crate::engine::lm::conv_tier::Sha256;
use crate::gguf::GgufFile;
use crate::model::core::{Hparams, KvTypes};

#[cfg(test)]
mod tests;

/// Estimated effective weight bytes per microsecond. Measure with the sums.
pub(crate) const SPEED: u64 = 1000;

/// What `--tp-plan` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Mode {
    /// Prints the plan and exits; loads no weights.
    Check,
    /// Serves from the plan.
    Run,
    /// For tests: serves from the plan too, but logs a graph the check refuses and runs it.
    /// Its text may be wrong.
    Trial,
}

/// The plan of the model `files[0]`, with its MTP head if that is in a file of its own
/// (`files[1]`), over `ranks` equal GPUs. Every rank makes it on its own from the files'
/// headers.
pub fn plan(files: &[&GgufFile], ranks: usize) -> Check<Plan> {
    plan_for(files, &vec![SPEED; ranks], false)
}

pub(crate) fn plan_for(files: &[&GgufFile], speeds: &[u64], steer: bool) -> Check<Plan> {
    let (model, heads) = files.split_first().ok_or("no model")?;
    let hp = Hparams::from_gguf(model).map_err(|e| e.to_string())?;
    let mut d = Describe::new(model, 0);
    d.steer = steer;
    d.separate_head = !heads.is_empty();
    hp.arch.describe(&hp, &mut d)?;
    for (head, file) in heads.iter().zip(1u8..) {
        d.next_file(head, file);
        hp.arch.describe_mtp(&hp, &mut d, file as u32)?;
    }
    for &g in files.iter().filter(|g| g.checkpoint().is_some()) {
        for t in g.tensors() {
            if matches!(
                g.source_recipe(&t.name),
                Some(crate::gguf::SourceRecipe::Nvfp4 { .. })
            ) {
                super::repack(g, &t, &Cut::All, &mut Default::default())?;
            }
        }
    }
    let digests: Vec<_> = files.iter().map(|g| identity(g)).collect();
    let gpu = Limit {
        vram: u64::MAX,
        speed: SPEED,
        sum_ns: super::attention::sum_ns(speeds.len()),
    };
    let limits: Vec<_> = speeds.iter().map(|&speed| Limit { speed, ..gpu }).collect();
    let plan = super::binding::compile(d.finish()?, &digests, &limits)?;
    hp.arch.check_plan(&plan)?;
    Ok(plan)
}

/// A digest of `g`'s metadata and of its tensors' names, types, shapes and places. Not of the
/// weights: two files that differ only there have the same one.
pub(crate) fn identity(g: &GgufFile) -> [u8; 32] {
    let mut h = Sha256::new();
    for (k, v) in g.metadata() {
        h.update(format!("{k}={v:?}\n").as_bytes());
    }
    let ckpt = g.checkpoint();
    if let Some(c) = &ckpt {
        h.update(format!("safetensors {:?}\n", c.config()).as_bytes());
        for t in c.tensors() {
            let shard = c.locate(&t.name).unwrap().0;
            h.update(format!("{shard} {t:?}\n").as_bytes());
        }
    }
    for t in g.tensors() {
        if ckpt.is_some() {
            h.update(format!("{:?}\n", g.source_recipe(&t.name)).as_bytes());
            if let Some(stack) = g.nvfp4_stack(&t.name) {
                h.update(format!("{stack:?}\n").as_bytes());
            }
            if let Some(crate::gguf::Recipe::Gather(parts)) = g.recipe(&t.name) {
                h.update(format!("{parts:?}\n").as_bytes());
            }
        }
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
    report_for(files, p, KvTypes::default()).expect("F16 fits any head")
}

pub(crate) fn report_for(files: &[&GgufFile], p: &Plan, types: KvTypes) -> Check<String> {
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
    let cut: std::collections::BTreeSet<_> = p.ranks[0]
        .cuts
        .keys()
        .map(|&id| {
            let param = &p.global.params[id as usize];
            (param.file as usize, param.name.as_str())
        })
        .collect();
    let mut replicated = std::collections::BTreeSet::new();
    for (file, g) in files.iter().enumerate() {
        for t in g.tensors() {
            if !cut.contains(&(file, t.name.as_str())) {
                let mut name: Vec<_> = t.name.split('.').collect();
                if name.len() > 2 && name[0] == "blk" {
                    name[1] = "*";
                }
                replicated.insert(name.join("."));
            }
        }
    }
    let _ = writeln!(
        out,
        "replicated weights: {}",
        replicated.into_iter().collect::<Vec<_>>().join(", ")
    );
    for (key, why) in &p.whole {
        let _ = writeln!(out, "  {key} whole: {why}");
    }
    out += "counts:\n";
    let mut seen = BTreeMap::new();
    for (i, d) in p.global.dims.iter().enumerate() {
        let mine = p.ranks.iter().map(|r| r.dims[i].to_string()).collect();
        let key = match d.element {
            Some(layer) if files[0].architecture().as_deref() == Some("gemma4") => {
                format!("{}[{layer}]", d.key)
            }
            _ => d.key.clone(),
        };
        seen.insert(key, row(mine));
    }
    for (key, n) in seen {
        let _ = writeln!(out, "  {key}: {n}");
    }
    let held = super::proof::Held::part(&p.global.axes, &p.maps);
    let mut layers = BTreeMap::new();
    for (&q, &(kv, width)) in &p.global.attention {
        let mut copies = 0;
        let mut sizes = std::collections::BTreeSet::new();
        let mut shares = vec![];
        for rank in 0..ranks {
            let query = held.axis(q, rank)[0];
            let key = held.axis(kv, rank)[0];
            sizes.insert(query.len);
            copies += key.len;
            let (d, values) = (width as usize, (key.len * width) as usize);
            if !types.k.fits(d, values) || !types.v.fits(d, values) {
                return Err(format!(
                    "rank {rank}: cache row of {values} values does not fit {types:?}"
                ));
            }
            shares.push(format!(
                "Q {}..{}, KV {}..{}, {} B",
                query.at,
                query.at + query.len,
                key.at,
                key.at + key.len,
                types.row_bytes(d, values)
            ));
        }
        let extra = copies - p.global.axes[kv as usize].size;
        let why = if sizes.len() > 1 {
            ", uneven to fit uniform paged groups and blocks"
        } else {
            ""
        };
        let line = format!("{} ({extra} extra KV copies{why})", row(shares));
        *layers.entry(line).or_insert(0) += 1;
    }
    for (line, n) in layers {
        let _ = writeln!(
            out,
            "  attention x{n}, KV {:?}/{:?} per cached cell per layer: {line}",
            types.k, types.v
        );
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
    let exact = row(p.ranks.iter().map(|r| mine(r).to_string()).collect());
    let _ = writeln!(out, "weight bytes: {exact} of {whole}");
    let _ = writeln!(out, "weights: {bytes} GiB of {}", gib(whole));
    if files[0].architecture().as_deref() == Some("qwen4exp")
        && let Some(t) = files[0].tensor(crate::model::qwen4::NGRAM_TABLE)
    {
        let _ = writeln!(
            out,
            "including {} bytes of host lookup table per rank",
            t.size
        );
    }
    let head = |j: &&super::Join| p.global.nodes[j.producer as usize].site.space > 0;
    let drafts = p.joins.iter().filter(head).count();
    let _ = write!(out, "sums: {} a step", p.joins.len() - drafts);
    if drafts > 0 {
        let _ = write!(out, ", {drafts} a drafted token");
    }
    use crate::gguf::SourceRecipe;
    if p.global.sources.values().any(|s| {
        matches!(
            **s,
            SourceRecipe::Nvfp4 { .. } | SourceRecipe::Nvfp4Stack(_)
        )
    }) {
        out +=
            "\nNVFP4 source: 8 code bytes and one scale per 16 columns, four blocks per ggml block";
        for (i, file) in files.iter().enumerate() {
            let comparison = compare_hand(files[0], file, i as u32, p)
                .unwrap_or_else(|why| format!("refused: {why}"));
            let _ = write!(out, "\nfile {i}, hand splitter: {comparison}");
        }
    }
    Ok(out)
}

fn compare_hand(model: &GgufFile, g: &GgufFile, file: u32, p: &Plan) -> Check<String> {
    use crate::tp_net::shard::{qwen4::Piece, qwen35};
    let n = p.ranks.len();
    use crate::tp_net::shard::qwen4;
    let flash = model.architecture().as_deref() == Some("qwen4exp");
    let dims = if flash {
        qwen4::Dims::of(g)?
    } else {
        qwen35::split_dims(model, n)?
    };
    let tensors = g.tensors();
    let mut out = String::new();
    for r in &p.ranks {
        let pieces: Vec<_> = if flash {
            // The hand loader also checks the head's native I8 scales.
            qwen4::view(g, r.rank, n)?;
            let down =
                |il: usize, name: &str| g.tensor(&format!("blk.{il}.{name}")).map(|t| t.ggml_type);
            tensors
                .iter()
                .map(|t| qwen4::piece(&dims, t, &down, n, r.rank))
                .collect()
        } else {
            qwen35::pieces(&tensors, &dims, r.rank, n).collect()
        };
        let cuts: BTreeMap<_, _> = r
            .cuts
            .iter()
            .filter_map(|(&id, cut)| {
                let param = &p.global.params[id as usize];
                (param.file == file).then_some((param.name.as_str(), cut))
            })
            .collect();
        for (t, hand) in tensors.iter().zip(pieces) {
            let along = |dim, ranges: Vec<(u64, u64)>| Cut::Along {
                dim,
                runs: ranges
                    .into_iter()
                    .map(|(at, len)| super::Run { at, len })
                    .collect(),
            };
            let hand = match hand? {
                Piece::Mirrored => Cut::All,
                Piece::Cols(v) => along(0, v),
                Piece::Rows(v) => along(1, v),
                Piece::Experts(v) => along(2, v),
            };
            let mine = cuts.get(t.name.as_str()).copied().unwrap_or(&Cut::All);
            if *mine != hand && super::slices(t, mine)? != super::slices(t, &hand)? {
                let why = if flash {
                    "the hand splitter takes equal halves, the plan also checks joint sums and scale tiles"
                } else if *mine == Cut::All {
                    "planner kept this group whole (see counts and whole groups, raw FP8 needs multiples of 32 columns)"
                } else if t.name.contains(".ffn_") {
                    "planner ties FFN widths across layers, hand splitter rounds each layer independently"
                } else {
                    "planner allows KV replication and uneven groups, hand splitter takes equal groups"
                };
                let _ = write!(
                    out,
                    "\n  rank {} {}: plan {mine:?}, hand {hand:?} ({why})",
                    r.rank, t.name
                );
            }
        }
    }
    if out.is_empty() {
        Ok(format!(
            "same ranges for all {} tensors on all {n} ranks",
            tensors.len()
        ))
    } else {
        Ok(format!("differences{out}"))
    }
}
