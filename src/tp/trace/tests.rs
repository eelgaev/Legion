//! Every tiny model's own graph, cut over any number of ranks.

mod models;
mod toys;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use super::audit::audit;
use super::lower::{Model, Split, lower};
use super::record::{Trace, op_name};
use super::rules::derive;
use super::run::{Values, held, run};
use crate::gguf::GgufFile;
use crate::tp::Maps;
use crate::tp::search::{Candidate, Limit, candidates, choose};
use crate::tp_net::tests::tensor_bytes;
use models::Case;

/// A weight of a case: its node, its file and its name.
type Weight = (usize, usize, String);

/// The weights of `c`, and the names of the tensors no graph read.
fn weights(c: &Case) -> (Vec<Weight>, Vec<String>) {
    let (mut out, mut unread) = (Vec::new(), Vec::new());
    for (f, path) in c.files.iter().enumerate() {
        // A checkpoint's names are not the loaded weights'.
        if path.is_dir() {
            // Inputs are there once a graph, weights once.
            let mut seen: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
            for &i in c.trace.leaves.keys() {
                seen.entry(&c.trace.nodes[i].name).or_default().push(i);
            }
            let once = seen.into_iter().filter(|x| x.1.len() == 1);
            out.extend(once.map(|(n, i)| (i[0], f, n.to_string())));
            continue;
        }
        let g = GgufFile::open(path).unwrap();
        for t in g.tensors() {
            let bytes = tensor_bytes(&g, &t.name);
            // A head's tensors can have the names of the model's.
            let is = |i: &usize, b: &Vec<u8>| c.trace.nodes[*i].name == t.name && *b == bytes;
            let node = c
                .trace
                .leaves
                .iter()
                .filter(|(i, b)| is(i, b))
                .map(|x| *x.0);
            match node.min() {
                Some(i) => out.push((i, f, t.name)),
                None => unread.push(t.name),
            }
        }
    }
    (out, unread)
}

fn model(t: &Trace, w: &[usize]) -> Model {
    let files = (0..).zip(w).map(|(i, &n)| (n, (0, i))).collect();
    lower(t, derive(t), &files)
}

fn ranks(speeds: &[u64], sum_ns: u64) -> Vec<Limit> {
    let one = |&s| Limit {
        vram: u64::MAX,
        speed: 1000 * s,
        sum_ns,
    };
    speeds.iter().map(one).collect()
}

/// The cut the search makes of `m` where sums take `sum_ns`, and why others were none.
fn cut(m: &Model, speeds: &[u64], sum_ns: u64) -> (Candidate, Vec<String>) {
    let limits = ranks(speeds, sum_ns);
    let (options, refused) = candidates(&m.program, &limits).unwrap();
    (choose(&m.program, &limits, &options).unwrap(), refused)
}

/// What the builders of dense Qwen3.5 and Muse say of their layers, against their graphs: every
/// cut the search makes of the description, over even and uneven ranks, is one of the graph,
/// with the same shares of every weight and as many sums a step.
#[test]
fn descriptions_match_the_graphs() {
    for make in models::described() {
        let c = make();
        let g = GgufFile::open(&c.files[0]).unwrap();
        let said = crate::tp::roles::tests::describe(&g);
        let (w, _) = weights(&c);
        // The model's own file, and its first step: a step is what a description is of.
        let nodes: Vec<usize> = w.iter().filter(|x| x.1 == 0).map(|x| x.0).collect();
        let m = model(&c.trace, &nodes);
        for speeds in [&[1, 1][..], &[1; 3], &[1; 5], &[3, 1]] {
            let limits = ranks(speeds, 0);
            let (options, _) = candidates(&said, &limits).unwrap();
            let plan = choose(&said, &limits, &options).unwrap();
            assert!(!plan.maps.is_empty());
            let real = audit(&said, &plan.maps, &m, &limits);
            let real = real.unwrap_or_else(|e| panic!("{} {speeds:?}: {e}", c.name));
            let first = c.trace.outputs[0].0;
            let step = real.joins.iter().filter(|j| j.producer as usize <= first);
            assert_eq!(step.count(), plan.joins.len(), "{} {speeds:?}", c.name);
        }
    }
}

/// `name` for every layer.
fn collapse(name: &str) -> String {
    let mut p: Vec<&str> = name.split('.').collect();
    if p.len() > 2 && p[0] == "blk" {
        p[1] = "*";
    }
    p.join(".")
}

/// Node `i` in a line.
fn told(t: &Trace, i: usize) -> String {
    let n = &t.nodes[i];
    let src: Vec<String> = (n.src.iter().flatten())
        .map(|&s| {
            let x = &t.nodes[s];
            format!(
                "{s} {} {:?} {}",
                x.ext.unwrap_or(op_name(x.op)),
                x.ne,
                x.name
            )
        })
        .collect();
    let op = n.ext.unwrap_or(op_name(n.op));
    format!(
        "{i} {op} {:?} {:?} {:?} {} <- {src:?}",
        n.ty, n.ne, n.view, n.name
    )
}

/// What node `at` is computed from, with what rank 0 holds of it.
fn around(t: &Trace, s: &Split<'_>, at: usize, deep: usize) {
    let (mut all, mut now) = (BTreeSet::new(), vec![at]);
    for _ in 0..deep {
        all.extend(now.iter().copied());
        let up = now.iter().flat_map(|&i| t.nodes[i].src.iter().flatten());
        now = up.copied().collect();
    }
    for i in all {
        let of = |p: &crate::tp::proof::Dims| -> Vec<usize> {
            p.iter().map(|d| s.kept(d, 0).len()).collect()
        };
        let held: Vec<_> = s.model.dims[i].iter().map(of).collect();
        println!("    AROUND {} holds {held:?} {:?}", told(t, i), s.places[i]);
    }
}

/// How far a cut's values may be from the whole model's, relative to a tensor's largest:
/// other sums in another order, and ggml's GELU, a table by F16 inputs.
const CLOSE: f32 = 5e-3;

/// Runs `c` cut by `speeds` against `whole`; what is wrong with it, or the cut.
fn check(c: &Case, m: &Model, speeds: &[u64], whole: &Values) -> Result<Candidate, String> {
    let (best, _) = cut(m, speeds, 1000);
    let split = Split::new(m, &best.maps).unwrap();
    if best.joins.is_empty() {
        return Err("nothing cut".into());
    }
    let (r, _) = run(&c.trace, &split, Some(whole));
    // Launches today's kernels do not make: heads in groups of several sizes on one rank.
    let known = |o: &&str| speeds[0] != speeds[1] && ["MUL_MAT", "ink_attn"].contains(o);
    if !r.uneven.iter().all(|o| known(&o)) {
        return Err(format!("uneven {:?}", r.uneven));
    }
    if r.worst.0 > CLOSE {
        if let Some(at) = r.first.as_ref().and_then(|f| f.split(' ').nth(2)) {
            around(&c.trace, &split, at.parse().unwrap(), 5);
        }
        return Err(format!("{r:?}"));
    }
    Ok(best)
}

/// The whole model by the runner, which must be ggml's to the bit.
fn whole(c: &Case, m: &Model) -> Values {
    let none = Maps::new();
    let (_, whole) = run(&c.trace, &Split::new(m, &none).unwrap(), None);
    for (i, b) in &c.trace.outputs {
        // A write's token node, which only orders its readers, has no value.
        let token = c.trace.nodes[*i].ext.is_some() && b.len() == 4;
        assert!(
            token || whole[*i].is_empty() || whole[*i] == *b,
            "{} {i}",
            c.name
        );
    }
    whole
}

fn unknown(t: &Trace, m: &Model) -> BTreeSet<&'static str> {
    let all = t.nodes.iter().zip(&m.flows).filter(|x| !x.1.known);
    all.map(|(n, _)| n.ext.unwrap_or(op_name(n.op))).collect()
}

/// The weights whose shares at two ranks are not the hand-written rule's, by case. All are
/// right; the rule leaves more whole, or cuts experts whole where the search cuts their rows.
const OTHER: &[(&str, &[&str])] = &[
    // One more sum for a projection the rule leaves whole.
    (
        "qwen4exp + MTP",
        &["blk.*.ple_key.weight", "blk.*.ple_value.weight"],
    ),
    (
        "gemma4 dense + assistant",
        &["nextn.post_projection.weight"],
    ),
    // Whole experts by hand, half of every expert here.
    (
        "deepseek41",
        &[
            "blk.*.engram_wkv.weight",
            "blk.*.ffn_down_exps.weight",
            "blk.*.ffn_gate_exps.weight",
            "blk.*.ffn_up_exps.weight",
        ],
    ),
    (
        "nemochonk + MTP",
        &[
            "blk.*.ffn_down.weight",
            "blk.*.ffn_down_shexp.weight",
            "blk.*.ffn_up.weight",
            "blk.*.ffn_up_shexp.weight",
        ],
    ),
    // By hand the FFN only.
    ("DFlash", DRAFT),
    ("DFlash 2", DRAFT2),
    ("DSpark", SPARK),
];
const DRAFT: &[&str] = &[
    "blk.*.attn_k.weight",
    "blk.*.attn_output.weight",
    "blk.*.attn_q.weight",
    "blk.*.attn_v.weight",
    "fc.weight",
];
const SPARK: &[&str] = &[
    "blk.*.attn_k.weight",
    "blk.*.attn_output.weight",
    "blk.*.attn_q.weight",
    "blk.*.attn_v.weight",
    "fc.weight",
    "markov_w2.weight",
];
const DRAFT2: &[&str] = &[
    "blk.*.attn_k.weight",
    "blk.*.attn_output.weight",
    "blk.*.attn_q.weight",
    "blk.*.attn_v.weight",
    "fc.weight",
    "selector_hidden.weight",
];

/// The weights of which `best` gives a rank other bytes than the hand-written rule, if there
/// is one.
fn others(c: &Case, m: &Model, w: &[Weight], best: &Candidate) -> Option<Vec<String>> {
    let split = Split::new(m, &best.maps).unwrap();
    let mut out = BTreeSet::new();
    for r in 0..2 {
        let hand = (c.hand)(r, 2).ok()?;
        for (i, f, name) in w {
            let theirs = hand[*f].get(name);
            if theirs != Some(&held(&c.trace, &split, *i, r)) {
                out.insert(collapse(name));
            }
        }
    }
    Some(out.into_iter().collect())
}

/// `f` of every case, a few at a time; what is wrong with them.
fn each(f: impl Fn(&Case) -> Vec<String> + Sync) -> Vec<String> {
    let next = AtomicUsize::new(0);
    let work = || {
        let mut out = Vec::new();
        while let Some(make) = models::all()
            .into_iter()
            .nth(next.fetch_add(1, Ordering::Relaxed))
        {
            out.extend(f(&make()));
        }
        out
    };
    std::thread::scope(|s| {
        let all: Vec<_> = (0..6).map(|_| s.spawn(work)).collect();
        all.into_iter().flat_map(|t| t.join().unwrap()).collect()
    })
}

/// What is wrong with `c` cut from its graph alone over each of `ranks`.
fn all_ranks(c: &Case, ranks: &[&[u64]]) -> Vec<String> {
    let mut wrong = Vec::new();
    let (w, _) = weights(c);
    let nodes: Vec<usize> = w.iter().map(|x| x.0).collect();
    let m = model(&c.trace, &nodes);
    let odd = unknown(&c.trace, &m);
    if !odd.is_empty() {
        wrong.push(format!("{}: no rule for {odd:?}", c.name));
    }
    let all = whole(c, &m);
    for &speeds in ranks {
        let best = match check(c, &m, speeds, &all) {
            Ok(best) => best,
            Err(e) => {
                wrong.push(format!("{} {speeds:?}: {e}", c.name));
                continue;
            }
        };
        let known = OTHER.iter().find(|x| x.0 == c.name);
        if speeds == [1, 1]
            && let Some(other) = others(c, &m, &w, &best)
            && other != known.map_or(&[][..], |x| x.1)
        {
            wrong.push(format!("{}: other than by hand: {other:?}", c.name));
        }
    }
    wrong
}

/// Every model and drafter, cut from its graph alone over 2 to 5 even and over uneven ranks,
/// computes in every node what it computes whole: prompt, decode, a verify step with a partial
/// commit, a restored state. At two ranks its weights are cut as the hand-written rule cuts
/// them, but for [`OTHER`].
#[test]
fn every_model_is_cut_right() {
    let ranks = [&[1, 1][..], &[1; 3], &[1; 4], &[1; 5], &[2, 1], &[3, 2, 1]];
    let wrong = each(|c| all_ranks(c, &ranks));
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Without any one of its sums a cut is wrong, and the run says so.
#[test]
fn a_lost_sum_is_caught() {
    for make in models::described() {
        let c = make();
        let (w, _) = weights(&c);
        let m = model(&c.trace, &w.iter().map(|x| x.0).collect::<Vec<_>>());
        let all = whole(&c, &m);
        let (best, _) = cut(&m, &[1, 1], 0);
        let sums = Split::new(&m, &best.maps).unwrap().sums;
        // Every seventh: each is a run of the model.
        for lost in sums.iter().step_by(7) {
            // The last node of a graph has no reader to notice.
            if !c.trace.nodes.iter().any(|n| n.src.contains(&Some(*lost))) {
                continue;
            }
            let mut split = Split::new(&m, &best.maps).unwrap();
            split.sums.remove(lost);
            let (r, _) = run(&c.trace, &split, Some(&all));
            assert!(r.worst.0 > 2.0 * CLOSE, "{} {lost}: {r:?}", c.name);
        }
    }
}

/// Legion's ops in the graphs it builds for a GPU, as far as they build on the CPU: what a
/// trace must not take apart.
const FUSED: &[(&str, &[&str])] = &[
    ("qwen35 + MTP", &["conv_silu"]),
    (
        "qwen4exp + MTP",
        &[
            "conv_silu",
            "hc_norm",
            "qsa_pool_mask",
            "router_topk",
            "router_weights",
        ],
    ),
    (
        "nemochonk + MTP",
        &[
            "conv_silu",
            "nc_decay",
            "nc_out",
            "nc_prep",
            "relu_clamp_sqr",
        ],
    ),
];

/// The GPU's graphs keep their fused ops when traced, every one has a rule, and cut they
/// compute the whole model's values too.
#[test]
fn fused_graphs_are_cut_right() {
    let exe = std::env::current_exe().unwrap();
    let out = std::process::Command::new(&exe)
        .args([
            "tp::trace::tests::fused_graphs",
            "--exact",
            "--ignored",
            "--nocapture",
        ])
        .output()
        .unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    println!("{}", text(&out.stdout));
    assert!(
        out.status.success(),
        "{}{}",
        text(&out.stdout),
        text(&out.stderr)
    );
}

#[test]
#[ignore = "switches the whole process to the GPU's graphs: fused_graphs_are_cut_right runs it"]
fn fused_graphs() {
    crate::model::cluster_select::set_cuda(true);
    let wrong = each(|c| {
        let mut wrong = all_ranks(c, &[&[3, 2, 1]]);
        let ops: BTreeSet<&str> = c.trace.nodes.iter().filter_map(|n| n.ext).collect();
        if let Some((_, want)) = FUSED.iter().find(|x| x.0 == c.name)
            && !want.iter().all(|o| ops.contains(o))
        {
            wrong.push(format!("{}: {ops:?}", c.name));
        }
        wrong
    });
    assert!(wrong.is_empty(), "{wrong:#?}");
}
