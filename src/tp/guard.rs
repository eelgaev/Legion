//! The check of every graph a planned rank builds, before it can run (#1444).
//!
//! A plan says where the ranks add up their parts: right after the product with a weight cut by
//! its columns. The graphs are built elsewhere, with kernels that take over the ops around a
//! matmul where they can, on a GPU others than on the CPU. One that adds the residual inside
//! the product gives every rank's part the whole residual, and the sum has it twice. So each
//! graph is walked once, when it has its memory and after every rewrite: what a product with a
//! cut weight makes must reach one sum of the ranks, through nothing but views, and no kernel
//! may do more to it than the product. A kernel that is not known to do only that is refused.
//!
//! A kept graph runs again without another walk: its nodes do not change after it.

use std::collections::{BTreeMap, HashMap};
use std::sync::{PoisonError, RwLock};

use super::{Check, Cut, Plan};
use crate::ggml::{external_params, ffi, op_of, post_alloc};

#[cfg(test)]
mod tests;

/// The loaded weights that are cut, by their tensor: whether by the columns of a matrix, and the
/// name.
static CUTS: RwLock<BTreeMap<usize, (bool, String)>> = RwLock::new(BTreeMap::new());

/// Has the graphs over one rank's weights checked while it lives.
#[derive(Debug)]
pub struct Guard {
    pub digest: [u8; 32],
    weights: Vec<usize>,
    pub(crate) sums: std::collections::BTreeSet<(u32, u16)>,
}

impl Guard {
    /// Rank `rank`'s weights under `p`; `find` gives the tensors a name is read from. What is
    /// not loaded (a head nothing drafts with) no graph reads. Of a copy that is not here the
    /// graphs' sums are refused, as sums of a value that is whole.
    pub fn new(p: &Plan, rank: usize, find: impl Fn(&str) -> Vec<*mut ffi::ggml_tensor>) -> Self {
        let cuts = p.ranks[rank]
            .cuts
            .iter()
            .filter_map(|(&id, cut)| match cut {
                Cut::Along { dim, .. } => {
                    let x = &p.global.params[id as usize];
                    // A vector (a bias per head) has no columns.
                    let matrix = x.shape.iter().skip(1).any(|&n| n > 1);
                    Some((*dim == 0 && matrix, &x.name))
                }
                Cut::All => None,
            });
        let all = cuts.flat_map(|(columns, name)| {
            let tensors = find(name).into_iter();
            tensors.map(move |t| (t as usize, (columns, name.clone())))
        });
        let mut guard = Guard::over(p.digest, all.collect());
        for j in &p.joins {
            let site = &p.global.nodes[j.producer as usize].site;
            guard.sums.insert((site.slot, site.op));
        }
        guard
    }

    fn over(digest: [u8; 32], cuts: Vec<(usize, (bool, String))>) -> Self {
        post_alloc::set_check(check);
        let weights = cuts.iter().map(|c| c.0).collect();
        let mut all = CUTS.write().unwrap_or_else(PoisonError::into_inner);
        all.extend(cuts);
        Guard {
            digest,
            weights,
            sums: Default::default(),
        }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let mut all = CUTS.write().unwrap_or_else(PoisonError::into_inner);
        self.weights.iter().for_each(|w| drop(all.remove(w)));
    }
}

/// Legion's ops that read weights ahead of their matmul or order the streams: their results
/// hold nothing.
const NOTHING: &[&str] = &[
    "l2_prefetch",
    "l2_join",
    "side_join",
    "read_ahead",
    "read_join",
];

/// Legion's matmuls that compute `w @ x` (times the weight's scale) and no more.
const PRODUCTS: &[&str] = &[
    "fp8_mm",
    "hopper_bf16_gemm",
    "i8_mm",
    "mmq_preq",
    "nvfp4_mm",
    "nvfp4_mvq",
    "q40_mm",
    "q4k_mv",
    "q8_group",
    "q8_head",
    "q8_head_out",
    "q8_mmq",
    "q8_mv",
    "q_small_m",
    "shared_q8_small",
    "tu_mmq",
];

/// What the matmul `name` with parameters `p` does to its product besides, if anything; an
/// error if it is not known.
fn more(name: &str, p: &[i32]) -> Check<Option<&'static str>> {
    Ok(match name {
        "fp8_mm8" => (p[1] != 0).then_some("adds the residual to"),
        "nvfp4_a4_mm" => (p[2] != 0).then_some("adds the residual to"),
        "mmq_few_dense" => (p[0] != 0).then_some("puts an activation on"),
        "dense_mv" => (p[6] != 0).then_some("puts an activation on"),
        _ if PRODUCTS.contains(&name) => None,
        _ => return Err(format!("{name} is not known to only multiply")),
    })
}

/// Whether the graph `g` adds up the ranks' parts as the plan says; true for one that reads no
/// weight of a plan.
///
/// # Safety
/// `g` is a live graph, allocated and rewritten, none of whose nodes has run.
pub(crate) unsafe fn check(g: *mut ffi::ggml_cgraph) -> Check<()> {
    let cuts = CUTS.read().unwrap_or_else(PoisonError::into_inner);
    if cuts.is_empty() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    // Every product with a weight cut by columns, and whether it is summed yet.
    let mut products: Vec<(&str, bool)> = Vec::new();
    // The tensors that are a rank's part of one of them.
    let mut parts: HashMap<usize, usize> = HashMap::new();
    // Whether it reads a planned weight, and whether it sums what is no part of a product.
    let (mut planned, mut whole) = (false, false);
    // SAFETY: the caller's; a node's sources and what they view are live too.
    let nodes = unsafe { ffi::ggml_graph_n_nodes(g) };
    for i in 0..nodes {
        let (at, t, ext) = unsafe {
            let at = *ffi::ggml_graph_nodes(g).add(i as usize);
            (at as usize, &*at, op_of(at).map(|o| o.name))
        };
        if t.op == ffi::ggml_op_GGML_OP_NONE || ext.is_some_and(|e| NOTHING.contains(&e)) {
            continue;
        }
        let view = matches!(
            t.op,
            ffi::ggml_op_GGML_OP_VIEW
                | ffi::ggml_op_GGML_OP_RESHAPE
                | ffi::ggml_op_GGML_OP_PERMUTE
                | ffi::ggml_op_GGML_OP_TRANSPOSE
        );
        let (mut weights, mut open) = (Vec::new(), Vec::new());
        for &s in t.src.iter().filter(|s| !s.is_null()) {
            // SAFETY: as above.
            let root = unsafe {
                if (*s).view_src.is_null() {
                    s
                } else {
                    (*s).view_src
                }
            };
            weights.extend(cuts.get(&(root as usize)));
            open.extend(parts.get(&(s as usize)).copied());
        }
        planned |= !weights.is_empty();
        let what = || match ext {
            Some(e) => e.to_string(),
            // SAFETY: a static string of ggml's.
            None => unsafe { std::ffi::CStr::from_ptr(ffi::ggml_op_name(t.op)) }
                .to_string_lossy()
                .into_owned(),
        };
        if ext == Some("pair_sum") {
            let Some(&p) = open.first() else {
                whole = true;
                continue;
            };
            let (name, summed) = &mut products[p];
            if std::mem::replace(summed, true) {
                return Err(format!("the product with {name} is summed twice"));
            }
        } else if let Some((_, name)) = weights.iter().find(|w| w.0).filter(|_| !view) {
            if weights.len() > 1 || !open.is_empty() {
                return Err(format!("{} takes more than {name} at once", what()));
            }
            let more = match ext {
                Some(e) => more(e, &external_params(t)).map_err(|e| format!("{name}: {e}"))?,
                None if t.op == ffi::ggml_op_GGML_OP_MUL_MAT => None,
                None => return Err(format!("{name}: {} is no matmul", what())),
            };
            if let Some(more) = more {
                let e = what();
                return Err(format!(
                    "{e} {more} a rank's part of the product with {name}"
                ));
            }
            parts.insert(at, products.len());
            products.push((name, false));
        } else if let [p, ref rest @ ..] = open[..] {
            // A weight's scale goes on every part alike.
            let one = rest.is_empty() && matches!(t.op, ffi::ggml_op_GGML_OP_MUL);
            if !(view || one || t.op == ffi::ggml_op_GGML_OP_CONT) {
                let name = products[p].0;
                let e = what();
                return Err(format!(
                    "{e} reads a rank's part of the product with {name}"
                ));
            }
            parts.insert(at, p);
        }
    }
    if planned && whole {
        return Err("a sum over the ranks of what is no rank's part of a product".into());
    }
    if let Some((name, _)) = products.iter().find(|p| !p.1) {
        return Err(format!("the product with {name} is never summed"));
    }
    if !planned {
        return Ok(());
    }
    tracing::debug!(
        nodes,
        sums = products.len(),
        us = started.elapsed().as_micros() as u64,
        "--tp-plan: graph checked"
    );
    Ok(())
}
