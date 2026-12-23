//! The check of every graph a planned rank builds, before it can run (#1444).
//!
//! A plan says where the ranks add up their parts: right after the product with a weight cut by
//! its columns. The graphs are built elsewhere, with kernels that take over the ops around a
//! matmul where they can, on a GPU others than on the CPU. One that adds the residual inside
//! the product gives every rank's part the whole residual, and the sum has it twice. So each
//! graph is walked once, when it has its memory and after every rewrite: what a product with a
//! cut weight makes must reach one sum through known linear operations. Token gathers use the
//! same transport but carry whole results in disjoint columns.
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
        post_alloc::set_weight_check(check);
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
    "stage_done",
];

/// Legion's matmuls that compute `w @ x` (times the weight's scale) and no more.
const PRODUCTS: &[&str] = &[
    "fp8_mm",
    "hopper_bf16_gemm",
    "i8_mm",
    "mmq_preq",
    "nvfp4_mvq",
    "q40_mm",
    "q4k_mv",
    "q8_head",
    "q8_head_out",
    "q8_mmq",
    "q8_mv",
    "q_small_m",
    "shared_q8_small",
    "tu_mmq",
];

/// Indexed products, each returning a row per selected expert.
const INDEXED: &[&str] = &[
    "mmq_ids",
    "mmq_few",
    "expert_mv",
    "nvfp4_once",
    "fp8_block_mmid",
    "nvfp4_mm_id",
    "nvfp4_a4_mm_id",
];

/// Any epilogue that changes the partial, or an error for an unknown kernel.
fn more(name: &str, t: &ffi::ggml_tensor) -> Check<Option<&'static str>> {
    use crate::model::nvfp4_mm;
    let p = external_params(t);
    Ok(match name {
        "nvfp4_mm_id" | "nvfp4_a4_mm_id" if nvfp4_mm::skipping(t) || nvfp4_mm::unread(t) => {
            Some("skips rows of")
        }
        "fp8_mm8" => (p[1] != 0).then_some("adds the residual to"),
        "q8_group" => {
            (!matches!(p[0], 0 | 3) || !t.src[3].is_null()).then_some("mixes other products with")
        }
        "nvfp4_mm" | "nvfp4_mm_id" => {
            (t.op_params[nvfp4_mm::P_ACT] != 0).then_some("changes the output of")
        }
        "nvfp4_a4_mm" | "nvfp4_a4_mm_id" if p[1] != 0 => Some("changes the output of"),
        "nvfp4_a4_mm_id" if p[2] == 0 => None,
        "nvfp4_a4_mm" if p[crate::model::nvfp4_a4::P_BY_EXCHANGE] != 0 => Some("defers"),
        "nvfp4_a4_mm" => (p[2] != 0).then_some("adds the residual to"),
        "mmq_ids" | "nvfp4_once" | "fp8_block_mmid" => None,
        "expert_mv" if p[1..].iter().all(|&v| v == 0) => None,
        "mmq_few" | "mmq_few_dense" => (p[0] != 0).then_some("puts an activation on"),
        "dense_mv" | "dense_mv_w8" => (p[6] != 0).then_some("puts an activation on"),
        _ if PRODUCTS.contains(&name) => None,
        _ => return Err(format!("{name} is not known to only multiply")),
    })
}

struct Product<'a> {
    name: &'a str,
    routed: bool,
    summed: bool,
}

#[derive(Clone, Copy)]
struct Choices {
    product: usize,
    start: usize,
    end: usize,
    count: usize,
}

/// A product, consecutive routed choices of one product, or two flat products.
#[derive(Clone, Copy)]
enum Partial {
    Product(usize),
    Slice(Choices),
    Packed(usize, usize, usize),
}

impl Partial {
    fn first(self) -> usize {
        match self {
            Self::Product(i) | Self::Slice(Choices { product: i, .. }) | Self::Packed(i, ..) => i,
        }
    }
}

fn bytes(t: &ffi::ggml_tensor) -> usize {
    t.ne.iter().product::<i64>() as usize * 4
}

// Each graph must use its own interval of the same partition, including odd steps.
fn token_gather(
    sum: &ffi::ggml_tensor,
    pad: &ffi::ggml_tensor,
    local: &ffi::ggml_tensor,
) -> Check<()> {
    let (rank, ranks) = crate::model::core::pair::sum::participants(sum);
    let n = sum.ne[1];
    let split = n - n / 2;
    let (left, right) = if rank == 0 {
        (0, n - split)
    } else {
        (split, 0)
    };
    if ranks != 2
        || !(0..2).contains(&rank)
        || n < 2
        || local.ne != [sum.ne[0], n - left - right, 1, 1]
        || sum.ne[2..] != [1, 1]
        || pad.op_params[..9] != [0, 0, left as i32, right as i32, 0, 0, 0, 0, 0]
    {
        return Err(format!(
            "token gather: rank {rank} must own tokens {left}..{} of {n}",
            n - right
        ));
    }
    Ok(())
}

fn linear(
    t: &ffi::ggml_tensor,
    src: &[&ffi::ggml_tensor],
    ext: Option<&str>,
    view: bool,
    open: &[Partial],
    routed: bool,
    first: bool,
) -> Option<Partial> {
    use Partial::*;
    match *open {
        [Product(i)] => {
            let x = src[0];
            let [width, used, n, _] = x.ne;
            if routed && t.op == ffi::ggml_op_GGML_OP_VIEW && used > 1 {
                let stride = x.nb[1];
                let e = t.view_offs.checked_div(stride)?;
                return (e < used as usize
                    && t.view_offs == e * stride
                    && t.ne == [width, n, 1, 1]
                    && t.nb[1] == x.nb[2])
                    .then_some(Slice(Choices {
                        product: i,
                        start: e,
                        end: e + 1,
                        count: used as usize,
                    }));
            }
            let combine = match ext {
                Some("moe_combine") => src.len() == 2 && src[1].ne == [1, used, n, 1],
                Some("moe_sum_gate") => {
                    let p = external_params(t);
                    matches!(p[0], 0 | 1)
                        && p[1] == 0
                        && i64::from(p[2]) == used
                        && p[3..].iter().all(|&v| v == 0)
                        && src.len() == 1 + p[0] as usize
                }
                _ => false,
            };
            (view
                || t.op == ffi::ggml_op_GGML_OP_CONT
                || t.op == ffi::ggml_op_GGML_OP_MUL
                || (routed && first && combine && t.ne == [width, n, 1, 1]))
            .then_some(Product(i))
        }
        [Slice(a), Slice(b)]
            if t.op == ffi::ggml_op_GGML_OP_ADD
                && a.product == b.product
                && a.end == b.start
                && a.count == b.count =>
        {
            Some(if a.start == 0 && b.end == a.count {
                Product(a.product)
            } else {
                Slice(Choices { end: b.end, ..a })
            })
        }
        [Product(i), Product(j)]
            if t.op == ffi::ggml_op_GGML_OP_CONCAT
                && t.op_params[0] == 0
                && t.ne[1..] == [1; 3] =>
        {
            Some(Packed(i, j, bytes(src[0])))
        }
        _ => None,
    }
}

/// Whether the graph `g` adds up the ranks' parts as the plan says; true for one that reads no
/// weight of a plan.
///
/// # Safety
/// `g` is a live graph, allocated and rewritten, none of whose nodes has run.
pub(crate) unsafe fn check(g: *mut ffi::ggml_cgraph, copies: &HashMap<usize, usize>) -> Check<()> {
    let cuts = CUTS.read().unwrap_or_else(PoisonError::into_inner);
    if cuts.is_empty() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    // Every product with a weight cut by columns, and whether it is summed yet.
    let mut products: Vec<Product<'_>> = Vec::new();
    // The tensors that are a rank's part of one of them.
    let mut parts: HashMap<usize, Partial> = HashMap::new();
    let mut unpack: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    let mut fetched = HashMap::new();
    let mut gathers = Vec::new();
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
        let mut src = Vec::new();
        let mut stack = false;
        for &s in t.src.iter().filter(|s| !s.is_null()) {
            // SAFETY: the graph keeps its sources alive.
            let input = unsafe { &*s };
            src.push(input);
            if let Some(pieces) = unpack.get_mut(&(s as usize)) {
                let piece = (t.view_offs, bytes(t));
                let index = pieces
                    .iter()
                    .position(|&v| v == piece)
                    .ok_or("invalid view of packed sum")?;
                if t.op != ffi::ggml_op_GGML_OP_VIEW
                    || t.ne[2..] != [1, 1]
                    || t.nb[1] != t.ne[0] as usize * 4
                {
                    return Err("invalid view of packed sum".into());
                }
                pieces.swap_remove(index);
            }
            let root = if input.view_src.is_null() {
                s
            } else {
                input.view_src
            };
            let key = root as usize;
            let key = copies.get(&key).unwrap_or(&key);
            if let Some(weight) = cuts.get(key).or_else(|| fetched.get(key).copied()) {
                // SAFETY: the root is the live source or its backing tensor.
                stack |= unsafe { (*root).ne[2] > 1 };
                weights.push(weight);
            }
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
        if stack
            && let Some(e) = ext
            && !INDEXED.contains(&e)
        {
            return Err(format!(
                "{e} is not a known expert product with {}",
                weights[0].1
            ));
        }
        if ext == Some("pair_sum") {
            if src.len() != 1 || src[0].ne != t.ne {
                return Err("pair_sum needs one input of the output shape".into());
            }
            let Some(&p) = open.first() else {
                let pad = src[0];
                if pad.op == ffi::ggml_op_GGML_OP_PAD && !pad.src[0].is_null() {
                    // SAFETY: a live PAD node takes the unpadded tensor first.
                    gathers.push((t, pad, unsafe { &*pad.src[0] }));
                } else {
                    whole = true;
                }
                continue;
            };
            let mut join = |id: usize| {
                let product = &mut products[id];
                let name = product.name;
                if std::mem::replace(&mut product.summed, true) {
                    return Err(format!("the product with {name} is summed twice"));
                }
                Ok(())
            };
            match p {
                Partial::Product(i) => join(i)?,
                Partial::Packed(i, j, split) => {
                    join(i)?;
                    join(j)?;
                    unpack.insert(at, vec![(0, split), (split, bytes(t) - split)]);
                }
                Partial::Slice(Choices { product: i, .. }) => {
                    return Err(format!("incomplete weighted sum of {}", products[i].name));
                }
            }
        } else if let Some((_, name)) = weights.iter().find(|w| w.0).filter(|_| !view) {
            if weights.len() > 1 || !open.is_empty() {
                return Err(format!("{} takes more than {name} at once", what()));
            }
            // A cache fetch copies selected matrices as I32 rows.
            if t.op == ffi::ggml_op_GGML_OP_GET_ROWS && src[0].type_ == crate::ggml::types::I32 {
                fetched.insert(at, weights[0]);
                continue;
            }
            let more = match ext {
                Some(e) => more(e, t).map_err(|e| format!("{name}: {e}"))?,
                None if matches!(
                    t.op,
                    ffi::ggml_op_GGML_OP_MUL_MAT | ffi::ggml_op_GGML_OP_MUL_MAT_ID
                ) =>
                {
                    None
                }
                None => return Err(format!("{name}: {} is no matmul", what())),
            };
            if let Some(more) = more {
                let e = what();
                return Err(format!(
                    "{e} {more} a rank's part of the product with {name}"
                ));
            }
            parts.insert(at, Partial::Product(products.len()));
            products.push(Product {
                name,
                summed: false,
                routed: t.op == ffi::ggml_op_GGML_OP_MUL_MAT_ID
                    || ext.is_some_and(|e| INDEXED.contains(&e)),
            });
        } else if let Some(p) = open.first() {
            let Product { name, routed, .. } = products[p.first()];
            let first = parts.contains_key(&(t.src[0] as usize));
            let out = linear(t, &src, ext, view, &open, routed, first).ok_or_else(|| {
                format!("{} reads a rank's part of the product with {name}", what())
            })?;
            parts.insert(at, out);
        }
    }
    if unpack.values().any(|pieces| !pieces.is_empty()) {
        return Err("packed sum not fully unpacked".into());
    }
    if planned {
        for (sum, pad, local) in gathers {
            token_gather(sum, pad, local)?;
        }
    }
    if planned && whole {
        return Err("a sum over the ranks of what is no rank's part of a product".into());
    }
    if let Some(Product { name, .. }) = products.iter().find(|p| !p.summed) {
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
