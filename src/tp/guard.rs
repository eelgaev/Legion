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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{PoisonError, RwLock};

use super::{Check, Cut, Plan};
use crate::ggml::{external_params, ffi, op_of, post_alloc};

#[cfg(test)]
mod tests;

/// The loaded weights that are cut, by their tensor: whether by the columns of a matrix, and the
/// name.
struct Weight(bool, String, Option<i32>);
static CUTS: RwLock<BTreeMap<usize, Weight>> = RwLock::new(BTreeMap::new());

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
        Self::for_files(p, rank, None, |_, name| find(name))
    }

    pub(crate) fn for_files(
        p: &Plan,
        rank: usize,
        comm: Option<i32>,
        find: impl Fn(u32, &str) -> Vec<*mut ffi::ggml_tensor>,
    ) -> Self {
        let cuts =
            p.ranks[rank]
                .cuts
                .iter()
                .filter_map(|(&id, cut)| match cut {
                    Cut::Along { dim, .. } => {
                        // The grid is an operand of the same indexed matmul.
                        if p.global.companions.iter().any(|b| {
                            b.child == id && matches!(b.kind, super::Companion::Block { .. })
                        }) {
                            return None;
                        }
                        let x = &p.global.params[id as usize];
                        // A vector (a bias per head) has no columns.
                        let matrix = x.shape.iter().skip(1).any(|&n| n > 1);
                        Some((*dim == 0 && matrix, x.file, &x.name))
                    }
                    Cut::All => None,
                });
        let all = cuts.flat_map(|(columns, file, name)| {
            let tensors = find(file, name).into_iter();
            tensors.map(move |t| (t as usize, (columns, name.clone())))
        });
        let mut guard = Guard::over(p.digest, all.collect(), comm);
        for j in &p.joins {
            let site = &p.global.nodes[j.producer as usize].site;
            guard.sums.insert((site.slot, site.op));
        }
        guard
    }

    fn over(digest: [u8; 32], cuts: Vec<(usize, (bool, String))>, comm: Option<i32>) -> Self {
        post_alloc::set_weight_check(check);
        let weights = cuts.iter().map(|c| c.0).collect();
        let mut all = CUTS.write().unwrap_or_else(PoisonError::into_inner);
        all.extend(
            cuts.into_iter()
                .map(|(id, (col, name))| (id, Weight(col, name, comm))),
        );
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
    "mmid_group",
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
        "mmid_group" | "mmq_ids" | "nvfp4_once" | "fp8_block_mmid" => None,
        "expert_mv" if p[1..].iter().all(|&v| v == 0) => None,
        "mmq_few" | "mmq_few_dense" => (p[0] != 0).then_some("puts an activation on"),
        "dense_mv" if !t.src[2].is_null() => Some("mixes other products with"),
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
    Joint(usize, usize),
    Slice(Choices),
    Packed(usize, usize, usize),
}

impl Partial {
    fn first(self) -> usize {
        match self {
            Self::Product(i)
            | Self::Joint(i, _)
            | Self::Slice(Choices { product: i, .. })
            | Self::Packed(i, ..) => i,
        }
    }
}

fn bytes(t: &ffi::ggml_tensor) -> usize {
    t.ne.iter().product::<i64>() as usize * 4
}

/// Each graph must use its own interval of the same partition, including odd steps.
///
/// # Safety
/// The graph and its inputs are live.
unsafe fn token_gather(
    sum: &ffi::ggml_tensor,
    pad: &ffi::ggml_tensor,
    local: &ffi::ggml_tensor,
) -> Check<()> {
    // SAFETY: the caller holds the graph.
    let (rank, ranks) = if unsafe { op_of(sum) }.is_some_and(|op| op.name == "tp_all_reduce") {
        let c = crate::tp_net::comm(external_params(sum)[0])
            .ok_or("missing token gather communicator")?;
        (c.rank() as i32, c.n_ranks() as i32)
    } else {
        crate::model::core::pair::sum::participants(sum)
    };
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
    // A correctly padded result can still come from the other rank's input columns.
    let mut todo = vec![local];
    let mut seen = std::collections::HashSet::new();
    let mut found = false;
    while let Some(t) = todo.pop() {
        if !seen.insert(std::ptr::from_ref(t)) {
            continue;
        }
        // SAFETY: the graph keeps every source alive.
        let sources = t
            .src
            .iter()
            .filter(|s| !s.is_null())
            .map(|&s| unsafe { &*s });
        if t.op == ffi::ggml_op_GGML_OP_VIEW
            && let Some(x) = sources.clone().next()
            && x.ne == [t.ne[0], n, 1, 1]
        {
            if t.ne[1..] != local.ne[1..]
                || t.nb[..2] != x.nb[..2]
                || t.view_offs.checked_sub(x.view_offs) != Some(left as usize * x.nb[1])
            {
                return Err("token gather: wrong input columns".into());
            }
            found = true;
            continue;
        }
        // SAFETY: t is a live graph node.
        if unsafe { op_of(t) }.is_none_or(|op| !matches!(op.name, "pair_sum" | "tp_all_reduce")) {
            todo.extend(sources);
        }
    }
    if !found {
        return Err("token gather: missing input slice".into());
    }
    Ok(())
}

// Both down projections are partial. Gate logits and route weights must be whole.
fn joint(
    t: &ffi::ggml_tensor,
    src: &[&ffi::ggml_tensor],
    ext: Option<&str>,
    parts: &HashMap<usize, Partial>,
) -> bool {
    let [e, n, 1, 1] = t.ne else { return false };
    let [width, k, tokens, _] = src[0].ne;
    let reduced = src[0].ne == t.ne;
    let choices = width == e && tokens == n;
    let shared = match ext {
        None if t.op == ffi::ggml_op_GGML_OP_ADD && reduced => 1,
        Some("shexp_gate") if reduced && src.len() == 3 => 1,
        Some("moe_tail") if choices && src.len() == 5 => 3,
        Some("moe_sum_gate") => {
            let p = external_params(t);
            let used = i64::from(p[2]);
            if p[1] != 1 || p[4..].iter().any(|&v| v != 0) {
                return false;
            }
            match (p[0], p[3], src.len()) {
                (0, 0, 3) if (choices && used == k) || (reduced && used == 1) => 1,
                (1, 0 | 1, 4) if choices && used == k && src[1].ne == [1, k, n, 1] => 2,
                _ => return false,
            }
        }
        _ => return false,
    };
    src[shared].ne == t.ne
        && parts.contains_key(&(t.src[shared] as usize))
        && (ext.is_none() || src[shared + 1].ne == [1, n, 1, 1])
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
            let select = t.op == ffi::ggml_op_GGML_OP_GET_ROWS
                && first
                && !routed
                && src.len() == 2
                && src[1].type_ == crate::ggml::types::I32
                && x.ne[2..] == [1, 1]
                && t.ne == [width, src[1].ne[0], 1, 1];
            let full = view
                && (t.op != ffi::ggml_op_GGML_OP_VIEW
                    || (t.ne == x.ne && t.nb == x.nb && t.view_offs == x.view_offs));
            (full
                || select
                || t.op == ffi::ggml_op_GGML_OP_CONT
                || (t.op == ffi::ggml_op_GGML_OP_MUL && t.view_src.is_null())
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

/// Refused graphs run all the same (`--tp-plan trial`).
static TRIAL: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_trial(on: bool) {
    TRIAL.store(on, Ordering::Relaxed);
}

/// Whether the graph `g` adds up the ranks' parts as the plan says; true for one that reads no
/// weight of a plan.
///
/// # Safety
/// `g` is a live graph, allocated and rewritten, none of whose nodes has run.
pub(crate) unsafe fn check(g: *mut ffi::ggml_cgraph, copies: &HashMap<usize, usize>) -> Check<()> {
    // SAFETY: the caller's.
    verdict(unsafe { walk(g, copies) }, TRIAL.load(Ordering::Relaxed))
}

fn verdict(found: Check<()>, trial: bool) -> Check<()> {
    match found {
        Err(e) if trial => {
            tracing::error!("--tp-plan trial: this graph runs though the check refuses it: {e}");
            Ok(())
        }
        r => r,
    }
}

/// # Safety
/// As [`check`].
unsafe fn walk(g: *mut ffi::ggml_cgraph, copies: &HashMap<usize, usize>) -> Check<()> {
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
    let mut fused = HashMap::new();
    let mut fetched = HashMap::new();
    let mut gathers = Vec::new();
    let mut expected = None;
    let mut exchanges = Vec::new();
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
        let mut weight_slots = Vec::new();
        let mut stack = false;
        for &s in t.src.iter().filter(|s| !s.is_null()) {
            // SAFETY: the graph keeps its sources alive.
            let input = unsafe { &*s };
            if !src.is_empty() && fused.contains_key(&(s as usize)) {
                return Err("moe_ffn scratch is not an operand".into());
            }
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
            // A staged stack can itself be a view. Sibling views can hold other weights.
            let source = |key| {
                let key = copies.get(&key).unwrap_or(&key);
                cuts.get(key).or_else(|| fetched.get(key).copied())
            };
            if let Some(weight) = source(s as usize).or_else(|| source(root as usize)) {
                // SAFETY: the root is the live source or its backing tensor.
                stack |= unsafe { (*root).ne[2] > 1 };
                if expected.replace(weight.2).is_some_and(|c| c != weight.2) {
                    return Err("graph mixes weights from different communicators".into());
                }
                weight_slots.push(src.len() - 1);
                weights.push(weight);
            }
            if let Some(&part) = parts.get(&(s as usize)) {
                if input.flags & ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_OUTPUT as i32 != 0 {
                    return Err(format!(
                        "unsummed output of {}",
                        products[part.first()].name
                    ));
                }
                open.push(part);
            }
        }
        if view && let Some(&weight) = weights.first() {
            fetched.insert(at, weight);
        }
        planned |= !weights.is_empty();
        let what = || match ext {
            Some(e) => e.to_string(),
            // SAFETY: a static string of ggml's.
            None => unsafe { std::ffi::CStr::from_ptr(ffi::ggml_op_name(t.op)) }
                .to_string_lossy()
                .into_owned(),
        };
        if planned && ext == Some("moe_ffn") && !weights.is_empty() {
            let (shared, split) =
                crate::model::moe_ffn::sum_layout(t).ok_or("unsupported moe_ffn sum layout")?;
            let id = products.len();
            let shape = [src[0].ne[0], src[0].ne[1], 1, 1];
            if weight_slots != [3, 4, 5]
                || !matches!(
                    &weights[..],
                    [Weight(false, ..), Weight(false, ..), Weight(true, ..)]
                )
                || src.len() != 6 + 2 * usize::from(shared)
            {
                return Err("moe_ffn needs cut up, gate and down stacks".into());
            }
            let result = match (shared, &open[..]) {
                (false, []) => Partial::Product(id),
                (true, [Partial::Product(j)])
                    if parts.contains_key(&(t.src[6] as usize))
                        && src[6].ne == shape
                        && src[7].ne == [1, shape[1], 1, 1]
                        && !products[*j].routed =>
                {
                    Partial::Joint(id, *j)
                }
                _ => return Err("moe_ffn needs a partial shared expert and whole gate".into()),
            };
            products.push(Product {
                name: &weights[2].1,
                summed: false,
                routed: true,
            });
            // The node includes scratch. A split sum leaves its output area unwritten.
            fused.insert(at, (result, split, shape));
            continue;
        }
        if let Some(&(result, split, shape)) = fused.get(&(t.src[0] as usize)) {
            let valid = if split {
                ext == Some("moe_ffn_sum")
                    && src.len()
                        == match result {
                            Partial::Joint(..) => 4,
                            _ => 2,
                        }
                    && src
                        .iter()
                        .skip(1)
                        .zip(src[0].src[1..2].iter().chain(&src[0].src[6..]))
                        .all(|(a, b)| std::ptr::eq(*a, *b))
            } else {
                t.op == ffi::ggml_op_GGML_OP_VIEW
                    && t.view_offs == 0
                    && t.nb[1] == shape[0] as usize * 4
            };
            if !valid || t.ne != shape {
                return Err("invalid use of moe_ffn scratch".into());
            }
            parts.insert(at, result);
            continue;
        }
        // The gated activation of cut rows stays on its rank, whatever kernel makes it.
        if stack
            && let Some(Weight(_, name, _)) = weights.iter().find(|w| w.0)
            && let Some(e) = ext
            && !INDEXED.contains(&e)
        {
            return Err(format!("{e} is not a known expert product with {name}"));
        }
        let network =
            ext == Some("tp_all_reduce") && external_params(t)[1..].iter().all(|&v| v == 0);
        if ext == Some("pair_sum") || network {
            exchanges.push(network.then(|| external_params(t)[0]));
            if src.len() != 1 || src[0].ne != t.ne {
                return Err("rank sum needs one input of the output shape".into());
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
                Partial::Joint(i, j) => {
                    join(i)?;
                    join(j)?;
                }
                Partial::Packed(i, j, split) => {
                    join(i)?;
                    join(j)?;
                    unpack.insert(at, vec![(0, split), (split, bytes(t) - split)]);
                }
                Partial::Slice(Choices { product: i, .. }) => {
                    return Err(format!("incomplete weighted sum of {}", products[i].name));
                }
            }
        } else if let Some(Weight(_, name, _)) = weights.iter().find(|w| w.0).filter(|_| !view) {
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
                ) && weight_slots == [0] =>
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
            if !weights.is_empty() {
                return Err(format!(
                    "{} uses a cut weight on a rank's part of {name}",
                    what()
                ));
            }
            let first = parts.contains_key(&(t.src[0] as usize));
            if let [Partial::Product(i), Partial::Product(j)] = open[..]
                && first
                && routed
                && !products[j].routed
                && joint(t, &src, ext, &parts)
            {
                parts.insert(at, Partial::Joint(i, j));
                continue;
            }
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
        for c in exchanges {
            if (expected != Some(None) && Some(c) != expected)
                || c.is_some_and(|id| crate::tp_net::comm(id).is_none())
            {
                return Err("rank sum uses the wrong communicator".into());
            }
        }
        for (sum, pad, local) in gathers {
            // SAFETY: nodes collected from this graph.
            unsafe { token_gather(sum, pad, local)? };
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
