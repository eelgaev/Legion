//! One rule per kind of op: which dims of its inputs and output are the same thing, which it
//! needs whole, which it sums over, and which of its inputs may be partial sums. A rule speaks
//! of the op alone: no architecture, no weight's name. An op without one keeps everything it
//! touches whole on every device, and is reported ([`Flow::known`]).

mod legion;

use super::dims::{Dim, Dims};
use super::record::{Node, Trace, op_name};
use crate::ggml::ffi::*;
use crate::tp::proof::Linear;

/// A tensor's memory: arrays one after another, almost always one. The recurrent ops return
/// their outputs and the new states in one tensor, whose dims are not the same.
#[derive(Debug, Clone)]
pub struct Piece {
    /// The first element.
    pub at: i64,
    pub ne: [i64; 4],
    pub dims: [Dim; 4],
}

/// What a rule says about a node.
#[derive(Debug, Clone)]
pub struct Flow {
    pub out: Vec<Piece>,
    /// Dims it sums over: cut, the result is a partial sum.
    pub sums: Vec<Dim>,
    /// Dims whose entries it picks by an index that every device has: cut, a device computes
    /// the picks it holds and leaves zeros for the others.
    pub picks: Vec<Dim>,
    /// The input that has the indices, and one that has the entries picked.
    pub ids: usize,
    pub stack: usize,
    /// Parameters (by their place in `op_params`) that are an index into a dim.
    pub params: Vec<(usize, Dim)>,
    pub linear: Linear,
    /// Zero in, zero out, entry by entry.
    pub keeps_zeros: bool,
    /// The last piece is the kernel's scratch: nobody's value.
    pub scratch: bool,
    pub known: bool,
}

/// The heads of an attention with fewer key/value heads: `kv` groups of `per` query heads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Heads {
    pub per: Dim,
    pub kv: Dim,
}

/// The dims of a trace, as the rules leave them.
#[derive(Clone)]
pub struct Derived {
    pub dims: Dims,
    pub flows: Vec<Flow>,
    pub heads: Vec<Heads>,
}

/// Legion's ops that are ggml's matmul by picked matrices.
const MM_ID: &[&str] = &["ink_mm_id", "bf16_experts_mmid", "expert_mv"];

/// Follows every node of `t` through its op's rule.
pub fn derive(t: &Trace) -> Derived {
    let mut d = Derived {
        dims: Dims::default(),
        flows: Vec::new(),
        heads: Vec::new(),
    };
    let mut picked = std::collections::HashMap::new();
    for n in &t.nodes {
        let f = rule(t, n, &mut d, &mut picked);
        if !shows(n) {
            unsaid(&mut d, n, &f);
        }
        d.flows.push(f);
    }
    d
}

/// Whether `n` is another view of what its source holds.
pub fn shows(n: &Node) -> bool {
    matches!(
        op_name(n.op),
        "NONE" | "VIEW" | "RESHAPE" | "PERMUTE" | "TRANSPOSE"
    )
}

/// What the rule of `n` does not speak of stays whole: dims of its inputs that are neither in
/// its output nor summed, picked or indexed.
fn unsaid(d: &mut Derived, n: &Node, f: &Flow) {
    let said: std::collections::HashSet<Dim> = (f.out.iter().flat_map(|p| p.dims))
        .chain(f.sums.iter().chain(&f.picks).copied())
        .chain(f.params.iter().map(|p| p.1))
        .flat_map(|x| d.dims.leaves(x))
        .collect();
    for &s in n.src.iter().flatten() {
        let read = d.flows[s].out.iter().flat_map(|p| p.dims);
        let leaves: Vec<Dim> = read.flat_map(|x| d.dims.leaves(x)).collect();
        for l in leaves.into_iter().filter(|l| !said.contains(l)) {
            d.dims.keep_whole(l);
        }
    }
}

/// Bytes per element times the block size, so that a block type's stride 0 is whole too.
pub fn strides(n: &Node) -> [i64; 4] {
    let block = crate::ggml::block_size(n.ty) as i64;
    std::array::from_fn(|i| n.nb[i] as i64 * if i == 0 { 1 } else { block })
}

/// The strides of an array of shape `ne` without gaps, in elements.
pub fn dense(ne: &[i64; 4]) -> [i64; 4] {
    [1, ne[0], ne[0] * ne[1], ne[0] * ne[1] * ne[2]]
}

/// Which of the pieces `out` of `from`'s memory `n`, a view of it, starts in.
pub fn piece_of(t: &Trace, n: &Node, from: usize, out: &[Piece]) -> usize {
    let p = &t.nodes[from];
    let offset = |x: &Node| x.view.map_or(0, |v| v.1) as i64;
    let at = (offset(n) - offset(p)) / p.nb[0] as i64;
    out.partition_point(|x| x.at <= at).max(1) - 1
}

/// The piece of `from`'s memory that `n`, a view of it, starts in, the strides of that piece
/// and the offset of `n` in it, all in [`strides`]' unit.
pub fn viewed<'a>(
    t: &Trace,
    n: &Node,
    from: usize,
    out: &'a [Piece],
) -> (&'a Piece, [i64; 4], i64) {
    let p = &t.nodes[from];
    let block = crate::ggml::block_size(p.ty) as i64;
    let offset = |x: &Node| x.view.map_or(0, |v| v.1) as i64;
    let off = (offset(n) - offset(p)) * block;
    let unit = p.nb[0] as i64;
    let i = piece_of(t, n, from, out);
    let s = match out.len() {
        1 => strides(p),
        _ => dense(&out[i].ne).map(|s| s * unit),
    };
    (&out[i], s, off - out[i].at * unit)
}

fn rule(
    t: &Trace,
    n: &Node,
    d: &mut Derived,
    picked: &mut std::collections::HashMap<usize, Dim>,
) -> Flow {
    use Linear::*;
    let flows = &d.flows;
    let g = &mut d.dims;
    let src = |i: usize| n.src.get(i).copied().flatten();
    // The dims of input `i` (of a node of one piece).
    let dims = |i: usize| -> [Dim; 4] { flows[src(i).unwrap()].out[0].dims };
    let piece = |dims| {
        vec![Piece {
            at: 0,
            ne: n.ne,
            dims,
        }]
    };
    let flow = |dims: [Dim; 4], linear| Flow {
        out: piece(dims),
        sums: vec![],
        picks: vec![],
        ids: 2,
        stack: 0,
        params: vec![],
        linear,
        keeps_zeros: false,
        scratch: false,
        known: true,
    };
    let has_tail = |i: usize| src(i).is_some_and(|s| flows[s].out.len() > 1);
    // `b` against `a`: the same, one for all of `a`, or repeated along it, as a whole (entry
    // `i` of `a` with `i % n` of `b`) or entry by entry (with `i / per`, giving that `per`).
    let over = |g: &mut Dims, a: Dim, b: Dim, entries: bool| -> Option<Dim> {
        let (na, nb) = (g.size(a), g.size(b));
        if nb == 1 {
            return None;
        }
        let times = g.fresh(na / nb);
        let all = g.prod(if entries {
            vec![times, b]
        } else {
            vec![b, times]
        });
        g.unify(a, all);
        (entries && na > nb).then_some(times)
    };
    let inputs = 0..n.src.iter().flatten().count();
    let fresh = |g: &mut Dims| n.ne.map(|s| g.fresh(s));
    #[allow(non_upper_case_globals)]
    match n.op {
        // A leaf: a weight, a state or an input. A device takes what it needs of it.
        ggml_op_GGML_OP_NONE if n.view.is_none() => flow(fresh(g), No),
        // The same memory, by other strides.
        ggml_op_GGML_OP_NONE
        | ggml_op_GGML_OP_VIEW
        | ggml_op_GGML_OP_RESHAPE
        | ggml_op_GGML_OP_PERMUTE
        | ggml_op_GGML_OP_TRANSPOSE => {
            let from = src(0).or(n.view.map(|v| v.0)).unwrap();
            let (p, mut s, off) = viewed(t, n, from, &flows[from].out);
            let mut base = p.dims;
            // Values read as wider ones (pairs of F16 as one I32) and back: the narrow ones in
            // a wide one stay together.
            let size = |x: &Node| crate::ggml::row_size(x.ty, crate::ggml::block_size(x.ty));
            let (wide, narrow) = (size(n) as i64, size(&t.nodes[from]) as i64);
            let mut ne = n.ne;
            let mut mine = strides(n);
            if n.ty != t.nodes[from].ty && wide > narrow {
                let per = g.fresh(wide / narrow);
                let rest = g.fresh(g.size(base[0]) * narrow / wide);
                let row = g.prod(vec![per, rest]);
                g.unify(base[0], row);
                g.keep_whole(per);
                (base[0], s[0]) = (rest, s[0] * wide / narrow);
            } else if n.ty != t.nodes[from].ty && wide < narrow {
                (ne[0], mine[0]) = (ne[0] * wide / narrow, narrow);
            }
            let mut dims = g.view(&base, &s, &ne, &mine, off);
            if ne[0] < n.ne[0] {
                let per = g.fresh(n.ne[0] / ne[0]);
                g.keep_whole(per);
                dims[0] = g.prod(vec![per, dims[0]]);
            }
            Flow {
                keeps_zeros: true,
                ..flow(dims, if n.ty == t.nodes[from].ty { Joint } else { No })
            }
        }
        _ if inputs.clone().any(has_tail) => unknown(g, n, flows),
        // The same elements in the same order, maybe in another shape. A copy into a state
        // stores values.
        ggml_op_GGML_OP_CONT | ggml_op_GGML_OP_DUP | ggml_op_GGML_OP_CPY => {
            let a = &t.nodes[src(0).unwrap()].ne;
            let mut dims = g.view(&dims(0), &dense(a), &n.ne, &dense(&n.ne), 0);
            let stored = src(1).map(|s| flows[s].out[0].dims);
            if let Some(to) = stored {
                (0..4).for_each(|i| g.unify(dims[i], to[i]));
                dims = to;
            }
            // Another type rounds.
            let same = t.nodes[src(0).unwrap()].ty == n.ty;
            Flow {
                keeps_zeros: stored.is_none(),
                ..flow(dims, if stored.is_none() && same { Joint } else { No })
            }
        }
        // Entry by entry, the second input repeated along the first.
        ggml_op_GGML_OP_ADD | ggml_op_GGML_OP_SUB | ggml_op_GGML_OP_MUL | ggml_op_GGML_OP_DIV => {
            let (a, b) = (dims(0), dims(1));
            for i in 0..4 {
                over(g, a[i], b[i], false);
            }
            let linear = match n.op {
                ggml_op_GGML_OP_MUL => Each,
                ggml_op_GGML_OP_DIV => First,
                _ => Joint,
            };
            Flow {
                keeps_zeros: true,
                ..flow(a, linear)
            }
        }
        // The gated units with the gate in a tensor of its own.
        ggml_op_GGML_OP_GLU if src(1).is_some() => {
            let (a, b) = (dims(0), dims(1));
            (0..4).for_each(|i| g.unify(a[i], b[i]));
            Flow {
                keeps_zeros: true,
                ..flow(a, No)
            }
        }
        ggml_op_GGML_OP_SCALE => flow(dims(0), if n.params[1] == 0 { Joint } else { No }),
        ggml_op_GGML_OP_SQR | ggml_op_GGML_OP_SQRT => Flow {
            keeps_zeros: true,
            ..flow(dims(0), No)
        },
        ggml_op_GGML_OP_CLAMP => {
            let (lo, hi) = (n.params[0] as u32, n.params[1] as u32);
            Flow {
                keeps_zeros: f32::from_bits(lo) <= 0.0 && f32::from_bits(hi) >= 0.0,
                ..flow(dims(0), No)
            }
        }
        ggml_op_GGML_OP_UNARY => Flow {
            keeps_zeros: matches!(
                n.params[0] as ggml_unary_op,
                ggml_unary_op_GGML_UNARY_OP_ABS
                    | ggml_unary_op_GGML_UNARY_OP_SGN
                    | ggml_unary_op_GGML_UNARY_OP_NEG
                    | ggml_unary_op_GGML_UNARY_OP_TANH
                    | ggml_unary_op_GGML_UNARY_OP_RELU
                    | ggml_unary_op_GGML_UNARY_OP_GELU
                    | ggml_unary_op_GGML_UNARY_OP_SILU
            ),
            ..flow(dims(0), No)
        },
        ggml_op_GGML_OP_FILL => flow(fresh(g), No),
        // Each row by its own length, sum or order: a device has whole rows.
        ggml_op_GGML_OP_RMS_NORM
        | ggml_op_GGML_OP_NORM
        | ggml_op_GGML_OP_L2_NORM
        | ggml_op_GGML_OP_CUMSUM => {
            let a = dims(0);
            g.keep_whole(a[0]);
            flow(
                a,
                if n.op == ggml_op_GGML_OP_CUMSUM {
                    Joint
                } else {
                    No
                },
            )
        }
        ggml_op_GGML_OP_SOFT_MAX => {
            let a = dims(0);
            g.keep_whole(a[0]);
            if src(1).is_some() {
                let mask = dims(1);
                for i in 0..4 {
                    over(g, a[i], mask[i], false);
                }
            }
            flow(a, No)
        }
        ggml_op_GGML_OP_ARGMAX | ggml_op_GGML_OP_ARGSORT | ggml_op_GGML_OP_TOP_K => {
            let a = dims(0);
            g.keep_whole(a[0]);
            let i = g.fresh(n.ne[0]);
            g.keep_whole(i);
            match n.op {
                // One index a row, the rows along dim 0.
                ggml_op_GGML_OP_ARGMAX => {
                    let one = g.fresh(1);
                    flow([a[1], a[2], a[3], one], No)
                }
                _ => flow([i, a[1], a[2], a[3]], No),
            }
        }
        // Pairs along a head's width turn together, by the token's position.
        ggml_op_GGML_OP_ROPE => {
            let a = dims(0);
            g.keep_whole(a[0]);
            g.keep_whole(a[2]);
            flow(a, First)
        }
        ggml_op_GGML_OP_SUM_ROWS => {
            let a = dims(0);
            let one = g.fresh(1);
            Flow {
                sums: vec![a[0]],
                ..flow([one, a[1], a[2], a[3]], Joint)
            }
        }
        // `out[m, n] = sum_k w[k, m] x[k, n]`, the outer dims of `w` repeated along `x`'s: an
        // attention's scores and reads, its key/value heads repeated for the query heads.
        ggml_op_GGML_OP_MUL_MAT => {
            let (w, x) = (dims(0), dims(1));
            g.unify(w[0], x[0]);
            for i in 2..4 {
                let per = over(g, x[i], w[i], true);
                d.heads.extend(per.map(|per| Heads { per, kv: w[i] }));
            }
            Flow {
                sums: vec![w[0]],
                ..flow([w[1], x[1], x[2], x[3]], Each)
            }
        }
        // The same with one of the matrices `w[.., .., e]` picked per column. Weights picked
        // by the same ids go to the same devices.
        _ if n.op == ggml_op_GGML_OP_MUL_MAT_ID || MM_ID.contains(&n.ext.unwrap_or_default()) => {
            let (w, x) = (dims(0), dims(1));
            g.unify(w[0], x[0]);
            let ids = source_of(t, src(2).unwrap());
            let e = *picked.entry(ids).or_insert(w[2]);
            g.unify(e, w[2]);
            let pick = dims(2);
            over(g, pick[0], x[1], false);
            g.unify(pick[1], x[2]);
            Flow {
                sums: vec![w[0]],
                picks: vec![w[2]],
                ..flow([w[1], pick[0], x[2], x[3]], Each)
            }
        }
        // Rows picked by index: a device has them all.
        ggml_op_GGML_OP_GET_ROWS => {
            let (a, ids) = (dims(0), dims(1));
            g.keep_whole(a[1]);
            g.unify(a[2], ids[1]);
            g.unify(a[3], ids[2]);
            flow([a[0], ids[0], ids[1], ids[2]], First)
        }
        // Stores values into rows of a state.
        ggml_op_GGML_OP_SET_ROWS => {
            let (rows, to) = (dims(0), flows[n.view.unwrap().0].out[0].dims);
            let into = src(2).map_or(to, |i| flows[i].out[0].dims);
            g.keep_whole(into[1]);
            for i in [0, 2, 3] {
                g.unify(rows[i], into[i]);
            }
            flow(into, No)
        }
        ggml_op_GGML_OP_CONCAT => {
            let (a, b) = (dims(0), dims(1));
            let at = n.params[0] as usize;
            let out = std::array::from_fn(|i| {
                if i == at {
                    return g.sum(vec![a[i], b[i]]);
                }
                g.unify(a[i], b[i]);
                a[i]
            });
            Flow {
                keeps_zeros: true,
                ..flow(out, Joint)
            }
        }
        // `out` is `times x a`, but for a dim repeated from 1: any part of it is the same.
        ggml_op_GGML_OP_REPEAT => {
            let a = dims(0);
            let out = std::array::from_fn(|i| {
                let times = g.fresh(n.ne[i] / g.size(a[i]));
                g.prod(vec![a[i], times])
            });
            flow(out, Joint)
        }
        // Zeros around: a padded dim is whole.
        ggml_op_GGML_OP_PAD => {
            let a = dims(0);
            let out = std::array::from_fn(|i| {
                if g.size(a[i]) == n.ne[i] {
                    return a[i];
                }
                g.keep_whole(a[i]);
                let all = g.fresh(n.ne[i]);
                g.keep_whole(all);
                all
            });
            flow(out, Joint)
        }
        // q `[d, tokens, heads]` over k and v `[d, cells, kv heads]`; out `[d, heads, tokens]`.
        ggml_op_GGML_OP_FLASH_ATTN_EXT => {
            let (q, k, v) = (dims(0), dims(1), dims(2));
            for x in [q[0], q[1], k[0], k[1], v[0], v[1]] {
                g.keep_whole(x);
            }
            g.unify(k[2], v[2]);
            let per = over(g, q[2], k[2], true);
            d.heads.extend(per.map(|per| Heads { per, kv: k[2] }));
            flow([v[0], q[2], q[1], q[3]], No)
        }
        // `out[c, t] = sum_i x[t + i, c] w[i, c]`: channel by channel, over the tokens.
        ggml_op_GGML_OP_SSM_CONV => {
            let (x, w) = (dims(0), dims(1));
            g.keep_whole(x[0]);
            g.keep_whole(w[0]);
            g.unify(w[1], x[1]);
            let tokens = g.fresh(n.ne[1]);
            g.keep_whole(tokens);
            flow([x[1], tokens, x[2], x[3]], First)
        }
        // Mamba-2: states `[state, width, heads, ..]` by head, B and C by groups of heads.
        ggml_op_GGML_OP_SSM_SCAN if t.nodes[src(3).unwrap()].ne[0] == 1 => {
            let (s, x, dt, a) = (dims(0), dims(1), dims(2), dims(3));
            let (b, c) = (dims(4), dims(5));
            for w in [s[0], s[3], b[0], c[0], x[2], x[3]] {
                g.keep_whole(w);
            }
            g.unify(s[1], x[0]);
            g.unify(s[2], x[1]);
            g.unify(dt[0], x[1]);
            g.unify(a[1], x[1]);
            g.unify(b[1], c[1]);
            over(g, x[1], b[1], true);
            let ne = |i: usize| t.nodes[src(i).unwrap()].ne;
            let (nx, ns) = (ne(1), ne(0));
            let out = [nx[0] * nx[1], nx[2], nx[3], 1];
            let one = g.fresh(1);
            let inner = g.prod(vec![x[0], x[1]]);
            tail(
                g,
                n,
                flow([one; 4], No),
                (out, [inner, x[2], x[3], one]),
                ns,
                s,
            )
        }
        // Heads side by side; value head `h` reads query and key head `h % key heads`.
        ggml_op_GGML_OP_GATED_DELTA_NET => {
            let (q, k, v) = (dims(0), dims(1), dims(2));
            let (gate, beta, s) = (dims(3), dims(4), dims(5));
            for w in [
                q[0], k[0], v[0], q[2], k[2], v[2], v[3], s[0], s[1], s[3], gate[0],
            ] {
                g.keep_whole(w);
            }
            g.unify(q[1], k[1]);
            over(g, v[1], k[1], false);
            for x in [gate[1], beta[1], s[2]] {
                g.unify(x, v[1]);
            }
            let (nv, ns) = (t.nodes[src(2).unwrap()].ne, t.nodes[src(5).unwrap()].ne);
            let out = [nv[0] * nv[1], nv[2], nv[3], 1];
            let one = g.fresh(1);
            let inner = g.prod(vec![v[0], v[1]]);
            tail(
                g,
                n,
                flow([one; 4], No),
                (out, [inner, v[2], v[3], one]),
                ns,
                s,
            )
        }
        // Scores of the keys for the few indexer heads, read at once by a top-k: a sum of its
        // own for little work. Whole.
        ggml_op_GGML_OP_LIGHTNING_INDEXER => Flow {
            known: true,
            ..unknown(g, n, flows)
        },
        // Mixes the residual streams `x[.., stream, token]` by `w[stream, token]`, or entry by
        // entry.
        ggml_op_GGML_OP_DSV4_HC_PRE => {
            let (x, w) = (dims(0), dims(1));
            if n.params[1] == 1 {
                (0..3).for_each(|i| g.unify(x[i], w[i]));
            } else {
                g.unify(x[1], w[0]);
                g.unify(x[2], w[1]);
            }
            let one = g.fresh(1);
            Flow {
                sums: vec![x[1]],
                ..flow([x[0], x[2], one, one], Each)
            }
        }
        // Adds `x[.., token] w[stream, token]` to the streams, mixed by a matrix if given.
        ggml_op_GGML_OP_DSV4_HC_POST => {
            let (x, res, w) = (dims(0), dims(1), dims(2));
            g.unify(x[0], res[0]);
            g.unify(x[1], res[2]);
            g.unify(w[0], res[1]);
            g.unify(w[1], res[2]);
            if src(3).is_some() {
                let mix = dims(3);
                for s in [res[1], mix[0], mix[1]] {
                    g.keep_whole(s);
                }
                g.unify(mix[2], res[2]);
            }
            flow(res, No)
        }
        _ => {
            let name = n.ext.unwrap_or_default();
            let all: Vec<[Dim; 4]> = inputs.map(dims).collect();
            legion::rule(name, n, &all, g, &mut d.heads, flow).unwrap_or_else(|| Flow {
                known: legion::known(name),
                ..unknown(g, n, flows)
            })
        }
    }
}

/// Everything `n` touches whole.
fn unknown(g: &mut Dims, n: &Node, flows: &[Flow]) -> Flow {
    for &s in n.src.iter().flatten() {
        for p in &flows[s].out {
            p.dims.iter().for_each(|&d| g.keep_whole(d));
        }
    }
    let dims = n.ne.map(|s| g.fresh(s));
    dims.iter().for_each(|&d| g.keep_whole(d));
    Flow {
        out: vec![Piece {
            at: 0,
            ne: n.ne,
            dims,
        }],
        sums: vec![],
        picks: vec![],
        ids: 2,
        stack: 0,
        params: vec![],
        linear: Linear::No,
        keeps_zeros: false,
        scratch: false,
        known: false,
    }
}

/// `f` with the output `out` and after it states of dims `s`, one copy per snapshot.
fn tail(
    g: &mut Dims,
    n: &Node,
    f: Flow,
    (ne, dims): ([i64; 4], [Dim; 4]),
    mut ns: [i64; 4],
    mut s: [Dim; 4],
) -> Flow {
    let at = ne.iter().product();
    let all: i64 = n.ne.iter().product();
    // Copies and sequences are one dim, whole either way.
    ns[3] = (all - at) / (ns[0] * ns[1] * ns[2]);
    s[3] = g.fresh(ns[3]);
    g.keep_whole(s[3]);
    Flow {
        out: vec![
            Piece { at: 0, ne, dims },
            Piece {
                at,
                ne: ns,
                dims: s,
            },
        ],
        ..f
    }
}

/// The node whose elements `i` shows, through views, reshapes and copies.
fn source_of(t: &Trace, mut i: usize) -> usize {
    while matches!(
        op_name(t.nodes[i].op),
        "VIEW" | "RESHAPE" | "PERMUTE" | "TRANSPOSE" | "CONT"
    ) {
        i = t.nodes[i].src[0].unwrap();
    }
    i
}
