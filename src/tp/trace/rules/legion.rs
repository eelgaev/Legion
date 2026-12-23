//! The rules of Legion's own ops ([`crate::ggml::ExternalOp`]) that plain graphs are made of,
//! by what they compute. A rule belongs next to its kernel; they are together here while only a
//! test reads them.

use super::{Flow, Heads, Piece, tail};
use crate::tp::proof::Linear;
use crate::tp::trace::dims::{Dim, Dims};
use crate::tp::trace::record::Node;

/// Where an external op's own parameters start in `op_params`.
const PARAMS: usize = 6;

/// Ops that need all of what they read, and why cutting them is not worth a rule: they norm or
/// weigh whole residual rows, pick the best of a row, or look up what every device has.
const WHOLE: &[&str] = &[
    // Mixers of residual streams, depth attention, loop controllers, MTP inputs.
    "glm_hc_pre",
    "glm_hc_post",
    "glm_hc_head",
    "ds4_collapse",
    "ds4_engram",
    "ink_mix",
    "ink_ctrl_in",
    "ink_ctrl_out",
    "ink_ctrl_gate",
    "glm_nextn_in",
    "qwen4_hc_mix",
    "nc_hc",
    "hc_norm",
    // Sparse attention's indexers.
    "glm_pool_keys",
    "ds4_pool",
    "ds4_index_scores",
    "ds4_cand_mask",
    "ds4_topk",
    "qsa_pool_mask",
    "qsa_select",
    "qsa_select_into",
    "qsa_select_all",
    "qsa_select_vis",
    "qsa_scores",
    "qsa_topk",
    // Routers and picks of a token.
    "glm_router_ids",
    "glm_router_w",
    "ds4_router_ids",
    "ds4_router_w",
    "router_topk",
    "router_weights",
    "nc_router_ids",
    "nc_router_w",
    "glm_argmax",
    "glm_pmax",
    "ink_softcap",
    "glm_embed",
];

pub(super) fn known(name: &str) -> bool {
    WHOLE.contains(&name)
}

/// The rule of the op `name`: `src` the dims of its inputs, `flow` a [`Flow`] of its output from
/// the output's dims. `None`: none.
pub(super) fn rule(
    name: &str,
    n: &Node,
    src: &[[Dim; 4]],
    g: &mut Dims,
    heads: &mut Vec<Heads>,
    flow: impl Fn([Dim; 4], Linear) -> Flow,
) -> Option<Flow> {
    use Linear::*;
    let one = g.fresh(1);
    let zeros = |f: Flow| Flow {
        keeps_zeros: true,
        ..f
    };
    let p = |i: usize| n.params[PARAMS + i];
    Some(match (name, src) {
        // Entry by entry.
        ("glm_add", &[a, b]) => {
            (0..4).for_each(|i| g.unify(a[i], b[i]));
            flow(a, Joint)
        }
        ("glm_glu" | "kimi_situ", &[a, b]) => {
            (0..4).for_each(|i| g.unify(a[i], b[i]));
            zeros(flow(a, No))
        }
        ("ink_sigmul", &[a, b]) => {
            (0..4).for_each(|i| g.unify(a[i], b[i]));
            zeros(flow(a, First))
        }
        ("relu_clamp_sqr" | "glm_bf16" | "glm_f16" | "glm_wf16", &[a]) => zeros(flow(a, No)),
        ("glm_sigmoid", &[a]) => flow(a, No),
        // The two halves of a row: gate, up.
        ("ink_situ", &[y]) => {
            let half = g.size(y[0]) / 2;
            let (gate, up) = (g.slice(y[0], 0, half), g.slice(y[0], half, half));
            g.unify(gate, up);
            zeros(flow([gate, y[1], y[2], y[3]], No))
        }
        // A decay per head of `z[width x heads, token]`.
        ("glm_kda_gate", &[z, bias, a]) => {
            g.unify(z[0], bias[0]);
            let width = g.fresh(g.size(z[0]) / g.size(a[0]));
            let all = g.prod(vec![width, a[0]]);
            g.unify(z[0], all);
            flow(z, No)
        }
        // Rows by their length, times a weight along the row, maybe gated entry by entry.
        ("glm_rms_norm" | "ink_rms" | "glm_layer_norm", &[x, ref w @ ..]) => {
            g.keep_whole(x[0]);
            w.iter().for_each(|w| g.keep_whole(w[0]));
            flow(x, No)
        }
        ("glm_gated_rms", &[x, w, ref gate @ ..]) => {
            g.keep_whole(x[0]);
            g.keep_whole(w[0]);
            if let Some(gate) = gate.first() {
                (0..4).for_each(|i| g.unify(x[i], gate[i]));
            }
            flow(x, No)
        }
        ("ink_clip", &[x, ref rest @ ..]) => {
            g.keep_whole(x[0]);
            if p(1) != 0 {
                g.unify(x[1], rest[0][1]);
            }
            flow(x, No)
        }
        ("ds4_rope", &[x, _]) => {
            g.keep_whole(x[0]);
            flow(x, First)
        }
        // `w[k, m] x[k, ..]`, or a matrix `w[k, m, h]` for each row `h` of a token; a weight
        // scale per `m` and a rounded copy of `x` if given.
        ("glm_linear", &[w, x, ref rest @ ..]) => {
            g.unify(w[0], x[0]);
            let mut rest = rest.iter();
            if p(1) != 0
                && let Some(s) = rest.next()
                && g.size(s[0]) > 1
            {
                g.unify(s[0], w[1]);
            }
            if let Some(copy) = rest.next() {
                (0..4).for_each(|i| g.unify(copy[i], x[i]));
            }
            let out = if g.size(w[2]) == 1 {
                [w[1], g.prod(vec![x[1], x[2], x[3]]), one, one]
            } else {
                g.unify(w[2], x[1]);
                [w[1], x[1], x[2], one]
            };
            Flow {
                sums: vec![w[0]],
                ..flow(out, if src.len() == 2 { Each } else { No })
            }
        }
        // Gate and up of a small step with their GLU.
        ("glm_glu_mv", &[gate, up, x]) => {
            g.unify(gate[0], x[0]);
            g.unify(up[0], x[0]);
            g.keep_whole(x[0]);
            g.unify(gate[1], up[1]);
            flow([up[1], x[1], one, one], No)
        }
        // The routed experts whole: gate, up and down of the picked ones, weighted and summed;
        // the kernel's scratch after the output.
        ("moe_ffn", &[x, ids, w, up, gate, down]) => {
            for (a, b) in [(gate, up), (gate, down)] {
                g.unify(a[2], b[2]);
            }
            g.unify(up[0], x[0]);
            g.unify(gate[0], x[0]);
            g.keep_whole(x[0]);
            g.unify(up[1], down[0]);
            g.unify(gate[1], down[0]);
            g.unify(ids[0], w[0]);
            let ne = [g.size(down[1]), g.size(x[1]), 1, 1];
            let at = ne[0] * ne[1];
            let rest = n.ne.iter().product::<i64>() - at;
            let scratch = g.fresh(rest);
            g.keep_whole(scratch);
            let mut f = flow([one; 4], First);
            f.out = vec![
                Piece {
                    at: 0,
                    ne,
                    dims: [down[1], x[1], one, one],
                },
                Piece {
                    at,
                    ne: [rest, 1, 1, 1],
                    dims: [scratch, one, one, one],
                },
            ];
            Flow {
                sums: vec![down[0]],
                picks: vec![up[2]],
                ids: 1,
                stack: 3,
                scratch: true,
                linear: No,
                ..f
            }
        }
        // `sum_j y[.., j, t] w[j, t]`.
        ("glm_weighted_sum", &[y, w]) => {
            g.unify(y[1], w[0]);
            g.unify(y[2], w[1]);
            Flow {
                sums: vec![y[1]],
                ..flow([y[0], y[2], one, one], Each)
            }
        }
        // Columns side by side, and picked ones.
        ("glm_join_cols", parts) => {
            let mut cols = Vec::new();
            for x in parts {
                g.unify(parts[0][0], x[0]);
                x[1..].iter().for_each(|&c| g.keep_whole(c));
            }
            cols.push(g.fresh(n.ne[1]));
            g.keep_whole(cols[0]);
            flow([parts[0][0], cols[0], one, one], Joint)
        }
        ("glm_get_cols", &[x, rows]) => {
            g.keep_whole(x[1]);
            flow([x[0], rows[0], one, one], First)
        }
        ("glm_dsa_rows_cat", &[a, b]) => {
            g.unify(a[1], b[1]);
            g.unify(a[2], b[2]);
            let row = g.sum(vec![a[0], b[0]]);
            flow([row, a[1], a[2], one], Joint)
        }
        // Rows stored into a cache from a column on; the output only orders its readers.
        ("glm_cache_rows" | "ds4_cache_write", &[cache, x, ..]) => {
            let (at, len) = (p(0) as i64, g.size(x[0]));
            let to = g.slice(cache[0], at, len);
            g.unify(to, x[0]);
            g.keep_whole(cache[1]);
            Flow {
                params: vec![(PARAMS, cache[0])],
                ..flow([one; 4], No)
            }
        }
        // A causal conv channel by channel `x[c, token]`, its history in the channels of a
        // state from an offset on, maybe with taps of its own per head of channels.
        ("glm_kda_conv" | "ink_conv", &[x, w, state, ref rest @ ..]) if n.ne[2] == 1 => {
            let ink = name == "ink_conv";
            let (at, len) = (p(usize::from(ink)) as i64, g.size(x[0]));
            let mine = g.slice(state[1], at, len);
            g.unify(mine, x[0]);
            g.unify(w[if ink { 1 } else { 2 }], x[0]);
            for d in [w[0], state[0], state[2], x[1], x[2]] {
                g.keep_whole(d);
            }
            let mut rest = rest.iter();
            if ink && p(2) != 0 {
                let taps = rest.next().unwrap()[0];
                let per = g.fresh(g.size(w[0]));
                g.keep_whole(per);
                let heads = g.fresh(g.size(taps) / g.size(per));
                let width = g.fresh(len / g.size(heads));
                let (t, c) = (g.prod(vec![per, heads]), g.prod(vec![width, heads]));
                g.unify(taps, t);
                g.unify(x[0], c);
            }
            if let Some(more) = rest.next() {
                g.unify(more[0], x[0]);
            }
            let tokens = g.fresh(n.ne[1]);
            g.keep_whole(tokens);
            Flow {
                params: vec![(PARAMS + usize::from(ink), state[1])],
                ..flow([x[0], tokens, one, one], No)
            }
        }
        // The three convs of a commit at once, the channels of each after the last one's in the
        // state.
        ("glm_kda_conv", &[xq, wq, state, xk, wk, xv, wv]) => {
            let c = g.size(xq[0]);
            for (j, (x, w)) in (0..).zip([(xq, wq), (xk, wk), (xv, wv)]) {
                let mine = g.slice(state[1], j * c, c);
                g.unify(x[0], xq[0]);
                g.unify(mine, xq[0]);
                g.unify(w[2], xq[0]);
                for d in [w[0], x[1], x[2]] {
                    g.keep_whole(d);
                }
            }
            g.keep_whole(state[0]);
            g.keep_whole(state[2]);
            let (tokens, three) = (g.fresh(n.ne[1]), g.fresh(3));
            g.keep_whole(tokens);
            g.keep_whole(three);
            flow([xq[0], tokens, three, one], No)
        }
        // Gate and up of the picked experts with their GLU; the kernel's scratch in between.
        ("expert_mv_glu", &[gate, x, ids, _, up]) => {
            (0..3).for_each(|i| g.unify(gate[i], up[i]));
            g.unify(gate[0], x[0]);
            g.keep_whole(x[0]);
            g.unify(ids[1], x[2]);
            Flow {
                picks: vec![gate[2]],
                ..flow([gate[1], ids[0], ids[1], one], No)
            }
        }
        // DeltaProduct's decay per head; its norm and gate `[width x heads, token]`.
        ("nc_decay", &[alpha, bias, a]) => {
            g.unify(alpha[0], bias[0]);
            g.unify(alpha[0], a[0]);
            flow(alpha, No)
        }
        ("nc_out", &[o, gate, w]) => {
            g.keep_whole(o[0]);
            let row = g.prod(vec![o[0], o[1]]);
            g.unify(gate[0], row);
            let times = g.fresh(g.size(row) / g.size(w[0]));
            let all = g.prod(vec![w[0], times]);
            g.unify(row, all);
            g.unify(gate[1], o[2]);
            flow([row, o[2], one, one], No)
        }
        // Its queries, keys, values (as wide as the keys) and decays by head, from a joined
        // row, one after another.
        ("nc_prep", &[x, decay]) => {
            let [heads, d, dv, r] = std::array::from_fn(|i| p(i) as i64);
            let q = g.slice(x[0], 0, d * heads);
            let k = g.slice(x[0], d * heads, d * heads * r);
            let v = g.slice(x[0], d * heads * (1 + r), dv * heads * r);
            let (wide, narrow, step) = (g.fresh(d), g.fresh(dv), g.fresh(r));
            for w in [wide, narrow, step, x[1]] {
                g.keep_whole(w);
            }
            let rows = [vec![wide, decay[0]], vec![wide, decay[0], step]];
            let rows = rows.into_iter().chain([vec![narrow, decay[0], step]]);
            for (part, of) in [q, k, v].into_iter().zip(rows) {
                let of = g.prod(of);
                g.unify(part, of);
            }
            let tokens = n.ne.iter().product::<i64>() / (heads * r * (3 * d + 1));
            let part = d * heads * r * tokens;
            let head = Piece {
                at: 0,
                ne: [d, heads, r, tokens],
                dims: [wide, decay[0], step, x[1]],
            };
            let last = Piece {
                at: 3 * part,
                ne: [heads, r, tokens, 1],
                dims: [decay[0], step, x[1], one],
            };
            let at = |i: i64| Piece {
                at: i * part,
                ..head.clone()
            };
            Flow {
                out: vec![at(0), at(1), at(2), last],
                params: vec![(PARAMS, decay[0])],
                ..flow([one; 4], No)
            }
        }
        // Two clips in one node, one after the other.
        ("ink_clip2", &[q, sq, r, sr, ..]) => {
            let (mut out, mut at) = (Vec::new(), 0);
            for (x, s) in [(q, sq), (r, sr)] {
                g.keep_whole(x[0]);
                g.unify(x[1], s[1]);
                let ne = x.map(|d| g.size(d));
                out.push(Piece { at, ne, dims: x });
                at += ne.iter().product::<i64>();
            }
            Flow {
                out,
                ..flow([one; 4], No)
            }
        }
        // Convs of keys and values by head, normed and stored: `[width x heads, token]` each.
        ("ink_kv", &[k, v, kw, vw, state, ref rest @ ..]) => {
            let (len, width) = (g.size(k[0]), g.fresh(p(5) as i64));
            g.keep_whole(width);
            let heads = g.fresh(len / g.size(width));
            let row = g.prod(vec![width, heads]);
            for (j, (x, w)) in (0..).zip([(k, kw), (v, vw)]) {
                let mine = g.slice(state[1], p(0) as i64 + j * len, len);
                for d in [x[0], w[1], mine] {
                    g.unify(d, row);
                }
                if p(1) != 0 {
                    // Taps of its own for each run of channels.
                    let taps = rest[j as usize][0];
                    let per = g.fresh(g.size(w[0]));
                    g.keep_whole(per);
                    let runs = g.fresh(g.size(taps) / g.size(per));
                    let run = g.fresh(len / g.size(runs));
                    let (t, c) = (g.prod(vec![per, runs]), g.prod(vec![run, runs]));
                    g.unify(taps, t);
                    g.unify(row, c);
                } else {
                    let to = g.slice(rest[j as usize][0], 0, len);
                    g.unify(to, row);
                }
            }
            let two = g.fresh(2);
            g.keep_whole(two);
            g.keep_whole(k[1]);
            Flow {
                params: vec![(PARAMS, state[1])],
                ..flow([row, k[1], two, one], No)
            }
        }
        // The same of `x[c, token, sequence]` with the new history after the output.
        ("conv_silu", &[x, state, w]) => {
            g.unify(w[1], x[0]);
            g.unify(state[1], x[0]);
            for d in [w[0], state[0], state[2], x[1], x[2]] {
                g.keep_whole(d);
            }
            let ne = [x[0], x[1], x[2], one].map(|d| g.size(d));
            let out = (ne, [x[0], x[1], x[2], one]);
            // The tokens kept: what is left of the node.
            let len = n.ne.iter().product::<i64>() - ne.iter().product::<i64>();
            let keep = g.fresh(len / (ne[0] * ne[2]));
            g.keep_whole(keep);
            let kept = [g.size(keep), ne[0], ne[2], 1];
            tail(g, n, flow([one; 4], No), out, kept, [keep, x[0], x[2], one])
        }
        // The gated delta rule by head: `[width, head, token]`, a state `[width, width, head]`.
        ("glm_kda_scan", &[q, k, v, gate, beta, state, ref store @ ..]) => {
            for x in [q, k, v, gate] {
                g.keep_whole(x[0]);
                g.unify(x[1], q[1]);
            }
            for d in [state[0], state[1], state[3], q[2], beta[1]] {
                g.keep_whole(d);
            }
            g.unify(beta[0], q[1]);
            g.unify(state[2], q[1]);
            // What a verify step leaves for its commit.
            if let [decay, betas] = store {
                let row = g.prod(vec![q[0], q[1]]);
                g.unify(decay[0], row);
                g.unify(betas[0], q[1]);
            }
            flow(q, No)
        }
        // Attention of queries `[width, head, token]` over latents every head reads.
        ("glm_mla_attn" | "kimi_attn", &[q, cache, ..]) => {
            g.keep_whole(q[0]);
            g.keep_whole(cache[0]);
            let width = g.fresh(n.ne[0]);
            g.keep_whole(width);
            flow([width, q[1], q[2], one], No)
        }
        ("ds4_attn", &[q, cache, _, _, sinks, more, ..]) => {
            g.keep_whole(q[0]);
            g.keep_whole(cache[0]);
            g.keep_whole(more[0]);
            g.unify(sinks[0], q[1]);
            flow(q, No)
        }
        // The same over keys and values by head, a run of query heads to each.
        ("ink_attn", &[q, k, v, _, _, r, rel, sinks, ..]) => {
            g.keep_whole(q[0]);
            g.keep_whole(rel[0]);
            g.keep_whole(r[0]);
            g.unify(r[1], q[1]);
            g.unify(sinks[0], q[1]);
            let width = g.fresh(g.size(q[0]));
            g.keep_whole(width);
            let kv = g.fresh(g.size(k[0]) / g.size(width));
            let per = g.fresh(g.size(q[1]) / g.size(kv));
            let (row, all) = (g.prod(vec![width, kv]), g.prod(vec![per, kv]));
            g.unify(k[0], row);
            g.unify(v[0], row);
            g.unify(q[1], all);
            heads.push(Heads { per, kv });
            flow(q, No)
        }
        _ => return None,
    })
}
