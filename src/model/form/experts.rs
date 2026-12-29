//! Mixtures of experts: a router's largest shares, for each of them a gated feed-forward with
//! matrices of its own, their weighted sum, and beside it, if the form has one, a gated
//! feed-forward every token goes through, times a gate of its own. A form has them as two dozen
//! parts; here they are found by those parts' shape alone and computed by [`Model::moe_rows`],
//! as the experts of every other architecture are.

use std::ops::Range;

use super::fuse::{Find, Fused, Split};
use super::parts::{Act, Fit, Form, Num, Op, Two, Val};
use super::streams::Made;
use super::whole;
use crate::ggml::Tensor;
use crate::model::core::{Model, ModelError, Pass};

/// Of the row `x`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Experts {
    pub x: Val,
}

/// A mixture as its parts have it.
struct Found {
    /// The part that makes its row, and the row it is of.
    last: Val,
    x: Val,
    /// Experts, and how many of them a token goes through.
    all: usize,
    used: usize,
    router: usize,
    gate: Stack,
    up: Stack,
    down: usize,
    /// The weights of the feed-forward beside it: gate, up, down, and its own gate.
    beside: Option<[usize; 4]>,
    inner: Vec<Val>,
}

/// A weight that is a stack of matrices, or some rows of all of them, and the part that makes
/// what is read of them.
struct Stack {
    at: Val,
    w: usize,
    rows: Option<Range<usize>>,
}

/// The two factors of a gated feed-forward's middle: `silu(gate) · up`.
struct Middle {
    gate: Val,
    up: Val,
    inner: Vec<Val>,
}

/// The shares of a router's largest values, one after another.
struct Shares {
    logits: Val,
    ids: Val,
    inner: Vec<Val>,
}

impl Find<'_> {
    /// Of `n` picked values: the softmax of all values, the picked ones of it, over their sum;
    /// or the softmax of the picked values alone. Both are `e^l / Σ e^l` over the picked ones:
    /// the sum over all values, which the first order divides by, cancels, and `e^l` grows with
    /// `l`, so both pick the same. With anything in between (a factor, an addition), or without
    /// the last division, that is not so, and the parts are none of these.
    fn shares(&self, share: Val, n: usize) -> Option<Shares> {
        let picked = |at: Val| match *self.op(at) {
            Op::Take { x, ids, .. } => Some((x, ids)),
            _ => None,
        };
        let (from, logits, ids, inner) = match *self.op(share) {
            Op::Softmax { x: taken, width } if width == n => {
                let (logits, ids) = picked(taken)?;
                (logits, logits, ids, vec![share, taken])
            }
            _ => {
                let (taken, sum) = self.stands(share, Two::Div, n)?;
                let (shares, ids) = picked(taken)?;
                let (&Op::Sum { x: s, width: w }, &Op::Softmax { x: logits, width }) =
                    (self.op(sum), self.op(shares))
                else {
                    return None;
                };
                if (s, w, width) != (taken, n, self.f.size[logits]) {
                    return None;
                }
                (shares, logits, ids, vec![share, sum, taken, shares])
            }
        };
        match *self.op(ids) {
            Op::Top { x, n: k, .. } if (x, k) == (from, n) && self.f.size[ids] == n => {
                Some(Shares { logits, ids, inner })
            }
            _ => None,
        }
    }

    fn middle(&self, at: Val) -> Option<Middle> {
        self.factors(at)?.into_iter().find_map(|(a, up)| {
            let gate = self.acts(a, Act::Silu)?;
            let inner = vec![at, a];
            Some(Middle { gate, up, inner })
        })
    }

    /// `a · b` with one number of `b` for every `stand` of `a`.
    fn stands(&self, at: Val, how: Two, stand: usize) -> Option<(Val, Val)> {
        match *self.op(at) {
            Op::Pair {
                how: h,
                a,
                b,
                fit: Fit::Stand(s),
            } if h == how && s == stand => Some((a, b)),
            _ => None,
        }
    }

    /// A stack of matrices over `x` that nothing else reads, and what it reads.
    fn stack(&self, at: Val, ids: Val, n: usize) -> Option<(Val, Stack, Vec<Val>)> {
        let (of, rows, mut inner) = match *self.op(at) {
            Op::Cut {
                x,
                at: from,
                to,
                width,
            } if self.f.size[x] == n * width => (x, Some(from..to), vec![at]),
            _ => (at, None, vec![]),
        };
        inner.push(of);
        match *self.op(of) {
            Op::Experts {
                x,
                w,
                ids: i,
                n: k,
                turned: false,
            } if (i, k) == (ids, n) && self.once(Num::Weight(w)) => {
                Some((x, Stack { at, w, rows }, inner))
            }
            _ => None,
        }
    }

    fn mixture(&self, fold: Val) -> Option<Found> {
        let Op::Fold { x: weighted, n } = *self.op(fold) else {
            return None;
        };
        let width = self.f.size[fold];
        let (rows, share) = self.stands(weighted, Two::Mul, width)?;
        let shares = self.shares(share, n)?;
        let (logits, ids, all) = (shares.logits, shares.ids, self.f.size[shares.logits]);
        let (x, router) = self.own_matrix(logits)?;
        if self.f.size[x] != width
            // Far above what the kernels take a sum of shares to be at least.
            || n * 1024 < all
        {
            return None;
        }
        let (middle, down, parts) = self.stack(rows, ids, n)?;
        let m = self.middle(middle)?;
        let (a, gate, gates) = self.stack(m.gate, ids, n)?;
        let (b, up, ups) = self.stack(m.up, ids, n)?;
        if (a, b) != (x, x) || down.rows.is_some() {
            return None;
        }
        // Two matrices of the same rows, or two halves of one stack.
        if gate.w == up.w && (gate.rows.is_none() || up.rows.is_none() || gate.rows == up.rows) {
            return None;
        }
        let mut inner = vec![weighted, ids, logits];
        inner.extend([shares.inner, parts, m.inner, gates, ups].concat());
        let mut f = Found {
            last: fold,
            x,
            all,
            used: n,
            router,
            gate,
            up,
            down: down.w,
            beside: None,
            inner,
        };
        if let Some((last, ws, parts)) = self.beside(fold, x) {
            f.last = last;
            f.beside = Some(ws);
            f.inner.extend(parts);
            f.inner.push(fold);
        }
        f.inner.sort_unstable();
        f.inner.dedup();
        self.closed(&f.inner, f.last).then_some(f)
    }

    /// The sum of `out` and a gated feed-forward of `x` times its gate.
    fn beside(&self, out: Val, x: Val) -> Option<(Val, [usize; 4], Vec<Val>)> {
        let [last] = self.readers[out][..] else {
            return None;
        };
        let Op::Pair {
            how: Two::Add,
            a,
            b,
            fit: Fit::Tile,
        } = *self.op(self.exists(last)?)
        else {
            return None;
        };
        let more = if a == out { b } else { a };
        let width = self.f.size[out];
        let (row, factor) = self.stands(more, Two::Mul, width)?;
        let logit = self.acts(factor, Act::Sigmoid)?;
        let (g, own) = self.own_matrix(logit)?;
        let (middle, down) = self.own_matrix(row)?;
        let m = self.middle(middle)?;
        let ((a, gate), (b, up)) = (self.own_matrix(m.gate)?, self.own_matrix(m.up)?);
        let mut inner = vec![more, row, factor, logit, m.gate, m.up];
        inner.extend(m.inner);
        let fits = [g, a, b] == [x; 3] && (self.f.size[row], self.f.size[logit]) == (width, 1);
        fits.then_some((last, [gate, up, down, own], inner))
    }

    /// Puts the mixtures into `all`, if every one is of the same kind.
    pub(super) fn experts(&self, all: &mut Fused) {
        let found: Vec<Found> = (0..self.f.ops.len())
            .filter_map(|at| self.mixture(at))
            .collect();
        let Some(kind) = found.first().map(|f| (f.all, f.used)) else {
            return;
        };
        let width = self.f.size[self.f.embed];
        let mut layers = Vec::new();
        for f in &found {
            let il = self.f.layer_of(f.last).expect("a part of a layer");
            if (f.all, f.used) != kind || self.f.size[f.x] != width || layers.contains(&il) {
                return;
            }
            layers.push(il);
        }
        all.kind = Some(kind);
        for (f, il) in found.into_iter().zip(layers) {
            let mut name = |w: usize, what: &str| {
                let name = format!("blk.{il}.{what}.weight");
                all.names.insert(Num::Weight(w), name);
            };
            name(f.router, "ffn_gate_inp");
            name(f.down, "ffn_down_exps");
            if let Some([gate, up, down, own]) = f.beside {
                all.beside.push(vec![Num::Weight(gate), Num::Weight(up)]);
                name(gate, "ffn_gate_shexp");
                name(up, "ffn_up_shexp");
                name(down, "ffn_down_shexp");
                name(own, "ffn_gate_inp_shexp");
                all.wide.insert(Num::Weight(own));
            }
            all.wide.insert(Num::Weight(f.router));
            for (s, what) in [(f.gate, "ffn_gate_exps"), (f.up, "ffn_up_exps")] {
                let Some(rows) = s.rows else {
                    name(s.w, what);
                    continue;
                };
                let name = format!("blk.{il}.{what}.weight");
                all.part_names.insert((s.w, rows.start, rows.end), name);
                let Op::Cut { x: of, .. } = *self.op(s.at) else {
                    unreachable!("rows of a stack");
                };
                let Op::Experts { x, w, ids, .. } = *self.op(of) else {
                    unreachable!("a stack");
                };
                all.split.insert(s.at, Split { x, w, ids, rows });
            }
            all.inner.extend(f.inner);
            all.experts.insert(f.last, Experts { x: f.x });
        }
    }
}

impl Form {
    pub(super) fn mixture<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        e: &Experts,
        made: &Made<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let x = whole(pass.ctx, made[&e.x]);
        let prompt = pass.prompt_bf16();
        m.moe_rows(
            pass.ctx,
            &pass.tap,
            &pass.graph,
            il,
            x,
            made.n,
            None,
            prompt,
        )
    }
}
