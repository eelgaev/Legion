//! Parts of a form that one of Legion's own kernels computes together, found by their shape alone
//! ([`Form::fuse`], once the form is read):
//!
//! - [`Learn`]: a short convolution and its SiLU, whose row holds the queries, keys and values of a
//!   delta rule, the first two divided by their lengths; the rule itself.
//! - [`Gated`]: blocks over their root mean square times weights and a gate.
//! - [`Unit`]: a function of one row times another row, number by number, as in a gated
//!   feed-forward or behind attention.
//! - [`Mix`] and [`Combine`]: residual streams, what a block reads of them and writes to them.
//! - [`Experts`]: a router, the experts it names and their weighted sum.
//! - [`Sparse`]: gated attention to groups of tokens a score chooses.
//! - [`Memory`]: rows of a hashed table added to the streams.
//! - [`Rule`]: a whole layer around a delta rule.
//! - Parts of a row that are all scaled by one number: the row is scaled once ([`Fused::scaled`]).
//!
//! The parts keep their places in [`Form::ops`]: the last one of a group is built with all of it
//! and the others are left out ([`Fused::inner`]). Nothing outside a group reads what its inner
//! parts make, else it is no group.
//!
//! Where every key head serves several value heads, the files have those side by side and the
//! kernels each key head's first, then each one's second. The rows of the weights around such a
//! rule are then put in that order when they load ([`Order`]), so that nothing is repeated or
//! moved in a step. What a text carries is in the same order.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use super::experts::Experts;
use super::memory::Memory;
use super::parts::{Act, Delta, Fit, Form, Num, Op, Two, Val};
use super::rule::Rule;
use super::sparse::Sparse;
use super::streams::{Combine, Mix};
use crate::hf::dense_fp8::{HEAD, Kind, takes_int8};
use crate::model::qwen4::HcParams;

/// The longest convolution `fused::conv_silu` takes.
const CONV_MOST: usize = 8;

/// The groups of a form, each by its last part.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Fused {
    pub learns: BTreeMap<Val, Learn>,
    pub gated: BTreeMap<Val, Gated>,
    pub units: BTreeMap<Val, Unit>,
    /// Rows that are times this number as soon as they are made, for the parts in `same`.
    pub scaled: BTreeMap<Val, f32>,
    /// Scales that are done already: what they make is what they read.
    pub same: BTreeSet<Val>,
    /// Per value that several matrices of one layer read, those parts and their weights.
    pub shared: BTreeMap<Val, Vec<(Val, usize)>>,
    /// Cuts of what a stack of matrices makes, each computed from those rows of the matrices
    /// alone: where the files have the rows as several tensors with scales of their own.
    pub split: BTreeMap<Val, Split>,
    /// Parts some group computes.
    pub inner: BTreeSet<Val>,
    /// Numbers that load in another order.
    pub orders: BTreeMap<Num, Order>,
    /// Residual streams, how many and the rank of their mixers' gates, and what is added to the
    /// mean square of each before its root is taken.
    pub streams: Option<HcParams>,
    pub eps: f32,
    /// The mixers by their first parts, and what adds blocks' outputs to the streams.
    pub mixes: BTreeMap<Val, Mix>,
    pub combines: BTreeMap<Val, Combine>,
    /// Those of the streams some part reads as one row.
    pub flat: BTreeSet<Val>,
    /// Mixtures of experts, and of how many experts a token goes through how many.
    pub experts: BTreeMap<Val, Experts>,
    pub kind: Option<(usize, usize)>,
    /// Attention to chosen groups of tokens: the part that makes its row, and what it is of.
    pub attends: BTreeMap<Val, Val>,
    pub sparse: Option<Sparse>,
    /// Rows of a hashed table that are added to the streams.
    pub memory: Option<Memory>,
    /// Whole layers around a delta rule: the part that makes its row, and what it is of; what they
    /// have in common; the parts whose numbers the state pool's own kind of layer keeps.
    pub rules: BTreeMap<Val, Val>,
    pub rule: Option<Rule>,
    pub kept: BTreeSet<Val>,
    /// Matrices of one input that load one behind the other: prompts read them as one.
    pub beside: Vec<Vec<Num>>,
    /// Matrices that load as several, some rows each.
    pub parts: BTreeMap<usize, Vec<Range<usize>>>,
    /// Per layer of a form with streams, the matrices of its parts up to the one that looks at
    /// other tokens and those behind it, without the experts': what a step of one token reads
    /// ahead ([`crate::model::core::read_ahead`]).
    pub ahead: Vec<[Vec<String>; 2]>,
    /// The names of rows `.1` to `.2` of the matrices of weight `.0`.
    pub part_names: BTreeMap<(usize, usize, usize), String>,
    /// The names of numbers that have a part in a group: what the kernels for it look up.
    pub names: BTreeMap<Num, String>,
    /// Matrices that load as F32.
    pub wide: BTreeSet<Num>,
}

/// `LEGION_DEBUG_FORM_PLAIN=streams,..` (debug): groups that are left as the parts they are.
fn plain(group: &str) -> bool {
    std::env::var("LEGION_DEBUG_FORM_PLAIN").is_ok_and(|all| all.split(',').any(|g| g == group))
}

/// A table read by the token's id, or at places made from ids ([`Op::Hash`]), and by nothing else:
/// the host knows its rows before a step, so the table stays in host memory and only the rows go
/// to the GPU, as with the per-layer tables of the other architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InRam {
    /// The part that reads it, and its weight.
    pub at: Val,
    pub w: usize,
    /// The [`Op::Hash`] that names the rows, else the token itself does.
    pub hash: Option<Val>,
    /// Numbers per row.
    pub row: usize,
}

/// Blocks of a weight's rows, or of its columns, in another order. Of numbers read one by one
/// (a table per head, a convolution's weights) the rows.
#[derive(Debug, Clone, PartialEq)]
pub enum Order {
    Rows(Vec<Range<usize>>),
    Columns(Vec<Range<usize>>),
}

/// A delta rule over a row a short convolution makes: `keyed` heads of queries, as many of keys,
/// then the values, SiLU of all of them, queries and keys each over the root of their squares' sum
/// plus `eps`.
#[derive(Debug, Clone, PartialEq)]
pub struct Learn {
    /// The convolution's part, its input, weights and length.
    pub conv: Val,
    pub x: Val,
    pub w: usize,
    pub n: usize,
    pub keyed: usize,
    pub eps: f32,
    pub gates: Option<Gates>,
    /// Whether the value heads are in the kernels' order.
    pub ordered: bool,
}

/// `decay = softplus(decay + bias) · rate` and `beta = sigmoid(beta)`, one per value head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gates {
    pub decay: Val,
    pub bias: Num,
    pub rate: Num,
    pub beta: Val,
}

/// `x / sqrt(mean of squares + eps) · w · gate(z)`, per block of `width`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gated {
    pub x: Val,
    pub z: Val,
    pub w: Num,
    pub width: usize,
    pub eps: f32,
    /// SiLU, else a sigmoid.
    pub silu: bool,
}

/// The rows `rows` of the matrices `ids` of weight `w` times `x`.
#[derive(Debug, Clone, PartialEq)]
pub struct Split {
    pub x: Val,
    pub w: usize,
    pub ids: Val,
    pub rows: Range<usize>,
}

/// `f(gate) · row`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Unit {
    pub f: Act,
    pub gate: Val,
    pub row: Val,
}

/// The value heads that go with key head 0, 1, .. first, then the second of each: entry `j` is
/// where head `j` was, with those of one key head side by side.
fn heads_in_turn(keyed: usize, each: usize) -> impl Iterator<Item = usize> {
    (0..each).flat_map(move |i| (0..keyed).map(move |k| k * each + i))
}

impl Form {
    /// Finds the groups.
    pub(super) fn fuse(&mut self) {
        let mut readers = vec![Vec::new(); self.ops.len()];
        for (at, op) in self.ops.iter().enumerate() {
            for v in op.reads() {
                readers[v].push(at);
            }
        }
        // The logits, which the caller reads.
        readers[self.ops.len() - 1].push(self.ops.len());
        let find = Find {
            f: self,
            readers: &readers,
        };
        let mut all = Fused::default();
        if !plain("streams") {
            find.streams(&mut all);
        }
        for at in 0..self.ops.len() {
            if let Some(cuts) = find.split(at) {
                all.split.extend(cuts);
                all.inner.insert(at);
            }
        }
        if !plain("memory") {
            find.memory(&mut all);
        }
        find.flat(&mut all);
        if !plain("sparse") {
            find.sparse(&mut all);
        }
        if !plain("experts") {
            find.experts(&mut all);
        }
        for at in 0..self.ops.len() {
            if let Some((g, inner)) = find.gated(at) {
                all.gated.insert(at, g);
                all.inner.extend(inner);
            }
        }
        for at in 0..self.ops.len() {
            if let Op::Delta(d) = &self.ops[at]
                && let Some((mut l, inner)) = find.learn(at, d)
            {
                if let Some(orders) = find.orders(at, d, &l, &all) {
                    l.ordered = true;
                    all.orders.extend(orders);
                }
                all.learns.insert(at, l);
                all.inner.extend(inner);
            }
        }
        if !plain("rule") {
            find.rules(&mut all);
        }
        for at in 0..self.ops.len() {
            if !all.gated.contains_key(&at)
                && !all.mixes.contains_key(&at)
                && !all.inner.contains(&at)
                && let Some((u, f)) = find.unit_of(at)
                && !all.inner.contains(&f)
            {
                all.units.insert(at, u);
                all.inner.insert(f);
            }
        }
        for at in 0..self.ops.len() {
            if !all.inner.contains(&at)
                && let Some((by, scales)) = find.scaled(at)
            {
                all.scaled.insert(at, by);
                all.same.extend(scales);
            }
            let mut ws = find.matrices(at);
            ws.retain(|w| !all.inner.contains(&w.0));
            if ws.len() > 1 {
                all.shared.insert(at, ws);
            }
        }
        self.fused = all;
        if !self.fused.mixes.is_empty() && !plain("ahead") {
            self.fused.ahead = (0..self.layers.len()).map(|il| self.ahead(il)).collect();
        }
        // What a group keeps in the cache is carried no longer.
        self.states = (self.layers.iter())
            .map(|l| l.clone().filter_map(|o| self.carries(o)).collect())
            .collect();
    }
}

impl Form {
    /// See [`Fused::ahead`]; names within the layer.
    fn ahead(&self, il: usize) -> [Vec<String>; 2] {
        let mut out = [vec![], vec![]];
        let prefix = format!("blk.{il}.");
        for at in self.layers[il].clone() {
            let Op::Linear { w, .. } = self.ops[at] else {
                continue;
            };
            // Of the rows a table gives, not of what the layers hand on.
            if (self.fused.memory.as_ref()).is_some_and(|m| (m.res..m.last).contains(&at)) {
                continue;
            }
            let own = |name: String| name.strip_prefix(&prefix).map(String::from);
            let to = &mut out[usize::from(at > self.mixers[il])];
            match self.fused.parts.get(&w) {
                Some(rows) => {
                    to.extend(rows.iter().filter_map(|r| own(self.part_name(il, w, r))));
                }
                None => to.extend(own(self.name(Num::Weight(w)))),
            }
        }
        // Small, and read by the kernels before the others are.
        out.map(|names| {
            names
                .into_iter()
                .filter(|n| !n.ends_with("_inject.weight"))
                .collect()
        })
    }

    /// The numbers that load as tensors, in the order they load in ([`Fused::beside`]).
    pub(crate) fn in_order(&self) -> Vec<Num> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        for n in self.tensors() {
            let run = self.fused.beside.iter().find(|r| r.contains(&n));
            let all = run.map_or(std::slice::from_ref(&n), |r| r);
            out.extend(all.iter().copied().filter(|&n| seen.insert(n)));
        }
        out
    }

    /// The names of the matrices that get an 8-bit copy of `kind`, by what they do: the mixers' of
    /// the residual streams, the output head's, and every other one a layer multiplies its own row
    /// with. Of the groups' own only those the kernels read as such copies: no routers, no score of
    /// groups of tokens and no matrices behind a hashed table.
    pub fn copied(&self, kind: Kind) -> Vec<String> {
        let streams: BTreeSet<String> = (self.fused.mixes.values())
            .flat_map(|m| ["down", "up"].map(|w| format!("{}_{w}.weight", m.prefix)))
            .collect();
        let mut out = BTreeMap::new();
        for (at, op) in self.ops.iter().enumerate() {
            let &Op::Linear { w, .. } = op else { continue };
            let n = Num::Weight(w);
            let own = |o: &Op| matches!(o, Op::Linear { .. }) || !o.numbers().contains(&n);
            let several = self.fused.parts.contains_key(&w) || self.fused.wide.contains(&n);
            if several || !self.ops.iter().all(own) {
                continue;
            }
            let name = self.name(n);
            let is = match (at == self.head, self.fused.names.contains_key(&n)) {
                (true, _) if name == HEAD => Kind::Head,
                (true, _) => continue,
                _ if streams.contains(&name) => Kind::Mixer,
                (_, true) if !takes_int8(&name) => continue,
                _ => Kind::Dense,
            };
            if is == kind {
                out.entry(name).or_insert(at);
            }
        }
        // In the order of the parts that read them.
        let mut out: Vec<(usize, String)> = out.into_iter().map(|(n, at)| (at, n)).collect();
        out.sort();
        out.into_iter().map(|(_, name)| name).collect()
    }

    /// The tables that stay in host memory. Not the model's own token table, which the output
    /// head may read as a matrix.
    pub(super) fn find_in_ram(&mut self) {
        let vocab = self.vocab();
        let once = |w: usize| {
            let all = self.ops.iter().flat_map(Op::numbers);
            all.filter(|&n| n == Num::Weight(w)).count() == 1
        };
        let table = |(at, op): (Val, &Op)| {
            let (w, hash) = match *op {
                Op::Embed { w } if at != self.embed => (w, None),
                Op::Rows {
                    table: Num::Weight(w),
                    ids,
                } if matches!(self.ops[ids], Op::Hash(_)) => (w, Some(ids)),
                _ => return None,
            };
            let row = self.size[at] / hash.map_or(1, |h| self.size[h]);
            // The reader has seen that a hash makes no place outside; a token is by this.
            let ids = if hash.is_some() { 0 } else { vocab };
            let fits = matches!(self.weights[&w][..], [n, r] if r == row && n >= ids);
            let t = InRam { at, w, hash, row };
            (fits && once(w) && self.layer_of(at).is_some()).then_some(t)
        };
        self.in_ram = self.ops.iter().enumerate().filter_map(table).collect();
    }
}

pub(super) struct Find<'f> {
    pub(super) f: &'f Form,
    /// Per value, the parts that read it (twice if they do so twice).
    pub(super) readers: &'f [Vec<Val>],
}

impl Find<'_> {
    pub(super) fn op(&self, at: Val) -> &Op {
        &self.f.ops[at]
    }

    /// `at`, unless it is the caller, who reads the logits.
    pub(super) fn exists(&self, at: Val) -> Option<Val> {
        (at < self.f.ops.len()).then_some(at)
    }

    /// Whether one part alone reads the numbers `n`.
    pub(super) fn once(&self, n: Num) -> bool {
        let all = self.f.ops.iter().flat_map(Op::numbers);
        all.filter(|&o| o == n).count() == 1
    }

    /// Whether only parts of `group` read each of its `inner` parts, all in one layer.
    pub(super) fn closed(&self, inner: &[Val], last: Val) -> bool {
        self.f.layer_of(last).is_some()
            && inner.iter().all(|&i| {
                self.together(i, last)
                    && self.readers[i]
                        .iter()
                        .all(|r| *r == last || inner.contains(r))
            })
    }

    /// Whether both are parts of one layer.
    pub(super) fn together(&self, a: Val, b: Val) -> bool {
        let home = self.f.layer_of(a);
        home.is_some() && home == self.f.layer_of(b)
    }

    /// The two factors of a product of rows of the same length, either way round.
    pub(super) fn factors(&self, at: Val) -> Option<[(Val, Val); 2]> {
        match *self.op(at) {
            Op::Pair {
                how: Two::Mul,
                a,
                b,
                fit: Fit::Tile,
            } if self.f.size[a] == self.f.size[b] => Some([(a, b), (b, a)]),
            _ => None,
        }
    }

    /// The cuts of what the stack `at` makes, where its matrices are parted in the files and
    /// nothing else reads it.
    fn split(&self, at: Val) -> Option<Vec<(Val, Split)>> {
        let Op::Experts {
            x,
            w,
            ids,
            n,
            turned: false,
        } = *self.op(at)
        else {
            return None;
        };
        let all = self.f.size[at] / n;
        let cuts: Option<Vec<_>> = (self.readers[at].iter())
            .map(|&r| match self.f.ops.get(r) {
                Some(&Op::Cut {
                    at: from,
                    to,
                    width,
                    ..
                }) if width == all && self.together(at, r) => {
                    let rows = from..to;
                    Some((r, Split { x, w, ids, rows }))
                }
                _ => None,
            })
            .collect();
        cuts.filter(|_| self.f.files.parted.contains(&w) && self.once(Num::Weight(w)))
    }

    /// A product of a row and a function of another one, which nothing else reads.
    fn unit_of(&self, at: Val) -> Option<(Unit, Val)> {
        self.factors(at)?.into_iter().find_map(|(a, b)| {
            let Op::Act(f, gate) = *self.op(a) else {
                return None;
            };
            let takes = matches!(f, Act::Silu | Act::Sigmoid | Act::GeluTanh);
            (takes && a != b && self.closed(&[a], at)).then_some((Unit { f, gate, row: b }, a))
        })
    }

    /// The matrices in one layer that read `at`, the ones with most rows first; behind them those
    /// of an odd number of 16 rows, which the joint kernels take in no other place.
    fn matrices(&self, at: Val) -> Vec<(Val, usize)> {
        let one = |&r: &Val| match self.f.ops.get(r) {
            Some(&Op::Linear { w, .. }) if r < self.f.head => Some((r, w)),
            _ => None,
        };
        let mut all: Vec<_> = self.readers[at].iter().filter_map(one).collect();
        let first = all.first().map(|r| self.f.layer_of(r.0));
        all.retain(|r| Some(self.f.layer_of(r.0)) == first);
        let rows = |r: &(Val, usize)| self.f.size[r.0];
        all.sort_by_key(|r| (rows(r) % 32 == 16, std::cmp::Reverse(rows(r))));
        all
    }

    /// Where all that is read of `at` are parts of it, each times the same number and nothing
    /// else: that number and those products. Not a row as wide as a layer's, which another layer
    /// may start with.
    fn scaled(&self, at: Val) -> Option<(f32, Vec<Val>)> {
        let mut by = None;
        let mut all = Vec::new();
        for &cut in &self.readers[at] {
            let &Op::Cut { .. } = self.f.ops.get(cut)? else {
                return None;
            };
            let [r] = self.readers[cut][..] else {
                return None;
            };
            let &Op::Scale { by: b, .. } = self.f.ops.get(r)? else {
                return None;
            };
            if *by.get_or_insert(b) != b {
                return None;
            }
            all.push(r);
        }
        let inside = self.f.size[at] != self.f.size[self.f.embed] && at != self.f.embed;
        (all.len() > 1 && inside).then_some((by?, all))
    }

    fn gated(&self, at: Val) -> Option<(Gated, Vec<Val>)> {
        self.factors(at)?.into_iter().find_map(|(a, b)| {
            let Op::Act(f @ (Act::Silu | Act::Sigmoid), z) = *self.op(b) else {
                return None;
            };
            let Op::Fixed {
                how: Two::Mul,
                x: n,
                y: w,
                fit: Fit::Tile,
            } = *self.op(a)
            else {
                return None;
            };
            let Op::Norm {
                x,
                width,
                eps,
                center: false,
            } = *self.op(n)
            else {
                return None;
            };
            // One number per place in a block, the same for every block.
            let inner = vec![n, a, b];
            (self.f.count(w) == width && self.closed(&inner, at)).then_some((
                Gated {
                    x,
                    z,
                    w,
                    width,
                    eps,
                    silu: f == Act::Silu,
                },
                inner,
            ))
        })
    }

    /// `at` = blocks of `width` of some value, each over the root of its squares' sum plus a
    /// little: that value, how little, and the parts, `at` among them.
    fn unit(&self, at: Val, width: usize) -> Option<(Val, f32, Vec<Val>)> {
        let (x, root, mut inner) = match *self.op(at) {
            Op::Pair {
                how: Two::Mul,
                a,
                b,
                fit: Fit::Stand(w),
            } if w == width => match *self.op(b) {
                Op::Act(Act::Over, root) => (a, root, vec![at, b]),
                _ => return None,
            },
            Op::Pair {
                how: Two::Div,
                a,
                b,
                fit: Fit::Stand(w),
            } if w == width => (a, b, vec![at]),
            _ => return None,
        };
        let Op::Act(Act::Sqrt, more) = *self.op(root) else {
            return None;
        };
        let Op::Shift { x: sum, by: eps } = *self.op(more) else {
            return None;
        };
        let Op::Sum {
            x: squares,
            width: w,
        } = *self.op(sum)
        else {
            return None;
        };
        let same = self.factors(squares)? == [(x, x), (x, x)];
        inner.extend([root, more, sum, squares]);
        (same && w == width && eps > 0.0).then_some((x, eps, inner))
    }

    /// `at` = `heads` blocks of `width`, each of `keyed` blocks of another value several times in
    /// a row: that value, `keyed`, and the parts between.
    fn repeated(&self, at: Val, heads: usize, width: usize) -> (Val, usize, Vec<Val>) {
        if let Op::Turn { x: r, a, b, d } = *self.op(at)
            && let Op::Repeat { x, n } = *self.op(r)
            && (n, b * n, d) == (a, heads, width)
        {
            return (x, b, vec![at, r]);
        }
        (at, heads, vec![])
    }

    fn learn(&self, at: Val, d: &Delta) -> Option<(Learn, Vec<Val>)> {
        let mut inner = Vec::new();
        let mut unit = |v: Val| {
            let (v, keyed, parts) = self.repeated(v, d.heads, d.keys);
            inner.extend(parts);
            let (x, eps, parts) = self.unit(v, d.keys)?;
            inner.extend(parts);
            inner.push(x);
            Some((x, keyed, eps))
        };
        let (q, k) = (unit(d.q)?, unit(d.k)?);
        inner.push(d.v);
        let (keyed, eps) = (q.1, q.2);
        // Side by side in one row, nothing between them.
        let keys = keyed * d.keys;
        let part = |v: Val, from: usize, to: usize| match *self.op(v) {
            Op::Cut {
                x,
                at,
                to: t,
                width,
            } => (width == self.f.size[x] && (at, t) == (from, to)).then_some(x),
            _ => None,
        };
        let all = 2 * keys + d.heads * d.width;
        let row = part(q.0, 0, keys)?;
        if (k.1, k.2) != (keyed, eps)
            || part(k.0, keys, 2 * keys) != Some(row)
            || part(d.v, 2 * keys, all) != Some(row)
            || self.f.size[row] != all
        {
            return None;
        }
        let Op::Act(Act::Silu, conv) = *self.op(row) else {
            return None;
        };
        let Op::ShortConv { x, w, n, step: 1 } = *self.op(conv) else {
            return None;
        };
        inner.extend([row, conv]);
        let gates = self.gates(d);
        if let Some((_, parts)) = &gates {
            inner.extend(parts);
        }
        let l = Learn {
            conv,
            x,
            w,
            n,
            keyed,
            eps,
            gates: gates.map(|g| g.0),
            ordered: false,
        };
        (n <= CONV_MOST && self.closed(&inner, at)).then_some((l, inner))
    }

    fn gates(&self, d: &Delta) -> Option<(Gates, [Val; 4])> {
        let one_each = |v: Val, how: Two| match *self.op(v) {
            Op::Fixed {
                how: h,
                x,
                y,
                fit: Fit::Tile,
            } if h == how && self.f.count(y) == d.heads => Some((x, y)),
            _ => None,
        };
        let (plus, rate) = one_each(d.decay, Two::Mul)?;
        let Op::Act(Act::Softplus, sum) = *self.op(plus) else {
            return None;
        };
        let (decay, bias) = one_each(sum, Two::Add)?;
        let Op::Act(Act::Sigmoid, beta) = *self.op(d.beta) else {
            return None;
        };
        let g = Gates {
            decay,
            bias,
            rate,
            beta,
        };
        let inner = [d.decay, plus, sum, d.beta];
        // Read by the rule alone, else they are values like others.
        (!d.wide && inner.iter().all(|&i| self.readers[i].len() == 1)).then_some((g, inner))
    }

    /// How the weights around rule `at` load for its value heads to be in the kernels' order;
    /// `None` where they already are, or where something else reads a weight or a row of theirs.
    fn orders(&self, at: Val, d: &Delta, l: &Learn, all: &Fused) -> Option<Vec<(Num, Order)>> {
        let each = d.heads / l.keyed;
        if each == 1 || d.keys != d.width {
            return None;
        }
        let gates = l.gates?;
        let only = |v: Val| match self.readers[v][..] {
            [r] => Some(r),
            _ => None,
        };
        // The matrix that makes `v`, which one part alone reads.
        let makes = |v: Val| match *self.op(v) {
            Op::Linear {
                w, turned: false, ..
            } => only(v).map(|_| Num::Weight(w)),
            _ => None,
        };
        let gate = only(at).and_then(only).and_then(only)?;
        let g = all
            .gated
            .get(&gate)
            .filter(|g| g.x == at && g.width == d.width)?;
        let out = match *self.op(only(gate)?) {
            Op::Linear {
                w, turned: false, ..
            } => Num::Weight(w),
            _ => return None,
        };
        let blocks = |skip: usize, wide: usize| -> Vec<Range<usize>> {
            let first = (skip > 0).then_some(0..skip);
            let heads =
                heads_in_turn(l.keyed, each).map(|h| skip + h * wide..skip + (h + 1) * wide);
            first.into_iter().chain(heads).collect()
        };
        let keys = 2 * l.keyed * d.keys;
        let orders = vec![
            (makes(l.x)?, Order::Rows(blocks(keys, d.width))),
            (
                Num::Weight(l.w),
                Order::Rows(blocks(keys * l.n, d.width * l.n)),
            ),
            (makes(gates.decay)?, Order::Rows(blocks(0, 1))),
            (makes(gates.beta)?, Order::Rows(blocks(0, 1))),
            (gates.bias, Order::Rows(blocks(0, 1))),
            (gates.rate, Order::Rows(blocks(0, 1))),
            (makes(g.z)?, Order::Rows(blocks(0, d.width))),
            (out, Order::Columns(blocks(0, d.width))),
        ];
        // Each read once in the whole form, and none of them two of these.
        orders.iter().all(|(n, _)| self.once(*n)).then_some(orders)
    }
}
