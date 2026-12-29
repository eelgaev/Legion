//! Residual streams: several rows side by side that every block of a model reads through a mixer
//! (a gate of low rank over all of them, and their gated mean) and writes its output into, each
//! stream times a factor of its own (hyper-connections). A form has them as a dozen parts per
//! mixer and half a dozen per output; here they are found by those parts' shape alone and
//! computed by the mixers another architecture has them in ([`crate::model::qwen4`]): one kernel,
//! or two to three, for each block's output and the next one's mixer together.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::fuse::{Find, Fused};
use super::parts::{Act, Fit, Form, Num, Op, Two, Val};
use crate::ggml::Tensor;
use crate::model::core::{Model, ModelError, Pass};
use crate::model::qwen4::HcParams;

/// `xn` = the streams of `res`, each over its root mean square, times weights; `mixed` = the mean
/// of `xn · sigmoid(up · silu(down · xn / n))` over the streams; `inject` = a matrix of `xn`.
#[derive(Debug, Clone, PartialEq)]
pub struct Mix {
    /// The streams, or one row that all of them are.
    pub res: Val,
    pub mixed: Val,
    /// One number per stream for the [`Combine`] of the block that reads `mixed`; not behind the
    /// last block.
    pub inject: Option<Val>,
    /// How the names of its weights begin.
    pub prefix: String,
}

/// `res + 2 · sigmoid(inject / n) · out`, the row `out` in every stream.
#[derive(Debug, Clone, PartialEq)]
pub struct Combine {
    pub res: Val,
    pub out: Val,
    pub inject: Val,
    /// The mixer that made `inject`.
    pub prefix: String,
}

/// A mixer as its parts have it.
struct Found {
    /// The part that reads the streams.
    first: Val,
    mix: Mix,
    streams: HcParams,
    eps: f32,
    norm: Num,
    down: usize,
    up: usize,
    inject: Option<usize>,
    inner: Vec<Val>,
}

impl Find<'_> {
    /// `at` = `x` times `by`.
    pub(super) fn times(&self, at: Val, by: f32) -> Option<Val> {
        match *self.op(at) {
            Op::Scale { x, by: b } if b == by => Some(x),
            _ => None,
        }
    }

    pub(super) fn acts(&self, at: Val, f: Act) -> Option<Val> {
        match *self.op(at) {
            Op::Act(g, x) if g == f => Some(x),
            _ => None,
        }
    }

    /// `(x, weight)` of a matrix of the files that nothing else reads.
    pub(super) fn own_matrix(&self, at: Val) -> Option<(Val, usize)> {
        match *self.op(at) {
            Op::Linear {
                x,
                w,
                turned: false,
            } if at != self.f.head && self.once(Num::Weight(w)) => Some((x, w)),
            _ => None,
        }
    }

    /// The mixer whose mean over the streams starts with the sum `fold`.
    fn mixer(&self, fold: Val) -> Option<Found> {
        let Op::Fold { x: gated, n } = *self.op(fold) else {
            return None;
        };
        let part = 1.0 / n as f32;
        let [mixed] = self.readers[fold][..] else {
            return None;
        };
        self.times(self.exists(mixed)?, part)?;
        let ((xn, gate), (up_at, up)) = self.factors(gated)?.into_iter().find_map(|(xn, g)| {
            let at = self.acts(g, Act::Sigmoid)?;
            Some(((xn, g), (at, self.own_matrix(at)?)))
        })?;
        let scaled = self.acts(up.0, Act::Silu)?;
        let lo = self.times(scaled, part)?;
        let (from, down) = self.own_matrix(lo)?;
        let Op::Fixed {
            how: Two::Mul,
            x: normed,
            y: norm,
            fit: Fit::Tile,
        } = *self.op(xn)
        else {
            return None;
        };
        // The mixers' kernels read numbers, not codes with scales.
        let coded = |w: usize| self.f.files.scaled.contains(&w);
        if coded(down) || coded(up.1) {
            return None;
        }
        let size = self.f.size[xn];
        let width = size / n;
        if from != xn || self.f.count(norm) != size || !self.once(norm) {
            return None;
        }
        // Streams that are all one row still are normed once and then repeated.
        let (one, repeat) = match *self.op(normed) {
            Op::Repeat { x, n: times } if times == n => (x, Some(normed)),
            _ => (normed, None),
        };
        let Op::Norm {
            x: res,
            width: w,
            eps,
            center: false,
        } = *self.op(one)
        else {
            return None;
        };
        let wide = if repeat.is_some() { width } else { size };
        if w != width || self.f.size[res] != wide {
            return None;
        }
        let inner: Vec<Val> = [one, xn, lo, scaled, up.0, up_at, gate, gated, fold]
            .into_iter()
            .chain(repeat)
            .collect();
        let others = (self.readers[xn].iter()).filter(|r| !inner.contains(r) && **r != mixed);
        let inject = match others.collect::<Vec<_>>()[..] {
            [] => None,
            [&at] if self.f.size[self.exists(at)?] == n => Some((at, self.own_matrix(at)?.1)),
            _ => return None,
        };
        let ours = |r: &Val| inner.contains(r) || *r == mixed || inject.is_some_and(|i| i.0 == *r);
        let closed =
            (inner.iter()).all(|&i| self.together(i, mixed) && self.readers[i].iter().all(ours));
        (closed && inject.is_none_or(|i| self.together(i.0, mixed))).then(|| Found {
            first: one,
            mix: Mix {
                res,
                mixed,
                inject: inject.map(|i| i.0),
                prefix: String::new(),
            },
            streams: HcParams {
                n: n as i64,
                low_rank: self.f.size[lo] as i64,
            },
            eps,
            norm,
            down,
            up: up.1,
            inject: inject.map(|i| i.1),
            inner,
        })
    }

    /// The sum `at` of streams and a block's output.
    fn combine(&self, at: Val, n: usize, width: usize) -> Option<(Combine, Vec<Val>)> {
        let Op::Pair {
            how: Two::Add,
            a,
            b,
            fit: Fit::Tile,
        } = *self.op(at)
        else {
            return None;
        };
        if self.f.size[at] != n * width {
            return None;
        }
        [(a, b), (b, a)].into_iter().find_map(|(twice, res)| {
            let product = self.times(twice, 2.0)?;
            let Op::Pair {
                how: Two::Mul,
                a: rows,
                b: factor,
                fit: Fit::Stand(w),
            } = *self.op(product)
            else {
                return None;
            };
            let Op::Repeat { x: out, n: times } = *self.op(rows) else {
                return None;
            };
            let part = self.acts(factor, Act::Sigmoid)?;
            let inject = self.times(part, 1.0 / n as f32)?;
            let fits = (w, times, self.f.size[out], self.f.size[inject]) == (width, n, width, n)
                && [width, n * width].contains(&self.f.size[res]);
            let inner = vec![twice, product, rows, factor, part];
            (fits && self.closed(&inner, at)).then(|| {
                let prefix = String::new();
                (
                    Combine {
                        res,
                        out,
                        inject,
                        prefix,
                    },
                    inner,
                )
            })
        })
    }

    /// Puts the mixers and combines into `all`: those of the shape most of them have.
    pub(super) fn streams(&self, all: &mut Fused) {
        let mut found: Vec<Found> = (0..self.f.ops.len())
            .filter_map(|at| self.mixer(at))
            .collect();
        let Some((streams, eps)) = found.first().map(|m| (m.streams, m.eps)) else {
            return;
        };
        let (n, width) = (streams.n as usize, self.f.size[self.f.embed]);
        let fits =
            |m: &Found| (m.streams, m.eps) == (streams, eps) && self.f.size[m.mix.mixed] == width;
        if !found.iter().all(fits) {
            return;
        }
        let last = self.f.layers.len() - 1;
        let mut nth: BTreeMap<usize, usize> = BTreeMap::new();
        let ends = found.iter().filter(|m| m.inject.is_none()).count();
        for m in &mut found {
            let il = self.f.layer_of(m.first).expect("a part of a layer");
            m.mix.prefix = if m.inject.is_none() && ends == 1 && il == last {
                "output_hc".into()
            } else {
                let k = nth.entry(il).or_default();
                *k += 1;
                match *k {
                    1 => format!("blk.{il}.hc_attn"),
                    2 => format!("blk.{il}.hc_ffn"),
                    k => format!("blk.{il}.hc_mix{k}"),
                }
            };
            let mut name = |n: Num, what: &str| {
                all.names
                    .insert(n, format!("{}_{what}.weight", m.mix.prefix));
            };
            name(m.norm, "norm");
            name(Num::Weight(m.down), "down");
            name(Num::Weight(m.up), "up");
            if let Some(w) = m.inject {
                name(Num::Weight(w), "inject");
                all.wide.insert(Num::Weight(w));
            }
        }
        all.streams = Some(streams);
        all.eps = eps;
        let injects: BTreeMap<Val, &str> = (found.iter())
            .filter_map(|m| Some((m.mix.inject?, m.mix.prefix.as_str())))
            .collect();
        for at in 0..self.f.ops.len() {
            if let Some((mut c, inner)) = self.combine(at, n, width)
                && let Some(&prefix) = injects.get(&c.inject)
            {
                c.prefix = prefix.into();
                all.combines.insert(at, c);
                all.inner.extend(inner);
            }
        }
        for m in found {
            all.inner
                .extend(m.inner.into_iter().filter(|&i| i != m.first));
            all.mixes.insert(m.first, m.mix);
        }
    }

    /// What other parts than the groups read of the streams, they read as one row.
    pub(super) fn flat(&self, all: &mut Fused) {
        let memory = all.memory.as_ref().map(|m| m.last);
        for &at in all.combines.keys().chain(&memory) {
            let reads = |r: &Val| match (all.mixes.get(r), all.combines.get(r)) {
                (Some(_), _) => true,
                (_, Some(c)) => c.res == at && c.out != at,
                _ => memory.is_some_and(|last| {
                    *r == last || all.inner.contains(r) && *r < last && *r > at
                }),
            };
            if !self.readers[at].iter().all(reads) {
                all.flat.insert(at);
            }
        }
    }
}

/// What the layers have made so far of a step.
pub(super) struct Made<'a> {
    /// The tokens every value has a row for.
    pub n: i64,
    all: HashMap<Val, Tensor<'a>>,
    /// Streams `[width, streams, tokens]`, and a block's output and factors still to be added.
    streams: HashMap<Val, Stream<'a>>,
}

#[derive(Clone, Copy)]
struct Stream<'a> {
    rows: Tensor<'a>,
    more: Option<(Tensor<'a>, Tensor<'a>)>,
    /// Whether they are on one GPU.
    gpu: bool,
}

impl<'a> std::ops::Index<&Val> for Made<'a> {
    type Output = Tensor<'a>;

    fn index(&self, v: &Val) -> &Tensor<'a> {
        &self.all[v]
    }
}

impl<'a> Extend<(Val, Tensor<'a>)> for Made<'a> {
    fn extend<T: IntoIterator<Item = (Val, Tensor<'a>)>>(&mut self, more: T) {
        self.all.extend(more);
    }
}

impl<'a> Made<'a> {
    pub fn new(n: i64, first: Val, x: Tensor<'a>) -> Self {
        Self {
            n,
            all: HashMap::from([(first, x)]),
            streams: HashMap::new(),
        }
    }

    pub fn get(&self, v: &Val) -> Option<&Tensor<'a>> {
        self.all.get(v)
    }

    pub fn has(&self, v: &Val) -> bool {
        self.all.contains_key(v) || self.streams.contains_key(v)
    }

    pub fn insert(&mut self, v: Val, t: Tensor<'a>) {
        self.all.insert(v, t);
    }

    /// Only rows `rows` (`n` of them) of what `still` says is read later.
    pub fn crop(&mut self, pass: &Pass<'a>, rows: Tensor<'a>, still: &BTreeSet<Val>) {
        let (ctx, n) = (pass.ctx, rows.ne()[0]);
        let some = |t: Tensor<'a>| ctx.get_rows(t, rows);
        self.all.retain(|v, _| still.contains(v));
        self.streams.retain(|v, _| still.contains(v));
        self.all.values_mut().for_each(|t| *t = some(*t));
        for s in self.streams.values_mut() {
            let [e, hc, all, _] = s.rows.ne();
            let flat = some(ctx.reshape_2d(s.rows, e * hc, all));
            s.rows = ctx.reshape_3d(flat, e, hc, n);
            s.more = s.more.map(|(out, inject)| (some(out), some(inject)));
        }
        self.n = n;
    }
}

impl Form {
    /// The streams of value `v`, which may be one row that all of them are.
    fn stream<'a>(&self, pass: &Pass<'a>, v: Val, made: &mut Made<'a>) -> Stream<'a> {
        if let Some(s) = made.streams.get(&v) {
            return *s;
        }
        let (ctx, n) = (pass.ctx, made.n);
        let hc = self.fused.streams.expect("a form with streams").n;
        let (x, size) = (super::whole(ctx, made[&v]), self.size[v] as i64);
        let width = self.size[self.embed] as i64;
        let rows = if size == width {
            ctx.repeat_4d(ctx.reshape_3d(x, width, 1, n), [width, hc, n, 1])
        } else {
            ctx.reshape_3d(x, width, hc, n)
        };
        let s = Stream {
            rows,
            more: None,
            gpu: false,
        };
        made.streams.insert(v, s);
        s
    }

    /// Value `v` as rows of numbers, if it was streams.
    pub(super) fn flatten<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        v: Val,
        made: &mut Made<'a>,
    ) -> Tensor<'a> {
        if let Some(&t) = made.get(&v) {
            return t;
        }
        let s = self.settled(m, pass, v, made);
        let t = pass.ctx.reshape_2d(s, self.size[v] as i64, made.n);
        made.insert(v, t);
        t
    }

    /// The streams `v` as F32 with nothing left to add: for what reads them as numbers.
    pub(super) fn settled<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        v: Val,
        made: &mut Made<'a>,
    ) -> Tensor<'a> {
        let s = self.stream(pass, v, made);
        let rows = m.hc_settle(pass.ctx, s.rows, s.more, s.gpu);
        made.streams.insert(
            v,
            Stream {
                rows,
                more: None,
                ..s
            },
        );
        rows
    }

    /// Mixer `x`: its row, and the factors of the block behind it.
    pub(super) fn mix<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        x: &Mix,
        made: &mut Made<'a>,
    ) -> Result<(), ModelError> {
        let Some(inject) = x.inject else {
            let rows = self.settled(m, pass, x.res, made);
            let mixed = m.hc_mix(pass.ctx, rows, &x.prefix, false, false)?.0;
            made.insert(x.mixed, mixed);
            return Ok(());
        };
        let s = self.stream(pass, x.res, made);
        let bf16 = m.hc_streams_bf16(pass, made.n);
        let (rows, mixed, factors) = m.hc_mix_after(pass.ctx, s.rows, s.more, &x.prefix, bf16)?;
        made.streams.insert(
            x.res,
            Stream {
                rows,
                more: None,
                ..s
            },
        );
        made.extend([(x.mixed, mixed), (inject, factors)]);
        Ok(())
    }

    /// The sum `at`, which waits for the next mixer: that computes both at once.
    pub(super) fn combine<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        at: Val,
        c: &Combine,
        made: &mut Made<'a>,
    ) -> Result<(), ModelError> {
        // Streams with nothing left to add stay in the type they are in: the next mixer reads BF16
        // ones as they are (`--hc-bf16`).
        let s = self.stream(pass, c.res, made);
        let rows = match s.more {
            None => s.rows,
            Some(_) => self.settled(m, pass, c.res, made),
        };
        let mut out = super::whole(pass.ctx, made[&c.out]);
        if let Some(il) = self.layer_of(at).filter(|&il| pass.steers(m, il)) {
            let rows = pass.out_rows.filter(|_| made.n != pass.n);
            out = pass.steered_rows(m, il, out, rows);
        }
        let more = Some((out, made[&c.inject]));
        let gpu = m.hc_on_gpu(&c.prefix)?;
        made.streams.insert(at, Stream { rows, more, gpu });
        if self.fused.flat.contains(&at) {
            self.flatten(m, pass, at, made);
        }
        Ok(())
    }

    /// Value `at` is the streams `x`, `[numbers, tokens]` or `[width, streams, tokens]`.
    pub(super) fn streamed<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        at: Val,
        x: Tensor<'a>,
        made: &mut Made<'a>,
    ) {
        let hc = self.fused.streams.expect("a form with streams").n;
        let rows = pass
            .ctx
            .reshape_3d(x, self.size[at] as i64 / hc, hc, made.n);
        let s = Stream {
            rows,
            more: None,
            gpu: false,
        };
        made.streams.insert(at, s);
        if self.fused.flat.contains(&at) {
            self.flatten(m, pass, at, made);
        }
    }
}
