//! Gated attention to groups of tokens a score of its own chooses: queries and a gate from one
//! matrix, keys and queries normed and rotated, and beside them the smaller queries and keys of
//! the score, each group's key the normed mean of its tokens'. A form has it as two to three
//! dozen parts; here they are found by those parts' shape alone and computed by the attention
//! another architecture has it in ([`Model::attention`], [`crate::model::qwen4::QsaParams`]),
//! which keeps the groups' keys beside the tokens' and reads the chosen tokens alone.
//!
//! [`Model::attention`]: crate::model::core::Model

use std::ops::Range;

use super::fuse::{Find, Fused};
use super::parts::Fit;
use super::parts::{Act, Attention, Form, Num, Op, Pairs, Turn, Two, Val};
use crate::model::qwen4::QsaParams;

/// What all such attention of a form has in common.
#[derive(Debug, Clone, PartialEq)]
pub struct Sparse {
    pub params: QsaParams,
    /// Numbers of a head that turn, and the base of their frequencies.
    pub dims: usize,
    pub base: f32,
    pub heads: usize,
    pub stored: usize,
    pub head: usize,
}

/// One layer's as its parts have it.
struct Found {
    last: Val,
    x: Val,
    /// The query matrix, and the keys', values' and output's.
    main: [usize; 4],
    norms: [Num; 4],
    /// The matrices of the score's queries and keys, or rows of one.
    q: (usize, Option<Range<usize>>),
    k: (usize, Option<Range<usize>>),
    freq: Turn,
    eps: f32,
    kind: Kind,
    inner: Vec<Val>,
}

#[derive(Clone, Copy, PartialEq)]
struct Kind {
    dims: usize,
    heads: usize,
    stored: usize,
    head: usize,
    choosers: usize,
    chooser: usize,
    largest: usize,
    every: usize,
}

/// Rows that were normed and rotated.
struct Turned {
    x: Val,
    norm: Num,
    eps: f32,
    dims: usize,
    freq: Turn,
    offset: i64,
}

/// The base whose powers the frequencies `f` are, `base^(-i / len)`.
fn base_of(f: &[f32]) -> Option<f32> {
    let n = f.len();
    let last = f64::from(*f.get(1..)?.last()?);
    let base = last.powf(-(n as f64) / (n - 1) as f64);
    // A round number is what a config has.
    let unit = 10f64.powf((base.log10().floor() - 4.0).max(0.0));
    let near = |b: f64| {
        let own = |i: usize| b.powf(-(i as f64) / n as f64);
        (f.iter().enumerate()).all(|(i, &x)| (f64::from(x) / own(i) - 1.0).abs() < 1e-6)
    };
    [(base / unit).round() * unit, base]
        .into_iter()
        .find(|&b| near(b))
        .map(|b| b as f32)
}

impl Find<'_> {
    /// `at` = blocks of `width` normed, times weights and turned; the parts into `inner`.
    fn turned(&self, at: Val, width: usize, inner: &mut Vec<Val>) -> Option<Turned> {
        let Op::Rotate {
            x: scaled,
            width: w,
            dims,
            pairs: Pairs::Half,
            offset,
            freq,
            scale: 1.0,
        } = *self.op(at)
        else {
            return None;
        };
        let Op::Fixed {
            how: Two::Mul,
            x: normed,
            y: norm,
            fit: Fit::Tile,
        } = *self.op(scaled)
        else {
            return None;
        };
        let Op::Norm {
            x,
            width: v,
            eps,
            center: false,
        } = *self.op(normed)
        else {
            return None;
        };
        inner.extend([at, scaled, normed]);
        let fits = (w, v, self.f.count(norm)) == (width, width, width) && self.once(norm);
        fits.then_some(Turned {
            x,
            norm,
            eps,
            dims,
            freq,
            offset,
        })
    }

    /// `at` = a matrix of the row `x`, or some rows of one: that.
    fn rows_of(
        &self,
        at: Val,
        x: Val,
        inner: &mut Vec<Val>,
    ) -> Option<(usize, Option<Range<usize>>)> {
        inner.push(at);
        let (of, rows) = match *self.op(at) {
            Op::Cut {
                x: of,
                at: from,
                to,
                width,
            } if self.f.size[of] == width => {
                inner.push(of);
                (of, Some(from..to))
            }
            _ => (at, None),
        };
        let (from, w) = self.own_matrix(of)?;
        (from == x && !self.f.files.scaled.contains(&w)).then_some((w, rows))
    }

    fn chooses(&self, at: Val, a: &Attention) -> Option<Found> {
        let c = a.choose.as_ref()?;
        let plain = a.window == 0
            && a.slope.is_none()
            && a.sink.is_none()
            && a.also.is_none()
            && c.weight.is_none()
            && c.rest
            && !c.listed
            && c.every > 1;
        let head = self.f.size[a.q] / a.heads;
        let same = self.f.size[a.k] == a.stored * head && self.f.size[a.v] == a.stored * head;
        if !plain || !same || (a.scale * (head as f32).sqrt() - 1.0).abs() > 1e-6 {
            return None;
        }
        let mut inner = vec![at, a.v];
        // Behind it: its gate and the output's matrix.
        let [gated] = self.readers[at][..] else {
            return None;
        };
        let gate = (self.factors(self.exists(gated)?)?.into_iter())
            .find_map(|(o, g)| (o == at).then_some(g))?;
        let half = self.acts(gate, Act::Sigmoid)?;
        let [last] = self.readers[gated][..] else {
            return None;
        };
        let (_, out) = self.own_matrix(self.exists(last)?)?;
        inner.extend([gated, gate, half]);
        // Queries and gate, head by head from one matrix.
        let q = self.turned(a.q, head, &mut inner)?;
        let halves = |v: Val| match *self.op(v) {
            Op::Cut { x, at, to, width } if width == 2 * head => Some((x, at, to)),
            _ => None,
        };
        let (row, from, to) = halves(q.x)?;
        if (from, to) != (0, head) || halves(half)? != (row, head, 2 * head) {
            return None;
        }
        inner.extend([q.x, row]);
        let (x, wq) = self.own_matrix(row)?;
        let k = self.turned(a.k, head, &mut inner)?;
        let ((kx, wk), (vx, wv)) = (self.own_matrix(k.x)?, self.own_matrix(a.v)?);
        inner.push(k.x);
        // The score's.
        let chooser = self.f.size[c.k];
        if chooser * c.heads != self.f.size[c.q] {
            return None;
        }
        let iq = self.turned(c.q, chooser, &mut inner)?;
        let ik = self.turned(c.k, chooser, &mut inner)?;
        let sum = self.times(ik.x, 1.0 / c.every as f32)?;
        let Op::Sum {
            x: last_ones,
            width,
        } = *self.op(sum)
        else {
            return None;
        };
        let Op::Recent { x: raw, n } = *self.op(last_ones) else {
            return None;
        };
        inner.extend([ik.x, sum, last_ones]);
        let (qw, kw) = (
            self.rows_of(iq.x, x, &mut inner)?,
            self.rows_of(raw, x, &mut inner)?,
        );
        let all = [&q, &k, &iq, &ik];
        let alike = all
            .iter()
            .all(|t| (t.eps, t.dims, t.freq) == (q.eps, q.dims, q.freq));
        let offsets = all.map(|t| t.offset) == [0, 0, 0, 1 - c.every as i64];
        let widths = (width, n) == (c.every, c.every) && self.f.size[x] == self.f.size[last];
        inner.sort_unstable();
        inner.dedup();
        let fits = alike && offsets && widths && (kx, vx) == (x, x) && self.closed(&inner, last);
        fits.then_some(Found {
            last,
            x,
            main: [wq, wk, wv, out],
            norms: all.map(|t| t.norm),
            q: qw,
            k: kw,
            freq: q.freq,
            eps: q.eps,
            kind: Kind {
                dims: q.dims,
                heads: a.heads,
                stored: a.stored,
                head,
                choosers: c.heads,
                chooser,
                largest: c.largest,
                every: c.every,
            },
            inner,
        })
    }

    /// Puts such attention into `all`, if every attention of the form is of one kind.
    pub(super) fn sparse(&self, all: &mut Fused) {
        let attends = self.f.ops.iter().enumerate().filter_map(|(at, o)| match o {
            Op::Attention(a) => Some((at, a)),
            _ => None,
        });
        let Some(found) = (attends.map(|(at, a)| self.chooses(at, a))).collect::<Option<Vec<_>>>()
        else {
            return;
        };
        let Some((kind, freq, eps)) = found.first().map(|f| (f.kind, f.freq, f.eps)) else {
            return;
        };
        let alike = |f: &Found| (f.kind, f.freq, f.eps) == (kind, freq, eps);
        let base = match freq {
            Turn::Known(freq) => base_of(&self.f.freqs[freq]),
            Turn::Made(_) => None,
        };
        let Some(base) = base.filter(|_| found.iter().all(alike)) else {
            return;
        };
        // The norms of the streams' mixers and these have one number between them.
        if all.streams.is_some() && all.eps != eps {
            return;
        }
        all.eps = eps;
        let mut ratios = vec![0; self.f.layers.len()];
        for f in found {
            let il = self.f.layer_of(f.last).expect("a part of a layer");
            ratios[il] = kind.every as u32;
            let named = |what: &str| format!("blk.{il}.{what}.weight");
            let names = ["attn_q", "attn_k", "attn_v", "attn_output"];
            for (w, what) in f.main.into_iter().zip(names) {
                all.names.insert(Num::Weight(w), named(what));
            }
            let names = [
                "attn_q_norm",
                "attn_k_norm",
                "indexer.q_norm",
                "indexer.k_norm",
            ];
            for (n, what) in f.norms.into_iter().zip(names) {
                all.names.insert(n, named(what));
            }
            for ((w, rows), what) in [(f.q, "indexer.q_proj"), (f.k, "indexer.k_proj")] {
                match rows {
                    None => {
                        all.names.insert(Num::Weight(w), named(what));
                    }
                    Some(r) => {
                        all.part_names.insert((w, r.start, r.end), named(what));
                        all.parts.entry(w).or_default().push(r);
                    }
                }
            }
            all.beside
                .push(f.main[..3].iter().map(|&w| Num::Weight(w)).collect());
            all.inner.extend(f.inner);
            all.attends.insert(f.last, f.x);
        }
        all.sparse = Some(Sparse {
            params: QsaParams {
                n_head: kind.choosers as i64,
                head_dim: kind.chooser as i64,
                top_k: kind.largest * kind.every,
                kpool: kind.every,
                ratios,
                head: usize::MAX,
            },
            dims: kind.dims,
            base,
            heads: kind.heads,
            stored: kind.stored,
            head: kind.head,
        });
    }
}

impl Form {
    /// Whether layer `il`'s attention is such a group's.
    pub fn sparse_layer(&self, il: usize) -> bool {
        let s = self.fused.sparse.as_ref();
        s.is_some_and(|s| s.params.layer(il))
    }

    /// The inputs of a step such attention has per group of texts, the first ones there.
    pub(super) fn sparse_inputs(&self) -> usize {
        let s = self.fused.sparse.as_ref();
        s.map_or(0, |_| QsaParams::INPUTS)
    }
}
