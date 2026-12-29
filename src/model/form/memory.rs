//! Rows of a table looked up at places made from the last tokens' ids, added to the residual
//! streams: a matrix makes a key per stream of them and one a value for all, the key's product
//! with the stream says how much of the value a stream gets, and a short convolution over tokens
//! some steps apart adds what the last ones got. A form has it as two dozen parts; here they are
//! found by their shape alone and computed as another architecture's per-layer embedding is
//! ([`Model::ple`], [`crate::model::qwen4::PleParams`]): the host gathers the next step's rows
//! while a step computes, and a prompt step runs all behind the two matrices in two kernels.
//!
//! [`Model::ple`]: crate::model::core::Model

use super::fuse::{Find, Fused};
use super::parts::{Act, Fit, Form, Num, Op, Two, Val};
use super::streams::Made;
use crate::ggml::types;
use crate::model::core::{Model, ModelError, Pass};
use crate::model::qwen4::PleParams;

#[derive(Debug, Clone, PartialEq)]
pub struct Memory {
    pub params: PleParams,
    /// The part that adds it to the streams `res`.
    pub last: Val,
    pub res: Val,
    /// The convolution: what it keeps of the last tokens is the engine's per-token state.
    pub conv: Val,
    /// Its weights: they load as rows of its length, one per number of the streams.
    pub taps: usize,
}

/// The least a root is taken of.
const LEAST: f32 = 1e-6;

impl Find<'_> {
    /// `at` = blocks of `width`, each over its root mean square, times weights of their own.
    fn scaled_norm(&self, at: Val, width: usize, inner: &mut Vec<Val>) -> Option<(Val, Num, f32)> {
        let Op::Fixed {
            how: Two::Mul,
            x: normed,
            y,
            fit: Fit::Tile,
        } = *self.op(at)
        else {
            return None;
        };
        let Op::Norm {
            x,
            width: w,
            eps,
            center: false,
        } = *self.op(normed)
        else {
            return None;
        };
        inner.extend([at, normed]);
        let fits = w == width && self.f.count(y) == self.f.size[at] && self.once(y);
        fits.then_some((x, y, eps))
    }

    /// The two values a sum adds, either way round.
    fn terms(&self, at: Val) -> Option<[(Val, Val); 2]> {
        match *self.op(at) {
            Op::Pair {
                how: Two::Add,
                a,
                b,
                fit: Fit::Tile,
            } if self.f.size[a] == self.f.size[b] => Some([(a, b), (b, a)]),
            _ => None,
        }
    }

    /// `at` = `sign(s) · sqrt(max(|s|, LEAST))`: `s`.
    fn signed_root(&self, at: Val, inner: &mut Vec<Val>) -> Option<Val> {
        self.factors(at)?.into_iter().find_map(|(root, sign)| {
            let s = self.acts(sign, Act::Sign)?;
            let clamped = self.acts(root, Act::Sqrt)?;
            let Op::Clamp { x: size, min, max } = *self.op(clamped) else {
                return None;
            };
            let fits = self.acts(size, Act::Abs)? == s && min == LEAST && max == f32::INFINITY;
            inner.extend([at, root, sign, clamped, size]);
            fits.then_some(s)
        })
    }

    /// Puts it into `all`, if the form has streams, one such block and no other look-up by hash.
    pub(super) fn memory(&self, all: &mut Fused) {
        let ops = 0..self.f.ops.len();
        let hashes = ops.clone().filter(|&at| matches!(self.op(at), Op::Hash(_)));
        let ([table], 1, Some(streams)) = (&self.f.in_ram[..], hashes.count(), all.streams) else {
            return;
        };
        let (n, width) = (streams.n as usize, self.f.size[self.f.embed]);
        let Some(Op::Hash(hash)) = table.hash.map(|h| self.op(h)) else {
            return;
        };
        // Its places as one list of factors: rows of two tokens first, then of three, ..
        let heads = hash.times.len() / hash.n.saturating_sub(1).max(1);
        let Some(times) = hash.times.last().filter(|_| hash.n > 1) else {
            return;
        };
        let own = |i: usize| i / heads.max(1) + 2;
        let one_list = heads * (hash.n - 1) == hash.times.len()
            && (hash.times.iter().enumerate()).all(|(i, t)| {
                let all = t.iter().zip(times).enumerate();
                t.len() == hash.n
                    && all
                        .into_iter()
                        .all(|(k, (&t, &all))| t == if k < own(i) { all } else { 0 })
            });
        // No product of 64 bits with a sign.
        let most = i64::MAX / self.f.vocab().max(1) as i64;
        let plain = (times.iter()).all(|&t| (0..=most).contains(&t));
        let small =
            |v: &[i64]| -> Option<Vec<u32>> { v.iter().map(|&x| u32::try_from(x).ok()).collect() };
        let (Some(offsets), Some(sizes), Ok(end)) = (
            small(&hash.plus),
            small(&hash.modulo),
            u32::try_from(hash.end),
        ) else {
            return;
        };
        if !one_list || !plain {
            return;
        }
        let find = |at: Val| {
            let mut inner = vec![table.hash?, table.at];
            let (res, more) = self.terms(at)?.into_iter().find(|t| {
                let gets = self.terms(t.1).is_some_and(|t| {
                    t.iter()
                        .any(|&(_, late)| self.acts(late, Act::Silu).is_some())
                });
                gets && self.f.size[t.0] == n * width
            })?;
            let (gated, late, conv) = (self.terms(more)?.into_iter())
                .find_map(|(g, l)| Some((g, l, self.acts(l, Act::Silu)?)))?;
            let Op::ShortConv {
                x: seen,
                w: taps,
                n: length,
                step,
            } = *self.op(conv)
            else {
                return None;
            };
            inner.extend([more, gated, late, conv]);
            let (from, norm_conv, e0) = self.scaled_norm(seen, width, &mut inner)?;
            let Op::Pair {
                how: Two::Mul,
                a: rows,
                b: gate,
                fit: Fit::Stand(w),
            } = *self.op(gated)
            else {
                return None;
            };
            let Op::Repeat { x: value, n: times } = *self.op(rows) else {
                return None;
            };
            let s = self.signed_root(self.acts(gate, Act::Sigmoid)?, &mut inner)?;
            let sum = self.times(s, 1.0 / (width as f32).sqrt())?;
            let Op::Sum {
                x: product,
                width: v,
            } = *self.op(sum)
            else {
                return None;
            };
            inner.extend([rows, gate, value, s, sum, product]);
            let (key, query) = (self.factors(product)?.into_iter()).find(|&(_, q)| {
                let of = self.scaled_norm(q, width, &mut Vec::new());
                of.is_some_and(|(x, ..)| x == res)
            })?;
            let (_, norm_query, e1) = self.scaled_norm(query, width, &mut inner)?;
            let (key, norm_key, e2) = self.scaled_norm(key, width, &mut inner)?;
            let ((k_of, k), (v_of, v_w)) = (self.own_matrix(key)?, self.own_matrix(value)?);
            inner.push(key);
            let fits = (from, w, v, times) == (gated, width, width, n)
                && step == hash.n
                && (k_of, v_of) == (table.at, table.at)
                && [e0, e1, e2].iter().all(|&e| e == all.eps)
                && ![k, v_w].iter().any(|w| self.f.files.scaled.contains(w))
                && self.once(Num::Weight(taps))
                && self.closed(&inner, at);
            let names = [
                (Num::Weight(k), "ple_key"),
                (Num::Weight(v_w), "ple_value"),
                (norm_key, "ple_norm_key"),
                (norm_query, "ple_norm_query"),
                (norm_conv, "ple_norm_conv"),
                (Num::Weight(taps), "ple_conv1d"),
            ];
            fits.then_some((res, conv, (taps, length), names, inner))
        };
        let Some((last, (res, conv, (taps, length), names, inner))) =
            ops.into_iter().find_map(|at| Some((at, find(at)?)))
        else {
            return;
        };
        let il = self.f.layer_of(last).expect("a part of a layer");
        for (n, what) in names {
            all.names.insert(n, format!("blk.{il}.{what}.weight"));
        }
        let files = self.f.files.tables.get(&table.w);
        let table_type = files.map(|&(ty, _)| ty as crate::ggml::ffi::ggml_type);
        all.inner.extend(inner);
        all.memory = Some(Memory {
            params: PleParams {
                layer: il,
                ngram: hash.n,
                heads_per_ngram: heads,
                conv_kernel: length as i64,
                eos: end,
                head_dim: table.row as i64,
                multipliers: times.iter().map(|&t| t as u64).collect(),
                offsets,
                vocab_sizes: sizes,
                blocks: None,
                fp8_scale: (table_type == Some(types::I8))
                    .then(|| files.and_then(|f| f.1).unwrap_or(1.0)),
                table_type,
            },
            last,
            res,
            conv,
            taps,
        });
    }
}

impl Form {
    /// The streams `x.last`: the table's rows added to `x.res`.
    pub(super) fn remember<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        x: &Memory,
        made: &mut Made<'a>,
    ) -> Result<(), ModelError> {
        super::no_drafts(pass)?;
        let res = self.settled(m, pass, x.res, made);
        let y = m.ple(pass, x.params.layer, res)?;
        self.streamed(m, pass, x.last, y, made);
        Ok(())
    }
}
