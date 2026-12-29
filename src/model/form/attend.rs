//! Attention whose scores are more than the product of queries and keys ([`Attention::special`]):
//! slopes, a sink, a choice of tokens or of groups of them by a score of its own, a second list
//! with an entry for every group ([`Also`]); and the logarithm of the sum of the
//! exponentials of the scores ([`super::parts::Op::Mass`]). It gathers the cache as
//! [`Model::window_attend`] does without the paged kernels and computes the scores in ggml's own
//! ops. Every step computes all of them, over the whole text: no fused kernel does this.

use crate::ggml::ffi::ggml_prec_GGML_PREC_F32 as F32_SUMS;
use crate::ggml::{Context, Tensor, types};
use crate::model::core::{AttnInputs, Model, ModelError, Pass, gather_mask};

use super::parts::{Also, Form, Num, Sink};

/// One attention's rows of this pass, each `[numbers, tokens]`.
pub(super) struct Rows<'a> {
    pub q: Tensor<'a>,
    pub sink: Option<Tensor<'a>>,
    /// The choice's query and weights.
    pub choose: Option<(Tensor<'a>, Option<Tensor<'a>>)>,
}

/// What it gives: the heads' rows `[head × heads, tokens]`, and with `mass` the scores'
/// `[heads, tokens]`.
pub(super) type Attended<'a> = (Tensor<'a>, Option<Tensor<'a>>);

/// Tokens (`tokens` of each of `seqs` texts) of one group of the pass over `keys` cached ones.
#[derive(Clone, Copy)]
struct Group {
    first: usize,
    tokens: i64,
    seqs: i64,
    keys: i64,
}

impl Group {
    /// The group's rows of `x` (`[a × b, all tokens]`) as `[a, b, tokens, seqs]`, rows and tokens
    /// exchanged: `[a, tokens, b, seqs]`.
    fn of<'a>(&self, ctx: &'a Context, x: Tensor<'a>, a: i64, b: i64) -> Tensor<'a> {
        let (row, es) = (x.nb()[1], x.element_size());
        let x = ctx.view_4d(
            x,
            [a, b, self.tokens, self.seqs],
            [a as usize * es, row, row * self.tokens as usize],
            self.first * row,
        );
        ctx.permute(x, [0, 2, 1, 3])
    }

    /// Minus infinity for the keys more than `n - 1` tokens before each of the group's tokens. Key
    /// `i` is the text's token `i`.
    fn last<'a>(&self, pass: &Pass<'a>, n: usize) -> Tensor<'a> {
        let ctx = pass.ctx;
        let pos = ctx.view_1d(pass.pos, self.tokens * self.seqs, self.first * 4);
        let pos = ctx.cast(pos, types::F32);
        let pos = ctx.reshape_4d(pos, [1, self.tokens, 1, self.seqs]);
        let key = ctx.repeat_4d(
            ctx.arange(0.0, self.keys as f32, 1.0),
            [self.keys, self.tokens, 1, self.seqs],
        );
        let left = ctx.scale_bias(ctx.sub(key, pos), 1.0, n as f32);
        ctx.log(ctx.step(left))
    }
}

/// Adds minus infinity to all numbers of `x`'s rows but the `n` largest of `by`'s. Both
/// `[keys, rows, 1, seqs]`.
fn only_largest<'a>(ctx: &'a Context, x: Tensor<'a>, by: Tensor<'a>, n: i64) -> Tensor<'a> {
    let [keys, rows, _, seqs] = by.ne();
    if keys <= n {
        return x;
    }
    let by = ctx.reshape_2d(by, keys, rows * seqs);
    let ids = ctx.argsort_top_k(by, n as i32);
    let away = ctx.fill(ctx.reshape_3d(by, 1, keys, rows * seqs), f32::NEG_INFINITY);
    let kept = ctx.view_3d(by, [1, n, rows * seqs], [by.element_size(), by.nb()[1]], 0);
    let kept = ctx.fill(ctx.cont(kept), 0.0);
    let mask = ctx.set_rows(away, kept, ids);
    ctx.add(x, ctx.reshape_4d(mask, [keys, rows, 1, seqs]))
}

/// Of `x` (`[keys, rows, 1, seqs]`) what it has at the last token of every group of `every`:
/// `[groups, rows, 1, seqs]`.
fn ends<'a>(ctx: &'a Context, x: Tensor<'a>, every: usize) -> Tensor<'a> {
    let ([keys, rows, _, seqs], nb) = (x.ne(), x.nb());
    let n = keys / every as i64;
    let nb = [every * nb[0], nb[1], nb[3]];
    let x = ctx.view_4d(x, [1, n, rows, seqs], nb, (every - 1) * x.element_size());
    ctx.reshape_4d(ctx.cont(x), [n, rows, 1, seqs])
}

/// 1 for the `n` largest numbers of each row of `by` (`[groups, rows, 1, seqs]`), else 0.
fn best<'a>(ctx: &'a Context, by: Tensor<'a>, n: i64) -> Tensor<'a> {
    let [keys, rows, _, seqs] = by.ne();
    if keys <= n {
        return ctx.fill(by, 1.0);
    }
    let by = ctx.reshape_2d(by, keys, rows * seqs);
    let ids = ctx.argsort_top_k(by, n as i32);
    let none = ctx.fill(ctx.reshape_3d(by, 1, keys, rows * seqs), 0.0);
    let ones = ctx.view_3d(by, [1, n, rows * seqs], [by.element_size(), by.nb()[1]], 0);
    let ones = ctx.fill(ctx.cont(ones), 1.0);
    ctx.reshape_4d(ctx.set_rows(none, ones, ids), [keys, rows, 1, seqs])
}

/// Every group's number for each of its `every` tokens, `other` for those behind the last whole
/// group: `[groups, rows, 1, seqs]` to `[keys, rows, 1, seqs]`.
fn each_token<'a>(
    ctx: &'a Context,
    x: Tensor<'a>,
    every: usize,
    keys: i64,
    other: f32,
) -> Tensor<'a> {
    let ([n, rows, _, seqs], every) = (x.ne(), every as i64);
    let x = ctx.reshape_4d(x, [1, n, rows, seqs]);
    let x = ctx.repeat_4d(x, [every, n, rows, seqs]);
    let x = ctx.reshape_4d(x, [every * n, rows, 1, seqs]);
    match (keys - every * n) as i32 {
        0 => x,
        more => {
            let x = ctx.pad(ctx.scale_bias(x, 1.0, -other), [more, 0, 0, 0]);
            ctx.scale_bias(x, 1.0, other)
        }
    }
}

/// The logarithm of the sum of the exponentials of every row of `x`: the largest number less the
/// logarithm of its share in the softmax.
fn mass<'a>(ctx: &'a Context, x: Tensor<'a>) -> Tensor<'a> {
    let [n, a, b, c] = x.ne();
    let x = ctx.reshape_2d(x, n, a * b * c);
    let at = ctx.reshape_2d(ctx.argmax(x), 1, a * b * c);
    let largest = |x| ctx.get_rows(ctx.reshape_3d(x, 1, n, a * b * c), at);
    let r = ctx.sub(largest(x), ctx.log(largest(ctx.soft_max(x))));
    ctx.reshape_3d(r, a, b, c)
}

impl Form {
    /// `rows` over the cache of layer `il`, this step's keys and values already in it.
    pub(super) fn attend<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        rows: Rows<'a>,
        with_mass: bool,
    ) -> Result<Attended<'a>, ModelError> {
        let ctx = pass.ctx;
        let a = self.attends(il).expect("a layer that attends");
        let (mut outs, mut masses) = (Vec::new(), Vec::new());
        for (gi, (first, sh)) in pass.groups().enumerate() {
            let seqs = sh.n_seqs as i64;
            let AttnInputs::Gather {
                mask,
                blocks,
                ring,
                swa,
            } = pass.attn[gi]
            else {
                return Err(ModelError::Unsupported(
                    "--attention paged with attention that has sinks, slopes, a choice of tokens \
                     or a second list"
                        .into(),
                ));
            };
            let (mask, blocks) = match (ring, swa) {
                (Some(r), Some(w)) if pass.kv.is_ring(il) => (w, r),
                _ => (gather_mask(ctx, mask, seqs, a.slides() > 0), blocks),
            };
            let g = Group {
                first: first as usize,
                tokens: sh.n_tok as i64,
                seqs,
                keys: mask.ne()[0],
            };
            let (k, v) = pass.kv.read(ctx, il, blocks, g.keys, seqs);
            let near = match a.window {
                n if n > a.slides() => ctx.add(mask, g.last(pass, n)),
                _ => mask,
            };
            let (o, s) = self.heads(m, ctx, il, g, (k, v), (mask, near), &rows, with_mass)?;
            outs.push(o);
            masses.extend(s);
        }
        let masses = (!masses.is_empty()).then(|| m.concat_cols(ctx, masses));
        Ok((m.concat_cols(ctx, outs), masses))
    }

    /// One group: `k` `[head, stored heads, keys, seqs]`, `v` `[keys, head, stored heads, seqs]`.
    /// `mask` hides what is not there yet, `near` also what the queries do not see any more.
    #[allow(clippy::too_many_arguments)]
    fn heads<'a>(
        &self,
        m: &'a Model,
        ctx: &'a Context,
        il: usize,
        g: Group,
        (k, v): (Tensor<'a>, Tensor<'a>),
        (mask, near): (Tensor<'a>, Tensor<'a>),
        rows: &Rows<'a>,
        with_mass: bool,
    ) -> Result<Attended<'a>, ModelError> {
        let a = self.attends(il).expect("a layer that attends");
        let cache = self.cache(il);
        let (head, heads) = (cache.head as i64, a.heads as i64);
        let (stored, knb, vnb) = (cache.stored as i64, k.nb(), v.nb());
        let own = ctx.view_4d(
            k,
            [head, stored, g.keys, g.seqs],
            [knb[1], knb[2], knb[3]],
            0,
        );
        let q = g.of(ctx, rows.q, head, heads);
        let s = ctx.mul_mat(ctx.permute(own, [0, 2, 1, 3]), q);
        ctx.prec_set_acc(s, F32_SUMS);
        let mut s = ctx.add(ctx.scale(s, a.scale), near);
        if let Some(slope) = a.slope {
            // The distance from the last key: the same for all of a token's scores as its own
            // distances, as far as the softmax goes.
            let far = ctx.reshape_2d(ctx.arange(-(g.keys as f32), 0.0, 1.0), 1, g.keys);
            let slope = ctx.reshape_2d(m.w(&self.name_in(slope, il))?, 1, heads);
            let far = ctx.mul_mat(far, slope);
            s = ctx.add(s, ctx.reshape_4d(far, [g.keys, 1, heads, 1]));
        }
        // Of the second list: 0 for the entries that are there and chosen, else minus infinity.
        // None yet where no group fits what is cached.
        let some = |every: usize| g.keys >= every as i64;
        let list = a.also.as_ref().filter(|l| some(l.every));
        let mut entries = list.map(|l| ends(ctx, mask, l.every));
        if let Some(c) = &a.choose
            && !some(c.every)
        {
            if !c.listed && !c.rest {
                s = ctx.fill(s, f32::NEG_INFINITY);
            }
        } else if let (Some(c), Some((q, weight))) = (&a.choose, rows.choose) {
            let n = q.ne()[0] / c.heads as i64;
            // The key fills the heads behind the stored ones.
            let (every, groups) = (c.every, g.keys / c.every as i64);
            let key = ctx.view_4d(
                k,
                [n, 1, groups, g.seqs],
                [every * knb[2], every * knb[2], knb[3]],
                (cache.stored + cache.also) * knb[1] + (every - 1) * knb[2],
            );
            let q = g.of(ctx, q, n, c.heads as i64);
            let near = ctx.mul_mat(ctx.permute(key, [0, 2, 1, 3]), q);
            ctx.prec_set_acc(near, F32_SUMS);
            let mut near = ctx.relu(ctx.scale(near, c.scale));
            if let Some(w) = weight {
                near = ctx.mul(near, ctx.cont(g.of(ctx, w, 1, c.heads as i64)));
            }
            let near = ctx.sum_rows(ctx.cont(ctx.permute(near, [1, 2, 0, 3])));
            let near = ctx.reshape_4d(near, [groups, g.tokens, 1, g.seqs]);
            let most = c.largest as i64;
            if every == 1 {
                s = only_largest(ctx, s, ctx.add(near, mask), most);
            } else {
                let there = ends(ctx, mask, every);
                let full = ctx.step(ctx.scale_bias(there, 1.0, 1.0));
                let chosen = ctx.mul(best(ctx, ctx.add(near, there), most), full);
                if c.listed {
                    entries = Some(ctx.log(chosen));
                } else {
                    let rest = f32::from(u8::from(c.rest));
                    let seen = match c.rest {
                        true => ctx.add(chosen, ctx.scale_bias(full, -1.0, 1.0)),
                        false => chosen,
                    };
                    s = ctx.add(s, ctx.log(each_token(ctx, seen, every, g.keys, rest)));
                }
            }
        }
        let list = list.zip(entries);
        if let Some((l, there)) = list {
            let far = ctx.scale(ctx.mul_mat(self.listed_keys(ctx, il, l, g, k), q), a.scale);
            s = ctx.concat(s, ctx.add(far, there), 0);
        }
        let total = with_mass.then(|| {
            let t = mass(ctx, s); // [tokens, heads, seqs]
            let t = ctx.cont(ctx.permute(t, [1, 0, 2, 3]));
            ctx.reshape_2d(t, heads, g.tokens * g.seqs)
        });
        let part = |x: Tensor<'a>, from: i64, to: i64| {
            let (nb, ne) = (x.nb(), [to - from, g.tokens, heads, g.seqs]);
            let at = from as usize * nb[0];
            ctx.cont(ctx.view_4d(x, ne, [nb[1], nb[2], nb[3]], at))
        };
        let share = match a.sink {
            None => ctx.soft_max(s),
            Some(sink) => {
                let one = match (sink, rows.sink) {
                    (Sink::Row(_), Some(x)) => ctx.cont(g.of(ctx, x, 1, heads)),
                    (Sink::Fixed(n), _) => {
                        let x = ctx.reshape_4d(m.w(&self.name_in(n, il))?, [1, 1, heads, 1]);
                        ctx.repeat_4d(x, [1, g.tokens, heads, g.seqs])
                    }
                    _ => unreachable!("a sink's row is made before its attention"),
                };
                let all = ctx.soft_max(ctx.concat(s, one, 0));
                part(all, 0, all.ne()[0] - 1)
            }
        };
        let own = ctx.view_4d(
            v,
            [g.keys, head, stored, g.seqs],
            [vnb[1], vnb[2], vnb[3]],
            0,
        );
        let o = match list {
            None => ctx.mul_mat(own, share),
            Some((l, _)) => {
                let groups = g.keys / l.every as i64;
                let far = ctx.view_4d(
                    v,
                    [1, groups, head * stored, g.seqs],
                    [l.every * vnb[0], vnb[1], vnb[3]],
                    cache.stored * vnb[2] + (l.every - 1) * vnb[0],
                );
                let far = ctx.reshape_4d(ctx.cont(far), [groups, head, stored, g.seqs]);
                let near = ctx.mul_mat(own, part(share, 0, g.keys));
                ctx.add(near, ctx.mul_mat(far, part(share, g.keys, g.keys + groups)))
            }
        };
        let o = ctx.permute(o, [0, 2, 1, 3]);
        Ok((ctx.cont_2d(o, head * heads, g.tokens * g.seqs), total))
    }

    /// The keys of layer `il`'s second list, `[head, groups, stored heads, seqs]`: in the heads
    /// behind the first one's, at every group's last token.
    fn listed_keys<'a>(
        &self,
        ctx: &'a Context,
        il: usize,
        l: &Also,
        g: Group,
        k: Tensor<'a>,
    ) -> Tensor<'a> {
        let (c, nb) = (self.cache(il), k.nb());
        let ne = [
            c.head as i64,
            c.stored as i64,
            g.keys / l.every as i64,
            g.seqs,
        ];
        let at = c.stored * nb[1] + (l.every - 1) * nb[2];
        let k = ctx.view_4d(k, ne, [nb[1], l.every * nb[2], nb[3]], at);
        ctx.permute(k, [0, 2, 1, 3])
    }

    /// Whether layer `il`'s scores are computed here rather than by the shared attention.
    pub(super) fn attends_itself(&self, il: usize) -> bool {
        let own = |a: &super::parts::Attention| a.special() || self.has_mass(il);
        !self.sparse_layer(il) && self.attends(il).is_some_and(own)
    }

    pub(super) fn has_mass(&self, il: usize) -> bool {
        let at = self.mixers[il];
        (self.ops.iter()).any(|o| matches!(o, super::parts::Op::Mass { of } if *of == at))
    }

    /// The numbers of the form that load as tensors.
    pub(crate) fn tensors(&self) -> std::collections::BTreeSet<Num> {
        self.ops.iter().flat_map(|o| o.numbers()).collect()
    }
}
