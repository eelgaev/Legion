//! Parts that carry numbers of a sequence from token to token beside attention's keys and values:
//! the last inputs of a short convolution, decaying sums, tables that learn by a delta rule. Each
//! has a tensor of its own in the state pool ([`Arch::own_states`]), zeros where a text starts,
//! which a step reads and leaves as its last token made it. A sequence's slot is cleared, saved
//! and copied with them all, so slots are reused, prefixes resumed and prompts read in pieces as
//! with any recurrent layer.
//!
//! [`Arch::own_states`]: crate::model::core::Arch::own_states

use super::streams::Made;

use super::fuse::Learn;
use super::parts::{Act, Delta, Form, Num, Op, Scan, Val};
use super::whole;
use crate::ggml::Tensor;
use crate::model::core::{GroupShape, Model, ModelError, Pass, cols, fused, gdn, l2_norm};

/// `ggml_ssm_conv` on CUDA takes multiples of this many channels, and these lengths.
const CONV_CHANNELS: i64 = 128;
const CONV_LENGTHS: [i64; 5] = [3, 4, 5, 9, 15];

/// The widths `ggml_gated_delta_net` has a CUDA kernel for.
const DELTA_WIDTHS: [usize; 4] = [16, 32, 64, 128];

/// The table a delta rule runs in: square, `(side, pieces)`. Values wider than the side are
/// learned in pieces, which know nothing of each other; what is narrower ends in zeros.
pub(super) fn delta_table(keys: usize, width: usize) -> Option<(usize, usize)> {
    let side = DELTA_WIDTHS.into_iter().find(|&s| s >= keys)?;
    Some((side, width.div_ceil(side)))
}

/// What a step that checks drafts is refused with.
pub(super) const NO_DRAFTS: &str = "drafts for a model that carries numbers from token to token";

impl Form {
    /// What part `at` carries, per sequence.
    pub(super) fn carries(&self, at: Val) -> Option<[i64; 3]> {
        match &self.ops[at] {
            _ if self.fused.kept.contains(&at) => None,
            Op::Recent { .. } if self.fused.inner.contains(&at) => None,
            Op::Recent { x, n } => Some([*n as i64 - 1, self.size[*x] as i64, 1]),
            Op::ShortConv { .. } if self.fused.memory.as_ref().is_some_and(|m| m.conv == at) => {
                None
            }
            Op::ShortConv { x, n, step, .. } => {
                Some([((n - 1) * step) as i64, self.size[*x] as i64, 1])
            }
            Op::Scan(s) => Some([s.depth as i64, s.width as i64, s.heads as i64]),
            Op::Delta(d) => {
                let (side, pieces) = delta_table(d.keys, d.width).expect("checked when read");
                Some([side as i64, side as i64, (pieces * d.heads) as i64])
            }
            _ => None,
        }
    }

    /// Whether some part carries numbers of a sequence from token to token.
    pub fn carries_any(&self) -> bool {
        self.states.iter().any(|s| !s.is_empty()) || !self.fused.rules.is_empty()
    }

    /// Whether some part's scan may run in `ggml_ssm_scan`, which reads its slots by their ids.
    pub(super) fn scans(&self) -> bool {
        self.known.scans
    }

    /// Part `at` of layer `il`, one that carries numbers, over the values `made` so far.
    pub(super) fn carry<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        at: Val,
        made: &Made<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let nth = |at: Val| {
            let before = self.layers[il].start..at;
            before.filter(|&o| self.carries(o).is_some()).count()
        };
        let learn = self.fused.learns.get(&at);
        let mut out = Vec::new();
        for (off, sh) in pass.groups() {
            if sh.verify {
                return Err(ModelError::Unsupported(NO_DRAFTS.into()));
            }
            let slots = |at: Val| (pass.rec).own_slots(pass.ctx, il, nth(at), sh.slot, sh.n_seqs);
            let state = slots(at);
            let g = Rows {
                form: self,
                il,
                m,
                pass,
                made,
                sh,
                off,
                state,
            };
            let y = match &self.ops[at] {
                &Op::Recent { x, n } => {
                    let t = g.recent(x, n as i64, 1);
                    pass.ctx.reshape_2d(t, self.size[at] as i64, t.ne()[2])
                }
                &Op::ShortConv { x, w, n, step } => g.short_conv(x, w, n as i64, step as i64)?,
                Op::Scan(s) => g.scan(s)?,
                Op::Delta(d) => match learn {
                    Some(l) => g.learn(l, d, slots(l.conv))?,
                    None => {
                        let rows = [d.q, d.k, d.v, d.beta, d.decay].map(|x| g.row(x));
                        g.delta(d, rows)
                    }
                },
                _ => unreachable!("a part that carries nothing"),
            };
            out.push(y);
        }
        Ok(m.concat_cols(pass.ctx, out))
    }
}

/// A group of a step's sequences: `n_seqs` texts, `n_tok` tokens of each, and what they carry.
struct Rows<'s, 'a> {
    form: &'s Form,
    il: usize,
    m: &'a Model,
    pass: &'s Pass<'a>,
    made: &'s Made<'a>,
    sh: &'s GroupShape,
    off: i64,
    state: Tensor<'a>,
}

impl<'a> Rows<'_, 'a> {
    fn tokens(&self) -> (i64, i64) {
        (self.sh.n_tok as i64, self.sh.n_seqs as i64)
    }

    /// The group's rows of `x`: `[numbers, tokens of all texts]`.
    fn row(&self, x: Val) -> Tensor<'a> {
        let (nt, ns) = self.tokens();
        let ctx = self.pass.ctx;
        cols(ctx, whole(ctx, self.made[&x]), self.off, nt * ns)
    }

    fn fixed(&self, n: Num) -> Result<Tensor<'a>, ModelError> {
        self.m.w(&self.form.name_in(n, self.il))
    }

    /// What the next step finds. In the graph at once: whatever reads the state as it was has to
    /// be before it, so nothing may read it but what `last` is made of.
    fn leave(&self, last: Tensor<'a>) {
        self.leave_in(last, self.state);
    }

    fn leave_in(&self, last: Tensor<'a>, state: Tensor<'a>) {
        let c = self.pass.ctx.cpy(last, state);
        self.pass.graph.borrow_mut().expand(c);
    }

    /// Every number of `x` along its text, the `n - 1` before the first token in front:
    /// `[n - 1 + tokens, numbers, texts]`; the last ones are left for the next step.
    fn along(&self, x: Val, n: i64) -> Tensor<'a> {
        let (ctx, (nt, ns)) = (self.pass.ctx, self.tokens());
        let size = self.form.size[x] as i64;
        let x = ctx.reshape_3d(self.row(x), size, nt, ns);
        let before = ctx.reshape_3d(self.state, n - 1, size, ns);
        let all = ctx.concat(before, ctx.cont(ctx.transpose(x)), 0);
        let nb = all.nb();
        let last = ctx.view_4d(
            all,
            [n - 1, size, 1, ns],
            [nb[1], nb[2], nb[2]],
            nt as usize * nb[0],
        );
        self.leave(last);
        all
    }

    /// Each number with its values at the last `n` tokens, or `n` of them `step` apart, the oldest
    /// first: `[n, numbers, tokens]`.
    fn recent(&self, x: Val, n: i64, step: i64) -> Tensor<'a> {
        let (ctx, (nt, ns)) = (self.pass.ctx, self.tokens());
        let all = self.along(x, (n - 1) * step + 1);
        let (nb, size) = (all.nb(), all.ne()[1]);
        // The text from each of its places on: the `i`-th has every token's `i`-th number.
        let from = (0..n as usize).map(|i| {
            let t = ctx.view_3d(
                all,
                [nt, size, ns],
                [nb[1], nb[2]],
                i * step as usize * nb[0],
            );
            ctx.reshape_4d(ctx.cont(t), [1, nt, size, ns])
        });
        let seen = from
            .reduce(|a, b| ctx.concat(a, b, 0))
            .expect("at least two tokens");
        let seen = ctx.cont(ctx.permute(seen, [0, 2, 1, 3]));
        ctx.reshape_3d(seen, n, size, nt * ns)
    }

    fn short_conv(&self, x: Val, w: usize, n: i64, step: i64) -> Result<Tensor<'a>, ModelError> {
        let (ctx, (nt, ns)) = (self.pass.ctx, self.tokens());
        let size = self.form.size[x] as i64;
        let mut w = ctx.reshape_2d(self.fixed(Num::Weight(w))?, n, size);
        if step > 1 || !CONV_LENGTHS.contains(&n) {
            let y = ctx.sum_rows(ctx.mul(self.recent(x, n, step), w));
            return Ok(ctx.reshape_2d(y, size, nt * ns));
        }
        let mut all = self.along(x, n);
        let more = (-size).rem_euclid(CONV_CHANNELS);
        if more > 0 {
            all = ctx.pad(all, [0, more as i32, 0, 0]);
            w = ctx.pad(w, [0, more as i32, 0, 0]);
        }
        let y = ctx.ssm_conv(all, w);
        if more == 0 {
            return Ok(ctx.reshape_2d(y, size, nt * ns));
        }
        let y = ctx.view_3d(y, [size, nt, ns], [y.nb()[1], y.nb()[2]], 0);
        Ok(ctx.cont_2d(y, size, nt * ns))
    }

    /// Per head, width and depth a sum that decays: `S = decay · S + u · b`, and `y` = the sum
    /// over the depth of `S · c`.
    fn scan(&self, s: &Scan) -> Result<Tensor<'a>, ModelError> {
        let ctx = self.pass.ctx;
        let rate = s.rate.map(|r| self.fixed(r)).transpose()?;
        if let (Some(rate), true, Ok(t)) = (rate, s.timed, s.time) {
            // The kernel makes the time step of what a softplus reads, as nearly every such model.
            if let (Op::Act(Act::Softplus, t), Some((b, c))) = (&self.form.ops[t], s.io)
                && self.kernel(s, rate.elements())
            {
                return Ok(self.ssm_scan(s, rate, *t, b, c));
            }
        }
        let (nt, ns) = self.tokens();
        let (heads, width, depth) = (s.heads as i64, s.width as i64, s.depth as i64);
        let (lanes, all) = (heads * width, nt * ns);
        let time = match s.time {
            Ok(t) => ctx.reshape_3d(self.row(t), 1, heads, all),
            Err(n) => ctx.reshape_3d(self.fixed(n)?, 1, heads, 1),
        };
        // `[1 or depth, heads, tokens]`.
        let decay = match rate {
            None => time,
            Some(r) => {
                let r = ctx.reshape_3d(r, r.elements() as i64 / heads, heads, 1);
                let to = [r.ne()[0], heads, time.ne()[2], 1];
                ctx.exp(ctx.mul(ctx.repeat_4d(time, to), r))
            }
        };
        let deep = decay.ne()[0];
        let decay = ctx.reshape_4d(decay, [deep, 1, heads, decay.ne()[2]]);
        let decay = ctx.repeat_4d(decay, [deep, width, heads, all]);
        let decay = ctx.reshape_4d(decay, [deep, lanes, nt, ns]);
        let mut u = ctx.reshape_3d(self.row(s.x), width, heads, all);
        if s.timed {
            u = ctx.mul(u, time);
        }
        // One of the groups' rows for every head and width: `[depth, lanes, tokens, texts]`.
        let grouped = |x: Val| {
            let g = s.groups as i64;
            let x = ctx.reshape_4d(self.row(x), [depth, 1, g, all]);
            ctx.reshape_4d(
                ctx.repeat_4d(x, [depth, lanes / g, g, all]),
                [depth, lanes, nt, ns],
            )
        };
        let u = ctx.reshape_4d(u, [1, lanes, nt, ns]);
        let u = match s.io {
            Some((b, _)) => ctx.mul(grouped(b), u),
            None => u,
        };
        let before = ctx.reshape_4d(self.state, [depth, lanes, 1, ns]);
        let sums = self.decaying(before, whole(ctx, decay), whole(ctx, u));
        let y = match s.io {
            Some((_, c)) => ctx.sum_rows(ctx.mul(sums, grouped(c))),
            None => sums,
        };
        Ok(ctx.reshape_2d(y, lanes, all))
    }

    /// `S[t] = decay[t] · S[t - 1] + u[t]` for all tokens, by doubling: after `i` rounds each
    /// token has the sum over the `2^i` before it. Only sums and products, none divided, so it is
    /// as exact as one token after the other. Tokens in dim 2.
    fn decaying(&self, before: Tensor<'a>, decay: Tensor<'a>, u: Tensor<'a>) -> Tensor<'a> {
        let ctx = self.pass.ctx;
        let nt = u.ne()[2];
        let part = |x: Tensor<'a>, from: i64, to: i64| {
            let ([a, b, _, d], nb) = (x.ne(), x.nb());
            let ne = [a, b, to - from, d];
            ctx.view_4d(x, ne, [nb[1], nb[2], nb[3]], from as usize * nb[2])
        };
        if nt == 1 {
            let now = ctx.add(ctx.mul(before, decay), u);
            self.leave(ctx.reshape_4d(now, self.state.ne()));
            return now;
        }
        // The state before the first token counts as one, whose sum is whole from the start.
        let (mut sums, n) = (ctx.concat(before, u, 2), nt + 1);
        // Of the tokens from `have` on: the decay over the `have` last ones.
        let (mut over, mut have) = (decay, 1);
        while have < n {
            let more = ctx.mul(part(sums, 0, n - have), over);
            let more = ctx.add(more, part(sums, have, n));
            sums = ctx.concat(ctx.cont(part(sums, 0, have)), more, 2);
            if 2 * have < n {
                let k = over.ne()[2];
                over = ctx.mul(part(over, have, k), part(over, 0, k - have));
            }
            have *= 2;
        }
        let last = ctx.cont(part(sums, nt, n));
        self.leave(ctx.reshape_4d(last, self.state.ne()));
        ctx.cont(part(sums, 1, n))
    }

    /// Whether `ggml_ssm_scan` computes `s`, whose rates are `rates` numbers: any on the CPU,
    /// two shapes on CUDA.
    fn kernel(&self, s: &Scan, rates: usize) -> bool {
        if self.pass.rec.is_host() {
            return true;
        }
        if rates == s.heads && s.depth > 1 {
            matches!(s.depth, 96 | 128 | 256) && s.width.is_multiple_of(16)
        } else {
            s.depth == 16 && s.width == 1 && s.groups == 1 && s.heads.is_multiple_of(128)
        }
    }

    fn ssm_scan(&self, s: &Scan, rate: Tensor<'a>, t: Val, b: Val, c: Val) -> Tensor<'a> {
        let (ctx, (nt, ns)) = (self.pass.ctx, self.tokens());
        let (heads, width) = (s.heads as i64, s.width as i64);
        let shaped = |x: Val, a: i64, b: i64| ctx.reshape_4d(self.row(x), [a, b, nt, ns]);
        let grouped = |x: Val| shaped(x, s.depth as i64, s.groups as i64);
        let y = ctx.ssm_scan(
            self.state,
            shaped(s.x, width, heads),
            ctx.reshape_3d(self.row(t), heads, nt, ns),
            ctx.reshape_2d(rate, rate.elements() as i64 / heads, heads),
            grouped(b),
            grouped(c),
            self.pass.seq_ids(ctx, self.sh.n_seqs),
            1,
        );
        self.leave_end(y, width * heads * nt * ns);
        ctx.view_2d(
            y,
            [width * heads, nt * ns],
            (width * heads) as usize * y.element_size(),
            0,
        )
    }

    /// The states behind the `rows` numbers of a kernel's result `y`.
    fn leave_end(&self, y: Tensor<'a>, rows: i64) {
        let (ne, nb) = (self.state.ne(), self.state.nb());
        let at = rows as usize * y.element_size();
        let end = (self.pass.ctx).view_4d(y, ne, [nb[1], nb[2], nb[3]], at);
        self.leave(end);
    }

    /// A short convolution, SiLU, queries and keys over their lengths, and the delta rule `d` over
    /// them ([`super::fuse`]); `before`: the convolution's last inputs.
    fn learn(&self, l: &Learn, d: &Delta, before: Tensor<'a>) -> Result<Tensor<'a>, ModelError> {
        let (ctx, (nt, ns)) = (self.pass.ctx, self.tokens());
        let (row, all) = (self.form.size[l.x] as i64, nt * ns);
        let (keys, width) = (d.keys as i64, d.width as i64);
        let (keyed, heads) = (l.keyed as i64, d.heads as i64);
        let shape = (keys, keyed, width, heads);
        let x = ctx.reshape_3d(self.row(l.x), row, nt, ns);
        let before3 = ctx.reshape_3d(before, l.n as i64 - 1, row, ns);
        let w = ctx.reshape_2d(self.fixed(Num::Weight(l.w))?, l.n as i64, row);
        let gates = match &l.gates {
            Some(g) => Some((g, self.fixed(g.bias)?, self.fixed(g.rate)?)),
            None => None,
        };
        let gpu = !self.pass.rec.is_host();
        // A prompt's queries and keys are divided by their lengths where the convolution makes them.
        let normed = gpu && fused::conv_norm_fits(shape, all, false);
        let share = l.eps / d.keys as f32;
        let (y, last) = match normed {
            true => fused::conv_silu_norm(ctx, x, before3, w, shape, share),
            false => fused::conv_silu(ctx, x, before3, w),
        };
        if gpu && fused::gemm_fits(all) {
            fused::allow_gemm(y);
        }
        self.leave_in(ctx.reshape_4d(last, before.ne()), before);

        let es = y.element_size();
        let nb = |a: i64| [a as usize * es, row as usize * es, (row * nt) as usize * es];
        let view =
            |a: i64, b: i64, at: i64| ctx.view_4d(y, [a, b, nt, ns], nb(a), at as usize * es);
        let (q, k) = (view(keys, keyed, 0), view(keys, keyed, keys * keyed));
        let v = view(width, heads, 2 * keys * keyed);
        // One rule per value head that reads its key head's rows in place.
        let direct = (l.ordered || keyed == heads) && keys == width && !d.wide;
        let raw = |v: Val| self.row(v);
        let scale = d.scale * (d.keys as f32).sqrt();
        let side = delta_table(d.keys, d.width).expect("checked when read");
        if let Some((g, bias, rate)) = gates
            && direct
            && side == (d.keys, 1)
        {
            let (decay, beta) = (raw(g.decay), raw(g.beta));
            let parts = match (
                gpu && fused::delta_prep_fits(shape, bias, rate, all),
                normed,
            ) {
                (true, true) => {
                    let [g, b] = fused::delta_gates(ctx, y, decay, beta, bias, rate, shape, share);
                    [q, k, v, g, b]
                }
                (true, false) => {
                    let [q, k, g, b] =
                        fused::delta_prep(ctx, y, decay, beta, bias, rate, shape, share, None);
                    [q, k, v, g, b]
                }
                (false, _) => {
                    let one = |x| ctx.reshape_4d(x, [1, heads, nt, ns]);
                    let g = ctx.mul(ctx.softplus(ctx.add(decay, bias)), rate);
                    let (g, b) = (one(g), one(ctx.sigmoid(beta)));
                    let unit = |x| if normed { x } else { l2_norm(ctx, x, l.eps) };
                    [unit(q), unit(k), v, g, b]
                }
            };
            return Ok(self.ruled(d, parts, scale, 1));
        }
        // Each value head's own copy of its queries and keys.
        let each = heads / keyed;
        let own = |x: Tensor<'a>| {
            let x = if normed { x } else { l2_norm(ctx, x, l.eps) };
            let x = match each {
                1 => whole(ctx, x),
                _ => {
                    let x = ctx.reshape_4d(whole(ctx, x), [keys, 1, keyed, all]);
                    ctx.repeat_4d(x, [keys, each, keyed, all])
                }
            };
            ctx.reshape_2d(x, keys * heads, all)
        };
        let (beta, decay) = match gates {
            None => (raw(d.beta), raw(d.decay)),
            Some((g, bias, rate)) => (
                ctx.sigmoid(raw(g.beta)),
                ctx.mul(ctx.softplus(ctx.add(raw(g.decay), bias)), rate),
            ),
        };
        let v = ctx.cont_2d(v, width * heads, all);
        Ok(self.delta(d, [own(q), own(k), v, beta, decay]))
    }

    /// Per head a table `T` from keys to values: `T = decay · T`, then `T += beta · k · (v - k ·
    /// T)`, and `y = scale · q · T`; `rows`: q, k, v, beta and decay.
    fn delta(&self, d: &Delta, [q, k, v, beta, decay]: [Tensor<'a>; 5]) -> Tensor<'a> {
        let (ctx, (nt, ns)) = (self.pass.ctx, self.tokens());
        let (side, pieces) = delta_table(d.keys, d.width).expect("checked when read");
        let (heads, all) = (d.heads as i64, nt * ns);
        let (side, pieces) = (side as i64, pieces as i64);
        // `[own, heads]` numbers per token, zeros up to `to`; the same for every piece.
        let each = |x: Tensor<'a>, own: usize, to: i64| {
            let t = ctx.reshape_4d(x, [own as i64, 1, heads, all]);
            let t = match (to - own as i64) as i32 {
                0 => t,
                more => ctx.pad(t, [more, 0, 0, 0]),
            };
            let t = match pieces {
                1 => t,
                _ => ctx.repeat_4d(t, [to, pieces, heads, all]),
            };
            ctx.reshape_4d(t, [to, pieces * heads, nt, ns])
        };
        let width = side * pieces;
        let v = ctx.reshape_3d(v, d.width as i64, heads, all);
        let v = match (width - d.width as i64) as i32 {
            0 => v,
            more => ctx.pad(v, [more, 0, 0, 0]),
        };
        let v = ctx.reshape_4d(v, [side, pieces * heads, nt, ns]);
        let decay = match d.wide {
            true => each(decay, d.keys, side),
            false => each(decay, 1, 1),
        };
        let (q, k) = (each(q, d.keys, side), each(k, d.keys, side));
        // The kernel divides the queries by the root of the side.
        let scale = d.scale * (side as f32).sqrt();
        self.ruled(d, [q, k, v, decay, each(beta, 1, 1)], scale, pieces)
    }

    /// The rule over q, k, v, decay and beta in the kernels' shapes, each head's values in `pieces`:
    /// what it leaves behind, and `scale` × its rows.
    fn ruled(&self, d: &Delta, parts: [Tensor<'a>; 5], scale: f32, pieces: i64) -> Tensor<'a> {
        let (ctx, (nt, ns)) = (self.pass.ctx, self.tokens());
        let (heads, all) = (d.heads as i64, nt * ns);
        let width = parts[2].ne()[0] * pieces;
        let y = match gdn::left_in_place(ctx, parts, self.state, nt) {
            Some(y) => y,
            None => {
                let y = gdn::delta_rule(ctx, parts, self.state, nt);
                self.leave_end(y, width * heads * all);
                y
            }
        };
        let es = y.element_size();
        let own = d.width as i64;
        let nb = [width as usize * es, (width * heads) as usize * es];
        let y = match own == width {
            true => ctx.view_2d(y, [own * heads, all], nb[1], 0),
            false => ctx.cont_2d(ctx.view_3d(y, [own, heads, all], nb, 0), own * heads, all),
        };
        if (scale - 1.0).abs() < 1e-6 {
            y
        } else {
            ctx.scale(y, scale)
        }
    }
}
