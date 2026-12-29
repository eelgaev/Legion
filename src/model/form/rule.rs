//! Layers whose tokens meet in a delta rule behind a short convolution, from the row they read to
//! the row they add: one matrix for queries, keys and values, one for the gate behind the rule and
//! two for its rates, the convolution, the rule, a gated norm and the output's matrix. Found by
//! those parts' shape alone and computed by the layer another architecture has it in
//! ([`Model::delta_net`]), with its kernels for every size of step, its type of state
//! (`--gdn-state`) and its 8-bit copies. Where one such layer differs from the others, or reads
//! another way, all stay the parts they are ([`super::carried`]).
//!
//! [`Model::delta_net`]: crate::model::core::Model

use super::carried::delta_table;
use super::fuse::{Find, Fused};
use super::parts::{Num, Op, Val};

/// What all such layers of a form have in common.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rule {
    /// The convolution's length.
    pub n: usize,
    /// Heads of queries and of keys, and numbers of each.
    pub keyed: usize,
    pub keys: usize,
    /// Heads of values, and numbers of each.
    pub heads: usize,
    pub width: usize,
    /// The gate's function: SiLU, else a sigmoid.
    pub silu: bool,
}

struct Found {
    rule: Rule,
    eps: f32,
    at: Val,
    conv: Val,
    last: Val,
    x: Val,
    names: [(Num, &'static str); 9],
    inner: Vec<Val>,
}

impl Find<'_> {
    fn ruled(&self, at: Val, all: &Fused) -> Option<Found> {
        let Op::Delta(d) = self.op(at) else {
            return None;
        };
        let l = all.learns.get(&at)?;
        let g = l.gates?;
        let only = |v: Val| match self.readers[v][..] {
            [r] => self.exists(r),
            _ => None,
        };
        let gate = only(at).and_then(only).and_then(only)?;
        let gated = (all.gated.get(&gate)).filter(|g| g.x == at && g.width == d.width)?;
        let last = only(gate)?;
        let (from, out) = self.own_matrix(last)?;
        let (x, qkv) = self.own_matrix(l.x)?;
        let own = |v: Val| self.own_matrix(v).filter(|m| m.0 == x).map(|m| m.1);
        let (z, decay, beta) = (own(gated.z)?, own(g.decay)?, own(g.beta)?);
        let rule = Rule {
            n: l.n,
            keyed: l.keyed,
            keys: d.keys,
            heads: d.heads,
            width: d.width,
            silu: gated.silu,
        };
        // As the kernels have it: every value head beside its key head, one square table each.
        let plain = (l.ordered || l.keyed == d.heads)
            && !d.wide
            && d.keys == d.width
            && delta_table(d.keys, d.width) == Some((d.keys, 1))
            && (d.scale * (d.keys as f32).sqrt() - 1.0).abs() < 1e-6
            && l.eps == gated.eps
            && from == gate
            && self.f.size[x] == self.f.size[self.f.embed]
            && self.f.size[last] == self.f.size[x];
        let names = [
            (Num::Weight(qkv), "attn_qkv.weight"),
            (Num::Weight(z), "attn_gate.weight"),
            (Num::Weight(decay), "ssm_alpha.weight"),
            (Num::Weight(beta), "ssm_beta.weight"),
            (Num::Weight(l.w), "ssm_conv1d.weight"),
            (g.bias, "ssm_dt.bias"),
            (g.rate, "ssm_a"),
            (gated.w, "ssm_norm.weight"),
            (Num::Weight(out), "ssm_out.weight"),
        ];
        // Read by the smaller groups' parts alone, whose rows are read by theirs.
        let inner = vec![at, l.x, gated.z, g.decay, g.beta, gate];
        let once = names.iter().all(|(n, _)| self.once(*n));
        let closed = inner.iter().all(|&i| {
            let ours = |r: &Val| *r == last || all.inner.contains(r);
            self.together(i, last) && self.readers[i].iter().all(ours)
        });
        (plain && once && closed).then_some(Found {
            rule,
            eps: l.eps,
            at,
            conv: l.conv,
            last,
            x,
            names,
            inner,
        })
    }

    /// Puts such layers into `all`, if every delta rule of the form is in one and all are of one
    /// kind.
    pub(super) fn rules(&self, all: &mut Fused) {
        let rules = (0..self.f.ops.len()).filter(|&at| matches!(self.op(at), Op::Delta(_)));
        let found = rules.map(|at| self.ruled(at, all));
        let Some(found) = found.collect::<Option<Vec<_>>>() else {
            return;
        };
        let Some((rule, eps)) = found.first().map(|f| (f.rule, f.eps)) else {
            return;
        };
        let mut layers: Vec<_> = found.iter().map(|f| self.f.layer_of(f.last)).collect();
        layers.dedup();
        let alike = found.iter().all(|f| (f.rule, f.eps) == (rule, eps));
        // One number for these norms, the streams' mixers' and the chosen groups'.
        let shared = all.streams.is_some() || all.sparse.is_some();
        if !alike || layers.len() != found.len() || shared && all.eps != eps {
            return;
        }
        all.eps = eps;
        for f in found {
            let il = self.f.layer_of(f.last).expect("a part of a layer");
            for (n, what) in f.names {
                all.names.insert(n, format!("blk.{il}.{what}"));
            }
            all.beside
                .push(vec![f.names[1].0, f.names[2].0, f.names[3].0]);
            all.kept.extend([f.at, f.conv]);
            all.inner.extend(f.inner);
            all.rules.insert(f.last, f.x);
        }
        all.rule = Some(rule);
    }
}
