//! The layers models are made of, as a builder describes them: each says once which rows belong
//! to which heads, so an architecture only names its tensors and wires its layers.

use super::codecs::{Binding, Companion};
use super::program::{Check, Describe, Dim, Effect, Id, Node, Part, Relation, Site, Variant};
use super::proof::{Linear, Ports};

#[cfg(test)]
pub(crate) mod tests;

/// The kinds of operations in a layer ([`Site::op`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum Role {
    Input,
    Norm,
    Add,
    Attention,
    Recurrent,
    Ffn,
    Join,
    Head,
    Steer,
}

/// Where a layer's output gate is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    None,
    /// After each head's queries in the query projection's rows.
    Packed,
    /// A projection of its own.
    Own,
}

/// Head counts and sizes of an attention.
#[derive(Debug, Clone, Copy)]
pub struct Heads {
    pub n: u64,
    pub n_kv: u64,
    pub width: u64,
    pub gate: Gate,
}

/// Head counts and sizes of a gated DeltaNet; `conv` its short conv's width.
#[derive(Debug, Clone, Copy)]
pub struct Delta {
    pub keys: u64,
    pub values: u64,
    pub key_width: u64,
    pub value_width: u64,
    pub conv: u64,
}

/// Describes the layer in `slot` of file `file`, whose tensors start with `prefix` and whose
/// counts are `arch`'s in the metadata of file 0.
pub struct Layer<'d, 'a> {
    pub d: &'d mut Describe<'a>,
    pub file: u32,
    pub slot: u32,
    pub prefix: String,
    pub arch: &'d str,
    ops: [u16; 9],
}

impl<'d, 'a> Layer<'d, 'a> {
    pub fn new(d: &'d mut Describe<'a>, file: u32, slot: u32, arch: &'d str) -> Self {
        Layer {
            d,
            file,
            slot,
            prefix: format!("blk.{slot}."),
            arch,
            ops: [0; 9],
        }
    }

    fn site(&mut self, role: Role) -> Site {
        let n = &mut self.ops[role as usize];
        *n += 1;
        Site {
            space: self.d.space,
            slot: self.slot,
            op: role as u16,
            occurrence: *n - 1,
        }
    }

    /// The layer's tensor `name`. Its scales, if it has any, go with it.
    fn w(&mut self, name: &str) -> Check<Id> {
        let (file, name) = (self.file, format!("{}{name}", self.prefix));
        let base = self.d.param(file, &name)?;
        let stem = name.strip_suffix(".weight").unwrap_or(&name).to_string();
        for scale in [".scale", ".input_scale"] {
            let Some(child) = self.d.optional(file, &format!("{stem}{scale}"))? else {
                continue;
            };
            let one = self.d.graph.params[child as usize]
                .shape
                .iter()
                .product::<u64>()
                == 1;
            let kind = if one {
                Companion::Scalar
            } else {
                Companion::Row
            };
            let b = Binding { base, child, kind };
            if !self.d.graph.companions.contains(&b) {
                self.d.graph.companions.push(b);
            }
        }
        Ok(base)
    }

    /// The count `key` in the metadata is `axis`' entries times `unit`.
    fn count(&mut self, key: &str, axis: Id, unit: u64) {
        let key = format!("{}.{key}", self.arch);
        self.d.graph.dims.push(Dim {
            file: 0,
            key,
            element: None,
            axes: vec![axis],
            unit,
        });
    }

    fn whole(&mut self, n: u64) -> Check<Id> {
        self.d.axis(n, Relation::Whole)
    }

    /// A vector's worth of the residual, for every token.
    pub fn input(&mut self, width: u64) -> Check<Id> {
        let site = self.site(Role::Input);
        self.d.leaf(site, &[width])
    }

    /// `x` by its length, times the weight `name`.
    pub fn norm(&mut self, x: Id, name: &str) -> Check<Id> {
        let (site, w) = (self.site(Role::Norm), self.w(name)?);
        self.d.whole(site, &[x], &[w], vec![])
    }

    /// The target may steer the complete write before adding the residual.
    pub fn write(&mut self, mut out: Id, residual: Id) -> Check<Id> {
        if self.d.steer && self.d.space == 0 {
            let site = self.site(Role::Steer);
            out = self.d.whole(site, &[out], &[], vec![])?;
        }
        self.add(out, residual)
    }

    /// `a + b`.
    pub fn add(&mut self, a: Id, b: Id) -> Check<Id> {
        let site = self.site(Role::Add);
        self.d.whole(site, &[a, b], &[], vec![])
    }

    /// An operation on whole rows of `args` with the weights `names`, giving rows of `width`: a
    /// draft head's input, an output head.
    pub fn rows(&mut self, args: &[Id], names: &[&str], width: u64, role: Role) -> Check<Id> {
        let site = self.site(role);
        let mut parts = Vec::new();
        for name in names {
            let param = self.w(name)?;
            for (dim, n) in (0..).zip(self.d.graph.params[param as usize].shape.clone()) {
                let axes = vec![self.whole(n)?];
                parts.push(part(param, dim, 0, axes));
            }
        }
        let out = vec![vec![vec![self.whole(width)?]]];
        self.d.node(site, args, out, parts, vec![])
    }

    /// `parts` summed over `sum` into rows as wide as `x`'s: a partial result where `sum` is
    /// cut.
    fn project(&mut self, role: Role, x: Id, out: Id, sum: Vec<Id>, parts: Vec<Part>) -> Check<Id> {
        let site = self.site(role);
        let dims = vec![vec![vec![out]]];
        let effects = match role {
            Role::Attention | Role::Recurrent => {
                vec![Effect::Write(self.slot), Effect::Read(self.slot)]
            }
            _ => vec![],
        };
        let value = self.d.value(dims.clone())?;
        self.d.push(Node {
            site,
            inputs: vec![x],
            outputs: vec![value],
            parts,
            effects,
            variants: vec![Variant::full()],
            ports: Ports {
                inputs: vec![self.d.dims(x)],
                outputs: vec![dims],
                sums: vec![vec![sum]],
                linear: Linear::No,
                full: true,
                ..Ports::default()
            },
        })?;
        Ok(value)
    }

    /// An FFN of `rows` hidden rows: gate and up into them, down out of them.
    pub fn glu(&mut self, x: Id, width: u64, rows: u64) -> Check<Id> {
        let (e, out) = (self.whole(width)?, self.whole(width)?);
        let ff = self.d.axis(rows, Relation::Free)?;
        self.count("feed_forward_length", ff, 1);
        let mut parts = Vec::new();
        for name in ["ffn_gate.weight", "ffn_up.weight"] {
            let w = self.w(name)?;
            parts.extend([part(w, 0, 0, vec![e]), part(w, 1, 0, vec![ff])]);
        }
        let w = self.w("ffn_down.weight")?;
        parts.extend([part(w, 0, 0, vec![ff]), part(w, 1, 0, vec![out])]);
        self.project(Role::Ffn, x, out, vec![ff], parts)
    }

    /// Attention with normed queries and keys, each key/value head read by a run of query
    /// heads. One key/value head is every query head's, and whole.
    pub fn attention(&mut self, x: Id, width: u64, h: Heads) -> Check<Id> {
        let (e, out, hd) = (self.whole(width)?, self.whole(width)?, self.whole(h.width)?);
        let (kv, q) = match h.n_kv {
            1 => (self.whole(1)?, self.d.axis(h.n, Relation::Free)?),
            n => {
                let kv = self.d.axis(n, Relation::Free)?;
                (kv, self.d.axis(h.n, Relation::Group(kv, h.n / n))?)
            }
        };
        self.d.graph.attention.insert(q, (kv, h.width));
        self.count("attention.head_count", q, 1);
        self.count("attention.head_count_kv", kv, 1);
        let rows = match h.gate {
            Gate::Packed => self.whole(2 * h.width)?,
            _ => hd,
        };
        let mut names = vec![("attn_q", rows, q), ("attn_k", hd, kv), ("attn_v", hd, kv)];
        if h.gate == Gate::Own {
            names.push(("attn_gate", hd, q));
        }
        let mut parts = Vec::new();
        for (name, unit, heads) in names {
            let w = self.w(&format!("{name}.weight"))?;
            parts.extend([part(w, 0, 0, vec![e]), part(w, 1, 0, vec![unit, heads])]);
        }
        for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
            parts.push(part(self.w(name)?, 0, 0, vec![hd]));
        }
        let w = self.w("attn_output.weight")?;
        parts.extend([part(w, 0, 0, vec![hd, q]), part(w, 1, 0, vec![out])]);
        self.project(Role::Attention, x, out, vec![hd, q], parts)
    }

    /// Gated DeltaNet: value head `h` reads key head `h % keys`; queries, keys and values are
    /// joined in one projection and one conv.
    pub fn delta_net(&mut self, x: Id, width: u64, n: Delta) -> Check<Id> {
        let (e, out, taps) = (self.whole(width)?, self.whole(width)?, self.whole(n.conv)?);
        let (dk, dv) = (self.whole(n.key_width)?, self.whole(n.value_width)?);
        let k = self.d.axis(n.keys, Relation::Free)?;
        let v = self.d.axis(n.values, Relation::Mod(k, n.keys))?;
        self.count("ssm.group_count", k, 1);
        self.count("ssm.time_step_rank", v, 1);
        self.count("ssm.inner_size", v, n.value_width);
        let keys = n.keys * n.key_width;
        let mut parts = Vec::new();
        for (name, input) in [("attn_qkv.weight", e), ("ssm_conv1d.weight", taps)] {
            let w = self.w(name)?;
            parts.extend([
                part(w, 0, 0, vec![input]),
                part(w, 1, 0, vec![dk, k]),
                part(w, 1, keys, vec![dk, k]),
                part(w, 1, 2 * keys, vec![dv, v]),
            ]);
        }
        for (name, rows) in [
            ("attn_gate.weight", vec![dv, v]),
            ("ssm_alpha.weight", vec![v]),
            ("ssm_beta.weight", vec![v]),
        ] {
            let w = self.w(name)?;
            parts.extend([part(w, 0, 0, vec![e]), part(w, 1, 0, rows)]);
        }
        for (name, axis) in [("ssm_a", v), ("ssm_dt.bias", v), ("ssm_norm.weight", dv)] {
            parts.push(part(self.w(name)?, 0, 0, vec![axis]));
        }
        let w = self.w("ssm_out.weight")?;
        parts.extend([part(w, 0, 0, vec![dv, v]), part(w, 1, 0, vec![out])]);
        self.project(Role::Recurrent, x, out, vec![dv, v], parts)
    }
}

fn part(param: Id, dim: u8, base: u64, axes: Vec<Id>) -> Part {
    Part {
        param,
        dim,
        base,
        axes,
    }
}
