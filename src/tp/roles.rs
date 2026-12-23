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
    Experts,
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
    local_counts: bool,
    ops: [u16; 10],
}

impl<'d, 'a> Layer<'d, 'a> {
    pub fn new(d: &'d mut Describe<'a>, file: u32, slot: u32, arch: &'d str) -> Self {
        Layer {
            d,
            file,
            slot,
            prefix: format!("blk.{slot}."),
            arch,
            local_counts: false,
            ops: [0; 10],
        }
    }

    /// Read scalar or per-layer counts from this file, including a separate drafter.
    pub(crate) fn local_counts(mut self) -> Self {
        self.local_counts = true;
        self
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
        self.scaled(name, Companion::Row)
    }

    fn scaled(&mut self, name: &str, layout: Companion) -> Check<Id> {
        let (file, name) = (self.file, format!("{}{name}", self.prefix));
        let base = self.d.param(file, &name)?;
        let stem = name.strip_suffix(".weight").unwrap_or(&name);
        let bind = |d: &mut Describe, child, kind| {
            let b = Binding { base, child, kind };
            if !d.graph.companions.contains(&b) {
                d.graph.companions.push(b);
            }
        };
        for scale in [".scale", ".input_scale"] {
            let Some(child) = self.d.optional(file, &format!("{stem}{scale}"))? else {
                continue;
            };
            let shape = &self.d.graph.params[child as usize].shape;
            let weight = &self.d.graph.params[base as usize];
            let kind = match (&weight.shape[..], &shape[..]) {
                (_, [1]) => Companion::Scalar,
                ([_, _, _], [_]) => Companion::Expert,
                ([k, m, _], [cols, rows, _]) if *cols > 0 && *rows > 0 => Companion::Block {
                    k: k / cols,
                    m: m / rows,
                },
                _ => layout,
            };
            bind(self.d, child, kind);
        }
        if self.d.file.checkpoint().is_some() {
            let (codes, scale) = crate::hf::dense_fp8::copy_names(&name);
            match (
                self.d.optional(file, &codes)?,
                self.d.optional(file, &scale)?,
            ) {
                (None, None) => {}
                (Some(c), Some(s)) => {
                    bind(self.d, c, Companion::Codes);
                    bind(self.d, s, Companion::Row);
                }
                _ => return Err(format!("{name}: FP8 copy needs both {codes} and {scale}")),
            }
        }
        Ok(base)
    }

    /// The count `key` in the metadata is `axis`' entries times `unit`.
    fn count(&mut self, key: &str, axis: Id, unit: u64) {
        let key = format!("{}.{key}", self.arch);
        let element = self
            .local_counts
            .then(|| self.d.file.get(&key))
            .flatten()
            .and_then(|v| v.as_array().map(|_| self.slot as usize));
        self.d.graph.dims.push(Dim {
            file: if self.local_counts { self.file } else { 0 },
            key,
            element,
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
    pub fn write(&mut self, out: Id, residual: Id) -> Check<Id> {
        let out = self.steer(out)?;
        self.add(out, residual)
    }

    pub fn steer(&mut self, mut out: Id) -> Check<Id> {
        if self.d.steer && self.d.space == 0 {
            let site = self.site(Role::Steer);
            out = self.d.whole(site, &[out], &[], vec![])?;
        }
        Ok(out)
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
        self.glu_rows(x, width, rows, "", "feed_forward_length")
    }

    fn glu_rows(&mut self, x: Id, width: u64, rows: u64, suffix: &str, key: &str) -> Check<Id> {
        let (e, out) = (self.whole(width)?, self.whole(width)?);
        let prior = self.d.graph.dims.iter().find(|d| {
            self.local_counts
                && d.file == self.file
                && d.key == format!("{}.{key}", self.arch)
                && self.d.graph.axes[d.axes[0] as usize].size == rows
        });
        let ff = match prior {
            Some(d) => d.axes[0],
            None => self.d.axis(rows, Relation::Free)?,
        };
        self.count(key, ff, 1);
        let mut parts = Vec::new();
        for name in ["ffn_gate", "ffn_up"] {
            let w = self.w(&format!("{name}{suffix}.weight"))?;
            parts.extend([part(w, 0, 0, vec![e]), part(w, 1, 0, vec![ff])]);
        }
        let w = self.w(&format!("ffn_down{suffix}.weight"))?;
        parts.extend([part(w, 0, 0, vec![ff]), part(w, 1, 0, vec![out])]);
        self.project(Role::Ffn, x, out, vec![ff], parts)
    }

    /// Attention with normed queries and keys, each key/value head read by a run of query
    /// heads. One key/value head is every query head's, and whole.
    pub fn attention(&mut self, x: Id, width: u64, h: Heads) -> Check<Id> {
        self.attention_parts(x, width, h, None, None)
    }

    /// Unnormalized queries over one replicated KV head and an optional whole indexer.
    pub fn multi_query(
        &mut self,
        x: Id,
        width: u64,
        n: u64,
        head: u64,
        index: &[&str],
    ) -> Check<Id> {
        let h = Heads {
            n,
            n_kv: 1,
            width: head,
            gate: Gate::None,
        };
        self.attention_parts(x, width, h, Some(index), None)
    }

    /// Queries read the cache of `source`. Without a value projection the keys serve twice.
    pub(crate) fn cached_attention(
        &mut self,
        x: Id,
        width: u64,
        h: Heads,
        source: u32,
    ) -> Check<Id> {
        self.attention_parts(x, width, h, None, Some(source))
    }

    fn attention_parts(
        &mut self,
        x: Id,
        width: u64,
        h: Heads,
        index: Option<&[&str]>,
        source: Option<u32>,
    ) -> Check<Id> {
        let reader = source.is_some_and(|s| self.file != 0 || s != self.slot);
        if h.n_kv == 0 || h.n == 0 || !h.n.is_multiple_of(h.n_kv) {
            return Err(format!(
                "{}{} queries over {} KV heads",
                self.prefix, h.n, h.n_kv
            ));
        }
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
        if index.is_none() && (source.is_none() || self.file == 0) {
            self.count("attention.head_count_kv", kv, 1);
        }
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
            let tensor = format!("{name}.weight");
            if (reader && name == "attn_k" || source.is_some() && name == "attn_v")
                && self
                    .d
                    .file
                    .tensor(&format!("{}{tensor}", self.prefix))
                    .is_none()
            {
                continue;
            }
            let w = self.w(&tensor)?;
            parts.extend([part(w, 0, 0, vec![e]), part(w, 1, 0, vec![unit, heads])]);
        }
        if let Some(index) = index {
            for name in index {
                let w = self.w(name)?;
                for (dim, n) in (0..).zip(self.d.graph.params[w as usize].shape.clone()) {
                    parts.push(part(w, dim, 0, vec![self.whole(n)?]));
                }
            }
        } else {
            for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                if !reader || name == "attn_q_norm.weight" {
                    parts.push(part(self.w(name)?, 0, 0, vec![hd]));
                }
            }
        }
        let w = self.w("attn_output.weight")?;
        parts.extend([part(w, 0, 0, vec![hd, q]), part(w, 1, 0, vec![out])]);
        let y = self.project(Role::Attention, x, out, vec![hd, q], parts)?;
        if let Some(source) = source.filter(|_| reader) {
            self.d.graph.nodes.last_mut().unwrap().effects = vec![Effect::Read(source)];
        }
        Ok(y)
    }

    /// DeltaProduct repeats the key and value rows once per update, in head order.
    pub fn delta_product(&mut self, x: Id, width: u64, n: Delta, steps: u64) -> Check<Id> {
        let (e, taps) = (self.whole(width)?, self.whole(n.conv)?);
        let (dk, dv) = (self.whole(n.key_width)?, self.whole(n.value_width)?);
        let h = self.d.axis(n.keys, Relation::Free)?;
        let v = self.d.axis(n.values, Relation::Same(h))?;
        let repeat = self.d.axis(n.keys * steps, Relation::Repeat(h, steps))?;
        self.count("ssm.group_count", h, 1);
        self.count("ssm.time_step_rank", v, 1);
        self.count("ssm.inner_size", v, n.value_width);
        let conv = self.w("ssm_conv1d.weight")?;
        let mut parts = vec![part(conv, 0, 0, vec![taps])];
        let mut at = 0;
        for (name, axes) in [
            ("attn_q.weight", vec![dk, h]),
            ("attn_k.weight", vec![dk, repeat]),
            ("attn_v.weight", vec![dv, repeat]),
        ] {
            let w = self.w(name)?;
            parts.extend([part(w, 0, 0, vec![e]), part(w, 1, 0, axes.clone())]);
            let channels = part(conv, 1, at, axes);
            at += self.d.graph.len(&channels)?;
            parts.push(channels);
        }
        for (name, axes) in [
            ("attn_gate.weight", vec![dv, v]),
            ("ssm_alpha.weight", vec![h]),
            ("ssm_beta.weight", vec![repeat]),
        ] {
            let w = self.w(name)?;
            parts.extend([part(w, 0, 0, vec![e]), part(w, 1, 0, axes)]);
        }
        let a = if self
            .d
            .file
            .tensor(&format!("{}ssm_a.weight", self.prefix))
            .is_some()
        {
            "ssm_a.weight"
        } else {
            "ssm_a"
        };
        for (name, axes) in [
            (a, vec![h]),
            ("ssm_dt.bias", vec![h]),
            ("ssm_norm.weight", vec![dv, v]),
        ] {
            parts.push(part(self.w(name)?, 0, 0, axes));
        }
        let w = self.w("attn_output.weight")?;
        parts.extend([part(w, 0, 0, vec![dv, v]), part(w, 1, 0, vec![e])]);
        self.project(Role::Recurrent, x, e, vec![dv, v], parts)
    }

    /// The same hidden rows of every expert. Routing stays whole.
    pub fn expert_rows(&mut self, x: Id, width: u64, rows: u64, experts: u64) -> Check<Id> {
        self.routed(x, width, rows, experts, None)
    }

    /// The router scales its input channels, independently of the expert rows.
    pub(crate) fn router(&mut self, residual: Id, h: Id) -> Check<Id> {
        let mut param = |suffix: &str| {
            self.d
                .param(self.file, &format!("{}ffn_gate_inp.{suffix}", self.prefix))
        };
        let weights = [param("weight")?, param("scale")?];
        let site = self.site(Role::Ffn);
        self.d.whole(site, &[residual, h], &weights, vec![])
    }

    /// Gated experts with an independent sum before their post-norm.
    pub(crate) fn gated_experts(&mut self, x: Id, width: u64, experts: u64) -> Check<Id> {
        let w = self.scaled("ffn_down_exps.weight", Companion::Expert)?;
        let rows = *self.d.graph.params[w as usize]
            .shape
            .first()
            .ok_or("empty expert stack")?;
        let key = format!("{}.expert_feed_forward_length", self.arch);
        if self.d.file.get(&key).is_none() {
            self.d.graph.facts.push((self.file, key, rows));
        }
        self.routed(x, width, rows, experts, Some(Role::Experts))
    }

    fn routed(
        &mut self,
        x: Id,
        width: u64,
        rows: u64,
        experts: u64,
        gated: Option<Role>,
    ) -> Check<Id> {
        let (latent, count) = (self.whole(width)?, self.whole(experts)?);
        let key = format!("{}.expert_feed_forward_length", self.arch);
        // Plan equal-width stacks together to keep the search small.
        let prior = self
            .d
            .graph
            .dims
            .iter()
            .find(|d| d.key == key && self.d.graph.axes[d.axes[0] as usize].size == rows);
        let ff = match prior {
            Some(d) => d.axes[0],
            None => self.d.axis(rows, Relation::Free)?,
        };
        let element = self
            .d
            .file
            .get(&key)
            .and_then(|v| v.as_array().map(|_| self.slot as usize));
        self.d.graph.dims.push(Dim {
            file: 0,
            key,
            element,
            axes: vec![ff],
            unit: 1,
        });
        let mut parts = vec![];
        let mut stacks = vec![
            ("ffn_up_exps.weight", latent, ff),
            ("ffn_down_exps.weight", ff, latent),
        ];
        let fused = "ffn_gate_up_exps.weight";
        let independent = gated == Some(Role::Experts);
        let layout = if independent {
            Companion::Expert
        } else {
            Companion::Row
        };
        if independent
            && self
                .d
                .file
                .tensor(&format!("{}{fused}", self.prefix))
                .is_some()
        {
            let w = self.scaled(fused, layout)?;
            stacks.remove(0);
            parts.extend([
                part(w, 0, 0, vec![latent]),
                part(w, 1, 0, vec![ff]),
                part(w, 1, rows, vec![ff]),
                part(w, 2, 0, vec![count]),
            ]);
        } else if gated.is_some() {
            stacks.push(("ffn_gate_exps.weight", latent, ff));
        }
        for (name, input, output) in stacks {
            let w = self.scaled(name, layout)?;
            parts.extend([
                part(w, 0, 0, vec![input]),
                part(w, 1, 0, vec![output]),
                part(w, 2, 0, vec![count]),
            ]);
        }
        let role = gated.unwrap_or(Role::Ffn);
        self.project(role, x, latent, vec![ff], parts)
    }

    /// Whole routing and shared gate. The two partial down products add before one sum.
    pub fn gated_moe(&mut self, x: Id, width: u64, experts: u64) -> Check<Id> {
        let mut rows = |key: &str, kind: &str| {
            let name = format!("{}.{key}", self.arch);
            if let Some(n) = self.d.file.get_u64(&name) {
                return Ok::<_, String>(n);
            }
            let w = self.w(&format!("ffn_down_{kind}.weight"))?;
            let n = *self.d.graph.params[w as usize]
                .shape
                .first()
                .ok_or("empty down stack")?;
            self.d.graph.facts.push((self.file, name, n));
            Ok(n)
        };
        let routed = rows("expert_feed_forward_length", "exps")?;
        let key = "expert_shared_feed_forward_length";
        let shared = rows(key, "shexp")?;
        let gates = ["ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"];
        let h = self.rows(&[x], &gates, width, Role::Ffn)?;
        let a = self.routed(h, width, routed, experts, Some(Role::Ffn))?;
        let b = self.glu_rows(h, width, shared, "_shexp", key)?;
        let out = self.add(a, b)?;
        self.d.graph.nodes.last_mut().unwrap().ports.linear = Linear::Joint;
        Ok(out)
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
