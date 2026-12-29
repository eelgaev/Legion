//! The architecture of an imported model: any stack of parts the importer found in a model's own
//! files (`form.json`, `--form`), built as a ggml graph. Nothing here is about one model.
//!
//! [`parts`] has the parts and [`read`] reads them and refuses by name what has no graph; this
//! file walks them, one layer per attention or other part that brings tokens together, over the same pieces the other architectures use:
//! matrix products ([`Model::mm`]) and stacks of them ([`Model::mm_id`]), the KV pool and causal
//! attention with or without a window ([`Model::window_attend`]: paged where the head shape has a
//! kernel, else gathered; [`attend`] where the scores are more than a product), the state pool ([`carried`]), the core's
//! embedding lookup and output head.
//!
//! The loader ([`crate::hf::form`]) hands the two files over as metadata of the synthetic GGUF
//! ([`FORM_KEY`], [`SHAPES_KEY`]) and names the weights by [`Form::name`].

mod attend;
mod carried;
pub mod experts;
pub mod folds;
pub mod fuse;
pub mod memory;
pub mod parts;
mod read;
mod rows;
pub mod rule;
pub mod sparse;
pub mod streams;
pub mod writes;

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use crate::ggml::{Context, Tensor, types};
use crate::gguf::GgufFile;
use crate::model::core::arch::same_as;
use crate::model::core::fused;
use crate::model::core::read_ahead;
use crate::model::core::state::NO_TOKEN;
use crate::model::core::{
    Arch, ArchRef, Group, GroupShape, Hparams, InputSink, Inputs, KvPool, Model, ModelError, Pass,
    SpecPool, StatePool, TokenConv,
};
use crate::model::qwen4;
use fuse::{Gated, Unit};
pub use parts::Form;
use parts::{Act, Attention, Files, Fit, Hash, Num, Op, Pairs, Sink, Turn, Two, Val};
use streams::Made;

/// The architecture id.
pub const ARCH: &str = "form";
/// Metadata: `form.json`, and every weight's shape by its number.
pub const FORM_KEY: &str = "form.parts";
pub const SHAPES_KEY: &str = "form.shapes";
/// Metadata: [`parts::Files`].
pub const FILES_KEY: &str = "form.files";

/// `GGML_ROPE_TYPE_NORMAL` and `GGML_ROPE_TYPE_NEOX`: neighbours turn together, or the halves.
const ROPE_NEXT: i32 = 0;
const ROPE_HALF: i32 = 2;

/// [`Hparams`] of an imported model.
pub(super) fn parse(g: &GgufFile) -> Result<Hparams, ModelError> {
    let json = |k: &str| {
        (g.get_str(k))
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .ok_or_else(|| ModelError::Metadata(k.into()))
    };
    let shapes: BTreeMap<usize, Vec<usize>> = serde_json::from_value(json(SHAPES_KEY)?)
        .map_err(|_| ModelError::Metadata(SHAPES_KEY.into()))?;
    let files = match g.get_str(FILES_KEY) {
        None => Files::default(),
        Some(_) => serde_json::from_value(json(FILES_KEY)?)
            .map_err(|_| ModelError::Metadata(FILES_KEY.into()))?,
    };
    let form = Form::read_with(&json(FORM_KEY)?, &shapes, files).map_err(ModelError::Layout)?;
    let first = (0..form.layers.len()).find(|&il| form.attends(il).is_some());
    let first = form.cache(first.unwrap_or(0));
    let n_vocab = form.size[form.head] as i64;
    let sparse = form.fused.sparse.clone();
    let turn = sparse.as_ref().map_or(0, |s| s.dims as i32 / 2);
    let rule = form.fused.rule;
    let of_rule = |f: fn(&rule::Rule) -> usize| rule.as_ref().map_or(0, f) as i64;
    let heads = (0..form.layers.len()).filter_map(|il| Some(form.attends(il)?.heads));
    Ok(Hparams {
        n_layer: form.layers.len(),
        n_embd: form.size[form.embed] as i64,
        // The most of any layer: `kv_dims` has each layer's own.
        n_head: heads.max().unwrap_or(1) as i64,
        n_head_kv: (first.stored + first.more) as i64,
        head_dim: first.head as i64,
        n_rot: sparse.as_ref().map_or(first.head as i32, |s| s.dims as i32),
        // Of a text every section has the same positions.
        rope_sections: [(turn + 2) / 3, (turn + 1) / 3, turn / 3, 0],
        rope_freq_base: sparse.map_or(1.0, |s| s.base),
        n_ctx_train: form.context.unwrap_or(0) as i32,
        // Of the groups that take it from here ([`fuse::Fused::eps`]); other norms have their own.
        rms_eps: form.fused.eps,
        moe: form.fused.kind.is_some(),
        n_expert: form.fused.kind.map_or(0, |k| k.0) as i64,
        n_expert_used: form.fused.kind.map_or(0, |k| k.1) as i64,
        full_attention_interval: 1,
        // Of whole layers around a delta rule ([`rule`]). What other parts carry is `own_states`
        // (the divisor stays non-zero).
        ssm_d_conv: of_rule(|r| r.n),
        ssm_d_state: of_rule(|r| r.keys),
        ssm_n_group: of_rule(|r| r.keyed),
        ssm_dt_rank: of_rule(|r| r.heads).max(1),
        ssm_d_inner: of_rule(|r| r.heads * r.width),
        n_vocab,
        arch: ArchRef::new(form),
    })
}

impl Arch for Form {
    fn name(&self) -> &'static str {
        ARCH
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn same(&self, other: &dyn Arch) -> bool {
        same_as(self, other)
    }

    fn is_recurrent(&self, _hp: &Hparams, il: usize) -> bool {
        let layer = self.layers.get(il);
        layer.is_some_and(|l| self.fused.rules.range(l.clone()).next().is_some())
    }

    fn sigmoid_gate(&self) -> bool {
        self.fused.rule.is_some_and(|r| !r.silu)
    }

    fn is_attention(&self, _hp: &Hparams, il: usize) -> bool {
        (self.layers.get(il)).is_none_or(|_| self.attends(il).is_some())
            || il == 0 && self.no_attention()
    }

    fn residual_streams(&self) -> i64 {
        self.streams as i64
    }

    fn fuses_tails(&self) -> bool {
        self.fused.streams.is_some()
    }

    fn own_states(&self, il: usize) -> &[[i64; 3]] {
        self.states.get(il).map_or(&[], |s| s)
    }

    /// Only for its history of tokens, which [`Op::Hash`] reads: no part has numbers in its row.
    fn token_conv(&self, hp: &Hparams) -> Option<TokenConv> {
        if let Some(x) = &self.fused.memory {
            return Some(x.params.token_conv(self.wide() as i64 / hp.n_embd, hp));
        }
        let (at, n) = self.hashes().map(|(at, h)| (at, h.n)).reduce(|a, b| {
            let first = a.0.min(b.0);
            (first, a.1.max(b.1))
        })?;
        Some(TokenConv {
            layer: self.layer_of(at)?,
            history: 1,
            width: 1,
            n_hist: n - 1,
        })
    }

    fn token_rows(&self, _hp: &Hparams, layers: &Range<usize>) -> i64 {
        let here = |at: Val| self.layer_of(at).is_some_and(|il| layers.contains(&il));
        if self.in_ram.iter().any(|t| here(t.at)) {
            self.in_ram.iter().map(|t| self.size[t.at] as i64).sum()
        } else {
            0
        }
    }

    fn token_rows_as_codes(&self, n: i64) -> bool {
        let x = self.fused.memory.as_ref();
        x.is_some_and(|x| x.params.rows_as_codes(n))
    }

    fn group_inputs_len(&self) -> usize {
        self.sparse_inputs() + self.seen_hashes().count()
    }

    /// What attention to chosen groups of tokens reads, then the places of every [`Op::Hash`] a
    /// part of the graph reads, `[places, tokens]`.
    fn group_inputs<'a>(&self, ctx: &'a Context, g: &GroupShape, i: usize) -> Vec<Tensor<'a>> {
        let one = |(at, h): (Val, &Hash)| {
            let ne = [h.times.len() as i64, g.tokens() as i64];
            let t = ctx.new_tensor(types::I32, &ne);
            t.named(&format!("hash{at}-{i}")).as_input()
        };
        let sparse = self.fused.sparse.as_ref();
        let first = sparse.map(|s| s.params.inputs(ctx, g, i));
        let first = first.into_iter().flatten();
        first.chain(self.seen_hashes().map(one)).collect()
    }

    fn fill_inputs(
        &self,
        m: &Model,
        inputs: &Inputs<'_>,
        groups: &[Group<'_>],
        shape: &[GroupShape],
        rec: &StatePool,
        kv: &KvPool,
        spec: Option<&SpecPool>,
        sink: &mut dyn InputSink,
    ) {
        if inputs.group.is_empty() && inputs.ple.is_none() {
            return;
        }
        if let Some(s) = &self.fused.sparse {
            for ((g, sh), t) in groups.iter().zip(shape).zip(&inputs.group) {
                s.params.fill(t, g, sh, kv, sink);
            }
        }
        // The one table and the one hash there are.
        if self.fused.memory.is_some() {
            m.fill_ple(inputs, groups, rec, spec, sink);
            return;
        }
        let known = |t: u32| (t != NO_TOKEN).then_some(t);
        // Of every table in host memory, the places of the step's rows.
        let mut places_of = vec![Vec::new(); self.in_ram.len()];
        for (gi, g) in groups.iter().enumerate() {
            if g.verify && self.hashes().next().is_some() {
                // Its rows are read by nothing ([`no_drafts`]); those behind it keep their places.
                let tokens: usize = g.seqs.iter().map(|s| s.tokens.len()).sum();
                for (t, ids) in self.in_ram.iter().zip(&mut places_of) {
                    ids.resize(ids.len() + tokens * (self.size[t.at] / t.row), 0);
                }
                continue;
            }
            // Of every text, its tokens before the step and in it.
            let texts: Vec<(Vec<Option<u32>>, usize)> = (g.seqs.iter().enumerate())
                .map(|(i, s)| {
                    let before = rec.push_tokens(g.slot + i, s.tokens);
                    let all = before.iter().chain(s.tokens).map(|&t| known(t));
                    (all.collect(), before.len())
                })
                .collect();
            let places = |h: &Hash, all: &[Option<u32>], at: usize, out: &mut Vec<i32>| {
                h.places(all[at].unwrap_or(NO_TOKEN), &all[..at], out);
            };
            let tensors = inputs.group.get(gi).into_iter().flatten();
            let tensors = tensors.skip(self.sparse_inputs());
            for ((_, h), &t) in self.seen_hashes().zip(tensors) {
                let mut ids = Vec::with_capacity(t.elements());
                for (all, from) in &texts {
                    (*from..all.len()).for_each(|at| places(h, all, at, &mut ids));
                }
                sink.i32(t, &ids);
            }
            if inputs.ple.is_none() {
                continue;
            }
            for (t, ids) in self.in_ram.iter().zip(&mut places_of) {
                for (all, from) in &texts {
                    for at in *from..all.len() {
                        match t.hash.map(|h| &self.ops[h]) {
                            Some(Op::Hash(h)) => places(h, all, at, ids),
                            _ => ids.push(all[at].unwrap_or(0) as i32),
                        }
                    }
                }
            }
        }
        if let Some(t) = inputs.ple {
            let held = || m.ple_ahead.lock().unwrap_or_else(|e| e.into_inner());
            let mut rows = {
                let mut held = held();
                held.lock_pages(t.cuda_device().is_some());
                held.buffer(t.elements())
            };
            self.gather(m, places_of, &mut rows);
            sink.f32(t, &rows);
            held().give_back(rows);
        }
    }

    /// The rows of [`Form::hashed_table`].
    fn ngram_table(&self) -> bool {
        self.hashed_table().is_some()
    }

    /// The rows of a token table in NVFP4, times its scale.
    fn embed_tokens<'a>(
        &self,
        m: &'a Model,
        ctx: &'a Context,
        tokens: Tensor<'a>,
    ) -> Result<Option<Tensor<'a>>, ModelError> {
        let w = m.w("token_embd.weight")?;
        let scale = m.w("token_embd.scale").ok();
        Ok((w.ty() == types::NVFP4).then(|| crate::model::muse::embed_rows(ctx, w, scale, tokens)))
    }

    fn slot_ids(&self) -> bool {
        self.scans()
    }

    fn kv_dims(&self, _hp: &Hparams, il: usize) -> (i64, i64) {
        let c = self.cache(il);
        (c.head as i64, (c.stored + c.more) as i64)
    }

    fn kv_source(&self, _hp: &Hparams, il: usize) -> usize {
        if il < self.layers.len() {
            self.cache_of(il)
        } else {
            il
        }
    }

    fn sliding_layer(&self, _hp: &Hparams, il: usize) -> bool {
        il < self.layers.len() && self.attends(il).is_some_and(|a| a.slides() > 0)
    }

    fn swa_window(&self) -> usize {
        let all = (0..self.layers.len()).filter_map(|il| Some(self.attends(il)?.slides()));
        all.max().unwrap_or(0)
    }

    /// Not with attention the paged kernels do not compute ([`attend`]); attention to chosen
    /// groups of tokens decides per step.
    fn paged(&self, m: &Model, kv: &KvPool) -> bool {
        !self.gathers() && self.fused.sparse.is_none() && m.paged_default(kv)
    }

    fn narrow_heads(&self) -> bool {
        true
    }

    fn bf16_experts_grouped(&self) -> bool {
        true
    }

    fn paged_for(&self, m: &Model, kv: &KvPool, groups: &[Group<'_>]) -> bool {
        match &self.fused.sparse {
            Some(s) => s.params.pages(m, kv),
            None => !self.gathers() && (m.paged_default(kv) || m.paged_decode(kv, groups)),
        }
    }

    fn index_dim(&self) -> i64 {
        self.fused.sparse.as_ref().map_or(0, |s| s.params.head_dim)
    }

    fn indexed(&self, il: usize) -> bool {
        self.sparse_layer(il)
    }

    fn pool_key_rows(&self) -> usize {
        self.fused.sparse.as_ref().map_or(0, |s| s.params.kpool)
    }

    fn sparse_keys(&self) -> Option<(usize, usize)> {
        let s = self.fused.sparse.as_ref();
        s.map(|s| (s.params.top_k, s.params.kpool))
    }

    fn group_pools(&self, g: &Group<'_>) -> (usize, usize) {
        let s = self.fused.sparse.as_ref();
        s.map_or((0, 0), |s| s.params.pools(g))
    }

    fn group_picks_all(&self, g: &Group<'_>) -> bool {
        let s = self.fused.sparse.as_ref();
        s.is_some_and(|s| s.params.picks_all(g))
    }

    fn group_depth(&self, g: &Group<'_>) -> usize {
        let s = self.fused.sparse.as_ref();
        s.map_or(0, |_| qwen4::sparse_depth(g))
    }

    fn chunks_step_scores(&self, hp: &Hparams, tokens: usize) -> bool {
        let s = self.fused.sparse.as_ref();
        s.is_some_and(|s| s.params.chunks(hp, tokens))
    }

    fn sparse_reads(&self, hp: &Hparams, types: crate::model::core::KvTypes) -> bool {
        let s = self.fused.sparse.as_ref();
        s.is_some_and(|s| s.params.reads(hp, types))
    }

    fn index_query<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        h: Tensor<'a>,
    ) -> Result<Option<Tensor<'a>>, ModelError> {
        m.qsa_prepare(pass, il, h)
    }

    fn sparse_paged<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
        iq: Tensor<'a>,
        qkv: [Tensor<'a>; 3],
        table: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        m.qsa_paged(pass, il, gi, iq, qkv, table)
    }

    fn sparse_mask<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
        iq: Tensor<'a>,
        mask: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        m.qsa_mask(pass, il, gi, iq, mask)
    }

    fn longest_text(&self) -> Option<usize> {
        self.context
    }

    /// The last layer ends at the output head's input, its rows cropped there.
    fn output_ready(&self) -> bool {
        true
    }

    /// Drafters read hidden states and share heads by conventions a form does not state.
    fn external_drafters(&self) -> bool {
        false
    }

    fn control_vectors(&self) -> bool {
        self.known.no_writes.is_none()
    }

    fn weights_at(&self, il: usize) -> Vec<String> {
        // Not the experts, which may lie in host memory.
        let near = |o: &&Op| matches!(o, Op::Linear { .. } | Op::Fixed { .. });
        (self.ops[self.layers[il].clone()].iter().filter(near))
            .flat_map(Op::numbers)
            .map(|n| self.name_in(n, il))
            .collect()
    }

    fn no_control_vectors(&self) -> String {
        let why = self.known.no_writes.as_deref().unwrap_or_default();
        format!("not supported for this imported model: {why}")
    }

    fn starts_at(&self, il: usize) -> Result<(), String> {
        if self.starts_alone(il) {
            return Ok(());
        }
        Err(format!(
            "a layer split at layer {il} of an imported model whose later layers read a value or a \
             weight of an earlier one is not supported: run it on one GPU"
        ))
    }

    fn layers<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        x: Tensor<'a>,
        capture: &[usize],
        layers: Range<usize>,
    ) -> Result<(Tensor<'a>, Vec<(usize, Tensor<'a>)>), ModelError> {
        self.starts_at(layers.start).map_err(ModelError::Layout)?;
        if layers.end != self.layers.len() {
            self.starts_at(layers.end).map_err(ModelError::Layout)?;
        }
        if (0..self.layers.len()).any(|il| self.cache(il).head == 512) {
            crate::model::core::paged::use_d512_pair();
        }
        let mut hidden = Vec::new();
        // What the layers have made: any later one of this pass may read it.
        let enters = match layers.start {
            0 => self.embed,
            il => self.across(self.layers[il].start)[0],
        };
        let end = layers.end;
        let mut made = Made::new(pass.n, enters, x);
        let mut x = x;
        let last = layers.end == self.layers.len();
        let n_out: usize = pass.shape.iter().map(|g| g.out_rows()).sum();
        // The weights a step of one token comes to next, read into L2 beside its small kernels: at
        // every layer's first mixer the rest of that layer's and the next one's first, until that
        // one's first row is made.
        let device = |il: usize| -> Option<usize> {
            let name = self.fused.ahead.get(il)?[0].first()?;
            m.w(&format!("blk.{il}.{name}")).ok()?.cuda_device()
        };
        let device = device(layers.start)
            .filter(|&d| !pass.tap.on && !pass.prompt_only() && read_ahead::on(pass.n, Some(d)));
        let mut reading: [Option<Tensor<'a>>; 2] = [None; 2];
        for il in layers {
            let mut first = [true; 2];
            let mut last_row = None;
            let whole = capture.contains(&il) || pass.tap.on;
            // Behind the last part that looks at other tokens every row is for itself: of the
            // last layer only the rows with logits are computed from there on.
            let ends = (il + 1 == self.layers.len() && !whole).then(|| self.last_look(il));
            for at in self.layers[il].clone() {
                if let Some(look) = ends.flatten()
                    && at == look + 1
                {
                    if n_out == 0
                        && let Some(&t) = made.get(&look)
                    {
                        return Ok((t, hidden));
                    }
                    if let Some(rows) = pass.out_rows {
                        made.crop(pass, rows, &self.read_from(il));
                    }
                }
                let elsewhere = self.fused.inner.contains(&at) || made.has(&at);
                let unseen = |o: &Op| match o {
                    Op::Tokens => true,
                    Op::Hash(_) => !self.seen_hashes().any(|h| h.0 == at),
                    _ => false,
                };
                if at == self.embed || elsewhere || unseen(&self.ops[at]) {
                    continue;
                }
                if let Some(mix) = self.fused.mixes.get(&at) {
                    self.mix(m, pass, mix, &mut made)?;
                    if let Some(d) = device.filter(|_| std::mem::take(&mut first[0])) {
                        let mut ws = self.read_next(m, il, 1, pass.n);
                        if il + 1 < end {
                            ws.extend(self.read_next(m, il + 1, 0, pass.n));
                        }
                        reading[1] = read_ahead::fork(pass.ctx, made[&mix.mixed], &ws, d, il);
                        if let Some(node) = reading[1] {
                            pass.graph.borrow_mut().expand(node);
                        }
                    }
                    continue;
                }
                if let Some(x) = self.fused.memory.as_ref().filter(|x| x.last == at) {
                    self.remember(m, pass, x, &mut made)?;
                    continue;
                }
                if let Some(c) = self.fused.combines.get(&at) {
                    if std::mem::take(&mut first[1])
                        && let Some(node) = reading[0].take()
                    {
                        let j = read_ahead::join(pass.ctx, made[&c.out], node);
                        pass.graph.borrow_mut().expand(j);
                    }
                    self.combine(m, pass, at, c, &mut made)?;
                    last_row = Some(made[&c.out]);
                    continue;
                }
                if let Op::Linear { x, .. } = &self.ops[at]
                    && let Some(all) = self.fused.shared.get(x)
                    && let Some(rows) = self.joint(m, pass, il, all, made[x])
                {
                    made.extend(rows);
                    if made.has(&at) {
                        continue;
                    }
                }
                let (mut t, mass) = self.build(m, pass, il, at, &made)?;
                if let Some(&by) = self.fused.scaled.get(&at) {
                    t = pass.ctx.scale(t, by);
                }
                t = self.written(m, pass, il, at, t, &made);
                made.insert(at, t);
                // The part that names it follows its attention, maybe in a later layer.
                if let Some(mass) = mass {
                    let of = |o: &Op| matches!(o, Op::Mass { of } if *of == at);
                    let parts = self.ops.iter().enumerate().filter(|(_, o)| of(o));
                    made.extend(parts.map(|(i, _)| (i, mass)));
                }
            }
            reading = [reading[1], None];
            if il + 1 == end
                && let (Some(node), Some(row)) = (reading[0].take(), last_row)
            {
                let j = read_ahead::join(pass.ctx, row, node);
                pass.graph.borrow_mut().expand(j);
            }
            match self.leaves(il) {
                // Streams go on as they are.
                Some(_) if !whole && il + 1 != end => {}
                Some(v) => {
                    x = self.flatten(m, pass, v, &mut made);
                    pass.tap.tap("l_out", il, x);
                    if capture.contains(&il) {
                        hidden.push((il, x));
                    }
                }
                None if capture.contains(&il) => {
                    return Err(ModelError::Unsupported(format!(
                        "reading what layer {il} makes, which is more than one value,"
                    )));
                }
                None => {}
            }
        }
        if let Some(rows) = pass.out_rows.filter(|_| last && made.n == pass.n) {
            x = pass.ctx.get_rows(x, rows);
        }
        Ok((x, hidden))
    }

    /// The last matrix and what follows it, where that reads numbers of its own; else the core's
    /// head and [`Self::logits`].
    fn head<'a>(
        &self,
        m: &'a Model,
        ctx: &'a Context,
        x: Tensor<'a>,
    ) -> Result<Option<(Tensor<'a>, Tensor<'a>)>, ModelError> {
        if !(self.ops[self.head..].iter()).any(|o| matches!(o, Op::Fixed { .. })) {
            return Ok(None);
        }
        let name = match m.w("output.weight") {
            Ok(_) => "output.weight",
            Err(_) => "token_embd.weight",
        };
        let mut t = m.mm(ctx, name, x)?;
        for op in &self.ops[self.head + 1..] {
            t = match *op {
                Op::Fixed { how, y, fit, .. } => two(
                    ctx,
                    how,
                    t,
                    m.w(&self.name_in(y, self.layers.len() - 1))?,
                    self.vocab() as i64,
                    fit,
                ),
                _ => plain(ctx, op, t),
            };
        }
        Ok(Some((t, self.head_argmax(ctx, t, m.w(name)?))))
    }

    /// What the form does with the logits behind its last matrix.
    fn logits<'a>(&self, ctx: &'a Context, logits: Tensor<'a>) -> Tensor<'a> {
        (self.ops[self.head + 1..].iter()).fold(logits, |t, op| plain(ctx, op, t))
    }
}

/// `x` (`[size, n]`) and `y`, whose rows are fixed (`[.., 1]`) or one per token.
fn two<'a>(
    ctx: &'a Context,
    how: Two,
    x: Tensor<'a>,
    y: Tensor<'a>,
    size: i64,
    fit: Fit,
) -> Tensor<'a> {
    let n = x.ne()[1];
    let many = y.ne()[0];
    let rows = y.ne()[1];
    let (a, b) = match fit {
        Fit::Tile if many == size => (x, y),
        Fit::Tile => (
            ctx.reshape_3d(x, many, size / many, n),
            ctx.reshape_3d(y, many, 1, rows),
        ),
        Fit::Stand(s) => (
            ctx.reshape_3d(x, s as i64, size / s as i64, n),
            ctx.reshape_3d(y, 1, many, rows),
        ),
    };
    let r = match how {
        Two::Mul => ctx.mul(a, b),
        Two::Add => ctx.add(a, b),
        Two::Sub => ctx.sub(a, b),
        Two::Div => ctx.div(a, b),
    };
    if r.ne()[..2] == [size, n] {
        r
    } else {
        ctx.reshape_2d(r, size, n)
    }
}

/// The parts that are functions of one row alone, number by number.
fn plain<'a>(ctx: &'a Context, op: &Op, x: Tensor<'a>) -> Tensor<'a> {
    match *op {
        Op::Scale { by, .. } => ctx.scale(x, by),
        Op::Shift { by, .. } => ctx.scale_bias(x, 1.0, by),
        Op::Clamp { min, max, .. } => ctx.clamp(x, min, max),
        Op::Act(f, _) => act(ctx, f, x),
        _ => unreachable!("checked by Form::read"),
    }
}

/// Refuses a step that checks drafts: a [`Hash`] would need the tokens before each of them.
fn no_drafts(pass: &Pass<'_>) -> Result<(), ModelError> {
    if pass.shape.iter().any(|g| g.verify) {
        let what = "drafts for a model that looks at the tokens before each one";
        return Err(ModelError::Unsupported(what.into()));
    }
    Ok(())
}

/// `x`, its rows one behind the other in memory.
fn whole<'a>(ctx: &'a Context, x: Tensor<'a>) -> Tensor<'a> {
    if x.is_contiguous() { x } else { ctx.cont(x) }
}

impl Form {
    fn hashes(&self) -> impl Iterator<Item = (Val, &Hash)> {
        (self.ops.iter().enumerate()).filter_map(|(at, o)| match o {
            Op::Hash(h) => Some((at, h)),
            _ => None,
        })
    }

    /// Those whose places some part of the graph reads: more than tables in host memory do.
    fn seen_hashes(&self) -> impl Iterator<Item = (Val, &Hash)> {
        self.known
            .seen
            .iter()
            .filter_map(|&at| match &self.ops[at] {
                Op::Hash(h) => Some((at, h)),
                _ => None,
            })
    }

    /// What part `at` reads of a table in host memory: its numbers of the step's rows.
    fn looked_up<'a>(&self, pass: &Pass<'a>, at: Val) -> Option<Result<Tensor<'a>, ModelError>> {
        let i = self.in_ram.iter().position(|t| t.at == at)?;
        if self.in_ram[i].hash.is_some()
            && let Err(e) = no_drafts(pass)
        {
            return Some(Err(e));
        }
        let Some(rows) = pass.ple else {
            let what = "a second token table in this pass";
            return Some(Err(ModelError::Unsupported(what.into())));
        };
        let (es, size) = (rows.element_size(), self.size[at] as i64);
        let from: usize = self.in_ram[..i].iter().map(|t| self.size[t.at]).sum();
        Some(Ok(match self.in_ram.len() {
            1 => rows,
            _ => (pass.ctx).view_2d(rows, [size, pass.n], rows.nb()[1], from * es),
        }))
    }

    /// The matrices of layer `il` before (0) or behind (1) the part that looks at other tokens.
    fn read_next<'a>(&self, m: &'a Model, il: usize, half: usize, n: i64) -> Vec<Tensor<'a>> {
        let names = self.fused.ahead.get(il).map_or(&[][..], |a| &a[half]);
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        m.read_ahead_named(il, &names, n)
    }

    /// The last part of layer `il` that looks at other tokens than its own, or at the step's
    /// tokens themselves; none behind it does.
    fn last_look(&self, il: usize) -> Option<Val> {
        self.layers[il].clone().rfind(|&at| match &self.ops[at] {
            _ if self.fused.attends.contains_key(&at) => true,
            _ if self.fused.rules.contains_key(&at) => true,
            _ if self.fused.memory.as_ref().is_some_and(|x| x.last == at) => true,
            Op::Embed { .. }
            | Op::Positions { .. }
            | Op::Listed { .. }
            | Op::Hash(_)
            | Op::Rotate { .. }
            | Op::Attention(_)
            | Op::Mass { .. }
            | Op::Recent { .. }
            | Op::ShortConv { .. }
            | Op::Scan(_)
            | Op::Delta(_) => true,
            _ => self.in_ram.iter().any(|t| t.at == at),
        })
    }

    /// The values parts of layer `il` read, and those read behind it.
    fn read_from(&self, il: usize) -> BTreeSet<Val> {
        let own = self.layers[il].clone().flat_map(|o| self.ops[o].reads());
        own.chain(self.across(self.layers[il].end)).collect()
    }

    /// Whether some layer's attention only runs over a gathered cache.
    fn gathers(&self) -> bool {
        self.known.gathers
    }

    /// Part `at` of layer `il` over the values `made` so far, each `[numbers, tokens]`; of an
    /// attention also the [`Op::Mass`] some part reads.
    fn build<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        at: usize,
        made: &Made<'a>,
    ) -> Result<(Tensor<'a>, Option<Tensor<'a>>), ModelError> {
        let (ctx, n) = (pass.ctx, made.n);
        let size = self.size[at] as i64;
        if let Some(g) = self.fused.gated.get(&at) {
            return Ok((self.gated(m, pass, il, g, made)?, None));
        }
        if let Some(u) = self.fused.units.get(&at) {
            return Ok((self.unit(pass, u, made), None));
        }
        if let Some(x) = self.fused.attends.get(&at) {
            return Ok((m.attention(pass, il, whole(ctx, made[x]))?, None));
        }
        if let Some(x) = self.fused.rules.get(&at) {
            if pass.shape.iter().any(|g| g.verify) {
                return Err(ModelError::Unsupported(carried::NO_DRAFTS.into()));
            }
            return Ok((m.delta_net(pass, il, whole(ctx, made[x]))?, None));
        }
        if let Some(e) = self.fused.experts.get(&at) {
            return Ok((self.mixture(m, pass, il, e, made)?, None));
        }
        if let Some(s) = self.fused.split.get(&at) {
            let name = self.part_name(il, s.w, &s.rows);
            let (all, from) = (self.size[s.x] as i64, m.w(&name)?.ne()[0]);
            let x = ctx.reshape_3d(whole(ctx, made[&s.x]), from, all / from, n);
            let y = m.mm_id(ctx, &name, x, made[&s.ids])?;
            return Ok((ctx.reshape_2d(whole(ctx, y), size, n), None));
        }
        if self.fused.same.contains(&at) {
            return Ok((made[&self.ops[at].reads()[0]], None));
        }
        if let Some(rows) = self.looked_up(pass, at) {
            return Ok((rows?, None));
        }
        let of = |v: Val| made[&v];
        let fixed = |n: Num| m.w(&self.name_in(n, il));
        // The row in blocks of `width`: `[width, blocks, tokens]`, as it is for one block.
        let blocks = |v: Val, width: usize| match (width as i64, self.size[v] as i64) {
            (w, all) if w == all => of(v),
            (w, all) => ctx.reshape_3d(whole(ctx, of(v)), w, all / w, n),
        };
        let flat = |x: Tensor<'a>| {
            if x.ne()[2] == 1 && x.ne()[0] == size {
                x
            } else {
                ctx.reshape_2d(x, size, n)
            }
        };
        let t = match &self.ops[at] {
            Op::Tokens => unreachable!("no part of a layer"),
            Op::Embed { w } => {
                let tokens = pass.tokens.ok_or_else(|| {
                    ModelError::Unsupported("a second token table in this pass".into())
                })?;
                ctx.get_rows(fixed(Num::Weight(*w))?, tokens)
            }
            Op::Positions { table, last } => {
                let mut pos = ctx.view_1d(pass.pos, n, 0);
                if let Some(last) = last {
                    let p = ctx.cast(pos, types::F32);
                    pos = ctx.cast(ctx.clamp(p, 0.0, *last as f32), types::I32);
                }
                let t = fixed(*table)?;
                ctx.get_rows(ctx.reshape_2d(t, size, t.elements() as i64 / size), pos)
            }
            Op::Listed { w } => {
                let tokens = pass.tokens.ok_or_else(|| {
                    ModelError::Unsupported("a table by tokens in this pass".into())
                })?;
                ctx.get_rows(fixed(Num::Weight(*w))?, tokens)
            }
            Op::Hash(_) => {
                no_drafts(pass)?;
                let nth = self.seen_hashes().position(|(o, _)| o == at).unwrap_or(0);
                let nth = self.sparse_inputs() + nth;
                // Joined as they are: ggml-cuda joins no whole numbers.
                let bits = |t: Tensor<'a>, ty| {
                    let [a, b, c, d] = t.ne();
                    ctx.reinterpret(t, ty, [a, b, c, d])
                };
                match &pass.group[..] {
                    [one] => one[nth],
                    all => {
                        let parts = all.iter().map(|g| bits(g[nth], types::F32)).collect();
                        bits(m.concat_cols(ctx, parts), types::I32)
                    }
                }
            }
            &Op::Tables { a, b, inner } => {
                let (rows, cols) = (self.size[a] / inner, self.size[b] / inner);
                let (rows, cols, inner) = (rows as i64, cols as i64, inner as i64);
                let a = ctx.reshape_3d(whole(ctx, of(a)), inner, rows, n);
                let b = ctx.reshape_3d(whole(ctx, of(b)), cols, inner, n);
                flat(ctx.mul_mat(ctx.cont(ctx.transpose(b)), a))
            }
            Op::Linear { x, w, .. } => m.mm(ctx, &self.name(Num::Weight(*w)), of(*x))?,
            &Op::Experts {
                x, w, ids, n: k, ..
            } => {
                let (k, all) = (k as i64, self.size[x] as i64);
                let name = self.name(Num::Weight(w));
                let each = all / m.w(&name)?.ne()[0];
                let x = ctx.reshape_3d(whole(ctx, of(x)), all / each, each, n);
                debug_assert!(each == 1 || each == k);
                flat(m.mm_id(ctx, &name, x, of(ids))?)
            }
            &Op::Norm {
                x,
                width,
                eps,
                center,
            } => {
                let x = blocks(x, width);
                flat(if center {
                    ctx.norm(x, eps)
                } else {
                    ctx.rms_norm(x, eps)
                })
            }
            &Op::Fixed {
                how: Two::Mul,
                x,
                y,
                fit: Fit::Tile,
            } if self.plain_norm(x, y) => flat(self.weighted_norm(pass, x, fixed(y)?, made)),
            &Op::Fixed { how, x, y, fit } => two(ctx, how, whole(ctx, of(x)), fixed(y)?, size, fit),
            &Op::Pair { how, a, b, fit } => {
                two(ctx, how, whole(ctx, of(a)), whole(ctx, of(b)), size, fit)
            }
            &Op::Rotate {
                x,
                width,
                dims,
                pairs,
                offset,
                freq,
                scale,
            } => {
                let w = width as i64;
                let x = ctx.reshape_3d(whole(ctx, of(x)), w, size / w, n);
                // Angle = position / factor: with base 1 the factors alone say the frequencies.
                let factors = match freq {
                    Turn::Known(freq) => m.w(&self.freq_name(il, freq))?,
                    Turn::Made(factors) => fixed(factors)?,
                };
                let mut pos = ctx.view_1d(pass.pos, n, 0);
                if offset != 0 {
                    let p = ctx.cast(pos, types::F32);
                    pos = ctx.cast(ctx.scale_bias(p, 1.0, offset as f32), types::I32);
                }
                let mode = match pairs {
                    Pairs::Next => ROPE_NEXT,
                    Pairs::Half => ROPE_HALF,
                };
                let x = ctx.rope_ext(x, pos, Some(factors), dims as i32, mode, 0, 1.0, 1.0);
                flat(match (scale == 1.0, dims == width) {
                    (true, _) => x,
                    (_, true) => ctx.scale(x, scale),
                    // The turned numbers alone are scaled.
                    _ => {
                        let part = |at: usize, to: usize| {
                            let ne = [(to - at) as i64, size / w, n];
                            let nb = [x.nb()[1], x.nb()[2]];
                            ctx.cont(ctx.view_3d(x, ne, nb, at * x.element_size()))
                        };
                        ctx.concat(ctx.scale(part(0, dims), scale), part(dims, width), 0)
                    }
                })
            }
            op @ (Op::Scale { x, .. }
            | Op::Shift { x, .. }
            | Op::Clamp { x, .. }
            | Op::Act(_, x)) => plain(ctx, op, whole(ctx, of(*x))),
            &Op::Cut {
                x, at, to, width, ..
            } => {
                let x = blocks(x, width);
                let (rows, part) = (x.ne()[1] * x.ne()[2] / n, (to - at) as i64);
                let nb = [x.nb()[1], x.nb()[1] * rows as usize];
                let part = ctx.view_3d(x, [part, rows, n], nb, at * x.element_size());
                ctx.cont_2d(part, size, n)
            }
            Op::Join(xs) => {
                let parts = xs.iter().map(|&(x, w)| {
                    let rows = self.size[x] as i64 / w as i64;
                    ctx.reshape_3d(whole(ctx, of(x)), w as i64, rows, n)
                });
                flat(
                    parts
                        .reduce(|a, b| ctx.concat(a, b, 0))
                        .expect("a `join` of values"),
                )
            }
            &Op::Repeat { x, n: times } => {
                let one = self.size[x] as i64;
                let x = ctx.reshape_3d(whole(ctx, of(x)), one, 1, n);
                flat(ctx.repeat_4d(x, [one, times as i64, n, 1]))
            }
            &Op::Turn { x, a, b, d } => {
                let x = ctx.reshape_4d(whole(ctx, of(x)), [d as i64, b as i64, a as i64, n]);
                ctx.cont_2d(ctx.permute(x, [0, 2, 1, 3]), size, n)
            }
            &Op::Softmax { x, width } => flat(ctx.soft_max(blocks(x, width))),
            &Op::Sum { x, width } => {
                let x = ctx.reshape_3d(whole(ctx, of(x)), width as i64, size, n);
                flat(ctx.sum_rows(x))
            }
            &Op::Fold { x, n: many } => {
                let x = ctx.reshape_3d(whole(ctx, of(x)), size, many as i64, n);
                flat(ctx.sum_rows(ctx.cont(ctx.permute(x, [1, 0, 2, 3]))))
            }
            &Op::Top { x, n: k, width } => {
                let ids = ctx.argsort_top_k(blocks(x, width), k as i32);
                if width == self.size[x] {
                    ids
                } else {
                    ctx.reshape_2d(whole(ctx, ids), size, n)
                }
            }
            &Op::Take { x, ids, width } => {
                let (w, all) = (width as i64, self.size[x] as i64);
                let x = ctx.reshape_4d(whole(ctx, of(x)), [1, w, all / w, n]);
                let b = all / w;
                let x = if b == 1 {
                    ctx.reshape_3d(x, 1, w, n)
                } else {
                    x
                };
                let ids = match b {
                    1 => of(ids),
                    _ => ctx.reshape_3d(of(ids), size / b, b, n),
                };
                ctx.reshape_2d(ctx.get_rows(x, ids), size, n)
            }
            &Op::Rows { table, ids: many } => {
                let ids = ctx.reshape_1d(whole(ctx, of(many)), self.size[many] as i64 * n);
                let (t, row) = (fixed(table)?, size / self.size[many] as i64);
                let t = ctx.reshape_2d(t, row, t.ne()[0] * t.ne()[1] / row);
                ctx.reshape_2d(ctx.get_rows(t, ids), size, n)
            }
            &Op::Only {
                x,
                ids,
                width,
                others,
                fill,
            } => {
                let x = ctx.reshape_3d(whole(ctx, of(x)), width as i64, size / width as i64, n);
                let k = self.size[ids] as i64;
                // One number per block: to add (0 or minus infinity), or to multiply by.
                let (keep, away) = if fill == 0.0 {
                    (1.0, 0.0)
                } else {
                    (0.0, f32::NEG_INFINITY)
                };
                let (named, rest) = if others { (away, keep) } else { (keep, away) };
                let one = |k: i64| {
                    let nb = [x.element_size(), x.nb()[1]];
                    ctx.cont(ctx.view_3d(ctx.reshape_2d(x, size, n), [1, k, n], nb, 0))
                };
                let mask = ctx.fill(one(size / width as i64), rest);
                let mask = ctx.set_rows(mask, ctx.fill(one(k), named), of(ids));
                flat(if fill == 0.0 {
                    ctx.mul(x, mask)
                } else {
                    ctx.add(x, mask)
                })
            }
            &Op::Drop { x, by, above } => {
                let over = ctx.step(ctx.scale_bias(whole(ctx, of(by)), 1.0, -above));
                // 0 where it stays, the logarithm of 0 where it goes.
                ctx.add(of(x), ctx.log(ctx.scale_bias(over, -1.0, 1.0)))
            }
            Op::Mass { .. } => made[&at],
            &Op::Blocks {
                x,
                w,
                n: many,
                turned,
            } => {
                let many = many as i64;
                let (from, to) = (self.size[x] as i64 / many, size / many);
                let w = fixed(Num::Weight(w))?;
                let w = match turned {
                    true => ctx.cont(ctx.transpose(ctx.reshape_3d(w, to, from, many))),
                    false => ctx.reshape_3d(w, from, to, many),
                };
                // One product per matrix, over all tokens.
                let x = ctx.reshape_3d(whole(ctx, of(x)), from, many, n);
                let y = ctx.mul_mat(w, ctx.cont(ctx.permute(x, [0, 2, 1, 3])));
                ctx.cont_2d(ctx.permute(y, [0, 2, 1, 3]), size, n)
            }
            Op::Recent { .. } | Op::ShortConv { .. } | Op::Scan(_) | Op::Delta(_) => {
                self.carry(m, pass, il, at, made)?
            }
            Op::Attention(a) => return self.attention(m, pass, il, a, made),
        };
        Ok((t, None))
    }

    /// Blocks over their root mean square times weights and a gate: ggml's three parts in the
    /// shapes ggml-cuda computes two of at once, and for a matrix that reads the row as BF16, that
    /// from one kernel with the same numbers.
    fn gated<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        g: &Gated,
        made: &Made<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let (ctx, n) = (pass.ctx, made.n);
        let (size, width) = (self.size[g.x] as i64, g.width as i64);
        let (x, z) = (whole(ctx, made[&g.x]), whole(ctx, made[&g.z]));
        let w = m.w(&self.name_in(g.w, il))?;
        let blocks = ctx.reshape_3d(x, width, size / width, n);
        let normed = ctx.mul(ctx.rms_norm(blocks, g.eps), w);
        let gate = if g.silu { ctx.silu(z) } else { ctx.sigmoid(z) };
        let y = ctx.mul(ctx.reshape_2d(normed, size, n), gate);
        let x = ctx.reshape_2d(x, size, n);
        if fused::gated_norm_bf16_fits(x, w, z, width, n) {
            let b = fused::gated_norm_bf16(ctx, x, w, z, width, g.eps, g.silu);
            ctx.set_shared_cast(y, types::BF16, b);
        }
        Ok(y)
    }

    /// The matrices `all` of `x`, or the two largest of them, in one launch where a kernel of
    /// Legion's takes them together (small steps), with the same numbers.
    fn joint<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        all: &[(Val, usize)],
        x: Tensor<'a>,
    ) -> Option<Vec<(Val, Tensor<'a>)>> {
        let take = |some: &[(Val, usize)]| {
            let layer = format!("blk.{il}.");
            let names: Option<Vec<String>> = (some.iter())
                .map(|&(_, w)| Some(self.name(Num::Weight(w)).strip_prefix(&layer)?.into()))
                .collect();
            let names = names?;
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            let rows = m.lmm_dense(pass.ctx, il, &names, x)?;
            Some(some.iter().map(|s| s.0).zip(rows).collect())
        };
        let two = || (all.len() > 2).then(|| take(&all[..2])).flatten();
        take(all).or_else(two)
    }

    /// The parts of `v` in place where it is a cut of every block of another row: `[part, blocks,
    /// tokens]`, one block's `[part, tokens]`.
    fn in_place<'a>(&self, ctx: &'a Context, v: Val, made: &Made<'a>) -> Option<Tensor<'a>> {
        let v = if self.fused.same.contains(&v) {
            self.ops[v].reads()[0]
        } else {
            v
        };
        let Op::Cut { x, at, to, width } = self.ops[v] else {
            return None;
        };
        let t = made.get(&x).filter(|t| t.is_contiguous())?;
        let (es, blocks) = (t.element_size(), self.size[x] / width);
        let n = t.elements() as i64 / self.size[x] as i64;
        let (part, row) = ((to - at) as i64, width * es);
        Some(match blocks {
            1 => ctx.view_2d(*t, [part, n], row, at * es),
            _ => ctx.view_3d(*t, [part, blocks as i64, n], [row, row * blocks], at * es),
        })
    }

    /// Whether `y` are the weights of a norm `x`, one per number of a block.
    fn plain_norm(&self, x: Val, y: Num) -> bool {
        matches!(self.ops[x], Op::Norm { width, center: false, .. } if self.count(y) == width)
    }

    /// The norm `at` times its weights `w`, in the shapes ggml-cuda computes both of at once.
    /// The matrices that read a whole row as BF16 get it from one kernel with the same numbers.
    fn weighted_norm<'a>(
        &self,
        pass: &Pass<'a>,
        at: Val,
        w: Tensor<'a>,
        made: &Made<'a>,
    ) -> Tensor<'a> {
        let (ctx, n) = (pass.ctx, made.n);
        let Op::Norm { x, width, eps, .. } = self.ops[at] else {
            unreachable!("asked by plain_norm")
        };
        let (width, size) = (width as i64, self.size[x] as i64);
        let part = self.in_place(ctx, x, made).filter(|p| p.ne()[0] == width);
        let row = || whole(ctx, made[&x]);
        let blocks = match (part, size == width) {
            (Some(p), _) => p,
            (None, true) => row(),
            (None, false) => ctx.reshape_3d(row(), width, size / width, n),
        };
        let y = ctx.mul(ctx.rms_norm(blocks, eps), w);
        if size == width && fused::rms_norm_bf16_fits(blocks, w) {
            ctx.set_shared_cast(y, types::BF16, fused::rms_norm_bf16(ctx, blocks, w, eps));
        }
        y
    }

    /// A function of one row times another one: ggml's op for both, which ggml-cuda computes
    /// together with the two matrices before it in small steps. The matrix that reads the
    /// product as BF16 gets it from one kernel with the same numbers.
    fn unit<'a>(&self, pass: &Pass<'a>, u: &Unit, made: &Made<'a>) -> Tensor<'a> {
        let ctx = pass.ctx;
        let gate = whole(ctx, made[&u.gate]);
        if u.f != Act::Silu
            && let Some(row) = (self.in_place(ctx, u.row, made))
                .filter(|r| r.ne()[..2] == [self.size[u.row] as i64, made.n])
        {
            return ctx.mul(act(ctx, u.f, gate), row);
        }
        let row = whole(ctx, made[&u.row]);
        let y = match u.f {
            Act::Silu => ctx.swiglu_split(gate, row),
            Act::GeluTanh => ctx.geglu_split(gate, row),
            f => ctx.mul(row, act(ctx, f, gate)),
        };
        if matches!(u.f, Act::Silu | Act::Sigmoid) {
            let gate = self.in_place(ctx, u.gate, made).unwrap_or(gate);
            if fused::gate_bf16_fits(gate, row) {
                let b = fused::gate_bf16(ctx, gate, row, u.f == Act::Silu);
                ctx.set_shared_cast(y, types::BF16, b);
            }
        }
        y
    }

    /// Layer `il`'s attention: its keys and values into the cache, unless an earlier layer's are
    /// the same, then its queries over it.
    fn attention<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        a: &Attention,
        made: &Made<'a>,
    ) -> Result<(Tensor<'a>, Option<Tensor<'a>>), ModelError> {
        let (ctx, n, c) = (pass.ctx, pass.n, self.cache(il));
        let head = c.head as i64;
        // `[numbers, heads, tokens]`, zeros behind each head's own numbers.
        let row = |x: Val, heads: usize| {
            let own = (self.size[x] / heads) as i64;
            let t = ctx.reshape_3d(whole(ctx, made[&x]), own, heads as i64, n);
            match (head - own) as i32 {
                0 => t,
                rest => ctx.pad(t, [rest, 0, 0, 0]),
            }
        };
        if self.cache_of(il) == il {
            let (mut k, mut v) = (row(a.k, a.stored), row(a.v, a.stored));
            if let Some(l) = &a.also {
                k = ctx.concat(k, row(l.k, a.stored), 1);
                v = ctx.concat(v, row(l.v, a.stored), 1);
            }
            if let Some(choose) = &a.choose {
                // One key of its own width in the heads behind the others.
                let (own, more) = (self.size[choose.k] as i64, (c.more - c.also) as i64);
                let t = whole(ctx, made[&choose.k]);
                let t = match (head * more - own) as i32 {
                    0 => t,
                    rest => ctx.pad(t, [rest, 0, 0, 0]),
                };
                k = ctx.concat(k, ctx.reshape_3d(t, head, more, n), 1);
                v = ctx.pad(v, [0, more as i32, 0, 0]);
            }
            pass.write_kv(&mut pass.graph.borrow_mut(), il, k, v);
        }
        let heads = a.heads as i64;
        let q = row(a.q, a.heads);
        let (o, mass) = if self.attends_itself(il) {
            let rows = attend::Rows {
                q: ctx.reshape_2d(q, head * heads, n),
                sink: match a.sink {
                    Some(Sink::Row(x)) => Some(whole(ctx, made[&x])),
                    _ => None,
                },
                choose: (a.choose.as_ref()).map(|c| {
                    let w = c.weight.map(|w| whole(ctx, made[&w]));
                    (whole(ctx, made[&c.q]), w)
                }),
            };
            self.attend(m, pass, il, rows, self.has_mass(il))?
        } else {
            let o = m.window_attend(pass, il, a.window > 0, heads, q, a.scale)?;
            (o, None)
        };
        let own = (self.size[a.v] / a.stored) as i64;
        if own == head {
            return Ok((o, mass));
        }
        let es = o.element_size();
        let nb = [head as usize * es, o.nb()[1]];
        let o = ctx.view_3d(o, [own, heads, n], nb, 0);
        Ok((ctx.cont_2d(o, own * heads, n), mass))
    }
}

fn act<'a>(ctx: &'a Context, f: Act, x: Tensor<'a>) -> Tensor<'a> {
    match f {
        Act::Silu => ctx.silu(x),
        Act::Sigmoid => ctx.sigmoid(x),
        Act::Relu => ctx.relu(x),
        Act::Tanh => ctx.tanh(x),
        Act::Gelu => ctx.gelu_erf(x),
        Act::GeluTanh => ctx.gelu(x),
        Act::Softplus => ctx.softplus(x),
        Act::Exp => ctx.exp(x),
        Act::Sqrt => ctx.sqrt(x),
        Act::Abs => ctx.abs(x),
        Act::Sign => ctx.sgn(x),
        Act::Step => ctx.step(x),
        Act::Expm1 => ctx.expm1(x),
        Act::Log => ctx.log(x),
        Act::Over => ctx.div(ctx.fill(x, 1.0), x),
    }
}

#[cfg(test)]
mod tests;
