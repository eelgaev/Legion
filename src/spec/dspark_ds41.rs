//! DSpark for DeepSeek-V4.1-Flash (#1408): `--spec dspark --spec-draft <drafter GGUF>` with a
//! `deepseek41` target and a drafter in llama.cpp's `dflash` architecture whose blocks are
//! DeepSeek-V4.1 blocks (`dflash.hyper_connection.count > 0`, `single_pass`), such as unsloth's
//! `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`.
//!
//! The network is llama.cpp's `graph_dsv41` (MIT, `src/models/dspark.cpp`):
//!
//! - **Take-in.** The target's captured rows (the stream means of the outputs of
//!   `dflash.target_layers` minus one, [`crate::model::deepseek41`]'s captures) joined per
//!   position, through `fc` and the RMS norm `enc.output_norm`, give every block's keys:
//!   `rms(attn_kv_a_norm)(attn_kv · x)`, roped, into that block's latent ring. Each joined row
//!   is RMS-normed (no weight) before `fc`, which the norm after it makes the same keys up to
//!   rounding: the raw rows overflowed the GEMM's F16 rounding of `x`.
//! - **Gate.** By default it drafts only while one sequence decodes (`--spec-max-batch` 2,
//!   [`crate::engine::lm`]'s `default_dspark_max_batch`): verify steps of more leave the
//!   experts' matvec range.
//! - **The block** `[last token, mask x (n - 1)]` at positions `P .. P + n` runs through the
//!   blocks as the target's layers do: hyper-connections over `hc` streams, single-pass (the
//!   attention reads the previous block's FFN pre-mix, stream 0 at the first; the head
//!   collapses with the last FFN pre-mix), MLA with a low-rank q and one 512-wide latent for
//!   keys and values, plain RoPE on the last dims, sinks, the grouped low-rank output, and the
//!   `sqrt(softplus)` MoE (MXFP4 experts through [`expert_mv`]) with a shared expert. The
//!   attention is not causal: every block query sees the window of the last token (the
//!   `sliding_window` positions before `P`) and every key of the block.
//! - **Head.** The target's output head over `rms(output_norm)`, then the Markov chain:
//!   position `i`'s logits plus `markov_w2 · markov_w1[previous]`, greedy, the previous token
//!   starting at the last token (`sample_from_anchor`). The confidence head is not read.
//!
//! The keys live in rings ([`Ds41Dspark`]): per sequence and block, positions `p` at cell
//! `(p / KV_BLOCK) % entries` of the sequence's entries, long enough for the window and a block.
//! Rejected positions are written again before any block reads them, so a rollback only
//! moves the sequence's end back.

use std::collections::HashMap;
use std::path::Path;

use crate::ggml::{Backend, ComputeAllocator, Context, Tensor, gpu_device, types};
use crate::gguf::GgufFile;
use crate::model::core::{KV_BLOCK, expert_mv};
use crate::model::deepseek41::ops::{self as ds4, Rope};
use crate::model::glm5next::ops as glm;
use crate::spec::dflash::weights::{Source, Store, load_from_gguf};
use crate::spec::{DraftRequest, DraftWeights, ModelDrafter, SeqId, TargetInfo};

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod tiny;

/// Nodes of one graph (a few dozen a block, the Markov chain's a position).
const GRAPH_SIZE: usize = 4096;
/// The most tokens one expert matvec takes ([`expert_mv::EXACT_MAX_TOKENS`]).
const MOE_CHUNK: i64 = expert_mv::EXACT_MAX_TOKENS;

/// Whether `draft` is a DeepSeek-V4.1 DSpark drafter (this module's), not a DFlash-style one.
pub fn is_ds41(draft: Option<&Path>) -> bool {
    let Some(path) = draft.filter(|p| p.extension().is_some_and(|e| e == "gguf")) else {
        return false;
    };
    let Ok(g) = GgufFile::open(path) else {
        return false;
    };
    g.architecture().as_deref() == Some("dflash")
        && g.get("dflash.hyper_connection.count")
            .and_then(|v| v.as_u64())
            .is_some_and(|v| v > 0)
}

/// The target layers the drafter at `path` reads, from its metadata alone
/// ([`crate::spec::dflash::taps_of`]).
pub fn layers_of(path: &Path) -> Result<Vec<usize>, String> {
    let g = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let cfg = Config::from_gguf(&g).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(cfg.target_layers)
}

/// The drafter's settings, from its GGUF.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub n_layer: usize,
    pub n_embd: i64,
    pub n_head: i64,
    /// The latent (key and value) width.
    pub head: i64,
    pub n_rot: i64,
    pub rope_base: f32,
    pub q_lora: i64,
    pub o_groups: i64,
    pub o_lora: i64,
    /// Positions before the last token a block sees (`attention.sliding_window`).
    pub window: usize,
    pub n_expert: i64,
    pub n_used: i64,
    pub n_ff: i64,
    pub weights_scale: f32,
    pub weights_norm: bool,
    pub clamp_exp: Vec<f32>,
    pub clamp_shexp: Vec<f32>,
    pub hc: i64,
    pub hc_iters: u32,
    pub hc_eps: f32,
    pub rms_eps: f32,
    /// Positions of a block: the last token and `block - 1` masks.
    pub block: usize,
    /// Target layers whose outputs the take-in reads, in order.
    pub target_layers: Vec<usize>,
    pub mask_token: u32,
}

impl Config {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let arch = g.architecture().unwrap_or_default();
        if arch != "dflash" {
            return Err(format!(
                "architecture `{arch}`, not a DSpark drafter (`dflash`)"
            ));
        }
        let key = |k: &str| g.get(&format!("dflash.{k}"));
        let u = |k: &str| key(k).and_then(|v| v.as_u64());
        let f = |k: &str| key(k).and_then(|v| v.as_f64());
        let b = |k: &str| key(k).and_then(|v| v.as_bool());
        let need = |k: &str| -> Result<u64, String> {
            u(k).ok_or_else(|| format!("metadata `dflash.{k}` is missing"))
        };
        let n_layer = need("block_count")? as usize;
        let list = |k: &str| -> Option<Vec<f64>> {
            let v = key(k)?;
            match v.as_array() {
                Some(a) => a.iter().map(|x| x.as_f64()).collect(),
                None => v.as_f64().map(|x| vec![x; n_layer]),
            }
        };
        if b("hyper_connection.single_pass") != Some(true) {
            return Err(
                "a DeepSeek-V4 DSpark drafter without `hyper_connection.single_pass` (V4's, \
                 with its own hyper-connection head): only V4.1's is implemented"
                    .into(),
            );
        }
        if need("expert_gating_func")? != 4 {
            return Err("the drafter's experts are not routed by sqrt(softplus)".into());
        }
        if list("attention.compress_ratios").is_some_and(|r| r.iter().any(|&r| r != 0.0)) {
            return Err("a drafter block with compressed attention".into());
        }
        if b("sample_from_anchor") == Some(false) {
            return Err("a drafter without `sample_from_anchor` (a bonus-anchor block)".into());
        }
        let per_layer = |k: &str| -> Result<Vec<f32>, String> {
            let v = list(k).unwrap_or_else(|| vec![0.0; n_layer]);
            if v.len() < n_layer {
                return Err(format!(
                    "metadata `dflash.{k}`: {} of {n_layer} layers",
                    v.len()
                ));
            }
            Ok(v[..n_layer].iter().map(|&x| x as f32).collect())
        };
        let target_layers = key("target_layers")
            .and_then(|v| {
                v.as_array()
                    .map(|a| a.iter().map(|x| x.as_u64()).collect::<Option<Vec<_>>>())
            })
            .flatten()
            .ok_or("metadata `dflash.target_layers` is missing")?
            .into_iter()
            // The file names the layers whose inputs are read: layer `i`'s output is layer
            // `i + 1`'s input.
            .map(|l| {
                l.checked_sub(1)
                    .map(|l| l as usize)
                    .ok_or("target layer 0 has no input to read")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let head = need("attention.key_length")? as i64;
        if u("attention.value_length").is_some_and(|v| v as i64 != head)
            || u("attention.head_count_kv").is_some_and(|v| v != 1)
        {
            return Err("a drafter whose keys and values are not one shared latent".into());
        }
        let c = Self {
            n_layer,
            n_embd: need("embedding_length")? as i64,
            n_head: need("attention.head_count")? as i64,
            head,
            n_rot: need("rope.dimension_count")? as i64,
            rope_base: f("rope.freq_base").unwrap_or(10_000.0) as f32,
            q_lora: need("attention.q_lora_rank")? as i64,
            o_groups: need("attention.output_group_count")? as i64,
            o_lora: need("attention.output_lora_rank")? as i64,
            window: need("attention.sliding_window")? as usize,
            n_expert: need("expert_count")? as i64,
            n_used: need("expert_used_count")? as i64,
            n_ff: need("expert_feed_forward_length")? as i64,
            weights_scale: f("expert_weights_scale").unwrap_or(1.0) as f32,
            weights_norm: b("expert_weights_norm").unwrap_or(false),
            clamp_exp: per_layer("swiglu_clamp_exp")?,
            clamp_shexp: per_layer("swiglu_clamp_shexp")?,
            hc: need("hyper_connection.count")? as i64,
            hc_iters: need("hyper_connection.sinkhorn_iterations")? as u32,
            hc_eps: f("hyper_connection.epsilon").unwrap_or(1e-6) as f32,
            rms_eps: f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            block: need("block_size")? as usize,
            target_layers,
            mask_token: g
                .get("tokenizer.ggml.mask_token_id")
                .and_then(|v| v.as_u64())
                .ok_or("metadata `tokenizer.ggml.mask_token_id` is missing")?
                as u32,
        };
        if c.o_groups <= 0
            || c.n_head % c.o_groups != 0
            || c.n_rot > c.head
            || c.block < 2
            || c.window == 0
            || c.n_used > c.n_expert
        {
            return Err(format!("inconsistent drafter settings: {c:?}"));
        }
        Ok(c)
    }

    /// Ring entries (blocks of [`KV_BLOCK`] cells) a sequence holds: the window, a block, and
    /// what [`ds4::attn`] asks of a ring read by a block's queries.
    fn entries(&self) -> usize {
        (self.window + 2 * self.block).div_ceil(KV_BLOCK) + 1
    }

    /// Positions a take-in writes at most, the last ones: more would wrap the ring.
    fn keep(&self) -> usize {
        (self.entries() - 1) * KV_BLOCK
    }
}

/// A sequence's place in the rings and the positions they hold: `from .. end`, contiguous
/// (the last [`Config::keep`] of them in the cells).
#[derive(Debug, Clone, Copy)]
struct SeqState {
    slot: usize,
    from: usize,
    end: usize,
}

/// The weights, the rings and the graphs over them.
struct Net {
    cfg: Config,
    store: Store,
    /// `ring.<il>`: F16 `[head, slots · entries · KV_BLOCK]`.
    rings: Context,
    /// Whether the graphs run on CUDA.
    gpu: bool,
}

pub struct Ds41Dspark {
    net: Net,
    seqs: HashMap<SeqId, SeqState>,
    free: Vec<usize>,
    take_in: Option<ComputeAllocator>,
    draft: Option<ComputeAllocator>,
    backend: Backend,
    /// Passes and their time since the last report ([`Stats::report`]).
    stats: Stats,
    /// Each sequence's last drafts and the position of the token they follow.
    last_drafts: HashMap<SeqId, (usize, Vec<u32>)>,
}

/// The drafter's pass times, logged every [`Stats::EVERY`] draft passes.
#[derive(Default)]
struct Stats {
    takes: u32,
    take_s: f64,
    drafts: u32,
    draft_s: f64,
    /// Of `draft_s`: building and allocating the graph, and running it.
    build_s: f64,
    run_s: f64,
    seqs: u32,
    /// Per block position: drafts the sequence went on to check there, and those it took
    /// (a draft counts once every earlier one of its block matched).
    tried: [u32; 8],
    took: [u32; 8],
}

impl Stats {
    const EVERY: u32 = 256;

    fn report(&mut self) {
        if self.drafts < Self::EVERY {
            return;
        }
        tracing::debug!(
            passes = self.drafts,
            draft_ms = format!("{:.2}", 1e3 * self.draft_s / self.drafts as f64),
            build_ms = format!("{:.2}", 1e3 * self.build_s / self.drafts as f64),
            run_ms = format!("{:.2}", 1e3 * self.run_s / self.drafts as f64),
            seqs_per_pass = format!("{:.2}", self.seqs as f64 / self.drafts as f64),
            take_ins = self.takes,
            take_in_ms = format!("{:.2}", 1e3 * self.take_s / self.takes.max(1) as f64),
            took_by_position = ?self.took,
            tried_by_position = ?self.tried,
            "DSpark drafter passes"
        );
        *self = Self::default();
    }
}

fn allocator(backend: &Backend) -> ComputeAllocator {
    ComputeAllocator::headroom(backend.buffer_type()).with_fresh_plans(true)
}

impl Ds41Dspark {
    /// Loads the drafter at `target.draft` onto the target's device, with the target's token
    /// embeddings and output head.
    pub fn load(target: &TargetInfo, temperature: f32) -> Result<Self, String> {
        let path = target
            .draft
            .as_deref()
            .ok_or("--spec dspark needs --spec-draft <drafter checkpoint>")?;
        let source = Source::open(path)?;
        let Source::Gguf(g) = &source else {
            return Err("a DeepSeek-V4.1 DSpark drafter is read from a GGUF".into());
        };
        let cfg = Config::from_gguf(g).map_err(|e| format!("{}: {e}", path.display()))?;
        if cfg.n_embd as usize != target.n_embd {
            return Err(format!(
                "the drafter is {} wide, the target {}",
                cfg.n_embd, target.n_embd
            ));
        }
        if let Some(&l) = cfg.target_layers.iter().find(|&&l| l >= target.n_layer) {
            return Err(format!(
                "the drafter reads target layer {l}, the target has {} layers",
                target.n_layer
            ));
        }
        if temperature > 0.0 {
            tracing::warn!(
                "the DeepSeek-V4.1 DSpark drafter drafts greedily (its Markov chain in the \
                 graph): --spec-draft-temperature ignored"
            );
        }
        let mut backend = if target.gpu {
            gpu_device()
                .ok_or("no CUDA device (is legion built with --features cuda?)")?
                .init()
                .map_err(|e| e.to_string())?
        } else {
            Backend::cpu().map_err(|e| e.to_string())?
        };
        backend.set_threads(target.threads.clamp(1, 8));
        backend.set_use_ref(target.use_ref);
        let buft = backend.buffer_type();
        let mut store = source.load_share(buft, DraftWeights::Model, None)?;
        store.extend(load_from_gguf(
            &target.model,
            &[
                ("token_embd.weight", "target.token_embd.weight"),
                ("output.weight", "target.output.weight"),
            ],
            buft,
        )?);
        let slots = target.max_seqs.max(1);
        let cells = slots * cfg.entries() * KV_BLOCK;
        let rings = Context::new(cfg.n_layer, 0);
        for il in 0..cfg.n_layer {
            rings
                .new_tensor(types::F16, &[cfg.head, cells as i64])
                .named(&format!("ring.{il}"));
        }
        rings.alloc_tensors(buft).map_err(|e| e.to_string())?;
        rings.clear_buffers(0);
        let net = Net {
            cfg,
            store,
            rings,
            gpu: target.gpu,
        };
        net.check_weights()?;
        tracing::info!(
            layers = net.cfg.n_layer,
            block = net.cfg.block,
            target_layers = ?net.cfg.target_layers,
            slots,
            "DeepSeek-V4.1 DSpark drafter"
        );
        Ok(Self {
            net,
            seqs: HashMap::new(),
            free: (0..slots).rev().collect(),
            take_in: None,
            draft: None,
            backend,
            stats: Stats::default(),
            last_drafts: HashMap::new(),
        })
    }

    pub fn config(&self) -> &Config {
        &self.net.cfg
    }

    /// Takes in the rows `feats` (per position the target layers' rows joined, F32
    /// `[n_embd · layers, n]`) at `cells` / `pos` of the rings.
    fn take_in(&mut self, feats: &[f32], pos: &[i32], cells: &[i32]) -> Result<(), String> {
        let ctx = Context::new(GRAPH_SIZE, GRAPH_SIZE);
        let net = &self.net;
        let (graph, [x_in, pos_in, cells_in]) = net.take_in_graph(&ctx, pos.len())?;
        let alloc = self
            .take_in
            .take()
            .unwrap_or_else(|| allocator(&self.backend));
        ctx.alloc_graph(&graph, alloc).map_err(|e| e.to_string())?;
        x_in.set_f32(feats);
        pos_in.set_i32(pos);
        cells_in.set_i32(cells);
        self.backend.compute(&graph).map_err(|e| e.to_string())?;
        drop(graph);
        self.take_in = ctx.into_allocator();
        Ok(())
    }

    /// Drafts a block of `b` positions for each `(slot, last token, its position)`: the greedy
    /// Markov chain's `b` tokens per sequence.
    fn draft_blocks(
        &mut self,
        seqs: &[(usize, u32, usize)],
        b: usize,
    ) -> Result<Vec<Vec<u32>>, String> {
        let t = std::time::Instant::now();
        let ctx = Context::new(GRAPH_SIZE, GRAPH_SIZE);
        let net = &self.net;
        let (graph, inputs, picks) = net.draft_graph(&ctx, seqs.len(), b)?;
        let alloc = self
            .draft
            .take()
            .unwrap_or_else(|| allocator(&self.backend));
        ctx.alloc_graph(&graph, alloc).map_err(|e| e.to_string())?;
        self.stats.build_s += t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        net.set_draft_inputs(&inputs, seqs, b);
        self.backend.compute(&graph).map_err(|e| e.to_string())?;
        let picks: Vec<Vec<i32>> = picks.iter().map(|p| p.to_i32()).collect();
        self.stats.run_s += t.elapsed().as_secs_f64();
        drop(graph);
        self.draft = ctx.into_allocator();
        Ok((0..seqs.len())
            .map(|s| picks.iter().map(|p| p[s] as u32).collect())
            .collect())
    }
}

/// The draft graph's inputs.
struct DraftInputs<'a> {
    tokens: Tensor<'a>,
    pos: Tensor<'a>,
    qpos: Tensor<'a>,
    cells: Tensor<'a>,
    table: Tensor<'a>,
    last: Tensor<'a>,
}

impl Net {
    /// The tensor `name`, or (a drafter tensor) `name.weight`.
    fn get(&self, name: &str) -> Result<Tensor<'_>, String> {
        self.store
            .get(name)
            .or_else(|| self.store.get(&format!("{name}.weight")))
            .ok_or_else(|| format!("the drafter has no tensor `{name}`"))
    }

    fn lw(&self, il: usize, name: &str) -> Result<Tensor<'_>, String> {
        self.get(&format!("blk.{il}.{name}"))
    }

    fn ring(&self, il: usize) -> Tensor<'_> {
        self.rings
            .tensor(&format!("ring.{il}"))
            .expect("made at load")
    }

    /// Every tensor the graphs read, with the shapes they take.
    fn check_weights(&self) -> Result<(), String> {
        let c = &self.cfg;
        // The shape, or as many values in rows as wide (`attn_output_a` is stored flat).
        let want = |name: &str, t: Tensor<'_>, ne: [i64; 3]| -> Result<(), String> {
            let got = t.ne();
            let n = got.iter().product::<i64>();
            if got[..3] != ne && !(n == ne.iter().product::<i64>() && got[0] == ne[0]) {
                return Err(format!("tensor `{name}` is {got:?}, expected {ne:?}"));
            }
            Ok(())
        };
        let (e, nl) = (c.n_embd, c.target_layers.len() as i64);
        want("fc", self.get("fc")?, [e * nl, e, 1])?;
        let v = self.get("target.output.weight")?.ne()[1];
        want(
            "markov_w1",
            self.get("markov_w1")?,
            [self.get("markov_w1")?.ne()[0], v, 1],
        )?;
        let rank = self.get("markov_w1")?.ne()[0];
        want("markov_w2", self.get("markov_w2")?, [rank, v, 1])?;
        let per_group = c.n_head * c.head / c.o_groups;
        for il in 0..c.n_layer {
            let w = |n: &str| self.lw(il, n);
            want("attn_q_a", w("attn_q_a")?, [e, c.q_lora, 1])?;
            want("attn_q_b", w("attn_q_b")?, [c.q_lora, c.n_head * c.head, 1])?;
            want("attn_kv", w("attn_kv")?, [e, c.head, 1])?;
            want(
                "attn_output_a",
                w("attn_output_a")?,
                [per_group, c.o_lora, c.o_groups],
            )?;
            want(
                "attn_output_b",
                w("attn_output_b")?,
                [c.o_lora * c.o_groups, e, 1],
            )?;
            want(
                "ffn_gate_exps",
                w("ffn_gate_exps")?,
                [e, c.n_ff, c.n_expert],
            )?;
            want("ffn_up_exps", w("ffn_up_exps")?, [e, c.n_ff, c.n_expert])?;
            want(
                "ffn_down_exps",
                w("ffn_down_exps")?,
                [c.n_ff, e, c.n_expert],
            )?;
            for n in [
                "attn_norm",
                "ffn_norm",
                "attn_q_a_norm",
                "attn_kv_a_norm",
                "ffn_gate_inp",
                "exp_probs_b.bias",
                "ffn_gate_shexp",
                "ffn_up_shexp",
                "ffn_down_shexp",
            ] {
                w(n)?;
            }
            self.sinks(il)?;
            for which in ["attn", "ffn"] {
                for s in ["fn", "scale", "base"] {
                    w(&format!("hc_{which}_{s}"))?;
                }
            }
        }
        Ok(())
    }

    fn sinks(&self, il: usize) -> Result<Tensor<'_>, String> {
        self.lw(il, "attn_sinks")
    }

    /// Cell of position `p` of the sequence in `slot`.
    fn cell(&self, slot: usize, p: usize) -> i32 {
        let e = self.cfg.entries();
        ((slot * e + (p / KV_BLOCK) % e) * KV_BLOCK + p % KV_BLOCK) as i32
    }

    /// Block `il`'s hyper-connection mixer `which` (`attn` or `ffn`) over the streams `res`.
    fn hc<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        which: &str,
        res: Tensor<'a>,
    ) -> Result<glm::HcPre<'a>, String> {
        let c = &self.cfg;
        let t = |s: &str| self.lw(il, &format!("hc_{which}_{s}"));
        Ok(glm::hc_pre(
            ctx,
            res,
            t("fn")?,
            t("scale")?,
            t("base")?,
            c.rms_eps,
            c.hc_eps,
            c.hc_iters,
        ))
    }

    fn rope(&self) -> Rope {
        Rope::plain(self.cfg.n_rot, self.cfg.rope_base)
    }

    fn rms<'a>(&'a self, ctx: &'a Context, x: Tensor<'a>, w: Tensor<'a>) -> Tensor<'a> {
        glm::rms_norm(ctx, x, Some(w), self.cfg.rms_eps)
    }

    fn mm<'a>(&'a self, ctx: &'a Context, w: Tensor<'a>, x: Tensor<'a>) -> Tensor<'a> {
        glm::linear(ctx, w, x, 1.0, None)
    }

    /// The block `il`'s keys of `x` (F32 `[n_embd, n]`) at `pos`: F32 `[head, n]`.
    fn keys<'a>(
        &'a self,
        ctx: &'a Context,
        il: usize,
        x: Tensor<'a>,
        pos: Tensor<'a>,
    ) -> Result<Tensor<'a>, String> {
        let (d, n) = (self.cfg.head, x.ne()[1]);
        let kv = self.mm(ctx, self.lw(il, "attn_kv")?, x);
        let kv = self.rms(ctx, kv, self.lw(il, "attn_kv_a_norm")?);
        let kv = ds4::rope(
            ctx,
            ctx.reshape_3d(kv, d, 1, n),
            pos,
            &self.rope(),
            0,
            false,
        );
        Ok(ctx.reshape_2d(kv, d, n))
    }

    /// The take-in graph of `n` positions, and its inputs: the rows (F32 `[n_embd · layers,
    /// n]`), positions and cells.
    fn take_in_graph<'a>(
        &'a self,
        ctx: &'a Context,
        n: usize,
    ) -> Result<(crate::ggml::Graph<'a>, [Tensor<'a>; 3]), String> {
        let c = &self.cfg;
        let n_in = c.n_embd * c.target_layers.len() as i64;
        let input = |ty, ne: &[i64], name: &str| ctx.new_tensor(ty, ne).named(name).as_input();
        let x_in = input(types::F32, &[n_in, n as i64], "features");
        let pos_in = input(types::I32, &[n as i64], "pos");
        let cells_in = input(types::I32, &[n as i64], "cells");
        let mut graph = ctx.new_graph(GRAPH_SIZE);
        // Each row RMS-normed first: the target's stream means (RMS ~30-60 a value) carry
        // outliers the GEMM kernels' F16 rounding of `x` overflows. One scale a row, and
        // `fc` is followed by an RMS norm: the same keys as llama.cpp's F32 product, up to
        // rounding (#1408: first drafts right ~30% -> ~70%, llama.cpp's rate).
        let x = glm::rms_norm(ctx, x_in, None, c.rms_eps);
        let g = self.mm(ctx, self.get("fc")?, x);
        let g = self.rms(ctx, g, self.get("enc.output_norm")?);
        for il in 0..c.n_layer {
            let kv = self.keys(ctx, il, g, pos_in)?;
            graph.expand(ds4::cache_write(
                ctx,
                self.ring(il),
                kv,
                cells_in,
                pos_in,
                0,
                1,
                &[],
            ));
        }
        Ok((graph, [x_in, pos_in, cells_in]))
    }

    /// The draft graph of `ns` blocks of `b` positions: its inputs and the Markov chain's
    /// picks (I32 `[ns]` a position).
    #[allow(clippy::type_complexity)]
    fn draft_graph<'a>(
        &'a self,
        ctx: &'a Context,
        ns: usize,
        b: usize,
    ) -> Result<(crate::ggml::Graph<'a>, DraftInputs<'a>, Vec<Tensor<'a>>), String> {
        let c = &self.cfg;
        let bi = b as i64;
        let n = ns as i64 * bi;
        let (d, nh) = (c.head, c.n_head);
        let entries = c.entries();
        let input = |ty, ne: &[i64], name: &str| ctx.new_tensor(ty, ne).named(name).as_input();
        let inp = DraftInputs {
            tokens: input(types::I32, &[n], "tokens"),
            pos: input(types::I32, &[n], "pos"),
            qpos: input(types::I32, &[n], "query_pos"),
            cells: input(types::I32, &[n], "cells"),
            table: input(types::I32, &[entries as i64, ns as i64], "ring_table"),
            last: input(types::I32, &[ns as i64], "last"),
        };
        let mut graph = ctx.new_graph(GRAPH_SIZE);
        let pos_in = inp.pos;
        let mut res = glm::embed(ctx, self.get("target.token_embd.weight")?, inp.tokens, c.hc);
        let mut mix: Option<Tensor<'a>> = None;
        let scale = 1.0 / (d as f32).sqrt();
        for il in 0..c.n_layer {
            let w = |s: &str| self.lw(il, s);
            let am = self.hc(ctx, il, "attn", res)?;
            let h = ds4::collapse(ctx, res, mix, None);
            let h = self.rms(ctx, h, w("attn_norm")?);

            let qr = self.mm(ctx, w("attn_q_a")?, h);
            let qr = self.rms(ctx, qr, w("attn_q_a_norm")?);
            let q = self.mm(ctx, w("attn_q_b")?, qr);
            let q = ds4::rope(
                ctx,
                ctx.reshape_3d(q, d, nh, n),
                pos_in,
                &self.rope(),
                0,
                false,
            );
            let kv = self.keys(ctx, il, h, pos_in)?;
            let ring = self.ring(il);
            let wrote = ds4::cache_write(ctx, ring, kv, inp.cells, pos_in, 0, 1, &[]);
            graph.expand(wrote);
            // Every query at the block's last position, its window reaching `window` before
            // the block: the last token's window and the whole block, as llama.cpp's
            // block-uniform mask of the first query over the non-causal block.
            let o = ds4::attn(
                ctx,
                q,
                ring,
                inp.table,
                Some((inp.table, entries)),
                inp.qpos,
                self.sinks(il)?,
                None,
                bi,
                scale,
                c.window + b,
                &[wrote],
            );
            let o = ds4::rope(ctx, o, pos_in, &self.rope(), 0, true);
            let g = c.o_groups;
            let o = ctx.reshape_3d(o, d * nh / g, g, n);
            let wa = ctx.reshape_3d(w("attn_output_a")?, d * nh / g, c.o_lora, g);
            let o = self.mm(ctx, wa, o);
            let o = ctx.reshape_2d(o, c.o_lora * g, n);
            let out = self.mm(ctx, w("attn_output_b")?, o);
            res = glm::hc_post(ctx, out, None, res, &am);

            let fm = self.hc(ctx, il, "ffn", res)?;
            let h = ds4::collapse(ctx, res, Some(am.pre), None);
            let h = self.rms(ctx, h, w("ffn_norm")?);
            let moe = self.moe(ctx, il, h)?;
            let g = self.mm(ctx, w("ffn_gate_shexp")?, h);
            let u = self.mm(ctx, w("ffn_up_shexp")?, h);
            let act = glm::glu(ctx, g, u, c.clamp_shexp[il]);
            let sh = self.mm(ctx, w("ffn_down_shexp")?, act);
            res = glm::hc_post(ctx, moe, Some(sh), res, &fm);
            mix = Some(fm.pre);
        }
        let x = ds4::collapse(ctx, res, mix, None);
        let x = self.rms(ctx, x, self.get("output_norm")?);
        let logits = self.mm(ctx, self.get("target.output.weight")?, x);
        let (w1, w2) = (self.get("markov_w1")?, self.get("markov_w2")?);
        let rank = w1.ne()[0];
        let v = logits.ne()[0];
        let nb1 = logits.nb()[1];
        let mut prev = inp.last;
        let mut picks = Vec::with_capacity(b);
        for i in 0..b {
            let m = ctx.reshape_2d(glm::embed(ctx, w1, prev, 1), rank, ns as i64);
            let bias = self.mm(ctx, w2, m);
            let col = ctx.view_2d(logits, [v, ns as i64], nb1 * b, i * nb1);
            let col = ctx.add(ctx.cont(col), bias);
            prev = glm::argmax(ctx, col).as_output();
            graph.expand(prev);
            picks.push(prev);
        }
        Ok((graph, inp, picks))
    }

    /// The draft graph's inputs for `seqs` (`(slot, last token, its position)`), blocks of `b`.
    fn set_draft_inputs(&self, inp: &DraftInputs<'_>, seqs: &[(usize, u32, usize)], b: usize) {
        let c = &self.cfg;
        let entries = c.entries();
        let n = seqs.len() * b;
        let (mut tokens, mut pos, mut qpos, mut cells) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let mut table = Vec::with_capacity(entries * seqs.len());
        let mut last = Vec::with_capacity(seqs.len());
        for &(slot, t, p) in seqs {
            for j in 0..b {
                tokens.push(if j == 0 { t } else { c.mask_token } as i32);
                pos.push((p + j) as i32);
                qpos.push((p + b - 1) as i32);
                cells.push(self.cell(slot, p + j));
            }
            table.extend((0..entries).map(|j| (slot * entries + j) as i32));
            last.push(t as i32);
        }
        inp.tokens.set_i32(&tokens);
        inp.pos.set_i32(&pos);
        inp.qpos.set_i32(&qpos);
        inp.cells.set_i32(&cells);
        inp.table.set_i32(&table);
        inp.last.set_i32(&last);
    }

    /// The routed experts of block `il` over `h` (F32 `[n_embd, n]`), router-weighted and
    /// summed: the expert matvec, at most [`MOE_CHUNK`] tokens an op.
    fn moe<'a>(&'a self, ctx: &'a Context, il: usize, h: Tensor<'a>) -> Result<Tensor<'a>, String> {
        let c = &self.cfg;
        let w = |s: &str| self.lw(il, s);
        let logits = self.mm(ctx, w("ffn_gate_inp")?, h);
        let ids = ds4::router_ids(ctx, logits, w("exp_probs_b.bias")?, c.n_used);
        let rw = ds4::router_w(ctx, logits, ids, c.weights_norm, c.weights_scale);
        let (gate, up, down) = (w("ffn_gate_exps")?, w("ffn_up_exps")?, w("ffn_down_exps")?);
        let share = || expert_mv::Share {
            first: 0,
            map: None,
        };
        let [e, n, ..] = h.ne();
        let mut outs = Vec::new();
        let mut at = 0;
        while at < n {
            let nc = MOE_CHUNK.min(n - at);
            let x = ctx.view_2d(h, [e, nc], h.nb()[1], at as usize * h.nb()[1]);
            let x = ctx.reshape_3d(ctx.cont(x), e, 1, nc);
            let id = ctx.view_2d(ids, [c.n_used, nc], ids.nb()[1], at as usize * ids.nb()[1]);
            let id = ctx.cont(id);
            // The weights and shapes decide, not the target's expert matvec switches: the
            // drafter's experts have no other GPU path.
            if self.gpu && !expert_mv::ds41_drafter_fits(gate, up, down, x, id, MOE_CHUNK) {
                return Err(format!(
                    "block {il}: experts of type {:?} the expert matvec does not take",
                    gate.ty()
                ));
            }
            let act = expert_mv::glu_share_clamped(ctx, gate, up, x, id, share(), c.clamp_exp[il]);
            let y = expert_mv::mul_mat_id_share(ctx, down, act, id, share());
            let wc = ctx.view_2d(rw, [c.n_used, nc], rw.nb()[1], at as usize * rw.nb()[1]);
            outs.push(glm::weighted_sum(ctx, y, wc));
            at += nc;
        }
        Ok(glm::join_cols(ctx, &outs))
    }
}

impl ModelDrafter for Ds41Dspark {
    fn hidden_layers(&self) -> Vec<usize> {
        self.net.cfg.target_layers.clone()
    }

    fn rows_read_from(&self, _n_tokens: usize, _start: usize, ran: usize) -> usize {
        ran.saturating_sub(self.net.cfg.keep())
    }

    fn step(&mut self, batch: &mut [DraftRequest<'_>]) -> Result<(), String> {
        let c = self.net.cfg.clone();
        let (keep, width) = (c.keep(), c.n_embd as usize);
        let n_in = width * c.target_layers.len();
        let (mut feats, mut pos, mut cells) = (Vec::new(), Vec::new(), Vec::new());
        let mut drafting = Vec::new();
        for (i, r) in batch.iter().enumerate() {
            if let Some((at, d)) = self.last_drafts.get(&r.seq)
                && r.tokens.len() > at + 1
            {
                for (k, &t) in d.iter().enumerate().take(8) {
                    let Some(&got) = r.tokens.get(at + 1 + k) else {
                        break;
                    };
                    self.stats.tried[k] += 1;
                    if got != t {
                        break;
                    }
                    self.stats.took[k] += 1;
                }
                self.last_drafts.remove(&r.seq);
            }
            let st = match self.seqs.get(&r.seq) {
                Some(&st) => st,
                None => match self.free.pop() {
                    Some(slot) => SeqState {
                        slot,
                        from: r.start,
                        end: r.start,
                    },
                    // Every slot taken: this sequence is not drafted for.
                    None => continue,
                },
            };
            let mut st = st;
            if r.ran > 0 {
                if r.hidden.len() != c.target_layers.len()
                    || r.hidden.iter().any(|h| h.len() < r.ran * width)
                {
                    return Err("the step's captured rows do not match the drafter".into());
                }
                // Positions at or past `start` from an earlier call were rejected; a gap (a
                // prefix-cache resume) leaves nothing before `start`.
                if r.start > st.end || r.start < st.from {
                    st.from = r.start;
                }
                st.end = r.start + r.ran;
                for j in r.ran.saturating_sub(keep)..r.ran {
                    let p = r.start + j;
                    for h in &r.hidden {
                        feats.extend_from_slice(&h[j * width..(j + 1) * width]);
                    }
                    pos.push(p as i32);
                    cells.push(self.net.cell(st.slot, p));
                }
            }
            self.seqs.insert(r.seq, st);
            let last = r.tokens.len().saturating_sub(1);
            if r.max > 0
                && !r.tokens.is_empty()
                && st.end == last
                && st.from <= last.saturating_sub(c.window)
            {
                drafting.push((i, st.slot, r.tokens[last], last));
            }
        }
        debug_assert_eq!(feats.len(), pos.len() * n_in);
        if !pos.is_empty() {
            let t = std::time::Instant::now();
            self.take_in(&feats, &pos, &cells)?;
            self.stats.takes += 1;
            self.stats.take_s += t.elapsed().as_secs_f64();
        }
        if drafting.is_empty() {
            return Ok(());
        }
        // Always the trained block (its masks see each other: a shorter one drafts otherwise),
        // its drafts cut to what each sequence asked for.
        let b = c.block;
        let seqs: Vec<_> = drafting.iter().map(|&(_, s, t, p)| (s, t, p)).collect();
        let t = std::time::Instant::now();
        let drafts = self.draft_blocks(&seqs, b)?;
        self.stats.drafts += 1;
        self.stats.seqs += seqs.len() as u32;
        self.stats.draft_s += t.elapsed().as_secs_f64();
        self.stats.report();
        for (&(i, ..), toks) in drafting.iter().zip(drafts) {
            let r = &mut batch[i];
            r.out.tokens = toks.into_iter().take(r.max).collect();
            let at = r.tokens.len() - 1;
            self.last_drafts.insert(r.seq, (at, r.out.tokens.clone()));
        }
        Ok(())
    }

    fn release(&mut self, seq: SeqId) {
        if let Some(st) = self.seqs.remove(&seq) {
            self.free.push(st.slot);
        }
        self.last_drafts.remove(&seq);
    }
}
