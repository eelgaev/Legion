//! NemoChonk's DSA sparse attention on the paged path: past the indexer's budget each query
//! attends to the `top_k` positions its lightning indexer picks, read in place from the KV pool
//! through the block table, instead of a dense attention over the gathered span with every
//! other key masked ([`Model::nemochonk_mask`], the gather path and CPU oracle, whose scores
//! grow with tokens times context).
//!
//! The selection follows llama.cpp's DSA graph (`build_indexer_mask` / `build_top_k_mask`,
//! ggml-org/llama.cpp#35028 by Xuan-Son Nguyen, MIT): the indexer's score of every cached
//! position, its `top_k`, attention over those. It runs on qwen4exp's sparse-attention ops
//! ([`qsa_attn`]) with pools of one position: a group lists every position its sequences see
//! (the "pools", their indexer keys read in place from the cache), each token's visible range
//! of the listing, [`qsa_attn::scores_exact`] / [`qsa_attn::scores_dec`] for the scores,
//! [`qsa_attn::top_k`] for the picks, [`qsa_attn::select`] for each token's selected positions
//! in ascending order and [`qsa_attn::attention_within`] over them. A prompt group scores its
//! tokens in chunks whose scores fit [`SCORE_CHUNK_BYTES`], selecting chunk by chunk into one
//! node ([`qsa_attn::select_into`]).

use crate::ggml::pinned_io::pools::{self, PoolSeq, PoolTables};
use crate::ggml::{Context, Tensor, types};
use crate::model::cluster_select;
use crate::model::core::state::KvPool;
use crate::model::core::{
    AttnInputs, Group, GroupShape, InputSink, KV_BLOCK, Model, ModelError, Pass, cols, paged,
};
use crate::model::qwen4::qsa_attn;

/// Input tensors per group ([`Tables::list`]).
pub(crate) const INPUTS: usize = 4;

/// Bytes a chunk of a prompt group's indexer scores (F32 `[listed, tokens]`) takes at most.
pub(crate) const SCORE_CHUNK_BYTES: usize = 512 << 20;

/// Tokens a score chunk is a multiple of: the scores kernel's tile, so that a token's scores
/// are the same bits whichever chunk it is in.
const CHUNK_ALIGN: usize = 64;

/// Fewest positions a prompt group pads its listing to (and most, [`PROMPT_PAD`]), and a
/// decode group's (at least, growing with its sequences): the shape, and so the kept graph,
/// changes once every so many positions instead of every step.
const DECODE_PAD: usize = 256;
const PROMPT_PAD: usize = 4096;

/// A sparse group's tables, filled each step ([`Tables::fill`]): positions in `idxs` are in
/// the sequence (its attention span), `cells` rows of the indexer cache.
#[derive(Clone, Copy)]
pub(crate) struct Tables<'a> {
    /// I32 `[n_pool]`: the cell of each listed position (its indexer key's row).
    pub(crate) cells: Tensor<'a>,
    /// I32 `[1, n_pool]`: each listed position (a pool of one).
    pub(crate) idxs: Tensor<'a>,
    /// I32 `[2, tokens]`: the listed positions the token sees, `first..end`.
    pub(crate) vis: Tensor<'a>,
    /// F32 `[n_pool]`: the tie-break of [`pools::host`] (position × 1e-30): the latest of
    /// equal scores wins, whatever else is in the batch.
    pub(crate) bias: Tensor<'a>,
}

impl<'a> Tables<'a> {
    /// The tables of group `i` of shape `g` (one-entry placeholders for a dense group).
    pub(crate) fn new(ctx: &'a Context, g: &GroupShape, i: usize) -> Self {
        let n_pool = g.n_pool.max(1) as i64;
        let ng = g.tokens() as i64;
        let input = |ty, ne: &[i64], name: &str| {
            ctx.new_tensor(ty, ne)
                .named(&format!("{name}-{i}"))
                .as_input()
        };
        Self {
            cells: input(types::I32, &[n_pool], "dsa_cells"),
            idxs: input(types::I32, &[1, n_pool], "dsa_idxs"),
            vis: input(types::I32, &[2, ng], "dsa_vis"),
            bias: input(types::F32, &[n_pool], "dsa_bias"),
        }
    }

    pub(crate) fn list(&self) -> [Tensor<'a>; INPUTS] {
        [self.cells, self.idxs, self.vis, self.bias]
    }

    pub(crate) fn from_slice(t: &[Tensor<'a>]) -> Self {
        Self {
            cells: t[0],
            idxs: t[1],
            vis: t[2],
            bias: t[3],
        }
    }

    /// Fills the tables of group `g` (shape `sh`): every position of each sequence up to the
    /// step's last token, one sequence after another, then padding (a scratch row, never
    /// visible); each token sees its own sequence's positions up to itself.
    pub(crate) fn fill(
        &self,
        g: &Group<'_>,
        sh: &GroupShape,
        kv: &KvPool,
        sink: &mut dyn InputSink,
    ) {
        let pad = kv.scratch_cell(0) as i32;
        let ng = sh.tokens();
        if sh.n_pool == 0 {
            sink.i32(self.cells, &[pad]);
            sink.i32(self.idxs, &[0]);
            sink.f32(self.bias, &[0.0]);
            sink.i32(self.vis, &vec![0; 2 * ng]);
            return;
        }
        let sentinel = if sh.n_kv > 0 {
            sh.n_kv as i32
        } else {
            i32::MAX
        };
        let mut first = Vec::with_capacity(g.seqs.len());
        let mut listed = Vec::with_capacity(g.seqs.len());
        let mut n = 0;
        for s in &g.seqs {
            first.push(n);
            let end = s.n_past + sh.n_tok;
            listed.push(PoolSeq {
                blocks: s.blocks,
                n_pools: end,
            });
            n += end;
        }
        assert!(n < sh.n_pool, "more positions than the listing holds");
        let tables = PoolTables {
            cells: self.cells,
            idxs: self.idxs,
            bias: self.bias,
            kpool: 1,
            block: KV_BLOCK,
            sentinel,
            pad,
            seqs: &listed,
        };
        if !sink.pools(&tables) {
            let (cells, idxs, bias) = pools::host(&listed, 1, KV_BLOCK, sh.n_pool, sentinel, pad);
            sink.f32(self.bias, &bias);
            sink.i32(self.cells, &cells);
            sink.i32(self.idxs, &idxs);
        }
        let mut vis = Vec::with_capacity(2 * ng);
        for (s, &p0) in g.seqs.iter().zip(&first) {
            for t in 0..sh.n_tok {
                vis.extend([p0 as i32, (p0 + s.n_past + t + 1) as i32]);
            }
        }
        sink.i32(self.vis, &vis);
    }
}

/// Positions group `g` lists for the indexer, padded (at least one spare entry): 0 when no
/// sequence of it sees more than `top_k` positions (its attention is the dense one then).
pub(crate) fn listed(g: &Group<'_>, top_k: usize) -> usize {
    let n_tok = g.seqs.first().map_or(0, |s| s.tokens.len());
    if g.seqs.iter().all(|s| s.n_past + n_tok <= top_k) {
        return 0;
    }
    let real: usize = g.seqs.iter().map(|s| s.n_past + n_tok).sum();
    let pad = if n_tok * g.seqs.len() > qsa_attn::DECODE_TOKENS as usize {
        (real / 4).next_power_of_two().clamp(DECODE_PAD, PROMPT_PAD)
    } else {
        (64 * g.seqs.len() * n_tok)
            .next_power_of_two()
            .clamp(DECODE_PAD, PROMPT_PAD)
    };
    (real + 1).div_ceil(pad) * pad
}

#[cfg(test)]
thread_local! {
    /// Tests' score chunk size in tokens, whatever the scores take ([`force_chunk_tokens`]).
    static CHUNK_TOKENS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Score chunks selected into an earlier chunk's rows ([`qsa_attn::select_into`]).
    static LATER_CHUNKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Score chunks of `tokens` tokens on this thread (`None`: as their scores fit).
#[cfg(test)]
pub(crate) fn force_chunk_tokens(tokens: Option<usize>) {
    CHUNK_TOKENS.with(|c| c.set(tokens));
}

/// Score chunks this thread selected into an earlier chunk's rows.
#[cfg(test)]
pub(crate) fn later_chunks() -> u64 {
    LATER_CHUNKS.with(|n| n.get())
}

/// Tokens per score chunk of a group of `ng` tokens listing `n_pool` positions: the most
/// multiple of [`CHUNK_ALIGN`] whose scores fit [`SCORE_CHUNK_BYTES`] (at least one
/// [`CHUNK_ALIGN`]), at most the group.
pub(crate) fn chunk_tokens(ng: usize, n_pool: usize) -> usize {
    #[cfg(test)]
    if let Some(c) = CHUNK_TOKENS.with(|c| c.get()) {
        return c.min(ng.max(1));
    }
    let fit = SCORE_CHUNK_BYTES / (4 * n_pool.max(1));
    (fit / CHUNK_ALIGN * CHUNK_ALIGN)
        .max(CHUNK_ALIGN)
        .min(ng.max(1))
}

/// The bytes a prompt step of `tokens` tokens at the end of a `ctx`-token context keeps for
/// its indexer: one score chunk, the picks and the selection rows.
pub(crate) fn step_bytes(ctx: usize, tokens: usize, top_k: usize) -> usize {
    if ctx <= top_k || tokens == 0 {
        return 0;
    }
    let chunk = chunk_tokens(tokens, ctx);
    4 * ctx * chunk + 4 * top_k * chunk + 4 * (1 + top_k) * tokens
}

impl Model {
    /// Sparse attention of group `gi` of attention layer `il` on the paged path: the queries
    /// `q` over the pools `k`, `v` through the block `table`, each over the positions the
    /// indexer queries `iq` pick; a group within the indexer's budget attends densely (what
    /// the selection would pick).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nemochonk_sparse<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
        iq: Tensor<'a>,
        [q, k, v]: [Tensor<'a>; 3],
        table: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let ctx = pass.ctx;
        let (_, sh) = pass.groups().nth(gi).expect("group index");
        let scale = 1.0 / (self.hp.head_dim as f32).sqrt();
        if sh.n_pool == 0 {
            let AttnInputs::Paged {
                n_past, scratch, ..
            } = pass.attn[gi]
            else {
                unreachable!("a sparse attention of a paged group")
            };
            // TurboQuant codes as they are.
            let codes = paged::tq::reads(pass.kv.types());
            if let Some(tq) = pass.kv.tq(il).filter(|_| codes) {
                return Ok(paged::tq::attention(
                    ctx, q, k, v, table, n_past, tq, scale, 0, 0,
                ));
            }
            let r = pass.dense_reads(il, gi, table, self.quant_prefill());
            let tier = pass.kv.paged_tier(il).filter(|_| !r.copied);
            return Ok(paged::attention_tiered(
                ctx, q, r.k, r.v, r.table, n_past, scratch, scale, 0, 0, tier,
            ));
        }
        let sel = self.nemochonk_select(pass, il, gi, iq)?;
        if let Some(o) = qsa_attn::unpacked(pass, il, gi, q, table, sel) {
            return Ok(o);
        }
        let table = qsa_attn::host_copy::table(pass, gi, [k, v], table);
        let span = (sh.depth as i64 * qsa_attn::pass_positions() as i64).min(i32::MAX as i64);
        Ok(qsa_attn::attention_within(
            ctx,
            q,
            k,
            v,
            table,
            sel,
            span as i32,
            sh.verify,
        ))
    }

    /// Group `gi`'s selection rows in layer `il` ([`qsa_attn::select`]'s, one position a
    /// pool): the indexer's scores of every listed position (its cached keys, in place where
    /// the cache's rows are the kernels' F16 rows of 128), each token's `top_k` and their
    /// positions in ascending order, chunk by chunk.
    fn nemochonk_select<'a>(
        &'a self,
        pass: &Pass<'a>,
        il: usize,
        gi: usize,
        iq: Tensor<'a>,
    ) -> Result<Tensor<'a>, ModelError> {
        let ctx = pass.ctx;
        let ix = self.nemochonk().indexer;
        let (off, sh) = pass.groups().nth(gi).expect("group index");
        let t = Tables::from_slice(&pass.group[gi]);
        let (dim, heads) = (ix.head_dim, ix.n_head);
        let (ng, n_pool) = (sh.tokens(), sh.n_pool);
        let n_top = n_pool.min(ix.top_k) as i64;
        let raw = pass.kv.idx_rows(ctx, il).0;
        let in_place = qsa_attn::scores_keys_in_place(raw);
        let gathered = || ctx.reshape_3d(ctx.get_rows(raw, t.cells), dim, 1, n_pool as i64);
        let keys = (!in_place).then(gathered);
        let prompt = sh.n_tok > 1 && !sh.verify;
        let row = iq.nb()[1];
        let chunk = chunk_tokens(ng, n_pool);
        let mut rows: Option<Tensor<'a>> = None;
        let mut a = 0;
        while a < ng {
            let m = chunk.min(ng - a) as i64;
            let first = (off as usize + a) * row;
            let qg = ctx.view_3d(iq, [dim, heads, m], [dim as usize * 4, row], first);
            let w = ctx.cont(ctx.view_2d(iq, [heads, m], row, first + (dim * heads) as usize * 4));
            let vis = cols(ctx, t.vis, a as i64, m);
            let score = if qsa_attn::scores_exact_fit(heads, dim, m) {
                match keys {
                    None => {
                        qsa_attn::scores_exact(ctx, qg, raw, Some(t.cells), w, vis, t.bias, prompt)
                    }
                    Some(k) => qsa_attn::scores_exact(ctx, qg, k, None, w, vis, t.bias, prompt),
                }
            } else if in_place
                && cluster_select::on_cuda()
                && qsa_attn::scores_dec_fit(heads, dim, m, raw)
            {
                qsa_attn::scores_dec(ctx, qg, raw, t.cells, w, vis, t.bias)
            } else {
                // The cache's F16 keys as the gather path hands them to ggml's op (get_rows
                // made them F32; back to F16 is exact).
                let mask = qsa_attn::pool_mask(ctx, vis, n_pool as i64);
                let k = ctx.cast(keys.unwrap_or_else(gathered), types::F16);
                ctx.add(ctx.lightning_indexer(ctx.cont(qg), k, w, mask), t.bias)
            };
            pass.tap.tap("indexer_score", il, score);
            let top = if !qsa_attn::own_top_k() {
                ctx.top_k(score, n_top as i32)
            } else if cluster_select::takes_top_k(score, n_top) {
                cluster_select::top_k(ctx, score, n_top)
            } else {
                qsa_attn::top_k(ctx, score, n_top)
            };
            pass.tap.tap("indexer_top_k", il, top);
            // Pools of one position have no incomplete pool: the select reads no tail (its
            // `kpool - 1` columns), so any `[_, m]` tensor stands in for it.
            rows = Some(match rows {
                None => qsa_attn::select_rows(ctx, top, score, t.idxs, vis, None, ng as i64),
                Some(r) => {
                    #[cfg(test)]
                    LATER_CHUNKS.with(|n| n.set(n.get() + 1));
                    qsa_attn::select_into(ctx, r, a as i64, top, score, t.idxs, vis, None)
                }
            });
            a += m as usize;
        }
        Ok(rows.expect("a group of tokens"))
    }
}
