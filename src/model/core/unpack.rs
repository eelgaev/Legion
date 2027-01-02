//! Attention kernels that read F16 cache rows only, over a cache of any type (LEG-1544).
//!
//! An architecture with attention ops of its own says which cache types those read
//! ([`super::Arch::reads_cache`]). For any other type the rows a group's attention needs are turned
//! into F16 first, by the same code that reads them for gathered attention
//! ([`super::KvPool::f16_rows`]), and the kernel runs as it is on those: [`Pass::cache_reads`] gives the
//! F16 rows with a block table (and selection) that finds them. A cache the kernels read comes back
//! as it is, so nothing changes for it, but for prompts over q8_0 / q4_0 on GPUs whose F16 prompt
//! kernel is the faster one, and for chats with such rows in host memory ([`Copies`]).
//!
//! Two ways, whichever reads fewer rows:
//!
//! - each token's selected rows ([`Plan::Picked`]), for sparse attention's small steps;
//! - every block the sequences hold, once ([`Plan::Listed`]), for prompts and dense attention.
//!
//! The rows are part of the step's compute buffer, free again after the layer's attention, so every
//! measurement of that buffer counts them. A sparse step that would need more than [`MAX_BYTES`]
//! for them runs its attention in pieces of fewer tokens.

#[cfg(feature = "cuda")]
use std::os::raw::c_void;

use super::paged;
use super::{Group, GroupShape, Hparams, KV_BLOCK, KvPool, KvType, KvTypes, Pass};
use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};
use crate::model::qwen4::qsa_attn;

#[cfg(test)]
mod tests;

/// The most F16 rows a piece of a sparse step unpacks, in bytes (262,144 positions of
/// GLM-5.3-Flash).
const MAX_BYTES: usize = 256 << 20;

#[cfg(test)]
thread_local! {
    /// [`MAX_BYTES`] for the graphs this thread builds (a test's).
    pub(crate) static TEST_MAX: std::cell::Cell<usize> = const { std::cell::Cell::new(MAX_BYTES) };
    /// The types this thread's F16 caches round their rows through as they write them (a test's).
    pub(crate) static TEST_ROUND: std::cell::Cell<Option<KvTypes>> =
        const { std::cell::Cell::new(None) };
    /// Whether this thread's graphs read copies of F16 caches too (a test's).
    pub(crate) static TEST_COPY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Pieces [`Pass::cache_reads`] cut steps into on this thread, past the first of each.
    pub(crate) static TEST_CUTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The rows `x` of a `kind` cache, rounded through [`TEST_ROUND`]'s type.
#[cfg(test)]
pub(crate) fn test_round<'a>(ctx: &'a Context, kind: &str, x: Tensor<'a>) -> Tensor<'a> {
    let Some(types) = TEST_ROUND.get() else {
        return x;
    };
    let ty = if kind == "k" { types.k } else { types.v };
    if ty == KvType::F16 {
        return x;
    }
    let x = if x.is_contiguous() { x } else { ctx.cont(x) };
    ctx.cast(ctx.cast(x, ty.ggml()), types::F32)
}

fn max_bytes() -> usize {
    #[cfg(test)]
    return TEST_MAX.get();
    #[cfg(not(test))]
    MAX_BYTES
}

/// Which attention steps read F16 copies of a cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Copies {
    /// Dense attention.
    pub dense: bool,
    /// Sparse attention of up to [`qsa_attn::DECODE_TOKENS`] tokens.
    pub small: bool,
    /// Sparse attention of more tokens: prompts.
    pub prompts: bool,
    /// Sparse attention of sequences with blocks in host memory ([`host_blocks`]).
    pub host: bool,
}

impl Copies {
    /// Whether some step does wherever its blocks lie.
    pub fn any(self) -> bool {
        self.dense || self.small || self.prompts
    }

    /// Whether a step of `tokens` tokens does.
    fn step(self, sparse: bool, tokens: i64) -> bool {
        match sparse {
            false => self.dense,
            true if tokens > qsa_attn::DECODE_TOKENS => self.prompts,
            true => self.small,
        }
    }
}

/// The steps of `hp`'s own attention ops that read F16 copies of a cache of `types`: those that don't
/// read it as it is ([`super::Arch::reads_cache`]), and on a GPU (`host` false) prompts the F16
/// kernel reads faster ([`qsa_attn::copies_prompts`]).
pub(crate) fn copies(hp: &Hparams, types: KvTypes, host: bool) -> Copies {
    if !hp.arch.own_attention() {
        return Copies::default();
    }
    let small = !hp.arch.reads_sparse_cache(hp, types);
    let quantized = !host && qsa_attn::quantized(types);
    Copies {
        dense: !hp.arch.reads_cache(hp, types),
        small,
        prompts: small || (quantized && qsa_attn::copies_prompts()),
        host: quantized && qsa_attn::copies_host(),
    }
}

/// The [`GroupShape::host_copy`] of group `g` of shape `sh` over a q8_0 / q4_0 pool: 1 where its
/// sparse attention reads F16 copies because a sequence has blocks in host memory. In place every
/// token fetches its picks over the link for itself; the copies fetch each row once, or only the
/// picked ones. A step without room for them reads in place.
pub(crate) fn host_blocks(g: &Group<'_>, sh: &GroupShape, kv: &KvPool) -> usize {
    let first = kv.hbm_blocks() as u32;
    let far = |s: &super::SeqInput<'_>| {
        let held = (s.n_past + sh.n_tok).div_ceil(KV_BLOCK).min(s.blocks.len());
        s.blocks[..held].iter().any(|&b| b >= first)
    };
    (sh.table > 0 && sh.n_pool > 0 && g.seqs.iter().any(far)) as usize
}

/// Whether rows of `row` values in a cache of `types` are read by whole blocks only: ggml's CUDA
/// gather takes IQ4_NL in super-blocks of 256 values, which one position's row may not fill.
fn whole_blocks(types: KvTypes, has_v: bool, row: i64) -> bool {
    let iq4 = types.k == KvType::Iq4Nl || (has_v && types.v == KvType::Iq4Nl);
    iq4 && row % 256 != 0
}

/// The most bytes of F16 rows a step of up to `seqs` sequences in contexts of `ctx` positions holds at
/// once, for the KV fit ([`super::Arch::step_context_bytes`]): one layer's. A group lists its longest
/// sequence's positions for each of its sequences ([`Plan::Listed`]).
pub(crate) fn step_bytes(hp: &Hparams, types: KvTypes, ctx: usize, seqs: usize) -> usize {
    if !copies(hp, types, false).any() {
        return 0;
    }
    let budget = hp.arch.sparse_keys().map_or(0, |(top, _)| top);
    let layer = |il: usize| {
        let (d, heads) = hp.kv_dims(il);
        let (row, has_v) = (d * heads, hp.kv_has_v(il));
        let cell = row as usize * 2 * if has_v { 2 } else { 1 };
        let listed = |positions: usize| positions * seqs.max(1) * cell;
        // Dense attention reads every position in one piece; a sparse layer only within the
        // indexer's budget, or where its rows can't be picked one by one.
        if hp.arch.indexed(il) && !whole_blocks(types, has_v, row) {
            listed(ctx).min(max_bytes()).max(listed(ctx.min(budget)))
        } else {
            listed(ctx)
        }
    };
    let owners = (0..hp.n_layer).filter(|&il| hp.owns_kv(il));
    owners.map(layer).max().unwrap_or(0)
}

/// The startup check of a cache of `types` for `hp`, the same for every model: a type is refused
/// only where the architecture's rows hold more than K and V ([`super::Arch::any_cache_type`]).
pub(crate) fn check(hp: &Hparams, types: KvTypes) -> Result<(), String> {
    if types.is_f16() || hp.arch.any_cache_type() {
        return Ok(());
    }
    Err(format!(
        "--cache-type-k / --cache-type-v: {} keeps its indexer's keys in its cache rows, which are \
         F16 only for now (not {:?} / {:?})",
        hp.arch.name(),
        types.k,
        types.v
    ))
}

/// What a group's attention (or a piece of it) reads.
#[derive(Clone, Copy)]
pub(crate) struct CacheRead<'a> {
    /// The group's tokens `first .. first + n` this is for.
    pub first: i64,
    pub n: i64,
    /// Tokens per sequence, as the kernel divides its tokens over the rows of `table`.
    pub n_tok: i64,
    pub k: Tensor<'a>,
    /// `k` itself where the layer keeps no V.
    pub v: Tensor<'a>,
    /// I32 `[width, sequences]`.
    pub table: Tensor<'a>,
    /// I32 `[1 + cap, n]`: each token's count, then its positions, ascending.
    pub sel: Option<Tensor<'a>>,
    /// Whether these are unpacked copies (`table` is then theirs, not the step's).
    pub copied: bool,
}

/// How a group's rows are unpacked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plan {
    /// Each token's selected rows, in pieces of this many tokens.
    Picked(i64),
    /// The first this many entries of every sequence's block table.
    Listed(i64),
}

/// The plan for `n` tokens that each read up to `cap` selected positions (`None`: dense
/// attention) of sequences with `listed` cells in all, `width` table entries each, at `cell` F16
/// bytes a position.
fn plan(n: i64, cap: Option<i64>, width: i64, listed: i64, cell: usize, max: usize) -> Plan {
    let fits = |rows: i64| rows as usize * cell <= max;
    match cap {
        Some(cap) if n * cap <= listed && fits(n * cap) => Plan::Picked(n),
        Some(cap) if !fits(listed) => Plan::Picked((max / cell) as i64 / cap.max(1)).clamped(n),
        _ => Plan::Listed(width),
    }
}

impl Plan {
    fn clamped(self, n: i64) -> Plan {
        match self {
            Plan::Picked(m) => Plan::Picked(m.clamp(1, n)),
            p => p,
        }
    }
}

/// Block-table entries per sequence a group of `g` lists, in steps of an eighth or more so that a
/// growing chat's steps share graphs; at most `table`.
pub(super) fn listed_blocks(g: &Group<'_>, sh: &GroupShape) -> usize {
    let end = g.seqs.iter().map(|s| s.n_past + sh.n_tok).max();
    let blocks = end.unwrap_or(0).div_ceil(KV_BLOCK).max(1);
    let step = (blocks.next_power_of_two() / 8).max(16);
    blocks.next_multiple_of(step).min(sh.table)
}

impl<'a> Pass<'a> {
    /// [`Self::cache_reads`] for dense attention on the shared paged kernels, which an architecture
    /// with ops of its own can run too (NemoChonk's steps within its indexer's budget, its MTP head):
    /// the cache as it is where those kernels read its types ([`paged::reads_types`]; TurboQuant rows
    /// have an op of their own, [`paged::tq::attention`]).
    pub(crate) fn dense_reads(
        &self,
        il: usize,
        gi: usize,
        table: Tensor<'a>,
        quant_prefill: bool,
    ) -> CacheRead<'a> {
        let types = self.kv.types();
        let as_is = !types.has_tq() && paged::reads_types(types, quant_prefill);
        if self.kv.copies().any() && !as_is {
            return self.cache_reads(il, gi, table, None)[0];
        }
        let (_, sh) = self.groups().nth(gi).expect("group index");
        let (k, v) = self.kv.pools(il);
        CacheRead {
            first: 0,
            n: sh.tokens() as i64,
            n_tok: sh.n_tok as i64,
            k,
            v,
            table,
            sel: None,
            copied: false,
        }
    }

    /// The caches layer `il` reads for group `gi`'s attention as its kernels take them, through
    /// the block table `table` (the group's, or its ring's) at the positions `sel` picks (`None`:
    /// dense attention, always one piece). One whole piece with the arguments as they are where the
    /// kernels read the cache's types. After the step's own rows are written.
    pub(crate) fn cache_reads(
        &self,
        il: usize,
        gi: usize,
        table: Tensor<'a>,
        sel: Option<Tensor<'a>>,
    ) -> Vec<CacheRead<'a>> {
        let (ctx, kv) = (self.ctx, self.kv);
        let (_, sh) = self.groups().nth(gi).expect("group index");
        let (k, v) = kv.pools(il);
        let whole = CacheRead {
            first: 0,
            n: sh.tokens() as i64,
            n_tok: sh.n_tok as i64,
            k,
            v,
            table,
            sel,
            copied: false,
        };
        let (n, types) = (whole.n, kv.types());
        let has_v = kv.has_v(il);
        let f16 = types.k == KvType::F16 && (!has_v || types.v == KvType::F16);
        let copies = kv.copies();
        let host = copies.host && sel.is_some() && sh.host_copy > 0;
        let as_is = f16 || !(copies.step(sel.is_some(), n) || host);
        #[cfg(test)]
        let as_is = as_is && !TEST_COPY.get();
        if as_is {
            return vec![whole];
        }
        let [width, n_seqs, ..] = table.ne();
        let width = match sh.listed as i64 {
            l if l > 0 && !kv.is_ring(il) => l.min(width),
            _ => width,
        };
        let listed = width * n_seqs * KV_BLOCK as i64;
        let cell = kv.row_values(il) as usize * 2 * if has_v { 2 } else { 1 };
        let cap = sel.map(|s| s.ne()[0] - 1);
        // The rows `ids` of K and V as F16 `[row, ids × per_id]`.
        let rows = |ids: Tensor<'a>, per_id: usize| {
            let get = |kind, ty| {
                let r = kv.f16_rows(ctx, il, kind, ty, ids, per_id);
                let n = ids.ne()[0] * per_id as i64;
                ctx.reinterpret(r, types::F16, [kv.row_values(il), n, 1, 1])
            };
            let k = get("k", types.k);
            (k, if has_v { get("v", types.v) } else { k })
        };
        let cap = cap.filter(|_| !whole_blocks(types, has_v, kv.row_values(il)));
        match plan(n, cap, width, listed, cell, max_bytes()) {
            Plan::Listed(width) => {
                let t = ctx.view_2d(table, [width, n_seqs], table.nb()[1], 0);
                let ids = if t.is_contiguous() { t } else { ctx.cont(t) };
                let (k, v) = rows(ctx.reshape_1d(ids, width * n_seqs), KV_BLOCK);
                let table = count_up(ctx, [width, n_seqs]);
                vec![CacheRead {
                    k,
                    v,
                    table,
                    copied: true,
                    ..whole
                }]
            }
            Plan::Picked(m) => {
                let sel = sel.expect("picked rows have a selection");
                let mut out = Vec::new();
                let mut first = 0;
                while first < n {
                    let m = m.min(n - first);
                    let nb1 = sel.nb()[1];
                    let part = ctx.view_2d(sel, [sel.ne()[0], m], nb1, first as usize * nb1);
                    let p = picked(ctx, table, part, first, whole.n_tok);
                    let (k, v) = rows(p.ids, 1);
                    out.push(CacheRead {
                        first,
                        n: m,
                        n_tok: m,
                        k,
                        v,
                        table: p.table,
                        sel: Some(p.sel),
                        copied: true,
                    });
                    first += m;
                }
                #[cfg(test)]
                TEST_CUTS.set(TEST_CUTS.get() + out.len() - 1);
                out
            }
        }
    }
}

static COUNT_UP: ExternalOp = ExternalOp {
    name: "kv_count_up",
    cpu: cpu_count_up,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_count_up),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

static PICKED: ExternalOp = ExternalOp {
    name: "kv_picked",
    cpu: cpu_picked,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_picked),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// I32 `0, 1, 2, ..` of shape `ne`: the block table of rows unpacked in the order listed.
fn count_up<'a>(ctx: &'a Context, ne: [i64; 2]) -> Tensor<'a> {
    ctx.external(&COUNT_UP, types::I32, [ne[0], ne[1], 1, 1], &[])
}

/// The parts of a [`PICKED`] node.
struct Picked<'a> {
    /// I32 `[cap × n]`: the cell of token `t`'s `j`-th position at `t × cap + j`, 0 past its count.
    ids: Tensor<'a>,
    /// I32 `[blocks]`: counting up.
    table: Tensor<'a>,
    /// I32 `[1 + cap, n]`: the counts, then the rows of `ids`.
    sel: Tensor<'a>,
}

/// Entries of the three parts for `n` tokens of up to `cap` positions.
fn picked_parts(cap: i64, n: i64) -> [i64; 3] {
    let rows = cap * n;
    [
        rows,
        (rows as usize).div_ceil(KV_BLOCK) as i64,
        (1 + cap) * n,
    ]
}

/// The cells the selection rows `sel` (I32 `[1 + cap, n]`, of a group's tokens from `first` on,
/// `n_tok` a sequence) pick through the block table `table`, and the table and selection that find
/// each where its copy lies.
fn picked<'a>(
    ctx: &'a Context,
    table: Tensor<'a>,
    sel: Tensor<'a>,
    first: i64,
    n_tok: i64,
) -> Picked<'a> {
    let (cap, n) = (sel.ne()[0] - 1, sel.ne()[1]);
    let [a, b, c] = picked_parts(cap, n);
    let node = ctx.external_with(
        &PICKED,
        types::I32,
        [a + b + c, 1, 1, 1],
        &[table, sel],
        &[first as i32, n_tok as i32, KV_BLOCK as i32],
    );
    let i = |n: i64| n as usize * 4;
    Picked {
        ids: ctx.view_2d(node, [a, 1], i(a), 0),
        table: ctx.view_2d(node, [b, 1], i(b), i(a)),
        sel: ctx.view_2d(node, [1 + cap, n], i(1 + cap), i(a + b)),
    }
}

unsafe fn cpu_count_up(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    if ith != 0 {
        return;
    }
    // SAFETY: a node made by `count_up`, contiguous I32.
    let out = unsafe {
        std::slice::from_raw_parts_mut(dst.data as *mut i32, (dst.ne[0] * dst.ne[1]) as usize)
    };
    for (i, o) in out.iter_mut().enumerate() {
        *o = i as i32;
    }
}

unsafe fn cpu_picked(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    if ith != 0 {
        return;
    }
    // SAFETY: a node made by `picked`: I32 host tensors, its memory `picked_parts` long.
    unsafe {
        let (table, sel) = (&*dst.src[0], &*dst.src[1]);
        let p = crate::ggml::external_params(dst);
        let (first, n_tok, block) = (p[0] as usize, p[1] as usize, p[2] as usize);
        let (cap, n) = (sel.ne[0] as usize - 1, sel.ne[1] as usize);
        let [a, b, _] = picked_parts(cap as i64, n as i64).map(|x| x as usize);
        let out = std::slice::from_raw_parts_mut(dst.data as *mut i32, dst.ne[0] as usize);
        for (i, o) in out[a..a + b].iter_mut().enumerate() {
            *o = i as i32;
        }
        for t in 0..n {
            let row = (sel.data as *const u8).add(t * sel.nb[1]) as *const i32;
            let seq = (first + t) / n_tok;
            let blocks = (table.data as *const u8).add(seq * table.nb[1]) as *const i32;
            let count = *row;
            let new = a + b + t * (1 + cap);
            out[new] = count;
            for j in 0..cap {
                out[new + 1 + j] = (t * cap + j) as i32;
                out[t * cap + j] = if (j as i32) < count {
                    let pos = *row.add(1 + j) as usize;
                    *blocks.add(pos / block) * block as i32 + (pos % block) as i32
                } else {
                    0
                };
            }
        }
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_kv_count_up(out: *mut i32, n: i64, stream: *mut c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn legion_kv_picked(
        table: *const i32,
        table_nb1: i64,
        sel: *const i32,
        sel_nb1: i64,
        cap: i32,
        n: i32,
        first: i32,
        n_tok: i32,
        block: i32,
        out: *mut i32,
        stream: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "cuda")]
fn launched(name: &str, rc: i32) -> Result<(), String> {
    match rc {
        0 => Ok(()),
        e => Err(format!("{name}: CUDA launch failed ({e})")),
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_count_up(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `count_up`, in device memory.
    let rc = unsafe { legion_kv_count_up(dst.data as *mut i32, dst.ne[0] * dst.ne[1], stream) };
    launched("kv_count_up", rc)
}

#[cfg(feature = "cuda")]
unsafe fn cuda_picked(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `picked`, device tensors.
    let rc = unsafe {
        let (table, sel) = (&*dst.src[0], &*dst.src[1]);
        let p = crate::ggml::external_params(dst);
        legion_kv_picked(
            table.data as *const i32,
            table.nb[1] as i64,
            sel.data as *const i32,
            sel.nb[1] as i64,
            sel.ne[0] as i32 - 1,
            sel.ne[1] as i32,
            p[0],
            p[1],
            p[2],
            dst.data as *mut i32,
            stream,
        )
    };
    launched("kv_picked", rc)
}
