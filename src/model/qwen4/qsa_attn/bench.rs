//! The prompt kernels timed at qwen4exp's shape (`legion qsa-bench`, #828), and the synthetic
//! data the tests share with it.

use super::*;
#[cfg(feature = "cuda")]
use crate::ggml::Backend;
use crate::model::core::Hparams;
#[cfg(feature = "cuda")]
use crate::model::core::{KvPool, KvType, KvTypes};

/// A one-layer attention model's hyperparameters (layer 0 an attention layer).
pub(crate) fn hparams(head_dim: i64, n_head: i64, n_head_kv: i64) -> Hparams {
    Hparams {
        n_layer: 1,
        n_embd: head_dim * n_head,
        n_head,
        n_head_kv,
        head_dim,
        n_rot: head_dim as i32,
        rope_sections: [0; 4],
        rope_freq_base: 1e4,
        n_ctx_train: 4096,
        rms_eps: 1e-6,
        moe: false,
        n_expert: 0,
        n_expert_used: 0,
        // Layer 0 is an attention layer.
        full_attention_interval: 1,
        ssm_d_conv: 4,
        ssm_d_state: 16,
        ssm_n_group: 1,
        ssm_dt_rank: 1,
        ssm_d_inner: 16,
        n_vocab: 16,
        arch: crate::model::core::ArchRef::new(crate::model::qwen35::Qwen35),
    }
}

/// Deterministic values in [-1, 1).
pub(crate) fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// Score rows as the indexer makes them: -inf outside each row's visible range, ties when
/// `levels` > 0 (values rounded to that many steps), and zeros.
#[cfg(any(test, feature = "cuda"))]
pub(crate) fn topk_scores(n: usize, rows: usize, levels: u32, seed: u64) -> Vec<f32> {
    let mut v = noise(n * rows, seed);
    for (r, row) in v.chunks_mut(n).enumerate() {
        let (first, end) = (r % 13, n - (3 * r) % (n / 2));
        for (j, x) in row.iter_mut().enumerate() {
            *x = if j < first || j >= end {
                f32::NEG_INFINITY
            } else if levels > 0 {
                (x.abs() * levels as f32).floor()
            } else if j % 17 == 0 {
                0.0
            } else {
                x.abs()
            };
        }
    }
    v
}

/// [`top_k`] of `k` over `rows` score rows of `n` pools ([`topk_scores`] with `levels`) on
/// `backend` (`legion qsa-bench --topk`, #1240): the best time of a call over `reps` calls, and
/// how many rows differ from the CPU rule ([`top_k_row`], the order included).
#[cfg(feature = "cuda")]
pub fn topk_ms(
    backend: &mut Backend,
    n: usize,
    rows: usize,
    k: usize,
    levels: u32,
    reps: usize,
) -> (f64, usize) {
    use crate::ggml::ComputeAllocator;
    let scores = topk_scores(n, rows, levels, 11 + n as u64);
    let ctx = Context::new(8, 8);
    let s = ctx
        .new_tensor(types::F32, &[n as i64, rows as i64])
        .as_input();
    let top = top_k(&ctx, s, k as i64).as_output();
    let mut graph = ctx.new_graph(8);
    graph.expand(top);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    s.set_f32(&scores);
    backend.compute(&graph).unwrap();
    let mut ms = f64::INFINITY;
    for _ in 0..reps.max(1) {
        let t0 = std::time::Instant::now();
        backend.compute(&graph).unwrap();
        ms = ms.min(t0.elapsed().as_secs_f64() * 1e3);
    }
    let got = top.to_i32();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = rows.div_ceil(threads);
    let differ = std::thread::scope(|sc| {
        let jobs: Vec<_> = (0..rows)
            .step_by(per)
            .map(|r0| {
                let (scores, got) = (&scores, &got);
                sc.spawn(move || {
                    let mut want = vec![0i32; k];
                    (r0..(r0 + per).min(rows))
                        .filter(|&r| {
                            top_k_row(&scores[r * n..(r + 1) * n], &mut want);
                            want[..] != got[r * k..(r + 1) * k]
                        })
                        .count()
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap()).sum()
    });
    (ms, differ)
}

/// Where [`scores_dec_ms`] keeps the pool keys.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecLayout {
    /// The indexer cache (raw and pooled halves, each pool's key in its last member's row),
    /// 64-row blocks in a scrambled order (a used cache).
    Scrambled,
    /// The same with the blocks in order (a fresh cache).
    Seq,
    /// Probe: the pool keys contiguous (256-byte rows, pool j in row j).
    Compact,
}

/// One layout of [`scores_dec`] in [`scores_dec_ms`]: tokens a CTA takes (0: the launcher's
/// pick), best ms per call, entries whose bits differ from ggml's chain, from the CPU rule, and
/// from the first run.
#[cfg(feature = "cuda")]
pub struct ScoresDecRun {
    pub tpc: i32,
    pub ms: f64,
    pub differ_chain: usize,
    pub differ_cpu: usize,
    pub differ_first: usize,
}

/// [`scores_dec`] against ggml's chain on `backend` for a decode step of `ng` tokens over
/// `n_pool` listed pools (`legion qsa-bench --scores-dec`, #1245, #1251, #1257): F16 keys in
/// `layout`, token `t` seeing pools `t * 13 .. n_pool - t * 7` (every token another range, as an
/// MTP verify step's tokens or a batch's sequences). As in the model, `layers` caches of their
/// own (a buffer outside the graph's memory) are read one op each in one graph, so the keys come
/// from DRAM and not from L2; the time is the graph's best over `reps` divided by `layers`.
/// Each of `tpcs` (tokens a CTA; the first should be 1) is timed. Returns the chain's best ms per call
/// and the op's runs.
#[cfg(feature = "cuda")]
pub fn scores_dec_ms(
    backend: &mut Backend,
    n_pool: usize,
    ng: usize,
    reps: usize,
    layers: usize,
    layout: DecLayout,
    tpcs: &[i32],
) -> (f64, Vec<ScoresDecRun>) {
    use crate::ggml::ComputeAllocator;
    let (d, nh) = (128usize, 4usize);
    let layers = layers.max(1);
    let blocks = (4 * n_pool).div_ceil(64) + 1;
    // Cache rows and the pooled key's offset in a row (F16 elements).
    let (rows, row, off) = match layout {
        DecLayout::Compact => (n_pool, d, 0),
        _ => (blocks * 64, 2 * d, d),
    };
    let cells: Vec<i32> = (0..n_pool)
        .map(|j| {
            let p = 4 * j + 3;
            match layout {
                // Block b of the sequence sits in cache block (b * 7919) % blocks (7919 is prime).
                DecLayout::Scrambled => (((p / 64) * 7919) % blocks * 64 + p % 64) as i32,
                DecLayout::Seq => p as i32,
                DecLayout::Compact => j as i32,
            }
        })
        .collect();
    let cache = f16_bytes(&noise(row * rows, 21));
    let q = noise(d * nh * ng, 22);
    let w = vec![1.0 / (d as f32).sqrt(); nh * ng];
    let vis: Vec<i32> = (0..ng)
        .flat_map(|t| {
            [
                (t * 13).min(n_pool) as i32,
                n_pool.saturating_sub(t * 7) as i32,
            ]
        })
        .collect();
    let bias: Vec<f32> = (0..n_pool).map(|j| j as f32 * 1e-30).collect();
    // The inputs, in a buffer of their own.
    let ins = Context::new(2 * layers + 4, 0);
    let idx: Vec<_> = (0..layers)
        .map(|_| ins.new_tensor(types::F16, &[row as i64, rows as i64]))
        .collect();
    let ct: Vec<_> = (0..layers)
        .map(|_| ins.new_tensor(types::I32, &[n_pool as i64]))
        .collect();
    let qt = ins.new_tensor(types::F32, &[d as i64, nh as i64, ng as i64]);
    let wt = ins.new_tensor(types::F32, &[nh as i64, ng as i64]);
    let vt = ins.new_tensor(types::I32, &[2, ng as i64]);
    let bt = ins.new_tensor(types::F32, &[n_pool as i64]);
    ins.alloc_tensors(backend.buffer_type()).unwrap();
    for (i, c) in idx.iter().zip(&ct) {
        i.set_bytes(&cache);
        c.set_i32(&cells);
    }
    qt.set_f32(&q);
    wt.set_f32(&w);
    vt.set_i32(&vis);
    bt.set_f32(&bias);
    let run = |backend: &mut Backend, fused: bool| -> (f64, Vec<f32>) {
        let ctx = Context::new(16 * layers, 16 * layers);
        let outs: Vec<_> = idx
            .iter()
            .zip(&ct)
            .map(|(&ix, &c)| {
                let pooled = ctx.view_2d(ix, [d as i64, rows as i64], ix.nb()[1], off * 2);
                if fused {
                    scores_dec(&ctx, qt, pooled, c, wt, vt, bt)
                } else {
                    let keys = ctx.reshape_3d(ctx.get_rows(pooled, c), d as i64, 1, n_pool as i64);
                    let mask = pool_mask(&ctx, vt, n_pool as i64);
                    ctx.add(ctx.lightning_indexer(qt, keys, wt, mask), bt)
                }
                .as_output()
            })
            .collect();
        let mut graph = ctx.new_graph(16 * layers);
        for &o in &outs {
            graph.expand(o);
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
            .unwrap();
        backend.compute(&graph).unwrap();
        let got = outs[0].to_f32();
        // Every layer reads the same keys: the same scores.
        for o in &outs[1..] {
            assert!(
                o.to_f32()
                    .iter()
                    .zip(&got)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        let mut ms = f64::INFINITY;
        for _ in 0..reps.max(1) {
            let t0 = std::time::Instant::now();
            backend.compute(&graph).unwrap();
            ms = ms.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        (ms / layers as f64, got)
    };
    let (chain_ms, chain) = run(backend, false);
    let differ = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
    };
    // The CPU rule from the same F16 keys.
    let mut keyf = vec![0f32; d];
    let mut cpu = vec![0f32; ng * n_pool];
    for t in 0..ng {
        let (first, end) = (vis[2 * t] as usize, vis[2 * t + 1] as usize);
        for j in 0..n_pool {
            let want = if j < first || j >= end {
                f32::NEG_INFINITY
            } else {
                let at = (cells[j] as usize * row + off) * 2;
                let h: Vec<u16> = (0..d)
                    .map(|i| u16::from_ne_bytes([cache[at + 2 * i], cache[at + 2 * i + 1]]))
                    .collect();
                // SAFETY: equal lengths.
                unsafe { ffi::ggml_fp16_to_fp32_row(h.as_ptr(), keyf.as_mut_ptr(), d as i64) };
                let s = score_dec_row(
                    &q[t * d * nh..(t + 1) * d * nh],
                    &keyf,
                    &w[t * nh..(t + 1) * nh],
                );
                (s + 0.0) + bias[j]
            };
            cpu[t * n_pool + j] = want;
        }
    }
    let mut out = Vec::new();
    let mut first: Option<Vec<f32>> = None;
    for &tpc in tpcs {
        set_scores_dec_tpc(tpc);
        let (ms, op) = run(backend, true);
        set_scores_dec_tpc(0);
        let differ_first = first.as_deref().map_or(0, |f| differ(f, &op));
        out.push(ScoresDecRun {
            tpc,
            ms,
            differ_chain: differ(&chain, &op),
            differ_cpu: differ(&cpu, &op),
            differ_first,
        });
        first.get_or_insert(op);
    }
    (chain_ms, out)
}

pub(crate) fn f16_bytes(v: &[f32]) -> Vec<u8> {
    let mut h = vec![0u16; v.len()];
    // SAFETY: equal lengths.
    unsafe { ffi::ggml_fp32_to_fp16_row(v.as_ptr(), h.as_mut_ptr(), v.len() as i64) };
    h.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

/// FNV-1a over the bits of `v`.
pub(crate) fn bits_hash(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
        (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01b3)
    })
}

/// Each token's pools in [`prompt_ms`]: `n_tok` rows of 512 sorted, distinct pools below the
/// token's own (pools of 4; `n_ctx - n_tok + t` is token `t`'s position). `local`: the tokens
/// of each run of 64 share 448 of their pools (a prompt's neighbours pick mostly the same
/// pools, so their K / V rows meet in L2), the other 64 their own; else every token picks
/// pseudo-random pools of the whole context.
#[cfg(feature = "cuda")]
pub(crate) fn prompt_pools(n_ctx: usize, n_tok: usize, local: bool) -> Vec<Vec<usize>> {
    let r = noise(n_tok * 512, 4);
    let shared = noise(n_tok.div_ceil(64) * 448, 5);
    (0..n_tok)
        .map(|t| {
            let below = (n_ctx - n_tok + t) / 4;
            let pick = |x: f32| ((x.abs() * below as f32) as usize).min(below - 1);
            let mut pools: Vec<usize> = if local {
                let g = t / 64 * 448;
                let first = (n_ctx - n_tok + t / 64 * 64) / 4;
                (0..448)
                    .map(|j| ((shared[g + j].abs() * first as f32) as usize).min(first - 1))
                    .chain((0..64).map(|j| pick(r[t * 512 + j])))
                    .collect()
            } else {
                (0..512).map(|j| pick(r[t * 512 + j])).collect()
            };
            pools.sort_unstable();
            pools.dedup();
            pools
        })
        .collect()
}

/// One kernel's time in [`prompt_ms`].
#[cfg(feature = "cuda")]
pub struct Timing {
    pub kernel: PromptKernel,
    /// Milliseconds per call: the best round's mean over its `reps` calls.
    pub ms: f64,
    /// [`bits_hash`] of the output: equal for kernels that agree bit for bit.
    pub bits: u64,
    /// Selected keys over all tokens (each kv head reads them all).
    pub keys: u64,
    /// Chunks of 32 selected keys over all tokens (the prompt kernels' unit of work).
    pub chunks: u64,
    /// K / V rows a pair of neighbouring tokens sharing a 64-slot window would load over all
    /// tokens (each kv head, [`super::sel_dump::pair_window`]): what sharing could save.
    pub pair_rows: u64,
    /// The context and tokens run (a recorded layout's own).
    pub ctx: usize,
    pub tokens: usize,
}

/// The selections [`prompt_ms`] runs.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub enum Layout<'a> {
    /// [`prompt_pools`], local.
    Local,
    /// [`prompt_pools`], spread.
    Spread,
    /// Every token the first token's [`prompt_pools`] (local) plus its own tail: all tokens read
    /// the same K / V rows, so they stay in L2 (the L2 hit ceiling).
    Same,
    /// Recorded selection rows (`LEGION_DEBUG_QSA_SEL`): `row` I32s a token, the count, then
    /// the positions; the block table in order.
    Real { rows: &'a [i32], row: usize },
}

/// Times [`attention`] on `backend` at qwen4exp's shape (head size 256, `heads` = (query
/// heads, kv heads): (24, 2) on one GPU, (12, 1) a rank of two under tensor parallelism) with
/// caches of `types`: `n_tok` tokens at the end of an `n_ctx` context, every token with the
/// pools of [`prompt_pools`] (2,048 keys or fewer) plus its tail, or the recorded rows of
/// [`Layout::Real`] (their tokens and positions instead). Each round runs every kernel of
/// `kernels` in turn, one warm-up call and `reps` timed ones. Leaves the launches on
/// [`PromptKernel::Auto`].
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn prompt_ms(
    backend: &mut Backend,
    types: KvTypes,
    heads: (i64, i64),
    n_ctx: usize,
    n_tok: usize,
    reps: usize,
    rounds: usize,
    layout: Layout<'_>,
    kernels: &[PromptKernel],
) -> Vec<Timing> {
    use crate::ggml::ComputeAllocator;
    let (n_ctx, n_tok) = match layout {
        Layout::Real { rows, row } => {
            let last = (0..rows.len() / row)
                .map(|r| rows[r * row + rows[r * row].max(0) as usize])
                .max()
                .unwrap_or(0);
            (last as usize + 1, rows.len() / row)
        }
        _ => (n_ctx, n_tok),
    };
    let n_blocks = n_ctx / KV_BLOCK + 1;
    let (n_head, n_head_kv) = heads;
    let hp = hparams(256, n_head, n_head_kv);
    let kv = KvPool::new_ring(&hp, backend.buffer_type(), n_blocks, &[0], None, types).unwrap();
    let (kp, vp) = kv.pools(0);
    let fill = |t: Tensor<'_>, ty: KvType, seed: u64| {
        let x = noise(t.elements(), seed);
        if ty == KvType::F16 {
            t.set_bytes(&f16_bytes(&x));
        } else {
            t.set_bytes(&crate::ggml::quantize(ty.ggml(), &x, t.ne()[0] as usize));
        }
    };
    fill(kp, types.k, 1);
    fill(vp, types.v, 2);
    let ctx = Context::new(16, 16);
    let q = ctx
        .new_tensor(types::F32, &[256, n_head, n_tok as i64, 1])
        .as_input();
    let table = ctx.new_tensor(types::I32, &[n_blocks as i64, 1]).as_input();
    let cap = match layout {
        Layout::Real { row, .. } => row - 1,
        _ => 512 * 4 + 3,
    };
    let sel = ctx
        .new_tensor(types::I32, &[1 + cap as i64, n_tok as i64])
        .as_input();
    let att = attention(&ctx, q, kp, vp, table, sel).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(att);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    q.set_f32(&noise(q.elements(), 3));
    table.set_i32(&(0..n_blocks as i32).collect::<Vec<_>>());
    // Every token: its pools' members, then its tail.
    let rows = match layout {
        Layout::Real { rows, .. } => rows.to_vec(),
        _ => {
            let mut rows = Vec::with_capacity(n_tok * (1 + cap));
            let mut pools = prompt_pools(n_ctx, n_tok, !matches!(layout, Layout::Spread));
            if matches!(layout, Layout::Same) {
                let first = pools[0].clone();
                pools.iter_mut().for_each(|p| *p = first.clone());
            }
            for (t, pools) in pools.iter().enumerate() {
                let p = n_ctx - n_tok + t;
                let mut row: Vec<i32> = pools
                    .iter()
                    .flat_map(|&b| (0..4).map(move |k| (b * 4 + k) as i32))
                    .collect();
                row.extend(((p + 1) / 4 * 4..=p).map(|x| x as i32));
                let n = row.len();
                rows.push(n as i32);
                rows.extend(row);
                rows.resize(rows.len() + cap - n, -1);
            }
            rows
        }
    };
    let (mut keys, mut chunks) = (0u64, 0u64);
    for r in rows.chunks_exact(1 + cap) {
        keys += r[0] as u64;
        chunks += (r[0] as u64).div_ceil(32);
    }
    let (pair_rows, _) = super::sel_dump::pair_window(&rows, 1 + cap, n_tok);
    sel.set_i32(&rows);
    let mut out: Vec<Timing> = kernels
        .iter()
        .map(|&kernel| Timing {
            kernel,
            ms: f64::INFINITY,
            bits: 0,
            keys,
            chunks,
            pair_rows,
            ctx: n_ctx,
            tokens: n_tok,
        })
        .collect();
    for _ in 0..rounds.max(1) {
        for o in out.iter_mut() {
            set_prompt_kernel(o.kernel);
            backend.compute(&graph).unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                backend.compute(&graph).unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps.max(1) as f64;
            o.ms = o.ms.min(ms);
            o.bits = bits_hash(&att.to_f32());
        }
    }
    set_prompt_kernel(PromptKernel::Auto);
    out
}
