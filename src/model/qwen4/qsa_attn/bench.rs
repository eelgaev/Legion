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

/// [`topk_scores`] without ties, the top of each row in one window of `n / 64` pools (a
/// different place each row): what a sample of the row sees least well (#1244).
#[cfg(feature = "cuda")]
pub(crate) fn topk_scores_cluster(n: usize, rows: usize, seed: u64) -> Vec<f32> {
    let mut v = topk_scores(n, rows, 0, seed);
    let w = (n / 64).max(1);
    for (r, row) in v.chunks_mut(n).enumerate() {
        let at = (r * 7919) % (n - w + 1);
        for x in &mut row[at..at + w] {
            *x += 1.0;
        }
    }
    v
}

/// The score rows of `legion qsa-bench --topk`.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug)]
pub enum TopkData {
    /// [`topk_scores`] without ties.
    Plain,
    /// [`topk_scores`] rounded to this many levels.
    Ties(u32),
    /// [`topk_scores_cluster`].
    Cluster,
}

/// [`topk_ms`]'s result.
#[cfg(feature = "cuda")]
pub struct TopkMs {
    /// Best time of a [`top_k`] call.
    pub topk: f64,
    /// Rows of [`top_k`] that differ from the CPU rule ([`top_k_row`], the order included).
    pub topk_differ: usize,
    /// Best time of a [`select`] call on the picks (#1392): pools listed in position order
    /// (a prompt step's), or scrambled when asked.
    pub select: f64,
    /// Rows of [`select`] that differ from the CPU rule (`select_row` on the same picks).
    pub select_differ: usize,
}

/// [`top_k`] of `k` over `rows` score rows of `n` pools (`data`) on `backend` (`legion
/// qsa-bench --topk`, #1240), then [`select`] of the picks (pool `j` the positions `4 j ..
/// 4 j + 3`, or a scrambled pool order with `scramble`): the best time of each over `reps`
/// calls, and the rows that differ from the CPU rules.
#[cfg(feature = "cuda")]
pub fn topk_ms(
    backend: &mut Backend,
    n: usize,
    rows: usize,
    k: usize,
    data: TopkData,
    reps: usize,
    scramble: bool,
) -> TopkMs {
    use crate::ggml::ComputeAllocator;
    let seed = 11 + n as u64;
    let scores = match data {
        TopkData::Plain => topk_scores(n, rows, 0, seed),
        TopkData::Ties(levels) => topk_scores(n, rows, levels, seed),
        TopkData::Cluster => topk_scores_cluster(n, rows, seed),
    };
    let ctx = Context::new(8, 8);
    let s = ctx
        .new_tensor(types::F32, &[n as i64, rows as i64])
        .as_input();
    let top = top_k(&ctx, s, k as i64).as_output();
    // A prompt step's pools: pool j holds positions 4 m(j) .. 4 m(j) + 3, m the identity (pools
    // in position order) or a permutation; each token's tail is its own position and the two
    // before it, its position past every pool.
    let kpool = 4usize;
    let mult = if scramble { block_mult(n) } else { 1 };
    let members: Vec<i32> = (0..n)
        .flat_map(|j| (0..kpool).map(move |c| (kpool * ((j * mult) % n) + c) as i32))
        .collect();
    let pos_v: Vec<i32> = (0..rows).map(|r| (kpool * n + r) as i32).collect();
    let tail_v: Vec<i32> = pos_v
        .iter()
        .flat_map(|&p| [p, p - 1, p - 2 - 4 * n as i32])
        .collect();
    let pidx = ctx
        .new_tensor(types::I32, &[kpool as i64, n as i64])
        .as_input();
    let tail = ctx
        .new_tensor(types::I32, &[kpool as i64 - 1, rows as i64])
        .as_input();
    let pos = ctx.new_tensor(types::I32, &[rows as i64]).as_input();
    let sel = select(&ctx, top, s, pidx, tail, Some(pos)).as_output();
    let mut graph = ctx.new_graph(8);
    graph.expand(top);
    let mut both = ctx.new_graph(8);
    both.expand(sel);
    ctx.alloc_graph(&both, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    s.set_f32(&scores);
    pidx.set_i32(&members);
    tail.set_i32(&tail_v);
    pos.set_i32(&pos_v);
    backend.compute(&both).unwrap();
    let mut time = |g: &crate::ggml::Graph<'_>| {
        let mut ms = f64::INFINITY;
        for _ in 0..reps.max(1) {
            let t0 = std::time::Instant::now();
            backend.compute(g).unwrap();
            ms = ms.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        ms
    };
    let ms = time(&graph);
    let ms_both = time(&both);
    let got = top.to_i32();
    let got_sel = sel.to_i32();
    let row_len = sel.ne()[0] as usize;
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
    let mut want = vec![0i32; row_len];
    let select_differ = (0..rows)
        .filter(|&r| {
            let row = &scores[r * n..(r + 1) * n];
            super::select_row(
                &got[r * k..(r + 1) * k],
                |j| row[j],
                |j, c| members[j * kpool + c],
                kpool,
                &tail_v[r * (kpool - 1)..(r + 1) * (kpool - 1)],
                Some(pos_v[r]),
                &mut want,
            );
            want[..] != got_sel[r * row_len..(r + 1) * row_len]
        })
        .count();
    TopkMs {
        topk: ms,
        topk_differ: differ,
        select: ms_both - ms,
        select_differ,
    }
}

/// A multiplier coprime to `blocks` (from 7919 up): block b of a benched sequence sits in cache
/// block (b * mult) % blocks, a permutation for every pool count.
#[cfg(feature = "cuda")]
fn block_mult(blocks: usize) -> usize {
    let gcd = |mut a: usize, mut b: usize| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    (7919..).find(|&m| gcd(m, blocks) == 1).unwrap()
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
/// pick, -1: the launcher's pick on the keys' FP8 copies, #1378), best ms per call, entries whose
/// bits differ from ggml's chain, from the CPU rule (for FP8 keys the CPU rule on the same
/// codes), and from the first run (0 for FP8 keys).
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
/// from DRAM and not from L2; a call's time is the graph's divided by `layers`. The chain and
/// each of `tpcs` (tokens a CTA; the first should be 1) are run over `reps` graphs, in rounds
/// that put each of them in every position once (round r runs them rotated by r), so clock ramp
/// or heat favours none; each one's time is its best graph. A `tpc` of -1 runs
/// [`scores_dec_keys`] on FP8 copies of the keys (#1378: 128 codes a row, one scale a row).
/// Returns the chain's best ms per call and the op's runs.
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
    let mult = block_mult(blocks);
    let cells: Vec<i32> = (0..n_pool)
        .map(|j| {
            let p = 4 * j + 3;
            match layout {
                // Block b of the sequence sits in cache block (b * mult) % blocks.
                DecLayout::Scrambled => (((p / 64) * mult) % blocks * 64 + p % 64) as i32,
                DecLayout::Seq => p as i32,
                DecLayout::Compact => j as i32,
            }
        })
        .collect();
    let cache = f16_bytes(&noise(row * rows, 21));
    // FP8 copies of the keys (only read with a tpc of -1): row r's from the F16 key at `off`.
    let fp8 = tpcs.contains(&-1);
    let (mut codes, mut scales) = (Vec::new(), Vec::new());
    if fp8 {
        codes = vec![0u8; d * rows];
        let mut keyf = vec![0f32; d];
        for r in 0..rows {
            let at = (r * row + off) * 2;
            // SAFETY: d F16 values from `at` (the row holds `row` >= off + d).
            unsafe {
                ffi::ggml_fp16_to_fp32_row(
                    cache[at..].as_ptr() as *const u16,
                    keyf.as_mut_ptr(),
                    d as i64,
                )
            };
            scales.push(key_fp8_row(&keyf, &mut codes[r * d..(r + 1) * d]));
        }
    }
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
    let ins = Context::new(4 * layers + 4, 0);
    let idx: Vec<_> = (0..layers)
        .map(|_| ins.new_tensor(types::F16, &[row as i64, rows as i64]))
        .collect();
    let k8: Vec<_> = (0..if fp8 { layers } else { 0 })
        .map(|_| {
            (
                ins.new_tensor(types::I8, &[d as i64, rows as i64]),
                ins.new_tensor(types::F32, &[rows as i64]),
            )
        })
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
    for (c, sc) in &k8 {
        c.set_bytes(&codes);
        sc.set_f32(&scales);
    }
    qt.set_f32(&q);
    wt.set_f32(&w);
    vt.set_i32(&vis);
    bt.set_f32(&bias);
    // way None: ggml's chain; Some(-1): the op on the FP8 copies; Some(_): the op.
    let run = |backend: &mut Backend, way: Option<i32>, reps: usize| -> (f64, Vec<f32>) {
        let ctx = Context::new(16 * layers, 16 * layers);
        let outs: Vec<_> = idx
            .iter()
            .zip(&ct)
            .enumerate()
            .map(|(l, (&ix, &c))| {
                let pooled = ctx.view_2d(ix, [d as i64, rows as i64], ix.nb()[1], off * 2);
                if way == Some(-1) {
                    let (codes, scales) = k8[l];
                    let f = Fp8Keys {
                        codes,
                        scales,
                        kpool: 1,
                    };
                    scores_dec_keys(&ctx, qt, pooled, c, wt, vt, bt, Some(f))
                } else if way.is_some() {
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
    // None: ggml's chain; Some(tpc): the op with that layout. The bits compared below are each
    // one's first output.
    let ways: Vec<Option<i32>> = std::iter::once(None)
        .chain(tpcs.iter().map(|&t| Some(t)))
        .collect();
    let n = ways.len();
    let mut best = vec![f64::INFINITY; n];
    let mut outs: Vec<Option<Vec<f32>>> = vec![None; n];
    for r in 0..n {
        for k in 0..n {
            let v = (r + k) % n;
            if let Some(tpc) = ways[v] {
                set_scores_dec_tpc(tpc.max(0));
            }
            let (ms, got) = run(backend, ways[v], reps.max(1).div_ceil(n));
            set_scores_dec_tpc(0);
            best[v] = best[v].min(ms);
            outs[v].get_or_insert(got);
        }
    }
    let mut outs = outs.into_iter().map(Option::unwrap);
    let (chain_ms, chain) = (best[0], outs.next().unwrap());
    let differ = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
    };
    // The CPU rule from the same F16 keys.
    let mut keyf = vec![0f32; d];
    let mut cpu = vec![0f32; ng * n_pool];
    // The same on the FP8 codes: each score times its key's scale.
    let mut cpu8 = vec![0f32; if fp8 { ng * n_pool } else { 0 }];
    for t in 0..ng {
        let (first, end) = (vis[2 * t] as usize, vis[2 * t + 1] as usize);
        for j in 0..n_pool {
            if fp8 {
                cpu8[t * n_pool + j] = if j < first || j >= end {
                    f32::NEG_INFINITY
                } else {
                    let c = cells[j] as usize;
                    for (i, k) in keyf.iter_mut().enumerate() {
                        *k = crate::model::fp8::e4m3_to_f32(codes[c * d + i]);
                    }
                    let s = score_dec_row(
                        &q[t * d * nh..(t + 1) * d * nh],
                        &keyf,
                        &w[t * nh..(t + 1) * nh],
                    ) * scales[c];
                    (s + 0.0) + bias[j]
                };
            }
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
    for ((&tpc, op), &ms) in tpcs.iter().zip(outs).zip(&best[1..]) {
        if tpc == -1 {
            out.push(ScoresDecRun {
                tpc,
                ms,
                differ_chain: differ(&chain, &op),
                differ_cpu: differ(&cpu8, &op),
                differ_first: 0,
            });
            continue;
        }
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

/// [`scores_prompt_ms`]'s result: ms per call of each way to a prompt chunk's indexer scores and
/// how their outputs compare.
#[cfg(feature = "cuda")]
pub struct ScoresPrompt {
    /// ggml's chain: get_rows (F32 copy of every listed key), pool mask, lightning indexer, add.
    pub chain_ms: f64,
    /// [`scores_exact`] on the F32 copy (before #1248).
    pub copy_ms: f64,
    /// [`scores_exact`] reading the F16 keys through the cells (#1248).
    pub in_place_ms: f64,
    /// [`scores_exact`] with [`set_scores_mma`] (#1238).
    pub mma_ms: f64,
    /// Entries where the F32-copy op differs from the chain, the in-place op from the F32-copy
    /// op, and the CPU op (in place) from the CUDA one (`None`: not checked, too big).
    pub copy_differ: usize,
    pub in_place_differ: usize,
    pub cpu_differ: Option<usize>,
    /// Whether the device ran the tensor-core kernel.
    pub mma_ran: bool,
    /// Tensor-core scores against the exact ones over the visible entries: the largest
    /// |difference| over the row's largest |score|, the mean of that, entries with other bits.
    pub mma_max_rel: f64,
    pub mma_mean_rel: f64,
    pub mma_differ: usize,
    /// Each row's top `n_top` (the CPU rule) from both: the share of picks in common, mean and
    /// smallest over the rows, and the rows with the same set.
    pub overlap_mean: f64,
    pub overlap_min: f64,
    pub rows_same: usize,
    /// The tensor-core kernel on FP8 copies of the keys (#1378, --qsa-index-keys fp8): best ms,
    /// and the same error and top-`n_top` measures against the exact scores.
    pub fp8_ms: f64,
    pub fp8_max_rel: f64,
    pub fp8_mean_rel: f64,
    pub fp8_overlap_mean: f64,
    pub fp8_overlap_min: f64,
    pub fp8_rows_same: usize,
    /// Whether the device ran the FP8-key kernel ([`fp8_keys_ran`]); without it the FP8
    /// measures above are the F16 keys' fallback.
    pub fp8_ran: bool,
}

/// Whether device `dev` scores FP8 keys on the tensor cores (#1378); elsewhere the launcher
/// falls back to the F16 keys. qsa_attn.cu gates the FP8 kernel as the F16 one (compute
/// capability 8.0+ and sm_80 code in the binary, `scores_mma_on_t`), so the same probe.
#[cfg(feature = "cuda")]
pub fn fp8_keys_ran(dev: i32) -> bool {
    super::scores_mma_ok(dev)
}

/// A prompt chunk's indexer scores (`legion qsa-bench --scores-prompt`, #1238 / #1248): `ng`
/// tokens over `n_pool` listed pools, F16 keys in an indexer-cache layout (as
/// [`scores_dec_ms`]), a causal chunk's visibility (every pool before the chunk, then one more
/// pool every 4 tokens). Times ggml's chain, [`scores_exact`] on an F32 copy, in place, on the
/// tensor cores and on the tensor cores from FP8 copies of the keys (#1378); checks the bits of
/// the exact ones and measures the tensor-core shifts (score error and the top `n_top` picks of
/// each row).
#[cfg(feature = "cuda")]
pub fn scores_prompt_ms(
    backend: &mut Backend,
    n_pool: usize,
    ng: usize,
    n_top: usize,
    reps: usize,
    cpu_check: bool,
) -> ScoresPrompt {
    use crate::ggml::ComputeAllocator;
    let (d, nh) = (128usize, 4usize);
    let blocks = (4 * n_pool).div_ceil(64) + 1;
    let rows = blocks * 64;
    let mult = block_mult(blocks);
    let cells: Vec<i32> = (0..n_pool)
        .map(|j| {
            let p = 4 * j + 3;
            (((p / 64) * mult) % blocks * 64 + p % 64) as i32
        })
        .collect();
    let cache = f16_bytes(&noise(2 * d * rows, 31));
    let q: Vec<f32> = noise(d * nh * ng, 32).iter().map(|x| 3.0 * x).collect();
    let w = vec![1.0 / (d as f32).sqrt(); nh * ng];
    let before = n_pool.saturating_sub(ng / 4);
    let vis: Vec<i32> = (0..ng)
        .flat_map(|t| [0, (before + t / 4 + 1).min(n_pool) as i32])
        .collect();
    let bias: Vec<f32> = (0..n_pool).map(|j| j as f32 * 1e-30).collect();
    // Every row's FP8 copy (one scale a row) of its pooled-half key.
    let mut codes = vec![0u8; d * rows];
    let mut scales = Vec::with_capacity(rows);
    let mut keyf = vec![0f32; d];
    for r in 0..rows {
        let at = (2 * r + 1) * d * 2;
        // SAFETY: d F16 values from `at`, inside row r.
        unsafe {
            ffi::ggml_fp16_to_fp32_row(
                cache[at..].as_ptr() as *const u16,
                keyf.as_mut_ptr(),
                d as i64,
            )
        };
        scales.push(key_fp8_row(&keyf, &mut codes[r * d..(r + 1) * d]));
    }
    #[derive(Clone, Copy, PartialEq)]
    enum Way {
        Chain,
        Copy,
        InPlace,
        Mma,
        Mma8,
    }
    let run = |backend: &mut Backend, way: Way| -> (f64, Vec<f32>) {
        let ctx = Context::new(16, 16);
        // Filled once, read by every timed run: outputs too, so no node is placed over them.
        let idx = ctx
            .new_tensor(types::F16, &[2 * d as i64, rows as i64])
            .as_input()
            .as_output();
        let pooled = ctx.view_2d(idx, [d as i64, rows as i64], idx.nb()[1], d * 2);
        let qt = ctx
            .new_tensor(types::F32, &[d as i64, nh as i64, ng as i64])
            .as_input()
            .as_output();
        let ct = ctx
            .new_tensor(types::I32, &[n_pool as i64])
            .as_input()
            .as_output();
        let wt = ctx
            .new_tensor(types::F32, &[nh as i64, ng as i64])
            .as_input()
            .as_output();
        let vt = ctx
            .new_tensor(types::I32, &[2, ng as i64])
            .as_input()
            .as_output();
        let bt = ctx
            .new_tensor(types::F32, &[n_pool as i64])
            .as_input()
            .as_output();
        let k8 = ctx
            .new_tensor(types::I8, &[d as i64, rows as i64])
            .as_input()
            .as_output();
        let k8s = ctx
            .new_tensor(types::F32, &[rows as i64])
            .as_input()
            .as_output();
        let copy = || ctx.reshape_3d(ctx.get_rows(pooled, ct), d as i64, 1, n_pool as i64);
        set_scores_mma(way == Way::Mma || way == Way::Mma8);
        let out = match way {
            Way::Chain => {
                let mask = pool_mask(&ctx, vt, n_pool as i64);
                ctx.add(ctx.lightning_indexer(qt, copy(), wt, mask), bt)
            }
            Way::Copy => scores_exact(&ctx, qt, copy(), None, wt, vt, bt, true),
            Way::InPlace | Way::Mma => scores_exact(&ctx, qt, pooled, Some(ct), wt, vt, bt, true),
            Way::Mma8 => {
                let f = Fp8Keys {
                    codes: k8,
                    scales: k8s,
                    kpool: 1,
                };
                scores_exact_keys(&ctx, qt, pooled, Some(ct), wt, vt, bt, true, Some(f))
            }
        }
        .as_output();
        set_scores_mma(false);
        let mut graph = ctx.new_graph(16);
        graph.expand(out);
        ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
            .unwrap();
        idx.set_bytes(&cache);
        qt.set_f32(&q);
        ct.set_i32(&cells);
        wt.set_f32(&w);
        vt.set_i32(&vis);
        bt.set_f32(&bias);
        // Only in the graph (allocated) for the FP8 way.
        if way == Way::Mma8 {
            k8.set_bytes(&codes);
            k8s.set_f32(&scales);
        }
        backend.compute(&graph).unwrap();
        // The first call's output (see scores_dec_ms: the cache is only seen through a view).
        let got = out.to_f32();
        let mut ms = f64::INFINITY;
        for _ in 0..reps.max(1) {
            let t0 = std::time::Instant::now();
            backend.compute(&graph).unwrap();
            ms = ms.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        (ms, got)
    };
    let differ = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let (chain_ms, chain) = run(backend, Way::Chain);
    let (copy_ms, copy) = run(backend, Way::Copy);
    let (in_place_ms, in_place) = run(backend, Way::InPlace);
    let (mma_ms, mma) = run(backend, Way::Mma);
    let (fp8_ms, fp8) = run(backend, Way::Mma8);
    let cpu_differ = cpu_check.then(|| {
        let mut cpu = Backend::cpu().unwrap();
        cpu.set_threads(std::thread::available_parallelism().map_or(4, |n| n.get()));
        let (_, cpu_out) = run(&mut cpu, Way::InPlace);
        differ(&cpu_out, &in_place)
    });
    // The tensor-core shift, row by row.
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = ng.div_ceil(threads);
    let k = n_top.min(n_pool);
    let shift = |mma: &[f32]| -> Vec<(f64, f64, usize, usize, f64, f64, usize)> {
        std::thread::scope(|sc| {
            let jobs: Vec<_> = (0..ng)
                .step_by(per)
                .map(|r0| {
                    let exact = &in_place;
                    sc.spawn(move || {
                        let (mut max_rel, mut sum_rel, mut n, mut bad) =
                            (0f64, 0f64, 0usize, 0usize);
                        let (mut ov_sum, mut ov_min, mut same) = (0f64, 1f64, 0usize);
                        let (mut a, mut b) = (vec![0i32; k], vec![0i32; k]);
                        for r in r0..(r0 + per).min(ng) {
                            let (x, y) =
                                (&exact[r * n_pool..][..n_pool], &mma[r * n_pool..][..n_pool]);
                            let top = x
                                .iter()
                                .filter(|v| v.is_finite())
                                .fold(0f64, |m, v| m.max(v.abs() as f64));
                            for (u, v) in x.iter().zip(y) {
                                bad += (u.to_bits() != v.to_bits()) as usize;
                                if u.is_finite() && top > 0.0 {
                                    let e = (*u as f64 - *v as f64).abs() / top;
                                    max_rel = max_rel.max(e);
                                    sum_rel += e;
                                    n += 1;
                                }
                            }
                            top_k_row(x, &mut a);
                            top_k_row(y, &mut b);
                            a.sort_unstable();
                            b.sort_unstable();
                            let common = a.iter().filter(|i| b.binary_search(i).is_ok()).count();
                            let ov = common as f64 / k as f64;
                            ov_sum += ov;
                            ov_min = ov_min.min(ov);
                            same += (common == k) as usize;
                        }
                        (max_rel, sum_rel, n, bad, ov_sum, ov_min, same)
                    })
                })
                .collect();
            jobs.into_iter().map(|j| j.join().unwrap()).collect()
        })
    };
    let stats = shift(&mma);
    let n_rel: usize = stats.iter().map(|s| s.2).sum();
    let st8 = shift(&fp8);
    let n_rel8: usize = st8.iter().map(|s| s.2).sum();
    ScoresPrompt {
        chain_ms,
        copy_ms,
        in_place_ms,
        mma_ms,
        copy_differ: differ(&copy, &chain),
        in_place_differ: differ(&in_place, &copy),
        cpu_differ,
        mma_ran: super::scores_mma_ok(0),
        mma_max_rel: stats.iter().map(|s| s.0).fold(0.0, f64::max),
        mma_mean_rel: stats.iter().map(|s| s.1).sum::<f64>() / n_rel.max(1) as f64,
        mma_differ: stats.iter().map(|s| s.3).sum(),
        overlap_mean: stats.iter().map(|s| s.4).sum::<f64>() / ng.max(1) as f64,
        overlap_min: stats.iter().map(|s| s.5).fold(1.0, f64::min),
        rows_same: stats.iter().map(|s| s.6).sum(),
        fp8_ms,
        fp8_max_rel: st8.iter().map(|s| s.0).fold(0.0, f64::max),
        fp8_mean_rel: st8.iter().map(|s| s.1).sum::<f64>() / n_rel8.max(1) as f64,
        fp8_overlap_mean: st8.iter().map(|s| s.4).sum::<f64>() / ng.max(1) as f64,
        fp8_overlap_min: st8.iter().map(|s| s.5).fold(1.0, f64::min),
        fp8_rows_same: st8.iter().map(|s| s.6).sum(),
        fp8_ran: fp8_keys_ran(0),
    }
}

/// The prompt chunks of `legion qsa-bench --score-topk` (#1392).
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreTopkData {
    /// Noise queries and keys, a causal chunk's visibility, every 7th token seeing 300 pools
    /// (fewer than its picks: -inf picks).
    Plain,
    /// Queries and keys on a few levels (scores tied all over), no bias, every 5th token's
    /// query zero (every visible pool tied at 0).
    Ties,
    /// [`Self::Plain`] with the keys of one window of `n_pool / 64` pools four times larger: the
    /// top of every row there, where the sample sees least well.
    Cluster,
    /// [`Self::Plain`] without the tokens that see few pools: every token sees the pools before
    /// it, as in a prompt chunk deep in its context (no row falls back for them).
    Long,
}

/// [`score_topk_ms`]'s result.
#[cfg(feature = "cuda")]
pub struct ScoreTopk {
    /// Best ms of the scores alone, the scores then [`top_k`] (before #1392), and
    /// [`score_top_k`].
    pub scores_ms: f64,
    pub unfused_ms: f64,
    pub fused_ms: f64,
    /// Best ms of the same with the select after them.
    pub unfused_sel_ms: f64,
    pub fused_sel_ms: f64,
    /// Rows whose picks differ: fused against unfused, unfused against the CPU rule on its
    /// scores; score entries whose bits differ (fused against unfused: the whole row where the
    /// top-k read it, the picks' entries elsewhere, the only ones written); selection rows that
    /// differ (fused against unfused).
    pub top_differ: usize,
    pub cpu_differ: usize,
    pub score_differ: usize,
    pub select_differ: usize,
    /// Rows the top-k took from the whole row (no candidates, too few or too many), and the
    /// mean candidates of the others.
    pub fallback_rows: usize,
    pub cand_mean: f64,
    /// Rows with candidates and a dead pick: the top-k wrote their picks' scores.
    pub dead_rows: usize,
}

/// [`score_top_k`] against [`scores_exact`] then [`top_k`] for a prompt chunk of `ng` tokens
/// over `n_pool` pools, `k` picks (`legion qsa-bench --score-topk`, #1392): the keys in an
/// indexer-cache layout read in place (scrambled blocks, as [`scores_prompt_ms`]), `data` as
/// [`ScoreTopkData`] says. Times both (and the scores alone) over `reps` calls, checks the
/// picks, the scores the select reads and selections bit for bit against each other and the
/// picks against the CPU rule. With `fp8` (#1378, `--qsa-index-keys fp8`) both read FP8 copies
/// of the keys (one scale a key): [`scores_exact_keys`] then [`top_k`] against
/// [`score_top_k`].
#[cfg(feature = "cuda")]
pub fn score_topk_ms(
    backend: &mut Backend,
    n_pool: usize,
    ng: usize,
    k: usize,
    data: ScoreTopkData,
    reps: usize,
    fp8: bool,
) -> ScoreTopk {
    use crate::ggml::ComputeAllocator;
    let (d, nh, kpool) = (128usize, 4usize, 4usize);
    let blocks = (4 * n_pool).div_ceil(64) + 1;
    let rows = blocks * 64;
    let mult = block_mult(blocks);
    let cells: Vec<i32> = (0..n_pool)
        .map(|j| {
            let p = 4 * j + 3;
            (((p / 64) * mult) % blocks * 64 + p % 64) as i32
        })
        .collect();
    let ties = data == ScoreTopkData::Ties;
    let mut cache = noise(2 * d * rows, 41);
    let mut q: Vec<f32> = noise(d * nh * ng, 42).iter().map(|x| 3.0 * x).collect();
    if ties {
        cache.iter_mut().for_each(|x| *x = (2.0 * *x).round() / 2.0);
        q.iter_mut().for_each(|x| *x = x.round());
        for t in (0..ng).step_by(5) {
            q[t * d * nh..(t + 1) * d * nh].fill(0.0);
        }
    }
    if data == ScoreTopkData::Cluster {
        let w = (n_pool / 64).max(1);
        for &c in &cells[n_pool / 3..n_pool / 3 + w] {
            let at = c as usize * 2 * d + d;
            cache[at..at + d].iter_mut().for_each(|x| *x *= 4.0);
        }
    }
    let cache = f16_bytes(&cache);
    // With fp8: every row's FP8 copy (one scale a row) of its pooled-half key.
    let mut codes = vec![0u8; if fp8 { d * rows } else { 0 }];
    let mut scales = Vec::new();
    if fp8 {
        let mut keyf = vec![0f32; d];
        for r in 0..rows {
            let at = (2 * r + 1) * d * 2;
            // SAFETY: d F16 values from `at`, inside row r.
            unsafe {
                ffi::ggml_fp16_to_fp32_row(
                    cache[at..].as_ptr() as *const u16,
                    keyf.as_mut_ptr(),
                    d as i64,
                )
            };
            scales.push(key_fp8_row(&keyf, &mut codes[r * d..(r + 1) * d]));
        }
    }
    let w = vec![1.0 / (d as f32).sqrt(); nh * ng];
    let before = n_pool.saturating_sub(ng / 4);
    let vis: Vec<i32> = (0..ng)
        .flat_map(|t| {
            if t % 7 == 3 && data != ScoreTopkData::Long {
                let a = (t % 13).min(n_pool);
                [a as i32, (a + 300).min(n_pool) as i32]
            } else {
                [0, (before + t / 4 + 1).min(n_pool) as i32]
            }
        })
        .collect();
    let bias: Vec<f32> = (0..n_pool)
        .map(|j| if ties { 0.0 } else { j as f32 * 1e-30 })
        .collect();
    let members: Vec<i32> = (0..n_pool)
        .flat_map(|j| (0..kpool).map(move |c| (kpool * j + c) as i32))
        .collect();
    let pos_v: Vec<i32> = (0..ng).map(|r| (kpool * n_pool + r) as i32).collect();
    let tail_v: Vec<i32> = pos_v
        .iter()
        .flat_map(|&p| [p, p - 1, p - 2 - 4 * n_pool as i32])
        .collect();
    // (ms of the scores alone, ms of scores and picks, scores node, picks, selections)
    struct Run {
        scores_ms: f64,
        ms: f64,
        sel_ms: f64,
        rows: Vec<f32>,
        top: Vec<i32>,
        sel: Vec<i32>,
    }
    let run = |backend: &mut Backend, fused: bool| -> Run {
        let ctx = Context::new(64, 128);
        let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input().as_output();
        let idx = input(types::F16, &[2 * d as i64, rows as i64]);
        let pooled = ctx.view_2d(idx, [d as i64, rows as i64], idx.nb()[1], d * 2);
        let qt = input(types::F32, &[d as i64, nh as i64, ng as i64]);
        let ct = input(types::I32, &[n_pool as i64]);
        let wt = input(types::F32, &[nh as i64, ng as i64]);
        let vt = input(types::I32, &[2, ng as i64]);
        let bt = input(types::F32, &[n_pool as i64]);
        let pidx = input(types::I32, &[kpool as i64, n_pool as i64]);
        let tail = input(types::I32, &[kpool as i64 - 1, ng as i64]);
        let pos = input(types::I32, &[ng as i64]);
        let f8 = fp8.then(|| Fp8Keys {
            codes: input(types::I8, &[d as i64, rows as i64]),
            scales: input(types::F32, &[rows as i64]),
            kpool: 1,
        });
        let plain = scores_exact_keys(&ctx, qt, pooled, Some(ct), wt, vt, bt, true, f8);
        let (out, score, top) = if fused {
            score_top_k_rows(&ctx, qt, pooled, ct, wt, vt, bt, k as i64, f8)
        } else {
            (plain, plain, top_k(&ctx, plain, k as i64))
        };
        let (out, top) = (out.as_output(), top.as_output());
        let sel = select(&ctx, top, score, pidx, tail, Some(pos)).as_output();
        let mut g_scores = ctx.new_graph(16);
        g_scores.expand(plain.as_output());
        let mut g_sel = ctx.new_graph(32);
        g_sel.expand(sel);
        let mut g_top = ctx.new_graph(16);
        g_top.expand(top);
        let mut g_all = ctx.new_graph(32);
        g_all.expand(plain);
        g_all.expand(sel);
        g_all.expand(out);
        ctx.alloc_graph(&g_all, ComputeAllocator::new(backend.buffer_type()))
            .unwrap();
        idx.set_bytes(&cache);
        qt.set_f32(&q);
        ct.set_i32(&cells);
        wt.set_f32(&w);
        vt.set_i32(&vis);
        bt.set_f32(&bias);
        pidx.set_i32(&members);
        tail.set_i32(&tail_v);
        pos.set_i32(&pos_v);
        if let Some(f) = f8 {
            f.codes.set_bytes(&codes);
            f.scales.set_f32(&scales);
        }
        backend.compute(&g_all).unwrap();
        let mut time = |g: &crate::ggml::Graph<'_>| {
            let mut ms = f64::INFINITY;
            for _ in 0..reps.max(1) {
                let t0 = std::time::Instant::now();
                backend.compute(g).unwrap();
                ms = ms.min(t0.elapsed().as_secs_f64() * 1e3);
            }
            ms
        };
        let ms = time(&g_top);
        let sel_ms = time(&g_sel);
        let scores_ms = time(&g_scores);
        Run {
            scores_ms,
            ms,
            sel_ms,
            rows: out.to_f32(),
            top: top.to_i32(),
            sel: sel.to_i32(),
        }
    };
    let unfused = run(backend, false);
    let fused = run(backend, true);
    let (hdr, cap) = cand_header(n_pool);
    let row_f = fused.rows.len() / ng;
    let (mut score_differ, mut fallback_rows, mut cands, mut dead_rows) = (0, 0, 0usize, 0);
    for t in 0..ng {
        let (a, b) = (
            &unfused.rows[t * n_pool..][..n_pool],
            &fused.rows[t * row_f..][..n_pool],
        );
        let differ = |j: usize| a[j].to_bits() != b[j].to_bits();
        let c = fused.rows[t * row_f + hdr + 1].to_bits() as i32;
        if c < k as i32 || c > cap as i32 {
            // Scored again and written whole.
            fallback_rows += 1;
            score_differ += (0..n_pool).filter(|&j| differ(j)).count();
        } else {
            // No scores are written (#1392 rows) but, where a pick is dead, the picks': the
            // select reads no others. "All live" (header float 0 is 1) must be the truth.
            cands += c as usize;
            let picks = &fused.top[t * k..(t + 1) * k];
            if fused.rows[t * row_f + hdr].to_bits() == 1 {
                score_differ += picks
                    .iter()
                    .filter(|&&j| a[j as usize] <= f32::NEG_INFINITY || a[j as usize].is_nan())
                    .count();
            } else {
                dead_rows += 1;
                score_differ += picks.iter().filter(|&&j| differ(j as usize)).count();
            }
        }
    }
    let rows_differ = |a: &[i32], b: &[i32], len: usize| {
        (0..ng)
            .filter(|&t| a[t * len..(t + 1) * len] != b[t * len..(t + 1) * len])
            .count()
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = ng.div_ceil(threads);
    let cpu_differ = std::thread::scope(|sc| {
        let jobs: Vec<_> = (0..ng)
            .step_by(per)
            .map(|r0| {
                let u = &unfused;
                sc.spawn(move || {
                    let mut want = vec![0i32; k];
                    (r0..(r0 + per).min(ng))
                        .filter(|&r| {
                            top_k_row(&u.rows[r * n_pool..(r + 1) * n_pool], &mut want);
                            want[..] != u.top[r * k..(r + 1) * k]
                        })
                        .count()
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap()).sum()
    });
    let sel_len = unfused.sel.len() / ng;
    ScoreTopk {
        scores_ms: unfused.scores_ms.min(fused.scores_ms),
        unfused_ms: unfused.ms,
        fused_ms: fused.ms,
        unfused_sel_ms: unfused.sel_ms,
        fused_sel_ms: fused.sel_ms,
        top_differ: rows_differ(&unfused.top, &fused.top, k),
        cpu_differ,
        score_differ,
        select_differ: rows_differ(&unfused.sel, &fused.sel, sel_len),
        fallback_rows,
        dead_rows,
        cand_mean: cands as f64 / (ng - fallback_rows).max(1) as f64,
    }
}

/// The listed-pool tables of `n_seqs` sequences of about `n_ctx` positions each (#1247), written
/// as a step's packed inputs are: built on the host and copied through the pinned buffer (the
/// old way, `--no-qsa-pool-gen`), and built on the device from the block tables
/// ([`crate::ggml::pinned_io::pools`]). Returns the best host-side time of each (ms, from the
/// first table built to the copies or the build queued) and the entries of the device's tables
/// that differ from the host's.
#[cfg(feature = "cuda")]
pub fn pool_tables_ms(
    backend: &mut Backend,
    n_ctx: usize,
    n_seqs: usize,
    reps: usize,
) -> (f64, f64, usize) {
    use crate::ggml::pinned_io::PinnedIo;
    use crate::ggml::pinned_io::pools::{self, PoolSeq, PoolTables};
    let (kpool, block) = (4usize, crate::model::core::KV_BLOCK);
    let ends: Vec<usize> = (0..n_seqs).map(|i| n_ctx.saturating_sub(37 * i)).collect();
    let n_blocks: usize = ends.iter().map(|e| e.div_ceil(block)).sum::<usize>() + 1;
    // Each sequence's blocks scattered over the cache: block b of all of them is entry b of a
    // shared permutation (7919 is prime).
    let tables: Vec<Vec<u32>> = (ends.iter().enumerate())
        .map(|(i, &e)| {
            (0..e.div_ceil(block) + 1)
                .map(|b| ((b * n_seqs + i) * 7919 % n_blocks) as u32)
                .collect()
        })
        .collect();
    let seqs: Vec<PoolSeq<'_>> = (tables.iter().zip(&ends))
        .map(|(t, &e)| PoolSeq {
            blocks: t,
            n_pools: e / kpool,
        })
        .collect();
    let n_pool = seqs.iter().map(|s| s.n_pools).sum::<usize>() + 64;
    let (sentinel, pad) = (i32::MAX, (n_blocks * block) as i32);
    let ctx = Context::new(4, 0);
    let cells = ctx.new_tensor(types::I32, &[n_pool as i64]);
    let idxs = ctx.new_tensor(types::I32, &[kpool as i64, n_pool as i64]);
    let bias = ctx.new_tensor(types::F32, &[n_pool as i64]);
    ctx.alloc_tensors(backend.buffer_type())
        .expect("pool tables on the device");
    let t = PoolTables {
        cells,
        idxs,
        bias,
        kpool,
        block,
        sentinel,
        pad,
        seqs: &seqs,
    };
    let mut io = PinnedIo::default();
    let max = 256 << 20;
    // One pass of each way: `true` when the device built the tables.
    let pass = |io: &mut PinnedIo, backend: &mut Backend, gen_: bool| -> (f64, bool) {
        io.begin_packed(backend, max);
        let t0 = std::time::Instant::now();
        let built = gen_ && io.write_pools(backend, &t);
        if !gen_ {
            let (c, i, b) = pools::host(&seqs, kpool, block, n_pool, sentinel, pad);
            io.write_i32(backend, cells, &c);
            io.write_i32(backend, idxs, &i);
            io.write_f32(backend, bias, &b);
        }
        io.flush(backend);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        io.finish(backend);
        (ms, built)
    };
    let mut best = [f64::INFINITY; 2];
    let mut built = false;
    // A failed kernel launch falls back to host tables inside the build: count those too.
    let fallbacks = pools::host_fallbacks();
    for _ in 0..reps.max(2) {
        for (k, gen_) in [false, true].into_iter().enumerate() {
            let (ms, b) = pass(&mut io, backend, gen_);
            best[k] = best[k].min(ms);
            built |= b && gen_;
        }
    }
    // Clear the tables, then build them on the device once more and read them back.
    cells.set_i32(&vec![-7; n_pool]);
    idxs.set_i32(&vec![-7; n_pool * kpool]);
    bias.set_f32(&vec![-7.0; n_pool]);
    let (_, last) = pass(&mut io, backend, true);
    assert!(built && last, "the device did not build the pool tables");
    assert_eq!(
        pools::host_fallbacks(),
        fallbacks,
        "the pool table kernel failed to launch: host tables, not device-built"
    );
    let (c, i, b) = pools::host(&seqs, kpool, block, n_pool, sentinel, pad);
    let got_b = bias.to_f32();
    let differ = (cells.to_i32().iter().zip(&c))
        .filter(|(x, y)| x != y)
        .count()
        + (idxs.to_i32().iter().zip(&i))
            .filter(|(x, y)| x != y)
            .count()
        + (got_b.iter().zip(&b))
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
    (best[0], best[1], differ)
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
    /// The positions of its passes ([`set_pass_positions`]).
    pub pass: i32,
    /// Its q / p precision ([`set_attn_half`], #1375).
    pub half: AttnHalf,
    /// Milliseconds per call: the best round's mean over its `reps` calls.
    pub ms: f64,
    /// [`bits_hash`] of the output: equal for kernels that agree bit for bit.
    pub bits: u64,
    /// The output against the first kernel's: the largest absolute difference, and the RMS of
    /// the differences over the RMS of the first kernel's values (0 for the same bits).
    pub err_max: f64,
    pub err_rel: f64,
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
/// `kernels` in turn (each with its [`set_pass_positions`] value and [`AttnHalf`]), one warm-up
/// call and `reps` timed ones. Leaves the launches on [`PromptKernel::Auto`], the default passes
/// and [`AttnHalf::Off`].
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
    kernels: &[(PromptKernel, i32, AttnHalf)],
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
        .map(|&(kernel, pass, half)| Timing {
            kernel,
            pass,
            half,
            ms: f64::INFINITY,
            bits: 0,
            err_max: 0.0,
            err_rel: 0.0,
            keys,
            chunks,
            pair_rows,
            ctx: n_ctx,
            tokens: n_tok,
        })
        .collect();
    let mut reference: Option<Vec<f32>> = None;
    for _ in 0..rounds.max(1) {
        for o in out.iter_mut() {
            set_prompt_kernel(o.kernel);
            set_pass_positions(o.pass);
            set_attn_half(o.half);
            backend.compute(&graph).unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                backend.compute(&graph).unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps.max(1) as f64;
            o.ms = o.ms.min(ms);
            let y = att.to_f32();
            o.bits = bits_hash(&y);
            let r = reference.get_or_insert_with(|| y.clone());
            let (mut mx, mut d2, mut r2) = (0f64, 0f64, 0f64);
            for (&a, &b) in y.iter().zip(r.iter()) {
                let d = (a as f64 - b as f64).abs();
                mx = mx.max(d);
                d2 += d * d;
                r2 += b as f64 * b as f64;
            }
            o.err_max = mx;
            o.err_rel = if r2 > 0.0 { (d2 / r2).sqrt() } else { 0.0 };
        }
    }
    set_prompt_kernel(PromptKernel::Auto);
    set_pass_positions(DEFAULT_PASS_POSITIONS);
    set_attn_half(AttnHalf::Off);
    out
}
