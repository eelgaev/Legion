//! The per-layer embedding's conv: the token-major path (verify groups, one-token steps) and the
//! row path prompt chunks take give the same bits, output and carried history alike (#462).

use std::cell::RefCell;

use super::*;
use crate::ggml::{Backend, ComputeAllocator};
use crate::model::core::{Logits, SeqInput};

/// Deterministic values in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f32> {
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

fn ple_params(conv_kernel: i64, ngram: usize) -> PleParams {
    PleParams {
        layer: 1,
        ngram,
        heads_per_ngram: 1,
        conv_kernel,
        eos: 0,
        head_dim: 1,
        multipliers: vec![1; ngram],
        offsets: Vec::new(),
        vocab_sizes: Vec::new(),
        blocks: None,
        fp8_scale: None,
        table_type: None,
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// One chunk of `nt` tokens through both paths, each from its own history (`ha`, `hb`):
/// (token-major output, its new history, row output, its new history).
fn conv_step(
    backend: &mut Backend,
    width: i64,
    ns: i64,
    nt: i64,
    ple: &PleParams,
    (ha, hb, wv, xv): (&[f32], &[f32], &[f32], &[f32]),
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let hist = ple.history();
    let ctx = Context::new(256, 512);
    let state = |h: &[f32]| {
        let t = ctx.new_tensor(types::F32, &[hist, width, ns]);
        (t.as_input().as_output(), h.to_vec())
    };
    let ((sa, ha), (sb, hb)) = (state(ha), state(hb));
    let w = ctx
        .new_tensor(types::F32, &[ple.conv_kernel, width])
        .as_input();
    let x = ctx.new_tensor(types::F32, &[width, nt, ns]).as_input();
    let graph = RefCell::new(ctx.new_graph(256));
    // The token-major path with the history update one-token steps take (and prompt chunks
    // took before #462).
    let padded = ctx.concat(sa, ctx.transpose(x), 0);
    ple_keep_history(&ctx, &graph, padded, sa, nt, ple);
    let oa = ctx
        .cont(ple_conv_time_major(&ctx, w, padded, nt, ple))
        .as_output();
    let ob = ctx
        .cont(ple_conv_rows(&ctx, &graph, w, sb, x, ple, false))
        .as_output();
    let mut graph = graph.into_inner();
    graph.expand(oa);
    graph.expand(ob);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    sa.set_f32(&ha);
    sb.set_f32(&hb);
    w.set_f32(wv);
    x.set_f32(xv);
    backend.compute(&graph).unwrap();
    (oa.to_f32(), sa.to_f32(), ob.to_f32(), sb.to_f32())
}

/// Runs chunks of `chunks` tokens in turn, each path carrying its own history, and asserts
/// every output and history matches bit for bit.
fn conv_paths_match(width: i64, ns: i64, chunks: &[i64], ple: &PleParams) {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(1);
    let hist = ple.history();
    let wv = noise((ple.conv_kernel * width) as usize, 4);
    let mut ha = noise((hist * width * ns) as usize, 3);
    let mut hb = ha.clone();
    for (i, &nt) in chunks.iter().enumerate() {
        let xv = noise((width * nt * ns) as usize, 10 + i as u64);
        let (oa, na, ob, nb) = conv_step(&mut backend, width, ns, nt, ple, (&ha, &hb, &wv, &xv));
        assert_eq!(oa.len(), (width * nt * ns) as usize);
        assert_eq!(bits(&oa), bits(&ob), "output, chunk {i} of {nt}");
        assert_eq!(bits(&na), bits(&nb), "history, chunk {i} of {nt}");
        assert_ne!(bits(&na), bits(&ha), "history moved, chunk {i}");
        (ha, hb) = (na, nb);
    }
}

#[test]
fn ple_conv_row_path_matches_token_major_bitwise() {
    // qwen4exp's kernel and n-gram size: a history of 9.
    let ple = ple_params(4, 3);
    // A long chunk, one shorter than the history, then single-token steps.
    conv_paths_match(40, 1, &[37, 5, 1, 1], &ple);
    // Several sequences side by side.
    conv_paths_match(24, 3, &[12, 1, 9], &ple);
}

#[test]
fn ple_conv_row_path_matches_other_shapes() {
    for (kern, ngram) in [(2, 2), (3, 4), (2, 5)] {
        let ple = ple_params(kern, ngram);
        conv_paths_match(16, 2, &[11, 2, 1], &ple);
    }
}

/// Rows the n-gram store read into RAM stay on the calling thread up to a big prompt step's
/// count; rows read from the weights' memory (page faults) take a thread per 64 as before.
#[test]
fn ple_gather_threads_keep_decode_steps_on_the_engine_thread() {
    // Decode steps of 1 to 255 sequences, 16 rows a token.
    for n_seqs in [1, 8, 16, 64, 255] {
        assert_eq!(
            ple_gather_threads(16 * n_seqs, true),
            1,
            "{n_seqs} sequences"
        );
    }
    // A 2,048-token prompt chunk.
    assert_eq!(ple_gather_threads(16 * 2048, true), PLE_GATHER_THREADS);
    assert_eq!(ple_gather_threads(2 * 4096, true), 2);
    // The weights' own memory: unchanged.
    assert_eq!(ple_gather_threads(16, false), 1);
    assert_eq!(ple_gather_threads(16 * 16, false), 4);
    assert_eq!(ple_gather_threads(16 * 2048, false), PLE_GATHER_THREADS);
    assert_eq!(ple_gather_threads(0, true), 1);
}

/// A group of `n_seqs` sequences of `n_tok` tokens each, `n_past` already cached.
fn pool_group(tokens: &[u32], n_seqs: usize, n_past: usize) -> Group<'_> {
    Group {
        slot: 0,
        seqs: (0..n_seqs)
            .map(|_| SeqInput {
                tokens,
                n_past,
                blocks: &[],
                ring: 0,
                logits: Logits::All,
                media: None,
                tree: None,
            })
            .collect(),
        verify: true,
    }
}

/// #858: at 64 steps one sequence lists the pools it did before (64-padded); more sequences'
/// decode and verify steps pad coarser, so the shape lasts at least 64 steps. 0 steps (the
/// default) lists what [`pools_listed`] does.
#[test]
fn step_pools_listed_pads_many_sequences_coarser() {
    let kpool = 4;
    let verify = [0u32; 3];
    let (one, four) = ([0u32; 1], [0u32; 4]);
    for n_past in [0, 37, 250, 1000, 5000] {
        for tokens in [&one[..], &verify, &four] {
            let g = pool_group(tokens, 1, n_past);
            assert_eq!(step_pools_listed(&g, kpool, 64), pools_listed(&g, kpool));
        }
        // Two sequences decoding without drafts: 64 x 2 / 4 = 32, still 64.
        let g = pool_group(&one, 2, n_past);
        assert_eq!(step_pools_listed(&g, kpool, 64), pools_listed(&g, kpool));
    }
    // 16 sequences of 3 tokens: 64 steps x 48 / 4 = 768 pools, padded to 1,024.
    for n_past in [0, 37, 250, 1000, 5000] {
        let g = pool_group(&verify, 16, n_past);
        let real = 16 * (n_past + 3) / kpool;
        let n = step_pools_listed(&g, kpool, 64);
        assert!(n > real && n >= pools_listed(&g, kpool), "{n_past}: {n}");
        assert_eq!(n % 1024, 0, "{n_past}: {n}");
    }
    // 4 sequences: 64 x 12 / 4 = 192, padded to 256.
    let g = pool_group(&verify, 4, 300);
    assert_eq!(step_pools_listed(&g, kpool, 64), 512);
    // Prompt chunks (more than kpool tokens a sequence) as before, and no pools without them.
    let chunk = [0u32; 600];
    // A prompt chunk is no verify group (those pad since #836, below).
    let mut g = pool_group(&chunk, 2, 4096);
    g.verify = false;
    assert_eq!(step_pools_listed(&g, kpool, 64), pools_listed(&g, kpool));
    let small = [0u32; 7];
    let mut g = pool_group(&small, 16, 100);
    g.verify = false;
    assert_eq!(step_pools_listed(&g, kpool, 64), pools_listed(&g, kpool));
    // A verify group of more than kpool tokens a sequence (MTP's 9-row verify, #836) pads too.
    let g = pool_group(&small, 16, 100);
    let n = step_pools_listed(&g, kpool, 64);
    assert!(
        n >= pools_listed(&g, kpool) && n.is_multiple_of(1024),
        "{n}"
    );
    assert_eq!(step_pools_listed(&pool_group(&verify, 16, 100), 0, 64), 0);
    for n_past in [0, 37, 250, 1000, 5000] {
        for n_seqs in [1, 4, 16] {
            let g = pool_group(&verify, n_seqs, n_past);
            assert_eq!(step_pools_listed(&g, kpool, 0), pools_listed(&g, kpool));
        }
    }
}

/// The shapes a full batch's verify steps go through over 256 tokens a sequence at 1-6 drafts (#1467):
/// many more than the 32 graphs kept at 64 pools, a few at 64 steps.
#[test]
fn a_full_batch_settles_on_a_few_listings_at_64_steps() {
    let tokens = [0u32; 7];
    let shapes = |n_seqs: usize, steps: usize| {
        let mut seen = std::collections::HashSet::new();
        for n_tok in 2..=7 {
            for n_past in 200..456 {
                let g = pool_group(&tokens[..n_tok], n_seqs, n_past);
                seen.insert((n_tok, step_pools_listed(&g, 4, steps)));
            }
        }
        seen.len()
    };
    assert!(shapes(16, 0) > 3 * 32, "{}", shapes(16, 0));
    assert!(shapes(16, 64) <= 12, "{}", shapes(16, 64));
    assert!(
        shapes(4, 64) <= 12 && shapes(4, 0) >= 24,
        "{}",
        shapes(4, 64)
    );
}

/// One sequence's decode and verify steps list whole paddings (#1467), so their shape lasts; prompt
/// chunks and several sequences list what they did.
#[test]
fn one_seq_pools_pads_a_lone_sequences_steps() {
    let (one, seven, chunk) = ([0u32; 1], [0u32; 7], [0u32; 600]);
    for n_past in [0, 250, 8_000, 8_180, 8_300] {
        let listed = |g: &Group<'_>| pools_listed(g, 4);
        let mut decode = pool_group(&one, 1, n_past);
        decode.verify = false;
        let verify = pool_group(&seven, 1, n_past);
        for g in [&decode, &verify] {
            let n = one_seq_pools(g, listed(g), 2048);
            assert!(n >= listed(g) && n.is_multiple_of(2048), "{n_past}: {n}");
            assert_eq!(one_seq_pools(g, listed(g), 0), listed(g));
        }
        let mut prompt = pool_group(&chunk, 1, n_past);
        prompt.verify = false;
        let two = pool_group(&seven, 2, n_past);
        for g in [&prompt, &two] {
            assert_eq!(one_seq_pools(g, listed(g), 2048), listed(g));
        }
    }
    assert_eq!(one_seq_pools(&pool_group(&one, 1, 9), 0, 2048), 0);
}

/// #836: a verify group of more than kpool tokens a sequence computes a fixed number of pool
/// keys (its shape-only bound, at least what it completes), whatever its positions; other
/// groups as [`pools_new`].
#[test]
fn step_pools_new_pads_long_verify_groups() {
    let kpool = 4;
    let nine = [0u32; 9];
    for n_past in 0..64 {
        for n_seqs in [1, 4, 16] {
            let g = pool_group(&nine, n_seqs, n_past);
            let real = n_seqs * ((n_past + 9) / kpool - n_past / kpool);
            assert_eq!(step_pools_new(&g, kpool), n_seqs * 3);
            assert!(step_pools_new(&g, kpool) >= real);
        }
    }
    // Plain decode and short verify groups: as before (already the bound).
    let (one, three) = ([0u32; 1], [0u32; 3]);
    for n_past in [0, 3, 37, 250] {
        for tokens in [&one[..], &three] {
            let g = pool_group(tokens, 16, n_past);
            assert_eq!(step_pools_new(&g, kpool), pools_new(&g, kpool));
        }
    }
    // Prompt chunks (not verify groups) and bounds past the scratch rows: the real count.
    let mut g = pool_group(&nine, 16, 37);
    g.verify = false;
    assert_eq!(step_pools_new(&g, kpool), pools_new(&g, kpool));
    let long = [0u32; 64];
    let g = pool_group(&long, 16, 37);
    const { assert!(16 * 16 >= QSA_SCRATCH) };
    assert_eq!(step_pools_new(&g, kpool), pools_new(&g, kpool));
    assert_eq!(step_pools_new(&pool_group(&nine, 16, 37), 0), 0);
}

/// #858: a 16-sequence verify batch keeps its listed pools (its graph shape) for at least
/// 64 steps of 3 tokens each, where 64-padding changed them every ~5 steps.
#[test]
fn step_pools_listed_keeps_the_shape_for_many_steps() {
    let kpool = 4;
    let verify = [0u32; 3];
    let listed = |n_past| step_pools_listed(&pool_group(&verify, 16, n_past), kpool, 64);
    let plain = |n_past| pools_listed(&pool_group(&verify, 16, n_past), kpool);
    let changes = |f: &dyn Fn(usize) -> usize| {
        (1..=256 / 3)
            .filter(|&s| f(100 + 3 * s) != f(100 + 3 * (s - 1)))
            .count()
    };
    let ours = changes(&listed);
    assert!(ours <= 2, "{ours} changes in 85 steps");
    assert!(changes(&plain) >= 12);
}

/// #1183: prompt steps over 4,096 tokens score their pools in aligned chunks of at most 4,096
/// tokens that cover the step in order, the later ones no bigger.
#[test]
fn qsa_score_chunks_cover_the_step_in_aligned_chunks() {
    // Up to a chunk: one, the whole step (the graph as before).
    for n in [1, 8, 512, 4095, QSA_SCORE_CHUNK] {
        assert_eq!(qsa_score_chunks(n), vec![(0, n)]);
    }
    assert_eq!(qsa_score_chunks(8192), vec![(0, 4096), (4096, 4096)]);
    assert_eq!(
        qsa_score_chunks(12288),
        vec![(0, 4096), (4096, 4096), (8192, 4096)]
    );
    assert_eq!(qsa_score_chunks(16384).len(), 4);
    assert_eq!(qsa_score_chunks(4097), vec![(0, 2112), (2112, 1985)]);
    assert_eq!(
        qsa_score_chunks(10000),
        vec![(0, 3392), (3392, 3392), (6784, 3216)]
    );
    for n in (4097..70_000)
        .step_by(997)
        .chain([8193, 12287, 16383, 65536])
    {
        let c = qsa_score_chunks(n);
        assert_eq!(c.len(), n.div_ceil(QSA_SCORE_CHUNK), "{n}");
        let mut next = 0;
        for (i, &(first, count)) in c.iter().enumerate() {
            assert_eq!(first, next, "{n}: in order, no gaps");
            assert_eq!(
                first % QSA_SCORE_ALIGN,
                0,
                "{n}: aligned to the scores' tiles"
            );
            assert!(count <= QSA_SCORE_CHUNK, "{n}: {count}");
            assert!(count > 1000, "{n}: {count}");
            assert!(
                i == 0 || count <= c[0].1,
                "{n}: the first chunk the biggest"
            );
            next += count;
        }
        assert_eq!(next, n, "{n}: every token");
    }
}

/// #1176 r37: the indexer's token shares under `--tp-seq-par` are cut by their cost.
#[test]
fn the_qsa_share_cut_gives_the_later_tokens_fewer() {
    // A 123K prompt's last 4,544-token step (pools of 4 positions, 32,768 listed): rank 0
    // takes a little more than half of the tokens, the costs about equal.
    let cut = qsa_share_cut(4544, 32768, 4);
    assert!(cut > 2272 && cut < 2320, "{cut}");
    let last = 32768.0 * 7.0 / 8.0;
    let cost =
        |r: std::ops::Range<usize>| -> f64 { r.map(|i| last - (4543 - i) as f64 / 4.0).sum() };
    let (a, b) = (cost(0..cut), cost(cut..4544));
    assert!((a - b).abs() / (a + b) < 0.002, "{a} {b}");
    // A prompt's first step: the later tokens see far more pools, the cut is well past half.
    let first = qsa_share_cut(4544, 1536, 4);
    assert!(first > 2800, "{first}");
    // Too few tokens for two shares of 8, or no pools: the even shares.
    assert_eq!(qsa_share_cut(15, 4096, 4), 0);
    assert_eq!(qsa_share_cut(4096, 4096, 0), 0);
    // Every share keeps at least 8 tokens.
    let c = qsa_share_cut(16, 64, 4);
    assert!(c == 0 || c == 8, "{c}");
}

/// The MTP head attends sparsely when its own layer's ratio is above 0 (Qwen4-35B-A3B's file
/// gives block 40 of 41 ratio 4), not when it is 0 (Flash-Next's head file) or absent.
#[test]
fn the_mtp_head_is_sparse_by_its_own_ratio() {
    use crate::gguf::{GgufFile, GgufWriter, Value};
    let params = |ratios: &[u32], blocks: u32, nextn: Option<u32>| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        let mut g = GgufWriter::new();
        let mut key = |k: &str, v: Value| {
            g.set(&format!("qwen4exp.{k}"), &v).unwrap();
        };
        key("hyper_connection.count", Value::U32(4));
        key("hyper_connection.low_rank", Value::U32(8));
        key("attention.indexer.top_k", Value::U32(64));
        key("attention.indexer.head_count", Value::U32(2));
        key("attention.indexer.key_length", Value::U32(16));
        key("block_count", Value::U32(blocks));
        key(
            "attention.compress_ratios",
            Value::Array(ratios.iter().map(|&r| Value::U32(r)).collect()),
        );
        if let Some(n) = nextn {
            key("nextn_predict_layers", Value::U32(n));
        }
        g.write(&path).unwrap();
        parse_params(&GgufFile::open(&path).unwrap(), "qwen4exp").unwrap()
    };
    let sparse_head = params(&[0, 0, 0, 4, 4], 5, Some(1));
    assert_eq!(sparse_head.qsa.as_ref().unwrap().head, 4);
    assert!(sparse_head.mtp_sparse());
    let dense_head = params(&[0, 0, 0, 4, 0], 5, Some(1));
    assert!(!dense_head.mtp_sparse());
    // No head in the file (Flash-Next's model file): the last layer is the target's.
    let no_head = params(&[0, 0, 0, 4], 4, None);
    assert_eq!(no_head.qsa.as_ref().unwrap().head, 4);
    assert!(!no_head.mtp_sparse());
}

/// #1370: a pooled indexer key is rotated to its first member's M-RoPE position, `[t, row,
/// col, t]` as llama.cpp's `set_input_kpool` does, not to the member's index in the sequence
/// (the index and the position part after an image); text-only sequences keep `[p; 4]`.
#[test]
fn pool_rope_follows_mrope_after_images() {
    use crate::model::core::{ImageSpan, Media};
    assert_eq!(pool_rope(None, 0), [0; 4]);
    assert_eq!(pool_rope(None, 4096), [4096; 4]);
    // A 20 x 15 image at tokens 4..304: t = 4, the text after it from 4 + 20.
    let rows: Vec<f32> = vec![0.0; 20 * 15];
    let span = ImageSpan {
        start: 4,
        nx: 20,
        ny: 15,
        rows: rows.into(),
    };
    let m = Media::new(vec![span], 1);
    assert_eq!(pool_rope(Some(&m), 0), [0; 4]);
    assert_eq!(pool_rope(Some(&m), 4), [4; 4]);
    assert_eq!(pool_rope(Some(&m), 4 + 20 + 3), [4, 5, 7, 4]);
    assert_eq!(pool_rope(Some(&m), 308), [28; 4]);
}

#[test]
fn a_step_with_draft_taps_skips_the_micro_batched_split() {
    // `--tp-overlap`'s micro-batched layers hand no block inputs out (#1373): a step that
    // taps for a draft model stays whole; one without (MTP's capture, plain steps) may split.
    assert!(micro_with_taps(&[], false));
    assert!(!micro_with_taps(&[1], true));
    assert!(!micro_with_taps(&[0, 19, 39], true));
    // A rank without the draft model (rank 0 alone drafts) stays whole like rank 0, so both
    // issue the same exchanges.
    assert!(!micro_with_taps(&[], true));
    // Taps alone (no communicator told of them) still keep the step whole.
    assert!(!micro_with_taps(&[1], false));
}

/// #1378: the packed pool keys (`cache_pkey-{il}`) of a model whose indexer keys are 128 wide:
/// the pool-key view's row `c` is 64 bytes past row `c - 1`, the key of every pool's last cell
/// and of every scratch cell has bytes of its own, all inside the view, and the bytes per block
/// the fit counts are what the pool allocates.
#[test]
fn packed_pool_keys_do_not_overlap() {
    use crate::model::core::{Hparams, KV_BLOCK, KvTypes};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    tiny::write_cuda_indexer(&path, None, 1).unwrap();
    let hp = Hparams::from_gguf(&crate::gguf::GgufFile::open(&path).unwrap()).unwrap();
    let backend = Backend::cpu().unwrap();
    let il = (0..hp.n_layer)
        .find(|&il| hp.owns_kv(il) && hp.arch.indexed(il))
        .expect("an indexed layer");
    let kpool = hp.arch.pool_key_rows();
    assert_eq!(kpool, 4);
    let n_blocks = 3;
    let pool = KvPool::new_ring(
        &hp,
        backend.buffer_type(),
        n_blocks,
        &[il],
        None,
        KvTypes::default(),
    )
    .unwrap();
    assert_eq!(
        KvPool::layer_block_bytes(&hp, il, KvTypes::default()),
        pool.bytes_per_block()
    );
    let ctx = Context::new(4, 0);
    let (raw, pooled) = pool.idx_rows(&ctx, il);
    assert_eq!(raw.ne()[0], 128);
    assert_eq!(pooled.ne()[0], 128);
    assert_eq!(pooled.nb()[1], 64);
    // The indexer cache holds the raw keys alone (no unused pooled half): 256 bytes a cell,
    // plus the cell's 64 of the packed pool keys.
    assert_eq!(pool.idx_cache(il).ne()[0], 128);
    assert_eq!(raw.nb()[1], 256);
    let kv = KvPool::layer_block_bytes(&hp, il, KvTypes::default()) / KV_BLOCK;
    assert_eq!(pool.cell_tensor_bytes().iter().sum::<usize>(), kv);
    assert!(pool.cell_tensor_bytes().ends_with(&[256, 64]));
    let key = 128 * 2;
    let mut cells: Vec<usize> = (0..n_blocks * KV_BLOCK / kpool)
        .map(|p| p * kpool + kpool - 1)
        .collect();
    cells.extend((0..QSA_SCRATCH).map(|i| pool.scratch_cell(i)));
    let rows = pooled.ne()[1] as usize;
    let mut spans: Vec<(usize, usize)> = cells
        .iter()
        .map(|&c| {
            assert!(c < rows, "cell {c} past the view's {rows} rows");
            assert!(c < raw.ne()[1] as usize, "cell {c} past the raw keys");
            (c * 64, c * 64 + key)
        })
        .collect();
    spans.sort_unstable();
    for w in spans.windows(2) {
        assert!(w[0].1 <= w[1].0, "pool keys {w:?} overlap");
    }
    // The keys run back to back from the first pool's, inside the view.
    assert_eq!(spans[0].0, (kpool - 1) * 64);
    assert!(spans.last().unwrap().1 <= (rows - 1) * 64 + key);
}

/// #1378: pool keys written through [`KvPool::set_pool_keys`] (ggml's `set_rows`, the path
/// without `--kv-append`) into the packed pool-key cache read back whole from the view
/// [`KvPool::idx_rows`] gives: neighbouring pools' keys, the last pool's and scratch cells',
/// none clobbering another.
#[test]
fn packed_pool_keys_round_trip_through_set_rows() {
    use crate::model::core::{Hparams, KV_BLOCK, KvTypes};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    tiny::write_cuda_indexer(&path, None, 1).unwrap();
    let hp = Hparams::from_gguf(&crate::gguf::GgufFile::open(&path).unwrap()).unwrap();
    let mut backend = Backend::cpu().unwrap();
    let il = (0..hp.n_layer)
        .find(|&il| hp.owns_kv(il) && hp.arch.indexed(il))
        .expect("an indexed layer");
    let kpool = hp.arch.pool_key_rows();
    let n_blocks = 2;
    let pool = KvPool::new_ring(
        &hp,
        backend.buffer_type(),
        n_blocks,
        &[il],
        None,
        KvTypes::default(),
    )
    .unwrap();
    let ctx = Context::new(16, 16);
    let rows = pool.idx_rows(&ctx, il).1.ne()[1] as usize;
    let last_pool = n_blocks * KV_BLOCK - 1;
    let cells = [
        kpool - 1,
        2 * kpool - 1,
        last_pool,
        pool.scratch_cell(0),
        pool.scratch_cell(QSA_SCRATCH - 1),
    ];
    assert!(
        cells.iter().all(|&c| c < rows),
        "{cells:?} past the view's {rows} rows"
    );
    let d = 128usize;
    let n = cells.len();
    // Exact in F16: quarters below 64.
    let vals: Vec<f32> = (0..d * n)
        .map(|i| (i * 37 % 251) as f32 * 0.25 - 31.0)
        .collect();
    let keys = ctx.new_tensor(types::F32, &[d as i64, n as i64]).as_input();
    let at = ctx.new_tensor(types::I64, &[n as i64]).as_input();
    let ids = ctx.new_tensor(types::I32, &[n as i64]).as_input();
    let written = pool.set_pool_keys(&ctx, il, keys, at);
    assert_eq!(written.ne()[1] as usize, rows);
    let read = ctx.get_rows(written, ids).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(read);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    keys.set_f32(&vals);
    let at_bytes: Vec<u8> = cells
        .iter()
        .flat_map(|&c| (c as i64).to_ne_bytes())
        .collect();
    at.set_bytes(&at_bytes);
    ids.set_i32(&cells.iter().map(|&c| c as i32).collect::<Vec<_>>());
    backend.compute(&graph).unwrap();
    assert_eq!(read.to_f32(), vals);
}

/// #1378: with packed pool keys [`KvPool::idx_write`] (the path without `--kv-append`) writes
/// the raw keys alone into the indexer cache, which [`KvPool::idx_rows`]'s raw view reads
/// back whole (no zero pool-key half to append).
#[test]
fn raw_keys_alone_round_trip_with_packed_pool_keys() {
    use crate::model::core::{Hparams, KvTypes};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    tiny::write_cuda_indexer(&path, None, 1).unwrap();
    let hp = Hparams::from_gguf(&crate::gguf::GgufFile::open(&path).unwrap()).unwrap();
    let mut backend = Backend::cpu().unwrap();
    let il = (0..hp.n_layer)
        .find(|&il| hp.owns_kv(il) && hp.arch.indexed(il))
        .expect("an indexed layer");
    let pool = KvPool::new_ring(
        &hp,
        backend.buffer_type(),
        1,
        &[il],
        None,
        KvTypes::default(),
    )
    .unwrap();
    let ctx = Context::new(16, 16);
    let cells = [0usize, 5, 63, pool.scratch_cell(0)];
    let (d, n) = (128usize, cells.len());
    // Exact in F16: quarters below 64.
    let vals: Vec<f32> = (0..d * n)
        .map(|i| (i * 53 % 241) as f32 * 0.25 - 29.0)
        .collect();
    let raw_keys = ctx.new_tensor(types::F32, &[d as i64, n as i64]).as_input();
    let at = ctx.new_tensor(types::I64, &[n as i64]).as_input();
    let ids = ctx.new_tensor(types::I32, &[n as i64]).as_input();
    let mut graph = ctx.new_graph(16);
    pool.idx_write(&ctx, &mut graph, il, raw_keys, at);
    let read = ctx.get_rows(pool.idx_rows(&ctx, il).0, ids).as_output();
    graph.expand(read);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    raw_keys.set_f32(&vals);
    let at_bytes: Vec<u8> = cells
        .iter()
        .flat_map(|&c| (c as i64).to_ne_bytes())
        .collect();
    at.set_bytes(&at_bytes);
    ids.set_i32(&cells.iter().map(|&c| c as i32).collect::<Vec<_>>());
    backend.compute(&graph).unwrap();
    assert_eq!(read.to_f32(), vals);
}

/// #1528: over a host tier the raw indexer keys of its blocks (and the scratch cells') are in
/// the tier, not in VRAM: written and read back through the one range, on both sides of the
/// border, with the pool keys still in VRAM for every block.
#[test]
#[cfg(feature = "cuda")]
#[ignore = "needs a GPU; note: the driver must map host NUMA memory"]
fn raw_keys_past_the_vram_blocks_live_in_the_host_tier() {
    use crate::ggml::{DeviceKind, device_by_kind};
    use crate::model::core::{Hparams, KV_BLOCK, KvTier, KvTypes};
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let caps = crate::residency::cuda::caps(0).expect("CUDA0");
    if !caps.host_numa_vmm || caps.host_numa_id < 0 {
        eprintln!("skipped: no host NUMA memory through cuMemCreate on this driver");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    tiny::write_cuda_indexer(&path, None, 1).unwrap();
    let hp = Hparams::from_gguf(&crate::gguf::GgufFile::open(&path).unwrap()).unwrap();
    let il = (0..hp.n_layer)
        .find(|&il| hp.owns_kv(il) && hp.arch.indexed(il))
        .expect("an indexed layer");
    let (hbm_blocks, n_blocks) = (2, 6);
    let tier = KvTier {
        grow_blocks: 0,
        grow_keys: false,
        lends: false,
        device: 0,
        node: caps.host_numa_id as u32,
        hbm_blocks,
        stage_blocks: 0,
        split: None,
        alias: None,
    };
    let buft = backend.buffer_type();
    let types_ = KvTypes::default();
    let pool = KvPool::new_tiered(&hp, buft, n_blocks, &[il], None, types_, Some(tier)).unwrap();
    // The same bytes per block as counted for the fit, and one template entry per tensor.
    assert_eq!(
        KvPool::layer_block_bytes(&hp, il, types_),
        pool.bytes_per_block()
    );
    assert!(pool.cell_tensor_bytes().ends_with(&[256, 64]));
    let template = pool.block_template(0);
    assert_eq!(
        template.iter().map(|e| e.stride).sum::<usize>(),
        pool.bytes_per_block()
    );
    // K, V and the raw keys have an arena part; the pool keys do not.
    let in_host: Vec<bool> = template.iter().map(|e| e.host.is_some()).collect();
    assert_eq!(in_host, [true, true, true, false]);

    let ctx = Context::new(16, 16);
    let border = hbm_blocks * KV_BLOCK;
    let last = n_blocks * KV_BLOCK - 1;
    let cells = [0, border - 1, border, last, pool.scratch_cell(0)];
    let (d, n) = (128usize, cells.len());
    // Exact in F16: quarters below 64.
    let vals: Vec<f32> = (0..d * n)
        .map(|i| (i * 53 % 241) as f32 * 0.25 - 29.0)
        .collect();
    let raw_keys = ctx.new_tensor(types::F32, &[d as i64, n as i64]).as_input();
    let at = ctx.new_tensor(types::I64, &[n as i64]).as_input();
    let ids = ctx.new_tensor(types::I32, &[n as i64]).as_input();
    let mut graph = ctx.new_graph(16);
    pool.idx_write(&ctx, &mut graph, il, raw_keys, at);
    let read = ctx.get_rows(pool.idx_rows(&ctx, il).0, ids).as_output();
    graph.expand(read);
    ctx.alloc_graph(&graph, ComputeAllocator::new(buft))
        .unwrap();
    raw_keys.set_f32(&vals);
    let at_bytes: Vec<u8> = cells
        .iter()
        .flat_map(|&c| (c as i64).to_ne_bytes())
        .collect();
    at.set_bytes(&at_bytes);
    ids.set_i32(&cells.iter().map(|&c| c as i32).collect::<Vec<_>>());
    backend.compute(&graph).unwrap();
    assert_eq!(read.to_f32(), vals);
}

/// The packed pool keys of a growing host tier take VRAM as its blocks do. A block's last key
/// reaches into the next block: that of the last block in VRAM has memory at the start, and a
/// piece's last one comes with the piece after it.
#[test]
#[cfg(feature = "cuda")]
#[ignore = "needs a GPU; note: the driver must map host NUMA memory"]
fn pool_keys_take_vram_as_the_tier_grows() {
    use crate::ggml::{DeviceKind, device_by_kind};
    use crate::model::core::{Hparams, KV_BLOCK, KvTier};
    let mut backend = (device_by_kind(DeviceKind::Gpu).expect("no GPU device"))
        .init()
        .unwrap();
    let caps = crate::residency::cuda::caps(0).expect("CUDA0");
    if !caps.host_numa_vmm || caps.host_numa_id < 0 {
        eprintln!("skipped: no host NUMA memory through cuMemCreate on this driver");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    tiny::write_cuda_indexer(&path, None, 1).unwrap();
    let hp = Hparams::from_gguf(&crate::gguf::GgufFile::open(&path).unwrap()).unwrap();
    let il = (0..hp.n_layer)
        .find(|&il| hp.owns_kv(il) && hp.arch.indexed(il))
        .expect("an indexed layer");
    // 64 bytes a row: 512 blocks are a granule of 2 MiB.
    let (hbm_blocks, n_blocks) = (2, 2 + 4 * 512);
    let tier = KvTier {
        grow_blocks: 256,
        grow_keys: true,
        lends: false,
        device: 0,
        node: caps.host_numa_id as u32,
        hbm_blocks,
        stage_blocks: 0,
        split: None,
        alias: None,
    };
    let buft = backend.buffer_type();
    let types_ = Default::default();
    let mut pool =
        KvPool::new_tiered(&hp, buft, n_blocks, &[il], None, types_, Some(tier)).unwrap();
    // The first piece and the last have theirs: two to come.
    assert_eq!(pool.keys_at(n_blocks), (2 * 512 * KV_BLOCK * 64, 0));
    assert_eq!(pool.keys_at(hbm_blocks + 511), (0, 0));
    assert_eq!(pool.keys_at(hbm_blocks + 512).0, 512 * KV_BLOCK * 64);
    let mut check = |pool: &KvPool, block: usize| {
        let ctx = Context::new(16, 16);
        let keys = ctx.new_tensor(types::F32, &[128, 1]).as_input();
        let at = ctx.new_tensor(types::I64, &[1]).as_input();
        let id = ctx.new_tensor(types::I32, &[1]).as_input();
        let mut graph = ctx.new_graph(16);
        graph.expand(pool.set_pool_keys(&ctx, il, keys, at));
        let read = (ctx.get_rows(pool.idx_rows(&ctx, il).1, id)).as_output();
        graph.expand(read);
        ctx.alloc_graph(&graph, ComputeAllocator::new(buft))
            .unwrap();
        // Exact in F16.
        let (cell, vals) = (
            (block + 1) * KV_BLOCK - 1,
            vec![(block % 512) as f32 / 4.0; 128],
        );
        keys.set_f32(&vals);
        at.set_bytes(&(cell as i64).to_ne_bytes());
        id.set_i32(&[cell as i32]);
        backend.compute(&graph).unwrap();
        assert_eq!(read.to_f32(), vals, "block {block}");
    };
    check(&pool, hbm_blocks - 1);
    for host in [511, 512, 1024, n_blocks - hbm_blocks] {
        pool.back_host(hbm_blocks + host).unwrap();
        assert!(pool.backed_blocks() >= hbm_blocks + host);
        check(&pool, hbm_blocks + host - 1);
    }
}

/// #1375: a prompt group's depth class is the passes of its deepest position (so a 32K
/// prompt's last chunk stays in one pass of 32,768 positions, and the class moves only every
/// pass); decode and verify groups, and the passes off, have none.
#[test]
fn pass_depth_counts_the_deepest_positions_passes() {
    let r = 32768;
    let chunk = [0u32; 4096];
    let mut g = pool_group(&chunk, 1, 0);
    g.verify = false;
    assert_eq!(pass_depth(&g, r), 1);
    // 32,730 positions at the step's end (a 32K prompt's last chunk): one pass.
    let last = [0u32; 4058];
    let mut g = pool_group(&last, 1, 28672);
    g.verify = false;
    assert_eq!(pass_depth(&g, r), 1);
    let mut g = pool_group(&chunk, 1, 28672);
    g.verify = false;
    assert_eq!(pass_depth(&g, r), 1);
    let mut g = pool_group(&chunk, 1, 28673);
    g.verify = false;
    assert_eq!(pass_depth(&g, r), 2);
    // 122,217 positions: 4 passes; the deepest sequence of a group counts.
    let mut g = pool_group(&chunk, 1, 122217 - 4096);
    g.verify = false;
    assert_eq!(pass_depth(&g, r), 4);
    let mut g = pool_group(&chunk, 2, 0);
    g.seqs[1].n_past = 70000;
    assert_eq!(pass_depth(&g, r), 3);
    // Passes off, and groups of at most 64 tokens (the decode kernels): none.
    assert_eq!(pass_depth(&g, 0), 0);
    let verify = [0u32; 4];
    assert_eq!(pass_depth(&pool_group(&verify, 16, 100000), r), 0);
    assert_eq!(pass_depth(&pool_group(&verify, 17, 100000), r), 4);
}

/// #1418: a draft model's captures of layers with [`Model::set_draft_taps`]' `stream_mean` are the mean over the
/// residual streams of each layer's completed output (the trace's `l_last`), also of the layer
/// before the per-layer embedding and of the last one; without them they are the next layer's
/// block input. The logits do not depend on either.
#[test]
fn mean_taps_are_the_layers_stream_means() {
    use crate::gguf::GgufFile;
    use crate::model::core::{Executor, Model};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("q4.gguf");
    tiny::write(&path, None, 5).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let tokens: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % 55).collect();
    let load = || {
        let b = Backend::cpu().unwrap();
        let m = Model::load(&g, |_| b.buffer_type()).unwrap();
        (m, b)
    };
    let (m, mut b) = load();
    let (hc, e) = (m.qwen4().hc.n as usize, m.hp.n_embd as usize);
    let (_, trace) = m.prompt_trace(&mut b, &tokens).unwrap();
    let layers: Vec<usize> = (0..m.hp.n_layer).collect();
    let means: Vec<Vec<f32>> = (layers.iter())
        .map(|il| {
            let t = (trace.iter())
                .find(|t| t.name == format!("l_last-{il}"))
                .unwrap();
            assert_eq!(t.data.len(), tokens.len() * hc * e);
            (0..tokens.len() * e)
                .map(|i| {
                    let (row, x) = (i / e, i % e);
                    let sum: f32 = (0..hc).map(|c| t.data[(row * hc + c) * e + x]).sum();
                    sum / hc as f32
                })
                .collect()
        })
        .collect();
    let mut runs = Vec::new();
    for mean in [true, false] {
        let (mut m, b) = load();
        m.set_draft_taps(layers.clone(), mean);
        let n_layer = m.hp.n_layer;
        let mut exec =
            Executor::new_staged_ring(m, vec![(b, 0..n_layer)], 16, 2, 0, None, Default::default())
                .unwrap();
        exec.capture_hidden(layers.clone());
        let blocks: Vec<u32> = (0..16).collect();
        let group = Group {
            slot: 0,
            verify: false,
            seqs: vec![SeqInput {
                tokens: &tokens,
                n_past: 0,
                blocks: &blocks,
                ring: 0,
                logits: Logits::Last,
                media: None,
                tree: None,
            }],
        };
        runs.push(exec.step(&[group]).unwrap());
    }
    for (il, want) in means.iter().enumerate() {
        let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
        let diff = |got: &[f32]| {
            assert_eq!(got.len(), want.len());
            (got.iter().zip(want)).fold(0f32, |m, (a, b)| m.max((a - b).abs()))
        };
        assert!(diff(&runs[0].hidden[il]) <= 1e-4 * scale, "layer {il}");
        assert!(diff(&runs[1].hidden[il]) > 1e-2 * scale, "layer {il}");
    }
    assert_eq!(bits(&runs[0].rows.concat()), bits(&runs[1].rows.concat()));
}
