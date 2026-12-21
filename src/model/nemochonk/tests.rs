use super::*;
use crate::ggml::Backend;

fn tiny_model(dir: &tempfile::TempDir, seed: u64, top_k: u32) -> GgufFile {
    let path = dir.path().join(format!("tiny-{seed}-{top_k}.gguf"));
    tiny::write(&path, seed, top_k).unwrap();
    GgufFile::open(&path).unwrap()
}

#[test]
fn parses_the_tiny_model() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_model(&dir, 3, 4096);
    let hp = Hparams::from_gguf(&g).unwrap();
    assert_eq!(hp.arch.name(), ARCH);
    let p = params(&hp).unwrap();
    let mixers: Vec<bool> = p.mixers.iter().map(|&m| m == Mixer::Attention).collect();
    assert_eq!(mixers, tiny::MIXERS.to_vec());
    assert_eq!(
        p.ffn,
        vec![
            Ffn::Dense(tiny::N_FF),
            Ffn::None,
            Ffn::Moe(tiny::N_FF_EXP),
            Ffn::Moe(tiny::N_FF_EXP),
            Ffn::None,
            Ffn::Moe(tiny::N_FF_EXP),
        ]
    );
    assert_eq!(p.gdp.d_value, tiny::D_VALUE);
    assert_eq!(p.indexer.top_k, 4096);
    assert!(!p.bias_on_logits && p.weights_norm);
    assert_eq!(hp.n_head_kv, 1);
    assert_eq!(hp.n_vocab, tiny::n_vocab());
    // The recurrent slots' arithmetic: the conv's channels and `[128, 128, heads]` states.
    assert_eq!(
        hp.ssm_d_inner + 2 * hp.ssm_n_group * hp.ssm_d_state,
        p.gdp.conv_channels()
    );
    assert_eq!(hp.ssm_d_inner / hp.ssm_dt_rank, tiny::D_KEY);
    assert!(hp.arch.is_recurrent(&hp, 0));
    assert!(!hp.arch.is_recurrent(&hp, 2));
    assert!(hp.arch.indexed(2) && !hp.arch.indexed(1));
}

#[test]
fn checks_the_tiny_model() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_model(&dir, 3, 4096);
    let r = check::check(&g).unwrap();
    assert!(r.ok(), "{r:?}");
    assert!(r.unread.is_empty(), "{:?}", r.unread);
    assert!(r.cuda_types.is_empty(), "{:?}", r.cuda_types);
}

fn max_diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    // f32::max skips a NaN, so a non-finite logit would pass unseen.
    assert!(
        a.iter().chain(b).all(|v| v.is_finite()),
        "non-finite logits"
    );
    let diff = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    (diff, a.iter().fold(0f32, |m, v| m.max(v.abs())))
}

/// A prompt in one pass and the same tokens as a short prompt then one token per step (the
/// conv history, the DeltaProduct states and the KV cache carried between steps): the same
/// logits at every position.
#[test]
fn decode_matches_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_model(&dir, 5, 4096);
    let mut b = Backend::cpu().unwrap();
    b.set_threads(2);
    let m = Model::load(&g, |_| b.buffer_type()).unwrap();
    let toks: Vec<u32> = (0..20).map(|i| (i * 11 + 5) % 60).collect();
    let whole = m.prompt_logits_all(&mut b, &toks).unwrap();
    let mut st = m.new_state(b.buffer_type(), 64).unwrap();
    let mut alloc = None;
    let mut got = m
        .forward(&mut b, &mut alloc, &mut st, &toks[..5], true)
        .unwrap();
    for &t in &toks[5..] {
        got.extend(m.forward(&mut b, &mut alloc, &mut st, &[t], false).unwrap());
    }
    let (diff, scale) = max_diff(&whole, &got);
    assert!(
        diff <= 2e-3 * scale.max(1.0),
        "max |diff| {diff} of {scale}"
    );
}

/// With an indexer budget below the gathered span but above the prompt, the selection (the
/// lightning indexer, its top-k and the mask) keeps every visible key: the logits of the
/// model that never selects.
#[test]
fn selection_within_budget_is_dense() {
    let dir = tempfile::tempdir().unwrap();
    let dense = tiny_model(&dir, 7, 4096);
    let sparse = tiny_model(&dir, 7, 32);
    let mut b = Backend::cpu().unwrap();
    b.set_threads(2);
    let toks: Vec<u32> = (0..24).map(|i| (i * 7 + 3) % 50).collect();
    let md = Model::load(&dense, |_| b.buffer_type()).unwrap();
    let want = md.prompt_logits_all(&mut b, &toks).unwrap();
    let ms = Model::load(&sparse, |_| b.buffer_type()).unwrap();
    let got = ms.prompt_logits_all(&mut b, &toks).unwrap();
    let (diff, scale) = max_diff(&want, &got);
    assert!(
        diff <= 1e-4 * scale.max(1.0),
        "max |diff| {diff} of {scale}"
    );
}

/// With an indexer budget below the visible keys the selection drops some: the logits leave
/// the dense model's, and a prompt in one pass and the same tokens one per step (the cached
/// index keys scored again each step) select alike.
#[test]
fn selection_over_budget_drops_keys() {
    let dir = tempfile::tempdir().unwrap();
    let dense = tiny_model(&dir, 9, 4096);
    let sparse = tiny_model(&dir, 9, 8);
    let mut b = Backend::cpu().unwrap();
    b.set_threads(2);
    let toks: Vec<u32> = (0..20).map(|i| (i * 13 + 2) % 55).collect();
    let md = Model::load(&dense, |_| b.buffer_type()).unwrap();
    let want = md.prompt_logits_all(&mut b, &toks).unwrap();
    let ms = Model::load(&sparse, |_| b.buffer_type()).unwrap();
    let whole = ms.prompt_logits_all(&mut b, &toks).unwrap();
    let n_vocab = whole.len() / toks.len();
    // The first 8 positions see at most 8 keys: no selection yet.
    let (diff, scale) = max_diff(&want[..8 * n_vocab], &whole[..8 * n_vocab]);
    assert!(
        diff <= 1e-4 * scale.max(1.0),
        "max |diff| {diff} of {scale}"
    );
    let (diff, scale) = max_diff(&want[8 * n_vocab..], &whole[8 * n_vocab..]);
    assert!(
        diff > 1e-3 * scale.max(1.0),
        "no key dropped: {diff} of {scale}"
    );
    let mut st = ms.new_state(b.buffer_type(), 64).unwrap();
    let mut alloc = None;
    let mut got = ms
        .forward(&mut b, &mut alloc, &mut st, &toks[..5], true)
        .unwrap();
    for &t in &toks[5..] {
        got.extend(
            ms.forward(&mut b, &mut alloc, &mut st, &[t], false)
                .unwrap(),
        );
    }
    let (diff, scale) = max_diff(&whole, &got);
    assert!(
        diff <= 2e-3 * scale.max(1.0),
        "max |diff| {diff} of {scale}"
    );
}

/// Long contexts take prompt steps whose dense scores fit; short ones keep the defaults.
#[test]
fn prompt_steps_fit_the_context() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_model(&dir, 3, 2048);
    let hp = Hparams::from_gguf(&g).unwrap();
    assert_eq!(prompt_step_cap(&hp, 2048, false), None);
    // 4 GiB over ctx × 2 heads × 4 bytes.
    assert_eq!(prompt_step_cap(&hp, 1 << 16, false), Some(8192));
    assert_eq!(prompt_step_cap(&hp, 1 << 24, false), Some(256));
    // Paged steps score in chunks.
    assert_eq!(prompt_step_cap(&hp, 1 << 24, true), None);
}

/// The listing: none within the budget, every position of every sequence plus a spare entry
/// past it, padded so that decode steps keep their shape for a while; score chunks fit.
#[test]
fn sparse_listing_and_chunks() {
    use crate::model::core::{Logits, SeqInput};
    let blocks: Vec<u32> = (0..256).collect();
    let toks = vec![0u32; 512];
    let group = |n_past: &[usize], n_tok: usize| {
        let seqs = n_past
            .iter()
            .map(|&p| SeqInput {
                tokens: &toks[..n_tok],
                n_past: p,
                blocks: &blocks,
                ring: 0,
                logits: Logits::Last,
                media: None,
            })
            .collect();
        Group {
            slot: 0,
            seqs,
            verify: false,
        }
    };
    assert_eq!(sparse::listed(&group(&[2047], 1), 2048), 0);
    assert_eq!(sparse::listed(&group(&[100, 1000], 1), 2048), 0);
    // 2049 + 3001 positions, padded to a multiple of 256.
    let n = sparse::listed(&group(&[2048, 3000], 1), 2048);
    assert!(n > 2049 + 3001 && n % 256 == 0, "{n}");
    // The next decode steps keep the shape until the padding runs out.
    assert_eq!(sparse::listed(&group(&[2049, 3001], 1), 2048), n);
    // A prompt chunk: a quarter of its positions, a power of two, at most 4096.
    let n = sparse::listed(&group(&[10_000], 512), 2048);
    assert!(n > 10_512 && n % 2048 == 0, "{n}");
    assert_eq!(sparse::chunk_tokens(4096, 262_144), 512);
    assert_eq!(sparse::chunk_tokens(100, 262_144), 100);
    assert_eq!(sparse::chunk_tokens(4096, 1 << 30), 64);
    assert_eq!(sparse::step_bytes(2048, 4096, 2048), 0);
}

/// The logits of two sequences' prompts in 16-token chunks (past a small indexer budget),
/// then 4 decode steps of both in one group, with `attention`, on one CPU stage or (`split`)
/// two: layers `0..split` and `split..`. With `cache`, the routed experts run over an expert
/// cache of that many slots per layer ([`cached`]); its stats come back too.
fn two_sequences(
    g: &GgufFile,
    attention: crate::model::core::Attention,
    split: Option<usize>,
    cache: Option<u64>,
) -> (
    Vec<Vec<f32>>,
    Option<crate::residency::experts::ResidencyStats>,
) {
    use crate::model::core::{Executor, Logits, SeqInput};
    let cpu = || {
        let mut b = Backend::cpu().unwrap();
        b.set_threads(2);
        b
    };
    let b = cpu();
    let m = Model::load(g, |_| b.buffer_type()).unwrap();
    let n_layer = m.hp.n_layer;
    let stages = match split {
        Some(at) => vec![(b, 0..at), (cpu(), at..n_layer)],
        None => vec![(b, 0..n_layer)],
    };
    let mut exec =
        Executor::new_staged_ring(m, stages, 16, 2, 0, None, Default::default()).unwrap();
    exec.set_attention(attention);
    if let Some(slots) = cache {
        let r = cached(&exec, slots);
        exec.set_experts(Some(r));
    }
    let blocks: Vec<Vec<u32>> = vec![(0..8).collect(), (8..16).collect()];
    let prompts: [Vec<u32>; 2] = [
        (0..40).map(|i| (i * 13 + 2) % 55).collect(),
        (0..25).map(|i| (i * 7 + 5) % 50).collect(),
    ];
    let mut n_past = [0usize; 2];
    let mut rows = Vec::new();
    let mut last = [0u32; 2];
    for (s, p) in prompts.iter().enumerate() {
        for c in p.chunks(16) {
            let groups = [Group {
                slot: s,
                verify: false,
                seqs: vec![SeqInput {
                    tokens: c,
                    n_past: n_past[s],
                    blocks: &blocks[s],
                    ring: 0,
                    logits: Logits::All,
                    media: None,
                }],
            }];
            let r = exec.step(&groups).unwrap();
            n_past[s] += c.len();
            last[s] = *r.argmax.last().unwrap();
            rows.extend(r.rows);
        }
    }
    for _ in 0..4 {
        let toks = [[last[0]], [last[1]]];
        let seqs = (0..2)
            .map(|s| SeqInput {
                tokens: &toks[s],
                n_past: n_past[s],
                blocks: &blocks[s],
                ring: 0,
                logits: Logits::Last,
                media: None,
            })
            .collect();
        let r = exec
            .step(&[Group {
                slot: 0,
                verify: false,
                seqs,
            }])
            .unwrap();
        for s in 0..2 {
            n_past[s] += 1;
            last[s] = r.argmax[s];
        }
        rows.extend(r.rows);
    }
    let stats = exec.experts_mut().map(|r| r.stats());
    (rows, stats)
}

/// A gateless expert cache ([`crate::residency::ResidencyConfig::gateless`]) of `slots`
/// experts per MoE layer over `exec`'s model, in its first stage's (CPU) memory, swapping at
/// any gain.
fn cached(
    exec: &crate::model::core::Executor,
    slots: u64,
) -> crate::residency::experts::ExpertResidency {
    use crate::residency::experts::{ExpertResidency, LayerPlace};
    use crate::residency::policy::SwapRule;
    use crate::residency::{ExpertMode, ResidencyConfig};
    let hp = exec.hp().clone();
    let model = exec.model();
    let moe: Vec<usize> = (0..hp.n_layer)
        .filter(|&il| {
            model
                .tensor(&format!("blk.{il}.ffn_up_exps.weight"))
                .is_some()
        })
        .collect();
    let il = moe[0];
    let per: u64 = ["ffn_up_exps", "ffn_down_exps"]
        .iter()
        .map(|k| {
            let t = model.tensor(&format!("blk.{il}.{k}.weight")).unwrap();
            (t.nbytes() / t.ne()[2] as usize) as u64
        })
        .sum::<u64>()
        + 4;
    let buft = crate::residency::buft_of(
        model
            .tensor(&format!("blk.{il}.ffn_up_exps.weight"))
            .unwrap(),
    )
    .unwrap();
    let cfg = ResidencyConfig {
        mode: ExpertMode::Cache,
        swaps: SwapRule {
            budget: 6,
            margin: 0.0,
            ratio: 0.0,
        },
        decay: 0.9,
        gateless: !hp.arch.routed_gate(),
        ..Default::default()
    };
    ExpertResidency::new(
        hp.n_layer,
        hp.n_expert as usize,
        hp.n_expert_used as usize,
        |n| model.tensor(n),
        |_| None,
        |_| Some(LayerPlace { cuda: None, buft }),
        |_| slots * per * moe.len() as u64,
        &cfg,
    )
    .unwrap()
}

/// Batch steps through the paged ops (the sparse kernels' CPU code past the indexer's budget)
/// give the gather path's logits (dense attention with the selection's mask): two sequences,
/// prompts in chunks past the budget, then decode steps of both in one group.
#[test]
fn paged_selection_matches_gather() {
    use crate::model::core::Attention;
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_model(&dir, 11, 8);
    let (want, _) = two_sequences(&g, Attention::Gather, None, None);
    let (got, _) = two_sequences(&g, Attention::Paged, None, None);
    assert_eq!(want.len(), got.len());
    for (i, (a, b)) in want.iter().zip(&got).enumerate() {
        let (diff, scale) = max_diff(a, b);
        assert!(
            diff <= 2e-3 * scale.max(1.0),
            "row {i}: max |diff| {diff} of {scale}"
        );
    }
}

/// Two pipeline stages (each with recurrent and attention layers: the hyper-connection
/// streams, the DeltaProduct states and the sparse attention's pools on both sides of the
/// hand-over) give one stage's logits, on the paged and the gather path.
#[test]
fn two_stages_match_one() {
    use crate::model::core::Attention;
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_model(&dir, 11, 8);
    let split = 3;
    assert!(tiny::MIXERS[..split].contains(&true) && tiny::MIXERS[split..].contains(&true));
    assert!(tiny::MIXERS[..split].contains(&false) && tiny::MIXERS[split..].contains(&false));
    for attention in [Attention::Paged, Attention::Gather] {
        let (want, _) = two_sequences(&g, attention, None, None);
        let (got, _) = two_sequences(&g, attention, Some(split), None);
        assert_eq!(want.len(), got.len());
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            let (diff, scale) = max_diff(a, b);
            assert!(
                diff <= 1e-5 * scale.max(1.0),
                "{attention:?} row {i}: max |diff| {diff} of {scale}"
            );
        }
    }
}

/// The routed experts over a gateless expert cache (up and down in slots, the gate kind the
/// cache's stand-in): every MoE layer is cached, the cache hits and swaps, and the logits are
/// the plain path's, on one stage and on two.
#[test]
fn expert_cache_takes_gateless_experts() {
    use crate::model::core::Attention;
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_model(&dir, 11, 8);
    let moe = tiny::FFN.iter().filter(|&&f| f == 2).count();
    assert!(moe > 0);
    for split in [None, Some(3)] {
        let (want, _) = two_sequences(&g, Attention::Paged, split, None);
        let (got, stats) = two_sequences(&g, Attention::Paged, split, Some(3));
        let stats = stats.expect("an expert cache");
        assert_eq!(stats.layers, moe, "{split:?}");
        assert!(
            stats.slots >= moe && stats.slots <= 3 * moe,
            "{split:?}: {stats:?}"
        );
        assert!(stats.hits > 0 && stats.misses > 0, "{split:?}: {stats:?}");
        assert!(stats.swaps > 0, "{split:?}: {stats:?}");
        assert_eq!(want.len(), got.len());
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            let (diff, scale) = max_diff(a, b);
            assert!(
                diff <= 1e-5 * scale.max(1.0),
                "{split:?} row {i}: max |diff| {diff} of {scale}"
            );
        }
    }
}
