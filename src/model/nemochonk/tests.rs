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

pub(super) fn max_diff(a: &[f32], b: &[f32]) -> (f32, f32) {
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
    b.set_threads(1);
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
    b.set_threads(1);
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
    b.set_threads(1);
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
    // Which steps page: `--attention` decides, and in auto a host pool (`--device cpu`) gathers.
    use crate::model::core::Attention;
    assert!(!steps_page(&hp, Attention::Gather, true));
    assert!(steps_page(&hp, Attention::Paged, false));
    assert!(!steps_page(&hp, Attention::Auto, false));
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
                tree: None,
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
    let buft = Backend::cpu().unwrap().buffer_type();
    let m = Model::load(g, |_| buft).unwrap();
    two_sequences_of(m, attention, split, cache)
}

/// [`two_sequences`] of a loaded model (one rank's, for [`tp`]'s tests).
pub(super) fn two_sequences_of(
    m: Model,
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
        b.set_threads(1);
        b
    };
    let b = cpu();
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
                    tree: None,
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
                tree: None,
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

/// Captures of any layers (a DFlash drafter's target layers: the next layer's normed read of
/// the streams, the last layer's normed output) come out of one stage and of two alike (layer
/// 2's runs in layer 3, past the split), a row per token each, and differ from layer to layer.
#[test]
fn captures_of_any_layer_match_over_stages() {
    use crate::model::core::{Executor, Logits};
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_model(&dir, 11, 8);
    let p: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % 55).collect();
    let mut got = Vec::new();
    for split in [None, Some(3)] {
        let cpu = || {
            let mut b = Backend::cpu().unwrap();
            b.set_threads(1);
            b
        };
        let b = cpu();
        let m = Model::load(&g, |_| b.buffer_type()).unwrap();
        let n_layer = m.hp.n_layer;
        assert_eq!(m.hp.arch.capture_runs_in(2, n_layer), 3);
        assert_eq!(m.hp.arch.capture_runs_in(n_layer - 1, n_layer), n_layer - 1);
        let stages = match split {
            Some(at) => vec![(b, 0..at), (cpu(), at..n_layer)],
            None => vec![(b, 0..n_layer)],
        };
        let mut e =
            Executor::new_staged_ring(m, stages, 16, 2, 0, None, Default::default()).unwrap();
        let layers = vec![0, 2, 3, n_layer - 1];
        e.capture_hidden(layers.clone());
        let out = one_seq_step(&mut e, &p, 0, Logits::Last, false);
        assert_eq!(out.hidden.len(), layers.len(), "{split:?}");
        for h in &out.hidden {
            assert_eq!(h.len(), p.len() * tiny::E as usize, "{split:?}");
            assert!(h.iter().all(|v| v.is_finite()), "{split:?}");
        }
        assert_ne!(out.hidden[0], out.hidden[1]);
        got.push(out.hidden);
    }
    for (i, (a, b)) in got[0].iter().zip(&got[1]).enumerate() {
        let (diff, scale) = max_diff(a, b);
        assert!(
            diff <= 1e-5 * scale.max(1.0),
            "capture {i}: max |diff| {diff} of {scale}"
        );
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

/// With `--control-vector-override`'s weights: a layer split and the expert cache give the
/// logits of one stage without a cache, and not the unchanged model's.
#[test]
fn changed_weights_run_split_and_over_the_expert_cache() {
    use crate::model::core::Attention;
    use crate::model::core::cvec::{ControlVector, weights};
    let dir = tempfile::tempdir().unwrap();
    let mut g = tiny_model(&dir, 11, 8);
    let (stock, _) = two_sequences(&g, Attention::Paged, None, None);
    let hp = Hparams::from_gguf(&g).unwrap();
    let o = weights::tests::vector(&dir, tiny::E as usize, hp.n_layer);
    let v = ControlVector::open(&o, &hp, ARCH).unwrap();
    weights::change_weights(&mut g, &hp, &v, Default::default()).unwrap();
    let (want, _) = two_sequences(&g, Attention::Paged, None, None);
    assert!(max_diff(&stock[0], &want[0]).0 > 1e-2);
    for (split, cache) in [(Some(3), None), (None, Some(3)), (Some(3), Some(3))] {
        let (got, _) = two_sequences(&g, Attention::Paged, split, cache);
        assert_eq!(want.len(), got.len());
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            let (diff, scale) = max_diff(a, b);
            assert!(
                diff <= 1e-5 * scale.max(1.0),
                "{split:?} {cache:?} row {i}: max |diff| {diff} of {scale}"
            );
        }
    }
}

/// One step's group of a sequence in slot 0 of `exec` (blocks 0..16), `logits` rows.
fn one_seq_step(
    exec: &mut crate::model::core::Executor,
    tokens: &[u32],
    n_past: usize,
    logits: crate::model::core::Logits,
    verify: bool,
) -> crate::model::core::StepOutput {
    use crate::model::core::{Group, SeqInput};
    let blocks: Vec<u32> = (0..16).collect();
    exec.step(&[Group {
        slot: 0,
        verify,
        seqs: vec![SeqInput {
            tokens,
            n_past,
            blocks: &blocks,
            ring: 0,
            logits,
            media: None,
            tree: None,
        }],
    }])
    .unwrap()
}

/// The model `m` in an executor of 16 blocks and 2 slots on the CPU.
fn exec_of(m: Model) -> crate::model::core::Executor {
    let mut b = Backend::cpu().unwrap();
    b.set_threads(1);
    let n_layer = m.hp.n_layer;
    crate::model::core::Executor::new_staged_ring(
        m,
        vec![(b, 0..n_layer)],
        16,
        2,
        0,
        None,
        Default::default(),
    )
    .unwrap()
}

fn tiny_exec(g: &GgufFile) -> crate::model::core::Executor {
    let b = Backend::cpu().unwrap();
    exec_of(Model::load(g, |_| b.buffer_type()).unwrap())
}

/// Verify steps roll back the DeltaProduct layers (llama.cpp#35206's replay): a sequence decoded
/// through verify steps whose drafts are partly rejected gives the logits and tokens of plain
/// one-token decoding. A verify step stores each token's conv inputs, decay and betas and
/// leaves the conv history and the states; the commit replays the kept tokens' `rank` steps
/// each from them ([`Model::nemochonk_replay`]).
#[test]
fn verify_steps_roll_back_rejected_drafts() {
    verify_roll_back(4096);
}

/// [`verify_steps_roll_back_rejected_drafts`] past the indexer's budget: from the prompt on
/// every step lists more positions than the indexer keeps, so the verify steps take the sparse
/// path, and each token's selection matches its own plain decoding step's.
#[test]
fn verify_steps_roll_back_past_the_budget() {
    verify_roll_back(8);
}

fn verify_roll_back(top_k: u32) {
    use crate::model::core::Logits;
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_model(&dir, 11, top_k);
    let p: Vec<u32> = (0..9).map(|i| (i * 7 + 4) % 60).collect();
    let n_new = 24;
    let nv = tiny::n_vocab() as u32;

    // Plain decoding: the reference tokens and each one's logits row.
    let mut plain = tiny_exec(&g);
    let out = one_seq_step(&mut plain, &p, 0, Logits::Last, false);
    let mut toks = p.clone();
    let mut rows: Vec<Vec<f32>> = Vec::new();
    let mut next = out.argmax[0];
    for _ in 0..n_new {
        toks.push(next);
        let o = one_seq_step(&mut plain, &[next], toks.len() - 1, Logits::All, false);
        rows.push(o.rows[0].clone());
        next = o.argmax[0];
    }
    toks.push(next);
    let scale = rows.iter().flatten().fold(0f32, |a, v| a.max(v.abs()));

    // Verify steps of [last, 3 drafts]: drafts right up to a point, then wrong tokens, so
    // every step rejects some (and one accepts all).
    let mut exec = tiny_exec(&g);
    exec.enable_spec(4).unwrap();
    let out = one_seq_step(&mut exec, &p, 0, Logits::Last, false);
    assert_eq!(out.argmax[0], toks[p.len()]);
    let mut at = p.len();
    let mut round = 0usize;
    while at < p.len() + n_new - 4 {
        let right = round % 4;
        let mut feed = vec![toks[at]];
        for j in 0..3 {
            let t = toks[at + 1 + j];
            feed.push(if j < right {
                t
            } else {
                (t + 1 + j as u32) % nv
            });
        }
        let o = one_seq_step(&mut exec, &feed, at, Logits::All, true);
        // Row j of the step is the logits after feed[..=j]; accepted while the drafts match.
        let mut keep = 1;
        while keep < feed.len() && feed[keep] == o.argmax[keep - 1] {
            keep += 1;
        }
        assert_eq!(keep, 1 + right.min(3), "round {round}: accepted drafts");
        for j in 0..keep {
            let (d, _) = max_diff(&o.rows[j], &rows[at - p.len() + j]);
            // Past the budget the indexer scores four queries a step against the reference's
            // one (about 2e-4 of the scale after seven rounds); the picks and tokens stay exact.
            let tol = if top_k < 4096 { 1e-3 } else { 2e-4 };
            assert!(d <= tol * scale, "round {round}, row {j}: {d} of {scale}");
            assert_eq!(o.argmax[j], toks[at + 1 + j], "round {round}, row {j}");
        }
        exec.commit(&[(0, keep)]).unwrap();
        exec.wait_commit();
        at += keep;
        round += 1;
    }
    assert!(round >= 6, "{round} rounds");
}

/// One step of several sequences, one group each: `(slot, tokens, n_past)`, every row's logits.
/// Slot `s` uses blocks `8s..8s + 8`.
fn slots_step(
    exec: &mut crate::model::core::Executor,
    seqs: &[(usize, &[u32], usize)],
    verify: bool,
) -> crate::model::core::StepOutput {
    use crate::model::core::{Group, Logits, SeqInput};
    let blocks: Vec<Vec<u32>> = (0..2u32).map(|s| (8 * s..8 * s + 8).collect()).collect();
    let groups: Vec<Group> = seqs
        .iter()
        .map(|&(slot, tokens, n_past)| Group {
            slot,
            verify,
            seqs: vec![SeqInput {
                tokens,
                n_past,
                blocks: &blocks[slot],
                ring: 0,
                logits: Logits::All,
                media: None,
                tree: None,
            }],
        })
        .collect();
    exec.step(&groups).unwrap()
}

/// The rollback with two sequences verified in one step: commits that keep the same count in
/// both slots (one replay run) and different counts (a run each) give each sequence the logits
/// and tokens of its own plain decoding.
#[test]
fn verify_steps_roll_back_two_sequences() {
    verify_roll_back_two(4096);
}

/// [`verify_steps_roll_back_two_sequences`] past the indexer's budget (the sparse path, both
/// sequences in one group listing).
#[test]
fn verify_steps_roll_back_two_sequences_past_the_budget() {
    verify_roll_back_two(6);
}

fn verify_roll_back_two(top_k: u32) {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_model(&dir, 11, top_k);
    let prompts: [Vec<u32>; 2] = [
        (0..9).map(|i| (i * 7 + 4) % 60).collect(),
        (0..7).map(|i| (i * 5 + 11) % 60).collect(),
    ];
    let n_new = 24;
    let nv = tiny::n_vocab() as u32;

    // Plain decoding, one sequence at a time: each one's tokens and logits rows.
    let mut toks: Vec<Vec<u32>> = Vec::new();
    let mut rows: Vec<Vec<Vec<f32>>> = Vec::new();
    for (slot, p) in prompts.iter().enumerate() {
        let mut plain = tiny_exec(&g);
        let o = slots_step(&mut plain, &[(slot, p, 0)], false);
        let mut t = p.clone();
        let mut r = Vec::new();
        let mut next = o.argmax[p.len() - 1];
        for _ in 0..n_new {
            t.push(next);
            let o = slots_step(&mut plain, &[(slot, &[next], t.len() - 1)], false);
            r.push(o.rows[0].clone());
            next = o.argmax[0];
        }
        t.push(next);
        toks.push(t);
        rows.push(r);
    }
    let scale = rows
        .iter()
        .flatten()
        .flatten()
        .fold(0f32, |a, v| a.max(v.abs()));

    let mut exec = tiny_exec(&g);
    exec.enable_spec(4).unwrap();
    // The buffer all commit graphs share, reserved for the largest one (#1481).
    let commit_buffer = exec.commit_buffer_bytes();
    assert!(commit_buffer.iter().all(|&b| b > 0));
    for (slot, p) in prompts.iter().enumerate() {
        let o = slots_step(&mut exec, &[(slot, p, 0)], false);
        assert_eq!(o.argmax[p.len() - 1], toks[slot][p.len()]);
    }
    let mut at = [prompts[0].len(), prompts[1].len()];
    // Right drafts per round and slot: the same counts, then different ones.
    let plan = [[2, 2], [0, 0], [3, 1], [1, 3], [0, 2], [3, 3]];
    for (round, right) in plan.iter().enumerate() {
        let feeds: Vec<Vec<u32>> = (0..2)
            .map(|s| {
                let mut f = vec![toks[s][at[s]]];
                for j in 0..3 {
                    let t = toks[s][at[s] + 1 + j];
                    f.push(if j < right[s] {
                        t
                    } else {
                        (t + 1 + j as u32) % nv
                    });
                }
                f
            })
            .collect();
        let o = slots_step(
            &mut exec,
            &[(0, &feeds[0], at[0]), (1, &feeds[1], at[1])],
            true,
        );
        let mut keeps = Vec::new();
        for s in 0..2 {
            let base = 4 * s;
            let mut keep = 1;
            while keep < 4 && feeds[s][keep] == o.argmax[base + keep - 1] {
                keep += 1;
            }
            assert_eq!(
                keep,
                1 + right[s],
                "round {round}, slot {s}: accepted drafts"
            );
            for j in 0..keep {
                let want = &rows[s][at[s] - prompts[s].len() + j];
                let (d, _) = max_diff(&o.rows[base + j], want);
                // Two sequences per step change the matrices' row counts against the one-row
                // reference (about 2e-4 of the scale after four rounds); the tokens stay exact.
                assert!(
                    d <= 1e-3 * scale,
                    "round {round}, slot {s}, row {j}: {d} of {scale}"
                );
                assert_eq!(
                    o.argmax[base + j],
                    toks[s][at[s] + 1 + j],
                    "round {round}, slot {s}"
                );
            }
            keeps.push((s, keep));
        }
        exec.commit(&keeps).unwrap();
        exec.wait_commit();
        for (s, k) in keeps {
            at[s] += k;
        }
    }
    assert_eq!(
        exec.commit_buffer_bytes(),
        commit_buffer,
        "a commit outgrew it"
    );
    assert!(at[0] + 4 < prompts[0].len() + n_new && at[1] + 4 < prompts[1].len() + n_new);
}

/// The tiny model with its MTP head from a GGUF of its own, in an executor drafting with it.
fn mtp_exec(dir: &tempfile::TempDir) -> crate::model::core::Executor {
    let (main, head) = (dir.path().join("tiny.gguf"), dir.path().join("mtp.gguf"));
    tiny::write_with_mtp(&main, &head, 13, 4096).unwrap();
    let b = Backend::cpu().unwrap();
    let mut m = Model::load(&GgufFile::open(&main).unwrap(), |_| b.buffer_type()).unwrap();
    assert!(!m.has_mtp(), "the head is in its own file");
    m.load_mtp(&GgufFile::open(&head).unwrap(), |_| b.buffer_type())
        .unwrap();
    assert!(m.has_mtp());
    // The head file's embeddings and output head are the target's: not loaded again.
    let mw = m.mtp_weights().unwrap();
    assert!(mw.get("token_embd.weight").is_none() && mw.get("output.weight").is_none());
    assert!(mw.get("blk.6.nextn.eh_proj.weight").is_some());
    let n_layer = m.hp.n_layer;
    let mut e = exec_of(m);
    e.enable_mtp().unwrap();
    e.capture_hidden(vec![n_layer - 1]);
    e
}

/// A long prompt's step leaves room for the MTP head's take-in after it (#1530): what the plan
/// says is what the pass then allocates and keeps.
#[test]
fn a_step_plans_the_mtp_heads_take_in() {
    let dir = tempfile::tempdir().unwrap();
    let mut e = mtp_exec(&dir);
    let part = |n_tok, n_past| crate::model::core::StepPart {
        n_seqs: 1,
        n_tok,
        n_past,
        verify: false,
    };
    // The last piece of the longest prompt, not of the first or the biggest chunk.
    let parts = [part(48, 0), part(40, 24)];
    let need = e.plan_take_in(&parts, 16).unwrap();
    let bigger = e.plan_take_in(&parts, 32).unwrap();
    assert!(need > 0 && bigger > need);
    assert_eq!(need, e.plan_take_in(&[part(16, 48)], 16).unwrap());
    // A chunk smaller than a piece is taken in whole.
    let small = e.plan_take_in(&[part(8, 0)], 16).unwrap();
    assert!(small > 0 && small < need);
    // The longest prompt ends with two tokens, another one with a whole piece.
    let last_small = [part(48, 0), part(2, 48)];
    let whole = e.plan_take_in(&[part(48, 0)], 16).unwrap();
    assert!(e.plan_take_in(&last_small, 16).unwrap() >= whole);
    // No head drafts, or no prompt is read.
    assert_eq!(e.plan_take_in(&parts, 0).unwrap(), 0);
    assert_eq!(e.plan_take_in(&[part(1, 30)], 16).unwrap(), 0);
    // The pass runs: its buffer is as big as planned, and stays.
    let blocks: Vec<u32> = (0..4).collect();
    let (toks, w) = ([1u32; 16], e.mtp_width());
    let group = mtp_group(&toks, 48, &blocks, crate::model::core::Logits::None);
    e.mtp_step(&[group], &vec![0.0; 16 * w]).unwrap();
    assert_eq!(e.plan_take_in(&parts, 16).unwrap(), 0);
    assert_eq!(e.plan_take_in(&parts, 32).unwrap(), bigger - need);
}

/// An MTP group of the tokens `tokens` at `n_past` in slot 0.
fn mtp_group<'a>(
    tokens: &'a [u32],
    n_past: usize,
    blocks: &'a [u32],
    logits: crate::model::core::Logits,
) -> crate::model::core::Group<'a> {
    crate::model::core::Group {
        slot: 0,
        verify: false,
        seqs: vec![crate::model::core::SeqInput {
            tokens,
            n_past,
            blocks,
            ring: 0,
            logits,
            media: None,
            tree: None,
        }],
    }
}

/// The head drafts: a prompt's take-in (in one pass, or a piece that only writes its K/V and
/// then the rest) gives the same first draft, a probability and the next draft's hidden row,
/// and a draft chained on that hidden row is a token of the vocabulary.
#[test]
fn mtp_head_drafts_from_the_target_rows() {
    use crate::model::core::Logits;
    let dir = tempfile::tempdir().unwrap();
    let p: Vec<u32> = (0..11).map(|i| (i * 5 + 3) % 60).collect();
    let blocks: Vec<u32> = (0..16).collect();
    let e_width = tiny::E as usize;
    let mut drafts = Vec::new();
    for split in [None, Some(6)] {
        let mut e = mtp_exec(&dir);
        assert_eq!(e.mtp_width(), e_width);
        let out = one_seq_step(&mut e, &p, 0, Logits::Last, false);
        let h = &out.hidden[0];
        assert_eq!(h.len(), p.len() * e_width);
        // At position i the head takes token i + 1 and the target's row i.
        let mut toks = p[1..].to_vec();
        toks.push(out.argmax[0]);
        let m = match split {
            None => e
                .mtp_step(&[mtp_group(&toks, 0, &blocks, Logits::Last)], h)
                .unwrap(),
            Some(k) => {
                let first = e
                    .mtp_step(
                        &[mtp_group(&toks[..k], 0, &blocks, Logits::None)],
                        &h[..k * e_width],
                    )
                    .unwrap();
                assert!(first.argmax.is_empty());
                e.mtp_step(
                    &[mtp_group(&toks[k..], k, &blocks, Logits::Last)],
                    &h[k * e_width..],
                )
                .unwrap()
            }
        };
        assert_eq!(m.argmax.len(), 1);
        assert!((m.argmax[0] as i64) < tiny::n_vocab());
        assert!(m.pmax[0] > 0.0 && m.pmax[0] <= 1.0, "{}", m.pmax[0]);
        assert_eq!(m.hidden.len(), e_width);
        assert!(m.hidden.iter().all(|v| v.is_finite()));
        // The next draft from the head's own row.
        let next = [m.argmax[0]];
        let m2 = e
            .mtp_step(
                &[mtp_group(&next, p.len(), &blocks, Logits::Last)],
                &m.hidden,
            )
            .unwrap();
        assert!((m2.argmax[0] as i64) < tiny::n_vocab());
        drafts.push((m.argmax[0], m.pmax[0], m2.argmax[0]));
    }
    let (a, b) = (drafts[0], drafts[1]);
    assert_eq!((a.0, a.2), (b.0, b.2), "take-in pieces change the drafts");
    assert!((a.1 - b.1).abs() <= 1e-5, "{} vs {}", a.1, b.1);
}

/// The one-node clamped squared ReLU matches ggml's five nodes on the CPU (the CPU's tanh is not
/// ggml's, so within rounding; the CUDA kernel uses ggml-cuda's functions and flags), and gives
/// relu(x)^2 without a clamp.
#[test]
fn relu_clamp_node_matches_ggml_chain() {
    use crate::ggml::ComputeAllocator;
    let n = 1000usize;
    let x: Vec<f32> = (0..n).map(|i| (i as f32 - 500.0) * 0.11).collect();
    let mut cpu = Backend::cpu().expect("cpu backend");
    let ctx = Context::new(32, 16);
    let xt = ctx.new_tensor(types::F32, &[n as i64]);
    ctx.alloc_tensors(cpu.buffer_type()).unwrap();
    xt.set_f32(&x);
    let c = 16.0f32;
    assert!(act::takes(xt));
    let ours = act::relu_clamp_sqr(&ctx, xt, 1.0 / c, c);
    let plain = act::relu_clamp_sqr(&ctx, xt, 0.0, 0.0);
    let ggml = ctx.sqr(ctx.relu(ctx.scale(ctx.tanh(ctx.scale(xt, 1.0 / c)), c)));
    let mut g = ctx.new_graph(32);
    g.expand(ours);
    g.expand(plain);
    g.expand(ggml);
    ctx.alloc_graph(&g, ComputeAllocator::new(cpu.buffer_type()))
        .unwrap();
    cpu.compute(&g).unwrap();
    let (a, p, b) = (ours.to_f32(), plain.to_f32(), ggml.to_f32());
    for i in 0..n {
        assert!(
            (a[i] - b[i]).abs() <= 1e-5 * b[i].abs().max(1.0),
            "{i}: {} vs {}",
            a[i],
            b[i]
        );
        assert_eq!(a[i].to_bits(), act::reference(x[i], 1.0 / c, c).to_bits());
        let r = x[i].max(0.0);
        assert_eq!(p[i], r * r);
    }
    assert!(a.iter().all(|&v| v <= c * c));
}

/// Image rows take the place of their tokens' embeddings (#1489), in prompt chunks that cut the
/// image: rows copied from other tokens' embeddings give those tokens' logits, whatever ids stand
/// at their positions, and other rows give other logits up to the prompt's end.
#[test]
fn image_rows_stand_in_for_embeddings() {
    use crate::model::core::{Executor, ImageSpan, Logits, Media, SeqInput};
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_model(&dir, 11, 4096);
    let text: Vec<u32> = (0..40).map(|i| (i * 13 + 2) % 55).collect();
    // 3 lines of 5 rows from token 10 on: the first two chunks of 16 share them.
    let (start, nx, ny) = (10, 5, 3);
    let span = start..start + nx * ny;
    let e = tiny::E as usize;
    let tensors = tiny::tensors(11);
    let embd = &tensors
        .iter()
        .find(|t| t.0 == "token_embd.weight")
        .unwrap()
        .2;
    let rows: Vec<f32> = (text[span.clone()].iter())
        .flat_map(|&t| embd[t as usize * e..][..e].to_vec())
        .collect();
    let mut hidden = text.clone();
    hidden[span].fill(1);
    let run = |tokens: &[u32], rows: Option<Vec<f32>>| {
        let media = rows.map(|r| {
            let rows = r.into();
            Media::sequential(
                vec![ImageSpan {
                    start,
                    nx,
                    ny,
                    rows,
                }],
                e,
            )
        });
        let mut b = Backend::cpu().unwrap();
        b.set_threads(1);
        let m = Model::load(&g, |_| b.buffer_type()).unwrap();
        let stages = vec![(b, 0..m.hp.n_layer)];
        let mut exec =
            Executor::new_staged_ring(m, stages, 16, 2, 0, None, Default::default()).unwrap();
        let blocks: Vec<u32> = (0..8).collect();
        let mut out = Vec::new();
        for (i, c) in tokens.chunks(16).enumerate() {
            let step = [Group {
                slot: 0,
                verify: false,
                seqs: vec![SeqInput {
                    tokens: c,
                    n_past: i * 16,
                    blocks: &blocks,
                    ring: 0,
                    logits: Logits::Last,
                    media: media.as_ref(),
                    tree: None,
                }],
            }];
            out = exec.step(&step).unwrap().rows.concat();
        }
        out
    };
    let want = run(&text, None);
    let (diff, scale) = max_diff(&want, &run(&hidden, Some(rows.clone())));
    assert!(diff <= 2e-3 * scale.max(1.0), "{diff} of {scale}");
    let other = rows.iter().rev().map(|v| -v).collect();
    let (diff, scale) = max_diff(&want, &run(&hidden, Some(other)));
    assert!(
        diff > 1e-2 * scale.max(1.0),
        "the rows are not read: {diff} of {scale}"
    );
}

/// The CPU node splits its values over the workers, each borrowing only its own range: more
/// workers than values (some with none) and uneven splits give every value once.
#[test]
fn relu_clamp_node_splits_over_cpu_workers() {
    use crate::ggml::ComputeAllocator;
    let c = 4.0f32;
    for (n, threads) in [(5usize, 8usize), (37, 3), (1000, 7)] {
        let x: Vec<f32> = (0..n).map(|i| (i as f32 - n as f32 / 2.0) * 0.3).collect();
        let mut cpu = Backend::cpu().expect("cpu backend");
        cpu.set_threads(threads);
        let ctx = Context::new(8, 8);
        let xt = ctx.new_tensor(types::F32, &[n as i64]);
        ctx.alloc_tensors(cpu.buffer_type()).unwrap();
        xt.set_f32(&x);
        let ours = act::relu_clamp_sqr(&ctx, xt, 1.0 / c, c);
        let mut g = ctx.new_graph(8);
        g.expand(ours);
        ctx.alloc_graph(&g, ComputeAllocator::new(cpu.buffer_type()))
            .unwrap();
        cpu.compute(&g).unwrap();
        let want: Vec<u32> = x
            .iter()
            .map(|&v| act::reference(v, 1.0 / c, c).to_bits())
            .collect();
        let got: Vec<u32> = ours.to_f32().iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, want, "{n} values on {threads} threads");
    }
}

/// On a GPU every cache type pages, past the indexer's budget too: a gathered step there scores
/// every position densely (46 GiB for 8,192 tokens of a 128K context).
#[test]
#[ignore = "needs a GPU"]
fn every_cache_type_pages_past_the_budget_on_a_gpu() {
    use crate::ggml::{DeviceKind, device_by_kind};
    use crate::model::core::KvType::{Bf16, F16, Q4_0, Q8_0, Tq3, Tq4};
    use crate::model::core::{KvPool, KvTypes, Logits, SeqInput};
    let gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("a GPU");
    let gpu = gpu.init().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_model(&dir, 3, 8);
    let cpu = Backend::cpu().unwrap();
    let mut m = Model::load(&g, |_| cpu.buffer_type()).unwrap();
    // Heads the kernels take (the tiny model's are 64 wide); nothing is computed.
    m.hp.head_dim = 128;
    let layers: Vec<usize> = (0..m.hp.n_layer)
        .filter(|&il| m.hp.is_attention(il))
        .collect();
    let tokens = [1u32; 20];
    let past = Group {
        slot: 0,
        seqs: vec![SeqInput {
            tokens: &tokens,
            n_past: 0,
            blocks: &[0],
            ring: 0,
            logits: Logits::Last,
            media: None,
            tree: None,
        }],
        verify: false,
    };
    let same = [F16, Bf16, Q8_0, Q4_0, Tq3, Tq4].map(|ty| (ty, ty));
    for (k, v) in same.into_iter().chain([(F16, Q8_0), (Q4_0, F16)]) {
        let types = KvTypes { k, v };
        let kv = KvPool::new_ring(&m.hp, gpu.buffer_type(), 2, &layers, None, types).unwrap();
        assert!(m.paged_for(&kv, std::slice::from_ref(&past)), "{types:?}");
    }
}
