use super::*;

#[test]
fn caps() {
    assert_eq!(draft_cap(4, 100, 10, 8192, 50), 4);
    // Two tokens left: one draft plus the bonus.
    assert_eq!(draft_cap(4, 12, 10, 8192, 50), 1);
    assert_eq!(draft_cap(4, 11, 10, 8192, 50), 0);
    assert_eq!(draft_cap(4, 10, 10, 8192, 50), 0);
    // Context: positions n_past..=n_past + k must stay below max_ctx.
    assert_eq!(draft_cap(4, 100, 10, 53, 50), 2);
    assert_eq!(draft_cap(4, 100, 10, 51, 50), 0);
}

#[test]
fn kinds_pick_their_drafters() {
    let info = TargetInfo {
        n_layer: 4,
        n_embd: 64,
        n_vocab: 259,
        model: "tiny.gguf".into(),
        draft: None,
        gpu: false,
        threads: 1,
        ctx_size: 512,
        max_seqs: 4,
        use_ref: true,
        reads: Default::default(),
    };
    let cfg = |kind| SpecConfig {
        kind,
        k: 4,
        ..Default::default()
    };
    assert!(matches!(
        Drafting::new(
            &cfg(SpecKind::None),
            &info,
            Default::default(),
            None,
            false,
            false,
            false
        ),
        Ok(Drafting::Off)
    ));
    assert!(matches!(
        Drafting::new(
            &cfg(SpecKind::Ngram),
            &info,
            Default::default(),
            None,
            false,
            false,
            false
        ),
        Ok(Drafting::Tokens(_))
    ));
    assert!(matches!(
        Drafting::new(
            &cfg(SpecKind::Mtp),
            &info,
            Default::default(),
            None,
            false,
            false,
            false
        ),
        Ok(Drafting::Mtp(_))
    ));
}

/// A greedy target over `rows` (device argmax, logits), stop token 9 masked on the first row.
fn greedy_target<'s>(
    sampler: &'s mut Sampler,
    rows: Vec<(u32, Vec<f32>)>,
    device_picks: bool,
) -> SeqTarget<'s> {
    SeqTarget {
        sampler,
        rows: (rows.into_iter())
            .map(|(t, row)| (t, row, Vec::new()))
            .collect(),
        keep_raw: false,
        device_picks,
        raw: Vec::new(),
        mask_rows: 1,
        stop_tokens: &[9],
    }
}

fn greedy() -> Sampler {
    Sampler::new(&crate::engine::SamplingParams {
        temperature: 0.0,
        ..Default::default()
    })
}

#[test]
fn device_picks_skip_the_scan_unless_a_masked_stop_token_won() {
    // The rows' own argmax is token 3; the device argmax given differs, so the result shows
    // which of the two was used.
    let row = |hot: usize| {
        let mut r = vec![0.0f32; 16];
        r[hot] = 1.0;
        r[9] = 0.5;
        r
    };
    let mut s = greedy();
    let mut t = greedy_target(&mut s, vec![(5, row(3)), (7, row(3))], true);
    assert_eq!(t.dist(0), Some(Dist::Greedy(5)));
    assert_eq!(t.dist(1), Some(Dist::Greedy(7)));
    // Device argmax 9 is a stop token below min_tokens (row 0): the row is masked and scanned.
    let mut s = greedy();
    let mut t = greedy_target(&mut s, vec![(9, row(3)), (9, row(3))], true);
    assert_eq!(t.dist(0), Some(Dist::Greedy(3)));
    // Past min_tokens (row 1) a stop token is the pick.
    assert_eq!(t.dist(1), Some(Dist::Greedy(9)));
    // Without device picks the rows are scanned as before.
    let mut s = greedy();
    let mut t = greedy_target(&mut s, vec![(5, row(3)), (7, row(3))], false);
    assert_eq!(t.dist(0), Some(Dist::Greedy(3)));
    assert_eq!(t.dist(1), Some(Dist::Greedy(3)));
}

/// A verify row of NaNs is no distribution (#1496): from the device argmax alone, and scanned.
#[test]
fn a_row_of_nans_has_no_distribution() {
    for device_picks in [false, true] {
        for row in [vec![], vec![f32::NAN; 16]] {
            let mut s = greedy();
            let rows = vec![(3, vec![]), (NO_TOKEN, row)];
            let mut t = greedy_target(&mut s, rows, device_picks);
            assert_eq!(t.dist(0), Some(Dist::Greedy(3)));
            assert_eq!(t.dist(1), None);
        }
    }
    assert!(keeps_draft(3, 0.5, 0.5) && !keeps_draft(3, 0.4, 0.5));
    assert!(!keeps_draft(3, f32::NAN, 0.0) && !keeps_draft(NO_TOKEN, 1.0, 0.0));
}

#[test]
fn device_picks_equal_the_masked_host_argmax() {
    // Rows with ties at the top: the first of the largest (the device argmax of a model with
    // `argmax_first_of_ties`) is the masked row's greedy pick whenever it is not masked.
    let mut rng = crate::engine::sampling::Rng::new(11);
    for _ in 0..2000 {
        let row: Vec<f32> = (0..64).map(|_| (rng.next_u64() % 6) as f32).collect();
        let device = crate::engine::sampling::argmax(&row) as u32;
        let stop = (rng.next_u64() % 64) as u32;
        let stops = [stop];
        let mut s = greedy();
        let mut host = SeqTarget {
            stop_tokens: &stops,
            ..greedy_target(&mut s, vec![(device, row.clone())], false)
        };
        let want = host.dist(0);
        let mut s = greedy();
        let mut fast = SeqTarget {
            stop_tokens: &stops,
            ..greedy_target(&mut s, vec![(device, row)], true)
        };
        assert_eq!(fast.dist(0), want);
    }
}

/// Verify rows of which only what min-p can keep came back give the distributions of the whole
/// rows, also below `min_tokens` (#1537).
#[test]
fn kept_rows_give_the_whole_rows_distributions() {
    use crate::model::core::kept_rows::keep_on_cpu;
    let mut rng = crate::engine::sampling::Rng::new(1537);
    let mut s = Sampler::new(&crate::engine::SamplingParams {
        temperature: 0.7,
        min_p: 0.02,
        ..Default::default()
    });
    let keep = s.keep().unwrap();
    let mut fell_back = 0;
    for _ in 0..500 {
        let row: Vec<f32> = (0..64)
            .map(|_| (rng.next_u64() % 90) as f32 * 0.1)
            .collect();
        let rows = vec![(argmax(&row), row.clone()), (argmax(&row), row.clone())];
        let mut whole = greedy_target(&mut s, rows, false);
        let want = [whole.dist(0), whole.dist(1)];
        // Row 0 is below `min_tokens`, where token 9 may not come.
        for (i, want) in want.iter().enumerate() {
            let Some((ids, kept)) = keep_on_cpu(&row, keep, i == 0, &[9]) else {
                fell_back += 1;
                assert!(i == 0 && argmax(&row) == 9);
                continue;
            };
            let mut t = greedy_target(&mut s, Vec::new(), false);
            t.rows = vec![(argmax(&row), kept, ids); 2];
            assert_eq!(t.dist(i), *want);
        }
    }
    assert!((1..50).contains(&fell_back), "{fell_back}");
}

fn argmax(row: &[f32]) -> u32 {
    crate::engine::sampling::argmax(row) as u32
}

#[test]
fn device_take_in_reads_the_tail_and_its_pending_row() {
    // The pieces end TAKE_IN_TAIL rows before the end; the last piece's last row is pending.
    let ran = 4096;
    let mut skip = 0;
    while ran - skip > TAKE_IN_TAIL {
        skip += TAKE_IN_PIECE.min(ran - skip - TAKE_IN_TAIL);
    }
    assert_eq!(take_in_host_from(ran), skip - 1);
    assert_eq!(take_in_host_from(TAKE_IN_TAIL + 2), 1);
    assert_eq!(take_in_host_from(3), 0);
}

#[test]
fn device_take_in_room_covers_the_bonus_token_and_drafts() {
    use crate::model::core::KV_BLOCK;
    let k = 3;
    // A block-aligned prompt read in one chunk: the bonus token and the drafts sit in a block
    // past the prompt's, taken before the step.
    let prompt = 4 * KV_BLOCK;
    let room = device_take_in_room(prompt, 0, prompt, k, false).unwrap();
    assert_eq!(room, prompt + k);
    assert_eq!(room.div_ceil(KV_BLOCK), 5);
    // The last chunk of a longer one, and of one ending a token before its last block's end.
    assert_eq!(
        device_take_in_room(prompt, KV_BLOCK, prompt - KV_BLOCK, k, false),
        Some(prompt + k)
    );
    assert_eq!(
        device_take_in_room(prompt - 1, KV_BLOCK, prompt - 1 - KV_BLOCK, k, false),
        Some(prompt - 1 + k)
    );
    // A chunk with more than a block after it: its own tokens, which the plan already holds.
    assert_eq!(
        device_take_in_room(prompt, 0, 2 * KV_BLOCK, k, false),
        Some(2 * KV_BLOCK)
    );
    // At most a block after it: left for the next step; a short chunk: on the host.
    assert_eq!(device_take_in_room(prompt, 0, 3 * KV_BLOCK, k, false), None);
    assert_eq!(
        device_take_in_room(
            prompt,
            prompt - TAKE_IN_TAIL - 1,
            TAKE_IN_TAIL + 1,
            k,
            false
        ),
        None
    );
    assert!(
        device_take_in_room(
            prompt,
            prompt - TAKE_IN_TAIL - 2,
            TAKE_IN_TAIL + 2,
            k,
            false
        )
        .is_some()
    );
}

#[test]
fn device_take_in_room_now_keeps_the_chunk_before_a_short_rest() {
    use crate::model::core::KV_BLOCK;
    let (prompt, k) = (4 * KV_BLOCK + 61, 3);
    // The chunk that leaves 61 tokens: on the device and taken in at once, its own tokens.
    let len = 4 * KV_BLOCK;
    assert_eq!(device_take_in_room(prompt, 0, len, k, false), None);
    assert_eq!(device_take_in_room(prompt, 0, len, k, true), Some(len));
    // A short chunk stays on the host, and a chunk that ends the prompt is unchanged.
    let tail = TAKE_IN_TAIL + 1;
    assert_eq!(
        device_take_in_room(prompt, prompt - tail, tail, k, true),
        None
    );
    assert_eq!(
        device_take_in_room(prompt, len, prompt - len, k, true),
        device_take_in_room(prompt, len, prompt - len, k, false)
    );
}

#[test]
fn rows_from_reads_whole_or_last_rows_alike() {
    let (w, ran) = (3, 12);
    let whole: Vec<f32> = (0..ran * w).map(|x| x as f32).collect();
    // The last TAKE_IN_TAIL + 1 rows alone, as a take-in after the first token keeps them.
    let tail = &whole[take_in_host_from(ran) * w..];
    for j in take_in_host_from(ran)..ran {
        assert_eq!(rows_from(&whole, ran, w, j), rows_from(tail, ran, w, j));
        assert_eq!(rows_from(tail, ran, w, j)[0], (j * w) as f32);
    }
}

#[test]
fn take_in_now_by_default_except_on_discrete_v100s() {
    // An integrated GPU (GB10) and a PCIe one (RTX 4090) take in now; an AC922's V100s defer.
    assert!(take_in_now_default(true, false));
    assert!(take_in_now_default(false, false));
    assert!(!take_in_now_default(false, true));
    assert!(take_in_now_default(true, true));
}

#[test]
fn a_pass_reads_its_new_drafts_and_the_padding_of_rows_done() {
    let fed: Vec<u32> = (1..=10).collect();
    let row = |drafts, new, done| PassRow {
        k: 0,
        drafts,
        new,
        done,
    };
    let d = [(50, 0.9), (51, 0.8)];
    // Going on: its new draft, after the last 8 tokens fed and its drafts before it.
    let (all, n) = pass_tokens(&fed, &row(&d[..1], true, false), 3, true);
    assert_eq!((all, n), (vec![3, 4, 5, 6, 7, 8, 9, 10, 50], 1));
    // At its cap: the new draft only (a verify step of 3 rows: bonus and two drafts).
    let (all, n) = pass_tokens(&fed, &row(&d, true, true), 3, true);
    assert_eq!((all, n), (vec![3, 4, 5, 6, 7, 8, 9, 10, 50, 51], 1));
    // Under the floor after one draft: the bonus token again, as the verify step pads.
    let (all, n) = pass_tokens(&fed, &row(&d[..1], false, true), 3, true);
    assert_eq!((all, n), (vec![3, 4, 5, 6, 7, 8, 9, 10, 50, 10], 1));
    // Under the floor at once: two pads.
    let (all, n) = pass_tokens(&fed, &row(&[], false, true), 3, true);
    assert_eq!((all, n), (vec![3, 4, 5, 6, 7, 8, 9, 10, 10, 10], 2));
    // No row drafted (a decode step follows) or the padding unknown: nothing.
    assert_eq!(pass_tokens(&fed, &row(&[], false, true), 3, false).1, 0);
    assert_eq!(pass_tokens(&fed, &row(&[], false, true), 0, true).1, 0);
    // At its cap of one with three rows a sequence: the new draft and one pad.
    let (all, n) = pass_tokens(&fed, &row(&d[..1], true, true), 3, true);
    assert_eq!((all, n), (vec![3, 4, 5, 6, 7, 8, 9, 10, 50, 10], 2));
    assert_eq!(pass_tokens(&[], &row(&[], false, true), 3, true).1, 0);
}

#[test]
fn draws_are_refused_by_name() {
    assert_eq!(undrawn(false, false, 0), None);
    for (args, name) in [
        ((true, false, 0), "--node-rank"),
        ((false, true, 0), "--glm-parallel-mtp"),
        ((false, false, 256), "--spec-draft-vocab-conv"),
    ] {
        let why = undrawn(args.0, args.1, args.2).unwrap();
        assert!(why.contains(name) && why.contains("--spec-draft-temperature"));
    }
}

/// `--spec-draft-temperature` with an MTP head through the whole engine (#1504), on a tiny
/// model with random weights.
mod drawn {
    use std::collections::BTreeMap;

    use futures::StreamExt;

    use crate::engine::lm::{DeviceChoice, KvAdmission, LmConfig, LmEngine};
    use crate::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent, Usage};
    use crate::model::qwen35::tiny::{self, TinyConfig};
    use crate::spec::{SpecConfig, SpecKind};

    fn load(dir: &std::path::Path, spec: SpecConfig) -> LmEngine {
        load_with(dir, spec, |_| {})
    }

    fn load_with(
        dir: &std::path::Path,
        spec: SpecConfig,
        set: impl FnOnce(&mut LmConfig),
    ) -> LmEngine {
        let path = dir.join("tiny.gguf");
        let cfg = TinyConfig {
            seed: 7,
            mtp: true,
            ..Default::default()
        };
        tiny::write(&path, &cfg).unwrap();
        let mut cfg = LmConfig {
            model_name: Some("tiny".into()),
            ctx_size: 256,
            threads: 1,
            max_seqs: 4,
            use_ref: true,
            spec,
            ..LmConfig::new(path, DeviceChoice::Cpu)
        };
        set(&mut cfg);
        LmEngine::load(cfg).unwrap()
    }

    /// `--glm-parallel-mtp` is ignored with a `--spec-draft` file, so it does not refuse drawn
    /// drafts there; without one it does.
    #[test]
    fn an_ignored_glm_parallel_mtp_does_not_refuse_draws() {
        let dir = tempfile::tempdir().unwrap();
        let load = |draft: Option<std::path::PathBuf>| {
            let path = dir.path().join("tiny.gguf");
            let cfg = TinyConfig {
                seed: 7,
                mtp: true,
                ..Default::default()
            };
            tiny::write(&path, &cfg).unwrap();
            LmEngine::load(LmConfig {
                ctx_size: 256,
                threads: 1,
                use_ref: true,
                glm_parallel_mtp: true,
                spec: SpecConfig {
                    draft,
                    ..mtp(1.0, 0.0)
                },
                ..LmConfig::new(path, DeviceChoice::Cpu)
            })
            .err()
            .map(|e| e.to_string())
        };
        let why = load(None).expect("refused");
        assert!(why.contains("--glm-parallel-mtp"), "{why}");
        assert_eq!(load(Some(dir.path().join("tiny.gguf"))), None);
    }

    fn mtp(draft_temperature: f32, p_min: f32) -> SpecConfig {
        SpecConfig {
            kind: SpecKind::Mtp,
            k: 3,
            fixed: true,
            p_min,
            draft_temperature,
            ..Default::default()
        }
    }

    async fn run(e: &LmEngine, sampling: SamplingParams, max_tokens: u32) -> (String, Usage) {
        let mut s = e
            .generate(GenerateRequest {
                model: "tiny".into(),
                prompt: Prompt::Text("the lazy dog".into()),
                sampling,
                max_tokens,
                stop: vec![],
                ignore_eos: true,
                min_tokens: 0,
                thinking: None,
                response_format: None,
                template_kwargs: Default::default(),
                cancel: Default::default(),
                scheduling: Default::default(),
            })
            .unwrap();
        let mut text = String::new();
        loop {
            match s.next().await.expect("a finish") {
                TokenEvent::Text(t) => text += &t,
                TokenEvent::Finished { usage, .. } => return (text, usage),
                TokenEvent::Error(e) => panic!("{e}"),
                _ => {}
            }
        }
    }

    fn at(temperature: f32, seed: u64) -> SamplingParams {
        SamplingParams {
            temperature,
            seed: Some(seed),
            ..Default::default()
        }
    }

    /// Greedy requests draft and answer as without the switch; a seed gives its text again.
    #[tokio::test(flavor = "multi_thread")]
    async fn greedy_requests_keep_their_drafts() {
        let dir = tempfile::tempdir().unwrap();
        let mut seen = Vec::new();
        for t in [0.0, 1.0] {
            let e = load(dir.path(), mtp(t, 0.0));
            let (text, usage) = run(&e, at(0.0, 1), 48).await;
            let c = usage.spec.unwrap();
            seen.push((text, c.drafted, c.accepted));
            let (a, _) = run(&e, at(1.0, 3), 48).await;
            let (b, _) = run(&e, at(1.0, 3), 48).await;
            assert_eq!(a, b, "draft temperature {t}");
        }
        assert_eq!(seen[0], seen[1]);
        assert!(seen[0].1 > 0, "nothing drafted");
    }

    /// A preempted sequence goes on with drawn drafts under its new id
    /// (`MtpDrafter::assert_sampler` looks at every step).
    #[tokio::test(flavor = "multi_thread")]
    async fn preempted_requests_keep_drawing_drafts() {
        let dir = tempfile::tempdir().unwrap();
        // Four requests of about four blocks each on eight blocks.
        let e = load_with(dir.path(), mtp(1.0, 0.0), |cfg| {
            cfg.kv_cache_tokens = Some(512);
            cfg.kv_admission = KvAdmission::OnDemand;
        });
        let replies = futures::future::join_all((0..4).map(|n| run(&e, at(1.0, n), 200))).await;
        for (_, usage) in &replies {
            assert_eq!(usage.completion_tokens, 200);
        }
        assert!(e.stats().preemptions > 0, "nothing was preempted");
    }

    /// The same first tokens as often with drawn drafts, with and without a confidence floor
    /// that ends chains, as without drafting.
    #[tokio::test(flavor = "multi_thread")]
    async fn drawn_drafts_keep_the_text_distribution() {
        const N: u64 = 3000;
        let dir = tempfile::tempdir().unwrap();
        let mut counts: Vec<BTreeMap<String, f64>> = Vec::new();
        for (i, spec) in [SpecConfig::default(), mtp(1.0, 0.0), mtp(1.0, 0.02)]
            .into_iter()
            .enumerate()
        {
            let e = load(dir.path(), spec);
            let (mut seen, mut accepted) = (BTreeMap::new(), 0);
            for n in 0..N {
                let params = SamplingParams {
                    top_k: 2,
                    ..at(1.0, n + 10_000 * i as u64)
                };
                let (text, usage) = run(&e, params, 4).await;
                *seen.entry(text).or_insert(0.0) += 1.0;
                accepted += usage.spec.map_or(0, |c| c.accepted);
            }
            assert_eq!(accepted > 0, i > 0);
            counts.push(seen);
        }
        for drawn in &counts[1..] {
            let texts: std::collections::BTreeSet<&String> =
                counts[0].keys().chain(drawn.keys()).collect();
            for t in texts {
                let (a, b) = (
                    counts[0].get(t).copied().unwrap_or(0.0),
                    drawn.get(t).copied().unwrap_or(0.0),
                );
                // Two samples of one distribution: the difference's variance is about a + b.
                let sd = (a + b).sqrt().max(1.0);
                assert!((a - b).abs() < 5.0 * sd, "{t:?}: {a} plain, {b} drawn");
            }
        }
    }
}
