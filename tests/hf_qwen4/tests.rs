//! `--tp 2` on a Qwen3.8-Flash-Next safetensors checkpoint through the engine on the CPU (#1467).

use super::*;
use futures::StreamExt;
use legion::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use legion::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent};
use legion::spec::{SpecConfig, SpecKind};
use legion::tp_net::shard;

/// The log probabilities of the greedy reply to each of two prompts sent together.
async fn scores(cfg: &LmConfig) -> Vec<Vec<f32>> {
    let cfg = cfg.clone();
    let engine = tokio::task::spawn_blocking(move || LmEngine::load(cfg))
        .await
        .unwrap()
        .unwrap();
    let streams = ["ababbaab", "bbaabab"].map(|p| {
        engine
            .generate(GenerateRequest {
                model: "tiny".into(),
                prompt: Prompt::Text(p.repeat(4)),
                sampling: SamplingParams {
                    temperature: 0.,
                    logprobs: Some(0),
                    ..Default::default()
                },
                max_tokens: 12,
                stop: vec![],
                ignore_eos: true,
                min_tokens: 0,
                thinking: None,
                template_kwargs: Default::default(),
                response_format: None,
                cancel: Default::default(),
                scheduling: Default::default(),
            })
            .unwrap()
    });
    let mut all = Vec::new();
    for mut s in streams {
        let mut row = Vec::new();
        loop {
            match s.next().await.unwrap() {
                TokenEvent::Logprobs(rows) => row.extend(rows.iter().map(|r| r.logprob as f32)),
                TokenEvent::Finished { .. } => break,
                TokenEvent::Error(e) => panic!("{e}"),
                _ => {}
            }
        }
        assert_eq!(row.len(), 12);
        all.push(row);
    }
    all
}

#[tokio::test(flavor = "multi_thread")]
async fn a_checkpoint_runs_on_a_local_pair() {
    let dir = tempfile::tempdir().unwrap();
    // Experts of 128 rows: half of one is still a whole NVFP4 block of columns.
    checkpoint_split::<128>(dir.path(), SHUFFLED, true, None);
    let mut cfg = LmConfig {
        model_name: Some("tiny".into()),
        max_seqs: 2,
        ctx_size: 128,
        threads: 1,
        use_ref: true,
        prefill_chunk: 16,
        max_batch_tokens: 32,
        ..LmConfig::new(dir.path(), DeviceChoice::Cpu)
    };
    let one = scores(&cfg).await;
    cfg.tp = 2;
    let two = scores(&cfg).await;
    assert_eq!(two, scores(&cfg).await, "the pair repeats itself");
    // The sums round in another order, so later tokens may differ; the first ones cannot by much.
    for (a, b) in one.iter().zip(&two) {
        assert!((a[0] - b[0]).abs() < 0.05, "{a:?} against {b:?}");
    }
}

/// The MTP head's tensors of each rank as the loader reads them.
#[test]
fn the_mtp_heads_expert_halves_keep_their_scales() {
    let dir = tempfile::tempdir().unwrap();
    checkpoint_split::<384>(dir.path(), SHUFFLED, true, None);
    let head = legion::hf::open_mtp(dir.path(), &Default::default()).unwrap();
    let cpu = Backend::cpu().unwrap().buffer_type();
    // A stack's shape and its values, dequantized.
    let values = |g: &GgufFile, kind: &str| {
        let w = Weights::load(g, |_| cpu).unwrap();
        let q = w.get(&format!("blk.4.{kind}.weight")).unwrap();
        let s = w.get(&format!("blk.4.{kind}.scale")).unwrap();
        let [k, m, e, _] = q.ne().map(|n| n as usize);
        let [kb, mb, _, _] = s.ne().map(|n| n as usize);
        let (bytes, scales) = (q.bytes(), f32s(&s.bytes()));
        let v: Vec<f32> = (0..k * m * e)
            .map(|i| {
                let (c, r, x) = (i % k, i / k % m, i / (k * m));
                let tile = (x * mb + r / (m / mb)) * kb + c / (k / kb);
                e4m3_to_f32(bytes[i]) * scales[tile]
            })
            .collect();
        (k, m, v)
    };
    for kind in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
        let (k, m, whole) = values(&head, kind);
        for r in 0..2 {
            let (hk, hm, half) = values(&shard::view(&head, r, 2).unwrap(), kind);
            let down = kind == "ffn_down_exps";
            assert_eq!((hk, hm), if down { (k / 2, m) } else { (k, m / 2) });
            let (c0, r0) = if down { (r * hk, 0) } else { (0, r * hm) };
            for (i, &got) in half.iter().enumerate() {
                let (c, row, x) = (i % hk, i / hk % hm, i / (hk * hm));
                let want = whole[(x * m + r0 + row) * k + c0 + c];
                assert_eq!(got.to_bits(), want.to_bits(), "{kind} rank {r} value {i}");
            }
        }
    }
}

/// The head drafts on the pair, its experts cut inside a scale tile.
#[tokio::test(flavor = "multi_thread")]
async fn a_pair_drafts_with_the_checkpoints_own_head() {
    let dir = tempfile::tempdir().unwrap();
    checkpoint_split::<384>(dir.path(), SHUFFLED, true, None);
    let cfg = LmConfig {
        model_name: Some("tiny".into()),
        max_seqs: 1,
        ctx_size: 128,
        threads: 1,
        use_ref: true,
        prefill_chunk: 16,
        max_batch_tokens: 32,
        tp: 2,
        spec: SpecConfig {
            kind: SpecKind::Mtp,
            k: 2,
            fixed: true,
            p_min: 0.0,
            ..Default::default()
        },
        ..LmConfig::new(dir.path(), DeviceChoice::Cpu)
    };
    let engine = tokio::task::spawn_blocking(move || LmEngine::load(cfg))
        .await
        .unwrap()
        .unwrap();
    let mut s = engine
        .generate(GenerateRequest {
            model: "tiny".into(),
            prompt: Prompt::Text("ababbaab".repeat(4)),
            sampling: SamplingParams {
                temperature: 0.,
                ..Default::default()
            },
            max_tokens: 24,
            stop: vec![],
            ignore_eos: true,
            min_tokens: 0,
            thinking: None,
            template_kwargs: Default::default(),
            response_format: None,
            cancel: Default::default(),
            scheduling: Default::default(),
        })
        .unwrap();
    loop {
        match s.next().await.unwrap() {
            TokenEvent::Finished { usage, .. } => {
                assert_eq!(usage.completion_tokens, 24);
                break;
            }
            TokenEvent::Error(e) => panic!("{e}"),
            _ => {}
        }
    }
    assert!(engine.stats().spec.drafted > 0);
}
