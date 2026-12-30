//! Draft trees through the engine on tiny random models, with a drafter that knows the plain
//! run's text and hides it behind wrong first choices: every round walks a path with gaps.

use crate::model::core::Attention;
use std::sync::{Arc, Mutex};

use futures::StreamExt;

use super::super::*;
use super::unsupported;
use crate::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent};
use crate::spec::tree::grow;
use crate::spec::{DraftRequest, ModelDrafter, SpecConfig};

/// The plain run's sequences: their tokens, and the last layer's row of every position seen.
type Seen = Arc<Mutex<Vec<(Vec<u32>, Vec<Option<Vec<f32>>>)>>>;

/// Without `told`, notes what the target does and drafts nothing. With it, drafts trees whose
/// second choices are that text, and checks the rows it gets against it.
struct Oracle {
    seen: Seen,
    told: bool,
    n_layer: usize,
    worst: Arc<Mutex<(usize, f32)>>,
}

const BLOCK: usize = 7;

impl ModelDrafter for Oracle {
    fn hidden_layers(&self) -> Vec<usize> {
        vec![self.n_layer - 1]
    }

    fn block_drafts(&self) -> Option<usize> {
        Some(BLOCK)
    }

    fn step(&mut self, batch: &mut [DraftRequest<'_>]) -> Result<(), String> {
        let mut seen = self.seen.lock().unwrap();
        for r in batch {
            let w = r.hidden[0].len() / r.ran.max(1);
            let rows = r.hidden[0].chunks(w.max(1));
            if !self.told {
                let at = seen.iter().position(|(t, _)| r.tokens.starts_with(t));
                let at = at.unwrap_or_else(|| {
                    seen.push(Default::default());
                    seen.len() - 1
                });
                let (tokens, kept) = &mut seen[at];
                *tokens = r.tokens.to_vec();
                kept.resize(kept.len().max(r.start + r.ran), None);
                for (j, row) in rows.enumerate() {
                    kept[r.start + j] = Some(row.to_vec());
                }
                continue;
            }
            let Some((text, kept)) = seen.iter().find(|(t, _)| t.starts_with(r.tokens)) else {
                continue; // past the plain run's last token taken in
            };
            let mut worst = self.worst.lock().unwrap();
            for (j, row) in rows.enumerate() {
                if let Some(Some(want)) = kept.get(r.start + j) {
                    let size = want.iter().map(|x| x.abs()).fold(0.0, f32::max);
                    let off = (row.iter().zip(want)).map(|(a, b)| (a - b).abs());
                    worst.0 += 1;
                    worst.1 = worst.1.max(off.fold(0.0, f32::max) / size);
                }
            }
            let next = &text[r.tokens.len()..];
            let wrong = |i: usize| {
                next.get(i)
                    .map_or(1, |&t| if t > 5 { t - 1 } else { t + 1 })
            };
            r.out.tokens = (0..r.max).map(wrong).collect();
            r.out.confidence = vec![0.5; r.max];
            let last = r.tokens[r.tokens.len() - 1];
            r.out.tree = Some(grow(last, 31, r.max, |i, _| {
                let right = next.get(i).map(|&t| (t, 0.45));
                [(wrong(i), 0.5)].into_iter().chain(right).collect()
            }));
        }
        Ok(())
    }
}

fn engine(
    path: &std::path::Path,
    seen: &Seen,
    worst: &Arc<Mutex<(usize, f32)>>,
    tree: usize,
    vector: Option<(i64, usize)>,
    attention: Attention,
) -> LmEngine {
    let (seen, worst) = (seen.clone(), worst.clone());
    let spec = SpecConfig {
        kind: crate::spec::SpecKind::Dflash,
        draft_tree: tree,
        draft_hold_take_ins: Some(false),
        model_drafter: Some(Arc::new(move |info: &crate::spec::TargetInfo| {
            Ok(Box::new(Oracle {
                seen: seen.clone(),
                told: tree > 0,
                n_layer: info.n_layer,
                worst: worst.clone(),
            }) as Box<dyn ModelDrafter>)
        })),
        ..Default::default()
    };
    let control_vector = vector.map(|(width, layers)| {
        let dir = path.parent().unwrap();
        crate::model::core::cvec::Options {
            path: crate::model::nemochonk::tiny::control_vector_for(dir, 1, width, layers),
            scale: 0.2,
            layers: None,
            mode: None,
            default_on: true,
            override_weights: false,
        }
    });
    // Loading a Gemma 4 turns these on for the whole process where they are not given, and other
    // tests check that they start off.
    let switches = crate::engine::switches::Switches {
        meta_argmax: Some(false),
        meta_norm_add: Some(false),
        meta_group_mv: Some(false),
        ..Default::default()
    };
    LmEngine::load(LmConfig {
        model_name: Some("tiny".into()),
        switches,
        ctx_size: 512,
        threads: 1,
        max_seqs: 3,
        max_batch_tokens: 40,
        spec,
        control_vector,
        attention,
        use_ref: true,
        ..LmConfig::new(path, DeviceChoice::Cpu)
    })
    .unwrap()
}

async fn run(e: &LmEngine, sampling: &SamplingParams, min_tokens: u32) -> Vec<(String, u32)> {
    let prompts = [
        "The quick brown fox jumps over the lazy dog. ".repeat(4),
        "block diffusion".into(),
        "0123456789".repeat(6),
        "abc".into(),
    ];
    let streams: Vec<_> = (prompts.iter())
        .map(|p| {
            let r = GenerateRequest {
                model: "tiny".into(),
                prompt: Prompt::Text(p.clone()),
                sampling: sampling.clone(),
                max_tokens: 48,
                stop: vec![],
                ignore_eos: true,
                min_tokens,
                thinking: None,
                response_format: None,
                template_kwargs: Default::default(),
                cancel: tokio_util::sync::CancellationToken::new(),
                scheduling: Default::default(),
            };
            e.generate(r).unwrap()
        })
        .collect();
    let mut out = Vec::new();
    for mut s in streams {
        let mut text = String::new();
        loop {
            match s.next().await.expect("a stream ends with Finished") {
                TokenEvent::Text(t) => text += &t,
                TokenEvent::Finished { usage, .. } => {
                    out.push((text, usage.completion_tokens));
                    break;
                }
                TokenEvent::Error(e) => panic!("engine error: {e}"),
                _ => {}
            }
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn trees_give_the_plain_text_and_the_drafter_its_rows() {
    use crate::model::muse::tiny;
    check_model(
        |p| tiny::write(p, 3).unwrap(),
        (tiny::E, tiny::N_LAYER),
        Attention::Auto,
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn gemma_trees_give_the_plain_text_and_the_drafter_its_rows() {
    use crate::model::gemma4::tiny;
    // The paged path, where a tree's rows are its branches' to the bit (gemma4::tree_tests): the
    // gathered one's rounding is enough to turn a near tie of this model's.
    let size = (tiny::E, tiny::PATTERN.len());
    check_model(|p| tiny::write_dense(p, 3).unwrap(), size, Attention::Paged).await;
}

/// [`check`] of the model `write` makes, of `(width, layers)`.
async fn check_model(write: impl Fn(&std::path::Path), size: (i64, usize), attention: Attention) {
    let plain = check(&write, None, attention).await;
    // With a control vector too, which changes the text.
    assert_ne!(check(&write, Some(size), attention).await, plain);
}

/// The plain run's replies, after checking that trees give the same.
async fn check(
    write: &impl Fn(&std::path::Path),
    vector: Option<(i64, usize)>,
    attention: Attention,
) -> Vec<(String, u32)> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    write(&path);
    let (seen, worst) = (Seen::default(), Arc::default());
    let greedy = SamplingParams {
        temperature: 0.0,
        ..Default::default()
    };
    let lines = engine(&path, &seen, &worst, 0, vector, attention);
    let plain = run(&lines, &greedy, 0).await;
    let at_least = run(&lines, &greedy, 48).await;
    drop(lines);
    assert!(plain.iter().all(|r| r.1 == 48), "{plain:?}");
    let e = engine(&path, &seen, &worst, 16, vector, attention);
    // Twice: the second time the prompts, and the replies written by trees, are resumed.
    for round in 0..2 {
        assert_eq!(run(&e, &greedy, 0).await, plain, "round {round}");
        let t = e.stats().spec_tree;
        println!("round {round}: {t:?}");
        assert!(t.rounds > 0 && t.kept > 2 * t.rounds, "{t:?}");
    }
    assert!(e.stats().prefix_cache_hit_tokens > 0, "no prefix reuse");
    // The rows a drafter gets after a tree are the plain run's of the same positions.
    let (rows, off) = *worst.lock().unwrap();
    let limit = match attention {
        Attention::Paged => 1e-6,
        _ => 1e-3,
    };
    assert!(rows > 300 && off < limit, "{rows} rows, {off:.1e} off");
    // Below `min_tokens`, which bans stop tokens, the line.
    // Twice: a reply ends before its last step is counted, so the count of the tree rounds above
    // is whole only after another run.
    assert_eq!(run(&e, &greedy, 48).await, at_least);
    let before = e.stats().spec_tree.rounds;
    assert_eq!(run(&e, &greedy, 48).await, at_least);
    assert_eq!(e.stats().spec_tree.rounds, before);
    plain
}

#[test]
fn a_setup_without_trees_is_refused_with_its_reason() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    crate::model::qwen35::tiny::write(&path, &Default::default()).unwrap();
    let mut cfg = LmConfig::new(&path, DeviceChoice::Cpu);
    let drafting = Drafting::Rank0(Some(15));
    let why = |arch: &str, one_gpu, volta| unsupported(arch, &cfg, &drafting, one_gpu, volta, true);
    let (muse, gemma) = (crate::model::muse::ARCH, crate::model::gemma4::ARCH);
    assert_eq!(why(muse, true, false), None);
    assert_eq!(why(gemma, true, false), None);
    assert!(why(gemma, false, false).unwrap().contains("--tp"));
    assert!(why("qwen35", true, false).unwrap().contains("Muse"));
    assert!(why(muse, false, false).unwrap().contains("--tp"));
    assert!(why(muse, true, true).unwrap().contains("8.0"));
    let off = unsupported(muse, &cfg, &Drafting::Off, true, false, true);
    assert!(off.unwrap().contains("DFlash 2"));
    // The heads of Gemma 4 E2B and E4B.
    let heads = unsupported(gemma, &cfg, &drafting, true, false, false);
    assert!(heads.unwrap().contains("head sizes"));
    cfg.gemma4_compact_global_kv = true;
    let compact = unsupported(gemma, &cfg, &drafting, true, false, true);
    assert!(compact.unwrap().contains("--gemma4-compact-global-kv"));
}
