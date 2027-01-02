//! Repeated text behind a block through the engine, on a tiny random Muse that a negative
//! frequency penalty makes repeat itself, with a drafter that knows the plain run's text.

use std::sync::{Arc, Mutex};

use futures::StreamExt;

use super::super::*;
use super::{added_right, most_rows, unsupported, whole};
use crate::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent};
use crate::spec::tree::grow;
use crate::spec::{DraftRequest, ModelDrafter, SpecConfig};

const BLOCK: usize = 7;
const TOKENS: u32 = 160;

/// Every sequence's tokens of a plain run.
type Seen = Arc<Mutex<Vec<Vec<u32>>>>;

#[derive(Clone, Copy, PartialEq)]
enum Drafts {
    /// None: it notes the text.
    None,
    /// The text.
    Line,
    /// A wrong line, and a tree whose likeliest path is the text.
    Tree,
    /// Blocks that never came before.
    Noise,
}

struct Oracle {
    seen: Seen,
    drafts: Drafts,
}

impl ModelDrafter for Oracle {
    fn hidden_layers(&self) -> Vec<usize> {
        vec![0]
    }

    fn block_drafts(&self) -> Option<usize> {
        Some(BLOCK)
    }

    fn step(&mut self, batch: &mut [DraftRequest<'_>]) -> Result<(), String> {
        let mut seen = self.seen.lock().unwrap();
        for r in batch {
            // As the real drafter: never more than its block.
            let max = r.max.min(BLOCK);
            if self.drafts == Drafts::None {
                match seen.iter_mut().find(|t| r.tokens.starts_with(t)) {
                    Some(t) => *t = r.tokens.to_vec(),
                    None => seen.push(r.tokens.to_vec()),
                }
                continue;
            }
            if self.drafts == Drafts::Noise {
                let n = r.tokens.len() as u32;
                r.out.tokens = (0..max as u32)
                    .map(|i| 10 + (n * 31 + i * 37) % 200)
                    .collect();
                r.out.confidence = vec![0.9; max];
                continue;
            }
            let tree = self.drafts == Drafts::Tree;
            let Some(text) = seen.iter().find(|t| t.starts_with(r.tokens)) else {
                continue;
            };
            let next = |i: usize| text.get(r.tokens.len() + i).copied().unwrap_or(1);
            let wrong = |i: usize| {
                if next(i) > 5 {
                    next(i) - 1
                } else {
                    next(i) + 1
                }
            };
            let line = |i| if tree { wrong(i) } else { next(i) };
            r.out.tokens = (0..max).map(line).collect();
            r.out.confidence = vec![0.9; max];
            if tree {
                r.out.confidence = vec![0.3; max];
                let last = r.tokens[r.tokens.len() - 1];
                r.out.tree = Some(grow(last, 15, max, |i, _| {
                    vec![(next(i), 0.9), (wrong(i), 0.05)]
                }));
            }
        }
        Ok(())
    }
}

fn engine(path: &std::path::Path, seen: &Seen, drafts: Drafts, spec: SpecConfig) -> LmEngine {
    let seen = seen.clone();
    let spec = SpecConfig {
        kind: crate::spec::SpecKind::Dflash,
        draft_hold_take_ins: Some(false),
        model_drafter: Some(Arc::new(move |_: &crate::spec::TargetInfo| {
            Ok(Box::new(Oracle {
                seen: seen.clone(),
                drafts,
            }) as Box<dyn ModelDrafter>)
        })),
        ..spec
    };
    LmEngine::load(LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 512,
        threads: 1,
        max_seqs: 3,
        max_batch_tokens: 40,
        spec,
        use_ref: true,
        ..LmConfig::new(path, DeviceChoice::Cpu)
    })
    .unwrap()
}

const PROMPTS: [&str; 3] = [
    "The quick brown fox jumps over the lazy dog. The quick brown fox",
    "block diffusion",
    "abc",
];

/// The replies, one request after the other or all at once.
async fn run(e: &LmEngine, together: bool) -> Vec<String> {
    let start = |p: &str| {
        e.generate(GenerateRequest {
            model: "tiny".into(),
            prompt: Prompt::Text(p.into()),
            sampling: SamplingParams {
                temperature: 0.0,
                frequency_penalty: -4.0,
                ..Default::default()
            },
            max_tokens: TOKENS,
            stop: vec![],
            ignore_eos: true,
            min_tokens: 0,
            thinking: None,
            response_format: None,
            template_kwargs: Default::default(),
            cancel: tokio_util::sync::CancellationToken::new(),
            scheduling: Default::default(),
        })
        .unwrap()
    };
    let mut streams = Vec::new();
    let mut out = Vec::new();
    for p in PROMPTS {
        streams.push(start(p));
        if !together || streams.len() == PROMPTS.len() {
            for mut s in streams.drain(..) {
                let mut text = String::new();
                loop {
                    match s.next().await.expect("a stream ends with Finished") {
                        TokenEvent::Text(t) => text += &t,
                        TokenEvent::Finished { usage, .. } => {
                            assert_eq!(usage.completion_tokens, TOKENS);
                            break;
                        }
                        TokenEvent::Error(e) => panic!("engine error: {e}"),
                        _ => {}
                    }
                }
                out.push(text);
            }
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn repeated_text_gives_the_plain_text_in_fewer_steps() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("muse.gguf");
    crate::model::muse::tiny::write(&path, 3).unwrap();
    let seen = Seen::default();
    let plain = run(
        &engine(&path, &seen, Drafts::None, SpecConfig::default()),
        false,
    )
    .await;
    let spec = |fixed, draft_tree, draft_repeat| SpecConfig {
        fixed,
        draft_tree,
        draft_repeat,
        ..Default::default()
    };
    // More drafts asked than a block has, and a row limit that fixed drafting ignores.
    let wide = SpecConfig {
        k: BLOCK + 1,
        max_rows: BLOCK + 1,
        ..spec(true, 0, 40)
    };
    let e = engine(&path, &seen, Drafts::Line, wide);
    assert_eq!(run(&e, false).await, plain);
    assert!(e.stats().spec_repeat.rounds > 0);
    let off = engine(&path, &seen, Drafts::Line, spec(true, 0, 0));
    assert_eq!(run(&off, false).await, plain);
    for (fixed, tree) in [(true, 0), (false, 0), (false, 16)] {
        let drafts = if tree > 0 { Drafts::Tree } else { Drafts::Line };
        let e = engine(&path, &seen, drafts, spec(fixed, tree, 40));
        // Twice: the second time from the cached prefixes.
        for _ in 0..2 {
            assert_eq!(run(&e, false).await, plain, "fixed {fixed}, tree {tree}");
        }
        let s = e.stats();
        println!(
            "fixed {fixed}, tree {tree}: {:?} {:?}",
            s.spec, s.spec_repeat
        );
        let r = s.spec_repeat;
        // The other two take a match where the measured step times promise more tokens for it: on a
        // busy CPU maybe never.
        if fixed {
            assert!(r.rounds > 0 && r.accepted > r.rounds, "{r:?}");
        }
        assert!(r.accepted <= r.drafted);
        assert_eq!(run(&e, true).await, plain, "together");
    }
}

/// Without a match every round is the one without the option: as many steps and drafts.
#[tokio::test(flavor = "multi_thread")]
async fn no_match_leaves_every_round_as_it_was() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("muse.gguf");
    crate::model::muse::tiny::write(&path, 3).unwrap();
    let seen = Seen::default();
    let plain = run(
        &engine(&path, &seen, Drafts::None, SpecConfig::default()),
        false,
    )
    .await;
    let mut counts = Vec::new();
    for draft_repeat in [0, 40] {
        let spec = SpecConfig {
            fixed: true,
            draft_repeat,
            ..Default::default()
        };
        let e = engine(&path, &seen, Drafts::Noise, spec);
        for _ in 0..2 {
            assert_eq!(run(&e, false).await, plain);
        }
        let s = e.stats();
        assert_eq!(s.spec_repeat.rounds, 0);
        counts.push(s.spec);
    }
    assert!(counts[0].drafted > 0);
    assert_eq!(counts[0], counts[1]);
}

#[test]
fn a_setup_where_it_cannot_run_is_refused_with_its_reason() {
    let why = |arch: &str, one_gpu, rows| {
        unsupported(arch, &Drafting::Rank0(Some(15)), one_gpu, rows, 15)
    };
    let muse = crate::model::muse::ARCH;
    assert_eq!(why(muse, true, 17), None);
    assert!(why("qwen35", true, 32).unwrap().contains("Muse"));
    assert!(why(muse, false, 32).unwrap().contains("--tp"));
    assert!(why(muse, true, 16).unwrap().contains("at least 17"));
    let off = unsupported(muse, &Drafting::Off, true, 32, 15);
    assert!(off.unwrap().contains("DFlash 2"));
}

#[test]
fn a_block_is_whole_at_the_drafters_length_and_fixed_drafting_has_no_row_limit() {
    let block = Drafting::Rank0(Some(15));
    assert_eq!([8, 15, 16].map(|k| whole(k, &block)), [8, 15, 15]);
    let most = |fixed, max_rows| {
        most_rows(&SpecConfig {
            fixed,
            max_rows,
            draft_repeat: 64,
            ..Default::default()
        })
    };
    assert_eq!([most(false, 0), most(false, 16)], [64, 16]);
    assert_eq!([most(true, 0), most(true, 16)], [64, 64]);
}

/// A tree of two own nodes (rows 1 and 2, a line) and two added behind row 2 (rows 3 and 4).
#[test]
fn an_added_draft_that_ends_the_reply_counts_as_accepted() {
    let right = |path: &[usize], accepted| added_right(path, accepted, 2, 2);
    // Missed in the block, at its end, after one, and all right.
    assert_eq!(right(&[0, 1], 1), 0);
    assert_eq!(right(&[0, 1, 2], 2), 0);
    assert_eq!(right(&[0, 1, 2, 3], 3), 1);
    assert_eq!(right(&[0, 1, 2, 3, 4], 4), 2);
    // The reply ends at the block's last draft, at the first added one, at the second.
    assert_eq!(right(&[0, 1], 2), 0);
    assert_eq!(right(&[0, 1, 2], 3), 1);
    assert_eq!(right(&[0, 1, 2, 3], 4), 2);
}
