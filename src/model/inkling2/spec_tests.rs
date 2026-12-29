//! Speculative decoding of Inkling-2 (#1521) on the tiny model: what a DFlash drafter reads of
//! the loop, verify steps whose rejected drafts leave no trace, and the engine's text with a
//! drafter against its text without.

use std::path::Path;
use std::sync::{Arc, Mutex};

use futures::StreamExt;

use super::*;
use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use crate::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent};
use crate::ggml::Backend;
use crate::model::core::state::KvRing;
use crate::model::core::{Attention, Executor, KV_BLOCK, Logits, SeqInput, StepOutput};
use crate::spec::dflash::tiny::{HfDtype, TINY_V2, TinyDraft, write_hf};
use crate::spec::{DraftRequest, ModelDrafter, SpecConfig, SpecKind};

/// The most tokens of a verify step here: the last token and a block's seven drafts.
const VERIFY: usize = 8;
/// The most tokens of any step.
const STEP: usize = 16;

fn tiny_gguf(dir: &Path) -> GgufFile {
    let path = dir.join("tiny.gguf");
    tiny::write(&path, 7, tiny::Layout::Mainline).unwrap();
    GgufFile::open(&path).unwrap()
}

/// Two sequences on an executor, slot and ring `s` over their own blocks.
struct Two {
    exec: Executor,
    n_past: [usize; 2],
}

impl Two {
    fn new(g: &GgufFile, ring: bool, capture: Vec<usize>) -> Self {
        let mut b = Backend::cpu().unwrap();
        b.set_threads(1);
        let m = Model::load(g, |_| b.buffer_type()).unwrap();
        let n = m.hp.n_layer;
        let ring = ring.then(|| KvRing::for_window(tiny::WINDOW as usize, STEP, 2));
        let types = Default::default();
        let mut exec =
            Executor::new_staged_ring(m, vec![(b, 0..n)], 16, 2, 0, ring, types).unwrap();
        exec.set_attention(Attention::Paged);
        exec.enable_spec(VERIFY).unwrap();
        exec.capture_hidden(capture);
        Self {
            exec,
            n_past: [0; 2],
        }
    }

    /// One step of `(sequence, tokens)`, a group each, every row's logits. The positions move on
    /// with [`Self::keep`].
    fn step(&mut self, seqs: &[(usize, &[u32])], verify: bool) -> StepOutput {
        let blocks: [Vec<u32>; 2] = [(0..8).collect(), (8..16).collect()];
        let groups: Vec<Group> = seqs
            .iter()
            .map(|&(s, tokens)| Group {
                slot: s,
                verify,
                seqs: vec![SeqInput {
                    tokens,
                    n_past: self.n_past[s],
                    blocks: &blocks[s],
                    ring: s,
                    logits: Logits::All,
                    media: None,
                    tree: None,
                }],
            })
            .collect();
        self.exec.step(&groups).unwrap()
    }

    fn prefill(&mut self, s: usize, prompt: &[u32]) -> StepOutput {
        let mut out = StepOutput::default();
        for c in prompt.chunks(STEP) {
            out = self.step(&[(s, c)], false);
            self.n_past[s] += c.len();
        }
        out
    }

    /// Commits a verify step: the first `keep` tokens of each sequence stay.
    fn keep(&mut self, keeps: &[(usize, usize)]) {
        self.exec.commit(keeps).unwrap();
        self.exec.wait_commit();
        for &(s, keep) in keeps {
            self.n_past[s] += keep;
        }
    }

    /// The conv histories of sequence `s`, bytes.
    fn history(&mut self, s: usize) -> Vec<u8> {
        self.exec.conv_seq_state_snapshot(s)
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let x = bytes.chunks_exact(4);
    x.map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
        .collect()
}

/// The largest difference over the largest value.
fn off(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, x| m.max(x.abs()));
    let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    let diff = diff.fold(
        0f32,
        |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) },
    );
    diff / scale
}

/// A prompt whose end lies past the rings' first reuse, and a short one.
fn prompts() -> [Vec<u32>; 2] {
    let reuse = KvRing::for_window(tiny::WINDOW as usize, STEP, 2).blocks * KV_BLOCK;
    let long = (0..reuse + 21).map(|i| (i * 37 + 11) as u32 % 250);
    let short = (0..29).map(|i| (i * 23 + 5) as u32 % 250);
    [long.collect(), short.collect()]
}

/// Capture `v` is the residual visit `v + 1` starts from, visits being the slots in running
/// order: the output of the slot before, but the prelude's at the start of each later pass. The
/// last is the final norm's output. As the traces of the same prompt have them.
#[test]
fn captures_are_the_residuals_the_visits_start_from() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_gguf(dir.path());
    let (core, phys, passes) = (tiny::CORE, tiny::N_PHYS, tiny::PASSES);
    let n = tiny::n_slots();
    // The slot of every visit: the first pass lies in its blocks' slots, later ones past them.
    let mut slots: Vec<usize> = (0..core.end).collect();
    slots.extend(phys..phys + (passes - 1) * core.len());
    slots.extend(core.end..phys);
    assert_eq!(slots.len(), n);
    let prompt = &prompts()[1][..STEP];
    let mut b = Backend::cpu().unwrap();
    b.set_threads(1);
    let m = Model::load(&g, |_| b.buffer_type()).unwrap();
    let trace = m.prompt_trace(&mut b, prompt).unwrap();
    let tap = |name: String| -> &[f32] {
        let mut found = trace.1.iter().filter(|t| t.name == name);
        let t = found.next().unwrap_or_else(|| panic!("no tap {name}"));
        &t.data
    };
    let mut two = Two::new(&g, false, (0..n).collect());
    let hidden = two.step(&[(0, prompt)], false).hidden;
    assert_eq!(hidden.len(), n);
    for (v, got) in hidden.iter().enumerate() {
        let pass_ends = (1..passes).any(|p| v + 1 == core.start + p * core.len());
        let want = match v {
            _ if v + 1 == n => tap("result_norm-0".into()),
            _ if pass_ends => tap(format!("l_out-{}", core.start - 1)),
            _ => tap(format!("l_out-{}", slots[v])),
        };
        let d = off(got, want);
        assert!(d < 1e-5, "capture {v}: {d:.1e} off");
    }
    // Which capture is which is not a matter of rounding.
    for v in 1..n {
        assert!(off(&hidden[v], &hidden[v - 1]) > 1e-3, "captures {v}");
    }
}

/// Every depth of a rejection, over whole caches and rings: the kept rows and the conv histories
/// after the commit are the bits of a step whose rejected drafts were other tokens, and up to
/// rounding those of plain decoding, as are the steps after.
#[test]
fn rejected_drafts_leave_no_trace_at_any_depth() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_gguf(dir.path());
    let text: Vec<u32> = (0..VERIFY as u32 + 4)
        .map(|i| (i * 91 + 17) % 250)
        .collect();
    for ring in [false, true] {
        for (p, prompt) in prompts().iter().enumerate() {
            // Plain decoding: every row, and the history after every token.
            let mut plain = Two::new(&g, ring, vec![]);
            plain.prefill(0, prompt);
            let start = plain.history(0);
            let (mut rows, mut histories) = (Vec::new(), vec![start.clone()]);
            for t in &text {
                rows.push(plain.step(&[(0, &[*t])], false).rows.remove(0));
                plain.n_past[0] += 1;
                histories.push(plain.history(0));
            }
            for n in 1..=VERIFY {
                for keep in 1..=n {
                    let what = format!("ring {ring}, prompt {p}, {keep} of {n}");
                    let run = |wrong: u32| {
                        let mut two = Two::new(&g, ring, vec![]);
                        two.prefill(0, prompt);
                        let mut fed = text[..n].to_vec();
                        for t in &mut fed[keep..] {
                            *t = (*t + wrong) % 250;
                        }
                        let step = two.step(&[(0, &fed)], true);
                        assert_eq!(two.history(0), start, "{what}: a verify step moved on");
                        two.keep(&[(0, keep)]);
                        let after = two.history(0);
                        // On from there: a token alone, then a verify step of the next two.
                        let mut next = two.step(&[(0, &text[keep..keep + 1])], false).rows;
                        two.n_past[0] += 1;
                        next.extend(two.step(&[(0, &text[keep + 1..keep + 3])], true).rows);
                        (step.rows[..keep].to_vec(), after, next)
                    };
                    let (kept, after, next) = run(1);
                    let same = run(101) == (kept.clone(), after.clone(), next.clone());
                    assert!(same, "{what}: the rejected tokens show");
                    for (i, row) in kept.iter().chain(&next).enumerate() {
                        let d = off(row, &rows[i]);
                        assert!(d < 1e-3, "{what}, row {i}: {d:.1e} off");
                    }
                    let d = off(&floats(&after), &floats(&histories[keep]));
                    assert!(d < 1e-3, "{what}: the history is {d:.1e} off");
                    let stale = off(&floats(&after), &floats(&histories[keep - 1]));
                    assert!(stale > 1e-2, "{what}: a history of any count would pass");
                }
            }
        }
    }
}

/// Two sequences verified in one step, each keeping its own count, beside each other as alone.
#[test]
fn sequences_verified_together_keep_their_own() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_gguf(dir.path());
    let prompts = prompts();
    let drafts: [Vec<u32>; 2] = [
        (0..6).map(|i| (i * 41 + 9) % 250).collect(),
        (0..3).map(|i| (i * 67 + 90) % 250).collect(),
    ];
    let keeps = [(1, 3), (4, 1), (6, 2), (2, 2)];
    let start = |which: &[usize]| {
        let mut two = Two::new(&g, true, vec![]);
        for &s in which {
            two.prefill(s, &prompts[s]);
        }
        two
    };
    for (a, b) in keeps {
        let mut both = start(&[0, 1]);
        both.step(&[(0, &drafts[0]), (1, &drafts[1])], true);
        both.keep(&[(0, a), (1, b)]);
        let after = both.step(&[(0, &[7]), (1, &[8])], false);
        for (s, keep) in [(0, a), (1, b)] {
            let mut alone = start(&[s]);
            alone.step(&[(s, &drafts[s])], true);
            alone.keep(&[(s, keep)]);
            let next = alone.step(&[(s, &[7 + s as u32])], false);
            let d = off(&after.rows[s], &next.rows[0]);
            assert!(d < 1e-3, "keeps {a}, {b}: sequence {s} is {d:.1e} off");
            let d = off(&floats(&both.history(s)), &floats(&alone.history(s)));
            assert!(d < 1e-3, "keeps {a}, {b}: history {s} is {d:.1e} off");
        }
    }
}

/// The plain run's sequences: their tokens, and the captured rows of every position.
type Seen = Arc<Mutex<Vec<(Vec<u32>, Vec<Option<Vec<f32>>>)>>>;

/// Untold, notes what the target does and drafts nothing. Told, drafts that text up to a depth
/// that goes round 0 to 7 and wrong tokens behind it, and checks the rows it gets.
struct Oracle {
    seen: Seen,
    told: bool,
    n_layer: usize,
    round: usize,
    worst: Arc<Mutex<(usize, f32)>>,
}

impl ModelDrafter for Oracle {
    /// A pass's last visit, one in the next, and the final norm's output.
    fn hidden_layers(&self) -> Vec<usize> {
        vec![tiny::CORE.end - 1, tiny::CORE.end + 1, self.n_layer - 1]
    }

    fn block_drafts(&self) -> Option<usize> {
        Some(VERIFY - 1)
    }

    fn step(&mut self, batch: &mut [DraftRequest<'_>]) -> Result<(), String> {
        let mut seen = self.seen.lock().unwrap();
        for r in batch {
            let e = tiny::E as usize;
            let row = |j: usize| -> Vec<f32> {
                let of = |h: &&[f32]| h[j * e..(j + 1) * e].to_vec();
                r.hidden.iter().flat_map(of).collect()
            };
            if !self.told {
                let at = seen.iter().position(|(t, _)| r.tokens.starts_with(t));
                let at = at.unwrap_or_else(|| {
                    seen.push(Default::default());
                    seen.len() - 1
                });
                let (tokens, kept) = &mut seen[at];
                *tokens = r.tokens.to_vec();
                kept.resize(kept.len().max(r.start + r.ran), None);
                for j in 0..r.ran {
                    kept[r.start + j] = Some(row(j));
                }
                continue;
            }
            let Some((text, kept)) = seen.iter().find(|(t, _)| t.starts_with(r.tokens)) else {
                continue; // past the plain run's last token taken in
            };
            let mut worst = self.worst.lock().unwrap();
            for j in 0..r.ran {
                if let Some(Some(want)) = kept.get(r.start + j) {
                    worst.0 += 1;
                    worst.1 = worst.1.max(off(&row(j), want));
                }
            }
            let next = &text[r.tokens.len()..];
            let right = self.round % VERIFY;
            self.round += 1;
            r.out.tokens = (0..r.max)
                .map(|i| match next.get(i) {
                    Some(&t) if i < right => t,
                    Some(&t) => (t + 1 + i as u32) % 250,
                    None => 1,
                })
                .collect();
        }
        Ok(())
    }
}

/// The tiny target in an engine with `spec`, steered when `vector`.
fn engine(dir: &Path, spec: SpecConfig, vector: bool) -> LmEngine {
    let control_vector = vector.then(|| crate::model::core::cvec::Options {
        path: crate::model::nemochonk::tiny::control_vector_for(dir, 1, tiny::E, tiny::n_slots()),
        scale: 0.2,
        layers: None,
        mode: None,
        default_on: true,
        override_weights: false,
    });
    LmEngine::load(LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 512,
        threads: 1,
        max_seqs: 3,
        max_batch_tokens: 40,
        spec,
        control_vector,
        use_ref: true,
        ..LmConfig::new(dir.join("tiny.gguf"), DeviceChoice::Cpu)
    })
    .unwrap()
}

/// The replies to four prompts asked at once (three run together), and their lengths.
async fn ask(e: &LmEngine) -> Vec<(String, u32)> {
    let prompts = [
        "The quick brown fox jumps over the lazy dog. ".repeat(4),
        "block diffusion".into(),
        "0123456789".repeat(7),
        "abc".into(),
    ];
    let streams = prompts.map(|p| {
        let r = GenerateRequest {
            model: "tiny".into(),
            prompt: Prompt::Text(p),
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            max_tokens: 48,
            stop: vec![],
            ignore_eos: true,
            min_tokens: 0,
            thinking: None,
            response_format: None,
            template_kwargs: Default::default(),
            cancel: tokio_util::sync::CancellationToken::new(),
            scheduling: Default::default(),
        };
        e.generate(r).unwrap()
    });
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

fn dflash() -> SpecConfig {
    SpecConfig {
        kind: SpecKind::Dflash,
        k: VERIFY - 1,
        fixed: true,
        draft_hold_take_ins: Some(false),
        ..Default::default()
    }
}

/// The text without a drafter, after checking a drafter that is right to every depth in turn
/// and the tiny DFlash 2 (random weights: nearly all it drafts is wrong) against it.
async fn check(vector: bool) -> Vec<(String, u32)> {
    let dir = tempfile::tempdir().unwrap();
    tiny_gguf(dir.path());
    let plain = ask(&engine(dir.path(), SpecConfig::default(), vector)).await;
    assert!(plain.iter().all(|r| r.1 == 48), "{plain:?}");

    let (seen, worst) = (Seen::default(), Arc::<Mutex<(usize, f32)>>::default());
    let oracle = |told: bool| {
        let (seen, worst) = (seen.clone(), worst.clone());
        let make = move |info: &crate::spec::TargetInfo| {
            Ok(Box::new(Oracle {
                seen: seen.clone(),
                told,
                n_layer: info.n_layer,
                round: 0,
                worst: worst.clone(),
            }) as Box<dyn ModelDrafter>)
        };
        let spec = SpecConfig {
            model_drafter: Some(Arc::new(make)),
            ..dflash()
        };
        engine(dir.path(), spec, vector)
    };
    assert_eq!(ask(&oracle(false)).await, plain, "captures change the text");
    let e = oracle(true);
    // Twice: the second time the prompts, and the replies written with drafts, are resumed.
    for round in 0..2 {
        assert_eq!(ask(&e).await, plain, "round {round}");
    }
    let s = e.stats();
    println!("told: {:?}", s.spec);
    assert!(s.spec.accepted > 2 * s.spec.steps, "{:?}", s.spec);
    assert!(s.spec.accepted < s.spec.drafted, "{:?}", s.spec);
    assert!(s.prefix_cache_hit_tokens > 0, "no prefix reuse");
    let (rows, off) = *worst.lock().unwrap();
    assert!(rows > 300 && off < 1e-3, "{rows} rows, {off:.1e} off");

    let draft = dir.path().join("draft");
    let tiny_draft = TinyDraft {
        v2: Some(TINY_V2),
        // Layer visits, as the published drafters name them.
        target_layers: vec![1, 5, tiny::n_slots()],
        target_vocab: (tiny::n_vocab() + tiny::PAD) as usize,
        ..TinyDraft::default()
    };
    write_hf(&draft, &tiny_draft, HfDtype::Bf16).unwrap();
    let spec = SpecConfig {
        draft: Some(draft),
        ..dflash()
    };
    let e = engine(dir.path(), spec, vector);
    for round in 0..2 {
        assert_eq!(ask(&e).await, plain, "DFlash 2, round {round}");
    }
    assert!(e.stats().spec.steps > 50, "{:?}", e.stats().spec);
    plain
}

#[tokio::test(flavor = "multi_thread")]
async fn drafts_never_change_the_greedy_text() {
    let plain = check(false).await;
    // With a control vector too, which changes the text.
    assert_ne!(check(true).await, plain);
}
