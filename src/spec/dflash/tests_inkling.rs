//! What Inkling-2's DFlash 2 drafters do otherwise (#1521), each against the plain-Rust network
//! or numbers worked out by hand: the soft cap after the selector's correction, layer ids that
//! name inputs, embeddings normed as the target does, a head and codebooks padded past the
//! vocabulary.

use super::tests::*;
use super::tests_v2::{reference_hidden, v2_draft};
use super::tiny::{self, HfDtype, TINY_V2, TinyDraft};
use super::v2::{Block, Selector};
use super::*;
use crate::ggml::types;
use crate::model::core::DrafterReads;
use crate::model::inkling2::tiny as ink;

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

/// Those two candidates as a tree.
fn grown(s: &Selector, unary: &[f32; 2]) -> crate::spec::tree::DraftTree {
    let block = Block {
        candidates: &[1, 2],
        unary,
        proj: &[1.0],
    };
    s.grow(0, block, 2, 1)
}

/// Two candidates after token 0, whose corrections are `pair`.
fn selector(pair: [f32; 2], cap: f32) -> Selector {
    // Rank 1: the correction is predecessor times projection (1) times successor.
    let successor = bytes(&[0.0, pair[0], pair[1]]);
    Selector::new(1, 2, types::F32, bytes(&[1.0; 3]), successor).capped(cap)
}

#[test]
fn the_soft_cap_comes_after_the_correction() {
    let mut rng = crate::engine::sampling::Rng::new(1);
    let cap = |x: f32| 2.0 * (x / 2.0).tanh();
    // Token 1 has logit 10 and no correction, token 2 logit 4 and correction 5. After: 2 tanh 5
    // = 1.99982 beats 2 tanh 4.5 = 1.99951. Before: 1.99982 loses to 2 tanh 2 + 5 = 6.92806.
    let (cand, unary, proj) = ([1u32, 2], [10.0f32, 4.0], [1.0f32]);
    let after = selector([0.0, 5.0], 2.0);
    let w = after.walk(0, &cand, &unary, &proj, 0.0, &mut rng);
    assert_eq!(w.tokens, [1]);
    assert_eq!(grown(&after, &unary).tokens, [1, 2]);
    // Before: the engine caps the logits it hands to a selector without a cap.
    let (before, capped) = (selector([0.0, 5.0], 0.0), unary.map(cap));
    let w = before.walk(0, &cand, &capped, &proj, 0.0, &mut rng);
    assert_eq!(w.tokens, [2]);
    assert_eq!(grown(&before, &capped).tokens, [2, 1]);

    // Token 1 has logit 1 and correction 1, token 2 neither. After: scores 2 tanh 1 = 1.52319
    // and 0, a chance of 0.821007. Before: 2 tanh 0.5 + 1 = 1.92423 and 0, 0.872610.
    let unary = [1.0f32, 0.0];
    for (sel, unary, want) in [
        (selector([1.0, 0.0], 2.0), unary, 0.821_007_5f32),
        (selector([1.0, 0.0], 0.0), unary.map(cap), 0.872_609_9),
    ] {
        let w = sel.walk(0, &cand, &unary, &proj, 1.0, &mut rng);
        let probs = &w.probs.unwrap()[0];
        let p = probs.iter().find(|x| x.0 == 1).unwrap().1;
        assert!((p - want).abs() < 1e-6, "{p} for {want}");
        assert!((w.confidence[0] - want).abs() < 1e-6);
        let t = grown(&sel, &unary);
        assert!((t.chance[0] - want).abs() < 1e-6, "{}", t.chance[0]);
    }
}

/// The tiny Inkling-2 as a target.
fn inkling() -> Fixture {
    let fx = Fixture::new();
    let target = fx.root.join("inkling.gguf");
    ink::write(&target, 7, ink::Layout::Mainline).unwrap();
    Fixture { target, ..fx }
}

fn inkling_info(fx: &Fixture, draft: &std::path::Path) -> TargetInfo {
    let gguf = crate::gguf::GgufFile::open(&fx.target).unwrap();
    let hp = crate::model::core::Hparams::from_gguf(&gguf).unwrap();
    let reads = hp.arch.drafter_reads(&hp);
    assert!(reads.ids_are_inputs && reads.embd_norm.is_some());
    assert_eq!(hp.n_layer, ink::n_slots());
    TargetInfo {
        n_layer: ink::n_slots(),
        n_vocab: ink::n_vocab() as usize,
        reads,
        ..fx.info(draft)
    }
}

/// A drafter for it whose hidden states are the outputs of `target_layers`.
fn inkling_draft(softcap: (f32, bool)) -> TinyDraft {
    TinyDraft {
        target_layers: vec![5, ink::n_slots() - 1],
        target_vocab: (ink::n_vocab() + ink::PAD) as usize,
        softcap: Some(softcap),
        ..v2_draft()
    }
}

/// [`tiny::write_hf`] of `c` as published: the layer ids name inputs.
fn write_inputs(fx: &Fixture, name: &str, c: &TinyDraft) -> std::path::PathBuf {
    let dir = fx.root.join(name);
    let ids = c.target_layers.iter().map(|l| l + 1).collect();
    let c = TinyDraft {
        target_layers: ids,
        ..c.clone()
    };
    tiny::write_hf(&dir, &c, HfDtype::F32).unwrap();
    dir
}

/// The first draft's distribution against the reference network over the target's normed
/// embeddings and the real rows of its head, in both orders of the soft cap; from the
/// safetensors and from a converted GGUF, which stores the embedding norm and shifted ids.
#[test]
fn inkling_drafts_are_the_reference_networks() {
    let fx = inkling();
    let tokens = tokens_to(21);
    let (e, k, rank) = (64, TINY_V2.selector_top_k, TINY_V2.selector_rank);
    let cap = |x: f32| 3.0 * (x / 3.0).tanh();
    let norm = read_f32(&fx.target, "token_embd_norm.weight");
    let mut both = Vec::new();
    for after in [true, false] {
        let c = inkling_draft((3.0, after));
        let (mut r, _) = reference_hidden(&fx, &c, &tokens, 20);
        let n_vocab = ink::n_vocab() as usize;
        assert!(r.head.len() > n_vocab * e, "the head is padded");
        r.head.truncate(n_vocab * e);
        let dist = |r: &Reference| {
            let mut block = vec![c.mask_token; c.block_size];
            block[0] = tokens[20];
            let hidden = r.hidden_rows(&ctx_rows(0..20, 0), &block, 20, 1);
            let logits = matvec(&r.head, e, &hidden[0]);
            let proj = matvec(&r.w["selector_hidden.weight"], e, &hidden[0]);
            let mut order: Vec<usize> = (0..n_vocab).collect();
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let row = |book: &str, t: usize| r.w[book][t * rank..(t + 1) * rank].to_vec();
            let pred = row("selector_predecessor.weight", tokens[20] as usize);
            let score = |&t: &usize| {
                let succ = row("selector_successor.weight", t);
                let pair: f32 = (0..rank).map(|i| pred[i] * proj[i] * succ[i]).sum();
                if after {
                    cap(logits[t] + pair)
                } else {
                    cap(logits[t]) + pair
                }
            };
            let scores: Vec<f32> = order[..k].iter().map(score).collect();
            let sum: f32 = scores.iter().map(|s| s.exp()).sum();
            let mut want = vec![0f32; n_vocab];
            for (&t, s) in order[..k].iter().zip(&scores) {
                want[t] = s.exp() / sum;
            }
            want
        };
        // The reference with its embeddings normed before the network runs, and as they are.
        let plain = dist(&r);
        r.embd = r.embd.chunks(e).flat_map(|x| rms(x, &norm)).collect();
        let want = dist(&r);
        assert!(max_diff(&plain, &want) > 1e-2, "the norm shows");

        let hf = write_inputs(&fx, &format!("hf-{after}"), &c);
        let gguf = fx.root.join(format!("d-{after}.gguf"));
        let own = ("token_embd_norm.weight".to_string(), vec![64], norm.clone());
        tiny::write_gguf_with(&gguf, &c, &[own]).unwrap();
        for path in [&hf, &gguf] {
            let mut d = DflashDrafter::load(&inkling_info(&fx, path), sampling(64)).unwrap();
            assert_eq!(d.hidden_layers(), c.target_layers);
            let out = step(&mut d, 1, &tokens, 0, 20, 7, 0);
            assert_eq!(out.tokens.len(), 7);
            assert!(out.tokens.iter().all(|&t| (t as usize) < n_vocab));
            let diff = max_diff(&out.probs[0], &want);
            assert!(diff < 2e-3, "{}: {diff}", path.display());
        }
        both.push(want);
    }
    assert!(max_diff(&both[0], &both[1]) > 1e-2, "the order shows");
}

#[test]
fn layer_ids_that_name_inputs_are_checked() {
    let fx = inkling();
    let n = ink::n_slots();
    let err = |layers: Vec<usize>| {
        let c = TinyDraft {
            target_layers: layers,
            ..inkling_draft((3.0, true))
        };
        let dir = fx.root.join("bad");
        tiny::write_hf(&dir, &c, HfDtype::F32).unwrap();
        let info = inkling_info(&fx, &dir);
        let e = DflashDrafter::load(&info, DflashOptions::default());
        e.err().expect("refused")
    };
    for layers in [vec![1, n - 1], vec![0, n], vec![5, 5, n], vec![n, 5]] {
        let e = err(layers.clone());
        assert!(e.contains("target layer"), "{layers:?}: {e}");
    }
    // Other targets' ids stay outputs, their embeddings plain.
    let fx = Fixture::new();
    assert_eq!(fx.info(&fx.root).reads, DrafterReads::default());
    let hf = fx.root.join("hf");
    tiny::write_hf(&hf, &v2_draft(), HfDtype::F32).unwrap();
    let d = fx.load(&hf, DflashOptions::default());
    assert_eq!(d.hidden_layers(), [1, 3]);
}

#[test]
fn soft_cap_modes_are_read_or_refused() {
    let fx = inkling();
    let c = inkling_draft((3.0, true));
    let edit = |mode: serde_json::Value, cap: f32| {
        let dir = write_inputs(&fx, "mode", &c);
        let p = dir.join("config.json");
        let mut j: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        j["dflash_config"]["selector_softcap_mode"] = mode;
        j["dflash_config"]["final_logit_softcapping"] = cap.into();
        std::fs::write(&p, serde_json::to_vec(&j).unwrap()).unwrap();
        let info = inkling_info(&fx, &dir);
        DflashDrafter::load(&info, DflashOptions::default()).map(|d| d.model.cfg.softcap_after)
    };
    assert_eq!(edit("after_correction".into(), 3.0), Ok(true));
    assert_eq!(edit("before_correction".into(), 3.0), Ok(false));
    assert_eq!(edit(serde_json::Value::Null, 3.0), Ok(false));
    let e = edit("around".into(), 3.0).unwrap_err();
    assert!(e.contains("selector_softcap_mode"), "{e}");
    let e = edit("after_correction".into(), 0.0).unwrap_err();
    assert!(e.contains("soft cap"), "{e}");
}
