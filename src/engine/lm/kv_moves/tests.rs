use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;

use futures::StreamExt;

#[cfg(feature = "cuda")]
use super::*;
use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use crate::engine::switches::Switches;
use crate::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent};
use crate::model::core::{KvType, KvTypes};
use crate::spec::{SpecConfig, SpecKind};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// Sliding-window rings: warm sequences. Its assistant reads the target's cache.
    Gemma,
    /// Recurrent states: the prefix cache. Its MTP head has a cache of its own.
    Qwen,
}

const CTX: usize = 512;

/// A cache of `total` tokens, those past `vram` in the host tier.
fn load(dir: &Path, kind: Kind, types: KvTypes, mtp: bool, vram: usize, total: usize) -> LmEngine {
    let path = dir.join("tiny.gguf");
    let draft = dir.join("assistant.gguf");
    match kind {
        Kind::Gemma => {
            use crate::model::gemma4::tiny;
            tiny::write_dense(&path, 3).unwrap();
            tiny::write_assistant(&draft, 5).unwrap();
        }
        Kind::Qwen => {
            use crate::model::qwen35::tiny::{self, TinyConfig};
            let cfg = TinyConfig {
                seed: 7,
                mtp: true,
                ..Default::default()
            };
            tiny::write(&path, &cfg).unwrap();
        }
    }
    let spec = SpecConfig {
        kind: SpecKind::Mtp,
        k: 2,
        fixed: true,
        draft: (kind == Kind::Gemma).then_some(draft),
        ..Default::default()
    };
    // Set here, not turned on by loading Gemma for every test of this process.
    let switches = Switches {
        meta_argmax: Some(false),
        meta_norm_add: Some(false),
        ..Default::default()
    };
    LmEngine::load(LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: CTX,
        threads: 1,
        max_seqs: 6,
        max_batch_tokens: 64,
        prefill_chunk: 64,
        use_ref: true,
        switches,
        cache_types: types,
        prefix_cache_states: 16,
        spec: if mtp { spec } else { SpecConfig::default() },
        kv_cache_tokens: Some(total),
        kv_tier_dry: (vram < total).then_some(vram),
        ..LmConfig::new(path, DeviceChoice::Cpu)
    })
    .unwrap()
}

/// The greedy reply, and how many of the prompt's tokens were cached.
async fn ask(e: &LmEngine, prompt: &str, max_tokens: u32) -> (String, usize) {
    let mut s = e
        .generate(GenerateRequest {
            model: "tiny".into(),
            prompt: Prompt::Text(prompt.into()),
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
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
            TokenEvent::Finished { usage, .. } => return (text, usage.cached_tokens as usize),
            TokenEvent::Error(e) => panic!("{e}"),
            _ => {}
        }
    }
}

const F16: KvTypes = KvTypes {
    k: KvType::F16,
    v: KvType::F16,
};
const TQ4: KvTypes = KvTypes {
    k: KvType::Tq4,
    v: KvType::Tq4,
};

fn chats() -> [String; 4] {
    [
        "the lazy dog ",
        "a quick fox! ",
        "one red hen. ",
        "my old cat?? ",
    ]
    .map(|s| s.repeat(18))
}

/// Two turns of four chats, one chat after the other; the cached tokens of the second turns.
async fn two_turns(e: &LmEngine) -> (Vec<String>, Vec<usize>) {
    let (mut texts, mut cached) = (Vec::new(), Vec::new());
    let mut chats = chats();
    for c in &mut chats {
        let (text, _) = ask(e, c, 12).await;
        *c += &text;
        *c += " And then?";
        texts.push(text);
    }
    for c in &chats {
        let (text, n) = ask(e, c, 12).await;
        texts.push(text);
        cached.push(n);
    }
    (texts, cached)
}

fn moved(e: &LmEngine) -> [usize; 2] {
    e.faults().kv_moved.each_ref().map(|n| n.load(Relaxed))
}

/// VRAM holds two of the four chats: the others' blocks leave it and come back for their second
/// turns, which are cached and give the text of a cache all in VRAM, drafts too.
#[tokio::test(flavor = "multi_thread")]
async fn chats_past_vram_come_back() {
    for (kind, types, mtp) in [
        (Kind::Gemma, F16, false),
        (Kind::Gemma, TQ4, true),
        (Kind::Qwen, F16, false),
        // Its heads are too small for TurboQuant.
        (Kind::Qwen, F16, true),
    ] {
        let what = format!("{kind:?} {types:?} mtp {mtp}");
        let dir = tempfile::tempdir().unwrap();
        let all = two_turns(&load(dir.path(), kind, types, mtp, 6 * CTX, 6 * CTX)).await;
        assert!(all.1.iter().all(|&n| n >= 192), "{what}: {:?}", all.1);
        let e = load(dir.path(), kind, types, mtp, CTX + 64, 6 * CTX);
        assert_eq!(two_turns(&e).await, all, "{what}");
        let [out, back] = moved(&e);
        assert!(out >= 6 && back >= 6, "{what}: {out} out, {back} back");
    }
}

/// Little room in the tier too: the longest unused chats go, none fails or changes.
#[tokio::test(flavor = "multi_thread")]
async fn a_full_tier_drops_the_oldest_chat() {
    for kind in [Kind::Gemma, Kind::Qwen] {
        let dir = tempfile::tempdir().unwrap();
        let all = two_turns(&load(dir.path(), kind, F16, false, 6 * CTX, 6 * CTX)).await;
        let e = load(dir.path(), kind, F16, false, CTX + 64, CTX + 256);
        let got = two_turns(&e).await;
        assert_eq!(got.0, all.0, "{kind:?}");
        assert!(moved(&e)[0] > 0, "{kind:?}");
    }
}

/// A copy that fails, the first out of VRAM or the first back: no more move, each is read where
/// it is, cached all the same.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_copy_leaves_chats_where_they_are() {
    for kind in [Kind::Gemma, Kind::Qwen] {
        let dir = tempfile::tempdir().unwrap();
        let big = load(dir.path(), kind, F16, false, 6 * CTX, 6 * CTX);
        let all = two_turns(&big).await;
        let small = || load(dir.path(), kind, F16, false, CTX + 64, 6 * CTX);
        let e = small();
        e.faults().kv_copy_fails.store(true, Relaxed);
        assert_eq!(two_turns(&e).await, all, "{kind:?}, out");
        assert_eq!(moved(&e), [0, 0], "{kind:?}");
        let e = small();
        for c in chats() {
            ask(&e, &c, 12).await;
        }
        let before = moved(&e);
        e.faults().kv_copy_fails.store(true, Relaxed);
        let next = chats()[0].clone() + " And then?";
        for turn in 0..2 {
            let want = ask(&big, &next, 12).await.0;
            assert_eq!(ask(&e, &next, 12).await.0, want, "{kind:?}, back, {turn}");
        }
        assert_eq!(moved(&e), before, "{kind:?}");
    }
}

/// More running chats than VRAM holds: all run, some of them read from the tier.
#[tokio::test(flavor = "multi_thread")]
async fn running_chats_past_vram_all_answer() {
    for kind in [Kind::Gemma, Kind::Qwen] {
        let dir = tempfile::tempdir().unwrap();
        let big = load(dir.path(), kind, F16, false, 6 * CTX, 6 * CTX);
        let e = load(dir.path(), kind, F16, false, CTX + 64, 6 * CTX);
        let mut want = Vec::new();
        for c in chats() {
            want.push(ask(&big, &c, 100).await.0);
        }
        for turn in 0..2 {
            let all = chats();
            let got = futures::future::join_all(all.iter().map(|c| ask(&e, c, 100))).await;
            let got: Vec<String> = got.into_iter().map(|g| g.0).collect();
            assert_eq!(got, want, "{kind:?}, {turn}");
        }
    }
}

/// Over two GPUs: a chat moved to the host tier has the logits it had in VRAM, bit for bit, read
/// there and after it came back to other blocks, its own overwritten meanwhile; its sliding
/// window in a ring.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs two GPUs"]
fn cuda_a_chat_out_and_back_keeps_its_logits() {
    use crate::ggml::{Device, DeviceKind, meta::meta_device};
    use crate::model::core::{
        Attention, Executor, Group, Hparams, KvRing, Logits, Model, Placement, SeqInput,
        tp::megatron_rule,
    };
    use crate::model::gemma4::tiny;
    crate::ggml::meta_ext::set_enabled(true);
    let gpus: Vec<Device> = (crate::ggml::devices().into_iter())
        .filter(|d| d.kind() == DeviceKind::Gpu)
        .take(2)
        .collect();
    assert_eq!(gpus.len(), 2);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    let (near, n_tok) = (8usize, 250usize);
    let tq = |k, v| KvTypes { k, v };
    for (i, types) in [
        tq(KvType::Tq4, KvType::Tq4),
        tq(KvType::Tq3, KvType::Tq3),
        tq(KvType::F16, KvType::Tq3),
    ]
    .into_iter()
    .enumerate()
    {
        // Gemma 4 31B's heads, then heads as few as GPUs.
        match i {
            1 => tiny::write_dense(&path, 3).unwrap(),
            _ => tiny::write_31b_heads(&path, 3).unwrap(),
        }
        let gguf = crate::gguf::GgufFile::open(&path).unwrap();
        let hp = Hparams::from_gguf(&gguf).unwrap();
        let backend = meta_device(&gpus, megatron_rule(&hp, 2))
            .unwrap()
            .init()
            .unwrap();
        let host = crate::ggml::Backend::cpu().unwrap().buffer_type();
        let mut m = Model::load(&gguf, |info| match Model::placement(&info.name, false) {
            Placement::Host => host,
            Placement::Device => backend.buffer_type(),
        })
        .unwrap();
        m.set_cell_gather(true);
        let n_layer = m.hp.n_layer;
        let ring = KvRing::for_window(hp.arch.swa_window(), n_tok, 2);
        let mut exec = Executor::new_staged_ring(
            m,
            vec![(backend, 0..n_layer)],
            near,
            2,
            0,
            Some(ring),
            types,
        )
        .unwrap();
        exec.set_attention(Attention::Paged);
        assert!(exec.paged() && exec.kv_types().has_tq());
        let tier = super::super::tp_tier_for(&hp, &[0, 1], near, (0, 0, false, 0)).unwrap();
        exec.set_kv_tiers(vec![Some(tier)]);
        exec.resize_kv(near + 6).unwrap();

        let text =
            |seed: u32| -> Vec<u32> { (0..n_tok as u32).map(|i| (i * 7 + seed) % 50).collect() };
        fn step(
            exec: &mut Executor,
            t: &[u32],
            n_past: usize,
            blocks: &[u32],
            ring: usize,
        ) -> Vec<u32> {
            let seqs = vec![SeqInput {
                tokens: t,
                n_past,
                blocks,
                logits: Logits::Last,
                ring,
                media: None,
                tree: None,
            }];
            let group = Group {
                slot: 0,
                verify: false,
                seqs,
            };
            let rows = exec.step(&[group]).unwrap().rows;
            rows[0].iter().map(|x| x.to_bits()).collect()
        }
        step(&mut exec, &text(3), 0, &[0, 1, 2, 3], 0);
        let want = step(&mut exec, &[9], n_tok, &[0, 1, 2, 3], 0);
        // Out; another chat in its blocks; back to others.
        let far = [
            near as u32 + 1,
            near as u32 + 2,
            near as u32 + 3,
            near as u32 + 4,
        ];
        let out: Vec<_> = (0..4).map(|b| (b, far[b as usize])).collect();
        assert!(exec.copy_kv_blocks(&out).unwrap());
        step(&mut exec, &text(11), 0, &[0, 1, 2, 3], 1);
        let other = step(&mut exec, &[9], n_tok, &[0, 1, 2, 3], 0);
        assert_ne!(other, want, "{types:?}: the blocks were not overwritten");
        assert!(
            step(&mut exec, &[9], n_tok, &far, 0) == want,
            "{types:?}: other logits from the tier"
        );
        let back: Vec<_> = (0..4).map(|b| (far[b as usize], b + 4)).collect();
        assert!(exec.copy_kv_blocks(&back).unwrap());
        let got = step(&mut exec, &[9], n_tok, &[4, 5, 6, 7], 0);
        assert!(got == want, "{types:?}: other logits after the way back");
    }
}
