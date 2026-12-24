//! Long chats keep their cache through the whole engine (#1451), on the tiny NemoChonk (recurrent
//! DeltaProduct layers and attention) on the CPU: with the KV pool's tail lent
//! ([`super::super::KvLend::dry`], whose unmapped blocks read as NaNs) and with a pool one
//! context fills. A resumed turn's log probabilities are a full read's, bit for bit.

use std::path::Path;

use futures::StreamExt;
use tokio_util::sync::CancellationToken;

use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use crate::engine::{
    Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent, TokenLogprob, TokenStream,
};
use crate::model::core::cvec;
use crate::model::nemochonk::tiny;
use crate::spec::{SpecConfig, SpecKind};

/// An engine with a KV pool of one `ctx`-token context, `keep` tokens of it kept (all: no lend).
fn engine(model: &Path, ctx: usize, keep: Option<usize>) -> LmEngine {
    LmEngine::load(config(model, ctx, keep)).unwrap()
}

fn config(model: &Path, ctx: usize, keep: Option<usize>) -> LmConfig {
    LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: ctx,
        kv_cache_tokens: Some(ctx),
        kv_lend_dry: keep,
        threads: 2,
        max_seqs: 2,
        use_ref: true,
        ..LmConfig::new(model, DeviceChoice::Cpu)
    }
}

fn start(e: &LmEngine, prompt: &str, max_tokens: u32) -> TokenStream {
    e.generate(GenerateRequest {
        model: "tiny".into(),
        prompt: Prompt::Text(prompt.into()),
        sampling: SamplingParams {
            temperature: 0.0,
            logprobs: Some(20),
            ..Default::default()
        },
        max_tokens,
        stop: vec![],
        ignore_eos: true,
        min_tokens: 0,
        thinking: None,
        template_kwargs: Default::default(),
        response_format: None,
        cancel: CancellationToken::new(),
        scheduling: Default::default(),
    })
    .unwrap()
}

/// The reply's log probabilities and how many prompt tokens came from the cache.
async fn finish(mut s: TokenStream) -> (Vec<TokenLogprob>, u32) {
    let mut out = Vec::new();
    loop {
        // An engine that waits for blocks nobody will free never answers.
        let next = tokio::time::timeout(std::time::Duration::from_secs(120), s.next());
        match next.await.expect("no answer").expect("a finish") {
            TokenEvent::Logprobs(l) => out.extend(l),
            TokenEvent::Finished { usage, .. } => return (out, usage.cached_tokens),
            TokenEvent::Error(e) => panic!("{e}"),
            _ => {}
        }
    }
}

async fn ask(e: &LmEngine, prompt: &str, max_tokens: u32) -> (Vec<TokenLogprob>, u32) {
    finish(start(e, prompt, max_tokens)).await
}

/// `n` tokens (the tokenizer's are bytes) no two `tag`s share a start of.
fn text(tag: char, n: usize) -> String {
    let s: String = (0..).map(|i| format!("{tag}{i} ")).take(n).collect();
    s[..n].into()
}

/// The report: a long chat fills the kept blocks and part of the lent tail; a short request
/// from someone else needs a few kept blocks. It took them from the chat, whose next turn then
/// read everything again though most of the pool was free.
#[tokio::test(flavor = "multi_thread")]
async fn a_short_request_leaves_a_long_chat_its_cache() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    // 32 blocks, 8 of them kept; the chat takes 14.
    let e = engine(&model, 2048, Some(512));
    let chat = text('a', 840);
    ask(&e, &chat, 8).await;
    let (_, cached) = ask(&e, &text('b', 100), 8).await;
    assert_eq!(cached, 0);
    let next = format!("{chat} And then?");
    let (got, cached) = ask(&e, &next, 24).await;
    assert_eq!(cached, 832, "the chat's full blocks");
    let (cold, none) = ask(&engine(&model, 2048, None), &next, 24).await;
    assert_eq!(none, 0);
    assert_eq!(got, cold, "a resumed turn gives a full read's bits");
}

/// A pool of one context, and a next turn whose `max_tokens` fills it: the chat's own partly
/// filled last block was counted twice, the turn seemed one block too big for the pool, and it
/// dropped the chat to make room for itself. Then it slept until another request came.
#[tokio::test(flavor = "multi_thread")]
async fn a_turn_that_fills_the_pool_keeps_its_own_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let e = engine(&model, 512, None);
    let chat = text('a', 300);
    // One token: the state saved at its end is the prompt's, inside a block.
    ask(&e, &chat, 1).await;
    let next = format!("{chat} And then?");
    let left = 512 - next.len() as u32;
    let (got, cached) = ask(&e, &next, left).await;
    assert_eq!(cached, 300);
    let (cold, _) = ask(&engine(&model, 512, None), &next, left).await;
    assert_eq!(got, cold);
}

/// A next turn that has to wait for another request's blocks keeps its chat meanwhile.
#[tokio::test(flavor = "multi_thread")]
async fn a_waiting_turn_keeps_its_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    // 16 blocks: the chat holds 8, the other request reserves 7, the next turn needs 13.
    let e = engine(&model, 1024, None);
    let chat = text('a', 500);
    ask(&e, &chat, 1).await;
    let mut other = start(&e, &text('b', 100), 300);
    let started = tokio::time::timeout(std::time::Duration::from_secs(120), other.next());
    match started.await.expect("no answer") {
        Some(TokenEvent::Started { .. }) => {}
        event => panic!("not started: {event:?}"),
    }
    let next = format!("{chat} And then?");
    let (turn, _) = tokio::join!(finish(start(&e, &next, 300)), finish(other));
    assert_eq!(turn.1, 500);
    let (cold, _) = ask(&engine(&model, 1024, None), &next, 300).await;
    assert_eq!(turn.0, cold);
}

/// Five requests from others between a chat's turns. Each saves two states (its prompt's end
/// and its reply's), so they took all eight slots, and the chat's K/V, still cached, was no use.
#[tokio::test(flavor = "multi_thread")]
async fn five_other_requests_leave_a_chat_its_state() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let e = engine(&model, 4096, None);
    let chat = text('a', 300);
    ask(&e, &chat, 8).await;
    for tag in 'b'..='f' {
        ask(&e, &text(tag, 200), 8).await;
    }
    let next = format!("{chat} And then?");
    let (got, cached) = ask(&e, &next, 24).await;
    assert_eq!(cached, 256, "the chat's full blocks");
    let (cold, _) = ask(&engine(&model, 4096, None), &next, 24).await;
    assert_eq!(got, cold);
}

/// `--tp 2`, a tail lent on both ranks (all of `ctx` kept with `keep` none).
fn two_ranks(model: &Path, keep: Option<usize>) -> LmConfig {
    LmConfig {
        tp: 2,
        ..config(model, 2048, keep)
    }
}

/// #1472: under `--tp 2` both ranks move the long chat to the tail, so someone else's short
/// request leaves it cached, and five more do; each turn gives a full read's bits, plain and
/// with a control vector and `--spec mtp`. A rank that moved nothing would read NaNs.
#[tokio::test(flavor = "multi_thread")]
async fn two_ranks_move_a_long_chat_together() {
    let dir = tempfile::tempdir().unwrap();
    let (model, head) = (dir.path().join("m.gguf"), dir.path().join("mtp.gguf"));
    tiny::write_with_mtp(&model, &head, 5, 4096).unwrap();
    let vector = tiny::control_vector(dir.path(), 1);
    for full in [false, true] {
        let load = |keep| {
            let mut cfg = two_ranks(&model, keep);
            if full {
                cfg.control_vector = Some(cvec::Options {
                    path: vector.clone(),
                    scale: 0.2,
                    layers: None,
                    mode: None,
                    default_on: true,
                    override_weights: false,
                });
                cfg.spec = SpecConfig {
                    kind: SpecKind::Mtp,
                    draft: Some(head.clone()),
                    k: 2,
                    fixed: true,
                    ..Default::default()
                };
            }
            LmEngine::load(cfg).unwrap()
        };
        let e = load(Some(512));
        let chat = text('a', 840);
        ask(&e, &chat, 8).await;
        assert_eq!(ask(&e, &text('b', 100), 8).await.1, 0);
        let second = format!("{chat} And then?");
        let (got, cached) = ask(&e, &second, 24).await;
        assert_eq!(cached, 832, "vector and MTP {full}: the chat's full blocks");
        let (cold, none) = ask(&load(None), &second, 24).await;
        assert_eq!(none, 0);
        assert_eq!(got, cold, "vector and MTP {full}: turn 2");
        for tag in 'c'..='g' {
            ask(&e, &text(tag, 100), 8).await;
        }
        let third = format!("{second} And after that?");
        let (got, cached) = ask(&e, &third, 24).await;
        assert!(cached >= 832, "vector and MTP {full}: turn 3, {cached}");
        assert_eq!(
            got,
            ask(&load(None), &third, 24).await.0,
            "vector and MTP {full}: turn 3"
        );
    }
}

/// #1472: a move that fails on either rank is none: the chat is read again, with a full read's
/// bits, the pair goes on, and the next move works.
#[tokio::test(flavor = "multi_thread")]
async fn a_move_that_fails_on_one_rank_moves_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let chat = text('a', 840);
    let second = format!("{chat} And then?");
    let third = format!("{second} And after that?");
    let plain = LmEngine::load(two_ranks(&model, None)).unwrap();
    let cold2 = ask(&plain, &second, 24).await.0;
    drop(plain);
    let plain = LmEngine::load(two_ranks(&model, None)).unwrap();
    let cold3 = ask(&plain, &third, 24).await.0;
    for rank in [0, 1] {
        let e = LmEngine::load(two_ranks(&model, Some(512))).unwrap();
        e.fail_next_copy(rank);
        ask(&e, &chat, 8).await;
        ask(&e, &text('b', 100), 8).await;
        let (got, cached) = ask(&e, &second, 24).await;
        assert_eq!(cached, 0, "rank {rank}: the chat was not moved");
        assert_eq!(got, cold2, "rank {rank}");
        ask(&e, &text('c', 100), 8).await;
        let (got, cached) = ask(&e, &third, 24).await;
        assert!(cached >= 832, "rank {rank}: moved after turn 2, {cached}");
        assert_eq!(got, cold3, "rank {rank}");
        assert!(e.stopped().is_none(), "rank {rank}: the pair goes on");
    }
}
