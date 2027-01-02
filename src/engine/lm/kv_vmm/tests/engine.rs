//! Long chats keep their cache through the whole engine (#1451), on the tiny NemoChonk (recurrent
//! DeltaProduct layers and attention) on the CPU: with the KV pool's tail lent
//! ([`super::super::KvLend::dry`], whose unmapped blocks read as NaNs) and with a pool one
//! context fills. A resumed turn's log probabilities are a full read's, bit for bit.

use std::path::Path;

use futures::StreamExt;
use tokio_util::sync::CancellationToken;

use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use crate::engine::{
    Engine, GenerateRequest, Message, Prompt, Role, SamplingParams, TokenEvent, TokenLogprob,
    TokenStream,
};
use crate::model::core::{KV_BLOCK, cvec};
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
        // Threads that spin while they wait slow a busy runner's tests far more than they help.
        threads: 1,
        max_seqs: 2,
        use_ref: true,
        ..LmConfig::new(model, DeviceChoice::Cpu)
    }
}

fn start(e: &LmEngine, prompt: &str, max_tokens: u32) -> TokenStream {
    submit(e, Prompt::Text(prompt.into()), max_tokens)
}

fn submit(e: &LmEngine, prompt: Prompt, max_tokens: u32) -> TokenStream {
    e.generate(request(prompt, max_tokens)).unwrap()
}

fn request(prompt: Prompt, max_tokens: u32) -> GenerateRequest {
    GenerateRequest {
        model: "tiny".into(),
        prompt,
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
    }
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

/// #804: the lent tail is the end of the blocks in VRAM, and a host tier follows it. Two long
/// chats at once take it, and when it goes back (to NaNs) they move to the tier: each one's next
/// turn resumes with a full read's bits, a short chat between them or not.
#[tokio::test(flavor = "multi_thread")]
async fn chats_on_a_lent_tail_move_to_the_host_tier() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    // 64 blocks: 8 kept, 24 lent, 32 of the tier; each chat takes 14.
    let e = LmEngine::load(LmConfig {
        kv_tier_dry: Some(2048),
        ..config(&model, 4096, Some(512))
    })
    .unwrap();
    let chats = ['a', 'b'].map(|tag| text(tag, 840));
    tokio::join!(ask(&e, &chats[0], 8), ask(&e, &chats[1], 8));
    for (i, chat) in chats.iter().enumerate() {
        assert_eq!(ask(&e, &text(['c', 'd'][i], 100), 8).await.1, 0);
        let next = format!("{chat} And then?");
        let (got, cached) = ask(&e, &next, 24).await;
        assert_eq!(cached, 832, "chat {i}: its full blocks");
        let (cold, _) = ask(&engine(&model, 4096, None), &next, 24).await;
        assert_eq!(got, cold, "chat {i}");
    }
}

/// A short chat after one that fills the kept blocks and part of the lent tail: the long chat moves
/// off the tail for it, and both read on with the same bits.
#[tokio::test(flavor = "multi_thread")]
async fn a_short_chat_moves_a_long_one_off_the_lent_tail() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    // 128 blocks: 40 kept, 24 lent, 64 of the tier; the long chat takes 51.
    let e = LmEngine::load(LmConfig {
        kv_tier_dry: Some(4096),
        kv_cache_tokens: Some(8192),
        ..config(&model, 4096, Some(2560))
    })
    .unwrap();
    let (long, short) = (text('a', 3200), text('b', 100));
    ask(&e, &long, 8).await;
    let plain = engine(&model, 4096, None);
    let (got, _) = ask(&e, &short, 24).await;
    assert_eq!(got, ask(&plain, &short, 24).await.0);
    let next = format!("{long} And then?");
    let (got, cached) = ask(&e, &next, 24).await;
    assert_eq!(cached, 3200, "the long chat's full blocks");
    assert_eq!(got, ask(&engine(&model, 4096, None), &next, 24).await.0);
}

/// A reply alone that fills the mapped part of the tail while system memory has no block for it: the
/// rest of the tail is mapped for it. It ended with an error, with 20 blocks of VRAM lent.
#[tokio::test(flavor = "multi_thread")]
async fn a_reply_takes_the_lent_tail_when_system_memory_is_out() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    // 64 blocks: 8 kept, 24 lent, and no memory for the 32 of the tier; the reply takes 20.
    let e = LmEngine::load(LmConfig {
        kv_tier_dry: Some(2048),
        ..config(&model, 4096, Some(512))
    })
    .unwrap();
    *e.faults().tier_ends.lock().unwrap() = Some(2048 / KV_BLOCK as u32);
    let (got, _) = ask(&e, &text('a', 100), 1_150).await;
    let (plain, _) = ask(&engine(&model, 4096, None), &text('a', 100), 1_150).await;
    assert_eq!(got, plain);
}

/// A short prompt moves an idle long chat off the lent tail, and a long prompt comes while it is read:
/// that one takes the tail, mapped still, where system memory has no block. It waited and was read
/// again, or ended with an error.
#[tokio::test(flavor = "multi_thread")]
async fn a_long_prompt_takes_the_tail_that_a_short_one_left() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    // 128 blocks: 40 kept, 24 lent, and no memory for the 64 of the tier; a long chat takes 51.
    let e = LmEngine::load(LmConfig {
        kv_tier_dry: Some(4096),
        kv_cache_tokens: Some(8192),
        // The short prompt is read in several steps.
        max_batch_tokens: 64,
        prefill_chunk: 64,
        ..config(&model, 4096, Some(2560))
    })
    .unwrap();
    *e.faults().tier_ends.lock().unwrap() = Some(4096 / KV_BLOCK as u32);
    ask(&e, &text('a', 3200), 8).await;
    let (short, long) = (text('b', 400), text('c', 3200));
    let both = (start(&e, &short, 8), start(&e, &long, 8));
    let both = tokio::join!(finish(both.0), finish(both.1));
    assert_eq!(e.stats().preemptions, 0, "one was read again");
    let plain = engine(&model, 4096, None);
    assert_eq!(both.0.0, ask(&plain, &short, 8).await.0);
    assert_eq!(both.1.0, ask(&plain, &long, 8).await.0);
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

/// `cfg` with `--spec mtp` and a control vector, both of the tiny model's files in `dir`.
fn with_mtp_and_vector(cfg: LmConfig, dir: &Path) -> LmConfig {
    LmConfig {
        control_vector: Some(cvec::Options {
            path: tiny::control_vector(dir, 1),
            scale: 0.2,
            layers: None,
            mode: None,
            default_on: true,
            override_weights: false,
        }),
        spec: SpecConfig {
            kind: SpecKind::Mtp,
            draft: Some(dir.join("mtp.gguf")),
            k: 2,
            fixed: true,
            ..Default::default()
        },
        ..cfg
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
    for full in [false, true] {
        let load = |keep| {
            let mut cfg = two_ranks(&model, keep);
            if full {
                cfg = with_mtp_and_vector(cfg, dir.path());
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

/// #1434 under `--tp 2` (#1472): the partly filled last block is copied on both ranks, so the last
/// message can be edited again and again, plain and with a control vector and `--spec mtp`.
#[tokio::test(flavor = "multi_thread")]
async fn two_ranks_copy_an_edited_chats_last_block() {
    let dir = tempfile::tempdir().unwrap();
    let (model, head) = (dir.path().join("m.gguf"), dir.path().join("mtp.gguf"));
    tiny::write_with_mtp(&model, &head, 5, 4096).unwrap();
    for full in [false, true] {
        let load = || {
            let mut cfg = two_ranks(&model, None);
            if full {
                cfg = with_mtp_and_vector(cfg, dir.path());
            }
            LmEngine::load(cfg).unwrap()
        };
        let e = load();
        let chat = text('a', 300);
        ask(&e, &chat, 1).await;
        for message in [" And then?", " And before?"] {
            let next = format!("{chat}{message}");
            let (got, cached) = ask(&e, &next, 24).await;
            assert_eq!(cached, 300, "vector and MTP {full}: {message}");
            let cold = ask(&load(), &next, 24).await.0;
            assert_eq!(got, cold, "vector and MTP {full}: {message}");
        }
    }
}

/// #1434 under `--tp 2`: both ranks save their states where a long prompt's last steps end, so
/// an edit near the end resumes there with a full read's bits, plain and with a control vector
/// and `--spec mtp`; so does one farther back, at the step end before.
#[tokio::test(flavor = "multi_thread")]
async fn two_ranks_resume_an_edited_end() {
    let dir = tempfile::tempdir().unwrap();
    let (model, head) = (dir.path().join("m.gguf"), dir.path().join("mtp.gguf"));
    tiny::write_with_mtp(&model, &head, 5, 4096).unwrap();
    for full in [false, true] {
        let load = |states| {
            let mut cfg = LmConfig {
                tp: 2,
                prefix_cache_states: states,
                max_batch_tokens: 1024,
                prefill_chunk: 1024,
                ..config(&model, 4096, None)
            };
            if full {
                cfg = with_mtp_and_vector(cfg, dir.path());
            }
            LmEngine::load(cfg).unwrap()
        };
        let (e, plain) = (load(8), load(0));
        let doc = text('a', 3300);
        let first = format!("{doc} What does it say about the colour of the sky, and why?");
        let (got, cached) = ask(&e, &first, 8).await;
        assert_eq!(cached, 0);
        let cold = ask(&plain, &first, 8).await.0;
        assert_eq!(got, cold, "vector and MTP {full}: saving moves no bit");
        let edited = format!("{doc} And what about the sea?");
        let (got, cached) = ask(&e, &edited, 24).await;
        assert_eq!(cached, 3072, "vector and MTP {full}: the last step end");
        let cold = ask(&plain, &edited, 24).await.0;
        assert_eq!(got, cold, "vector and MTP {full}: edited end");
        let earlier = format!("{} or not? {}", &doc[..2700], &doc[2710..]);
        let (got, cached) = ask(&e, &earlier, 24).await;
        assert_eq!(cached, 2048, "vector and MTP {full}: the step end before");
        let cold = ask(&plain, &earlier, 24).await.0;
        assert_eq!(got, cold, "vector and MTP {full}: edited earlier");
    }
}

/// #1434: a long prompt sent again with its last part edited reads one step again, not all of
/// it, with the steps (and so the output) of a run that saves nothing.
#[tokio::test(flavor = "multi_thread")]
async fn an_edited_end_reads_the_last_step_again() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let load = |states: usize| {
        LmEngine::load(LmConfig {
            prefix_cache_states: states,
            max_batch_tokens: 1024,
            prefill_chunk: 1024,
            ..config(&model, 4096, None)
        })
        .unwrap()
    };
    let e = load(8);
    let doc = text('a', 3000);
    let first = format!(
        "{doc} What does it say about the colour of the sky over the old harbour in the rain, and why?"
    );
    let edited = format!("{doc} And what about the sea?");
    let (got, cached) = ask(&e, &first, 8).await;
    assert_eq!(cached, 0);
    let plain = load(0);
    assert_eq!(got, ask(&plain, &first, 8).await.0);
    let (got, cached) = ask(&e, &edited, 24).await;
    assert_eq!(cached, 2048, "the last step end before the edit");
    assert_eq!(got, ask(&plain, &edited, 24).await.0);
    // Edited again: the state where the first edit left the prompt was saved on the way.
    let again = format!("{doc} Or the wind?");
    let (got, cached) = ask(&e, &again, 24).await;
    assert_eq!(cached, 2944);
    assert_eq!(got, ask(&plain, &again, 24).await.0);
}

/// #1434: the last message of a chat edited, twice: each time only that message is read, from
/// the state after the reply before it, inside a KV block.
#[tokio::test(flavor = "multi_thread")]
async fn an_edited_last_message_reads_only_that_message() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let e = engine(&model, 1024, None);
    let chat = text('a', 300);
    // One token: the state saved at its end is after the prompt, inside a block.
    ask(&e, &chat, 1).await;
    for (i, message) in [" And then?", " And before?", " Why?"].iter().enumerate() {
        let next = format!("{chat}{message}");
        let (got, cached) = ask(&e, &next, 24).await;
        assert_eq!(cached, 300, "message {i}");
        let fresh = engine(&model, 1024, None);
        assert_eq!(got, ask(&fresh, &next, 24).await.0, "message {i}");
    }
}

/// #1434: over several GPUs a long prompt is one step of micro-chunks, so no step ends inside it.
/// Its states are saved between the last ones, and an edited end resumes there with the bits of
/// a full read. Both ways a lone prompt runs: its last full block's end inside the step, and
/// (`capture_cut`, as with the expert cache lent) ending it.
#[tokio::test(flavor = "multi_thread")]
async fn an_edited_end_of_one_big_step_reads_its_last_micro_chunk_again() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    for capture_cut in [false, true] {
        let load = |states: usize| {
            LmEngine::load(LmConfig {
                prefix_cache_states: states,
                layer_split: vec![2],
                max_batch_tokens: 4096,
                prefill_chunk: 4096,
                pipeline_prompt: 4096,
                pipeline_micro: 512,
                prefix_capture_cut: capture_cut,
                // Room for the other prompts below beside the edited one's K/V.
                kv_cache_tokens: Some(16384),
                ..config(&model, 4096, None)
            })
            .unwrap()
        };
        let (e, plain) = (load(8), load(0));
        let doc = text('a', 3400);
        let first = format!(
            "{doc} What does it say about the colour of the sky over the old harbour in the rain, and why?"
        );
        let (got, cached) = ask(&e, &first, 8).await;
        assert_eq!(cached, 0);
        assert_eq!(got, ask(&plain, &first, 8).await.0, "saving moves no bit");
        let edited = format!("{doc} And what about the sea?");
        let (got, cached) = ask(&e, &edited, 24).await;
        assert_eq!(cached, 3072, "the last micro-chunk before the edit");
        assert_eq!(got, ask(&plain, &edited, 24).await.0);
        // Earlier than the last saved state, after the one before it.
        let earlier = format!("{} or not? {}", &doc[..2700], &doc[2710..]);
        let (got, cached) = ask(&e, &earlier, 24).await;
        assert_eq!(cached, 2560, "the micro-chunk before");
        assert_eq!(got, ask(&plain, &earlier, 24).await.0);
        // A short prompt takes none of the slots.
        ask(&e, &text('b', 1500), 1).await;
        let again = format!("{doc} Or the wind?");
        let (got, cached) = ask(&e, &again, 24).await;
        assert!(cached >= 2560, "resumed at {cached}");
        assert_eq!(got, ask(&plain, &again, 24).await.0);
    }
}

/// #1434: a history the server never answered, or a long system prompt, and a long message sent in
/// one prompt: the message edited anywhere, at its start too, reads only from the last step end
/// (or micro-chunk start) before it, with a full read's bits. `layer_split`: one step of
/// micro-chunks over these stages; `tp` ranks; steps of `step` tokens, micro-chunks of `micro`; a
/// message of `len` after `before` tokens; `full`: with a control vector and `--spec mtp`.
async fn edit_a_long_message(
    layer_split: Vec<usize>,
    tp: usize,
    (step, micro): (usize, usize),
    (before, len): (usize, usize),
    full: bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let (model, template) = (dir.path().join("m.gguf"), dir.path().join("t.jinja"));
    tiny::write_with_mtp(&model, &dir.path().join("mtp.gguf"), 5, 4096).unwrap();
    std::fs::write(
        &template,
        "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}[assistant]",
    )
    .unwrap();
    let load = |states: usize| {
        let mut cfg = LmConfig {
            prefix_cache_states: states,
            chat_template_file: Some(template.clone()),
            layer_split: layer_split.clone(),
            tp,
            max_batch_tokens: step,
            prefill_chunk: step,
            pipeline_prompt: step,
            pipeline_micro: micro,
            kv_cache_tokens: Some(16384),
            ..config(&model, 4096, None)
        };
        if full {
            cfg = with_mtp_and_vector(cfg, dir.path());
        }
        LmEngine::load(cfg).unwrap()
    };
    let say = |role, content: String| Message {
        role: Some(role),
        content,
        ..Default::default()
    };
    let (e, plain) = (load(8), load(0));
    let message = text('b', len);
    for system in [false, true] {
        let prompt = |m: String| {
            let (system, messages) = if system {
                (Some(text('s', before - 14)), vec![say(Role::User, m)])
            } else {
                let turns = vec![
                    say(Role::User, text('u', before - 103)),
                    say(Role::Assistant, text('r', 80)),
                    say(Role::User, m),
                ];
                (None, turns)
            };
            Prompt::Chat {
                system,
                messages,
                tools: vec![],
            }
        };
        let (got, cached) = finish(submit(&e, prompt(message.clone()), 8)).await;
        assert_eq!(cached, 0, "system {system}");
        let cold = finish(submit(&plain, prompt(message.clone()), 8)).await.0;
        assert_eq!(got, cold, "system {system}: saving moves no bit");
        // The first character: from the last 512 tokens' end before the message. Then a place
        // before the tail saves: from the message's first block, saved where the first edit
        // branched off.
        for (at, resumed) in [(0, 2048), (200, before / 64 * 64)] {
            let edited = format!("{}EDIT{}", &message[..at], &message[at + 4..]);
            let (got, cached) = finish(submit(&e, prompt(edited.clone()), 8)).await;
            assert_eq!(cached as usize, resumed, "system {system}: edited at {at}");
            let cold = finish(submit(&plain, prompt(edited), 8)).await.0;
            assert_eq!(got, cold, "system {system}: edited at {at}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_message_edited_is_read_alone_in_steps() {
    edit_a_long_message(vec![], 1, (512, 512), (2314, 900), false).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_message_edited_is_read_alone_over_two_stages() {
    edit_a_long_message(vec![2], 1, (4096, 512), (2314, 900), false).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_message_edited_is_read_alone_by_two_ranks() {
    edit_a_long_message(vec![], 2, (512, 512), (2314, 900), false).await;
}

/// The message starts soon after a step's end, one of the prompt's last: a tail save's place too,
/// and more tail saves follow than have slots.
#[tokio::test(flavor = "multi_thread")]
async fn a_long_message_edited_is_read_alone_past_a_step_end() {
    edit_a_long_message(vec![2], 1, (1024, 256), (2100, 1600), false).await;
}

/// The drafting head's own state is saved and resumed at the same place, over stages and ranks.
#[tokio::test(flavor = "multi_thread")]
async fn a_long_message_edited_is_read_alone_with_a_drafting_head() {
    for (split, tp, step) in [(vec![], 1, 512), (vec![2], 1, 4096), (vec![], 2, 512)] {
        edit_a_long_message(split, tp, (step, 512), (2314, 900), true).await;
    }
}

/// Two chats with the same text, one with the control vector: neither resumes from the state the
/// other left before its long message, and each gives a full read's bits.
#[tokio::test(flavor = "multi_thread")]
async fn a_message_save_is_not_shared_across_control_vector_settings() {
    let dir = tempfile::tempdir().unwrap();
    let (model, template) = (dir.path().join("m.gguf"), dir.path().join("t.jinja"));
    tiny::write_with_mtp(&model, &dir.path().join("mtp.gguf"), 5, 4096).unwrap();
    std::fs::write(
        &template,
        "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}[assistant]",
    )
    .unwrap();
    let load = |states: usize| {
        let cfg = LmConfig {
            prefix_cache_states: states,
            chat_template_file: Some(template.clone()),
            max_batch_tokens: 512,
            prefill_chunk: 512,
            kv_cache_tokens: Some(16384),
            ..config(&model, 4096, None)
        };
        LmEngine::load(with_mtp_and_vector(cfg, dir.path())).unwrap()
    };
    let (e, plain) = (load(8), load(0));
    let (system, message) = (text('s', 2300), text('b', 900));
    let ask = |e: &LmEngine, m: &str, on: bool| {
        let mut req = request(
            Prompt::Chat {
                system: Some(system.clone()),
                messages: vec![Message {
                    role: Some(Role::User),
                    content: m.into(),
                    ..Default::default()
                }],
                tools: vec![],
            },
            8,
        );
        req.template_kwargs
            .insert(crate::engine::CONTROL_VECTOR_KWARG.into(), on.into());
        finish(e.generate(req).unwrap())
    };
    let mut replies = Vec::new();
    // A prompt reads everything where only the other setting's state is there; the next one
    // resumes from its own: before the message, or where the last edit branched off.
    for (on, m, resumed) in [
        (true, message.clone(), 0),
        (false, format!("EDIT{}", &message[4..]), 0),
        (false, format!("NEXT{}", &message[4..]), 2048),
        (true, format!("NEXT{}", &message[4..]), 2048),
        (true, format!("LAST{}", &message[4..]), 2304),
    ] {
        let (got, cached) = ask(&e, &m, on).await;
        assert_eq!(cached, resumed, "vector {on}: {}", &m[..4]);
        assert_eq!(got, ask(&plain, &m, on).await.0, "vector {on}: {}", &m[..4]);
        replies.push(got);
    }
    assert_ne!(replies[2], replies[3], "the vector changes the reply");
}
