//! The tier behind a whole engine, on the tiny NemoChonk (recurrent DeltaProduct layers and
//! attention) on the CPU: a revived chat's log probabilities are a full read's, bit for bit.

use futures::StreamExt;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::super::ConvDiskCfg;
use crate::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use crate::engine::{
    Engine, GenerateRequest, Prompt, ResponseFormat, SamplingParams, TokenEvent, TokenLogprob,
    TokenStream,
};
use crate::model::nemochonk::tiny;

fn start_as(
    e: &LmEngine,
    prompt: &str,
    max_tokens: u32,
    response_format: Option<ResponseFormat>,
) -> TokenStream {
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
        response_format,
        cancel: CancellationToken::new(),
        scheduling: Default::default(),
    })
    .unwrap()
}

/// The reply's log probabilities and how many prompt tokens came from a cache.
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
    finish(start_as(e, prompt, max_tokens, None)).await
}

/// `n` tokens (the tokenizer's are bytes) no two `tag`s share a start of.
fn text(tag: char, n: usize) -> String {
    let s: String = (0..).map(|i| format!("{tag}{i} ")).take(n).collect();
    s[..n].into()
}

/// Two chats whose replies end in the same step, on an engine with `states` saved states (all
/// taken before when 8) and the disk tier; then a restarted engine revives each chat from the
/// tier. The tier reads a step's saved states once all of them are copied: two chats given one
/// slot in that step were both stored with the second one's state. Returns the tokens each
/// revived.
async fn two_chats_end_together(states: usize) -> Vec<u32> {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    tiny::write(&model, 5, 4096).unwrap();
    let tier = dir.path().join("tier");
    for sub in ["blocks", "states", "pending"] {
        std::fs::create_dir_all(tier.join(sub)).unwrap();
    }
    let load = |disk: bool| {
        LmEngine::load(LmConfig {
            prefix_cache_states: states,
            // Requests sent together run their steps together, a block of each prompt a step.
            deterministic_gather: Some(std::time::Duration::from_millis(300)),
            max_batch_tokens: 2048,
            prefill_chunk: 64,
            conv_disk: disk.then(|| ConvDiskCfg {
                dir: tier.clone(),
                gib: 1.0,
                ttl_min: 60,
                restore: true,
                verify_threads: 1,
                state_stride: 1,
                pending_gib: 1.0,
                state_cache_mib: 0,
            }),
            model_name: Some("tiny".into()),
            ctx_size: 4096,
            kv_cache_tokens: Some(4096),
            threads: 2,
            max_seqs: 2,
            use_ref: true,
            ..LmConfig::new(&model, DeviceChoice::Cpu)
        })
        .unwrap()
    };
    // A reply known in advance, so that the next turn can resend it: 65 tokens, the last of
    // which is never fed, end the state on a whole block (448 + 64).
    let said = text('z', 200);
    let reply = serde_json::to_string(&said).unwrap()[..64].to_string();
    let format = ResponseFormat::JsonSchema(json!({ "const": said }));
    let chats = [text('a', 448), text('b', 448)];
    let e = load(true);
    if states == 8 {
        for tag in 'c'..='h' {
            ask(&e, &text(tag, 128), 1).await;
        }
    }
    let [a, b] = [0, 1].map(|i| finish(start_as(&e, &chats[i], 65, Some(format.clone()))));
    let (a, b) = tokio::join!(a, b);
    for (out, _) in [a, b] {
        let bytes: Vec<u8> = out.iter().flat_map(|t| t.bytes.clone()).collect();
        assert!(bytes.starts_with(reply.as_bytes()), "{bytes:?}");
    }
    drop(e); // the tier's writer finishes
    let e = load(true);
    let mut revived = Vec::new();
    for chat in &chats {
        let next = format!("{chat}{reply} And then?");
        let (got, cached) = ask(&e, &next, 24).await;
        let (cold, none) = ask(&load(false), &next, 24).await;
        assert_eq!(none, 0);
        assert_eq!(
            got, cold,
            "a chat revived at {cached} has another one's state"
        );
        revived.push(cached);
    }
    revived
}

#[tokio::test(flavor = "multi_thread")]
async fn chats_that_end_together_are_stored_apart() {
    assert_eq!(two_chats_end_together(8).await, [512, 512]);
}

/// With one slot a step keeps only the state booked last, and the tier stores that one: the
/// second chat's at the end of the prompts, the first chat's at the end of the replies (finished
/// sequences leave last to first). Each chat resumes from the one it has.
#[tokio::test(flavor = "multi_thread")]
async fn chats_that_end_together_in_one_slot_never_swap_states() {
    assert_eq!(two_chats_end_together(1).await, [512, 448]);
}

/// `--tp 2` with one rank per GPU: the tier would hold rank 0's half of the cache alone, and a
/// chat revived after a restart would read rank 1's blocks and states that nobody wrote. The
/// tier stays off, so the restarted engine reads the whole prompt.
#[tokio::test(flavor = "multi_thread")]
async fn ranks_revive_no_chat_from_rank_0s_half() {
    use crate::model::qwen35::tiny as qwen35;
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    qwen35::write(&model, &qwen35::TinyConfig::default()).unwrap();
    let tier = dir.path().join("tier");
    for sub in ["blocks", "states", "pending"] {
        std::fs::create_dir_all(tier.join(sub)).unwrap();
    }
    let load = |disk: bool| {
        LmEngine::load(LmConfig {
            tp: 2,
            prefix_cache_states: 8,
            max_batch_tokens: 2048,
            prefill_chunk: 64,
            conv_disk: disk.then(|| ConvDiskCfg {
                dir: tier.clone(),
                gib: 1.0,
                ttl_min: 60,
                restore: true,
                verify_threads: 1,
                state_stride: 1,
                pending_gib: 1.0,
                state_cache_mib: 0,
            }),
            model_name: Some("tiny".into()),
            ctx_size: 4096,
            kv_cache_tokens: Some(4096),
            threads: 2,
            max_seqs: 2,
            use_ref: true,
            ..LmConfig::new(&model, DeviceChoice::Cpu)
        })
        .unwrap()
    };
    let chat = text('a', 448);
    let (first, _) = ask(&load(true), &chat, 24).await;
    let next = format!("{chat} And then?");
    let (got, cached) = ask(&load(true), &next, 24).await;
    let (cold, _) = ask(&load(false), &next, 24).await;
    assert!(!first.is_empty() && !cold.is_empty());
    assert_eq!(got, cold, "revived at {cached}");
    assert_eq!(cached, 0);
}
