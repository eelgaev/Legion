//! A KV host tier that finds no memory to grow (#1528): replies with a limit, admitted on the
//! blocks it was to have.

use super::open_ended::{CTX, PROMPTS, groups, load, load_with, mtp, run, try_run};
use crate::engine::Engine;
use crate::engine::lm::LmConfig;
use crate::model::core::KV_BLOCK;
use crate::spec::SpecConfig;

/// Room for two replies was planned, and there is memory for one and a half, or one and a block
/// (what is taken first may be a step's block or its drafts'): one waits and is read again, and
/// every reply has all its tokens, the ones it has alone.
#[tokio::test(flavor = "multi_thread")]
async fn a_sequence_without_a_block_waits_and_is_read_again() {
    for spec in [SpecConfig::default(), mtp()] {
        let dir = tempfile::tempdir().unwrap();
        let mut alone = Vec::new();
        {
            let e = load(dir.path(), spec.clone(), 8 * CTX);
            for p in PROMPTS {
                alone.push(run(&e, p, 200).await.0);
            }
        }
        let one = CTX / KV_BLOCK;
        for blocks in [one + one / 2, one + 1] {
            let e = load(dir.path(), spec.clone(), 2 * CTX);
            *e.faults().tier_ends.lock().unwrap() = Some(blocks as u32);
            let all = PROMPTS.map(|p| run(&e, p, 200));
            let together = futures::future::join_all(all).await;
            let s = e.stats();
            assert!(s.preemptions > 0, "{blocks} blocks: nothing waited");
            assert_eq!(s.kv_blocks_total, blocks as u32);
            for ((text, usage), alone) in together.iter().zip(&alone) {
                assert_eq!(usage.completion_tokens, 200);
                assert_eq!(text, alone);
            }
        }
    }
}

/// Prompts that end just before a block does: the drafts made right after them take the next
/// one, when their step is done and none can wait any more.
#[tokio::test(flavor = "multi_thread")]
async fn the_drafts_after_a_prompt_have_their_blocks_before_its_step() {
    let dir = tempfile::tempdir().unwrap();
    let (mut prompts, mut alone) = (Vec::new(), Vec::new());
    {
        let e = load(dir.path(), mtp(), 8 * CTX);
        for p in PROMPTS {
            let mut p = p.to_string();
            while run(&e, &p, 1).await.1.prompt_tokens as usize != KV_BLOCK - 1 {
                p += "a";
                assert!(p.len() < 8 * KV_BLOCK, "no prompt of that length");
            }
            alone.push(run(&e, &p, 40).await.0);
            prompts.push(p);
        }
    }
    let e = load(dir.path(), mtp(), 2 * CTX);
    *e.faults().tier_ends.lock().unwrap() = Some(PROMPTS.len() as u32 + 1);
    let together = futures::future::join_all(prompts.iter().map(|p| run(&e, p, 40))).await;
    assert!(e.stats().preemptions > 0, "nothing waited");
    for ((text, _), alone) in together.iter().zip(&alone) {
        assert_eq!(text, alone);
    }
}

/// The same with decoding groups in flight, which are drained before one waits, and with nothing
/// but the tier that needs a reply's tokens so far (no drafts, no prefix cache).
#[tokio::test(flavor = "multi_thread")]
async fn one_waits_out_of_groups_and_without_a_prefix_cache() {
    fn bare(cfg: &mut LmConfig) {
        cfg.prefix_cache_states = 0;
    }
    fn bare_groups(cfg: &mut LmConfig) {
        bare(cfg);
        groups(cfg);
    }
    let one = CTX / KV_BLOCK;
    for (spec, set) in [
        (SpecConfig::default(), bare as fn(&mut LmConfig)),
        (SpecConfig::default(), bare_groups),
        (mtp(), groups),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut alone = Vec::new();
        {
            let e = load_with(dir.path(), spec.clone(), 8 * CTX, set);
            for p in PROMPTS {
                alone.push(run(&e, p, 200).await.0);
            }
        }
        let e = load_with(dir.path(), spec, 2 * CTX, set);
        *e.faults().tier_ends.lock().unwrap() = Some((one + one / 2) as u32);
        let all = PROMPTS.map(|p| run(&e, p, 200));
        let together = futures::future::join_all(all).await;
        assert!(e.stats().preemptions > 0, "nothing waited");
        for ((text, usage), alone) in together.iter().zip(&alone) {
            assert_eq!(usage.completion_tokens, 200);
            assert_eq!(text, alone);
        }
    }
}

/// Memory that comes back while replies wait for it is used by them, not only once a new request
/// comes: the sequence that waits finds it, or the next one that takes more blocks.
#[tokio::test(flavor = "multi_thread")]
async fn memory_that_comes_back_is_used_without_a_new_request() {
    let one = CTX / KV_BLOCK;
    for set in [(|_| {}) as fn(&mut LmConfig), groups] {
        let dir = tempfile::tempdir().unwrap();
        let e = load_with(dir.path(), SpecConfig::default(), 2 * CTX, set);
        *e.faults().tier_ends.lock().unwrap() = Some(one as u32 + 1);
        (e.faults().tier_back).store(true, std::sync::atomic::Ordering::Relaxed);
        // Both are admitted before the tier ends, so no admission looks after it.
        let both = PROMPTS[..2].iter().map(|p| run(&e, p, 200));
        for (_, usage) in futures::future::join_all(both).await {
            assert_eq!(usage.completion_tokens, 200);
        }
        assert_eq!(e.stats().kv_blocks_total as usize, 2 * one);
    }
}

/// Two replies that each need more than the cache has left after its tier ended: the one that
/// waits for the other's blocks gets an error too once it has them, and the next request runs. It
/// had waited for good, and all behind it.
#[tokio::test(flavor = "multi_thread")]
async fn replies_larger_than_what_is_left_end_with_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let e = load(dir.path(), SpecConfig::default(), 2 * CTX);
    *e.faults().tier_ends.lock().unwrap() = Some((CTX / KV_BLOCK / 2) as u32);
    let wait = std::time::Duration::from_secs(60);
    let both = PROMPTS[..2].iter().map(|p| try_run(&e, p, 200));
    let both = tokio::time::timeout(wait, futures::future::join_all(both)).await;
    let ends: Vec<String> = (both.expect("a reply waits for good").into_iter())
        .map(|(_, end)| end.unwrap_err())
        .collect();
    // The one that ran had all there is; the one that waited is refused by its size.
    let refused = |e: &&String| e.contains("KV cache tokens") && e.contains("the cache holds");
    assert_eq!(ends.iter().filter(refused).count(), 1, "{ends:?}");
    assert!(ends.iter().all(|e| e.contains("KV")), "{ends:?}");
    assert!(e.stats().preemptions > 0, "nothing waited");
    let next = tokio::time::timeout(wait, run(&e, PROMPTS[2], 20)).await;
    assert_eq!(next.expect("the next waits").1.completion_tokens, 20);
}

/// A tier that fails to grow after a few pieces keeps those: replies that fit with them run.
#[tokio::test(flavor = "multi_thread")]
async fn the_pieces_before_one_that_failed_are_used() {
    let one = CTX / KV_BLOCK;
    let dir = tempfile::tempdir().unwrap();
    let e = load(dir.path(), SpecConfig::default(), 2 * CTX);
    *e.faults().tier_ends.lock().unwrap() = Some(one as u32 / 2);
    *e.faults().tier_part.lock().unwrap() = Some(one as u32 + 1);
    for p in &PROMPTS[..2] {
        let (_, end) = try_run(&e, p, 200).await;
        assert_eq!(end.expect("it fits").completion_tokens, 200);
        assert_eq!(e.stats().kv_blocks_total as usize, one + 1);
    }
}
