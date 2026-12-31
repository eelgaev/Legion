//! A KV host tier that finds no memory to grow (#1528): replies with a limit, admitted on the
//! blocks it was to have.

use super::open_ended::{CTX, PROMPTS, load, mtp, run};
use crate::engine::Engine;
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
