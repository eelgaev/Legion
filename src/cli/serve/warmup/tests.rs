use std::time::Duration;

use legion::engine::mock::{MockConfig, MockEngine};

use super::*;

#[tokio::test]
async fn runs_a_prompt_of_the_asked_size() {
    let engine = MockEngine::new(MockConfig {
        step: Duration::from_millis(1),
        ..Default::default()
    });
    assert_eq!(run(&engine, 300).await.unwrap(), 300);
    // It finished: nothing is left running.
    assert_eq!(engine.stats().running, 0);
}

#[test]
fn the_request_is_greedy_and_short() {
    let req = request_for("m", 5, 1);
    assert_eq!(req.prompt, Prompt::Text("the the the the the ".into()));
    assert_eq!(req.sampling.temperature, 0.0);
    assert_eq!(req.max_tokens, 1);
}

#[test]
fn shape_plan_keeps_order_and_drops_zeros_repeats_and_too_long() {
    assert_eq!(
        shape_plan(&[1024, 256, 128], Some(81920)),
        vec![1024, 256, 128]
    );
    assert_eq!(shape_plan(&[0], Some(81920)), Vec::<usize>::new());
    assert_eq!(shape_plan(&[256, 0, 256, 64], None), vec![256, 64]);
    // Half the context at most.
    assert_eq!(shape_plan(&[1024, 256, 128], Some(1024)), vec![256, 128]);
}

#[tokio::test]
async fn shapes_run_one_prompt_per_size() {
    let engine = MockEngine::new(MockConfig {
        step: Duration::from_millis(1),
        ..Default::default()
    });
    shapes(&engine, &[64, 32]).await;
    assert_eq!(engine.stats().running, 0);
    assert_eq!(engine.stats().prompt_tokens, 96);
}

#[tokio::test]
async fn startup_runs_the_shapes_and_the_prompt() {
    let engine = MockEngine::new(MockConfig {
        step: Duration::from_millis(1),
        ..Default::default()
    });
    startup(&engine, &[64, 32], 40).await.unwrap();
    assert_eq!(engine.stats().prompt_tokens, 136);
    startup(&engine, &[], 0).await.unwrap();
    assert_eq!(engine.stats().prompt_tokens, 136);
}

#[test]
fn default_shapes_add_a_4k_step_for_w4a4_prompt_kernels() {
    assert_eq!(default_shapes(false), vec![1024, 256, 128]);
    assert_eq!(default_shapes(true), vec![1024, 256, 128, 4096]);
    // A small context drops it with the other sizes above half of it.
    assert_eq!(
        shape_plan(&default_shapes(true), Some(4096)),
        vec![1024, 256, 128]
    );
}

#[test]
fn long_warmup_is_twice_the_threshold_within_half_the_context() {
    assert_eq!(long_tokens(4096, Some(262_144)), 8192);
    assert_eq!(long_tokens(4096, None), 8192);
    // Capped at half the context, as long as that is still a long prompt.
    assert_eq!(long_tokens(4096, Some(12_000)), 6000);
    // Not a long prompt within half the context, or long prompts off: none.
    assert_eq!(long_tokens(4096, Some(6000)), 0);
    assert_eq!(long_tokens(0, Some(262_144)), 0);
}

#[test]
fn user_prompts_differ_and_generate_a_few_tokens() {
    assert_eq!(user_words(0), 32);
    assert!(user_words(1) > user_words(0));
    let req = request_for("m", user_words(3), USER_TOKENS);
    assert_eq!(req.max_tokens, USER_TOKENS);
    assert_eq!(req.sampling.temperature, 0.0);
    assert!(req.ignore_eos);
}

#[tokio::test]
async fn users_run_at_once_and_finish() {
    let engine = MockEngine::new(MockConfig {
        step: Duration::from_millis(1),
        ..Default::default()
    });
    assert_eq!(users(&engine, 4).await, 4);
    assert_eq!(users(&engine, 0).await, 0);
    assert_eq!(engine.stats().running, 0);
}

#[test]
fn staggered_users_decode_longer_the_earlier_they_arrive() {
    assert_eq!(staggered_tokens(0, 16), USER_TOKENS + 48);
    assert_eq!(staggered_tokens(15, 16), USER_TOKENS + 3);
    assert!(staggered_tokens(3, 16) > staggered_tokens(4, 16));
    assert_eq!(staggered_tokens(20, 16), USER_TOKENS);
}

#[tokio::test]
async fn staggered_users_all_finish() {
    let engine = MockEngine::new(MockConfig {
        step: Duration::from_millis(1),
        ..Default::default()
    });
    assert_eq!(staggered(&engine, 4).await, 4);
    assert_eq!(staggered(&engine, 0).await, 0);
    assert_eq!(engine.stats().running, 0);
}
