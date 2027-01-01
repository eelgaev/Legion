use super::CanLend;

/// A follow-up's lend ran out of memory beside a long chat's buffers; before, no later prompt ran
/// with staging until a restart.
#[test]
fn the_next_long_prompt_lends_again_after_a_failed_lend() {
    let mut c = CanLend::new(true);
    assert!(c.to_prompt(1) && c.to_tail());
    assert_eq!(c.tokens(3_000), 3_000);
    c.failed(true);
    c.tried([1, 2].into_iter());
    // Not at each step of the prompts it failed for, nor for the KV pools' tail.
    assert!(!c.to_prompt(1) && !c.to_prompt(2) && !c.to_tail());
    assert!(c.to_prompt(3));
    assert_eq!(c.tokens(3_000), usize::MAX);
    // That one fails too, with prompt 2 still being read.
    c.failed(true);
    c.tried([2, 3].into_iter());
    assert!(!c.to_prompt(2) && !c.to_prompt(3) && c.to_prompt(4));
    c.worked();
    c.tried([4].into_iter());
    assert!(c.to_prompt(4) && c.to_tail());
    assert_eq!(c.tokens(3_000), 3_000);
}

#[test]
fn nothing_is_lent_again_after_a_failed_restore_or_on_a_pair() {
    let mut c = CanLend::new(true);
    c.failed(true);
    c.off();
    c.tried([1].into_iter());
    assert!(!c.to_prompt(2) && !c.to_tail());
    let mut pair = CanLend::new(true);
    pair.failed(false);
    assert!(!pair.to_prompt(2) && !pair.to_tail());
    assert!(!CanLend::new(false).to_prompt(1));
}
