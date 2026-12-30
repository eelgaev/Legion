use super::*;

/// A step's time as measured: the copies, or the compute where that takes longer.
fn step_ms(copies: f64, per_token: f64, tokens: usize) -> f64 {
    copies.max(150.0 + per_token * tokens as f64)
}

/// Reads prompts of `len` tokens beside writers; the last one's steps (tokens, ms).
fn read(p: &mut LentPause, len: usize, prompts: usize, copies: f64, per: f64) -> Vec<(usize, f64)> {
    let mut steps = Vec::new();
    for _ in 0..prompts {
        steps.clear();
        let mut left = len;
        while left > 0 {
            let n = p.take(left).min(left);
            let ms = step_ms(copies, per, n);
            // As on a server, a prompt's first step lends the cache.
            p.record(n, ms, true, left == len);
            steps.push((n, ms));
            left -= n;
        }
    }
    steps
}

#[test]
fn off_without_a_pause_and_with_steady_steps() {
    assert!(LentPause::new(0, false).is_none());
    assert!(LentPause::new(1000, true).is_none());
    assert!(LentPause::new(1000, false).is_some());
    assert!(default_ms(1) > 0);
    // A layer split's steps each fill and drain the pipeline.
    assert_eq!(default_ms(2), 0);
}

#[test]
fn a_prompt_is_read_in_equal_parts() {
    let p = LentPause::new(1000, false).unwrap();
    assert_eq!(p.take(100), 128);
    assert_eq!(p.take(8192), 8192);
    // Not 8,192 and a step of every copy for 808 tokens.
    assert_eq!(p.take(9000), 4544);
    assert_eq!(p.take(35_000), 7040);
}

#[test]
fn steps_come_to_the_pause_from_both_sides() {
    // An L40S's numbers, then a GPU three times slower and one three times faster.
    for per in [0.11, 0.33, 0.037] {
        let mut p = LentPause::new(1000, false).unwrap();
        let steps = read(&mut p, 60_000, 6, 500.0, per);
        assert!(steps.iter().all(|s| s.1 <= 1000.0), "{per}: {steps:?}");
        // And no smaller than they need be: at least two thirds of the pause is used.
        assert!(steps.iter().all(|s| s.1 >= 600.0), "{per}: {steps:?}");
    }
}

#[test]
fn the_first_step_ever_may_lend_the_cache() {
    let mut p = LentPause::new(1000, false).unwrap();
    p.record(4480, 890.0, true, true);
    assert_eq!(p.tokens, START);
    p.record(8192, 1020.0, true, true);
    assert!(p.tokens < START);
}

#[test]
fn a_short_last_step_does_not_shrink_the_next_ones() {
    let mut p = LentPause::new(1000, false).unwrap();
    p.record(8192, 950.0, true, false);
    let before = p.clone();
    p.record(600, 780.0, true, false);
    assert_eq!(p.tokens, before.tokens);
}

#[test]
fn slow_copies_keep_half_the_pace() {
    // Copies of 4 s: no step is within the pause.
    let mut p = LentPause::new(1000, false).unwrap();
    // A prompt alone showed what a big step reads.
    p.record(35_000, step_ms(4000.0, 0.11, 35_000), false, false);
    let steps = read(&mut p, 60_000, 6, 4000.0, 0.11);
    let ms: f64 = steps.iter().map(|s| s.1).sum();
    let best = 35_000.0 / step_ms(4000.0, 0.11, 35_000);
    assert!(60_000.0 / ms > 0.4 * best, "{steps:?}");
}

#[test]
fn slow_copies_are_not_repeated_for_a_little_shorter_pause() {
    // Two L40S with Qwen3.8-Flash-Next: 1.35 s of copies, 2.2 s for 8,192 tokens, which is
    // all a step may take there, and 0.3 s for the lend. The first step ever was slow.
    let mut p = LentPause::new(1000, false).unwrap();
    p.record(8192, 3500.0, false, false);
    let mut last = 0;
    for _ in 0..12 {
        for len in [35_000, 9_000] {
            let mut left = len;
            while left > 0 {
                let n = p.take(left).min(left).min(8192);
                let lends = left == len;
                let lend = if lends { 300.0 } else { 0.0 };
                p.record(n, 1350.0 + 0.1 * n as f64 + lend, true, lends);
                left -= n;
            }
        }
        last = p.tokens;
    }
    assert!(last >= 8192, "{last}");
}

#[test]
fn one_slow_step_is_made_up_for() {
    let mut p = LentPause::new(1000, false).unwrap();
    read(&mut p, 35_000, 3, 500.0, 0.11);
    let before = p.tokens;
    p.record(before, 1800.0, true, false);
    assert!(p.tokens < before);
    read(&mut p, 35_000, 3, 500.0, 0.11);
    assert!(p.tokens * 10 >= before * 8, "{} of {before}", p.tokens);
}

#[test]
fn a_prompt_alone_only_teaches_the_pace() {
    let mut p = LentPause::new(1000, false).unwrap();
    p.record(35_000, 3900.0, false, false);
    assert_eq!(p.tokens, START);
}

#[test]
fn slower_compute_makes_smaller_steps() {
    // Everything measured before was quicker: 1.3 to 5 times.
    for per in [0.15, 0.2, 0.24, 0.25, 0.33, 0.55] {
        let mut p = LentPause::new(1000, false).unwrap();
        read(&mut p, 60_000, 6, 500.0, 0.11);
        let first = read(&mut p, 60_000, 1, 500.0, per);
        let over = first.iter().filter(|s| s.1 > 1000.0).count();
        assert!(over <= 3, "{per}: {first:?}");
        let steps = read(&mut p, 60_000, 3, 500.0, per);
        assert!(steps.iter().all(|s| s.1 <= 1000.0), "{per}: {steps:?}");
        assert!(steps.iter().all(|s| s.1 >= 600.0), "{per}: {steps:?}");
    }
}

#[test]
fn slow_copies_are_tried_again_now_and_then_only() {
    // Copies of 4 s and no small step seen alone: over 40 prompts the pace holds.
    let mut p = LentPause::new(1000, false).unwrap();
    p.record(35_000, step_ms(4000.0, 0.11, 35_000), false, false);
    read(&mut p, 60_000, 3, 4000.0, 0.11);
    let (mut ms, mut tokens) = (0.0, 0);
    for _ in 0..40 {
        let steps = read(&mut p, 60_000, 1, 4000.0, 0.11);
        ms += steps.iter().map(|s| s.1).sum::<f64>();
        tokens += 60_000;
    }
    let best = 35_000.0 / step_ms(4000.0, 0.11, 35_000);
    assert!(f64::from(tokens) / ms > 0.4 * best, "{tokens} in {ms}");
}
