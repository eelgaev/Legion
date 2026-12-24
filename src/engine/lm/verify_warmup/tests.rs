use super::*;

#[test]
fn a_block_drafter_runs_every_depth_and_a_head_every_early_stop() {
    let block = Combos::new(3, true);
    assert_eq!(block.all, [(3, 3), (2, 2), (1, 1), (0, 0)]);
    assert_eq!(block.graphs(), 3);
    let head = Combos::new(2, false);
    assert_eq!(head.all, [(2, 2), (2, 1), (1, 1), (0, 0)]);
    // Every pair once, then again.
    let mut c = head.clone();
    let first: Vec<_> = (0..4).map(|_| c.next()).collect();
    assert_eq!(
        first,
        [
            ((2, 2), false),
            ((2, 1), false),
            ((1, 1), false),
            ((0, 0), true)
        ]
    );
    assert_eq!(c.next().0, (2, 2));
}

/// The kept graphs hold every context length's; what does not fit is a head's early stops, never a
/// depth's full drafts before them.
#[test]
fn the_plan_stays_within_the_kept_graphs() {
    // DFlash 2 on Flash-Next: 7 depths at three lengths.
    let (c, w) = plan(7, true, 32, (2048, 4), 33_280).unwrap();
    assert_eq!(w.prompts, [64, 2112, 8256]);
    assert_eq!(c.graphs(), 7);
    assert!(c.graphs() * w.prompts.len() + SPARE_GRAPHS <= 32);
    // An MTP head of 6: 21 pairs, 9 a length.
    let (c, w) = plan(6, false, 32, (2048, 4), 33_280).unwrap();
    assert_eq!(w.prompts.len(), 3);
    assert_eq!(c.graphs(), 9);
    assert!((1..=6).all(|d| c.all.contains(&(d, d))), "{:?}", c.all);
    assert_eq!(c.all.last(), Some(&(0, 0)));
    // Enough tokens for every pair with all drafts accepted.
    let all: usize = c.all.iter().map(|&(_, n)| n + 1).sum();
    assert!(w.tokens as usize > all);
    // Short contexts leave the long prompts out; no drafts or no kept graphs: nothing.
    let (_, w) = plan(2, false, 32, (2048, 4), 4096).unwrap();
    assert_eq!(w.prompts, [64, 2112]);
    assert!(plan(0, true, 32, (2048, 4), 4096).is_none());
    assert!(plan(7, true, 0, (2048, 4), 4096).is_none());
    assert!(plan(7, true, 32, (2048, 4), 64).is_none());
}
