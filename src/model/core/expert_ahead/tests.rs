use super::*;

#[test]
fn tags_are_never_the_cleared_flag() {
    assert_eq!(tag(0), 1);
    assert_eq!(tag(39), 40);
    assert!((0..64).all(|m| tag(m) != 0));
}

#[test]
fn off_by_default_and_capped() {
    assert_eq!(cap(), 0);
    assert_eq!(MAX_CAP, 16);
}

#[test]
fn the_mailbox_fits_the_ring_beside_what_it_holds() {
    let l = RingLayout::new(2, 2_400_000, 2048, 256);
    let mb = Mailbox::of(&l);
    // The route kernel's counter is the first word of each half's 256-byte `done` area.
    for (h, f) in mb.flag.iter().enumerate() {
        assert!(*f >= h * l.half + l.done + 4);
        assert!(*f + 4 <= h * l.half + l.slots);
    }
    assert_eq!(mb.flag[1] - mb.flag[0], l.half);
    for w in [mb.seq, mb.stop] {
        assert!(w >= l.done + 4 && w + 4 <= l.slots);
        assert!(!mb.flag.contains(&w));
    }
    assert_ne!(mb.seq, mb.stop);
    // The debug counters: eight words past the stop word, inside the `done` area.
    assert!(mb.stats >= mb.stop + 4 && mb.stats + 32 <= l.done + 256);
    // Two records in half 0's `x` area, which the guess does not use.
    assert!(mb.rec >= l.x && mb.rec + 2 * REC * 8 <= l.logits);
    assert_eq!(mb.rec % 8, 0);
}
