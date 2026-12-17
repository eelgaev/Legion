//! `tlb_warm`: the page runs of a set of byte spans, and the page-size switch.

use super::*;

#[test]
fn spans_become_sorted_runs_of_whole_pages() {
    let mib = 1u64 << 20;
    // Two tensors in one page, one across a page boundary, one far away, one empty.
    let spans = [
        (10 * mib + 4096, 8192),
        (10 * mib, 100),
        (13 * mib, 2 * mib),
        (100 * mib, 1),
        (50 * mib, 0),
    ];
    assert_eq!(
        page_runs(&spans, 21),
        vec![(10 * mib, 1), (12 * mib, 2), (100 * mib, 1)]
    );
}

#[test]
fn touching_runs_merge() {
    let mib = 1u64 << 20;
    // Pages 1-2 and 3 touch: one run; page 5 apart.
    let spans = [(6 * mib, mib), (2 * mib, 3 * mib), (10 * mib + 1, 7)];
    assert_eq!(page_runs(&spans, 21), vec![(2 * mib, 3), (10 * mib, 1)]);
    // 64 KiB pages of one 1 MiB tensor at a 64 KiB offset.
    assert_eq!(page_runs(&[(65536, mib)], 16), vec![(65536, 16)]);
    assert!(page_runs(&[], 21).is_empty());
}

#[test]
fn the_page_switch_takes_16_to_21() {
    assert_eq!(shift_from(None), 21);
    assert_eq!(shift_from(Some("16")), 16);
    assert_eq!(shift_from(Some(" 18 ")), 18);
    assert_eq!(shift_from(Some("22")), 21);
    assert_eq!(shift_from(Some("x")), 21);
}

#[test]
fn site_runs_are_listed_once() {
    let mut calls = 0;
    let a = site_runs((usize::MAX, 7), || {
        calls += 1;
        vec![(1 << 21, 3)]
    });
    let b = site_runs((usize::MAX, 7), || {
        calls += 1;
        vec![]
    });
    assert_eq!(a, b);
    assert_eq!(calls, 1);
}
