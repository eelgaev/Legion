//! `read_ahead`: span fitting, the switch and the nodes' parameters.

use super::*;

#[test]
fn fit_keeps_the_prefix_within_the_budget() {
    let spans = [(0x1000, 4 << 20), (0x900000, 3 << 20), (0x2000000, 8 << 20)];
    assert_eq!(fit(&spans, 7 << 20), spans[..2].to_vec());
    assert_eq!(fit(&spans, 16 << 20), spans.to_vec());
    // The first that does not fit ends the list, as the kernels come to them in order.
    assert_eq!(fit(&spans, 2 << 20), Vec::new());
}

#[test]
fn fit_drops_spans_under_a_line_and_caps_the_count() {
    assert_eq!(
        fit(&[(0x1000, 64), (0x2000, 4096)], 1 << 20),
        vec![(0x2000, 4096)]
    );
    let many: Vec<(usize, usize)> = (0..40).map(|i| (i << 20, 4096)).collect();
    assert_eq!(fit(&many, usize::MAX).len(), MAX_SPANS);
}

#[test]
fn intern_finds_the_same_list_again() {
    let a = intern(vec![(0x7000_0000, 1 << 20)]);
    let b = intern(vec![(0x7100_0000, 1 << 20)]);
    assert_ne!(a, b);
    assert_eq!(intern(vec![(0x7000_0000, 1 << 20)]), a);
}

#[test]
fn automatic_on_one_rtx_40_with_a_big_l2_only() {
    assert!(auto_cc(Some(89)));
    assert!(!auto_cc(Some(70)) && !auto_cc(Some(121)) && !auto_cc(None));
    assert!(wanted(None, Some(89), 72 << 20, 1));
    assert!(!wanted(None, Some(86), 72 << 20, 1));
    assert!(!wanted(None, Some(89), 6 << 20, 1));
    // Automatic is one GPU's scope: two RTX 40s stay off unless forced.
    assert!(!wanted(None, Some(89), 72 << 20, 2));
    assert!(wanted(Some(true), Some(89), 72 << 20, 2));
    assert!(wanted(Some(true), Some(120), 96 << 20, 1));
    assert!(!wanted(Some(true), Some(80), 6 << 20, 1));
    assert!(!wanted(Some(false), Some(89), 72 << 20, 1));
}

/// A fake box's (compute capability, L2 bytes) per device ordinal.
fn fake(box_: &'static [(i32, usize)]) -> (impl Fn(usize) -> Option<i32>, impl Fn(usize) -> usize) {
    (
        move |d: usize| box_.get(d).map(|g| g.0),
        move |d: usize| box_.get(d).map_or(0, |g| g.1),
    )
}

fn stage(mode: Option<bool>, box_: &'static [(i32, usize)], dev: Option<usize>) -> bool {
    let (cc, l2) = fake(box_);
    wanted_on(mode, dev, box_.len(), cc, l2)
}

#[test]
fn a_mixed_box_decides_by_each_stage_gpu() {
    // An RTX 4090 (72 MiB L2) beside a V100 (6 MiB) and an A100 (40 MiB).
    const MIXED: &[(i32, usize)] = &[(89, 72 << 20), (70, 6 << 20), (80, 40 << 20)];
    // Automatic: more than one GPU, so no stage, not even the 4090's.
    for dev in 0..3 {
        assert!(!stage(None, MIXED, Some(dev)));
    }
    // Forced on: each stage by its own GPU's L2, not device 0's.
    assert!(stage(Some(true), MIXED, Some(0)));
    assert!(!stage(Some(true), MIXED, Some(1)));
    assert!(stage(Some(true), MIXED, Some(2)));
    assert!(!stage(Some(false), MIXED, Some(0)));
}

#[test]
fn a_stage_off_a_qualifying_gpu_stays_off() {
    // One GPU, an RTX 3090 (8.6, 6 MiB L2): automatic off, forced on too (L2 too small).
    const RTX3090: &[(i32, usize)] = &[(86, 6 << 20)];
    assert!(!stage(None, RTX3090, Some(0)));
    assert!(!stage(Some(true), RTX3090, Some(0)));
    // One RTX 4090: automatic on for its stage; a stage on no GPU or a device the box does not
    // have stays off.
    const RTX4090: &[(i32, usize)] = &[(89, 72 << 20)];
    assert!(stage(None, RTX4090, Some(0)));
    assert!(!stage(None, RTX4090, None));
    assert!(!stage(Some(true), RTX4090, None));
    assert!(!stage(Some(true), RTX4090, Some(1)));
}

#[test]
fn fork_params_round_trip() {
    let ctx = Context::new(16, 0);
    let x = ctx.new_tensor(types::F32, &[16, 8]);
    let node = ctx.external_with(&READ_AHEAD, types::F32, [1, 1, 1, 1], &[x], &[5, 3, 70]);
    // SAFETY: a live node of this context.
    assert_eq!(params(unsafe { &*node.raw() }), (5, 1, 6));
    let j = join(&ctx, x, node);
    // SAFETY: a live node of this context.
    let src = unsafe { (*j.raw()).src };
    assert!(std::ptr::eq(src[0], x.raw()) && std::ptr::eq(src[1], node.raw()));
}
