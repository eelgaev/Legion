use super::*;

#[test]
fn span_is_the_smaller_in_whole_granules() {
    assert_eq!(span(4 << 20, 2 << 20), 2 << 20);
    assert_eq!(span(1 << 20, 2 << 20), 1 << 20);
    assert_eq!(span(1000, 4096), 992);
    assert_eq!(span(15, 4096), 0);
    assert_eq!(span(4 << 20, 0), 0);
}

#[test]
fn only_the_listed_ops_take_a_target() {
    for op in OPS {
        assert!(takes(op));
    }
    assert!(!takes("moe_sum_gate"));
    assert!(!takes("hc_combine"));
}

#[test]
fn the_target_source_is_past_the_ops_own() {
    // combine_rms reads at most 6 sources (4 + the Q8_0 mixer's 2 prefetch weights), gdn 9.
    assert_eq!(PF_SRC, 9);
}

#[test]
fn a_node_without_a_target_prefetches_nothing() {
    // SAFETY: a zeroed tensor is a valid plain-old-data value; only `src` is read.
    let t: ffi::ggml_tensor = unsafe { std::mem::zeroed() };
    let (p, b) = target(&t);
    assert!(p.is_null());
    assert_eq!(b, 0);
}
