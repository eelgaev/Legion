use super::*;

const MIB: usize = 1 << 20;

#[test]
fn a_graph_within_the_free_memory_fits() {
    assert!(fits(900 * MIB, 0, 1024 * MIB));
}

#[test]
fn the_pool_already_held_counts() {
    assert!(fits(1300 * MIB, 1200 * MIB, 0));
}

#[test]
fn a_graph_exactly_filling_the_pool_and_the_free_memory_fits() {
    assert!(fits(300 * MIB, 200 * MIB, 100 * MIB));
    assert!(!fits(300 * MIB + 1, 200 * MIB, 100 * MIB));
}

#[test]
fn a_graph_past_the_pool_and_the_free_memory_is_refused() {
    // The #1400 case: a 32K-token prompt's chunk on the last GPU, its compute buffers having
    // left 13 MiB free.
    assert!(fits(480 * MIB, 464 * MIB, 73 * MIB));
    assert!(!fits(496 * MIB, 480 * MIB, 13 * MIB));
}
