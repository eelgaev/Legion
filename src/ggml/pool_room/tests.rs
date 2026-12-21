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
fn the_pools_mapped_granules_count() {
    // 1 MiB taken maps a 2 MiB granule: 1.5 MiB more fits with nothing free.
    assert!(fits(3 * MIB / 2, MIB, 0));
    assert!(!fits(2 * MIB + 1, MIB, 0));
}

#[test]
fn a_graph_past_the_pool_and_the_free_memory_is_refused() {
    // The #1400 case: a 32K-token prompt's chunk on the last GPU, its compute buffers having
    // left 13 MiB free.
    assert!(fits(480 * MIB, 464 * MIB, 73 * MIB));
    assert!(!fits(496 * MIB, 480 * MIB, 13 * MIB));
}

#[test]
fn the_growth_room_scales_with_the_step_between_its_bounds() {
    assert_eq!(growth_room(1), GROWTH_ROOM_MIN);
    assert_eq!(growth_room(16), GROWTH_ROOM_MIN);
    assert_eq!(growth_room(1024), 64 * MIB);
    assert_eq!(growth_room(4096), 256 * MIB);
    assert_eq!(growth_room(1 << 20), GROWTH_ROOM_MAX);
    assert_eq!(growth_room(usize::MAX), GROWTH_ROOM_MAX);
}

#[test]
fn a_buffer_leaving_the_pool_no_room_is_refused() {
    // #1194: a 1,024-token step's 406 MiB buffer left 7 MiB on two V100s and the pool aborted.
    assert!(!leaves_room(7 * MIB, 1024));
    // Steady serving's peaks (~150 MiB free) keep their buffers.
    assert!(leaves_room(137 * MIB, 1024));
    assert!(leaves_room(150 * MIB, 16));
}
