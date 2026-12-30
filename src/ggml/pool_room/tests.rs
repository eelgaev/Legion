use super::*;

const MIB: usize = 1 << 20;

#[test]
fn a_graph_within_the_free_memory_fits() {
    assert!(fits(900 * MIB, 0, 1024 * MIB));
}

#[test]
fn the_pool_already_held_counts() {
    // Nothing free: what the pool holds already is all there is.
    assert!(fits(1200 * MIB, 1200 * MIB, 0));
    assert!(!fits(1300 * MIB, 1200 * MIB, 0));
    // The pool grows by the rest only.
    assert!(fits(1300 * MIB, 1200 * MIB, 100 * MIB));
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
fn a_pool_grows_by_whole_granules_past_what_it_holds() {
    assert_eq!(growth(496 * MIB, 480 * MIB), 16 * MIB);
    assert_eq!(growth(3 * MIB, MIB), 2 * MIB);
    assert_eq!(growth(1, 0), GRANULE);
    assert_eq!(growth(MIB, 2 * MIB), 0);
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

#[test]
fn a_spilled_buffer_goes_back_only_where_the_backstop_keeps_it() {
    let buf = 400 * MIB;
    // Up to 4,096 tokens the move back keeps its 256 MiB beside the buffer, as before.
    assert!(goes_back(buf + 256 * MIB, buf, 16));
    assert!(goes_back(buf + 256 * MIB, buf, 4096));
    assert!(!goes_back(buf + 255 * MIB, buf, 1024));
    // An 8K-token step asks the pool's 512 MiB: 300 MiB beside it would be refused and spilled
    // again, so it stays in host memory.
    assert!(!goes_back(buf + 300 * MIB, buf, 8192));
    assert!(goes_back(buf + 512 * MIB, buf, 8192));
    assert!(!goes_back(100 * MIB, buf, 16));
    // Whatever goes back leaves what the backstop asks of its step.
    for tokens in [1, 1024, 4096, 6000, 8192, 1 << 20] {
        for free in (0..2048).map(|m| m * MIB) {
            if goes_back(free, buf, tokens) {
                assert!(leaves_room(free - buf, tokens), "{tokens} {free}");
            }
        }
    }
}
