use super::{LOOK_EVERY, chunks_short, due, fits, wanted};
use crate::ggml::pool_room::goes_back;

const MIB: usize = 1 << 20;

/// An image's step at the end of a long context: 1,083 MiB where the shared buffer holds 365.
/// It fits while its growth and the pool's room (70 MiB for 1,120 tokens) are free, not a byte
/// less: past that the step spills instead of failing or ending the process.
#[test]
fn a_step_fits_only_with_the_pools_room_beside_it() {
    let (need, held) = (1083 * MIB, 365 * MIB);
    assert!(fits(need, held, 788 * MIB, 1120));
    assert!(!fits(need, held, 787 * MIB, 1120));
    // A buffer already as big: the pool's room alone.
    assert!(fits(held, need, 70 * MIB, 1120));
    assert!(!fits(held, need, 69 * MIB, 1120));
}

/// A kept step in a spilled buffer asks for the way back now and then, not at every run.
#[test]
fn a_spilled_step_looks_for_free_memory_now_and_then() {
    let t = std::time::Instant::now();
    assert!(due(None, t) && due(Some(t), t + LOOK_EVERY));
    assert!(!due(Some(t), t) && !due(Some(t), t + LOOK_EVERY / 2));
}

/// #1523: a 40.74 MiB buffer beside a GPU that file cache filled.
#[test]
fn a_buffer_that_found_no_memory_asks_the_slots_for_what_is_short() {
    let (need, chunk) = (41 * MIB, 30 * MIB);
    // 41 MiB and the pool's 64 with 16 free: 89 short, three chunks.
    assert_eq!(chunks_short(need, 4, 16 * MIB, chunk), 3);
    // Memory enough (another cause), or slots that share none: it spills.
    assert_eq!(chunks_short(need, 4, 105 * MIB, chunk), 0);
    assert_eq!(chunks_short(need, 4, 0, 0), 0);
}

/// What the chats give up for a spilled step is what brings it back to VRAM, not less.
#[test]
fn the_memory_asked_for_brings_the_step_back() {
    for (need, tokens) in [(41 * MIB, 4), (500 * MIB, 1024), (900 * MIB, 8192)] {
        let free = wanted(need, tokens);
        assert!(goes_back(free, need, tokens));
        assert!(!goes_back(free - 1, need, tokens));
    }
}
