use super::{LOOK_EVERY, due, fits};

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
