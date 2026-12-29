use super::*;

const GIB: u64 = 1 << 30;

#[test]
fn copies_take_only_what_is_free_past_the_reserve() {
    let ring = 5 * GIB as usize / 2;
    // Room for all of them: as many as asked for, never more.
    assert_eq!(copies_beside(4, ring, 48 * GIB, 20 * GIB), 4);
    // 16 asked for, 6 GiB past the reserve: 2 whole copies.
    assert_eq!(copies_beside(16, ring, 26 * GIB, 20 * GIB), 2);
    // Exactly one fits; a byte less and none does.
    assert_eq!(copies_beside(16, ring, 20 * GIB + ring as u64, 20 * GIB), 1);
    assert_eq!(
        copies_beside(16, ring, 20 * GIB + ring as u64 - 1, 20 * GIB),
        0
    );
}

#[test]
fn no_copies_below_the_reserve() {
    assert_eq!(copies_beside(16, 1 << 30, 3 * GIB, 20 * GIB), 0);
    assert_eq!(copies_beside(16, 1 << 30, 0, 0), 0);
    assert_eq!(copies_beside(0, 1 << 30, 48 * GIB, 0), 0);
    // A model without rings to copy: nothing to divide by.
    assert_eq!(copies_beside(3, 0, 48 * GIB, 0), 3);
}

#[test]
fn a_gpu_with_its_own_memory_gets_what_it_asks_for() {
    let room = RingRoom {
        bufts: Vec::new(),
        reserve: None,
    };
    assert_eq!(room.fit(48, usize::MAX), 48);
    let shared = RingRoom {
        bufts: Vec::new(),
        reserve: Some(u64::MAX),
    };
    assert_eq!(shared.fit(48, 1), 0);
}
