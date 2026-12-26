use super::*;

const MIB: usize = 1 << 20;

/// Nothing measured yet, or room for two: every capture is made as before.
#[test]
fn a_roomy_device_changes_nothing() {
    assert!(fits(0, 0));
    assert!(fits(48 * MIB, 24 * MIB));
    assert!(pick(&[9, 8, 7], 0, 48 * MIB, 24 * MIB).is_empty());
    assert!(pick(&[9, 8, 7], 0, 0, 0).is_empty());
}

/// Short of room, as many go as the shortage needs, the longest unlaunched first.
#[test]
fn the_longest_idle_go_first() {
    assert!(!fits(48 * MIB - 1, 24 * MIB));
    let idle = [5, 90, 40, 70];
    assert_eq!(pick(&idle, 1, 47 * MIB, 24 * MIB), vec![1]);
    assert_eq!(pick(&idle, 1, 3 * MIB, 24 * MIB), vec![1, 3]);
}

/// One launched within the limit stays, also where the shortage stays with it.
#[test]
fn captures_in_use_stay() {
    assert_eq!(pick(&[5, 90, 40], 50, 0, 24 * MIB), vec![1]);
    assert!(pick(&[5, 9], 50, 0, 24 * MIB).is_empty());
}

/// A capture's size is what went while it was made, but not what another thread took or gave back.
#[test]
fn only_a_captures_own_vram_counts() {
    assert_eq!(measured(100 * MIB, 78 * MIB, 2815), 22 * MIB);
    assert_eq!(measured(900 * MIB, 38 * MIB, 2815), 0);
    assert_eq!(measured(38 * MIB, 900 * MIB, 2815), 0);
}

/// A graph CUDA refused runs directly from then on; one that found no room tries again after a while.
#[test]
fn a_lack_of_room_does_not_last() {
    let t = Instant::now();
    assert!(!Refused::default().at(t));
    assert!(Refused::ByCuda.at(t + 100 * RETRY));
    let short = Refused::NoRoom(t);
    assert!(short.at(t));
    assert!(short.at(t + RETRY / 2));
    assert!(!short.at(t + RETRY));
}

/// Captures smaller than the biggest one: picking again from what is free then ends with room, or
/// with none left to pick.
#[test]
fn small_captures_take_more_than_one_round() {
    let (most, each) = (24 * MIB, 16 * MIB);
    let (mut free, mut idle, mut rounds) = (3 * MIB, vec![9, 8, 7, 6], 0);
    while !fits(free, most) {
        let gone = pick(&idle, 1, free, most).len();
        assert!(gone > 0);
        free += gone * each;
        idle.drain(..gone);
        rounds += 1;
    }
    assert_eq!((rounds, idle.len()), (2, 1));
}
