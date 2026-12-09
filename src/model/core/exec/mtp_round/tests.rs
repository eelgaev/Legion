use super::round_drafts;

#[test]
fn round_takes_drafts_up_to_room() {
    let picks = [(5, 0.9), (6, 0.8), (7, 0.7)];
    assert_eq!(round_drafts(picks, 0.0, 3), (picks.to_vec(), 3));
    assert_eq!(round_drafts(picks, 0.0, 2), (picks[..2].to_vec(), 2));
}

#[test]
fn round_stops_at_the_first_missed_pick() {
    let picks = [(5, 0.9), (6, 0.1), (7, 0.7)];
    // The pass with the missed pick ran, as one by one.
    assert_eq!(round_drafts(picks, 0.5, 3), (vec![(5, 0.9)], 2));
    assert_eq!(round_drafts([(1, 0.2), (2, 0.9)], 0.5, 2), (vec![], 1));
}
