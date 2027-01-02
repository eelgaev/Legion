mod drop_rule;
mod engine;
mod replay;

use super::*;

fn store(s: &mut SavedStates, prefix: &[u32]) -> usize {
    s.store(prefix, Kind::Anchor, None).unwrap().slot
}

fn found(
    s: &mut SavedStates,
    tokens: &[u32],
    matched: usize,
    block: usize,
) -> Option<(usize, usize)> {
    s.find(tokens, matched, block).map(|f| (f.slot, f.len))
}

#[test]
fn finds_the_longest_saved_prefix_within_the_limit() {
    let mut s = SavedStates::new(4);
    let a = store(&mut s, &[1, 2]);
    let b = store(&mut s, &[1, 2, 3, 4]);
    store(&mut s, &[9, 9, 9]);
    assert_eq!(found(&mut s, &[1, 2, 3, 4, 5], 10, 1), Some((b, 4)));
    // The KV cache matched only 3 tokens.
    assert_eq!(found(&mut s, &[1, 2, 3, 4, 5], 3, 1), Some((a, 2)));
    assert_eq!(found(&mut s, &[1, 3], 10, 1), None);
    assert_eq!(found(&mut s, &[1, 2, 3, 4], 1, 1), None);
    // At least one token is left to compute.
    assert_eq!(found(&mut s, &[1, 2, 3, 4], 10, 1), Some((a, 2)));
}

#[test]
fn store_skips_known_prefixes_and_recycles_the_least_recently_used() {
    let mut s = SavedStates::new(2);
    let a = store(&mut s, &[1]);
    let b = store(&mut s, &[2]);
    assert_ne!(a, b);
    assert_eq!(s.store(&[1], Kind::Anchor, None), None, "already saved");
    // [1] was used more recently than [2]: [2]'s slot goes.
    s.find(&[1, 5], 10, 1);
    assert_eq!(store(&mut s, &[3]), b);
    assert!(s.contains(&[1]) && s.contains(&[3]) && !s.contains(&[2]));
    assert_eq!(SavedStates::new(0).store(&[1], Kind::Anchor, None), None);
}

#[test]
fn a_tail_entry_needs_its_full_blocks_cached_and_hands_its_block_over() {
    let mut s = SavedStates::new(2);
    let prefix: Vec<u32> = (0..10).collect();
    let slot = s
        .store(&prefix, Kind::Anchor, Some(BlockId(7)))
        .unwrap()
        .slot;
    let next: Vec<u32> = (0..14).collect();
    // Blocks of 4: tokens 0..8 must be in the KV cache, the tail block holds 8..10.
    assert_eq!(s.find(&next, 4, 4), None);
    let f = s.find(&next, 8, 4).unwrap();
    assert_eq!(
        f,
        Found {
            slot,
            len: 10,
            tail: Some(BlockId(7))
        }
    );
    assert_eq!(s.take(slot), Some(BlockId(7)));
    assert!(!s.contains(&prefix));
    assert_eq!(s.find(&next, 12, 4), None);
}

#[test]
fn replaced_and_dropped_tails_go_back_to_the_caller() {
    let mut s = SavedStates::new(1);
    s.store(&[1, 2, 3], Kind::Anchor, Some(BlockId(5))).unwrap();
    let st = s.store(&[4], Kind::Anchor, None).unwrap();
    assert_eq!(st.dropped, Some(BlockId(5)));
    let mut s = SavedStates::new(3);
    s.store(&[1], Kind::Anchor, Some(BlockId(1))).unwrap();
    s.store(&[2], Kind::Anchor, None).unwrap();
    s.store(&[3], Kind::Anchor, Some(BlockId(3))).unwrap();
    let mut d = s.drop_tails(None);
    d.sort_by_key(|b| b.0);
    assert_eq!(d, vec![BlockId(1), BlockId(3)]);
    assert!(s.contains(&[2]) && !s.contains(&[1]) && !s.contains(&[3]));
}

#[test]
fn tails_lists_what_drop_tails_gives_back() {
    let mut s = SavedStates::new(4);
    assert_eq!(s.tails().count(), 0);
    s.store(&[1], Kind::Anchor, Some(BlockId(1))).unwrap();
    s.store(&[2], Kind::Anchor, None).unwrap();
    s.store(&[3], Kind::Anchor, Some(BlockId(3))).unwrap();
    let mut t: Vec<_> = s.tails().collect();
    t.sort_by_key(|b| b.0);
    let mut d = s.drop_tails(None);
    d.sort_by_key(|b| b.0);
    assert_eq!(t, d);
    assert_eq!(s.tails().count(), 0);
}

#[test]
fn only_tails_from_a_block_on_are_dropped() {
    let mut s = SavedStates::new(4);
    s.store(&[1], Kind::Anchor, Some(BlockId(1))).unwrap();
    s.store(&[2], Kind::Anchor, None).unwrap();
    s.store(&[3], Kind::Anchor, Some(BlockId(7))).unwrap();
    s.store(&[4], Kind::Anchor, Some(BlockId(4))).unwrap();
    let mut d = s.drop_tails_from(BlockId(4));
    d.sort_by_key(|b| b.0);
    assert_eq!(d, vec![BlockId(4), BlockId(7)]);
    assert!(s.contains(&[1]) && s.contains(&[2]));
    assert!(!s.contains(&[3]) && !s.contains(&[4]));
    assert!(s.drop_tails_from(BlockId(4)).is_empty());
}

#[test]
fn spaced_saves_fill_at_most_half_the_slots_until_a_prompt_resumes_from_one() {
    let mut s = SavedStates::new(4);
    store(&mut s, &[9]);
    for p in 1..=6u32 {
        s.store(&[1, p], Kind::Spaced, None).unwrap();
    }
    // One free slot went to the third spaced save; after that they replace each other.
    assert!(s.contains(&[9]), "the chat's state stays");
    assert_eq!(
        s.slots.iter().flatten().filter(|e| e.spaced).count(),
        3,
        "free slots fill first"
    );
    assert!(s.contains(&[1, 6]) && s.contains(&[1, 5]) && !s.contains(&[1, 1]));
    // A hit makes a spaced save an anchor: the next spaced saves leave it.
    let hit = found(&mut s, &[1, 5, 0], 10, 1).unwrap().0;
    s.store(&[1, 7], Kind::Spaced, None).unwrap();
    s.store(&[1, 8], Kind::Spaced, None).unwrap();
    assert!(s.contains(&[1, 5]) && s.slots[hit].as_ref().is_some_and(|e| !e.spaced));
    assert!(s.contains(&[9]));
    // With one spaced save in two slots, the next replaces it; an anchor takes the least
    // recently used slot of any kind.
    let mut s = SavedStates::new(2);
    s.store(&[1], Kind::Spaced, None).unwrap();
    store(&mut s, &[2]);
    assert_eq!(s.store(&[3], Kind::Spaced, None).unwrap().slot, 0);
    assert_eq!(store(&mut s, &[4]), 1);
}

#[test]
fn save_points_are_the_branch_point_and_the_last_full_block() {
    let a = |v: &[usize]| v.iter().map(|&p| (p, Kind::Anchor)).collect::<Vec<_>>();
    // Nothing cached: only the end of the last full block.
    assert_eq!(save_points(530, 0, 0, 64, 0), a(&[512]));
    // KV matched 384 tokens but no state there: save at the branch point too.
    assert_eq!(save_points(530, 384, 0, 64, 0), a(&[384, 512]));
    // Resumed at 384: only what lies beyond.
    assert_eq!(save_points(530, 384, 384, 64, 0), a(&[512]));
    // Prompt shorter than a block: nothing to save.
    assert!(save_points(40, 0, 0, 64, 0).is_empty());
    // Whole prompt in full blocks and cached: the end is the branch point.
    assert_eq!(save_points(128, 128, 64, 64, 0), a(&[128]));
}

#[test]
fn interval_save_points_are_spaced_whole_blocks_before_the_last_full_block() {
    use Kind::{Anchor, Spaced};
    // Every 200 tokens, rounded up to 256 (blocks of 64).
    assert_eq!(
        save_points(1100, 0, 0, 64, 200),
        vec![
            (256, Spaced),
            (512, Spaced),
            (768, Spaced),
            (1024, Spaced),
            (1088, Anchor)
        ]
    );
    // A spaced point on the branch point stays an anchor; none at or before `resumed`.
    assert_eq!(
        save_points(1100, 512, 320, 64, 256),
        vec![(512, Anchor), (768, Spaced), (1024, Spaced), (1088, Anchor)]
    );
    // None at the last full block itself.
    assert_eq!(
        save_points(1024, 0, 0, 64, 512),
        vec![(512, Spaced), (1024, Anchor)]
    );
}

#[test]
fn prefix_len_of_a_slot() {
    let mut s = SavedStates::new(2);
    assert_eq!(s.prefix_len(0), None);
    let slot = store(&mut s, &[1, 2, 3]);
    assert_eq!(s.prefix_len(slot), Some(3));
    s.take(slot);
    assert_eq!(s.prefix_len(slot), None);
    assert_eq!(s.prefix_len(9), None);
}

#[test]
fn a_reply_whose_prompt_is_saved_goes_before_any_chats_last_state() {
    let mut s = SavedStates::new(4);
    let chat = |s: &mut SavedStates, t: u32| {
        s.store(&[t, 1], Kind::Anchor, None).unwrap();
        s.store(&[t, 1, 2], Kind::Reply { prompt_end: 2 }, None)
            .unwrap();
    };
    chat(&mut s, 1);
    chat(&mut s, 2);
    s.settle();
    // The older chat's reply goes, then the newer one's: both prompts stay.
    s.store(&[3, 1], Kind::Anchor, None).unwrap();
    assert!(!s.contains(&[1, 1, 2]) && s.contains(&[2, 1, 2]));
    s.store(&[3, 1, 2], Kind::Reply { prompt_end: 2 }, None)
        .unwrap();
    assert!(s.contains(&[1, 1]) && s.contains(&[2, 1]) && !s.contains(&[2, 1, 2]));
    // Three prompts and one reply; a reply without its prompt's state is a chat's last one.
    s.settle();
    s.store(&[4, 1, 2], Kind::Reply { prompt_end: 2 }, None)
        .unwrap();
    assert!(!s.contains(&[3, 1, 2]));
    s.store(&[5], Kind::Anchor, None).unwrap();
    assert!(!s.contains(&[1, 1]) && s.contains(&[4, 1, 2]));
}

#[test]
fn step_ends_near_a_long_prompts_end_are_saved() {
    let due = |at, ran| step_save_due(at, 54_750, 0, ran, 64);
    assert!(due(53_248, 4096) && due(49_152, 4096));
    assert!(!due(45_056, 4096), "more than two steps before the end");
    assert!(!due(53_250, 4096), "inside a block");
    assert!(!due(54_750, 1502), "the prompt's end has its own save");
    assert!(
        !step_save_due(1024, 1500, 0, 1024, 64),
        "little to read again"
    );
    // An edited end read from 28,672 in small steps leaves the older states their slots.
    for at in (28_672 + 512..30_642).step_by(512) {
        assert!(!step_save_due(at, 30_642, 28_672, 512, 64), "{at}");
    }
    assert!(step_save_due(28_672, 30_642, 24_576, 4096, 64));
}

#[test]
fn the_last_micro_chunk_starts_worth_it_are_saved() {
    let starts: Vec<usize> = (1..12).map(|k| k * 4096).collect();
    assert_eq!(inside_saves(&starts, 45_200, 0, 64), [36_864, 40_960]);
    assert_eq!(inside_saves(&starts, 45_506, 0, 64), [40_960, 45_056]);
    assert_eq!(inside_saves(&[1024, 2048], 3072, 0, 64), [2048]);
    // Inside a block (the prompt resumed inside one), or a prompt in one graph.
    assert!(inside_saves(&[4106, 8202], 12_000, 10, 64).is_empty());
    assert!(inside_saves(&[], 12_000, 0, 64).is_empty());
    // Resumed at 28,672: too little past it.
    let small: Vec<usize> = (1..4).map(|k| 28_672 + k * 512).collect();
    assert!(inside_saves(&small, 30_642, 28_672, 64).is_empty());
}

#[test]
fn step_saves_and_chats_leave_each_other_their_slots() {
    let mut s = SavedStates::with_steps(2, 2, 0);
    for p in 1..=3 {
        s.store(&[9, p], Kind::Step, None).unwrap();
    }
    // The chats' slots are free, the step ends still take only their own.
    assert!(!s.contains(&[9, 1]) && s.contains(&[9, 2]) && s.contains(&[9, 3]));
    for p in 1..=3 {
        store(&mut s, &[p]);
    }
    assert!(!s.contains(&[1]) && s.contains(&[2]) && s.contains(&[3]));
    assert!(s.contains(&[9, 2]) && s.contains(&[9, 3]));
    assert_eq!(SavedStates::new(2).store(&[1], Kind::Step, None), None);
}

#[test]
fn a_messages_start_has_a_slot_of_its_own() {
    let mut s = SavedStates::with_steps(2, 2, 1);
    assert!(s.saves_steps() && s.saves_messages());
    for p in 1..=2 {
        store(&mut s, &[p]);
        s.store(&[9, p], Kind::Step, None).unwrap();
    }
    // Other prompts' message starts replace each other, never a chat's or a step's state.
    for p in 1..=3 {
        assert_eq!(s.store(&[8, p], Kind::Message, None).unwrap().slot, 4);
    }
    assert!(s.contains(&[8, 3]) && !s.contains(&[8, 2]));
    for p in [&[1][..], &[2], &[9, 1], &[9, 2]] {
        assert!(s.contains(p), "{p:?}");
    }
    // Nor do they take its slot.
    for p in 3..=6 {
        store(&mut s, &[p]);
        s.store(&[9, p], Kind::Step, None).unwrap();
    }
    assert!(s.contains(&[8, 3]));
    let mut s = SavedStates::with_steps(2, 2, 0);
    assert!(!s.saves_messages());
    assert_eq!(s.store(&[1], Kind::Message, None), None);
}

#[test]
fn the_last_step_end_before_a_message_is_saved() {
    let due = |at, message, resumed| message_save_due(at, message, resumed, 512, 64);
    assert!(due(7680, 8010, 0) && due(8000, 8000, 0));
    assert!(
        !due(7168, 8010, 0),
        "the next step ends before the message too"
    );
    assert!(!due(8192, 8010, 0), "inside the message");
    assert!(!due(7700, 8010, 0), "inside a block");
    assert!(!due(7680, 8010, 7000), "little to read again");
    assert!(!due(512, 0, 0), "no message");
    let starts: Vec<usize> = (1..16).map(|k| k * 512).collect();
    let inside = |message, resumed| message_save_inside(&starts, message, resumed, 64);
    assert_eq!(inside(8010, 0), Some(7680));
    assert_eq!(inside(7680, 0), Some(7680));
    assert_eq!(inside(8010, 6000), None);
    assert_eq!(inside(1500, 0), None);
    assert_eq!(message_save_inside(&[2090, 2602], 3000, 0, 64), None);
}

#[test]
fn a_reply_already_resumed_from_goes_first() {
    let mut s = SavedStates::new(3);
    store(&mut s, &[1]);
    let tail = s
        .store(&[2, 3], Kind::Reply { prompt_end: 1 }, Some(BlockId(4)))
        .unwrap()
        .slot;
    store(&mut s, &[5]);
    // Resumed from twice; the last used of all, and still the one to go.
    for next in [&[2, 3, 6], &[2, 3, 7]] {
        assert_eq!(s.find(next, 9, 1).unwrap().tail, Some(BlockId(4)));
        s.spend(tail);
    }
    let st = s.store(&[8], Kind::Anchor, None).unwrap();
    assert_eq!((st.slot, st.dropped), (tail, Some(BlockId(4))));
    assert!(s.contains(&[1]) && s.contains(&[5]));
}

#[test]
fn a_slot_taken_again_is_no_longer_the_first_entrys() {
    let mut s = SavedStates::new(1);
    let a = s.store(&[1], Kind::Anchor, None).unwrap();
    assert!(s.holds(a.slot, a.id));
    let b = s.store(&[2], Kind::Anchor, None).unwrap();
    assert_eq!(a.slot, b.slot);
    assert!(!s.holds(a.slot, a.id) && s.holds(b.slot, b.id));
    s.take(b.slot);
    assert!(!s.holds(b.slot, b.id) && !s.holds(9, b.id));
}

#[test]
fn replies_of_one_step_leave_each_other_their_slots() {
    let mut s = SavedStates::new(4);
    for t in 1..=4 {
        store(&mut s, &[t]);
    }
    s.settle();
    // Two chats end in one step with every slot taken: the oldest two go, not each other's.
    let reply = Kind::Reply { prompt_end: 1 };
    let a = s.store(&[3, 0], reply, None).unwrap();
    let b = s.store(&[4, 0], reply, None).unwrap();
    assert!(s.holds(a.slot, a.id) && s.holds(b.slot, b.id));
    assert!(!s.contains(&[1]) && !s.contains(&[2]));
    // In a later step they are spare again.
    s.settle();
    store(&mut s, &[5]);
    assert!(!s.contains(&[3, 0]) && s.contains(&[3]));
}

#[test]
fn a_failed_step_leaves_no_entry_without_its_state() {
    let mut s = SavedStates::new(3);
    store(&mut s, &[1]);
    s.settle();
    store(&mut s, &[2]);
    s.store(&[3, 4], Kind::Reply { prompt_end: 1 }, Some(BlockId(6)))
        .unwrap();
    assert_eq!(s.drop_pending(), vec![BlockId(6)]);
    assert!(s.contains(&[1]) && !s.contains(&[2]) && !s.contains(&[3, 4]));
    assert!(s.drop_pending().is_empty());
}

/// #649: a point every 4,096 tokens over micro-chunks of 3,072: each at the nearest start.
#[test]
fn spaced_saves_move_to_the_nearest_micro_chunk_start() {
    let starts: Vec<usize> = (1..39).map(|k| k * 3072).collect();
    let points: Vec<usize> = (1..=29).map(|k| k * 4096).collect();
    let at = spaced_saves(&points, &starts, 64);
    // 4096 -> 3072, 8192 -> 9216, 12288 is a start itself, and so on.
    assert_eq!(at[..6], [3072, 9216, 12288, 15360, 21504, 24576]);
    assert_eq!(at.len(), points.len());
    // The last point (118,784) is past the last start: that one, 2,048 before it.
    assert_eq!(at.last(), starts.last());
    for (p, s) in points.iter().zip(&at).take(28) {
        assert!(starts.contains(s) && s.abs_diff(*p) <= 1536);
    }
}

#[test]
fn spaced_saves_take_each_start_once_and_only_whole_blocks() {
    // An interval under the micro-chunk: one state per start.
    let points: Vec<usize> = (1..10).map(|k| k * 1024).collect();
    assert_eq!(spaced_saves(&points, &[3072, 6144], 64), [3072, 6144]);
    // As near to both: the earlier.
    assert_eq!(spaced_saves(&[4608], &[3072, 6144], 64), [3072]);
    // A prompt resumed inside a block has no start at a whole one: nothing, and no cut.
    assert!(spaced_saves(&points, &[3172, 6244], 64).is_empty());
    assert!(spaced_saves(&points, &[], 64).is_empty());
}

#[test]
fn forget_drops_a_sequences_states_past_what_stays_cached() {
    let mut s = SavedStates::new(5);
    s.store(&[1, 2], Kind::Anchor, None).unwrap();
    s.store(&[1, 2, 3], Kind::Anchor, Some(BlockId(3))).unwrap();
    s.store(&[1, 2, 3, 4], Kind::Anchor, None).unwrap();
    s.store(&[1, 2, 9], Kind::Anchor, Some(BlockId(9))).unwrap();
    assert_eq!(s.forget(&[1, 2, 3, 4, 5], 2), vec![BlockId(3)]);
    assert!(s.contains(&[1, 2]) && s.contains(&[1, 2, 9]));
    assert!(!s.contains(&[1, 2, 3]) && !s.contains(&[1, 2, 3, 4]));
    assert!(s.forget(&[1, 2], 0).is_empty());
    assert!(!s.contains(&[1, 2]));
}

#[test]
fn a_tail_block_that_moved_is_found_where_it_went() {
    let mut s = SavedStates::new(2);
    s.store(&[1], Kind::Anchor, Some(BlockId(1))).unwrap();
    s.store(&[2], Kind::Anchor, Some(BlockId(2))).unwrap();
    s.rename_tails(&[(BlockId(1), BlockId(9))].into());
    let mut t: Vec<_> = s.tails().map(|b| b.0).collect();
    t.sort();
    assert_eq!(t, [2, 9]);
}
