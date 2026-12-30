use super::{Kind, StepRoom, missing, next_dropped};

const MIB: usize = 1 << 20;

#[test]
fn a_buffer_misses_what_neither_free_vram_nor_the_old_buffer_gives() {
    let short = |need, reuse, free| missing(need * MIB, reuse * MIB, free * MIB, 64 * MIB) / MIB;
    assert_eq!(short(300, 0, 400), 0);
    assert_eq!(short(300, 0, 300), 64);
    // The buffer it takes over is freed for it.
    assert_eq!(short(300, 280, 84), 0);
    assert_eq!(short(300, 280, 80), 4);
    // It fits the old one: only the pool's room counts.
    assert_eq!(short(300, 400, 64), 0);
    assert_eq!(short(300, 400, 20), 44);
}

#[test]
fn a_graph_is_planned_unless_twice_its_kind_fits() {
    let mut r = StepRoom {
        longest: 100_000,
        ..Default::default()
    };
    assert!(!r.surely_fits(Kind::Prompt, 512, usize::MAX, 0));
    r.note(Kind::Prompt, 300 * MIB, 512);
    r.note(Kind::Verify, 5 * MIB, 3);
    assert!(r.surely_fits(Kind::Prompt, 512, 664 * MIB, 64 * MIB));
    assert!(!r.surely_fits(Kind::Prompt, 512, 663 * MIB, 64 * MIB));
    // The writing steps of a full GPU stay cheap.
    assert!(r.surely_fits(Kind::Verify, 3, 74 * MIB, 64 * MIB));
    assert!(!r.surely_fits(Kind::Decode, 1, 74 * MIB, 64 * MIB));
}

/// Two L40S: 282 MiB at 123K tokens, 189 for 309 tokens at 520K, then 1,245 for 512 at 521K.
#[test]
fn a_planned_buffer_speaks_for_no_bigger_step_and_no_longer_chat() {
    let mut r = StepRoom {
        longest: 123_000,
        ..Default::default()
    };
    let free = 1_100 * MIB;
    r.note(Kind::Prompt, 282 * MIB, 512);
    assert!(r.surely_fits(Kind::Prompt, 512, free, 64 * MIB));
    r.longest = 520_000;
    assert!(!r.surely_fits(Kind::Prompt, 309, free, 64 * MIB));
    r.note(Kind::Prompt, 189 * MIB, 309);
    assert!(r.surely_fits(Kind::Prompt, 309, free, 64 * MIB));
    assert!(!r.surely_fits(Kind::Prompt, 512, free, 64 * MIB));
    r.note(Kind::Prompt, 1_245 * MIB, 512);
    assert!(!r.surely_fits(Kind::Prompt, 512, free, 64 * MIB));
    // A short chat after it is planned for itself again.
    r.longest = 1_000;
    r.note(Kind::Prompt, 100 * MIB, 512);
    assert!(r.surely_fits(Kind::Prompt, 512, free, 64 * MIB));
}

#[test]
fn the_cache_has_its_vram_back_once_the_chats_are_half_as_long() {
    let mut r = StepRoom {
        longest: 1_000,
        ..Default::default()
    };
    assert!(!r.short_again());
    r.given_at = 500_000;
    assert!(r.short_again());
    r.longest = 250_000;
    assert!(!r.short_again());
    // Between two turns no chat runs.
    r.longest = 0;
    assert!(!r.short_again());
}

/// Three chats of 300K, 3K and 2K tokens writing in groups: the long one ends and the groups go
/// on without a whole step between.
#[test]
fn every_round_of_the_groups_says_whether_the_cache_waits() {
    let mut r = StepRoom::default();
    assert!(!r.reach(300_000, 0));
    r.given_at = 300_000;
    assert!(!r.reach(300_001, 40));
    assert!(r.reach(3_000, 40));
    // Asked again before the cache has it back.
    assert!(r.reach(3_000, 40));
    // Not all of it came back: not every round tries again.
    r.given_at = 3_000;
    assert!(!r.reach(3_001, 10));
    r.given_at = 0;
    assert!(!r.reach(3_002, 0));
    // An image being read has VRAM of the cache: `take_image_room` gives that back.
    (r.given_at, r.image) = (300_000, Some(0));
    assert!(!r.reach(3_003, 40));
}

/// A refill without room for some slots counts as given at the length of the chat before.
#[test]
fn slots_a_refill_left_out_are_taken_back_too() {
    let mut r = StepRoom::default();
    assert!(!r.reach(400_000, 0));
    assert!(!r.reach(400_100, 12));
    assert_eq!(r.given_at, 400_100);
    assert!(r.reach(1_000, 12));
}

/// Not all slots came back after a long chat; a second long chat costs some more. They are taken
/// back when it ends, and not again while no more are missing.
#[test]
fn a_second_long_chats_slots_are_taken_back_too() {
    let mut r = StepRoom::default();
    assert!(!r.reach(400_000, 60));
    assert!(r.reach(1_000, 60));
    // 40 are left (`chats_reach`).
    (r.given_at, r.without) = (1_000, 40);
    assert!(!r.reach(1_100, 40));
    assert!(!r.reach(400_000, 40));
    assert!(!r.reach(400_100, 55));
    assert!(r.reach(1_000, 55));
    // All came back, then the next long prompt's refill leaves fewer out than before.
    (r.given_at, r.without) = (0, 0);
    assert!(!r.reach(400_000, 30));
    assert!(r.reach(1_000, 30));
    // 30 are left: no more missing, no more tries.
    (r.given_at, r.without) = (1_000, 30);
    assert!(!r.reach(1_100, 30));
    assert!(!r.reach(900, 30));
}

#[test]
fn the_graph_whose_rows_are_read_is_not_dropped() {
    let (prompt, verify, read) = ((false, false), (true, false), (false, true));
    assert_eq!(next_dropped([verify, prompt, prompt]), Some(1));
    // The prompt step just run, and one built ahead behind it.
    assert_eq!(next_dropped([prompt, read, prompt]), Some(0));
    assert_eq!(next_dropped([read, prompt]), Some(1));
    assert_eq!(next_dropped([verify, read]), None);
    assert_eq!(next_dropped([]), None);
}

/// Two L40S with 700 MiB free and 1.2 GiB the steps had not taken yet: the slots an image had
/// stayed out, and were tried again four times a second.
#[test]
fn the_cache_has_an_images_vram_back_on_a_gpu_fuller_than_planned() {
    let mut r = StepRoom {
        image: Some(700 * MIB),
        ..Default::default()
    };
    assert_eq!(r.image_back(1_412 * MIB, 1_228 * MIB), Some(700 * MIB));
    // Never less than the steps need where that was free.
    r.image = Some(1_500 * MIB);
    assert_eq!(r.image_back(2_034 * MIB, 1_228 * MIB), Some(1_228 * MIB));
    // Not all came back: only once more is free again.
    r.image_tried = Some(900 * MIB);
    assert_eq!(r.image_back(900 * MIB, 1_228 * MIB), None);
    assert_eq!(r.image_back(964 * MIB, 1_228 * MIB), Some(1_228 * MIB));
}
