use super::Place;
use crate::ggml::pool_room::GROWTH_ROOM_MIN;

const MIB: usize = 1 << 20;
const TOTAL: usize = 552 * MIB;
const SCORES: usize = 124 * MIB;

#[test]
fn vram_while_the_scratch_leaves_the_steps_their_room() {
    let first = |free| Place::first(TOTAL, SCORES, Some(free));
    assert_eq!(first(16 << 30), Place::Vram);
    assert_eq!(first(TOTAL + GROWTH_ROOM_MIN), Place::Vram);
    assert_eq!(first(TOTAL + GROWTH_ROOM_MIN - 1), Place::Scores);
    assert_eq!(first(SCORES + GROWTH_ROOM_MIN), Place::Scores);
    assert_eq!(first(SCORES + GROWTH_ROOM_MIN - 1), Place::Host);
    assert_eq!(first(0), Place::Host);
}

#[test]
fn unknown_free_memory_tries_vram() {
    assert_eq!(Place::first(TOTAL, SCORES, None), Place::Vram);
}

#[test]
fn a_failed_allocation_moves_on_to_host_memory_and_ends_there() {
    let mut place = Place::Vram;
    let mut vram = vec![place.vram_bytes(TOTAL, SCORES)];
    while let Some(next) = place.next() {
        place = next;
        vram.push(place.vram_bytes(TOTAL, SCORES));
    }
    assert_eq!(place, Place::Host);
    assert_eq!(vram, [TOTAL, SCORES, 0]);
}
