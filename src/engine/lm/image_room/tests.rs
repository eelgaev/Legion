use super::super::{KvRing, LAZY_CHUNK_BLOCKS, ring_hold, ring_image, spill_needed, tp_margin};
use super::*;
use crate::model::core::KV_BLOCK;

const MIB: usize = 1 << 20;
const ROUND: usize = LAZY_CHUNK_BLOCKS;
/// Gemma 4 31B over two 16 GB GPUs, 4 sequences of 262,144 tokens, per GPU. Measured: the step
/// buffers, the tower's largest scratch, the KV cache's bytes per token, the rings' per
/// position (2,500 MiB for 4 x 1,600), 5,497 MiB free beside the weights and the tower. From the
/// 45,056 tokens of history a text-only load kept: what is free without the tower.
const FREE: usize = 5800 * MIB;
const COMPUTE: usize = 982 * MIB;
const TOWER: usize = FREE - 5497 * MIB;
const SCRATCH: usize = 552 * MIB;
const TOKEN: usize = 40 << 10;
const RING_POSITION: usize = 2500 * MIB / (4 * 1600);
const LOAD_RESERVE: usize = 2048 * MIB;
const SLOT: usize = 4160;

/// The shared history in VRAM (tokens) with images of up to `image` tokens (0: text only).
fn history(image: usize) -> usize {
    let lean = lean(true, image > 0, image);
    let ring = KvRing::for_window(1024, ring_hold(512, 3, ring_image(1024, image, lean)), 4);
    let rings = ring.sets * ring.positions() * RING_POSITION;
    let tower = if image > 0 && !lean { TOWER } else { 0 };
    let scratch = if image > 0 { SCRATCH } else { 0 };
    let free = FREE - tower;
    // Neither state spills beside the load's reserve.
    let state = (2 * rings, 2 * rings);
    assert!(!spill_needed(state, 2 * free, LOAD_RESERVE, 2, true));
    let room = (free - rings)
        .saturating_sub(COMPUTE + tp_margin(1024) + scratch_held(lean, scratch))
        / (TOKEN * KV_BLOCK);
    let (own, lend) = slot_share(room, 4, SLOT, ROUND, false, true);
    assert_eq!(own, 0);
    lend * KV_BLOCK
}

/// #1488: with a tower and no image in use, the chats' history keeps the VRAM it has without
/// one (within 10%): not the rings, the tower's matrices or its scratch come out of it.
#[test]
fn a_tower_leaves_the_history_in_vram() {
    let (text, images) = (history(0), history(1120));
    assert_eq!(text, 45_056);
    assert!(images * 10 >= text * 9, "{images} of {text}");
    // What images took before: rings for the window and the image, and the matrices, left
    // less than the load's reserve.
    let rings = KvRing::for_window(1024, ring_hold(512, 3, ring_image(1024, 1120, false)), 4);
    let state = 2 * rings.sets * rings.positions() * RING_POSITION;
    let free = 2 * (FREE - TOWER);
    assert!(spill_needed((state, state), free, LOAD_RESERVE, 2, true));
}

#[test]
fn only_local_tensor_parallel_images_that_run_whole_are_lean() {
    assert!(lean(true, true, 1120));
    assert!(!lean(false, true, 1120) && !lean(true, false, 1120) && !lean(true, true, 0));
    assert_eq!((scratch_held(true, 7), scratch_held(false, 7)), (0, 7));
}

/// A state that spilled beside the load's reserve and fits beside the measured buffers shares
/// what is left; only one still in host memory leaves the history none.
#[test]
fn a_spill_with_room_left_is_no_cliff() {
    assert!(rings_fit(ROUND, ROUND) && !rings_fit(ROUND - 1, ROUND));
    let share = |device, spilled| slot_share(device, 4, SLOT, ROUND, spilled, true);
    for chunks in 1..12 {
        assert_eq!(share(chunks * ROUND + 5, false), (0, chunks * ROUND));
    }
    assert_eq!(share(ROUND - 1, false), (0, 0));
    assert_eq!(share(3 * ROUND, true), (0, 0));
    // All of them fit: each its own, nothing shared. No sharing: a fixed part each.
    assert_eq!(share(4 * SLOT, false), (SLOT, 0));
    let own = slot_share(9 * ROUND, 4, SLOT, ROUND, false, false);
    assert_eq!(own, (2 * ROUND, 0));
}

#[test]
fn an_image_deep_in_a_chat_takes_chunks_once() {
    let line = ImageLine::through((16_384, 200 * MIB), (32_768, 300 * MIB));
    assert_eq!(line.bytes(16_384), 200 * MIB);
    assert_eq!(line.bytes(65_536), 500 * MIB);
    assert_eq!(ImageLine::through((2048, 9), (2048, 9)).bytes(2048), 9);
    let mut room = StepRoom {
        compute: 982 * MIB,
        mixed: 365 * MIB,
        image: Some(line),
        given: 0,
    };
    let chunk = 160 * MIB;
    // Within the planned buffer: nothing.
    assert_eq!(room.extra(&[32_768], false), 0);
    assert_eq!(room.extra(&[], true), 0);
    let extra = room.extra(&[65_536], false);
    assert_eq!(extra, 135 * MIB);
    assert_eq!(room.chunks(extra, chunk), 1);
    room.given += chunk;
    assert_eq!(room.chunks(extra, chunk), 0);
    // Beside another prompt's chunk both buffers count; two images both.
    assert_eq!(room.extra(&[65_536], true), 500 * MIB);
    assert_eq!(room.extra(&[65_536, 65_536], false), 635 * MIB);
    // The tower leaves what the steps have not taken yet, the chunks given up among it.
    assert_eq!(room.left(400 * MIB), 742 * MIB);
    assert_eq!(room.left(2000 * MIB), 0);
    room.image = None;
    assert_eq!(room.extra(&[262_144], true), 0);
}
