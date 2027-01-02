use super::super::{
    KvRing, LAZY_CHUNK_BLOCKS, reads_window_early, ring_hold, ring_image, spill_needed, tp_margin,
};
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

/// The shared history in VRAM (tokens) with images of up to `image` tokens (0: text only), the
/// tower as `mode` keeps it.
fn history(image: usize, mode: MmprojMode) -> usize {
    let lean = lean(true, image > 0 && mode.on_gpu(), image, mode);
    // `--tp 2` under `--attention auto`: paged for one GPU.
    let early = reads_window_early(true, true, false);
    let ring = KvRing::for_window(1024, ring_hold(512, 3, ring_image(1024, image, early)), 4);
    let rings = ring.sets * ring.positions() * RING_POSITION;
    let tower = if image > 0 { mode.held(TOWER) } else { 0 };
    let scratch = if image > 0 && mode.on_gpu() {
        SCRATCH
    } else {
        0
    };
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
    let text = history(0, MmprojMode::Swap);
    assert_eq!(text, 45_056);
    for mode in [MmprojMode::Swap, MmprojMode::Ram, MmprojMode::Cpu] {
        let images = history(1120, mode);
        assert!(images * 10 >= text * 9, "{mode:?}: {images} of {text}");
    }
    // What images took before: rings for the window and the image, and the matrices, left
    // less than the load's reserve.
    let rings = KvRing::for_window(1024, ring_hold(512, 3, ring_image(1024, 1120, false)), 4);
    let state = 2 * rings.sets * rings.positions() * RING_POSITION;
    let free = 2 * (FREE - TOWER);
    assert!(spill_needed((state, state), free, LOAD_RESERVE, 2, true));
}

#[test]
fn only_local_tensor_parallel_images_that_run_whole_are_lean() {
    let ram = |tp, early, image| lean(tp, early, image, MmprojMode::Ram);
    assert!(ram(true, true, 1120) && lean(true, true, 1120, MmprojMode::Swap));
    assert!(!ram(false, true, 1120) && !ram(true, false, 1120) && !ram(true, true, 0));
    assert!(!lean(true, true, 1120, MmprojMode::Vram));
    assert_eq!((scratch_held(true, 7), scratch_held(false, 7)), (0, 7));
}

/// Only a pair's Pixtral tower (NemoChonk's) in `ram` leaves its room to the expert cache;
/// Flash-Next's (Qwen3-VL's tower, the same flags) and every other keeps it.
#[test]
fn only_a_pairs_pixtral_tower_leaves_its_scratch_to_the_experts() {
    let pixtral = Some(Projector::Pixtral);
    assert_eq!(cache_scratch(true, pixtral, MmprojMode::Ram, 7), 0);
    assert_eq!(cache_scratch(false, pixtral, MmprojMode::Ram, 7), 7);
    for mode in [MmprojMode::Swap, MmprojMode::Vram] {
        assert_eq!(cache_scratch(true, pixtral, mode, 7), 7);
    }
    for tower in [Projector::Qwen3vl, Projector::Gemma4v, Projector::Glm5v] {
        assert_eq!(cache_scratch(true, Some(tower), MmprojMode::Ram, 7), 7);
    }
    assert_eq!(cache_scratch(true, None, MmprojMode::Ram, 0), 0);
}

/// An image waits for the worker's answer, not longer than its patience, and only an order that
/// asked for memory is taken back.
#[test]
fn an_image_asks_at_the_desk_and_gives_back() {
    let desk = Desk::default();
    desk.give_back();
    assert_eq!(desk.order(), None);
    // No worker: the image goes on, the order stands.
    assert!(!desk.ask_within(5 * MIB, 0, Duration::from_millis(1)));
    assert_eq!(desk.order(), Some((5 * MIB, 1)));
    std::thread::scope(|s| {
        let asks = s.spawn(|| desk.ask_within(7 * MIB, 0, Duration::from_secs(60)));
        let n = loop {
            match desk.order() {
                Some((want, n)) if want == 7 * MIB => break n,
                _ => std::thread::yield_now(),
            }
        };
        desk.done(n);
        assert!(asks.join().unwrap());
    });
    assert_eq!(desk.order(), None);
    desk.give_back();
    assert_eq!(desk.order(), Some((0, 3)));
    desk.done(3);
    desk.give_back();
    assert_eq!(desk.order(), None);
}

/// The history lends whole chunks for what is short, and has back what fits beside the room
/// the steps keep.
#[test]
fn chunks_lent_to_an_image_come_back() {
    let chunk = 160 * MIB;
    assert_eq!(chunks_for(500 * MIB, 600 * MIB, chunk), 0);
    assert_eq!(chunks_for(600 * MIB, 100 * MIB, chunk), 4);
    let steps = 100 * MIB;
    let kept = steps + GROWTH_ROOM_MIN;
    assert_eq!(chunks_back(4, kept + 4 * chunk, steps, chunk), 4);
    assert_eq!(chunks_back(4, kept + 2 * chunk, steps, chunk), 2);
    assert_eq!(chunks_back(4, 0, steps, chunk), 0);
    assert_eq!(chunks_back(1, 1 << 40, steps, chunk), 1);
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

/// Step buffers an image grew go after it, also when free VRAM was enough and the history gave
/// nothing up; an image that fitted in the text's buffers leaves them alone.
#[test]
fn an_image_leaves_no_step_buffer_behind() {
    assert!(drops_steps(Some(180 * MIB), 420 * MIB, 0));
    assert!(drops_steps(Some(420 * MIB), 420 * MIB, 640 * MIB));
    assert!(!drops_steps(Some(420 * MIB), 420 * MIB, 0));
    assert!(!drops_steps(None, 420 * MIB, 0));
}

/// The tower in VRAM and less than a chunk left: the load goes on with the history in host
/// memory, never without a host tier, and never where no image takes the room.
#[test]
fn a_tower_in_vram_starts_without_history_there() {
    assert_eq!(slot_share(ROUND - 1, 4, SLOT, ROUND, false, true), (0, 0));
    assert!(host_only(true, false, 1120) && host_only(true, true, 0));
    assert!(!host_only(false, false, 1120) && !host_only(false, true, 1120));
    assert!(!host_only(true, false, 0));
}

/// LEG-1551: q4_0 rings of 16 chats fit beside the load's reserve and leave too little for a part
/// of VRAM for each chat: the history goes to the host tier, as with F16, whose rings spilled at
/// the load, and the server starts.
#[test]
fn small_rings_that_leave_no_room_spill_late() {
    let share = |room, shares| slot_share(room, 16, SLOT, ROUND, false, shares);
    assert!(spills_late(true, 0, 0, share(0, false)));
    // Room for a few chunks, not one for each, and nothing can be shared.
    assert!(spills_late(true, 0, 3 * ROUND, share(3 * ROUND, false)));
    // Shared, or a part for each: the rings stay.
    assert!(!spills_late(true, 0, 3 * ROUND, share(3 * ROUND, true)));
    assert!(!spills_late(true, 0, 16 * ROUND, share(16 * ROUND, false)));
    // No host tier: the load stops with its error. Images took the room, not the steps: as it was.
    assert!(!spills_late(false, 0, 0, (0, 0)));
    assert!(!spills_late(true, 1120, ROUND - 1, (0, 0)));
    assert!(spills_late(true, 1120, 0, (0, 0)));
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
        copies: None,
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
    // An image being read leaves the pool of a big step its growth too.
    assert_eq!(room.kept(400 * MIB, 1), 742 * MIB);
    let more = 256 * MIB - GROWTH_ROOM_MIN;
    assert_eq!(room.kept(400 * MIB, 4096), 742 * MIB + more);
    // The image's step over and its buffer gone, all of it goes back where the plan's buffers
    // still fit beside it, else what does.
    room.given = 3 * chunk;
    let kept = (982 - 81) * MIB + GROWTH_ROOM_MIN;
    let back = |free| room.back(free, 81 * MIB, 1, chunk);
    assert_eq!(back(kept + 3 * chunk), 3);
    assert_eq!(back(kept + 3 * chunk - 1), 2);
    assert_eq!(back(kept - 1), 0);
    room.image = None;
    assert_eq!(room.extra(&[262_144], true), 0);
}

/// History that found no room when the images were done is tried again later, without another
/// image, never while one is read.
#[test]
fn history_short_of_memory_is_tried_again() {
    let ago = |ms| Some(Duration::from_millis(ms));
    assert!(tries_again(3, true, None) && tries_again(3, true, Some(RETRY)));
    assert!(!tries_again(3, true, ago(10)) && !tries_again(3, false, None));
    assert!(!tries_again(0, true, None));
    let desk = Desk::default();
    assert!(desk.idle());
    desk.ask_within(MIB, 0, Duration::ZERO);
    assert!(!desk.idle());
    desk.done(1);
    assert!(!desk.idle(), "the image is being read");
    desk.give_back();
    assert!(!desk.idle(), "the worker has not answered");
    desk.done(2);
    assert!(desk.idle());
}

/// An image's step never takes room the context needs: a server whose text fits starts.
#[test]
fn an_image_never_keeps_a_text_server_from_starting() {
    let (compute, kv) = (900 * MIB, 3000 * MIB);
    assert_eq!(image_held(700 * MIB, 4600 * MIB, compute, kv), 700 * MIB);
    assert_eq!(image_held(700 * MIB, 4000 * MIB, compute, kv), 100 * MIB);
    assert_eq!(image_held(700 * MIB, 3800 * MIB, compute, kv), 0);
    // Slots: the room is held where every slot fits beside it.
    let slots =
        |with, without, shares, tiered| slots_beside_image((with, without), 100, shares, tiered);
    assert_eq!(slots(100, 120, false, false), (100, true));
    assert_eq!(slots(90, 110, true, true), (110, false));
    assert_eq!(slots(90, 110, false, false), (110, false));
    assert_eq!(slots(90, 110, false, true), (90, true));
}

/// #1409: Gemma 4 31B over two 16 GB GPUs at 262,144 tokens: the planned step buffers hold a copy
/// of 88,384 tokens; longer spans borrow, and what was not given shortens the copy.
#[test]
fn a_long_prompt_borrows_for_its_copies_and_no_more() {
    let line = |at: usize, per: usize| ImageLine::through((0, at), (262_144, at + per * 262_144));
    // 4.4 KiB of keys and values and 1 KiB of masks per token, 300 MiB beside them.
    let (upto, per) = (88_384, 4506 + 1024);
    let room = CopyRoom {
        with: [Some(line(300 * MIB, per)), None, None, None],
        planned: [300 * MIB + per * upto, 90 * MIB, 40 * MIB, 0],
        upto,
    };
    assert_eq!((room.extra(33_000), room.extra(upto)), (0, 0));
    let extra = room.extra(130_048);
    assert!(extra.abs_diff(per * (130_048 - upto)) < 1024);
    assert_eq!(room.reach(130_048, extra, 256), 130_048);
    assert_eq!(room.reach(130_048, 0, 256), upto);
    let half = room.reach(130_048, extra / 2, 256);
    assert!(room.extra(half) <= extra / 2 && room.extra(half + 256) > extra / 2);
    // Two chunks of the shared history for 130K, six for the whole context.
    let steps = StepRoom {
        compute: COMPUTE,
        mixed: 500 * MIB,
        image: None,
        copies: Some(room),
        given: 0,
    };
    let chunk = LAZY_CHUNK_BLOCKS * KV_BLOCK * TOKEN;
    assert_eq!(steps.chunks(extra, chunk), 2);
    assert_eq!(steps.chunks(room.extra(262_144), chunk), 6);
}

/// #1489: beside an expert cache that kept nothing for images, an image leaves the steps what
/// they have not taken yet; while the cache is lent, the long step's buffer and its reserve.
#[test]
fn an_image_leaves_the_steps_beside_the_expert_cache_their_room() {
    let steps = CacheSteps {
        planned: 10,
        lent: 40,
    };
    assert_eq!((steps.left(false, 0), steps.left(false, 4)), (10, 6));
    assert_eq!((steps.left(false, 10), steps.left(false, 30)), (0, 0));
    assert_eq!((steps.left(true, 4), steps.left(true, 30)), (36, 10));
    let small = CacheSteps { lent: 0, ..steps };
    assert_eq!(small.left(true, 4), 6);
}

/// #1523: chunks owed to the history wait for what the steps, the load's margins and spilled
/// step buffers need first.
#[test]
fn owed_chunks_come_after_the_steps() {
    let k = Keeps {
        steps: 300 * MIB,
        load: 0,
        spilled: (0, 0),
    };
    assert_eq!(k.most(), 300 * MIB);
    assert_eq!(
        Keeps {
            load: 800 * MIB,
            ..k
        }
        .most(),
        800 * MIB
    );
    // A spilled 100 MiB buffer goes back to VRAM first, with the room it asks beside it.
    let spilled = Keeps {
        spilled: (100 * MIB, 16),
        ..k
    };
    assert_eq!(spilled.most(), 100 * MIB + BACK_TO_VRAM_ROOM);
    // Whatever the chunks leave brings it back, a step past 4,096 tokens too.
    for tokens in [16, 4096, 8192, 1 << 20] {
        let k = Keeps {
            spilled: (500 * MIB, tokens),
            ..k
        };
        let (free, chunk) = (2048 * MIB, 2 * MIB);
        let left = free - chunks_back(usize::MAX, free, k.most(), chunk) * chunk;
        assert!(
            crate::ggml::pool_room::goes_back(left, 500 * MIB, tokens),
            "{tokens}"
        );
    }
}

/// #1523: file cache that goes while the model loads leaves its memory to the chats too.
#[test]
fn slots_that_share_nothing_are_owed_the_cache_the_fit_saw() {
    assert_eq!(cache_owed(1800 * MIB, 0, 0), 1800 * MIB);
    assert_eq!(cache_owed(1800 * MIB, 1900 * MIB, 0), 1900 * MIB);
    // Slots that share took what went at the end of the load.
    assert_eq!(cache_owed(1800 * MIB, 300 * MIB, 64), 300 * MIB);
    assert_eq!(cache_owed(0, 0, 0), 0);
}

/// An image beside a long prompt's step waited 5 s, was then read from host memory and slowed the
/// step until the GPU pair gave up (#1527).
#[test]
fn an_image_waits_out_a_long_step_where_the_expert_cache_gives_the_vram() {
    assert!(PATIENCE_CACHED > 4 * PATIENCE);
    let desk = Desk::new(true);
    assert!(desk.cached && !Desk::new(false).cached && !desk.is_clear());
    std::thread::scope(|s| {
        let image = s.spawn(|| (desk.ask(7, 3), desk.is_clear()));
        let (want, n) = loop {
            if let Some(o) = desk.order() {
                break o;
            }
            std::thread::yield_now();
        };
        assert_eq!(want, 7);
        // The steps' share now, not the one it counted.
        assert_eq!(desk.want_beside(want, 10), 14);
        // The worker runs no step until it is read.
        desk.clear(true);
        desk.done(n);
        assert_eq!(image.join().unwrap(), (true, true));
    });
    desk.clear(false);
    assert!(!desk.is_clear());
}

/// An image whose patience ended is read while its order still stands: who waits for the tower
/// waits for it, and not for one that still asks (the worker answers that one).
#[test]
fn an_image_that_gave_up_waiting_is_read() {
    let desk = Desk::new(true);
    assert!(!desk.asks());
    assert!(!desk.ask_within(5, 0, Duration::from_millis(1)));
    assert!(desk.order().is_some() && !desk.asks());
    std::thread::scope(|s| {
        let image = s.spawn(|| desk.ask(7, 0));
        while !desk.asks() {
            std::thread::yield_now();
        }
        desk.set_prompt_waits(true);
        desk.done(2);
        assert!(!desk.asks(), "answered: it is read from now on");
        assert!(image.join().unwrap());
    });
    // The next one asks even where its VRAM is free.
    assert!(desk.prompt_waits());
}
