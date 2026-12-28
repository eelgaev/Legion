use super::*;

const MIB: usize = 1 << 20;
const W: Sizes = Sizes {
    all: 1100 * MIB,
    slot: 24 * MIB,
};

#[test]
fn only_vram_holds_the_weights_between_images() {
    for (mode, held) in [
        (MmprojMode::Swap, 0),
        (MmprojMode::Ram, 0),
        (MmprojMode::Cpu, 0),
        (MmprojMode::Vram, W.all),
    ] {
        assert_eq!(mode.held(W.all), held, "{}", mode.name());
    }
    // One copy where the GPU shares the host's memory, whatever GPU mode was asked for.
    assert!(MmprojMode::Swap.stays(true) && MmprojMode::Ram.stays(true));
    assert!(MmprojMode::Vram.stays(true) && !MmprojMode::Cpu.stays(true));
}

#[test]
fn the_default_is_swap_and_only_asked_for_gpu_modes_insist() {
    assert_eq!(MmprojMode::default(), MmprojMode::Swap);
    assert!(!MmprojMode::Swap.insists() && !MmprojMode::Cpu.insists());
    assert!(MmprojMode::Ram.insists() && MmprojMode::Vram.insists());
    assert!(!MmprojMode::Cpu.on_gpu());
}

#[test]
fn a_full_gpu_reads_the_weights_with_less_vram_and_never_fails() {
    let scratch = 552 * MIB;
    let at = |mode, free: usize| Reach::first(mode, W, scratch, Some(free), 0, 0);
    let leave = GROWTH_ROOM_MIN;
    let whole = W.all + scratch + leave;
    assert_eq!(at(MmprojMode::Swap, whole), Reach::Whole);
    // Not where the scratch would have to go to host memory for it.
    assert_eq!(at(MmprojMode::Swap, whole - 1), Reach::Slot);
    assert_eq!(at(MmprojMode::Ram, whole), Reach::Slot);
    assert_eq!(at(MmprojMode::Ram, W.slot + leave), Reach::Slot);
    assert_eq!(at(MmprojMode::Ram, W.slot + leave - 1), Reach::InPlace);
    assert_eq!(at(MmprojMode::Swap, 0), Reach::InPlace);
    // The step buffers' room is not the tower's.
    assert_eq!(
        Reach::first(MmprojMode::Ram, W, scratch, Some(W.slot + leave), 1, 0),
        Reach::InPlace
    );
    // The whole tower keeps off what the load left free for step buffers; one matrix may not.
    let beside = |more| Reach::first(MmprojMode::Swap, W, scratch, Some(whole + more), 0, 9);
    assert_eq!((beside(9), beside(8)), (Reach::Whole, Reach::Slot));
    // Each way gives in to one that takes less, the last takes nothing.
    assert_eq!(Reach::Whole.next(), Reach::Slot);
    assert_eq!(Reach::Slot.next(), Reach::InPlace);
    assert_eq!(Reach::InPlace.vram_bytes(W), 0);
}

#[test]
fn the_room_asked_for_an_image_is_what_makes_it_fast() {
    let scratch = 100 * MIB;
    let least = DRIVER_ROUND + GROWTH_ROOM_MIN + 7;
    let want = |mode, held, several| wanted(mode, W, held, scratch, several, 7) - least;
    assert_eq!(want(MmprojMode::Ram, 0, true), W.slot + scratch);
    assert_eq!(want(MmprojMode::Swap, 0, false), W.slot + scratch);
    assert_eq!(want(MmprojMode::Swap, 0, true), W.all + scratch);
    // Weights there already are not asked for again.
    assert_eq!(want(MmprojMode::Swap, W.all, true), scratch);
    assert_eq!(want(MmprojMode::Vram, 0, true), scratch);
    // Granted, both take it.
    let free = wanted(MmprojMode::Swap, W, 0, scratch, true, 7);
    let got = Reach::first(MmprojMode::Swap, W, scratch, Some(free), 7, 0);
    assert_eq!(got, Reach::Whole);
    // The scratch still fits once the driver took 54 MiB for the slot, which it did.
    let free = wanted(MmprojMode::Ram, W, 0, scratch, false, 7) - 54 * MIB;
    let place = crate::vision::place::Place::first(scratch, scratch / 4, Some(free), 7);
    assert_eq!(place, crate::vision::place::Place::Vram);
}

#[test]
fn a_weight_read_in_place_is_read_once_per_tile_of_patches() {
    assert_eq!(tile_reads(300, 128), 3);
    // The largest image of the 31B (1680 x 1536, 16-pixel patches).
    assert_eq!(tile_reads(105 * 96, 128), 79);
}
