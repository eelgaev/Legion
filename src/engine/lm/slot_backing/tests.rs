use super::*;
use crate::residency::vram_fill::Unlent;

const C: usize = LAZY_CHUNK_BLOCKS;

#[test]
fn slots_are_backed_in_whole_chunks_up_to_the_slot() {
    let mut b = SlotBacking::new(4, 3 * C, 0, 100 * C, 0);
    let p = b.plan(1, 1, &[], &[]).unwrap().unwrap();
    assert_eq!(
        p,
        Backing {
            trim: vec![],
            demote: vec![],
            to: C,
            lent: 0
        }
    );
    b.backed(1, p.to, 0);
    // Within the chunk: nothing to do.
    assert_eq!(b.plan(1, C, &[], &[]).unwrap(), None);
    assert_eq!(b.plan(1, C + 1, &[], &[]).unwrap().unwrap().to, 2 * C);
    // Never past the slot.
    assert_eq!(b.plan(1, 3 * C, &[], &[]).unwrap().unwrap().to, 3 * C);
    assert_eq!(b.used(), C);
}

#[test]
fn vram_blocks_are_always_backed_and_never_counted() {
    let mut b = SlotBacking::new(2, 4 * C, 2 * C, C, 0);
    assert_eq!(b.plan(0, 2 * C, &[], &[]).unwrap(), None);
    let p = b.plan(0, 2 * C + 1, &[], &[]).unwrap().unwrap();
    assert_eq!(p.to, 3 * C);
    b.backed(0, p.to, 0);
    assert_eq!(b.used(), C);
    b.trimmed(0);
    assert_eq!(b.used(), 0);
}

#[test]
fn idle_slots_give_back_their_room_least_recently_freed_first() {
    let mut b = SlotBacking::new(4, 4 * C, 0, 4 * C, 0);
    for (s, n) in [(0, 2 * C), (1, C), (2, C)] {
        b.backed(s, n, 0);
    }
    assert_eq!(b.used(), 4 * C);
    // Slot 3 needs a chunk; slots 2 and 0 are idle (0 freed first).
    let p = b.plan(3, 1, &[0, 2], &[]).unwrap().unwrap();
    assert_eq!(
        p,
        Backing {
            trim: vec![0],
            demote: vec![],
            to: C,
            lent: 0
        }
    );
    for &s in &p.trim {
        b.trimmed(s);
    }
    b.backed(3, p.to, 0);
    assert_eq!(b.used(), 3 * C);
    // Idle slots with nothing on the host are skipped; short with none left: an error.
    assert!(b.plan(3, 4 * C, &[0], &[]).is_err());
    let p = b.plan(3, 3 * C, &[0, 2], &[]).unwrap().unwrap();
    assert_eq!(p.trim, vec![2]);
}

#[test]
fn shared_vram_goes_to_the_first_blocks_as_slots_grow() {
    let mut b = SlotBacking::new(4, 4 * C, 0, usize::MAX, 3 * C);
    let p = b.plan(0, 2 * C, &[], &[]).unwrap().unwrap();
    assert_eq!((p.to, p.lent), (2 * C, 2 * C));
    b.backed(0, p.to, p.lent);
    assert_eq!(b.used(), 0);
    // Past the shared VRAM: the host.
    let p = b.plan(0, 4 * C, &[], &[]).unwrap().unwrap();
    assert_eq!((p.to, p.lent), (4 * C, 3 * C));
    b.backed(0, p.to, p.lent);
    assert_eq!(b.used(), C);
    // None left for another running slot.
    let p = b.plan(1, C, &[], &[]).unwrap().unwrap();
    assert_eq!((p.to, p.lent, p.demote.len()), (C, 0, 0));
    b.backed(1, p.to, p.lent);
    assert_eq!(b.used(), 2 * C);
    // Given back: its shared VRAM goes to the next slot that grows, its host blocks moved in.
    b.trimmed(0);
    assert_eq!(b.used(), C);
    let p = b.plan(1, C, &[], &[]).unwrap().unwrap();
    assert_eq!((p.to, p.lent), (C, C));
    b.backed(1, p.to, p.lent);
    assert_eq!(b.used(), 0);
    assert_eq!(b.plan(1, C, &[], &[]).unwrap(), None);
}

#[test]
fn warm_slots_give_their_shared_vram_least_recently_finished_first() {
    let mut b = SlotBacking::new(3, 4 * C, 0, usize::MAX, 4 * C);
    b.backed(0, 2 * C, 2 * C);
    b.backed(1, 2 * C, 2 * C);
    // Slot 2 needs three chunks: slot 1 finished first, then slot 0.
    let p = b.plan(2, 3 * C, &[], &[1, 0]).unwrap().unwrap();
    assert_eq!(p.demote, vec![(1, 0), (0, C)]);
    assert_eq!((p.to, p.lent), (3 * C, 3 * C));
    for &(w, keep) in &p.demote {
        let (to, _) = b.held(w);
        b.backed(w, to, keep);
    }
    b.backed(2, p.to, p.lent);
    // The warm slots' blocks moved to the host, the running slot's are all in VRAM.
    assert_eq!(b.used(), 3 * C);
    assert_eq!(b.held(2), (3 * C, 3 * C));
    assert_eq!(b.held(0), (2 * C, C));
}

#[test]
fn shared_vram_counts_against_no_host_budget() {
    let mut b = SlotBacking::new(2, 4 * C, 0, C, 2 * C);
    let p = b.plan(0, 3 * C, &[], &[]).unwrap().unwrap();
    assert_eq!((p.to, p.lent), (3 * C, 2 * C));
    b.backed(0, p.to, p.lent);
    assert_eq!(b.used(), C);
    assert!(b.plan(0, 4 * C, &[], &[]).is_err());
}

#[test]
fn shared_vram_given_back_counts_against_the_host_budget() {
    // Two chunks of host budget, two of shared VRAM: slot 0 holds both shared chunks.
    let mut b = SlotBacking::new(2, 4 * C, 0, 2 * C, 2 * C);
    b.backed(0, 2 * C, 2 * C);
    assert!(b.plan(1, 2 * C, &[], &[]).unwrap().is_some());
    // A step took one shared chunk back: slot 0's chunk now lives on the host.
    b.set_unlent(Unlent {
        held: vec![C, 0],
        short: 0,
    });
    let p = b.plan(1, C, &[], &[]).unwrap().unwrap();
    assert_eq!((p.to, p.lent), (C, 0));
    assert!(b.plan(1, 2 * C, &[], &[]).is_err());
    // Taken back: the budget is whole again.
    b.set_unlent(Unlent::default());
    assert!(b.plan(1, 2 * C, &[], &[]).is_ok());
}

#[test]
fn a_warm_slot_s_chunk_on_the_host_is_owed_once() {
    // One chunk of host budget and one of shared VRAM: warm slot 0 holds it, but a give-back
    // moved it to the host and a refill made the pool whole again.
    let mut b = SlotBacking::new(2, 2 * C, 0, C, C);
    b.backed(0, C, C);
    b.set_unlent(Unlent {
        held: vec![C, 0],
        short: 0,
    });
    // Slot 1 takes the shared chunk (the pool's): slot 0 keeps its host chunk, now a plain
    // host block, and owes nothing for it.
    let p = b.plan(1, C, &[], &[0]).unwrap().unwrap();
    assert_eq!(
        p,
        Backing {
            trim: vec![],
            demote: vec![(0, 0)],
            to: C,
            lent: C
        }
    );
    b.backed(0, C, 0);
    b.backed(1, p.to, p.lent);
    assert_eq!(b.used(), C);
    // Slot 0 not warm (still running): its chunk stays owed and slot 1 has no host room.
    let mut b = SlotBacking::new(2, 2 * C, 0, C, C);
    b.backed(0, C, C);
    b.set_unlent(Unlent {
        held: vec![C, 0],
        short: 0,
    });
    assert!(b.plan(1, C, &[], &[]).is_err());
    // A chunk the pool lacks stays owed whichever slot holds the lend.
    b.set_unlent(Unlent {
        held: vec![C, 0],
        short: C,
    });
    assert!(b.plan(1, C, &[], &[0]).is_err());
}
