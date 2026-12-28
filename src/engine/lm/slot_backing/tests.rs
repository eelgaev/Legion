use super::*;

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

/// #1488: shared VRAM leaves for a step that needs it: what no slot holds first, then the warm
/// slots', then the running ones' from whichever has most.
#[test]
fn shared_vram_is_given_up_spare_then_warm_then_running() {
    let mut b = SlotBacking::new(4, 8 * C, 0, usize::MAX, 8 * C);
    b.backed(0, 4 * C, 3 * C);
    b.backed(1, 2 * C, 2 * C);
    b.backed(2, 2 * C, 2 * C);
    assert_eq!(b.spare(), C);
    assert_eq!(b.shrink(C, &[1]), vec![]);
    assert_eq!(b.shrink(2 * C, &[1]), vec![(1, C)]);
    assert_eq!(b.shrink(4 * C, &[1]), vec![(0, 2 * C), (1, 0)]);
    let all = b.shrink(100 * C, &[1]);
    assert_eq!(all, vec![(0, 0), (1, 0), (2, 0)]);
    for (s, keep) in b.shrink(4 * C, &[1]) {
        let (to, _) = b.held(s);
        b.backed(s, to, keep);
    }
    assert_eq!((b.spare(), b.used()), (4 * C, 4 * C));
    b.shrunk(4 * C);
    assert_eq!(b.spare(), 0);
    // And comes back once it is over.
    b.grown(2 * C);
    assert_eq!(b.spare(), 2 * C);
    b.shrunk(2 * C);
    // The blocks are gone for good: a slot that grows goes to the host tier.
    let p = b.plan(2, 3 * C, &[], &[]).unwrap().unwrap();
    assert_eq!((p.to, p.lent), (3 * C, 2 * C));
    // Never more than the host tier has room for.
    let mut b = SlotBacking::new(2, 4 * C, 0, C, 3 * C);
    b.backed(0, 3 * C, 3 * C);
    assert_eq!(b.shrink(3 * C, &[]), vec![(0, 2 * C)]);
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

/// #1488: a move to the host that failed part-way frees nothing: the slot keeps its shared VRAM
/// for itself, its host blocks count, and the next one to need VRAM moves it first.
#[test]
fn a_move_that_failed_is_tried_again() {
    let mut b = SlotBacking::new(3, 8 * C, 0, 4 * C, 8 * C);
    b.backed(0, 4 * C, 4 * C);
    b.backed(1, 4 * C, 4 * C);
    assert_eq!(b.half(), None);
    b.half_moved(1, C);
    assert_eq!((b.spare(), b.used(), b.half()), (0, 3 * C, Some(1)));
    // Failed again: counted once.
    b.half_moved(1, 2 * C);
    assert_eq!((b.held(1), b.used()), ((4 * C, 4 * C), 3 * C));
    // Slot 1 first though slot 0 is warm; past its move only what the host has room for.
    assert_eq!(b.shrink(2 * C, &[0]), vec![(1, 2 * C)]);
    assert_eq!(b.shrink(8 * C, &[0]), vec![(0, 3 * C), (1, C)]);
    // Done this time.
    let mut done = b.clone();
    done.backed(1, 4 * C, C);
    assert_eq!(
        (done.spare(), done.used(), done.half()),
        (3 * C, 3 * C, None)
    );
    // Or put back whole, also by a step of the slot that needs no more blocks.
    let p = b.plan(1, 4 * C, &[], &[]).unwrap().unwrap();
    assert_eq!((p.to, p.lent, p.trim.len()), (4 * C, 4 * C, 0));
    let mut whole = b.clone();
    whole.backed(1, p.to, p.lent);
    assert_eq!((whole.spare(), whole.used(), whole.half()), (0, 0, None));
    assert_eq!(whole.plan(1, 4 * C, &[], &[]).unwrap(), None);
    // Or given back with the slot.
    b.trimmed(1);
    assert_eq!((b.spare(), b.used(), b.half()), (4 * C, 0, None));
}

/// #1409: a long text prompt's move that failed part-way wakes an idle worker (no image desk to
/// look at) once the next try is due, again after a failed try, until the slot is whole.
#[test]
fn an_idle_worker_wakes_for_a_move_that_failed() {
    use crate::engine::lm::image_room::{idle_retry, tries_again};
    let mut b = SlotBacking::new(2, 8 * C, 0, 4 * C, 8 * C);
    b.backed(0, 4 * C, 4 * C);
    let wait = |b: &SlotBacking| idle_retry(false, 0, b.half().is_some());
    assert_eq!(wait(&b), None);
    // The prompt borrowed nothing: no chunks are owed, only the move is open.
    b.half_moved(0, 3 * C);
    let left = wait(&b).expect("a try is due");
    assert!(tries_again(1, true, Some(left)));
    // That try failed too: the slot is as it was.
    assert_eq!(wait(&b), Some(left));
    b.backed(0, 4 * C, 4 * C);
    assert_eq!(wait(&b), None);
    // The other reasons to wake stay.
    assert!(idle_retry(true, 0, false).is_some() && idle_retry(false, 1, false).is_some());
}

/// #1409: the first slot moved, the second failed: what the first gave up is spare for the caller
/// to take (and to give back after its steps), only the second is to be placed again.
#[test]
fn what_was_given_up_before_a_move_failed_is_taken() {
    let mut b = SlotBacking::new(3, 8 * C, 0, 16 * C, 8 * C);
    b.backed(0, 4 * C, 4 * C);
    b.backed(1, 4 * C, 4 * C);
    let mut calls = Vec::new();
    let failed = b.give_up(6 * C, &[0, 1], |slot, to, keep| {
        calls.push((slot, to, keep));
        if slot == 1 {
            Err("no host memory".into())
        } else {
            Ok(())
        }
    });
    assert_eq!(failed, Err("no host memory".into()));
    assert_eq!(calls, [(0, 4 * C, 0), (1, 4 * C, 2 * C)]);
    assert_eq!((b.spare(), b.half()), (4 * C, Some(1)));
    assert_eq!((b.held(0), b.held(1)), ((4 * C, 0), (4 * C, 4 * C)));
    // The caller takes it, and it comes back after the prompt: slot 0 may have it again.
    b.shrunk(4 * C);
    assert_eq!(b.spare(), 0);
    b.grown(4 * C);
    b.backed(1, 4 * C, 4 * C);
    let p = b.plan(0, 4 * C, &[], &[]).unwrap().unwrap();
    assert_eq!((p.lent, p.demote.len(), b.half()), (4 * C, 0, None));
}

/// #1409: nothing moved before the first failure: nothing is spare, and the next try takes the
/// blocks of the slot that failed, not another's.
#[test]
fn a_first_move_that_fails_gives_nothing() {
    let mut b = SlotBacking::new(2, 8 * C, 0, 16 * C, 8 * C);
    b.backed(0, 4 * C, 4 * C);
    b.backed(1, 4 * C, 4 * C);
    let mut calls = Vec::new();
    b.give_up(6 * C, &[1, 0], |slot, _, keep| {
        calls.push((slot, keep));
        Err("no host memory".into())
    })
    .unwrap_err();
    assert_eq!(calls, [(0, 2 * C)]);
    assert_eq!((b.spare(), b.half()), (0, Some(0)));
    calls.clear();
    b.give_up(2 * C, &[1], |slot, _, keep| {
        calls.push((slot, keep));
        Ok(())
    })
    .unwrap();
    assert_eq!(calls, [(0, 2 * C)]);
    assert_eq!((b.spare(), b.half()), (2 * C, None));
}
