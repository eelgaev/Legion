use std::time::{Duration, Instant};

use super::*;

fn entry(key: u64, fixed: Option<u32>, state: SlotState) -> Entry {
    Entry {
        key,
        fixed,
        state,
        request: key * 10,
        context: 100,
        prompt: 80,
        generated: 20,
        ring: None,
        kv_slot: fixed,
        finished: None,
    }
}

#[test]
fn assign_keeps_cells_and_fills_lowest_free() {
    // Key 7 sat in cell 2: it stays there; the new key takes the lowest free cell.
    let prev = [0, 0, 7, 0];
    let e = [
        entry(9, None, SlotState::Prefill),
        entry(7, None, SlotState::Decode),
    ];
    assert_eq!(assign(&prev, &e), vec![Some(0), Some(2)]);
}

#[test]
fn assign_puts_placed_sequences_in_their_own_cell() {
    // A KV slot or ring decides the cell, whatever the cell held before.
    let prev = [5, 0, 0];
    let e = [
        entry(5, None, SlotState::Warm),
        entry(6, Some(0), SlotState::Decode),
    ];
    assert_eq!(assign(&prev, &e), vec![Some(1), Some(0)]);
}

#[test]
fn assign_drops_what_does_not_fit() {
    let e = [
        entry(1, None, SlotState::Decode),
        entry(2, Some(9), SlotState::Decode),
        entry(3, None, SlotState::Decode),
    ];
    // The out-of-range placed one still gets a cell; the last finds none.
    assert_eq!(assign(&[0, 0], &e), vec![Some(0), Some(1), None]);
}

#[test]
fn board_round_trip_and_free_cells() {
    let b = SlotBoard::new(3);
    assert_eq!(b.len(), 3);
    assert!(
        b.read(Instant::now())
            .iter()
            .all(|v| *v == SlotView::default())
    );
    let fin = Instant::now();
    let mut warm = entry(4, Some(2), SlotState::Warm);
    warm.finished = Some(fin);
    warm.ring = Some(1);
    b.publish(&[entry(3, Some(0), SlotState::Decode), warm]);
    let v = b.read(fin + Duration::from_millis(1500));
    assert_eq!(v[0].state, SlotState::Decode);
    assert_eq!(v[0].request, Some(30));
    assert_eq!(v[0].kv_slot, Some(0));
    assert_eq!(v[0].idle_ms, None);
    assert_eq!(v[1], SlotView::default());
    assert_eq!(v[2].state, SlotState::Warm);
    assert_eq!(v[2].ring, Some(1));
    let idle = v[2].idle_ms.unwrap();
    assert!((1499..=1501).contains(&idle), "{idle}");
    // Gone from the entries: free again.
    b.publish(&[entry(3, Some(0), SlotState::Decode)]);
    assert_eq!(b.read(Instant::now())[2], SlotView::default());
}

#[test]
fn request_zero_reads_as_none() {
    let b = SlotBoard::new(1);
    let mut e = entry(1, None, SlotState::Prefill);
    e.request = 0;
    b.publish(&[e]);
    let v = b.read(Instant::now());
    assert_eq!(v[0].request, None);
    assert_eq!(v[0].state.name(), "prefill");
}
