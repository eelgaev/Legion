use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use super::*;

fn drops(free: Option<u64>) -> u32 {
    let n = Arc::new(AtomicU32::new(0));
    let count = n.clone();
    let looks = Arc::new(AtomicU32::new(0));
    let look = looks.clone();
    let w = Watch::every(
        Duration::from_millis(1),
        move || {
            look.fetch_add(1, Ordering::SeqCst);
            free
        },
        move || {
            count.fetch_add(1, Ordering::SeqCst);
        },
    );
    while looks.load(Ordering::SeqCst) < 3 {
        std::thread::sleep(Duration::from_millis(1));
    }
    let told = w.finish();
    let after = n.load(Ordering::SeqCst);
    assert_eq!(told, after);
    std::thread::sleep(Duration::from_millis(5));
    assert_eq!(n.load(Ordering::SeqCst), after, "stopped once dropped");
    after
}

#[test]
fn drops_only_while_little_is_free() {
    assert!(drops(Some(LOW_BYTES - 1)) >= 2);
    assert_eq!(drops(Some(LOW_BYTES)), 0);
    assert_eq!(drops(None), 0);
}

#[test]
fn reads_mem_free_not_available() {
    let text = "MemTotal:       1000 kB\nMemFree:          20 kB\nMemAvailable:    900 kB\n";
    assert_eq!(parse_mem_free(text), Some(20 << 10));
    assert_eq!(parse_mem_free("MemTotal: 1 kB\n"), None);
}

#[test]
fn gathers_most_of_the_free_memory_in_whole_pages() {
    let gib = 1u64 << 30;
    assert_eq!(gather_bytes(40 * gib, None), (30 * gib) as usize);
    assert_eq!(gather_bytes(6 * gib, None), (2 * gib) as usize);
    assert_eq!(gather_bytes(4 * gib, None), 0);
    assert_eq!(gather_bytes(6 * gib + 12345, None) % (2 << 20), 0);
}

#[test]
fn a_limit_of_the_process_bounds_what_is_gathered() {
    let gib = 1u64 << 30;
    // 6 GiB free on the machine, half a GiB left to the process: nothing.
    assert_eq!(gather_bytes(6 * gib, Some(gib / 2)), 0);
    assert_eq!(gather_bytes(40 * gib, Some(6 * gib)), (2 * gib) as usize);
    // A limit wider than what is free changes nothing.
    assert_eq!(gather_bytes(40 * gib, Some(90 * gib)), (30 * gib) as usize);
}

/// Bytes filled of `steps` steps of 3 s each, `fails_at` one of them failing.
fn filled(steps: usize, fails_at: Option<usize>) -> usize {
    let clock = std::cell::Cell::new(Duration::ZERO);
    let mut next = 0;
    let n = fill_in_steps(
        steps * GATHER_STEP,
        || clock.get(),
        || u64::MAX,
        |at, len| {
            assert_eq!((at, len), (next, GATHER_STEP), "in order, a step at a time");
            next += len;
            clock.set(clock.get() + Duration::from_secs(3));
            fails_at != Some(at / GATHER_STEP)
        },
    );
    n / GATHER_STEP
}

#[test]
fn gathering_begins_no_step_after_its_time() {
    // Steps begin at 0, 3, 6 and 9 s; the last one ends at 12 s and none follows.
    assert_eq!(filled(20, None), 4);
    assert_eq!(filled(2, None), 2);
    assert_eq!(filled(20, Some(1)), 1);
}

#[test]
fn the_last_step_is_what_is_left() {
    let mut steps = Vec::new();
    let n = fill_in_steps(
        GATHER_STEP + (2 << 20),
        || Duration::ZERO,
        || u64::MAX,
        |_, len| {
            steps.push(len);
            true
        },
    );
    assert_eq!(
        (n, steps),
        (GATHER_STEP + (2 << 20), vec![GATHER_STEP, 2 << 20])
    );
}

/// Steps gathered of 20 with `extra` steps' room past the margin at first, of which each step
/// takes its own and another server `other` more.
fn gathered_beside(extra: u64, other: u64) -> usize {
    let step = GATHER_STEP as u64;
    let room = std::cell::Cell::new(LEAVE_BYTES + extra * step);
    let n = fill_in_steps(
        20 * GATHER_STEP,
        || Duration::ZERO,
        || room.get(),
        |_, len| {
            assert!(room.get() >= LEAVE_BYTES + len as u64, "into the margin");
            room.set(room.get().saturating_sub(len as u64 + other * step));
            true
        },
    );
    n / GATHER_STEP
}

#[test]
fn gathering_stops_at_the_margin_another_load_eats_into() {
    // Alone it takes the room there is, up to what it came for.
    assert_eq!(gathered_beside(20, 0), 20);
    assert_eq!(gathered_beside(6, 0), 6);
    // With another load taking as much a step, half of it.
    assert_eq!(gathered_beside(6, 1), 3);
    assert_eq!(gathered_beside(0, 0), 0);
}
