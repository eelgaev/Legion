use std::time::Duration;

use super::{AutoRecover, MIN_STEP, capped, is_step_oom, smaller_step, smallest_step_error};
use crate::model::core::ModelError;

#[test]
fn waits_the_rest_of_the_idle_time_once() {
    let mut a = AutoRecover::new(Duration::from_secs(30), true);
    assert_eq!(a.wait_left(Duration::ZERO), Some(Duration::from_secs(30)));
    // Idle for a while already (the expert cache's refill wait came first).
    assert_eq!(
        a.wait_left(Duration::from_secs(5)),
        Some(Duration::from_secs(25))
    );
    assert_eq!(a.wait_left(Duration::from_secs(40)), Some(Duration::ZERO));
    a.note_released(1 << 30);
    // Released: nothing to wait for until a step takes the memory back.
    assert_eq!(a.wait_left(Duration::ZERO), None);
    assert_eq!(a.take_released(), Some(1 << 30));
    assert_eq!(a.take_released(), None);
    assert_eq!(a.wait_left(Duration::ZERO), Some(Duration::from_secs(30)));
}

#[test]
fn steps_halve_in_whole_blocks_down_to_the_minimum() {
    assert_eq!(smaller_step(4096), Some(2048));
    assert_eq!(smaller_step(3000), Some(1472));
    assert_eq!(smaller_step(600), Some(MIN_STEP));
    assert_eq!(smaller_step(MIN_STEP + 1), Some(MIN_STEP));
    assert_eq!(smaller_step(MIN_STEP), None);
    assert_eq!(smaller_step(100), None);
}

#[test]
fn the_cap_lasts_until_idle() {
    let mut a = AutoRecover::new(Duration::from_secs(1), true);
    assert_eq!(a.cap(), 0);
    assert_eq!(a.shrink(8192), Some(4096));
    assert_eq!(a.cap(), 4096);
    assert_eq!(a.shrink(4096), Some(2048));
    // At the minimum nothing smaller is tried, and the cap stays.
    assert_eq!(a.shrink(MIN_STEP), None);
    assert_eq!(a.cap(), 2048);
    a.idle_reset();
    assert_eq!(a.cap(), 0);
}

#[test]
fn capped_leaves_steps_alone_without_a_cap() {
    assert_eq!(capped(8192, 0), 8192);
    assert_eq!(capped(usize::MAX, 0), usize::MAX);
    assert_eq!(capped(8192, 2048), 2048);
    assert_eq!(capped(1000, 2048), 1000);
}

#[test]
fn recognizes_a_step_out_of_memory() {
    let e = ModelError::StepOutOfMemory {
        device: "CUDA0".into(),
        tokens: 4096,
        need_mib: 900,
        free_mib: 300,
    }
    .to_string();
    assert!(is_step_oom(&e));
    assert!(!is_step_oom("could not allocate 10 bytes in `CUDA0`"));
    let msg = smallest_step_error(&e);
    assert!(msg.contains("smallest prompt step (256 tokens)"));
    assert!(msg.ends_with(&format!("({e})")));
}
