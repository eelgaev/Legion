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
    drop(w);
    let after = n.load(Ordering::SeqCst);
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
