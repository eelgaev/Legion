use super::*;

#[test]
fn modules_are_counted_once_in_first_seen_order() {
    assert_eq!(distinct(&[0x10, 0x10, 0x20, 0x10]), vec![0x10, 0x20]);
    // A failed lookup (null) is no module.
    assert_eq!(distinct(&[0, 0x30, 0]), vec![0x30]);
    assert!(distinct(&[]).is_empty());
}

#[test]
fn no_devices_loads_nothing() {
    all(&[]);
}
