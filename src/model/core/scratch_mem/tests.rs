use super::placement;

#[test]
fn vram_when_malloc_succeeds() {
    assert_eq!(placement(0), Some(false));
}

#[test]
fn host_only_when_out_of_memory() {
    // cudaErrorMemoryAllocation
    assert_eq!(placement(2), Some(true));
    // Any other error stays an error (a bad device, a lost context).
    assert_eq!(placement(1), None);
    assert_eq!(placement(46), None);
    assert_eq!(placement(999), None);
}
