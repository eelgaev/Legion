use super::{placement, remember_host, take_host};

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

#[test]
fn free_picks_the_host_free_only_for_host_buffers() {
    // Addresses no real allocation has (odd), so other tests' buffers cannot collide.
    let (host, other, vram) = (0x1001usize, 0x2003usize, 0x3005usize);
    remember_host(host);
    remember_host(other);
    // A VRAM buffer is never in the list: cudaFree.
    assert!(!take_host(vram));
    // A host buffer is, once: cudaFreeHost, then forgotten (its address may come back as VRAM).
    assert!(take_host(host));
    assert!(!take_host(host));
    assert!(take_host(other));
}
