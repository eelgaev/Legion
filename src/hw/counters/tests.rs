use super::*;

fn uuids() -> Vec<String> {
    ["GPU-aaaa-1", "GPU-bbbb-2", "GPU-cccc-3", "GPU-dddd-4"]
        .map(String::from)
        .to_vec()
}

use super::live::normalize_domain;

#[test]
fn a_power_phb_domain_normalizes_to_the_sysfs_form() {
    // NVML writes an AC922's bus ids with the 8-digit PHB domain; sysfs carries 4.
    assert_eq!(normalize_domain("00000004:04:00.0"), "0004:04:00.0");
    assert_eq!(normalize_domain("00000030:0D:00.0"), "0030:0d:00.0");
    // An x86 id needs no change.
    assert_eq!(normalize_domain("0000:3b:00.0"), "0000:3b:00.0");
    // Not a bus id: as-is.
    assert_eq!(normalize_domain("nope"), "nope");
    assert_eq!(normalize_domain("00000004:04"), "00000004:04");
}

#[test]
fn visible_gpus_follow_cuda_visible_devices() {
    assert_eq!(visible_gpus(None, &uuids()), vec![0, 1, 2, 3]);
    assert_eq!(visible_gpus(Some("2,3"), &uuids()), vec![2, 3]);
    assert_eq!(visible_gpus(Some(" 3 , 1 "), &uuids()), vec![3, 1]);
    assert_eq!(visible_gpus(Some("GPU-cccc"), &uuids()), vec![2]);
    // CUDA ignores everything from the first invalid entry on.
    assert_eq!(visible_gpus(Some("1,9,2"), &uuids()), vec![1]);
    assert!(visible_gpus(Some(""), &uuids()).is_empty());
}

#[test]
fn counter_increases_skip_resets() {
    let mut last = None;
    assert_eq!(increase(&mut last, Some(100)), None);
    assert_eq!(increase(&mut last, Some(160)), Some(60));
    // A failed read: what moved during it is not added to the next interval's.
    assert_eq!(increase(&mut last, None), None);
    assert_eq!(increase(&mut last, Some(900)), None);
    assert_eq!(increase(&mut last, Some(960)), Some(60));
    // The driver reloaded.
    assert_eq!(increase(&mut last, Some(10)), None);
    assert_eq!(increase(&mut last, Some(15)), Some(5));
}

#[test]
fn a_reading_is_published_whole() {
    let gpu = Gpu {
        index: 0,
        held: true,
        links: 3,
        info: GpuInfo::default(),
        last: Mutex::default(),
    };
    assert_eq!(gpu.reading().gauge(G_POWER_W), None);
    let mut r = gpu.reading();
    r.add(S_CPU_RX, 20e9);
    r.add(S_SECONDS, 0.4);
    r.set_gauge(G_POWER_W, Some(240.0));
    // Bytes without their seconds never show.
    assert_eq!(gpu.reading().get(S_CPU_RX), 0.0);
    gpu.publish(r);
    let r = gpu.reading();
    assert_eq!((r.get(S_CPU_RX), r.sample().seconds), (20e9, 0.4));
    assert_eq!(r.gauge(G_POWER_W), Some(240.0));
}
