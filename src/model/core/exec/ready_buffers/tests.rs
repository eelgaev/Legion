use super::{
    KEEP_FREE, PROMPT_BUFFERS, fits, kept_as_reserved, prompt_buffers, shared, sharing, wanted,
};
use crate::ggml::DeviceKind;

#[test]
fn integrated_gpus_reserve_one_buffer_per_kept_graph() {
    for kept in 1..=3 {
        assert_eq!(
            wanted(true, DeviceKind::IntegratedGpu, false, false, kept, false),
            kept
        );
    }
}

#[test]
fn shared_buffers_reserve_one_per_kept_graph_up_to_two() {
    assert_eq!(
        wanted(true, DeviceKind::IntegratedGpu, false, false, 3, true),
        2
    );
    assert_eq!(
        wanted(true, DeviceKind::IntegratedGpu, false, false, 2, true),
        2
    );
    assert_eq!(
        wanted(true, DeviceKind::IntegratedGpu, false, false, 1, true),
        1
    );
}

#[test]
fn only_one_stage_with_fresh_plans_shares() {
    assert!(sharing(true, true));
    assert!(!sharing(true, false));
    assert!(!sharing(false, true));
    assert!(!sharing(false, false));
}

#[test]
fn two_reserved_buffers_are_shared_where_sharing() {
    assert!(shared(true, PROMPT_BUFFERS));
    assert!(!shared(true, 1));
    assert!(!shared(true, 0));
    assert!(!shared(false, PROMPT_BUFFERS));
    assert!(!shared(false, 3));
}

#[test]
fn shared_buffers_charge_two_for_three_kept_graphs() {
    assert_eq!(prompt_buffers(3, true), 2);
    assert_eq!(prompt_buffers(2, true), 2);
    assert_eq!(prompt_buffers(1, true), 1);
    for kept in 1..=3 {
        assert_eq!(prompt_buffers(kept, false), kept);
    }
}

/// Where the fit charged two shared buffers and they did not form, the graphs keep no more
/// buffers of their own than it charged; anywhere else the fit's count stays.
#[test]
fn kept_graphs_match_the_buffers_the_fit_charged() {
    assert_eq!(kept_as_reserved(3, true, false), 2);
    assert_eq!(kept_as_reserved(2, true, false), 2);
    assert_eq!(kept_as_reserved(1, true, false), 1);
    for kept in 1..=3 {
        assert_eq!(kept_as_reserved(kept, true, true), kept);
        assert_eq!(kept_as_reserved(kept, false, false), kept);
        assert_eq!(kept_as_reserved(kept, false, true), kept);
        // Never more own buffers than the fit charged.
        let own = kept_as_reserved(kept, true, false);
        assert!(own <= prompt_buffers(kept, true));
    }
}

#[test]
fn off_meta_lent_and_other_devices_reserve_none() {
    for share in [false, true] {
        assert_eq!(
            wanted(false, DeviceKind::IntegratedGpu, false, false, 3, share),
            0
        );
        assert_eq!(
            wanted(true, DeviceKind::IntegratedGpu, true, false, 3, share),
            0
        );
        assert_eq!(
            wanted(true, DeviceKind::IntegratedGpu, false, true, 3, share),
            0
        );
        for kind in [
            DeviceKind::Gpu,
            DeviceKind::Cpu,
            DeviceKind::Accelerator,
            DeviceKind::Other,
        ] {
            assert_eq!(wanted(true, kind, false, false, 3, share), 0);
        }
    }
}

#[test]
fn a_buffer_must_leave_the_reserve_free() {
    let gib = 1usize << 30;
    assert!(fits(KEEP_FREE + 2 * gib, 2 * gib));
    assert!(!fits(KEEP_FREE + 2 * gib - 1, 2 * gib));
    assert!(!fits(KEEP_FREE, 1));
    assert!(!fits(0, gib));
}

#[test]
fn an_empty_measurement_reserves_nothing() {
    assert!(!fits(usize::MAX, 0));
}

#[test]
fn on_by_default() {
    assert!(super::enabled());
}
