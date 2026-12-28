//! `read_ahead`: span fitting, the switch and the nodes' parameters.

use super::*;

#[test]
fn fit_keeps_the_prefix_within_the_budget() {
    let spans = [(0x1000, 4 << 20), (0x900000, 3 << 20), (0x2000000, 8 << 20)];
    assert_eq!(fit(&spans, 7 << 20), spans[..2].to_vec());
    assert_eq!(fit(&spans, 16 << 20), spans.to_vec());
    // The first that does not fit ends the list, as the kernels come to them in order.
    assert_eq!(fit(&spans, 2 << 20), Vec::new());
}

#[test]
fn fit_drops_spans_under_a_line_and_caps_the_count() {
    assert_eq!(
        fit(&[(0x1000, 64), (0x2000, 4096)], 1 << 20),
        vec![(0x2000, 4096)]
    );
    let many: Vec<(usize, usize)> = (0..40).map(|i| (i << 20, 4096)).collect();
    assert_eq!(fit(&many, usize::MAX).len(), MAX_SPANS);
}

#[test]
fn intern_finds_the_same_list_again() {
    let a = intern(vec![(0x7000_0000, 1 << 20)]);
    let b = intern(vec![(0x7100_0000, 1 << 20)]);
    assert_ne!(a, b);
    assert_eq!(intern(vec![(0x7000_0000, 1 << 20)]), a);
}

/// A GPU of compute capability `cc` with `l2` MiB of L2 and `gb_s` GB/s of memory bandwidth.
const fn gpu(cc: i32, l2: usize, gb_s: i32) -> Gpu {
    Gpu {
        cc: Some(cc),
        l2: l2 << 20,
        gb_s,
    }
}

const RTX4090: Gpu = gpu(89, 72, 1008);
const L40S: Gpu = gpu(89, 96, 864);
const RTX3090: Gpu = gpu(86, 6, 936);
const V100: Gpu = gpu(70, 6, 898);
const A100: Gpu = gpu(80, 40, 1555);

#[test]
fn automatic_by_compute_capability_and_memory_bandwidth() {
    assert_eq!(auto_rows(RTX4090), MAX_TOKENS);
    // #1476: one token gains on an L40S, 2-8 tokens lose.
    assert_eq!(auto_rows(L40S), 1);
    // A bandwidth the driver does not tell counts as slow.
    assert_eq!(auto_rows(Gpu { gb_s: 0, ..RTX4090 }), 1);
    assert_eq!(auto_rows(gpu(70, 72, 1008)), 0);
    assert_eq!(auto_rows(gpu(121, 72, 1008)), 0);
    assert_eq!(auto_rows(Gpu::default()), 0);
}

#[test]
fn wanted_by_mode_gpu_and_tokens() {
    for n in 1..=MAX_TOKENS {
        assert!(wanted(None, RTX4090, 1, n));
        assert_eq!(wanted(None, L40S, 1, n), n == 1);
        assert!(wanted(Some(true), L40S, 1, n));
        assert!(wanted(Some(true), RTX4090, 2, n));
        assert!(!wanted(Some(false), RTX4090, 1, n));
        // Automatic is one GPU's scope: two stay off unless forced.
        assert!(!wanted(None, RTX4090, 2, n) && !wanted(None, L40S, 2, n));
        assert!(!wanted(None, gpu(86, 72, 1008), 1, n));
        // L2 too small, forced or not.
        assert!(!wanted(None, gpu(89, 6, 1008), 1, n));
        assert!(!wanted(Some(true), gpu(80, 6, 1555), 1, n));
        assert!(wanted(Some(true), gpu(120, 96, 1792), 1, n));
    }
    for n in [0, MAX_TOKENS + 1] {
        assert!(!wanted(None, RTX4090, 1, n) && !wanted(Some(true), RTX4090, 1, n));
    }
}

/// Whether a one-token step of a stage on device `dev` of the box `gpus` reads ahead.
fn stage(mode: Option<bool>, gpus: &[Gpu], dev: Option<usize>) -> bool {
    wanted_on(mode, dev, gpus.len(), 1, |d| {
        gpus.get(d).copied().unwrap_or_default()
    })
}

#[test]
fn a_mixed_box_decides_by_each_stage_gpu() {
    const MIXED: &[Gpu] = &[RTX4090, V100, A100];
    // Automatic: more than one GPU, so no stage, not even the 4090's.
    for dev in 0..3 {
        assert!(!stage(None, MIXED, Some(dev)));
    }
    // Forced on: each stage by its own GPU's L2, not device 0's.
    assert!(stage(Some(true), MIXED, Some(0)));
    assert!(!stage(Some(true), MIXED, Some(1)));
    assert!(stage(Some(true), MIXED, Some(2)));
    assert!(!stage(Some(false), MIXED, Some(0)));
}

#[test]
fn a_stage_off_a_qualifying_gpu_stays_off() {
    // One RTX 3090: automatic off, forced on too (L2 too small).
    assert!(!stage(None, &[RTX3090], Some(0)));
    assert!(!stage(Some(true), &[RTX3090], Some(0)));
    // One RTX 4090: automatic on for its stage; a stage on no GPU or a device the box does not
    // have stays off.
    assert!(stage(None, &[RTX4090], Some(0)));
    assert!(!stage(None, &[RTX4090], None));
    assert!(!stage(Some(true), &[RTX4090], None));
    assert!(!stage(Some(true), &[RTX4090], Some(1)));
}

#[test]
fn fork_params_round_trip() {
    let ctx = Context::new(16, 0);
    let x = ctx.new_tensor(types::F32, &[16, 8]);
    let node = ctx.external_with(&READ_AHEAD, types::F32, [1, 1, 1, 1], &[x], &[5, 3, 70]);
    // SAFETY: a live node of this context.
    assert_eq!(params(unsafe { &*node.raw() }), (5, 1, 6));
    let j = join(&ctx, x, node);
    // SAFETY: a live node of this context.
    let src = unsafe { (*j.raw()).src };
    assert!(std::ptr::eq(src[0], x.raw()) && std::ptr::eq(src[1], node.raw()));
}
