//! The ops' launch rules against ggml-cuda's mmvq tables (mmvq.cu: calc_nwarps,
//! should_use_small_k, should_halve_iters).

use super::*;

#[test]
fn on_by_default() {
    assert!(on());
}

/// One column on a GB10: 8 warps where the wider CTA halves the K loop with at most an eighth of
/// it idle, else 4; elsewhere always 4.
#[test]
fn warps_follow_ggml_gb10_table() {
    // (blocks per row, GB10 warps): Qwen4-35B-A3B's mixer down rows (8192 values), 2560, 9216,
    // 10240 values.
    for (blocks, gb10) in [
        (256, 8),
        (80, 4),
        (96, 4),
        (288, 8),
        (320, 8),
        (32, 4),
        (64, 8),
    ] {
        assert_eq!(ggml_warps(blocks, true), gb10, "{blocks} blocks");
        assert_eq!(ggml_warps(blocks, false), 4, "{blocks} blocks");
    }
}

/// ggml's small-K variant: rows of fewer blocks than its 4 warps take in one K step (the up rows
/// of a rank of 256, 8 blocks), never the down rows.
#[test]
fn small_k_is_ggml_rule() {
    assert!(ggml_small_k(8));
    assert!(ggml_small_k(31));
    assert!(!ggml_small_k(32));
    assert!(!ggml_small_k(256));
}

/// The kernels' limits: a rank of up to [`UP_MAX_BLOCKS`] blocks is ggml's small-K width.
#[test]
fn up_width_is_small_k() {
    assert!(ggml_small_k(UP_MAX_BLOCKS));
    assert_eq!(HC, 4);
}

/// The reference SiLU is ggml's `silu(scale · x)`.
#[test]
fn lo_act_is_scaled_silu() {
    assert_eq!(lo_act(0.0, 0.25), 0.0);
    let v = lo_act(8.0, 0.25);
    assert!((v - 2.0 / (1.0 + (-2.0f32).exp())).abs() < 1e-6);
}
