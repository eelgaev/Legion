use super::{
    AB_PAIR_MIN_TOKENS, CUBLAS_MIN_TOKENS, FoldPaths, ab_pair_cut, experts_gemm_min, floor,
};

/// Qwen4-35B-A3B with the serve defaults.
fn qwen4_35b() -> FoldPaths {
    FoldPaths {
        n_expert: 256,
        n_used: 8,
        mv_max: 32,
        joined_min: 1024,
        rows_bf16: false,
        hc_bf16: false,
    }
}

/// The grouped GEMM starts where the kernel choice's pairs per expert pass the cutoff.
#[test]
fn experts_switch_matches_the_kernel_choice() {
    for (mv_max, n_expert, n_used) in [(32, 256, 8), (32, 512, 10), (64, 256, 8), (0, 128, 8)] {
        let min = experts_gemm_min(mv_max, n_expert, n_used) as i64;
        let per = |n: i64| {
            let pairs = n * n_used;
            pairs / pairs.min(n_expert).max(1)
        };
        assert!(per(min) > mv_max, "{mv_max} {n_expert} {n_used}: {min}");
        assert!(
            per(min - 1) <= mv_max,
            "{mv_max} {n_expert} {n_used}: {min}"
        );
    }
    assert_eq!(experts_gemm_min(32, 256, 8), 1056);
    assert_eq!(experts_gemm_min(32, 512, 10), 1690);
    assert_eq!(experts_gemm_min(32, 0, 0), 0);
}

/// Qwen4-35B-A3B's default floor is its experts' switch, 1,056: the spark A/B's identical
/// hashes start at a 1,073-token last part, and its last parts of up to 1,015 moved.
#[test]
fn qwen4_35b_default_floor() {
    let f = floor(qwen4_35b());
    assert_eq!(f, 1056);
    assert!(f > 1015 && f <= 1073);
}

/// `--hc-bf16`'s hc down kernel starts at 2,048 tokens; the BF16 expert rows below the floor.
#[test]
fn opt_ins_raise_the_floor() {
    let hc = FoldPaths {
        hc_bf16: true,
        ..qwen4_35b()
    };
    assert_eq!(floor(hc), 2048);
    let rows = FoldPaths {
        rows_bf16: true,
        ..qwen4_35b()
    };
    assert_eq!(floor(rows), 1056);
    let joined = FoldPaths {
        joined_min: 4096,
        ..qwen4_35b()
    };
    assert_eq!(floor(joined), 4096);
    let mv = FoldPaths {
        mv_max: 64,
        ..qwen4_35b()
    };
    assert_eq!(floor(mv), 2080);
}

/// The dense cuBLAS GEMMs' floor holds where the experts switch earlier.
#[test]
fn cublas_floor_holds() {
    let few = FoldPaths {
        mv_max: 0,
        joined_min: 0,
        ..qwen4_35b()
    };
    assert_eq!(floor(few), CUBLAS_MIN_TOKENS);
}

/// A folded step cuts a Basalt pack's 64-row alpha + beta GEMM after its whole cells where the
/// last part alone runs the joined pair and cuBLAS still splits it (1,024-1,344 tokens): the
/// spark hashes moved at 1,073 / 1,120-token last parts folded in one GEMM.
#[test]
fn ab_pair_cut_takes_the_split_range() {
    let cell = 4096;
    assert_eq!(ab_pair_cut(8192 + 1073, cell, 1024), Some(8192));
    assert_eq!(ab_pair_cut(4096 + 1056, cell, 1024), Some(4096));
    assert_eq!(ab_pair_cut(12288 + 1024, cell, 1024), Some(12288));
    assert_eq!(
        ab_pair_cut(4096 + AB_PAIR_MIN_TOKENS - 1, cell, 1024),
        Some(4096)
    );
    // From the switch up cuBLAS gives the part the same bits beside the cells: one GEMM.
    assert_eq!(ab_pair_cut(4096 + AB_PAIR_MIN_TOKENS, cell, 1024), None);
    assert_eq!(ab_pair_cut(8192 + 1919, cell, 1024), None);
    // Below the joined pair's floor the part alone runs alpha and beta apart (opt-in folds).
    assert_eq!(ab_pair_cut(8192 + 61, cell, 1024), None);
    assert_eq!(ab_pair_cut(8192 + 1023, cell, 1024), None);
    // Whole cells, one cell or less, no grid, no joined pairs: one GEMM.
    assert_eq!(ab_pair_cut(8192, cell, 1024), None);
    assert_eq!(ab_pair_cut(4096, cell, 1024), None);
    assert_eq!(ab_pair_cut(1100, cell, 1024), None);
    assert_eq!(ab_pair_cut(9265, 0, 1024), None);
    assert_eq!(ab_pair_cut(9265, cell, 0), None);
}

/// With the cut, the pack's floor is the experts' switch, as the NVFP4 checkpoints'.
#[test]
fn ab_pair_keeps_the_experts_floor() {
    assert_eq!(floor(qwen4_35b()), 1056);
    assert!(floor(qwen4_35b()) < AB_PAIR_MIN_TOKENS);
}
