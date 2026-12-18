use super::{AB_PAIR_MIN_TOKENS, CUBLAS_MIN_TOKENS, FoldPaths, experts_gemm_min, floor};

/// Qwen4-35B-A3B with the serve defaults.
fn qwen4_35b() -> FoldPaths {
    FoldPaths {
        n_expert: 256,
        n_used: 8,
        mv_max: 32,
        joined_min: 1024,
        rows_bf16: false,
        hc_bf16: false,
        ab_pair: false,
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

/// A Basalt pack's 64-row alpha + beta GEMM raises the floor past the experts' switch: its
/// spark hashes moved at 1,073 / 1,120-token last parts and held at 1,546 / 1,919.
#[test]
fn ab_pair_raises_the_floor() {
    let pack = FoldPaths {
        ab_pair: true,
        ..qwen4_35b()
    };
    let f = floor(pack);
    assert_eq!(f, AB_PAIR_MIN_TOKENS);
    assert!(f > 1120 && f <= 1546);
    let hc = FoldPaths {
        hc_bf16: true,
        ..pack
    };
    assert_eq!(floor(hc), 2048);
}
