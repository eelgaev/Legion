use super::super::GroupShape;
use super::{
    AB_PAIR_MIN_TOKENS, BuildFold, CUBLAS_MIN_TOKENS, FoldPaths, ab_pair_cut, experts_gemm_min,
    floor, step_fold,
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

/// A step the fold made cuts a Basalt pack's 64-row alpha + beta GEMM where its last part
/// starts, where that part alone runs the joined pair and cuBLAS still splits it (1,024-1,344
/// tokens): the spark hashes moved at 1,073 / 1,120-token last parts folded in one GEMM.
#[test]
fn ab_pair_cut_takes_the_split_range() {
    assert_eq!(ab_pair_cut(8192 + 1073, 8192, 1024), Some(8192));
    assert_eq!(ab_pair_cut(4096 + 1056, 4096, 1024), Some(4096));
    assert_eq!(ab_pair_cut(12288 + 1024, 12288, 1024), Some(12288));
    assert_eq!(
        ab_pair_cut(4096 + AB_PAIR_MIN_TOKENS - 1, 4096, 1024),
        Some(4096)
    );
    // From the switch up cuBLAS gives the part the same bits beside the cells: one GEMM.
    assert_eq!(ab_pair_cut(4096 + AB_PAIR_MIN_TOKENS, 4096, 1024), None);
    assert_eq!(ab_pair_cut(8192 + 1919, 8192, 1024), None);
    // Below the joined pair's floor the part alone runs alpha and beta apart (opt-in folds).
    assert_eq!(ab_pair_cut(8192 + 61, 8192, 1024), None);
    assert_eq!(ab_pair_cut(8192 + 1023, 8192, 1024), None);
    // No joined pairs, or a fold offset past the step: one GEMM.
    assert_eq!(ab_pair_cut(9265, 8192, 0), None);
    assert_eq!(ab_pair_cut(8192, 8192, 1024), None);
}

/// Steps of the same token count: only the one the fold made is cut. A 10,496-token prompt
/// under `--prefill-even` runs as two 5,248-token steps of their own (no fold): one GEMM each,
/// as on main; 4,096 + 1,152 folded on a 4,096 grid: cut at 4,096.
#[test]
fn ab_pair_cut_needs_the_fold() {
    assert_eq!(ab_pair_cut(5248, 4096, 1024), Some(4096));
    assert_eq!(ab_pair_cut(5248, 0, 1024), None);
    assert_eq!(ab_pair_cut(9371, 8192, 1024), Some(8192));
    assert_eq!(ab_pair_cut(9371, 0, 1024), None);
}

fn prompt_group(n_tok: usize, fold_at: usize) -> GroupShape {
    GroupShape {
        slot: 0,
        n_seqs: 1,
        n_tok,
        n_kv: 0,
        table: 4,
        ring: 0,
        early: 0,
        logits: vec![1],
        last_only: true,
        verify: false,
        n_pool: 0,
        n_new: 0,
        pick_all: false,
        depth: 0,
        host_copy: 0,
        listed: 0,
        kv_slots: Vec::new(),
        par: false,
        pair: false,
        head_half: 0,
        img: 0,
        spans: false,
        captures: Vec::new(),
        fold_at,
        steer: false,
        tail_apart: false,
        tree: false,
        upper: None,
    }
}

/// A step's fold is its lone prompt group's mark; an unmarked step of the same size, or a
/// step of more groups, sequences or a verify, has none.
#[test]
fn step_fold_reads_the_lone_chunk() {
    assert_eq!(step_fold(&[prompt_group(5248, 4096)]), 4096);
    assert_eq!(step_fold(&[prompt_group(5248, 0)]), 0);
    assert_eq!(
        step_fold(&[prompt_group(5248, 4096), prompt_group(1, 0)]),
        0
    );
    let two = GroupShape {
        n_seqs: 2,
        ..prompt_group(5248, 4096)
    };
    assert_eq!(step_fold(&[two]), 0);
    let verify = GroupShape {
        verify: true,
        ..prompt_group(5248, 4096)
    };
    assert_eq!(step_fold(&[verify]), 0);
    assert_eq!(step_fold(&[]), 0);
}

/// The fold of the graph being built holds until its guard drops.
#[test]
fn build_fold_restores() {
    let f = BuildFold::default();
    {
        let _g = f.step(4096);
        assert_eq!(f.get(), 4096);
    }
    assert_eq!(f.get(), 0);
}

/// With the cut, the pack's floor is the experts' switch, as the NVFP4 checkpoints'.
#[test]
fn ab_pair_keeps_the_experts_floor() {
    assert_eq!(floor(qwen4_35b()), 1056);
    assert!(floor(qwen4_35b()) < AB_PAIR_MIN_TOKENS);
}
