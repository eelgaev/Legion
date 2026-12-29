//! Heads of 64 ([`narrow`], #1446): which GPUs take them, and their kernels against the f64
//! oracle.

use super::*;

#[test]
fn only_ada_takes_heads_of_64() {
    assert!(narrow_on(&[Some(89)]) && narrow_on(&[Some(89), Some(89)]));
    // A V100, a Turing, an Ampere, a Hopper, a GB10; no GPU, and one that does not answer.
    for cc in [70, 75, 80, 86, 90, 120, 121] {
        assert!(!narrow_on(&[Some(cc)]), "{cc}");
        assert!(!narrow_on(&[Some(89), Some(cc)]), "{cc} beside an L40S");
    }
    assert!(!narrow_on(&[]) && !narrow_on(&[None]));
}

/// The shapes of the kernels, and that every other size is asked for elsewhere: a model written
/// by hand never pages because of this size.
#[test]
fn heads_of_64_are_no_general_shape() {
    use crate::model::core::KvTypes;
    for g in [1, 2, 4, 6, 8, 12, 16] {
        assert!(!supported(64, 4 * g, 4) && shared_by(4 * g, 4), "GQA {g}");
    }
    let f16 = KvTypes::default();
    for (d, n_head, n_head_kv) in [(32, 8, 8), (128, 8, 8), (64, 12, 4), (64, 9, 4), (64, 8, 0)] {
        assert!(
            !narrow(d, n_head, n_head_kv, f16),
            "{d}, {n_head}/{n_head_kv}"
        );
    }
}

/// Every ratio of query heads: prompts and single tokens, several sequences over shuffled
/// blocks, chunks that are no multiple of a CTA's tokens, windows that start and end inside
/// blocks; then 8K keys.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_heads_of_64_match_oracle() {
    if !quant_ok() {
        eprintln!("skipped: heads of 64 need sm_80+");
        return;
    }
    let tables = [vec![5, 0, 9, 3, 7], vec![2, 10], vec![8, 1, 6, 4]];
    for g in [1, 2, 4, 6, 8, 12, 16] {
        for (n_tok, window, scale) in [
            (37, 0, 0.125),
            (70, 100, 0.125),
            (5, 64, 0.08),
            (1, 0, 0.125),
            (1, 100, 0.08),
        ] {
            let past = [190, 3, 120];
            super::tests::cuda_check(64, 2 * g, 2, n_tok, &past, &tables, scale, window);
        }
    }
    super::tests::cuda_long_context(64, 16, 8, 1.0 / 16.0, 0);
    super::tests::cuda_long_context(64, 32, 4, 1.0 / 16.0, 1024);
}

/// Over q8_0 and q4_0 caches; split over the key blocks as `--paged-verify-split` does; and a
/// prompt in two launches, with the bits of one.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_heads_of_64_over_quantized_caches_splits_and_parts() {
    use crate::model::core::KvType::{F16, Q4_0, Q8_0};
    if !quant_ok() {
        eprintln!("skipped: heads of 64 need sm_80+");
        return;
    }
    let mut b = super::parts_tests::gpu();
    for (kt, vt) in [(Q8_0, Q8_0), (Q8_0, Q4_0), (Q4_0, Q4_0), (F16, Q8_0)] {
        for (n_past, n_tok) in [(300, 37), (700, 1), (3000, 1)] {
            super::quant_tests::quant_case(&mut b, 64, 16, 8, 0, n_past, n_tok, kt, vt, 1e-3);
        }
    }
    let tables = [vec![5, 0, 9, 3, 7], vec![2, 10], vec![8, 1, 6, 4]];
    for (n_tok, window) in [(4, 0), (16, 0), (8, 100)] {
        let scratch = split_scratch_shape(64, 16, 8, n_tok, 3);
        let past = [190, 3, 120];
        super::tests::cuda_check_with(64, 16, 8, n_tok, &past, &tables, 0.125, window, scratch);
    }
    super::parts_tests::check_gpu(&mut b, (64, 16, 8), 8192, 0, 4096);
    super::parts_tests::check_gpu(&mut b, (64, 24, 4), 3001, 517, 1500);
}
