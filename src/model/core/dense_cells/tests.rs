//! The dense cells' cuts and shape gate (the bits are a GPU check: `legion dense-mv-bench
//! --cells`).

use super::*;
use crate::ggml::Context;

#[test]
fn small_steps_are_one_gemm() {
    assert_eq!(cuts(16384, 0), vec![(0, 16384)]);
    assert_eq!(cuts(4096, 4096), vec![(0, 4096)]);
    assert_eq!(cuts(8191, 4096), vec![(0, 8191)]);
}

#[test]
fn whole_cells_the_last_with_the_rest() {
    assert_eq!(cuts(8192, 4096), vec![(0, 4096), (4096, 4096)]);
    assert_eq!(
        cuts(16384, 4096),
        vec![(0, 4096), (4096, 4096), (8192, 4096), (12288, 4096)]
    );
    assert_eq!(cuts(12250, 4096), vec![(0, 4096), (4096, 8154)]);
    assert_eq!(cuts(8193, 4096), vec![(0, 4096), (4096, 4097)]);
}

#[test]
fn cuts_cover_the_step_once_in_cell_sized_gemms() {
    for n in [
        1usize, 17, 4095, 8191, 8192, 8193, 12_288, 16_383, 16_384, 40_000,
    ] {
        for cell in [0usize, 1024, 4096] {
            let c = cuts(n, cell);
            assert_eq!(c[0].0, 0);
            assert!(c.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0));
            assert_eq!(c.iter().map(|p| p.1).sum::<usize>(), n);
            if c.len() > 1 {
                assert!(c.iter().all(|&(_, k)| k >= cell && k < 2 * cell));
            }
        }
    }
}

#[test]
fn fits_listed_bf16_shapes_of_two_cells() {
    let ctx = Context::new(16, 0);
    let w = ctx.new_tensor(types::BF16, &[2048, 8192]);
    let x = |n: i64| ctx.new_tensor(types::F32, &[2048, n]);
    assert!(fits(w, x(8192), 4096));
    assert!(fits(w, x(16384), 4096));
    assert!(!fits(w, x(8191), 4096));
    assert!(!fits(w, x(16384), 0));
    // Not listed: DeltaNet z, the output projections.
    let z = ctx.new_tensor(types::BF16, &[2048, 4160]);
    let out = ctx.new_tensor(types::BF16, &[4096, 2048]);
    assert!(!fits(z, x(16384), 4096));
    assert!(!fits(out, ctx.new_tensor(types::F32, &[4096, 16384]), 4096));
    // Other weight types stay on their own paths.
    let f32w = ctx.new_tensor(types::F32, &[2048, 8192]);
    assert!(!fits(f32w, x(16384), 4096));
    assert!(listed(2048, 9216) && !listed(2560, 10240));
}
