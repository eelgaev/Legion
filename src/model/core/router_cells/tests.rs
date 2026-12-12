//! The router matmul's cells: whole grid cells from the step's first token, then the rest.

use super::*;

#[test]
fn no_grid_or_small_step_is_one_matmul() {
    assert_eq!(cuts(16384, 0), vec![(0, 16384)]);
    assert_eq!(cuts(4096, 4096), vec![(0, 4096)]);
    assert_eq!(cuts(61, 4096), vec![(0, 61)]);
}

#[test]
fn whole_cells_then_the_rest() {
    assert_eq!(
        cuts(16384, 4096),
        vec![(0, 4096), (4096, 4096), (8192, 4096), (12288, 4096)]
    );
    // A folded last part (#1183's fold): its own matmul, as a step of only those tokens.
    assert_eq!(
        cuts(16346, 4096),
        vec![(0, 4096), (4096, 4096), (8192, 4096), (12288, 4058)]
    );
    assert_eq!(cuts(8193, 4096), vec![(0, 4096), (4096, 4096), (8192, 1)]);
}

#[test]
fn cells_cover_the_step_once() {
    for n in [1usize, 17, 4095, 4097, 12_288, 16_383, 40_000] {
        for cell in [0usize, 1024, 4096] {
            let c = cuts(n, cell);
            assert_eq!(c[0].0, 0);
            assert!(c.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0));
            assert_eq!(c.iter().map(|p| p.1).sum::<usize>(), n);
        }
    }
}
