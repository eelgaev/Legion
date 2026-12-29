use super::*;

/// The rotation kernel's pairs (`j`, `j + d / 2`) are the file's neighbours, rows' pairs first.
#[test]
fn the_pairs_end_up_half_a_head_apart() {
    // Two heads of 8 outputs, inputs of 2 values that name their output.
    let rows: Vec<f32> = (0..16).flat_map(|o| [o as f32, -(o as f32)]).collect();
    let got = split_pairs(&rows, 2, 8);
    let order: Vec<f32> = got.chunks(2).map(|r| r[0]).collect();
    assert_eq!(
        order,
        [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15].map(|v| v as f32)
    );
    assert!(got.chunks(2).all(|r| r[1] == -r[0]));
}

/// The merger's columns: value `c` of patch `q` moves from `4 c + q` to `q e + c`; the patch
/// kernel's rows get zeros at their end.
#[test]
fn the_merger_and_patch_rows_are_laid_out_for_the_kernels() {
    let row: Vec<f32> = (0..12).map(|v| v as f32).collect();
    let got = by_patch(&row, 3);
    assert_eq!(
        got,
        [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11].map(|v| v as f32)
    );
    assert_eq!(
        padded(&[1.0, 2.0, 3.0, 4.0], 2, 3),
        [1.0, 2.0, 0.0, 3.0, 4.0, 0.0]
    );
}

/// Rows then columns: of the `d / 2` frequencies the rows have the even ones, the columns the
/// odd ones.
#[test]
fn rows_and_columns_have_their_own_frequencies() {
    let (side, d) = (5, 16);
    let cs = rotation(side, d);
    let quarter = d / 4;
    assert_eq!(cs.len(), side * d);
    for (t, odd) in [(0, 0), (1, 1)] {
        for pos in 0..side {
            for j in 0..quarter {
                let f = (2 * j + odd) as f64;
                let theta = pos as f64 * 10000f64.powf(-2.0 * f / d as f64);
                let at = 2 * ((t * side + pos) * quarter + j);
                assert!((f64::from(cs[at]) - theta.cos()).abs() < 1e-5);
                assert!((f64::from(cs[at + 1]) - theta.sin()).abs() < 1e-5);
            }
        }
    }
}

/// NemoChonk's tower (2048 wide, 16 heads, 1,540 pixels a side): the bound covers every grid
/// with both rotation tables, what each part holds ends before the next one starts, and the
/// largest picture fits beside a loaded server (it took 899 MiB with its products in one go).
#[test]
fn scratch_bound_of_the_real_tower() {
    let dims = Dims {
        e: 2048,
        heads: 16,
        patch_k: 592,
        n_ff: 6144,
        merger: 2048,
        mw: 3072,
        mff: 4 * 592,
        n_out: 3072,
        step: Some(STEP),
    };
    let bound = dims.scratch_bound(1540 * 1540, 14, 128);
    assert!(bound < 540 << 20, "{bound}");
    for gx in (2..=110).step_by(2) {
        for gy in (2..=110).step_by(2) {
            let n = gx * gy;
            let s = dims.scratch(n, 3 * n * 196, gx.max(gy) * 128);
            assert!(s.total <= bound, "{gx} x {gy}: {} > {bound}", s.total);
            let m = STEP.min(n);
            // The pixels, then the normed rows; the patch rows or the SwiGLU's, then q and k.
            assert_eq!((s.pix, s.q), (s.h, s.ff));
            assert!(s.big - s.h >= (n * 2048 * 2).max(3 * n * 196 * 4));
            assert!(s.ff - s.big >= m * 3 * 2048 * 4 && s.ff - s.big >= m * 2 * 6144 * 2);
            assert!(s.vt - s.ff >= n * 6144 * 2 && s.vt - s.k >= n * 2048 * 2);
            assert!(s.k - s.q >= n * 2048 * 2);
        }
    }
}

/// The parts cover every patch once, in order, each but the last of whole tiles.
#[test]
fn the_parts_cover_every_patch() {
    for n in [4, STEP - 4, STEP, STEP + 4, 12100] {
        assert_eq!(steps(n, None).collect::<Vec<_>>(), [(0, n)]);
        let mut next = 0;
        for (i, m) in steps(n, Some(STEP)) {
            assert_eq!(i, next);
            assert!(m > 0 && (m == STEP || i + m == n));
            next = i + m;
        }
        assert_eq!(next, n);
    }
    assert_eq!(STEP % TILE, 0);
}
