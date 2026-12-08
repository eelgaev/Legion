//! The Q4_0 tensor-core op's shape rules, column tiles and F16 dequantization. The GPU outputs
//! against ggml's `mul_mat` and an F64 reference: `legion q40-wmma-bench --check` on a V100
//! ([`super::bench`]).

use super::*;

#[test]
fn col_tiles_cover_the_columns() {
    for n in MIN_COLS..=MAX_COLS {
        let t = col_tiles(n);
        assert!([1, 2, 4].contains(&t));
        assert!(16 * t >= n, "{n}");
    }
    assert_eq!(col_tiles(16), 1);
    assert_eq!(col_tiles(17), 2);
    assert_eq!(col_tiles(33), 4);
}

#[test]
fn fits_takes_q4_0_whole_tiles() {
    let ctx = Context::new(64, 0);
    let col = |k: i64, n: i64| ctx.new_tensor(types::F32, &[k, n]);
    let w = ctx.new_tensor(types::Q4_0, &[5376, 10752]);
    for n in [1, 8, 16, 17, 64] {
        assert!(fits(w, col(5376, n)), "{n}");
    }
    assert!(!fits(w, col(5376, 65)));
    assert!(!fits(w, col(4096, 8)));
    // K not a multiple of 128, rows not of 128, another type, a 3D weight.
    assert!(!fits(
        ctx.new_tensor(types::Q4_0, &[5440, 64]),
        col(5440, 8)
    ));
    assert!(!fits(
        ctx.new_tensor(types::Q4_0, &[5376, 96]),
        col(5376, 8)
    ));
    assert!(!fits(
        ctx.new_tensor(types::Q8_0, &[5376, 64]),
        col(5376, 8)
    ));
    assert!(!fits(
        ctx.new_tensor(types::Q4_0, &[5376, 64, 2]),
        col(5376, 8)
    ));
}

#[test]
fn f16_dequant_is_ggml_rounded_once() {
    let k = 256;
    let xs: Vec<f32> = (0..k)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
        .collect();
    let q = crate::ggml::quantize(types::Q4_0, &xs, k);
    let exact = crate::ggml::dequantize(types::Q4_0, &q, k);
    let h = dequant_row_f16(&q, k);
    for (a, b) in exact.iter().zip(&h) {
        assert_eq!(f16(*a).to_bits(), b.to_bits());
    }
}

#[test]
fn splits_fill_the_grid_by_shape_only() {
    // Gemma 4 31B per GPU of two: FFN gate/up, FFN down, attention q, out, k/v.
    assert_eq!(splits(5376, 10752), 8);
    assert_eq!(splits(10752, 5376), 8);
    assert_eq!(splits(5376, 4096), 8);
    assert_eq!(splits(4096, 5376), 8);
    assert_eq!(splits(5376, 2048), 8);
    // Many rows need fewer; short K keeps 4 groups a split.
    assert_eq!(splits(5376, 43008), 2);
    assert_eq!(splits(512, 128), 1);
    assert!(force_splits(Some(4)));
    assert_eq!(splits(5376, 10752), 4);
    assert!(!force_splits(Some(MAX_SPLITS + 1)));
    assert!(force_splits(None));
}
