//! The tensor-core small-M op's K order, column scaling, shape rules and CPU implementation.
//! The GPU error against ggml and an F64 reference: `legion q-small-m-bench --hmma --check` on
//! a V100 ([`super::super::bench`]).

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// Deterministic values in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

#[test]
fn k_order_is_a_permutation_of_each_chunk() {
    let mut seen = [false; 256];
    for p in 0..256 {
        let k = src_k(p);
        assert_eq!(k / 64, p / 64, "chunk of {p}");
        assert!(!seen[k], "{k} twice");
        seen[k] = true;
    }
    // Word 1 of chunk 0: values 4, 6, 5, 7, then 36, 38, 37, 39.
    let w1: Vec<usize> = (8..16).map(src_k).collect();
    assert_eq!(w1, [4, 6, 5, 7, 36, 38, 37, 39]);
    assert_eq!(src_k(64 + 8 * 7 + 7), 64 + 32 + 28 + 3);
}

#[test]
fn scale_puts_the_largest_value_in_2_13_to_2_14() {
    for amax in [1e-6f32, 0.37, 1.0, 1.5, 300.0, 8191.0, 8192.0, 65504.0, 1e6] {
        let s = 2f32.powi(scale_shift(amax));
        let v = amax * s;
        assert!((8192.0..16384.0).contains(&v), "{amax}: {v}");
    }
    assert_eq!(scale_shift(0.0), 0);
    assert_eq!(scale_shift(f32::INFINITY), 0);
    assert_eq!(scale_shift(f32::NAN), 0);
}

#[test]
fn fits_takes_q4_k_and_q5_k_at_1_to_16_columns() {
    let ctx = Context::new(64, 0);
    let col = |k: i64, n: i64| ctx.new_tensor(types::F32, &[k, n]);
    for ty in TYPES {
        let w = ctx.new_tensor(ty, &[5120, 17408]);
        for n in 1..=MAX_COLS {
            assert!(fits(w, col(5120, n)), "{} {n}", crate::ggml::type_name(ty));
        }
        assert!(!fits(w, col(5120, 17)));
        assert!(!fits(w, col(6144, 4)));
    }
    for ty in [types::Q6_K, types::IQ4_XS, types::Q8_0, types::F16] {
        assert!(!fits(ctx.new_tensor(ty, &[5120, 64]), col(5120, 4)));
    }
    let w = ctx.new_tensor(types::Q4_K, &[5120, 64]);
    let wide = col(10240, 4);
    assert!(!fits(w, ctx.view_2d(wide, [5120, 4], 10240 * 4, 0)));
    // Off without a V100 (the tests never set one) and by default.
    assert!(!takes(w, col(5120, 4)));
}

#[test]
fn variant_depends_on_the_shape_for_its_bits() {
    assert!(force_variant(None));
    // By the row length: gate/up (5,120 values) two warps a group, down (17,408) four.
    assert_eq!(VARIANTS[variant(5120)], 2);
    assert_eq!(VARIANTS[variant(4096)], 2);
    assert_eq!(VARIANTS[variant(6144)], 4);
    assert_eq!(VARIANTS[variant(17408)], 4);
    assert_eq!(min_cols(5120, 17408), 4);
    assert_eq!(min_cols(17408, 5120), 4);
    assert_eq!(min_cols(5120, 6144), 6);
    assert_eq!(min_cols(6144, 5120), 6);
    for v in 0..VARIANTS.len() {
        assert!(force_variant(Some(v)));
        assert_eq!(variant(17408), v);
    }
    assert!(!force_variant(Some(VARIANTS.len())));
    assert!(force_variant(None));
}

/// `mul_mat` on the CPU against the dequantized weight times the F32 input in f64: within FP16
/// activation rounding.
#[test]
fn cpu_mul_mat_is_the_product() {
    let (k, rows, n) = (512usize, 24usize, 5usize);
    for ty in TYPES {
        let wb = crate::ggml::quantize(ty, &noise(k * rows, 7), k);
        let mut x = noise(k * n, 8);
        x[k + 3] = 900.0;
        x[2 * k..3 * k].fill(0.0);

        let ctx = Context::new(16, 16);
        let w = ctx.new_tensor(ty, &[k as i64, rows as i64]).as_input();
        let xt = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
        let y = mul_mat(&ctx, w, xt).as_output();
        let mut graph = ctx.new_graph(16);
        graph.expand(y);
        let mut backend = Backend::cpu().unwrap();
        backend.set_threads(4);
        ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
            .unwrap();
        w.set_bytes(&wb);
        xt.set_f32(&x);
        backend.compute(&graph).unwrap();
        let got = y.to_f32();
        assert_eq!(got.len(), rows * n);

        let row_bytes = crate::ggml::row_size(ty, k);
        for r in 0..rows {
            let wr = crate::ggml::dequantize(ty, &wb[r * row_bytes..(r + 1) * row_bytes], k);
            for j in 0..n {
                let (mut want, mut mag) = (0f64, 0f64);
                for v in 0..k {
                    let t = f64::from(wr[v]) * f64::from(x[j * k + v]);
                    want += t;
                    mag += t.abs();
                }
                let g = f64::from(got[j * rows + r]);
                let rel = (g - want).abs() / mag.max(1e-30);
                assert!(
                    rel < 2e-3,
                    "{} row {r} col {j}: {g} vs {want}",
                    crate::ggml::type_name(ty)
                );
                if j == 2 {
                    assert_eq!(g, 0.0);
                }
            }
        }
    }
}

#[test]
fn prep_interleaves_the_columns_by_word() {
    assert_eq!(pad_cols(1), 8);
    assert_eq!(pad_cols(8), 8);
    assert_eq!(pad_cols(9), 16);
    assert_eq!(pad_cols(16), 16);
    // Word 1 (positions 8-15) of column 2 of 8: word slot 8 + 2.
    assert_eq!(x_index(2, 9, 8), (8 + 2) * 8 + 1);
    assert_eq!(x_index(15, 7, 16), 15 * 8 + 7);
    // The padded columns are zeros (scale 0), the scales follow the padded halves.
    let (k, n) = (256usize, 3usize);
    let xs = noise(k * n, 3);
    let mut out = vec![0xffu8; x_bytes(k as i64, n as i64)];
    prep_ref(&xs, k, n, &mut out);
    for p in 0..k {
        for j in n..8 {
            let i = x_index(j, p, 8) * 2;
            assert_eq!(&out[i..i + 2], &[0, 0], "column {j} position {p}");
        }
    }
    let inv = f32::from_le_bytes(out[8 * k * 2..][..4].try_into().unwrap());
    assert!(inv > 0.0 && inv.log2().fract() == 0.0);
    assert_eq!(scale_offset(k, 8, 0, 2), 8 * k * 2 + 8);
    for j in n..8 {
        assert_eq!(
            &out[scale_offset(k, 8, 0, j)..][..4],
            &[0; 4],
            "scale of column {j}"
        );
    }
    assert_eq!(out.len(), scale_offset(k, 8, 1, 0));
}
