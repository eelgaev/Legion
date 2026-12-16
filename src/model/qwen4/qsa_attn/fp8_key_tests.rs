//! The indexer's FP8 pool keys (#1378, `legion serve --qsa-index-keys fp8`): the copies' codes
//! and scales, and the CPU scores ops reading them.

use super::tests::cpu;
use super::*;
use crate::ggml::ComputeAllocator;
use crate::model::fp8::e4m3_to_f32;

use super::bench::{f16_bytes, noise};

fn bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

/// A key's copy: scale amax / 448, the largest value's code ±448, every value within half an
/// E4M3 step of its own (scaled); an all-zero key has scale 0 and zero codes.
#[test]
fn key_fp8_row_rounds_each_value_to_e4m3() {
    let key: Vec<f32> = noise(128, 7).iter().map(|x| x * 3.0).collect();
    let mut codes = [0u8; 128];
    let s = key_fp8_row(&key, &mut codes);
    let amax = key.iter().fold(0f32, |m, x| m.max(x.abs()));
    assert_eq!(s, amax / 448.0);
    let big = key.iter().position(|x| x.abs() == amax).unwrap();
    assert_eq!(e4m3_to_f32(codes[big]).abs(), 448.0);
    for (i, (&x, &c)) in key.iter().zip(&codes).enumerate() {
        let v = x / s;
        let got = e4m3_to_f32(c);
        // Three mantissa bits: half a step is 2^-4 of the value's binade (2^-10 below 2^-6).
        let half = (v.abs().log2().floor().max(-6.0) - 4.0).exp2();
        assert!((got - v).abs() <= half * 1.0001, "dim {i}: {v} -> {got}");
    }
    let mut zero = [1u8; 128];
    assert_eq!(key_fp8_row(&[0.0; 128], &mut zero), 0.0);
    assert!(zero.iter().all(|&c| c == 0));
}

/// The copies [`key_fp8`] writes (codes of pool key `c` from row `c` of 32-byte rows, its scale
/// at `c / 4`), and [`scores_dec_keys`] / [`scores_exact_keys`] reading them on the CPU: each
/// visible pool's score is the F16 op's over the codes' values, times the scale; -inf outside
/// a token's pools. Close to the F16 keys' scores.
#[test]
fn cpu_fp8_keys_score_their_codes() {
    let (d, nh, ng, kpool) = (128i64, 4i64, 8i64, 4usize);
    let (n_pool, rows) = (40i64, 4 * 48i64);
    let ctx = Context::new(32, 32);
    let pooled = ctx.new_tensor(types::F16, &[d, rows]).as_input();
    let codes = ctx
        .new_tensor(types::I8, &[d / kpool as i64, rows + kpool as i64])
        .as_input();
    let scales = ctx
        .new_tensor(types::F32, &[rows / kpool as i64 + 1])
        .as_input();
    let new_rows = ctx.new_tensor(types::I64, &[n_pool]).as_input();
    let q = ctx.new_tensor(types::F32, &[d, nh, ng]).as_input();
    let cells = ctx.new_tensor(types::I32, &[n_pool]).as_input();
    let w = ctx.new_tensor(types::F32, &[nh, ng]).as_input();
    let vis = ctx.new_tensor(types::I32, &[2, ng]).as_input();
    let bias = ctx.new_tensor(types::F32, &[n_pool]).as_input();
    let f = Fp8Keys {
        codes,
        scales,
        kpool,
    };
    let write = key_fp8(&ctx, f, pooled, pooled, new_rows);
    let dec = scores_dec_keys(&ctx, q, pooled, cells, w, vis, bias, Some(f)).as_output();
    let ex = scores_exact_keys(&ctx, q, pooled, Some(cells), w, vis, bias, true, Some(f));
    let ex = ex.as_output();
    let ex_top = top_k(&ctx, ex, 8).as_output();
    // The fused scores + top-k with the FP8 keys (#1378): the same scores, the same picks.
    let (fs, _, ft) = score_top_k_rows(&ctx, q, pooled, cells, w, vis, bias, 8, Some(f));
    let (fs, ft) = (fs.as_output(), ft.as_output());
    let plain = scores_dec(&ctx, q, pooled, cells, w, vis, bias).as_output();
    let mut g = ctx.new_graph(32);
    g.expand(write);
    g.expand(dec);
    g.expand(ex);
    g.expand(ex_top);
    g.expand(fs);
    g.expand(ft);
    g.expand(plain);
    let mut be = cpu();
    ctx.alloc_graph(&g, ComputeAllocator::new(be.buffer_type()))
        .unwrap();
    let keys: Vec<f32> = noise((d * rows) as usize, 41)
        .iter()
        .map(|x| x * 2.0)
        .collect();
    pooled.set_bytes(&f16_bytes(&keys));
    codes.set_bytes(&vec![0u8; codes.nbytes()]);
    scales.set_f32(&vec![0.0; scales.ne()[0] as usize]);
    // Pool j's key in the last cell of a pool, as the packed caches keep them.
    let c: Vec<i32> = (0..n_pool)
        .map(|j| ((j * 7 + 3) % (rows / 4)) as i32 * 4 + 3)
        .collect();
    cells.set_bytes(&bytes(&c));
    let r: Vec<u8> = c.iter().flat_map(|&x| (x as i64).to_ne_bytes()).collect();
    new_rows.set_bytes(&r);
    let qv = noise((d * nh * ng) as usize, 42);
    q.set_f32(&qv);
    w.set_f32(&vec![1.0 / (d as f32).sqrt(); (nh * ng) as usize]);
    let v: Vec<i32> = (0..ng as i32)
        .flat_map(|t| [t, n_pool as i32 - t])
        .collect();
    vis.set_bytes(&bytes(&v));
    bias.set_f32(&vec![0.0; n_pool as usize]);
    be.compute(&g).unwrap();
    let (got, exact, f16) = (dec.to_f32(), ex.to_f32(), plain.to_f32());
    let (fused_rows, row) = (fs.to_f32(), fs.ne()[0] as usize);
    let fused: Vec<f32> = (0..ng as usize)
        .flat_map(|t| fused_rows[t * row..][..n_pool as usize].to_vec())
        .collect();
    assert_eq!(
        fused.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        exact.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    let sorted = |t: Tensor<'_>| -> Vec<Vec<i32>> {
        let v = t.to_i32();
        v.chunks(8)
            .map(|c| {
                let mut c = c.to_vec();
                c.sort();
                c
            })
            .collect()
    };
    assert_eq!(sorted(ft), sorted(ex_top));
    let code_bytes = codes.bytes();
    let sc = scales.to_f32();
    let (d, nh) = (d as usize, nh as usize);
    let mut worst = 0f32;
    for t in 0..ng as usize {
        for j in 0..n_pool as usize {
            let at = t * n_pool as usize + j;
            if (j as i32) < v[2 * t] || (j as i32) >= v[2 * t + 1] {
                assert_eq!(got[at], f32::NEG_INFINITY);
                assert_eq!(exact[at], f32::NEG_INFINITY);
                continue;
            }
            let cj = c[j] as usize;
            let key: Vec<f32> = code_bytes[cj * d / kpool..][..d]
                .iter()
                .map(|&b| e4m3_to_f32(b))
                .collect();
            let s = sc[cj / kpool];
            let wt = vec![1.0 / (d as f32).sqrt(); nh];
            let want = score_dec_row(&qv[t * nh * d..][..nh * d], &key, &wt) * s;
            assert_eq!(got[at], want, "token {t} pool {j}");
            assert!(
                (exact[at] - want).abs() <= 1e-5 * (1.0 + want.abs()),
                "token {t} pool {j}"
            );
            worst = worst.max((got[at] - f16[at]).abs());
        }
    }
    // E4M3 keys move a score by a few percent of the scores' scale at most.
    let span = f16
        .iter()
        .filter(|x| x.is_finite())
        .fold(0f32, |m, x| m.max(x.abs()));
    assert!(worst <= 0.1 * span, "{worst} vs {span}");
}
