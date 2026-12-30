//! Tests of the Q4_K and Q5_K prompt op: the shapes it takes and its CPU reference, and (ignored,
//! on a GPU of compute capability 12.1) its bits against ggml's.

use super::check::{input, weights};
use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// Qwen3.8-27B's FFN, DeltaNet and attention weights but K and V.
const QWEN: [(i64, i64); 6] = [
    (5120, 17408),
    (17408, 5120),
    (5120, 10240),
    (5120, 6144),
    (6144, 5120),
    (5120, 12288),
];

const TYPES: [ffi::ggml_type; 2] = [types::Q4_K, types::Q5_K];

/// Muse Glimmer 1.5 30B's weights but K and V, `[k, rows]`.
const MUSE: [(i64, i64); 4] = [(6656, 19968), (19968, 6656), (6656, 4096), (4096, 6656)];

fn takes(ty: ffi::ggml_type, k: i64, rows: i64, n: i64) -> bool {
    let block = block_bytes(ty).unwrap_or(144);
    let row = (k / QK) as usize * block;
    let all = row * rows as usize;
    fits(ty, [k, rows, 1, 1], [block, row, all, all], n)
}

#[test]
fn fits_weights_from_their_fewest_columns() {
    for (k, rows) in MUSE.into_iter().chain(QWEN) {
        for (ty, min) in [(types::Q4_K, 33), (types::Q5_K, 512)] {
            assert!(takes(ty, k, rows, min) && takes(ty, k, rows, 4096));
            assert!(!takes(ty, k, rows, min - 1));
        }
        assert!(!takes(types::Q4_0, k, rows, 4096));
    }
    assert!(!takes(types::Q4_K, 6656, 4100, 4096));
    // The head: its last 64 rows are half a tile of ggml's.
    assert!(takes(types::Q4_K, 6656, 202_048, 511));
    assert!(!takes(types::Q4_K, 6656, 202_048, 512));
}

/// Below 512 columns: where ggml splits Muse Glimmer's tiles on a GB10 (48 SMs).
#[test]
fn ggml_splits_few_columns_but_not_the_ffns_wide_pair() {
    for (k, rows) in MUSE {
        for n in [33, 64, 128] {
            assert_eq!(split_ctas_on(k, rows, n, 48), 48, "{k}x{rows} at {n}");
        }
    }
    assert_eq!(split_ctas_on(6656, 202_048, 33, 48), 0);
    assert_eq!(split_ctas_on(6656, 19968, 129, 48), 0);
    assert_eq!(split_ctas_on(6656, 19968, 256, 48), 0);
    assert_eq!(split_ctas_on(19968, 6656, 129, 48), 48);
}

/// Below 512 columns only the weights and sizes the op is faster on.
#[test]
fn few_columns_take_the_op_where_it_pays() {
    let on = |k, rows, n| few_pays(k, rows, n, split_ctas_on(k, rows, n, 48) > 0);
    for (n, gate, down) in [
        (33, true, false),
        (96, true, false),
        (97, false, false),
        (128, false, false),
        (129, true, true),
        (511, true, true),
    ] {
        assert_eq!(on(6656, 19968, n), gate, "gate at {n}");
        assert_eq!(on(19968, 6656, n), down, "down at {n}");
        assert!(on(6656, 202_048, n), "head at {n}");
        // Query and attention output: 15 MB.
        assert!(!on(6656, 4096, n) && !on(4096, 6656, n), "attention at {n}");
    }
    // 64 rows over: only whole tiles.
    assert!(!few_pays(6656, 19968 + 64, 64, true) && few_pays(6656, 19968 + 64, 64, false));
}

/// Every column has a place of its own, in the column tile ggml has it in.
#[test]
fn columns_keep_ggmls_tiles() {
    for n in (33..600).chain([4095]) {
        let tw = tile_cols(n);
        let pad = n_padded(n) as usize;
        let mut seen = vec![false; pad];
        for c in 0..n as usize {
            let at = place(c, tw);
            assert!(!std::mem::replace(&mut seen[at], true), "{n}: {c}");
            assert_eq!(at / 128, c / tw as usize, "{n}: {c}");
        }
        if n < MIN_TOKENS {
            assert_eq!(tw, crate::model::q8_mmq::plan(128, 1024, n, 48).j);
        }
    }
    assert_eq!(
        (tile_cols(33), tile_cols(129), tile_cols(512)),
        (40, 80, 128)
    );
}

/// ggml's plan on a GB10 (48 SMs): a CTA per tile for a whole 4096-token step, not for K and V.
#[test]
fn ggml_runs_a_cta_per_tile_at_4096_tokens() {
    let split = |rows, k, n| crate::model::q8_mmq::plan(rows, k, n, 48).split();
    for (k, rows) in MUSE.into_iter().chain(QWEN) {
        assert!(!split(rows, k, 4096), "{k}x{rows}");
    }
    assert!(split(256, 6656, 4096));
}

/// A group's quantized input fits in the L2 budget, at least one column tile.
#[test]
fn groups_fit_the_l2_budget() {
    for (k, _) in MUSE.into_iter().chain(QWEN) {
        let g = group(k);
        assert!(
            g >= 1 && quant_bytes(k, g * TILE) <= GROUP_BYTES,
            "{k}: {g}"
        );
    }
    assert_eq!(group(1 << 20), 1);
}

fn run(
    ty: ffi::ggml_type,
    build: impl for<'c> Fn(&'c Context, [Tensor<'c>; 4]) -> Tensor<'c>,
    n: i64,
) -> Vec<u8> {
    const K: i64 = 1024;
    let mut cpu = Backend::cpu().unwrap();
    let ctx = Context::new(32, 32);
    let x = ctx.new_tensor(types::F32, &[K, n]).as_input();
    let ws =
        [(K, 256), (K, 256), (256, 128)].map(|(k, rows)| ctx.new_tensor(ty, &[k, rows]).as_input());
    let y = build(&ctx, [x, ws[0], ws[1], ws[2]]).as_output();
    let mut graph = ctx.new_graph(32);
    graph.expand(y);
    ctx.alloc_graph(&graph, ComputeAllocator::new(cpu.buffer_type()))
        .unwrap();
    x.set_f32(&input(K as usize, n as usize, 3));
    for (i, w) in ws.iter().enumerate() {
        // A weight the graph leaves out has no memory.
        if !unsafe { (*w.raw()).data }.is_null() {
            let blocks = (w.ne()[0] / QK * w.ne()[1]) as usize;
            w.set_bytes(&weights(blocks, block_bytes(ty).unwrap(), 40 + i as u64));
        }
    }
    cpu.compute(&graph).unwrap();
    y.bytes()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    (b.chunks(4))
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// The reference is the matmul ggml's CPU backend runs, up to the activations' rounding.
#[test]
fn cpu_mul_mat_is_near_ggmls() {
    let n = 512;
    for ty in TYPES {
        let op = f32s(&run(
            ty,
            |c, [x, w, _, _]| mul_mat_q(c, w, quantize(c, x), n),
            n,
        ));
        let ggml = f32s(&run(ty, |c, [x, w, _, _]| c.mul_mat(w, x), n));
        let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|v| (v * v) as f64).sum::<f64>().sqrt();
        let off = norm(&mut op.iter().zip(&ggml).map(|(a, b)| a - b));
        let all = norm(&mut ggml.iter().copied());
        assert!(off < 0.02 * all, "off by {off} of {all}");
    }
}

/// The same in the pieces of a split grid, and a split sum is its pieces' in the fixup's order.
#[test]
fn cpu_split_mul_mat_is_near_ggmls() {
    for n in [33, 100, 129, 200] {
        let ggml = f32s(&run(types::Q4_K, |c, [x, w, _, _]| c.mul_mat(w, x), n));
        let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|v| (v * v) as f64).sum::<f64>().sqrt();
        let all = norm(&mut ggml.iter().copied());
        let mut outs = Vec::new();
        for ctas in [0, 3, 7] {
            let op = f32s(&run(
                types::Q4_K,
                |c, [x, w, _, _]| mul_mat_as(c, w, quantize(c, x), n, ctas),
                n,
            ));
            let off = norm(&mut op.iter().zip(&ggml).map(|(a, b)| a - b));
            assert!(off < 0.02 * all, "{n}, {ctas}: off by {off} of {all}");
            outs.push(op);
        }
        assert!(outs[0] != outs[1], "{n}: the pieces change the rounding");
    }
}

/// The FFN pair writes the quantization of the SwiGLU of the two matmuls.
#[test]
fn cpu_swiglu_pair_is_the_matmuls_quantized() {
    let n = 513;
    for ty in TYPES {
        let pair = run(
            ty,
            |c, [x, g, u, _]| mul_mat_swiglu_q(c, g, u, quantize(c, x), n),
            n,
        );
        let gate = f32s(&run(
            ty,
            |c, [x, g, _, _]| mul_mat_q(c, g, quantize(c, x), n),
            n,
        ));
        let up = f32s(&run(
            ty,
            |c, [x, _, u, _]| mul_mat_q(c, u, quantize(c, x), n),
            n,
        ));
        let n_pad = n_padded(n) as usize;
        for c in 0..n as usize {
            let at = c * 256..(c + 1) * 256;
            let v: Vec<f32> = (gate[at.clone()].iter().zip(&up[at]))
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let (q, d) = quantize_col(&v);
            let (pq, pd) = get_col(&pair, 256, n_pad, c);
            assert_eq!(q, pq, "column {c}");
            let bits = |d: &[f32]| d.iter().map(|d| d.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&d), bits(&pd), "column {c}");
        }
    }
}

/// Sizes past the op's limits, which the check refuses before it allocates.
#[test]
fn the_check_refuses_sizes_past_the_limits() {
    let mut cpu = Backend::cpu().unwrap();
    let mut refused = |shapes: &[(i64, i64)], ffn, cols: &[i64], groups: &[i64]| {
        check::check(&mut cpu, types::Q4_K, shapes, ffn, cols, groups, 1).unwrap_err()
    };
    for (k, rows, n) in [
        (0, 128, 512),
        (1000, 128, 512),
        (1024, 100, 512),
        (1024, 1 << 24, 512),
        // Past 256 MiB of quantized input.
        (1 << 23, 128, 512),
        (i64::MAX - 255, 128, 512),
    ] {
        assert!(refused(&[(k, rows)], None, &[n], &[0]).contains("past the op's limits"));
    }
    assert!(refused(&[], Some((6656, 19900)), &[512], &[0]).contains("past the op's limits"));
    assert!(refused(&[], Some((512, 1024)), &[512], &[0]).contains("norm"));
    assert!(refused(&[], None, &[512], &[-1]).contains("group"));
    assert!(refused(&[(1024, 128)], None, &[32], &[0]).contains("33 or more"));
    let q5 = check::check(&mut cpu, types::Q5_K, &[(1024, 128)], None, &[511], &[0], 1);
    assert!(q5.unwrap_err().contains("512 or more"));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU (compute capability 12.x)"]
fn cuda_q4k_mm_is_ggml_bit_for_bit() {
    if crate::hw::per_device::cc(0) != Some((12, 1)) {
        println!("skipped: the op runs on compute capability 12.1 only");
        return;
    }
    let mut gpu = crate::ggml::backend_by_name("CUDA0").unwrap();
    let mut cases = Vec::new();
    for (ty, shapes) in [
        (types::Q4_K, &MUSE[..]),
        (types::Q4_K, &QWEN),
        (types::Q5_K, &QWEN),
    ] {
        let ffn = Some(shapes[0]);
        cases
            .extend(check::check(&mut gpu, ty, shapes, ffn, &[1024, 4095, 4096], &[0], 0).unwrap());
        if ty != types::Q4_K {
            continue;
        }
        // Every tile width, one and more column tiles (#1514).
        let few = [
            33, 41, 64, 65, 96, 97, 128, 129, 161, 193, 225, 256, 257, 400, 511,
        ];
        cases.extend(check::check(&mut gpu, ty, shapes, ffn, &few, &[0], 0).unwrap());
    }
    assert!(cases.iter().any(|c| c.taken));
    for c in cases {
        assert!(!c.taken || c.differing == 0, "{} at {}", c.name, c.cols);
    }
}
