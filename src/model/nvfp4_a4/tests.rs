use super::*;
use crate::ggml::{Backend, ComputeAllocator};

#[test]
fn e4m3_round_trips_every_finite_code() {
    for b in 0..=0x7eu8 {
        assert_eq!(e4m3(e4m3_value(b)), b, "code {b:#04x}");
    }
    assert_eq!(e4m3_value(0x7e), 448.0);
    assert_eq!(e4m3_value(0x01), 2f32.powi(-9));
    assert_eq!(e4m3_value(0x08), 2f32.powi(-6));
}

#[test]
fn e4m3_rounds_to_nearest_even_and_saturates() {
    // 1 + 1/16 lies between 1 (0x38) and 1.125 (0x39): the even mantissa wins.
    assert_eq!(e4m3(1.0625), 0x38);
    assert_eq!(e4m3(1.1875), 0x3a);
    assert_eq!(e4m3(1.07), 0x39);
    // Subnormals in steps of 2^-9: half a step rounds to 0, one and a half to 2.
    assert_eq!(e4m3(2f32.powi(-10)), 0);
    assert_eq!(e4m3(3.0 * 2f32.powi(-10)), 2);
    // The largest subnormal rounds up into the normals.
    assert_eq!(e4m3(7.75 * 2f32.powi(-9)), 0x08);
    // Just below a power of two rounds up to it.
    assert_eq!(e4m3(255.99998), e4m3(256.0));
    assert_eq!(e4m3(447.0), 0x7e);
    assert_eq!(e4m3(1.0e9), 0x7e);
    assert_eq!(e4m3(0.0), 0);
}

#[test]
fn e2m1_rounds_to_nearest_even_and_saturates() {
    let cases = [
        (0.0, 0.0),
        (0.25, 0.0),
        (0.26, 0.5),
        (0.75, 1.0),
        (1.25, 1.0),
        (1.3, 1.5),
        (1.75, 2.0),
        (2.5, 2.0),
        (2.6, 3.0),
        (3.5, 4.0),
        (5.0, 4.0),
        (5.1, 6.0),
        (100.0, 6.0),
    ];
    for (v, want) in cases {
        assert_eq!(e2m1_value(e2m1(v)), want, "{v}");
        assert_eq!(e2m1_value(e2m1(-v)), -want, "-{v}");
    }
    assert_eq!(e2m1(-0.1), 8, "negative values keep their sign at zero");
}

#[test]
fn quantize_packs_like_ggml_nvfp4() {
    // Element j of a sub-block in the low, j + 8 in the high nibble of byte j.
    // amax 2.625 = 2688 / 1024: decode scale 2^-10, the sub-block's scale 448, so 2.625 is
    // code 6 and -1.3125 code -3, all exact.
    let x: Vec<f32> = (0..16)
        .map(|i| if i < 8 { 2.625 } else { -1.3125 })
        .collect();
    let q = quantize(&x);
    assert_eq!(q.scales, vec![0x7e]);
    assert_eq!(q.dec, 2f32.powi(-10));
    // 6 is code 7, -3 is code 13 (sign bit and 5).
    assert_eq!(q.codes, vec![0xd7; 8]);
    assert_eq!(dequantize(&q), x);
}

#[test]
fn quantize_zero_rows_and_sub_blocks() {
    let q = quantize(&[0.0; 64]);
    assert!(q.codes.iter().all(|&c| c == 0) && q.scales.iter().all(|&s| s == 0));
    assert_eq!(q.dec, 0.0);
    let mut x = vec![0.0f32; 32];
    x[20] = 2.625;
    let q = quantize(&x);
    assert_eq!(q.scales[0], 0);
    assert_eq!(dequantize(&q), x);
}

#[test]
fn quantize_error_is_small_and_the_scale_search_helps() {
    // Each value is within two units of its sub-block's scale (half an E2M1 step, or a
    // saturated largest element when a smaller scale wins), the row's RMS error is a few
    // percent, and no sub-block is worse than with its scale rounded to nearest.
    let mut s = 0x1234_5678u32;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        (s as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let x: Vec<f32> = (0..1024)
        .map(|i| next() * if i % 64 < 16 { 50.0 } else { 0.3 })
        .collect();
    let q = quantize(&x);
    let y = dequantize(&q);
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let (enc, enc16) = (2688.0 / amax, 448.0 / amax);
    let (mut err2, mut sum2) = (0f64, 0f64);
    for (sb, (xs, ys)) in x.chunks(16).zip(y.chunks(16)).enumerate() {
        let unit = e4m3_value(q.scales[sb]) * q.dec;
        let mut chosen = 0f64;
        for (a, b) in xs.iter().zip(ys) {
            assert!((a - b).abs() <= 2.0 * unit, "{a} vs {b}");
            chosen += ((a - b) as f64).powi(2);
            err2 += ((a - b) as f64).powi(2);
            sum2 += (*a as f64).powi(2);
        }
        // The same sub-block with the scale rounded to nearest.
        let bmax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
        let sf = e4m3_value(e4m3(bmax * enc16));
        let nearest: f64 = xs
            .iter()
            .map(|&a| {
                let qs = if sf > 0.0 { enc / sf } else { 0.0 };
                let b = e2m1_value(e2m1(a * qs)) * sf * q.dec;
                ((a - b) as f64).powi(2)
            })
            .sum();
        assert!(
            chosen <= nearest * 1.0001 + 1e-12,
            "sub-block {sb}: {chosen} > {nearest}"
        );
    }
    assert!(
        (err2 / sum2).sqrt() < 0.1,
        "RMS error {}",
        (err2 / sum2).sqrt()
    );
}

#[test]
fn scratch_layout_is_aligned() {
    assert_eq!(q_strides(64), (128, 16));
    assert_eq!(q_strides(2688), (1408, 176));
    let (offs, total) = layout(1856 * 4 * 6, 300, 2688, 129 + 1800);
    for o in offs {
        assert_eq!(o % 256, 0);
    }
    assert!(offs[0] >= 1856 * 4 * 6);
    assert_eq!(offs[1] - offs[0], (300 * 1408usize).div_ceil(256) * 256);
    assert_eq!(total, offs[3] + (129 + 1800) * 4);
}

#[test]
fn token_tiles() {
    assert_eq!(tokens_tile(1), 2);
    assert_eq!(tokens_tile(32), 2);
    assert_eq!(tokens_tile(33), 4);
    assert_eq!(tokens_tile(64), 4);
    assert_eq!(tokens_tile(65), 8);
    assert_eq!(tokens_tile(4096), 8);
}

#[test]
fn decode_kernel_tiles_and_shapes() {
    assert_eq!(mv_tokens_tile(1), 1);
    assert_eq!(mv_tokens_tile(8), 1);
    assert_eq!(mv_tokens_tile(9), 2);
    assert_eq!(mv_tokens_tile(16), 2);
    assert_eq!(mv_tokens_tile(17), 4);
    assert_eq!(mv_tokens_tile(64), 4);
    // The SwiGLU's row tiles pair the gate's rows with the up's: 2 or 4; otherwise 1 or 2. The
    // kernel splits k over 2, 4 or 8 warps, the same for a given k (its sums depend on k alone).
    for k in [256, 640, 1024, 1088, 2560, 4096] {
        let Grouped::Mv { rt, kw } = mv_shape(k, true) else {
            panic!()
        };
        assert!([2, 4].contains(&rt) && [2, 4, 8].contains(&kw));
        let Grouped::Mv { rt: rt1, kw: kw1 } = mv_shape(k, false) else {
            panic!()
        };
        assert!([1, 2].contains(&rt1) && kw1 == kw, "kw depends on k only");
    }
    assert_eq!(mv_shape(640, false), Grouped::Mv { rt: 1, kw: 2 });
    assert_eq!(mv_shape(2560, true), Grouped::Mv { rt: 2, kw: 8 });
}

/// [`sum_rms_quant_op`] refuses rows the CUDA kernel does not quantize whole (#1133): a
/// 65-wide row would leave its last value out of every block.
#[test]
#[should_panic(expected = "rows of a multiple of 64 values")]
fn sum_quant_rejects_partial_rows() {
    let ctx = Context::new(8, 0);
    let srcs = [ctx.new_tensor(types::F32, &[65, 2])];
    let res = ctx.new_tensor(types::F32, &[65, 2]);
    let w = ctx.new_tensor(types::F32, &[65]);
    sum_rms_quant_op(&ctx, &srcs, res, w, 1e-6);
}

/// [`sum_rms_quant_op`] packs a strided norm weight (#1133): on the CPU the same bytes as the
/// weight stored contiguously, for widths 64 to 8192.
#[test]
fn sum_quant_packs_a_strided_weight() {
    use crate::ggml::{Backend, ComputeAllocator};
    for k in [64i64, 512, 8192] {
        let c = Context::new(8, 0);
        let t = |ne: &[i64]| c.new_tensor(types::F32, ne);
        sum_rms_quant_op(&c, &[t(&[k, 2])], t(&[k, 2]), t(&[k]), 1e-6);
    }
    let mut cpu = Backend::cpu().unwrap();
    let (k, n) = (128usize, 3usize);
    let ctx = Context::new(16, 16);
    let srcs: Vec<_> = (0..2)
        .map(|_| ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input())
        .collect();
    let res = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
    let w = ctx.new_tensor(types::F32, &[k as i64]).as_input();
    // Column 0 of an F32 [2, k]: [k, 1] with a stride of 8 bytes; column 1 is noise.
    let m = ctx.new_tensor(types::F32, &[2, k as i64]).as_input();
    let ws = ctx.transpose(ctx.view_2d(m, [1, k as i64], 8, 0));
    assert!(!ws.is_contiguous());
    let plain = sum_rms_quant_op(&ctx, &srcs, res, w, 1e-6).as_output();
    let packed = sum_rms_quant_op(&ctx, &srcs, res, ws, 1e-6).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(plain);
    graph.expand(packed);
    ctx.alloc_graph(&graph, ComputeAllocator::new(cpu.buffer_type()))
        .unwrap();
    let value = |i: usize, s: usize| ((i * 7 + s * 13) % 97) as f32 * 0.03 - 1.4;
    for (j, t) in srcs.iter().chain([&res]).enumerate() {
        t.set_f32(&(0..k * n).map(|i| value(i, j)).collect::<Vec<_>>());
    }
    let wv: Vec<f32> = (0..k).map(|i| 0.5 + i as f32 * 0.01).collect();
    w.set_f32(&wv);
    m.set_f32(&wv.iter().flat_map(|&v| [v, -9.0 - v]).collect::<Vec<_>>());
    cpu.compute(&graph).unwrap();
    assert_eq!(plain.bytes(), packed.bytes());
}

#[test]
fn combine_chunks_keep_every_launch_inside_grid_y() {
    let chunks = |n: i64| combine_chunks(n).collect::<Vec<_>>();
    assert!(chunks(0).is_empty());
    assert_eq!(chunks(1), [(0, 1)]);
    assert_eq!(chunks(65535), [(0, 65535)]);
    assert_eq!(chunks(65536), [(0, 65535), (65535, 1)]);
    assert_eq!(chunks(65537), [(0, 65535), (65535, 2)]);
    assert_eq!(chunks(2 * 65535), [(0, 65535), (65535, 65535)]);
    // The ranges cover every token once, in order, each within the y limit.
    for n in [3, 65534, 65535, 65536, 65537, 131071, 200_000] {
        let mut next = 0;
        for (t0, nt) in combine_chunks(n) {
            assert_eq!(t0, next);
            assert!(
                (1..=MAX_GRID_Y).contains(&nt),
                "{n} tokens: a launch of {nt}"
            );
            next = t0 + nt;
        }
        assert_eq!(next, n);
    }
}

/// #1456: ids of -1 (`nvfp4_mm::skips`, `--tp-moe-ep`'s other ranks' experts) with BF16 rows on
/// `backend`, from the W4A4 pair of ops, from the SwiGLU that leaves its rows quantized, and from
/// the W4A16 ops, for experts of `k` x `m` and `n_used` of `n_expert` a token: a skipped pair's
/// down row is zeros, every other pair's has the bits of the same routing with those experts
/// here.
fn check_bf16_skips(
    backend: &mut Backend,
    (k, m, n_expert): (usize, usize, usize),
    (n_used, n_tok): (usize, usize),
) {
    use crate::model::nvfp4_mm::{self, skips};
    let weights = Context::new(4, 0);
    let w = [(k, m, 0), (k, m, 5), (m, k, 11)].map(|(k, m, seed)| {
        let w = weights.new_tensor(types::NVFP4, &[k as i64, m as i64, n_expert as i64]);
        (w, seed)
    });
    weights.alloc_tensors(backend.buffer_type()).unwrap();
    let [wg, wu, wd] = w.map(|(w, seed)| {
        let bytes: Vec<u8> = (0..w.nbytes() / 36)
            .flat_map(|i| {
                let mut b = [0u8; 36];
                b[..4].copy_from_slice(&[0x30, 0x38, 0x28, 0x34]);
                for (j, v) in b[4..].iter_mut().enumerate() {
                    *v = (((i + seed) * 7 + j * 13) % 251) as u8;
                }
                b
            })
            .collect();
        w.set_bytes(&bytes);
        w
    });
    let ctx = Context::new(96, 128);
    let x = ctx
        .new_tensor(types::F32, &[k as i64, 1, n_tok as i64])
        .as_input();
    let [ids, skipped] = [0, 1].map(|_| {
        ctx.new_tensor(types::I32, &[n_used as i64, n_tok as i64])
            .as_input()
    });
    let f32_of = |t| ctx.cast(ctx.cont(t), types::F32).as_output();
    let pair = |path: usize| {
        let down = |ids, mark: bool| {
            let mark = |t| if mark { skips(t) } else { t };
            f32_of(mark(match path {
                0 => {
                    let act = mark(swiglu_id_out(&ctx, wg, wu, x, ids, None, None, true));
                    mul_mat_id_act(&ctx, wd, act, ids, None, Act::Bf16)
                }
                1 => {
                    let act = mark(swiglu_id_quantized(&ctx, wg, wu, x, ids, None, None));
                    mul_mat_id_quantized(&ctx, wd, act, ids, None, Act::Bf16)
                }
                _ => {
                    let act = mark(nvfp4_mm::swiglu_id(&ctx, wg, wu, x, ids, None, None));
                    nvfp4_mm::mul_mat_id_act(&ctx, wd, act, ids, None, Act::Bf16)
                }
            }))
        };
        [down(ids, false), down(skipped, true)]
    };
    let outs = [0, 1, 2].map(pair);
    let mut graph = ctx.new_graph(96);
    for t in outs.iter().flatten() {
        graph.expand(*t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let xs: Vec<f32> = (0..k * n_tok)
        .map(|i| ((i * 37) % 17) as f32 / 8.0 - 1.0)
        .collect();
    x.set_f32(&xs);
    // Distinct experts a token, spread over all of them.
    let routing: Vec<i32> = (0..n_tok * n_used)
        .map(|i| ((i / n_used * 3 + i % n_used * 5 + 1) % n_expert) as i32)
        .collect();
    // A rank holding the first half of the experts: the others' ids -1.
    let half = (n_expert / 2) as i32;
    let slots: Vec<i32> = routing
        .iter()
        .map(|&e| if e < half { e } else { -1 })
        .collect();
    assert!(slots.contains(&-1) && slots.iter().any(|&e| e >= 0));
    ids.set_i32(&routing);
    skipped.set_i32(&slots);
    backend.compute(&graph).unwrap();
    for (path, [all, own]) in outs.into_iter().enumerate() {
        let (all, own) = (all.to_f32(), own.to_f32());
        let (mut wrong, mut unzeroed) = (0, 0);
        for (q, &e) in slots.iter().enumerate() {
            let (all, own) = (&all[q * k..][..k], &own[q * k..][..k]);
            if e < 0 {
                unzeroed += usize::from(own.iter().any(|&v| v != 0.0));
            } else {
                assert!(all.iter().any(|&v| v != 0.0), "path {path}, pair {q}");
                let same = all.iter().zip(own).all(|(a, b)| a.to_bits() == b.to_bits());
                wrong += usize::from(!same);
            }
        }
        assert_eq!(
            (wrong, unzeroed),
            (0, 0),
            "path {path}: rows (wrong, not zero)"
        );
    }
}

/// [`check_bf16_skips`] on the CPU, the reference.
#[test]
fn skipped_ids_with_bf16_rows_give_zero_rows_and_keep_the_others() {
    check_bf16_skips(&mut Backend::cpu().unwrap(), (128, 64, 8), (2, 4));
}

/// [`check_bf16_skips`] on the GPU at Qwen3.8-Flash-Next's expert shape, with 256 pairs an
/// expert: the default token tiles, then both activation-stationary ones.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU (compute capability 12.x)"]
fn cuda_skipped_ids_with_bf16_rows_give_zero_rows_and_keep_the_others() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    if !device_supported() {
        // The FP4 kernels are traps in older GPUs' code: a launch is an Xid 43 there.
        eprintln!("skipped: this GPU does not run the W4A4 kernels");
        return;
    }
    for on in [false, true] {
        set_expert_stationary(on);
        set_gateup_stationary(on);
        check_bf16_skips(&mut gpu, (2560, 640, 8), (2, 1024));
    }
    set_expert_stationary(false);
    set_gateup_stationary(false);
}
