//! `router_mv` against ggml's matmul and the fused router ops it replaces: on the CPU with
//! values whose sums are exact in any order; on CUDA (ignored tests) bit for bit.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};
use crate::model::core::fused;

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

fn i32s(t: Tensor<'_>) -> Vec<i32> {
    t.bytes()
        .chunks(4)
        .map(|b| i32::from_ne_bytes(b.try_into().unwrap()))
        .collect()
}

/// Outputs of the op and of ggml's matmul plus `fused::router` for `n` tokens.
struct Case {
    logits: Vec<f32>,
    ids: Vec<i32>,
    w: Vec<f32>,
    ref_logits: Vec<f32>,
    ref_ids: Vec<i32>,
    ref_w: Vec<f32>,
}

/// The op and the chain on `backend` over `k_embd`-wide rows of `n_expert` experts, top `k`.
/// `exact`: small integers in the weight and halves in `x`, so every order sums exactly.
fn case(backend: &mut Backend, k_embd: i64, n_expert: i64, k: i64, n: i64, exact: bool) -> Case {
    let ctx = Context::new(32, 64);
    let w = ctx.new_tensor(types::F32, &[k_embd, n_expert]).as_input();
    let x = ctx.new_tensor(types::F32, &[k_embd, n]).as_input();
    let (logits, ids, wts) = router_mv(&ctx, w, x, k, 5);
    let ref_logits = ctx.mul_mat(w, x);
    let (ref_ids, ref_w) = fused::router(&ctx, ref_logits, k);
    // The op's outputs are contiguous views of its node.
    let outs = [
        logits.as_output(),
        ids.as_output(),
        wts.as_output(),
        ref_logits.as_output(),
        ref_ids.as_output(),
        ref_w.as_output(),
    ];
    let mut graph = ctx.new_graph(64);
    for t in outs {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let (wv, xv) = (
        noise((k_embd * n_expert) as usize, 11),
        noise((k_embd * n) as usize, 12),
    );
    if exact {
        w.set_f32(&wv.iter().map(|v| (v * 8.0).round()).collect::<Vec<_>>());
        x.set_f32(
            &xv.iter()
                .map(|v| (v * 4.0).round() / 2.0)
                .collect::<Vec<_>>(),
        );
    } else {
        w.set_f32(&wv.iter().map(|v| v * 0.05).collect::<Vec<_>>());
        x.set_f32(&xv);
    }
    backend.compute(&graph).unwrap();
    Case {
        logits: outs[0].to_f32(),
        ids: i32s(outs[1]),
        w: outs[2].to_f32(),
        ref_logits: outs[3].to_f32(),
        ref_ids: i32s(outs[4]),
        ref_w: outs[5].to_f32(),
    }
}

#[test]
fn router_mv_is_the_matmul_and_the_router() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    // Integer logits tie often: the order of ties is the router's (the lower id first).
    for (k_embd, n_expert, k, n) in [(256, 512, 10, 1), (64, 64, 8, 3), (2, 33, 1, 2)] {
        let c = case(&mut backend, k_embd, n_expert, k, n, true);
        let at = format!("{k_embd} x {n_expert}, top {k}, {n} tokens");
        assert_eq!(c.logits, c.ref_logits, "{at}: logits");
        assert_eq!(c.ids, c.ref_ids, "{at}: ids");
        assert_eq!(c.w, c.ref_w, "{at}: weights");
    }
}

#[test]
fn fits_takes_mul_mat_vec_f_shapes_only() {
    // Each check makes its tensors: ~30 with the BF16 cases.
    let ctx = Context::new(64, 16);
    let w = ctx.new_tensor(types::F32, &[2560, 512]);
    let x = |n: i64| ctx.new_tensor(types::F32, &[2560, n]);
    for n in 1..=MAX_TOKENS {
        assert!(fits(w, x(n), 10), "{n} tokens");
    }
    // ggml runs 4 tokens on mul_mat_f<float>, other bits.
    assert!(!fits_up_to(w, x(MAX_TOKENS + 1), 10, MAX_TOKENS));
    // top k of the experts there are
    assert!(!fits(w, x(1), 0));
    assert!(!fits(w, x(1), 513));
    // more experts than one warp's lanes hold
    assert!(!fits(ctx.new_tensor(types::F32, &[2560, 1024]), x(1), 10));
    // an odd row (float2 loads), an F16 weight, a mismatched input
    assert!(!fits(
        ctx.new_tensor(types::F32, &[63, 64]),
        ctx.new_tensor(types::F32, &[63, 1]),
        4
    ));
    assert!(!fits(ctx.new_tensor(types::F16, &[2560, 512]), x(1), 10));
    assert!(!fits(w, ctx.new_tensor(types::F32, &[2048, 1]), 10));
    // A router's BF16 copy (#836) of the same shapes.
    let wb = ctx.new_tensor(types::BF16, &[2560, 512]);
    for n in 1..=MAX_TOKENS {
        assert!(fits(wb, x(n), 10), "BF16, {n} tokens");
    }
    assert!(!fits_up_to(wb, x(MAX_TOKENS + 1), 10, MAX_TOKENS));
    assert!(!fits(
        ctx.new_tensor(types::BF16, &[63, 64]),
        ctx.new_tensor(types::F32, &[63, 1]),
        4
    ));
}

/// The op's outputs (logits, ids, weights) over an F32 router whose values are all exact in
/// BF16 and over its BF16 copy ([`super::super::router_bf16`]), `n` tokens.
fn wide_case(backend: &mut Backend, k_embd: i64, n_expert: i64, k: i64, n: i64) -> [Vec<u32>; 6] {
    let ctx = Context::new(32, 64);
    let wf = ctx.new_tensor(types::F32, &[k_embd, n_expert]).as_input();
    let wb = ctx.new_tensor(types::BF16, &[k_embd, n_expert]).as_input();
    let x = ctx.new_tensor(types::F32, &[k_embd, n]).as_input();
    let (l, i, w) = router_mv(&ctx, wf, x, k, 5);
    let (lb, ib, wbt) = router_mv(&ctx, wb, x, k, 6);
    let outs = [l, i, w, lb, ib, wbt].map(|t| t.as_output());
    let mut graph = ctx.new_graph(64);
    for t in outs {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // F32 values truncated to BF16 (scaled like a router's).
    let vals: Vec<f32> = noise((k_embd * n_expert) as usize, 21)
        .iter()
        .map(|v| f32::from_bits((v * 0.05).to_bits() & 0xffff_0000))
        .collect();
    let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    wf.set_bytes(&f32_bytes);
    wb.set_bytes(&super::super::router_bf16::bf16_copy(&f32_bytes).expect("exact"));
    x.set_f32(&noise((k_embd * n) as usize, 22));
    backend.compute(&graph).unwrap();
    outs.map(|t| {
        t.bytes()
            .chunks(4)
            .map(|b| u32::from_ne_bytes(b.try_into().unwrap()))
            .collect()
    })
}

#[test]
fn bf16_copy_gives_the_f32_routers_bits() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    for (k_embd, n_expert, k, n) in [(256, 512, 10, 1), (64, 64, 8, 3), (2, 33, 1, 2)] {
        let [l, i, w, lb, ib, wb] = wide_case(&mut backend, k_embd, n_expert, k, n);
        let at = format!("{k_embd} x {n_expert}, top {k}, {n} tokens");
        assert_eq!(l, lb, "{at}: logits");
        assert_eq!(i, ib, "{at}: ids");
        assert_eq!(w, wb, "{at}: weights");
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_bf16_copy_gives_the_f32_routers_bits() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    if !device_supported() {
        return;
    }
    for (k_embd, n_expert, k, n) in [
        (2560, 512, 10, 1),
        (2560, 512, 10, 2),
        (2560, 512, 10, 3),
        (2048, 256, 8, 3),
        (96, 33, 1, 2),
    ] {
        let [l, i, w, lb, ib, wb] = wide_case(&mut gpu, k_embd, n_expert, k, n);
        let at = format!("{k_embd} x {n_expert}, top {k}, {n} tokens");
        assert_eq!(l, lb, "{at}: logits");
        assert_eq!(i, ib, "{at}: ids");
        assert_eq!(w, wb, "{at}: weights");
    }
}

#[test]
fn off_by_switch() {
    let ctx = Context::new(16, 16);
    let w = ctx.new_tensor(types::F32, &[2560, 512]);
    let x = ctx.new_tensor(types::F32, &[2560, 1]);
    set_router_mv(false);
    assert!(!takes(w, x, 10, 0));
    set_router_mv(true);
    // Without CUDA the op is never taken.
    if !cfg!(feature = "cuda") {
        assert!(!takes(w, x, 10, 0));
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_router_mv_is_ggml_bit_for_bit() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    if !device_supported() {
        return;
    }
    for (k_embd, n_expert, k, n) in [
        (2560, 512, 10, 1),
        (2560, 512, 10, 2),
        (2560, 512, 10, 3),
        (2048, 256, 8, 3),
        (4096, 128, 8, 1),
        (96, 33, 1, 2),
        // the weights from the picked logits a warp holds (k <= 32), and the reads above that
        (2560, 512, 32, 3),
        (512, 64, 33, 2),
    ] {
        let c = case(&mut gpu, k_embd, n_expert, k, n, false);
        let at = format!("{k_embd} x {n_expert}, top {k}, {n} tokens");
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&c.logits), bits(&c.ref_logits), "{at}: logits");
        assert_eq!(c.ids, c.ref_ids, "{at}: ids");
        assert_eq!(bits(&c.w), bits(&c.ref_w), "{at}: weights");
    }
}

/// Programmatic dependent launch: compute capability 12.x always, 9.0 only under `--hopper-pdl`
/// (off by default), nothing else either way.
#[test]
fn pdl_on_12x_and_opt_in_hopper_only() {
    assert!(!hopper_pdl());
    for hopper in [false, true] {
        for cc in [120, 121] {
            assert!(pdl_cc_with(cc, hopper));
        }
        for cc in [70, 75, 80, 86, 87, 89, 100, 103, 110] {
            assert!(!pdl_cc_with(cc, hopper), "cc {cc}");
        }
        assert_eq!(pdl_cc_with(90, hopper), hopper);
    }
}

/// The router's side stream is automatic on an RTX 40 (8.9) only, where it was measured.
#[test]
fn side_stream_on_an_rtx_40_only() {
    assert!(side_cc(Some(89)));
    for cc in [70, 75, 80, 86, 87, 90, 100, 120, 121] {
        assert!(!side_cc(Some(cc)), "cc {cc}");
    }
    assert!(!side_cc(None));
}

/// `f32_mv` on the CPU: plain F32 sums in row order, as ggml's CPU matmul of exact values.
#[test]
fn f32_mv_is_the_matmul_on_the_cpu() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    let (k_embd, m, n) = (64, 3, 6);
    let ctx = Context::new(16, 64);
    let w = ctx.new_tensor(types::F32, &[k_embd, m]).as_input();
    let x = ctx.new_tensor(types::F32, &[k_embd, n]).as_input();
    let out = f32_mv(&ctx, w, x).as_output();
    let want = ctx.mul_mat(w, x).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(out);
    graph.expand(want);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let wv: Vec<f32> = noise((k_embd * m) as usize, 31)
        .iter()
        .map(|v| (v * 8.0).round())
        .collect();
    let xv: Vec<f32> = noise((k_embd * n) as usize, 32)
        .iter()
        .map(|v| (v * 4.0).round() / 2.0)
        .collect();
    w.set_f32(&wv);
    x.set_f32(&xv);
    backend.compute(&graph).unwrap();
    assert_eq!(out.to_f32(), want.to_f32());
}

/// Up to 8 tokens with `--exact-f32-rows`, 3 without; `f32_mv` only from 4 tokens on and only
/// with it (never without CUDA).
#[test]
fn exact_rows_widen_the_op_to_8_tokens() {
    let ctx = Context::new(16, 16);
    let w = ctx.new_tensor(types::F32, &[2048, 256]);
    let g = ctx.new_tensor(types::F32, &[2048, 1]);
    let x = |n: i64| ctx.new_tensor(types::F32, &[2048, n]);
    for n in 1..=EXACT_MAX_TOKENS {
        assert!(fits_up_to(w, x(n), 8, EXACT_MAX_TOKENS), "{n} tokens");
        assert_eq!(fits_up_to(w, x(n), 8, MAX_TOKENS), n <= MAX_TOKENS);
    }
    assert!(!fits_up_to(w, x(9), 8, EXACT_MAX_TOKENS));
    assert!(!fits_up_to(w, x(9), 8, 64));
    if !cfg!(feature = "cuda") {
        assert!(!exact_rows());
        assert_eq!(max_tokens(), MAX_TOKENS);
        assert!(!f32_mv_takes(g, x(4)));
    }
    assert!(exact_cc(Some(89)));
    for cc in [70, 75, 80, 86, 90, 100, 121] {
        assert!(!exact_cc(Some(cc)), "cc {cc}");
    }
    assert!(!exact_cc(None));
}

/// Columns of an `n`-token step that differ from the same token's 1-token step, by output bits:
/// `mul_mat(w, x)` on ggml (`ours` false) or the op's matvec (`f32_mv` / `router_mv` logits, F32
/// weights only), for a `ty` weight of `m` rows over `k` values.
#[cfg(feature = "cuda")]
fn row_count_diffs(
    backend: &mut Backend,
    ty: crate::ggml::ffi::ggml_type,
    k: i64,
    m: i64,
    n: i64,
    ours: bool,
) -> usize {
    let ctx = Context::new(64, 64);
    let w = ctx.new_tensor(ty, &[k, m]).as_input();
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let ones: Vec<_> = (0..n)
        .map(|_| ctx.new_tensor(types::F32, &[k, 1]).as_input())
        .collect();
    let mm = |x| {
        if ours && x_tokens(x) > MAX_TOKENS {
            f32_mv(&ctx, w, x)
        } else {
            // ggml's matmul (with `ours`, one to three tokens: mul_mat_vec_f, the op's bits).
            ctx.mul_mat(w, x)
        }
    };
    let all = mm(x).as_output();
    let each: Vec<_> = ones.iter().map(|&o| mm(o).as_output()).collect();
    let mut graph = ctx.new_graph(64);
    graph.expand(all);
    for &e in &each {
        graph.expand(e);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let wv: Vec<f32> = noise((k * m) as usize, 41)
        .iter()
        .map(|v| v * 0.05)
        .collect();
    if ty == types::F32 {
        w.set_f32(&wv);
    } else {
        w.set_bytes(&crate::ggml::quantize(ty, &wv, k as usize));
    }
    let xv = noise((k * n) as usize, 42);
    x.set_f32(&xv);
    for (j, o) in ones.iter().enumerate() {
        o.set_f32(&xv[j * k as usize..(j + 1) * k as usize]);
    }
    backend.compute(&graph).unwrap();
    let a: Vec<u32> = all.to_f32().iter().map(|f| f.to_bits()).collect();
    (0..n as usize)
        .filter(|&j| {
            let e: Vec<u32> = each[j].to_f32().iter().map(|f| f.to_bits()).collect();
            a[j * m as usize..(j + 1) * m as usize] != e[..]
        })
        .count()
}

/// Tokens of a matmul input `x` (`[k, n]`).
#[cfg(feature = "cuda")]
fn x_tokens(x: Tensor<'_>) -> i64 {
    x.ne()[1]
}

/// #1371: which matmuls give a token of an `n`-token step (a verify step of `n` rows) other bits
/// than its 1-token step, on this GPU. Prints ggml's table (F32: `mul_mat_vec_f` up to 3 tokens,
/// then `mul_mat_f` / cuBLAS; the quants: MMVQ's warps per row change from 4 to 2 at 5 tokens on
/// compute capability 8.0+ and 7.0-7.5), and checks the op's matvec keeps a 1-token step's bits
/// at 4-8 tokens. Run with `--nocapture` for the table.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_rows_of_4_to_8_keep_one_token_bits() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for (name, ty, k, m) in [
        ("F32 router 2048 x 256", types::F32, 2048, 256),
        ("F32 gate 2048 x 1", types::F32, 2048, 1),
        ("Q8_0 2048 x 512", types::Q8_0, 2048, 512),
        ("Q5_K 2048 x 512", types::Q5_K, 2048, 512),
        ("Q6_K 512 x 2048", types::Q6_K, 512, 2048),
    ] {
        let diffs: Vec<String> = (1..=EXACT_MAX_TOKENS)
            .map(|n| format!("{n}:{}", row_count_diffs(&mut gpu, ty, k, m, n, false)))
            .collect();
        eprintln!(
            "ggml {name}: tokens:columns off 1-token bits {}",
            diffs.join(" ")
        );
    }
    if !device_supported() {
        return;
    }
    set_exact_rows(true);
    for (k, m) in [(2048, 256), (2048, 1), (2560, 512), (96, 33)] {
        for n in 1..=EXACT_MAX_TOKENS {
            let off = row_count_diffs(&mut gpu, types::F32, k, m, n, true);
            assert_eq!(off, 0, "f32_mv {k} x {m}, {n} tokens");
        }
    }
    // The router op at 4-8 tokens: token 0's logits, ids and weights as its 1-token step's
    // (`case`'s x is one noise stream, so token 0 is the same input at every step size; the
    // other tokens' sums are the same code on their own inputs, checked above).
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    for (k_embd, n_expert, kk) in [(2048, 256, 8), (2560, 512, 10)] {
        let c1 = case(&mut gpu, k_embd, n_expert, kk, 1, false);
        let e = n_expert as usize;
        for n in 4..=EXACT_MAX_TOKENS {
            let c = case(&mut gpu, k_embd, n_expert, kk, n, false);
            assert_eq!(bits(&c.logits[..e]), bits(&c1.logits), "{n} tokens: logits");
            assert_eq!(c.ids[..kk as usize], c1.ids[..], "{n} tokens: ids");
            assert_eq!(
                bits(&c.w[..kk as usize]),
                bits(&c1.w),
                "{n} tokens: weights"
            );
        }
    }
    set_exact_rows(false);
}
