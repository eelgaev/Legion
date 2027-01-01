use super::*;

fn group(n_tok: usize, verify: bool) -> GroupShape {
    GroupShape {
        slot: 0,
        n_seqs: 1,
        n_tok,
        n_kv: 0,
        table: 4,
        ring: 0,
        early: 0,
        logits: vec![n_tok],
        last_only: false,
        verify,
        n_pool: 64,
        n_new: 0,
        pick_all: false,
        depth: 0,
        host_copy: 0,
        listed: 0,
        kv_slots: Vec::new(),
        par: false,
        pair: false,
        head_half: 0,
        img: 0,
        spans: false,
        captures: Vec::new(),
        fold_at: 0,
        steer: false,
        tail_apart: false,
        tree: false,
        upper: None,
    }
}

#[test]
fn only_verify_groups_over_16_tokens_take_it() {
    // --spec-k 8 and below: 9 rows a sequence at most, untouched.
    assert!(!takes(&[group(9, true)]));
    assert!(!takes(&[group(16, true)]));
    assert!(takes(&[group(17, true)]));
    assert!(takes(&[group(3, true), group(17, true)]));
    // Prompt steps of any size keep their kernels.
    assert!(!takes(&[group(17, false)]));
    assert!(!takes(&[group(512, false)]));
}

#[test]
fn the_guard_marks_the_build_and_puts_back_the_state() {
    assert!(!active());
    {
        let _g = step(&[group(17, true)]);
        assert!(active());
        {
            let _inner = step(&[group(4, true)]);
            assert!(!active());
        }
        assert!(active());
    }
    assert!(!active());
}

#[test]
fn every_width_over_16_takes_a_route() {
    assert_eq!(route(true, true, 16), Route::Ggml);
    assert_eq!(route(false, true, 51), Route::Ggml);
    assert_eq!(route(true, true, 17), Route::Chain(vec![17]));
    assert_eq!(route(true, true, 48), Route::Chain(vec![48]));
    // Three sequences at --spec-k 16 (Greptile, PR #546): no fallback to cuBLAS.
    assert_eq!(route(true, true, 51), Route::Chain(vec![26, 25]));
    assert_eq!(route(true, false, 51), Route::Chunks(4));
    assert_eq!(route(true, false, 17), Route::Chunks(2));
    for n in 17..=400 {
        match route(true, true, n) {
            Route::Chain(p) => {
                assert_eq!(p.iter().sum::<i64>(), n, "{n} columns");
                assert!(p.iter().all(|&c| (17..=48).contains(&c)), "{n}: {p:?}");
            }
            r => panic!("{n}: {r:?}"),
        }
        assert_eq!(route(true, false, n), Route::Chunks((n + 15) / 16));
    }
}

use crate::ggml::{Backend, ComputeAllocator, Context, types};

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

/// `w` (`[k, m]` of type `ty`, F32 or BF16) times `x` of `n` columns and times `x` with its
/// columns rotated by `r`, on [`route`]'s kernels: each output column's bits must not depend
/// on where its column sits (the property a verify row needs). With `f64_check`, also within
/// 1e-3 of F64 sums (the padding and the pieces put back right).
fn rows_case(
    backend: &mut Backend,
    ty: crate::ggml::ffi::ggml_type,
    k: i64,
    m: i64,
    n: i64,
    r: i64,
    f64_check: bool,
) {
    let _g = mark(true);
    let ctx = Context::new(512, 1024);
    let w = ctx.new_tensor(ty, &[k, m]).as_input();
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let xr = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let chain = ty == types::BF16 && m % 16 == 0 && k % 64 == 0;
    let run = |x| match route(true, chain, n) {
        Route::Chain(p) => chain_pieces(&ctx, w, x, &p),
        Route::Chunks(c) => chunked(&ctx, w, x, c),
        Route::Ggml => unreachable!(),
    };
    let (y, yr) = (run(x).as_output(), run(xr).as_output());
    let mut graph = ctx.new_graph(1024);
    graph.expand(y);
    graph.expand(yr);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let wv = noise((k * m) as usize, 7 + m as u64);
    let wv: Vec<f32> = if ty == types::BF16 {
        let bits: Vec<u16> = wv.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        w.set_bytes(
            &bits
                .iter()
                .flat_map(|b| b.to_ne_bytes())
                .collect::<Vec<u8>>(),
        );
        bits.iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect()
    } else {
        w.set_f32(&wv);
        wv
    };
    let xv = noise((k * n) as usize, 11 + n as u64);
    let col = |c: i64| &xv[(c * k) as usize..((c + 1) * k) as usize];
    let xrv: Vec<f32> = (0..n).flat_map(|c| col((c + r) % n).to_vec()).collect();
    x.set_f32(&xv);
    xr.set_f32(&xrv);
    backend.compute(&graph).unwrap();
    assert_eq!(y.ne(), [m, n, 1, 1]);
    let (a, b) = (y.to_f32(), yr.to_f32());
    for c in 0..n {
        let src = ((c + r) % n) as usize;
        for i in 0..m as usize {
            let (u, v) = (a[src * m as usize + i], b[c as usize * m as usize + i]);
            assert_eq!(
                u.to_bits(),
                v.to_bits(),
                "k {k} m {m} n {n}: row {i} of column {src} at {c}"
            );
            if f64_check {
                let want: f64 = (0..k as usize)
                    .map(|j| f64::from(wv[i * k as usize + j]) * f64::from(col(src as i64)[j]))
                    .sum();
                assert!(
                    (f64::from(u) - want).abs() < 1e-3,
                    "k {k} m {m} n {n}: {u} vs {want}"
                );
            }
        }
    }
}

#[test]
fn cpu_routes_put_the_columns_back() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    for n in [17, 34, 51] {
        rows_case(&mut backend, types::BF16, 128, 32, n, 5, true);
        rows_case(&mut backend, types::F32, 128, 24, n, 9, true);
    }
}

/// On a GPU, a column's bits do not depend on where it sits in steps of 17 to 96 columns: the
/// wide chain in its one order (Qwen4-35B-A3B's BF16 shapes: alpha, z, out_proj, qkv) and the
/// 16-column chunks of F32 and BF16 matmuls the chain does not take (hyper-connection mixers).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_rows_do_not_depend_on_their_place() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    if !crate::model::dense_mv::device_supported() {
        eprintln!("skipped: dense_mv: not supported on this GPU");
        return;
    }
    for n in [17, 34, 51, 96] {
        for (k, m) in [(2048, 32), (2048, 4096), (4096, 2048), (2048, 8192)] {
            rows_case(&mut gpu, types::BF16, k, m, n, 7, false);
        }
        rows_case(&mut gpu, types::F32, 8192, 24, n, 7, false);
        rows_case(&mut gpu, types::F32, 2048, 1, n, 3, false);
        rows_case(&mut gpu, types::BF16, 2048, 8, n, 3, false);
    }
}
