use super::*;
use crate::ggml::{Backend, ComputeAllocator};

fn val(i: usize, a: usize, d: f32) -> f32 {
    ((i * a % 97) as f32 - 48.0) / d
}

fn close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= 1e-5 * y.abs().max(1.0),
            "{what} {i}: {x} vs {y}"
        );
    }
}

/// The CPU references against the ggml nodes they replace, on ggml's CPU backend: the router
/// (sigmoid, bias, top-k, weights normed and scaled), the soft-clamped squared ReLU and the
/// decay.
#[test]
fn cpu_references_match_ggml_nodes() {
    let (ne, k, n, heads) = (64i64, 6i64, 3i64, 8i64);
    let mut b = Backend::cpu().unwrap();
    b.set_threads(2);
    let ctx = Context::new(64, 256);
    let logits = ctx.new_tensor(types::F32, &[ne, n]);
    let bias = ctx.new_tensor(types::F32, &[ne]);
    let x = ctx.new_tensor(types::F32, &[40, 2, n]);
    let alpha = ctx.new_tensor(types::F32, &[heads, n]);
    let dt = ctx.new_tensor(types::F32, &[heads]);
    let a = ctx.new_tensor(types::F32, &[heads]);
    ctx.alloc_tensors(b.buffer_type()).unwrap();
    logits.set_f32(
        &(0..ne * n)
            .map(|i| val(i as usize, 13, 9.0))
            .collect::<Vec<_>>(),
    );
    bias.set_f32(
        &(0..ne)
            .map(|i| val(i as usize, 7, 300.0))
            .collect::<Vec<_>>(),
    );
    x.set_f32(
        &(0..80 * n)
            .map(|i| val(i as usize, 11, 1.5))
            .collect::<Vec<_>>(),
    );
    alpha.set_f32(
        &(0..heads * n)
            .map(|i| val(i as usize, 5, 2.0))
            .collect::<Vec<_>>(),
    );
    dt.set_f32(
        &(0..heads)
            .map(|i| val(i as usize, 3, 7.0))
            .collect::<Vec<_>>(),
    );
    a.set_f32(
        &(0..heads)
            .map(|i| -1.0 - i as f32 / 4.0)
            .collect::<Vec<_>>(),
    );

    let (scale, clamp_min) = (3.16f32, 6.103_515_6e-5f32);
    assert!(router_fits(logits, bias, k));
    let (ids, w) = router(&ctx, logits, bias, k, true, clamp_min, Some(scale));
    let probs = ctx.sigmoid(logits);
    let sel = ctx.argsort_top_k(ctx.add(probs, bias), k as i32);
    let their_ids = ctx.cont(sel);
    let tw = ctx.get_rows(ctx.reshape_3d(probs, 1, ne, n), sel);
    let tw2 = ctx.reshape_2d(tw, k, n);
    let sum = ctx.clamp(ctx.sum_rows(tw2), clamp_min, f32::INFINITY);
    let their_w = ctx.scale(ctx.reshape_3d(ctx.div(tw2, sum), 1, k, n), scale);

    let c = 16.0f32;
    assert!(act_fits(x));
    let ours_act = act(&ctx, x, c);
    let their_act = ctx.sqr(ctx.relu(ctx.scale(ctx.tanh(ctx.scale(x, 1.0 / c)), c)));
    let ours_plain = act(&ctx, x, 0.0);
    let their_plain = ctx.sqr(ctx.relu(x));

    assert!(decay_fits(alpha, dt, a));
    let ours_decay = decay(&ctx, alpha, dt, a);
    let their_decay = ctx.mul(ctx.softplus(ctx.add(alpha, dt)), a);

    let mut g = ctx.new_graph(128);
    for t in [
        w,
        their_ids,
        their_w,
        ours_act,
        their_act,
        ours_plain,
        their_plain,
        ours_decay,
        their_decay,
    ] {
        g.expand(t);
    }
    ctx.alloc_graph(&g, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    b.compute(&g).unwrap();
    assert_eq!(ids.to_i32(), their_ids.to_i32(), "ids");
    close(&w.to_f32(), &their_w.to_f32(), "weights");
    close(&ours_act.to_f32(), &their_act.to_f32(), "act");
    close(&ours_plain.to_f32(), &their_plain.to_f32(), "relu²");
    close(&ours_decay.to_f32(), &their_decay.to_f32(), "decay");
    // A CPU build's graphs never take them.
    if !crate::model::cluster_select::on_cuda() {
        assert!(!takes(1));
    }
}

/// Shapes the router kernel does not take stay on ggml's nodes.
#[test]
fn router_fits_checks_the_shapes() {
    let ctx = Context::new(8, 0);
    let l = ctx.new_tensor(types::F32, &[512, 2]);
    let b = ctx.new_tensor(types::F32, &[512]);
    assert!(router_fits(l, b, 10));
    assert!(!router_fits(l, b, 33));
    let odd = ctx.new_tensor(types::F32, &[100, 2]);
    let ob = ctx.new_tensor(types::F32, &[100]);
    assert!(!router_fits(odd, ob, 10));
    assert!(!router_fits(l, ob, 10));
}

/// ggml-cuda's bitonic order: descending, and unstable on ties the way argsort.cu is (512
/// equal scores but 0, 2 and 3 a little higher come out 0, 3, 2); without ties it is the
/// plain descending order, padded rows included.
#[test]
fn bitonic_desc_is_ggml_cudas_order() {
    let mut x = vec![0.5f32; 512];
    for e in [0, 2, 3] {
        x[e] = 1.0;
    }
    assert_eq!(&bitonic_desc(&x)[..3], &[0, 3, 2]);
    for n in [1usize, 7, 64, 96, 320, 512, 1000] {
        let v: Vec<f32> = (0..n).map(|i| ((i * 389) % 1009) as f32 - 500.0).collect();
        let got = bitonic_desc(&v);
        let mut want: Vec<usize> = (0..n).collect();
        want.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
        assert_eq!(got, want, "{n} distinct values");
        let ties: Vec<f32> = (0..n).map(|i| ((i * 7) % 5) as f32).collect();
        let got = bitonic_desc(&ties);
        let mut seen = got.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..n).collect::<Vec<_>>(), "{n}: a permutation");
        assert!(
            got.windows(2).all(|w| ties[w[0]] >= ties[w[1]]),
            "{n}: descending"
        );
    }
}

/// The delta-rule inputs against the norms and pads they replace (CPU reference vs ggml-cpu).
#[test]
fn prep_matches_ggml_nodes() {
    let (heads, d, dv, r, n) = (4i64, 32i64, 16i64, 3i64, 2i64);
    let c = heads * (d + r * (d + dv));
    let mut b = Backend::cpu().unwrap();
    b.set_threads(2);
    let ctx = Context::new(64, 256);
    let x = ctx.new_tensor(types::F32, &[c, n]);
    let decay = ctx.new_tensor(types::F32, &[heads, n]);
    ctx.alloc_tensors(b.buffer_type()).unwrap();
    x.set_f32(
        &(0..c * n)
            .map(|i| val(i as usize, 17, 5.0))
            .collect::<Vec<_>>(),
    );
    decay.set_f32(
        &(0..heads * n)
            .map(|i| -val(i as usize, 3, 50.0).abs())
            .collect::<Vec<_>>(),
    );
    let shape = PrepShape { heads, d, dv, r };
    assert!(prep_fits(x, decay, shape));
    let (eps, scale) = (1e-6 / d as f32, 1.0 / (d as f32).sqrt());
    let ours = prep(&ctx, x, decay, shape, eps, scale);

    let es = 4usize;
    let tok = x.nb()[1];
    let part = |offset: i64, width: i64, steps: i64| {
        ctx.view_4d(
            x,
            [width, heads, steps, n],
            [width as usize * es, (width * heads) as usize * es, tok],
            offset as usize * es,
        )
    };
    let l2 = |t| ctx.scale(ctx.rms_norm(t, eps), scale);
    let q = ctx.pad_ext(l2(part(0, d, 1)), [0, 0, (r - 1) as i32, 0], [0; 4]);
    let k = l2(part(heads * d, d, r));
    let v = ctx.pad(part(heads * d * (1 + r), dv, r), [(d - dv) as i32, 0, 0, 0]);
    let g = ctx.pad(
        ctx.reshape_3d(decay, heads, 1, n),
        [0, (r - 1) as i32, 0, 0],
    );
    let theirs = [q, k, v, g];

    // Copies marked as outputs: the allocator reuses intermediate nodes' memory.
    let mut gr = ctx.new_graph(64);
    let outs: Vec<_> = ours
        .iter()
        .chain(&theirs)
        .map(|t| {
            let c = ctx.cont(*t).as_output();
            gr.expand(c);
            c
        })
        .collect();
    ctx.alloc_graph(&gr, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    b.compute(&gr).unwrap();
    for i in 0..4 {
        assert_eq!(ours[i].ne(), theirs[i].ne(), "prep {i} shape");
        close(
            &outs[i].to_f32(),
            &outs[4 + i].to_f32(),
            &format!("prep {i}"),
        );
    }
}

/// The output gate and norm against the nodes they replace, from a strided view.
#[test]
fn out_matches_ggml_nodes() {
    let (dv, heads, n, d) = (16i64, 4i64, 3i64, 32i64);
    let mut b = Backend::cpu().unwrap();
    b.set_threads(2);
    let ctx = Context::new(64, 256);
    let full = ctx.new_tensor(types::F32, &[d, heads, n]);
    let gate = ctx.new_tensor(types::F32, &[dv * heads, n]);
    let w = ctx.new_tensor(types::F32, &[dv]);
    ctx.alloc_tensors(b.buffer_type()).unwrap();
    full.set_f32(
        &(0..d * heads * n)
            .map(|i| val(i as usize, 19, 7.0))
            .collect::<Vec<_>>(),
    );
    gate.set_f32(
        &(0..dv * heads * n)
            .map(|i| val(i as usize, 23, 11.0))
            .collect::<Vec<_>>(),
    );
    w.set_f32(
        &(0..dv)
            .map(|i| val(i as usize, 29, 40.0))
            .collect::<Vec<_>>(),
    );
    let o = ctx.view_3d(full, [dv, heads, n], [full.nb()[1], full.nb()[2]], 0);
    let eps = 1e-5;
    assert!(out_fits(o, gate, w));
    let ours = out(&ctx, o, gate, w, eps).as_output();
    let t = ctx.mul(ctx.cont_2d(o, dv * heads, n), ctx.silu(gate));
    let t = ctx.rms_norm(ctx.reshape_3d(t, dv, heads, n), eps);
    let theirs = ctx.mul(ctx.reshape_2d(t, dv * heads, n), w).as_output();
    let mut gr = ctx.new_graph(32);
    gr.expand(ours);
    gr.expand(theirs);
    ctx.alloc_graph(&gr, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    b.compute(&gr).unwrap();
    close(&ours.to_f32(), &theirs.to_f32(), "out");
}

// On CUDA (ignored tests, `cargo test --features cuda -- --ignored nemochonk::ops`): each op's
// kernel against the ggml-cuda nodes it replaces, bit for bit, on the GPU, over batched steps
// (1 to `MAX_TOKENS` tokens) and strided inputs where the op takes them.

/// Deterministic values in [-1, 1) without short periods (xorshift).
#[cfg(feature = "cuda")]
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

#[cfg(feature = "cuda")]
fn gpu() -> Backend {
    use crate::ggml::{DeviceKind, device_by_kind};
    device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap()
}

/// `a` and `b` the same bits, element for element.
#[cfg(feature = "cuda")]
fn same_bits(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    let bad: Vec<usize> = (0..a.len())
        .filter(|&i| a[i].to_bits() != b[i].to_bits())
        .collect();
    assert!(
        bad.is_empty(),
        "{what}: {} of {} differ, first at {}: {} vs {}",
        bad.len(),
        a.len(),
        bad[0],
        a[bad[0]],
        b[bad[0]]
    );
}

/// The router op and ggml's nodes (`sigmoid`, `add`, `argsort_top_k`, `get_rows`, `sum_rows`,
/// `clamp`, `div`, `scale`, as `nemochonk_moe` builds them) on the GPU for `n` tokens of
/// `ne` logits each, the op reading them from rows `ld >= ne` apart: (op ids, op weights, ggml
/// ids, ggml weights).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn router_case(
    gpu: &mut Backend,
    logits_of: &dyn Fn(usize, usize) -> f32,
    bias_of: &dyn Fn(usize) -> f32,
    ne: i64,
    ld: i64,
    k: i64,
    n: i64,
    norm: bool,
    scale: Option<f32>,
) -> (Vec<i32>, Vec<f32>, Vec<i32>, Vec<f32>) {
    let clamp_min = 6.103_515_6e-5f32;
    let ctx = Context::new(256, 256);
    let wide = ctx.new_tensor(types::F32, &[ld, n]).as_input();
    let bias = ctx.new_tensor(types::F32, &[ne]).as_input();
    let logits = ctx.view_2d(wide, [ne, n], wide.nb()[1], 0);
    assert!(router_fits(logits, bias, k));
    let (ids, w) = router(&ctx, logits, bias, k, norm, clamp_min, scale);
    let (ids, w) = (ids.as_output(), w.as_output());
    let dense = ctx.cont(logits);
    let probs = ctx.sigmoid(dense);
    let sel = ctx.argsort_top_k(ctx.add(probs, bias), k as i32);
    let mut tw = ctx.get_rows(ctx.reshape_3d(probs, 1, ne, n), sel);
    if norm {
        let w2 = ctx.reshape_2d(tw, k, n);
        let sum = ctx.clamp(ctx.sum_rows(w2), clamp_min, f32::INFINITY);
        tw = ctx.reshape_3d(ctx.div(w2, sum), 1, k, n);
    }
    if let Some(s) = scale {
        tw = ctx.scale(tw, s);
    }
    let their_ids = ctx.cont(sel).as_output();
    let their_w = ctx.cont(tw).as_output();
    let mut g = ctx.new_graph(128);
    for t in [w, ids, their_ids, their_w] {
        g.expand(t);
    }
    ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
        .unwrap();
    let mut l = vec![f32::NAN; (ld * n) as usize];
    for t in 0..n as usize {
        for e in 0..ne as usize {
            l[t * ld as usize + e] = logits_of(t, e);
        }
    }
    wide.set_f32(&l);
    bias.set_f32(&(0..ne as usize).map(bias_of).collect::<Vec<_>>());
    gpu.compute(&g).unwrap();
    (
        ids.to_i32(),
        w.to_f32(),
        their_ids.to_i32(),
        their_w.to_f32(),
    )
}

/// The router kernel picks ggml-cuda's experts in its order and gives its weights' bits, for
/// one token to a 64-sequence step, contiguous and strided logits, normed and scaled or not.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_router_is_the_ggml_nodes() {
    let mut gpu = gpu();
    // Distinct logits per token (multiples of 1/128 in [-2, 2), permuted by the token) and a
    // small bias on a 2^-12 grid: no two experts' selection scores tie.
    let logits = |t: usize, e: usize| ((e * 37 + t * 101) % 512) as f32 / 128.0 - 2.0;
    let bias = |e: usize| ((e * 13) % 64) as f32 / 4096.0;
    for (ne, ld, k, n, norm, scale) in [
        (512, 512, 10, 1, true, Some(2.5f32)),
        (512, 512, 10, 4, true, Some(2.5)),
        (512, 640, 10, 16, true, Some(2.5)),
        (512, 512, 10, 64, true, None),
        (512, 520, 22, 7, false, Some(0.75)),
        (256, 256, 8, 33, false, None),
        (64, 96, 32, 5, true, None),
    ] {
        let what = format!("{ne} experts (ld {ld}), top {k}, {n} tokens, norm {norm}");
        let (ids, w, their_ids, their_w) =
            router_case(&mut gpu, &logits, &bias, ne, ld, k, n, norm, scale);
        assert_eq!(ids, their_ids, "{what}: ids");
        same_bits(&w, &their_w, &format!("{what}: weights"));
    }
}

/// Tied selection scores on the GPU: (case, op ids, op weights, ggml ids, ggml weights, the
/// bitonic network's order of each token's scores, [`bitonic_desc`]), over expert counts that
/// fill the padded row (512, 1024) and that leave padding (96, 320).
#[cfg(feature = "cuda")]
#[allow(clippy::type_complexity)]
fn router_tie_cases(
    gpu: &mut Backend,
) -> Vec<(String, Vec<i32>, Vec<f32>, Vec<i32>, Vec<f32>, Vec<i32>)> {
    let zero = |_: usize, _: usize| 0.0f32;
    let few = |t: usize, e: usize| ((e + t) % 4) as f32;
    let three = |e: usize| if matches!(e, 0 | 2 | 3) { 0.5 } else { 0.0 };
    let none = |_: usize| 0.0f32;
    type Case<'a> = (
        &'a str,
        &'a dyn Fn(usize, usize) -> f32,
        &'a dyn Fn(usize) -> f32,
        i64,
        i64,
    );
    let cases: [Case<'_>; 7] = [
        ("all equal but 0, 2, 3, top 2", &zero, &three, 512, 2),
        ("all equal but 0, 2, 3, top 3", &zero, &three, 512, 3),
        ("four values, top 10", &few, &none, 512, 10),
        ("four values plus 0, 2, 3, top 10", &few, &three, 512, 10),
        ("four values plus 0, 2, 3, top 22", &few, &three, 1024, 22),
        ("four values plus 0, 2, 3, top 8", &few, &three, 96, 8),
        ("all equal but 0, 2, 3, top 32", &zero, &three, 320, 32),
    ];
    let mut out = Vec::new();
    for (name, l, b, ne, k) in cases {
        for n in [1i64, 4, 16] {
            let (ids, w, their_ids, their_w) = router_case(gpu, l, b, ne, ne, k, n, true, None);
            let mut want = Vec::new();
            for t in 0..n as usize {
                let sel: Vec<f32> = (0..ne as usize)
                    .map(|e| 1.0 / (1.0 + (-l(t, e)).exp()) + b(e))
                    .collect();
                want.extend(bitonic_desc(&sel)[..k as usize].iter().map(|&e| e as i32));
            }
            out.push((
                format!("{name}, {ne} experts, {n} tokens"),
                ids,
                w,
                their_ids,
                their_w,
                want,
            ));
        }
    }
    out
}

/// Tied selection scores: the kernel's ids are the bitonic network's order, as its CPU
/// reference sorts them, for every token of the step.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_router_ties_follow_the_bitonic_network() {
    let mut gpu = gpu();
    for (what, ids, _, _, _, want) in router_tie_cases(&mut gpu) {
        assert_eq!(ids, want, "{what}");
    }
}

/// Tied selection scores against ggml-cuda's nodes: its bitonic argsort is not stable, and the
/// kernel runs the same network, so tied experts come out in the same order (and the same
/// experts at the k-th place), weights bit for bit.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_router_ties_are_the_ggml_nodes() {
    let mut gpu = gpu();
    for (what, ids, w, their_ids, their_w, _) in router_tie_cases(&mut gpu) {
        assert_eq!(ids, their_ids, "{what}: ids");
        same_bits(&w, &their_w, &format!("{what}: weights"));
    }
}

/// The squared ReLU (clamped and plain) and the decay on the GPU against ggml-cuda's nodes,
/// the decay's `alpha` strided.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_act_and_decay_are_the_ggml_nodes() {
    let mut gpu = gpu();
    for (width, heads, n) in [(768i64, 32i64, 1i64), (768, 32, 16), (2048, 64, 64)] {
        let ld = heads + 8;
        let ctx = Context::new(256, 256);
        let x = ctx.new_tensor(types::F32, &[width, n]).as_input();
        let wide = ctx.new_tensor(types::F32, &[ld, n]).as_input();
        let dt = ctx.new_tensor(types::F32, &[heads]).as_input();
        let a = ctx.new_tensor(types::F32, &[heads]).as_input();
        let alpha = ctx.view_2d(wide, [heads, n], wide.nb()[1], 16);
        let c = 16.0f32;
        let outs = [
            act(&ctx, x, c),
            ctx.sqr(ctx.relu(ctx.scale(ctx.tanh(ctx.scale(x, 1.0 / c)), c))),
            act(&ctx, x, 0.0),
            ctx.sqr(ctx.relu(x)),
            {
                assert!(decay_fits(alpha, dt, a));
                decay(&ctx, alpha, dt, a)
            },
            ctx.mul(ctx.softplus(ctx.add(alpha, dt)), a),
        ]
        .map(|t| ctx.cont(t).as_output());
        let mut g = ctx.new_graph(128);
        for t in outs {
            g.expand(t);
        }
        ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
            .unwrap();
        x.set_f32(
            &noise((width * n) as usize, 3)
                .iter()
                .map(|v| v * 40.0)
                .collect::<Vec<_>>(),
        );
        wide.set_f32(
            &noise((ld * n) as usize, 4)
                .iter()
                .map(|v| v * 30.0)
                .collect::<Vec<_>>(),
        );
        dt.set_f32(&noise(heads as usize, 5));
        a.set_f32(
            &(0..heads)
                .map(|i| -1.0 - i as f32 / 4.0)
                .collect::<Vec<_>>(),
        );
        gpu.compute(&g).unwrap();
        let what = format!("{width} x {n}");
        same_bits(&outs[0].to_f32(), &outs[1].to_f32(), &format!("act {what}"));
        same_bits(
            &outs[2].to_f32(),
            &outs[3].to_f32(),
            &format!("relu² {what}"),
        );
        same_bits(
            &outs[4].to_f32(),
            &outs[5].to_f32(),
            &format!("decay {heads} x {n}"),
        );
    }
}

/// The delta-rule inputs on the GPU against ggml-cuda's norms and pads, the decay strided for
/// the op (ggml's pad takes it contiguous, as the layer makes it).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_prep_is_the_ggml_nodes() {
    let mut gpu = gpu();
    for (heads, d, dv, r, n) in [
        (16i64, 128i64, 128i64, 3i64, 1i64),
        (16, 128, 128, 3, 4),
        (16, 128, 64, 3, 16),
        (8, 64, 32, 2, 64),
        (4, 32, 16, 1, 3),
    ] {
        let c = heads * (d + r * (d + dv));
        let ld = heads + 4;
        let ctx = Context::new(256, 256);
        let x = ctx.new_tensor(types::F32, &[c, n]).as_input();
        let wide = ctx.new_tensor(types::F32, &[ld, n]).as_input();
        let decay = ctx.view_2d(wide, [heads, n], wide.nb()[1], 8);
        let shape = PrepShape { heads, d, dv, r };
        assert!(prep_fits(x, decay, shape));
        let (eps, scale) = (1e-6 / d as f32, 1.0 / (d as f32).sqrt());
        let ours = prep(&ctx, x, decay, shape, eps, scale);
        let es = 4usize;
        let tok = x.nb()[1];
        let part = |offset: i64, width: i64, steps: i64| {
            ctx.view_4d(
                x,
                [width, heads, steps, n],
                [width as usize * es, (width * heads) as usize * es, tok],
                offset as usize * es,
            )
        };
        let l2 = |t| ctx.scale(ctx.rms_norm(t, eps), scale);
        let q = ctx.pad_ext(l2(part(0, d, 1)), [0, 0, (r - 1) as i32, 0], [0; 4]);
        let k = l2(part(heads * d, d, r));
        let v = ctx.pad(part(heads * d * (1 + r), dv, r), [(d - dv) as i32, 0, 0, 0]);
        let gd = ctx.pad(
            ctx.reshape_3d(ctx.cont(decay), heads, 1, n),
            [0, (r - 1) as i32, 0, 0],
        );
        let theirs = [q, k, v, gd];
        let mut gr = ctx.new_graph(128);
        let outs: Vec<_> = ours
            .iter()
            .chain(&theirs)
            .map(|t| {
                let c = ctx.cont(*t).as_output();
                gr.expand(c);
                c
            })
            .collect();
        ctx.alloc_graph(&gr, ComputeAllocator::new(gpu.buffer_type()))
            .unwrap();
        x.set_f32(
            &noise((c * n) as usize, 17)
                .iter()
                .map(|v| v * 3.0)
                .collect::<Vec<_>>(),
        );
        wide.set_f32(
            &noise((ld * n) as usize, 18)
                .iter()
                .map(|v| -v.abs())
                .collect::<Vec<_>>(),
        );
        gpu.compute(&gr).unwrap();
        for i in 0..4 {
            assert_eq!(ours[i].ne(), theirs[i].ne(), "prep {i} shape");
            same_bits(
                &outs[i].to_f32(),
                &outs[4 + i].to_f32(),
                &format!("prep {i}, {heads}x{d}/{dv} r{r}, {n} tokens"),
            );
        }
    }
}

/// The output gate and norm on the GPU against ggml-cuda's `cont`, `silu`, `mul`, `rms_norm`
/// and `mul`, the delta rule's output a strided view (heads `d` apart, as the layer reads it)
/// and the norm weight a whole row or one head's, broadcast.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_out_is_the_ggml_nodes() {
    let mut gpu = gpu();
    for (dv, d, heads, n, per_head) in [
        (128i64, 128i64, 16i64, 1i64, true),
        (128, 128, 16, 4, false),
        (64, 128, 16, 16, true),
        (128, 160, 8, 64, false),
        (16, 32, 4, 3, true),
    ] {
        let ctx = Context::new(256, 256);
        let full = ctx.new_tensor(types::F32, &[d, heads, n]).as_input();
        let gate = ctx.new_tensor(types::F32, &[dv * heads, n]).as_input();
        let wl = if per_head { dv } else { dv * heads };
        let w = ctx.new_tensor(types::F32, &[wl]).as_input();
        let o = ctx.view_3d(full, [dv, heads, n], [full.nb()[1], full.nb()[2]], 0);
        let eps = 1e-5;
        assert!(out_fits(o, gate, w));
        let ours = out(&ctx, o, gate, w, eps).as_output();
        let t = ctx.mul(ctx.cont_2d(o, dv * heads, n), ctx.silu(gate));
        let t = ctx.rms_norm(ctx.reshape_3d(t, dv, heads, n), eps);
        let theirs = ctx.mul(ctx.reshape_2d(t, dv * heads, n), w).as_output();
        let mut gr = ctx.new_graph(32);
        gr.expand(ours);
        gr.expand(theirs);
        ctx.alloc_graph(&gr, ComputeAllocator::new(gpu.buffer_type()))
            .unwrap();
        full.set_f32(&noise((d * heads * n) as usize, 19));
        gate.set_f32(
            &noise((dv * heads * n) as usize, 23)
                .iter()
                .map(|v| v * 6.0)
                .collect::<Vec<_>>(),
        );
        w.set_f32(
            &noise(wl as usize, 29)
                .iter()
                .map(|v| 1.0 + v / 4.0)
                .collect::<Vec<_>>(),
        );
        gpu.compute(&gr).unwrap();
        same_bits(
            &ours.to_f32(),
            &theirs.to_f32(),
            &format!("out {dv}/{d} x {heads}, {n} tokens, per head {per_head}"),
        );
    }
}

/// `moe_combine` (`--moe-combine`'s op, which NemoChonk's small CUDA steps always take for the
/// MoE sum) on NemoChonk's shapes on the GPU: the first product, then one FMA per expert
/// (ggml-cuda's fused `moe_weighted_reduction` rounding, the op's definition) bit for bit, for
/// every count and step size.
///
/// ggml's own chain (mul, a view per expert, adds) runs on the same graph twice. With the
/// experts and weights kept allocated (graph outputs here, `stable_fusions` in a model graph)
/// ggml-cuda fuses it and it is the same bits. With them as plain inputs ggml's allocator frees
/// the weights after the `mul` and may give their bytes to the sum; ggml-cuda's overlap check
/// skips sources that are leaves (op NONE), so it still fuses and its 256-thread blocks read
/// weights other blocks have already overwritten: whole 256-value chunks come out wrong. That
/// is a test-graph artefact (a model's weights are never a leaf: the router computes them, so
/// the check sees the overlap and ggml runs the chain unfused, two roundings per expert); it
/// is counted and printed, not asserted.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_moe_combine_on_nemochonk_shapes() {
    use crate::model::core::fused::moe_combine;
    let mut gpu = gpu();
    for (e, used, n) in [
        (1024i64, 10i64, 1i64),
        (1024, 10, 4),
        (1024, 10, 16),
        (1024, 10, 64),
        (2048, 22, 8),
        (512, 2, 3),
    ] {
        let xs = noise((e * used * n) as usize, 41);
        let ws: Vec<f32> = noise((used * n) as usize, 42)
            .iter()
            .map(|v| v.abs())
            .collect();
        let (eu, uu, nu) = (e as usize, used as usize, n as usize);
        let at = |t: usize, k: usize, c: usize| ((t * uu + k) * eu + c, t * uu + k);
        let fma: Vec<f32> = (0..nu * eu)
            .map(|i| {
                let (t, c) = (i / eu, i % eu);
                let (x0, w0) = at(t, 0, c);
                let mut s = xs[x0] * ws[w0];
                for k in 1..uu {
                    let (xk, wk) = at(t, k, c);
                    s = xs[xk].mul_add(ws[wk], s);
                }
                s
            })
            .collect();
        // ggml's unfused rounding: the products, then one add per expert.
        let two: Vec<f32> = (0..nu * eu)
            .map(|i| {
                let (t, c) = (i / eu, i % eu);
                let (x0, w0) = at(t, 0, c);
                let mut s = xs[x0] * ws[w0];
                for k in 1..uu {
                    let (xk, wk) = at(t, k, c);
                    s += xs[xk] * ws[wk];
                }
                s
            })
            .collect();
        let what = format!("{e} x {used} experts, {n} tokens");
        for kept in [true, false] {
            let ctx = Context::new(256, 256);
            let mut x = ctx.new_tensor(types::F32, &[e, used, n]).as_input();
            let mut w = ctx.new_tensor(types::F32, &[1, used, n]).as_input();
            if kept {
                (x, w) = (x.as_output(), w.as_output());
            }
            let op = ctx.cont(moe_combine(&ctx, x, w)).as_output();
            let xw = ctx.mul(x, w);
            let nb = xw.nb();
            let mut chain = ctx.view_2d(xw, [e, n], nb[2], 0);
            for k in 1..uu {
                chain = ctx.add(chain, ctx.view_2d(xw, [e, n], nb[2], k * nb[1]));
            }
            let chain = ctx.cont(chain).as_output();
            let mut g = ctx.new_graph(128);
            g.expand(op);
            g.expand(chain);
            ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
                .unwrap();
            x.set_f32(&xs);
            w.set_f32(&ws);
            gpu.compute(&g).unwrap();
            let op = op.to_f32();
            same_bits(&op, &fma, &format!("{what}: FMA chain"));
            let chain = chain.to_f32();
            if kept {
                // 2 to 15 experts: ggml-cuda's fused kernel, the same chain of roundings.
                if used <= 15 {
                    same_bits(&chain, &fma, &format!("{what}: ggml's fused chain"));
                } else {
                    same_bits(&chain, &two, &format!("{what}: ggml's unfused chain"));
                }
                continue;
            }
            let bits = |a: &[f32], i: usize| a[i].to_bits() == chain[i].to_bits();
            let wrong: Vec<usize> = (0..chain.len())
                .filter(|&i| !bits(&fma, i) && !bits(&two, i))
                .collect();
            if let Some(&i) = wrong.first() {
                eprintln!(
                    "{what}, inputs freed: ggml's chain {} of {} neither rounding (first at \
                     token {}, col {}: {} vs {}), {} fused, {} unfused",
                    wrong.len(),
                    chain.len(),
                    i / eu,
                    i % eu,
                    chain[i],
                    fma[i],
                    (0..chain.len()).filter(|&i| bits(&fma, i)).count(),
                    (0..chain.len()).filter(|&i| bits(&two, i)).count(),
                );
            }
        }
    }
}
