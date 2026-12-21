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
