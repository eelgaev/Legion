use super::check::{input, weights};
use super::*;
use crate::ggml::{Backend, ComputeAllocator};

const V: Variant = Variant {
    warps: 5,
    stages: 2,
    ahead: 4,
};

/// ggml's grid for Muse Glimmer's weights on a GB10 (48 SMs): the FFN's 156 row tiles and the
/// 52 of its down weight share 48 CTAs, the head's 1,579 have one each.
#[test]
fn plans_are_ggmls() {
    let p = |rows, k| plan(rows, k, 48);
    assert_eq!((p(19968, 6656).tiles, p(19968, 6656).ctas), (156, 48));
    assert_eq!((p(6656, 19968).tiles, p(6656, 19968).ctas), (52, 48));
    assert_eq!((p(4096, 6656).tiles, p(4096, 6656).ctas), (32, 48));
    assert_eq!((p(202048, 6656).tiles, p(202048, 6656).ctas), (1579, 1579));
}

/// The pieces of every tile cover its blocks in order, and a tile per CTA is one piece.
#[test]
fn pieces_cover_each_tile() {
    for (rows, k) in [
        (19968, 6656),
        (6656, 19968),
        (4096, 6656),
        (256, 6656),
        (202048, 6656),
    ] {
        let p = plan(rows, k, 48);
        for t in 0..p.tiles {
            let pieces = p.pieces(t);
            assert_eq!(pieces[0].0, 0);
            assert_eq!(pieces[pieces.len() - 1].1, p.nb);
            assert!(pieces.windows(2).all(|w| w[0].1 == w[1].0));
            assert!(p.ctas != p.tiles || pieces.len() == 1);
        }
    }
    assert_eq!(plan(4096, 6656, 48).pieces(0), [(0, 17), (17, 26)]);
}

/// The kernel's walk (`walk::piece`: the piece that ends at `e` starts where the last CTA that
/// starts before `e` does) visits [`Plan::pieces`] from the last to the first.
#[test]
fn the_kernels_walk_is_the_pieces_reversed() {
    for (rows, k, sms) in [
        (19968, 6656, 48),
        (6656, 19968, 48),
        (4096, 6656, 48),
        (256, 6656, 48),
        (256, 1024, 48),
        (202048, 6656, 48),
        (4096, 4096, 80),
    ] {
        let p = plan(rows, k, sms);
        let total = p.tiles * p.nb;
        for t in 0..p.tiles {
            let t0 = t * p.nb;
            let (mut e, mut walked) = (t0 + p.nb, Vec::new());
            while e > t0 {
                let b = (e * p.ctas - 1) / total;
                let s = (b * total / p.ctas).max(t0);
                walked.push((s - t0, e - t0));
                e = s;
            }
            walked.reverse();
            assert_eq!(walked, p.pieces(t), "{rows} x {k}, tile {t}");
        }
    }
}

/// Muse Glimmer's weights on a GB10 (48 SMs) take the timed variants: Q and the attention output
/// in one wave, gate/up on 20 warps an SM, down and the head on 5.
#[test]
fn variants_by_shape() {
    let v = |k, rows| {
        let v = variant(k, rows, 48);
        (v.warps, v.ahead)
    };
    assert_eq!(v(6656, 4096), (12, 4));
    assert_eq!(v(4096, 6656), (12, -1));
    assert_eq!(v(6656, 19968), (20, 4));
    assert_eq!(v(19968, 6656), (5, 8));
    assert_eq!(v(6656, 202048), (5, 4));
}

/// Muse Glimmer's large weights take the op, its K and V and other models' long rows where ggml's
/// MMQ is faster do not.
#[test]
fn shapes_it_is_faster_on() {
    for (k, rows) in [
        (6656, 19968),
        (19968, 6656),
        (6656, 4096),
        (4096, 6656),
        (6656, 202048),
    ] {
        assert!(faster(k, rows, 9) && faster(k, rows, 16), "{k} x {rows}");
    }
    assert!(faster(6656, 19968, 32));
    assert!(!faster(19968, 6656, 17));
    assert!(!faster(14336, 4096, 9));
    assert!(!faster(6656, 256, 16));
}

#[test]
fn shapes_it_takes() {
    let ctx = Context::new(16, 0);
    let x = |k, n| ctx.new_tensor(types::F32, &[k, n]);
    let q4 = ctx.new_tensor(types::Q4_K, &[1024, 256]);
    assert!(fits(q4, x(1024, 9)) && fits(q4, x(1024, 32)));
    // MMVQ's columns, too many, another weight type.
    assert!(!fits(q4, x(1024, 8)) && !fits(q4, x(1024, 33)));
    assert!(!fits(
        ctx.new_tensor(types::Q8_0, &[1024, 256]),
        x(1024, 16)
    ));
}

/// Sizes past the op's limits, which the check refuses before it allocates.
#[test]
fn sizes_it_refuses() {
    assert!(dims_fit(6656, 202048, 32) && dims_fit(19968, 6656, 32));
    assert!(!dims_fit(0, 4096, 9) && !dims_fit(1000, 4096, 9));
    assert!(!dims_fit(1024, 0, 9) && !dims_fit(1024, 1 << 24, 9));
    // Past the scratch's 2 MiB of quantized input.
    assert!(!dims_fit(1 << 18, 4096, 9));
    assert!(!dims_fit(i64::MAX - 255, 4096, 9));
    let mut cpu = Backend::cpu().expect("the CPU backend");
    let refused = check::check(&mut cpu, 48, &[], &[(1 << 18, 1 << 23)], &[9], 0, 1);
    assert!(refused.unwrap_err().contains("past the op's limits"));
}

/// The CPU reference is close to ggml's CPU `mul_mat`. Without the input's large value: ggml's CPU
/// quantizes 256 values with one scale, so next to it the others round to zero there.
#[test]
fn cpu_reference_matches_ggml_closely() {
    let (k, rows, n) = (1024usize, 256usize, 10usize);
    let ctx = Context::new(16, 16);
    let w = ctx
        .new_tensor(types::Q4_K, &[k as i64, rows as i64])
        .as_input();
    let x = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
    let theirs = ctx.mul_mat(w, x).as_output();
    let ours = mul_mat_as(&ctx, w, x, 48, V).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(theirs);
    graph.expand(ours);
    let mut cpu = Backend::cpu().expect("the CPU backend");
    ctx.alloc_graph(&graph, ComputeAllocator::new(cpu.buffer_type()))
        .expect("host memory");
    w.set_bytes(&weights(rows * k / QK, 7));
    let mut xs = input(k, n, 8);
    xs[k / 2 + 7] = 1.0;
    x.set_f32(&xs);
    cpu.compute(&graph).expect("CPU graph");
    let (a, b) = (ours.to_f32(), theirs.to_f32());
    let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
    let diff: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a - b).collect();
    assert!(rms(&diff) < 0.02 * rms(&b), "{} of {}", rms(&diff), rms(&b));
}

/// Nodes in a row on one input quantize it once; another input in between, again.
#[test]
fn an_input_is_quantized_once_in_a_row() {
    let ctx = Context::new(32, 16);
    let w = ctx.new_tensor(types::Q4_K, &[1024, 256]);
    let [x, y] = [0, 1].map(|_| ctx.new_tensor(types::F32, &[1024, 16]));
    let mut graph = ctx.new_graph(16);
    for input in [x, x, y, x] {
        graph.expand(mul_mat_as(&ctx, w, input, 48, V));
    }
    // SAFETY: the graph's node array holds its nodes, valid tensors, all four the op's.
    let runs: Vec<bool> = unsafe {
        let nodes = std::slice::from_raw_parts(ffi::ggml_graph_nodes(graph.raw()), graph.nodes());
        (0..nodes.len()).map(|i| quant_run(nodes, i)).collect()
    };
    assert_eq!(runs, [true, false, true, true]);
}

/// ggml-cuda's bits in several variants (a GB10; elsewhere the test is skipped).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU (compute capability 12.x)"]
fn cuda_bits_are_ggmls() {
    let Some(sms) = crate::residency::cuda::caps(0)
        .filter(|c| c.cc_major == 12)
        .map(|c| c.sms as i64)
    else {
        println!("skipped: the op runs on compute capability 12.x only");
        return;
    };
    let mut gpu = crate::ggml::backend_by_name("CUDA0").expect("CUDA0");
    let v = |warps, stages, ahead| Variant {
        warps,
        stages,
        ahead,
    };
    // The last two are the ones Muse Glimmer's Q and gate/up run on a GB10 (12 and 20 warps).
    let variants = [
        V,
        v(2, 2, 0),
        v(5, 4, -1),
        v(16, 3, 3),
        variant(6656, 4096, 48),
        variant(6656, 19968, 48),
    ];
    let weights = [(6656, 4096), (4096, 6656), (2560, 260), (512, 1000)];
    let rows = check::check(&mut gpu, sms, &variants, &weights, &[9, 16, 32], 0, 1)
        .expect("the check runs");
    for c in rows {
        assert_eq!(c.differing, 0, "{c:?}");
    }
}
