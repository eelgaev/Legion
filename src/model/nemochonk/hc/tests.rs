use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// The op's CPU reference against the graph it replaces (two matmuls and an add, then per read a
/// matmul, its RMS norm and the norm weight, or the read alone) on ggml's CPU backend.
#[test]
fn cpu_reference_matches_ggml_nodes() {
    let (e, n) = (64i64, 3i64);
    let eps = 1e-5f32;
    let val = |i: usize, a: usize, d: f32| ((i * a % 31) as f32 - 15.0) / d;
    let mut b = Backend::cpu().unwrap();
    b.set_threads(2);
    let ctx = Context::new(32, 128);
    let streams = ctx.new_tensor(types::F32, &[3, e * n]);
    let mix = ctx.new_tensor(types::F32, &[3, 3]);
    let w = ctx.new_tensor(types::F32, &[3]);
    let out = ctx.new_tensor(types::F32, &[e, n]);
    let rw = [
        ctx.new_tensor(types::F32, &[3]),
        ctx.new_tensor(types::F32, &[3]),
    ];
    let norm = ctx.new_tensor(types::F32, &[e]);
    ctx.alloc_tensors(b.buffer_type()).unwrap();
    streams.set_f32(
        &(0..3 * e * n)
            .map(|i| val(i as usize, 7, 5.0))
            .collect::<Vec<_>>(),
    );
    mix.set_f32(&(0..9).map(|i| val(i, 5, 9.0)).collect::<Vec<_>>());
    w.set_f32(&[0.5, -1.25, 2.0]);
    out.set_f32(
        &(0..e * n)
            .map(|i| val(i as usize, 11, 3.0))
            .collect::<Vec<_>>(),
    );
    rw[0].set_f32(&[0.7, 0.2, -0.4]);
    rw[1].set_f32(&[-0.3, 1.1, 0.6]);
    norm.set_f32(
        &(0..e)
            .map(|i| 1.0 + val(i as usize, 3, 40.0))
            .collect::<Vec<_>>(),
    );
    let reads = [
        Read {
            w: rw[0],
            norm: Some(norm),
        },
        Read {
            w: rw[1],
            norm: None,
        },
    ];
    let (ours, our_reads) = update(&ctx, streams, mix, w, out, &reads, eps, false);
    let wr = ctx.reshape_2d(w, 1, 3);
    let theirs = ctx.add(
        ctx.mul_mat(mix, streams),
        ctx.mul_mat(wr, ctx.reshape_2d(out, 1, e * n)),
    );
    let read = |rw| ctx.reshape_2d(ctx.mul_mat(rw, theirs), e, n);
    let their_reads = [ctx.mul(ctx.rms_norm(read(rw[0]), eps), norm), read(rw[1])];
    let mut g = ctx.new_graph(64);
    for t in [
        ours,
        theirs,
        our_reads[0],
        our_reads[1],
        their_reads[0],
        their_reads[1],
    ] {
        g.expand(t);
    }
    ctx.alloc_graph(&g, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    b.compute(&g).unwrap();
    let close = |a: Vec<f32>, b: Vec<f32>, what: &str| {
        assert_eq!(a.len(), b.len(), "{what}");
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!(
                (x - y).abs() <= 1e-4 * y.abs().max(1.0),
                "{what} {i}: {x} vs {y}"
            );
        }
    };
    close(ours.to_f32(), theirs.to_f32(), "streams");
    close(
        our_reads[0].to_f32(),
        their_reads[0].to_f32(),
        "normed read",
    );
    close(our_reads[1].to_f32(), their_reads[1].to_f32(), "plain read");
    // A CPU build's graphs never take it.
    if !crate::model::cluster_select::on_cuda() {
        assert!(!takes(e, n));
    }
}
