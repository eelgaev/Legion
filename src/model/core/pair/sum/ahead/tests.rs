use super::{gather, split};
use crate::ggml::{Backend, ComputeAllocator, Context, types};

#[test]
fn pieces_cover_a_step_in_whole_tiles() {
    for piece in [512, 640, 1024] {
        for n in [1, 128, 700, 1024, 2048, 3000, 4096, 4097, 9000] {
            let p = split(n, piece);
            assert!(p.len() <= super::MAX_PIECES as usize);
            assert_eq!((p[0].start, p[p.len() - 1].end), (0, n));
            assert!(
                p.windows(2)
                    .all(|w| w[0].end == w[1].start && w[1].start % 128 == 0)
            );
        }
    }
    assert_eq!(split(4096, 512).len(), 8);
    assert_eq!(split(4097, 1024).len(), 5);
    assert_eq!(split(4096, 640).last(), Some(&(3840..4096)));
    assert_eq!(split(700, 1024).len(), 1);
    assert_eq!(split(700, 640), [0..384, 384..700]);
}

#[test]
fn gather_puts_the_pieces_in_order() {
    let mut backend = Backend::cpu().unwrap();
    let ctx = Context::new(16, 16);
    let parts = [2, 1, 3].map(|n| ctx.new_tensor(types::F32, &[4, n]).as_input());
    let out = gather(&ctx, &parts).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let mut at = 0;
    for p in parts {
        let n = (p.ne()[0] * p.ne()[1]) as usize;
        p.set_f32(&(at..at + n).map(|i| i as f32).collect::<Vec<_>>());
        at += n;
    }
    backend.compute(&graph).unwrap();
    let want: Vec<f32> = (0..at).map(|i| i as f32).collect();
    assert_eq!(out.to_f32(), want);
}

/// Two GPUs over host memory run a layer as `--tp-overlap-sums` does: a sum in pieces, on each piece
/// behind its [`ready`](super::ready) some work and a sum of its own, and the pieces together
/// again. Both hold the reference sums' bits, F32 and BF16 (`--tp-sum-bf16`), in every run of the same
/// graph, whose inputs change: a run that did not wait for its own events would read the last one's.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs two GPUs"]
fn two_gpus_sum_ahead_in_pieces() {
    use super::super::tests::{bits, noise};
    use super::super::{PairSum, SLOT_BYTES, half, set_half};
    use super::{all_reduce, ready};
    use crate::ggml::Tensor;

    const RUNS: usize = 3;
    let gpu = |i: usize| crate::ggml::backend_by_name(&format!("CUDA{i}")).unwrap();
    let host = gpu(0).device().host_buffer_type().unwrap();
    let input = |values: i64, me: usize, run: usize| {
        noise(values as usize, 41 + me as u64 + 2 * run as u64)
    };
    let was = half();
    // Eight pieces in one message each and in several; a row that is no multiple of 16 bytes, with
    // a short last piece.
    for (row, n, piece, slot) in [
        (2048i64, 4096i64, 512i64, SLOT_BYTES),
        (2048, 4096, 512, 1 << 20),
        (2047, 611, 128, SLOT_BYTES),
    ] {
        let p = split(n, piece);
        assert!(p.len() > 1);
        for bf16 in [false, true] {
            set_half(bf16);
            let bufts = [0, 1].map(|i| gpu(i).buffer_type());
            let sum = PairSum::through_host(bufts, host, slot).unwrap();
            let run = |me: usize| {
                let mut backend = gpu(me);
                let inputs = Context::new(4, 0);
                let x = inputs.new_tensor(types::F32, &[row, n]);
                inputs.alloc_tensors(backend.buffer_type()).unwrap();
                let ctx = Context::new(128, 128);
                let mut graph = ctx.new_graph(128);
                let summed = all_reduce(&ctx, &sum, me, x, p[0].end, 0);
                graph.expand(summed);
                let mut own: Vec<(Tensor<'_>, Tensor<'_>, Tensor<'_>)> = Vec::new();
                for (i, r) in p.iter().enumerate() {
                    graph.expand(ready(&ctx, summed, x, i));
                    let stride = summed.nb()[1];
                    let inp = ctx.view_2d(
                        summed,
                        [row, r.end - r.start],
                        stride,
                        r.start as usize * stride,
                    );
                    let part = ctx.scale(inp, me as f32 + 2.0);
                    let s = all_reduce(&ctx, &sum, me, part, r.end - r.start, p.len() + i);
                    graph.expand(s);
                    own.push((s, part, inp));
                }
                let mut whole = Vec::new();
                for (i, (s, part, inp)) in own.into_iter().enumerate() {
                    graph.expand(ready(&ctx, s, part, p.len() + i));
                    let y = ctx.add(s, inp);
                    graph.expand(y);
                    whole.push(y);
                }
                let out = gather(&ctx, &whole).as_output();
                graph.expand(out);
                ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
                    .unwrap();
                (0..RUNS)
                    .map(|i| {
                        x.set_f32(&input(row * n, me, i));
                        backend.compute(&graph).unwrap();
                        bits(&out.to_f32())
                    })
                    .collect::<Vec<_>>()
            };
            let (a, b) = std::thread::scope(|s| {
                let h = s.spawn(|| run(1));
                (run(0), h.join().unwrap())
            });
            assert!(!sum.failed(), "{:?}", sum.error());
            // What crosses the link, and what a GPU adds of its own.
            let wire = |v: f32| match bf16 {
                true => f32::from_bits(u32::from(crate::hf::nvfp4::f32_to_bf16(v)) << 16),
                false => v,
            };
            for i in 0..RUNS {
                let want: Vec<f32> = (input(row * n, 0, i).iter())
                    .zip(&input(row * n, 1, i))
                    .map(|(&a, &b)| {
                        let s = wire(a) + wire(b);
                        (wire(s * 2.0) + wire(s * 3.0)) + s
                    })
                    .collect();
                let what = format!("{n} tokens of {row}, slots of {slot}, BF16 {bf16}, run {i}");
                assert!(a[i] == bits(&want), "{what}: rank 0");
                assert!(b[i] == bits(&want), "{what}: rank 1");
            }
        }
    }
    set_half(was);
}
