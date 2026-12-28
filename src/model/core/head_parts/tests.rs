use super::*;
use crate::ggml::{Backend, ComputeAllocator, quantize, types};

#[test]
fn parts_cover_the_vocabulary_once() {
    // Gemma 4's, Muse Glimmer's, Qwen3.8-Flash-Next's, and a layer's matrix.
    for (m, n) in [(262_144, 16), (202_048, 12), (248_320, 15), (21_504, 1)] {
        let p = parts(m);
        assert_eq!(p.len(), n);
        assert_eq!(p.iter().map(|&(_, rows)| rows).sum::<i64>(), m);
        for w in p.windows(2) {
            assert_eq!(w[0].0 + w[0].1, w[1].0);
        }
        // No thin part.
        assert!(p.iter().all(|&(_, rows)| rows >= PART));
    }
}

/// The parts' logits are the whole product's, in its order, an odd count of parts included.
#[test]
fn the_parts_make_the_whole_product() {
    let mut gpu = Backend::cpu().unwrap();
    let (k, m, n) = (32usize, 3 * PART as usize + 5, 2usize);
    let value = |i: usize| ((i * 7919) % 1013) as f32 / 506.0 - 1.0;
    let values: Vec<f32> = (0..k * m).map(value).collect();
    let weights = Context::new(2, 0);
    let w = weights.new_tensor(types::Q8_0, &[k as i64, m as i64]);
    weights.alloc_tensors(gpu.buffer_type()).unwrap();
    w.set_bytes(&quantize(types::Q8_0, &values, k));

    let ctx = Context::new(32, 32);
    let x = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
    let whole = ctx.mul_mat(w, x).as_output();
    let hinted = std::cell::Cell::new(0);
    let joined = by_parts(&ctx, w, x, |_| hinted.set(hinted.get() + 1)).as_output();
    assert_eq!(
        hinted.get(),
        parts(w.ne()[1]).len(),
        "every part's matmul gets the hint"
    );
    assert_eq!(joined.ne(), whole.ne());
    let mut graph = ctx.new_graph(32);
    graph.expand(whole);
    graph.expand(joined);
    ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
        .unwrap();
    x.set_f32(&values[..k * n]);
    gpu.compute(&graph).unwrap();
    assert_eq!(joined.to_f32(), whole.to_f32());
}
