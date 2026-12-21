use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// Random-looking MXFP4 stacks `[k, rows, n_expert]` (quantized by ggml) and their values.
fn stack(k: usize, rows: usize, n_expert: usize, seed: usize) -> Vec<u8> {
    let f: Vec<f32> = (0..k * rows * n_expert)
        .map(|i| (((i * 37 + seed * 11) % 101) as f32 - 50.0) / 300.0)
        .collect();
    crate::ggml::quantize(types::MXFP4, &f, k)
}

/// The two ops' CPU reference against ggml's chain on the CPU (`mul_mat_id`, the soft-clamped
/// squared ReLU, `mul_mat_id`): the same pairs, outputs equal up to how each quantizes the
/// activations; and the shape checks take these stacks for 1 to 8 tokens and not 9.
#[test]
fn cpu_reference_matches_ggml_chain() {
    let (k, ff, n_expert, used, n_tok) = (64usize, 64usize, 5usize, 2usize, 3usize);
    let (uq, dq) = (stack(k, ff, n_expert, 1), stack(ff, k, n_expert, 2));
    let xs: Vec<f32> = (0..k * n_tok)
        .map(|i| ((i * 13 % 29) as f32 - 14.0) / 3.1)
        .collect();
    let ids = [4i32, 0, 2, 2, 1, 3];
    let cap = 16.0f32;
    let mut b = Backend::cpu().unwrap();
    b.set_threads(2);
    let weights = Context::new(2, 0);
    let up = weights.new_tensor(types::MXFP4, &[k as i64, ff as i64, n_expert as i64]);
    let down = weights.new_tensor(types::MXFP4, &[ff as i64, k as i64, n_expert as i64]);
    weights.alloc_tensors(b.buffer_type()).unwrap();
    up.set_bytes(&uq);
    down.set_bytes(&dq);
    let ctx = Context::new(16, 64);
    let x = ctx.new_tensor(types::F32, &[k as i64, 1, n_tok as i64]);
    let it = ctx.new_tensor(types::I32, &[used as i64, n_tok as i64]);
    ctx.alloc_tensors(b.buffer_type()).unwrap();
    x.set_f32(&xs);
    it.set_i32(&ids);
    assert!(shapes_fit(up, down, x, it));
    let nine = ctx.new_tensor(types::I32, &[used as i64, 9]);
    let x9 = ctx.new_tensor(types::F32, &[k as i64, 1, 9]);
    assert!(!shapes_fit(up, down, x9, nine));
    let ours = routed(&ctx, up, down, x, it, cap);
    let h = ctx.mul_mat_id(up, x, it);
    let h = ctx.scale(ctx.tanh(ctx.scale(h, 1.0 / cap)), cap);
    let theirs = ctx.mul_mat_id(down, ctx.sqr(ctx.relu(h)), it);
    let mut g = ctx.new_graph(64);
    g.expand(ours);
    g.expand(theirs);
    ctx.alloc_graph(&g, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    b.compute(&g).unwrap();
    let (a, w) = (ours.to_f32(), theirs.to_f32());
    assert_eq!(a.len(), k * used * n_tok);
    let scale = w.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(scale > 0.0);
    for (i, (p, q)) in a.iter().zip(&w).enumerate() {
        assert!(
            (p - q).abs() <= 0.03 * scale,
            "value {i}: {p} against ggml's {q} (scale {scale})"
        );
    }
}
