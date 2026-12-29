//! `ple_codes` against the host gather's dequantization, bit for bit.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

fn check(backend: &mut Backend) {
    let (w, n, scale) = (1024i64, 300i64, 0.013_671_875_f32 / 3.0);
    let ctx = Context::new(16, 16);
    let codes = ctx.new_tensor(types::I8, &[w, n]).as_input();
    let out = ple_codes(&ctx, codes, scale).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let bytes: Vec<u8> = (0..w * n).map(|i| (i * 97 + i / 256) as u8).collect();
    codes.set_bytes(&bytes);
    backend.compute(&graph).unwrap();
    let want = crate::model::qwen4::ple_row_f32(types::I8, Some(scale), &bytes, bytes.len());
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert!(bits(&out.to_f32()) == bits(&want));
}

#[test]
fn decodes_like_the_host_gather() {
    check(&mut Backend::cpu().unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn decodes_like_the_host_gather_cuda() {
    check(&mut crate::ggml::gpu_device().unwrap().init().unwrap());
}
