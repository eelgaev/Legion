//! `join_cols` against ggml's `concat`, byte for byte.

use super::*;
use crate::ggml::{Backend, ComputeAllocator, types};

fn check(backend: &mut Backend) {
    // More parts than one node takes, of different lengths; F32 and BF16.
    for (ty, es) in [(types::F32, 4usize), (types::BF16, 2)] {
        for counts in [vec![3i64, 1, 7], (1..=20).collect::<Vec<i64>>()] {
            let ctx = Context::new(256, 256);
            let width = 48i64;
            let parts: Vec<_> = (counts.iter())
                .map(|&n| ctx.new_tensor(ty, &[width, n]).as_input())
                .collect();
            assert!(fits(&parts) && !fits(&parts[..2]));
            let got = join_cols(&ctx, &parts).as_output();
            let want = (parts[1..].iter())
                .fold(parts[0], |a, t| ctx.concat(a, *t, 1))
                .as_output();
            let mut graph = ctx.new_graph(256);
            graph.expand(got);
            graph.expand(want);
            ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
                .unwrap();
            for (i, t) in parts.iter().enumerate() {
                let bytes: Vec<u8> = (0..t.nbytes())
                    .map(|b| (b * 31 + i * 7) as u8 & 0x3f)
                    .collect();
                t.set_bytes(&bytes);
            }
            backend.compute(&graph).unwrap();
            let (a, b) = (got.bytes(), want.bytes());
            assert_eq!(a.len(), (width * counts.iter().sum::<i64>()) as usize * es);
            assert!(a == b, "{} parts of type {ty:?}", counts.len());
        }
    }
}

#[test]
fn joins_like_concat() {
    check(&mut Backend::cpu().unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn joins_like_concat_cuda() {
    check(&mut crate::ggml::gpu_device().unwrap().init().unwrap());
}
