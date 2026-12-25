use super::*;
use crate::ggml::{KeptParts, types};

/// Allocates a graph of `n` floats' intermediates from the shared buffer and keeps it.
fn add(kept: &mut CommitGraphs, b: &mut Backend, key: usize, n: i64) {
    let ctx = Context::new(8, 8);
    let mut graph = ctx.new_graph(8);
    let x = ctx.new_tensor(types::F32, &[n]).as_input();
    graph.expand(ctx.scale(x, 2.0));
    kept.alloc_shared(&ctx, &graph, b).unwrap();
    let parts = KeptParts::new(&graph, &[]);
    // SAFETY: the graph reads only tensors of its own context.
    let g = unsafe { KeptGraph::new(ctx, parts) };
    kept.graphs.push((vec![(0, 1, key)], g));
}

/// Graphs that fit the reserved buffer all stay kept in it; a larger one replaces the buffer and
/// drops the graphs that point into the old one.
#[test]
fn graphs_share_one_buffer_until_it_grows() {
    check_shared_buffer(Backend::cpu().unwrap());
}

/// [`graphs_share_one_buffer_until_it_grows`] in VRAM.
#[test]
#[cfg(feature = "cuda")]
#[ignore = "needs a GPU"]
fn graphs_share_one_buffer_until_it_grows_on_cuda() {
    check_shared_buffer(crate::ggml::backend_by_name("CUDA0").unwrap());
}

fn check_shared_buffer(mut b: Backend) {
    let mut kept = CommitGraphs::default();
    assert_eq!(kept.shared_bytes(), 0);
    kept.reserve(b.buffer_type(), 64 << 10).unwrap();
    let reserved = kept.shared_bytes();
    assert!(reserved >= 64 << 10);
    for key in 1..=5 {
        add(&mut kept, &mut b, key, 1000 * key as i64);
        assert_eq!((kept.graphs.len(), kept.shared_bytes()), (key, reserved));
    }
    add(&mut kept, &mut b, 6, 100_000);
    assert_eq!(kept.graphs.len(), 1);
    let grown = kept.shared_bytes();
    assert!(grown >= 400_000);
    // Dropping the graphs leaves the buffer: the expert cache was sized beside it.
    kept.clear();
    assert_eq!((kept.graphs.len(), kept.shared_bytes()), (0, grown));
}
