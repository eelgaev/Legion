use super::*;
use crate::ggml::{Backend, types};

/// A chain of `n` additions over `len` floats, allocated from `lanes`; its input, output and whether it
/// was allocated.
fn step(
    lanes: &mut VerifyLanes,
    backend: &mut Backend,
    len: i64,
    may_grow: bool,
) -> Option<Vec<f32>> {
    let ctx = Context::new(16, 16);
    let x = ctx.new_tensor(types::F32, &[len]).as_input();
    let mut y = x;
    for _ in 0..3 {
        y = ctx.add(y, y);
    }
    let y = y.as_output();
    let mut g = ctx.new_graph(16);
    g.expand(y);
    let mut kept = Vec::new();
    let done = lanes
        .alloc(&ctx, &g, backend.buffer_type(), 1, &mut kept, may_grow)
        .unwrap();
    done.then(|| {
        x.set_f32(&vec![1.5; len as usize]);
        backend.compute(&g).unwrap();
        y.to_f32()
    })
}

#[test]
fn graphs_share_a_buffer_that_grows_only_when_it_may() {
    let mut b = Backend::cpu().unwrap();
    let mut lanes = VerifyLanes::default();
    // Nothing is allocated for a graph built beside a running one.
    assert!(step(&mut lanes, &mut b, 1000, false).is_none());
    assert_eq!(lanes.bytes(), 0);
    assert_eq!(
        step(&mut lanes, &mut b, 1000, true).unwrap(),
        vec![12.0; 1000]
    );
    let first = lanes.bytes();
    assert!(first > 0);
    // A smaller one fits, running graph or not; the buffer stays.
    assert_eq!(step(&mut lanes, &mut b, 10, false).unwrap(), vec![12.0; 10]);
    assert_eq!(lanes.bytes(), first);
    // One past the room: left alone, then in a bigger buffer.
    let big = (first / 4) as i64 + 1;
    assert!(step(&mut lanes, &mut b, big, false).is_none());
    assert_eq!(lanes.bytes(), first);
    assert!(
        step(&mut lanes, &mut b, big, true)
            .unwrap()
            .iter()
            .all(|&v| v == 12.0)
    );
    assert!(lanes.bytes() > first);
    lanes.clear();
    assert_eq!(lanes.bytes(), 0);
}

#[test]
fn room_is_a_quarter_more_in_whole_steps() {
    const MIB: usize = 1 << 20;
    assert_eq!(room(1), 16 * MIB);
    assert_eq!(room(64 * MIB), 80 * MIB);
    assert_eq!(room(100 * MIB), 128 * MIB);
}
