//! `l2_prefetch`: the node's shape and parameters, and its switches.

use std::path::Path;

use super::*;
use crate::ggml::stage_graph::{
    HEAD_MAX_DIV, Piece, SPLIT_MIN_NODES, Unit, pieces, split_heads, unit_edge, units,
};
use crate::ggml::{Backend, op_of};
use crate::gguf::GgufFile;
use crate::model::core::Model;
use crate::model::core::stage_ops::side_edge as edge_of;
use crate::model::{nemochonk, nemotron_h, qwen4, qwen35};

thread_local! {
    /// Graphs this thread builds fork the side stream on any device where the steps' sizes and
    /// the weights allow it ([`takes`], `router_mv::takes`).
    pub(crate) static FORK_ANYWHERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[test]
fn the_switch_takes_whole_mib() {
    assert_eq!(gdn_z_bytes_from(None), GDN_Z_MIB << 20);
    assert_eq!(gdn_z_bytes_from(Some("0")), 0);
    assert_eq!(gdn_z_bytes_from(Some("4")), 4 << 20);
    assert_eq!(gdn_z_bytes_from(Some(" 8 ")), 8 << 20);
    assert_eq!(gdn_z_bytes_from(Some("65")), GDN_Z_MIB << 20);
    assert_eq!(gdn_z_bytes_from(Some("x")), GDN_Z_MIB << 20);
}

#[test]
fn the_pace_takes_nanoseconds_up_to_a_millisecond() {
    assert_eq!(pace_from(None), GDN_Z_PACE_NS);
    assert_eq!(pace_from(Some("0")), 0);
    assert_eq!(pace_from(Some(" 600 ")), 600);
    assert_eq!(pace_from(Some("1000000")), 1_000_000);
    assert_eq!(pace_from(Some("1000001")), GDN_Z_PACE_NS);
    assert_eq!(pace_from(Some("-5")), GDN_Z_PACE_NS);
}

#[test]
fn z_goes_to_the_side_stream_unless_switched_off() {
    assert!(z_side_from(None));
    assert!(z_side_from(Some("1")));
    assert!(!z_side_from(Some("0")));
    assert!(!z_side_from(Some(" 0 ")));
}

#[test]
fn a_side_join_keeps_the_side_work_and_its_inputs() {
    let ctx = Context::new(16, 0);
    let x = ctx.new_tensor(types::F32, &[16, 8]);
    let z = ctx.scale(x, 3.0);
    let out = ctx.scale(x, 0.5);
    let j = side_join(&ctx, out, &[z, x]);
    assert_eq!(j.ne(), [1, 1, 1, 1]);
    // SAFETY: a node of the live context.
    let src = unsafe { (*j.raw()).src };
    assert!(std::ptr::eq(src[0], out.raw()));
    assert!(std::ptr::eq(src[1], z.raw()));
    assert!(std::ptr::eq(src[2], x.raw()));
    assert!(src[3].is_null());
}

#[test]
fn spans_stay_inside_the_tensor() {
    // 31.5 MB: the 27B's FP8 z projection (5120 x 6144 bytes).
    let z = 5120 * 6144;
    assert_eq!(span(0, 4 << 20, z), (0, 1024));
    // More than the tensor: all of it.
    assert_eq!(span(0, 64 << 20, z), (0, z / CHUNK));
    // An offset near the end keeps at least one chunk and none past the end.
    let (first, n) = span(z - 100, 4 << 20, z);
    assert_eq!((first, n), (z / CHUNK - 1, 1));
    // Under a chunk: nothing; a partial chunk is dropped.
    assert_eq!(span(0, 4096, 4000), (0, 0));
    assert_eq!(span(0, 6000, 3 * CHUNK), (0, 1));
}

#[test]
fn the_node_reads_the_weight_after_its_anchor() {
    let ctx = Context::new(16, 0);
    let w = ctx.new_tensor(types::I8, &[5120, 6144]);
    let x = ctx.new_tensor(types::F32, &[16, 8]);
    let after = ctx.scale(x, 2.0);
    let node = ahead(&ctx, w, 0, 8 << 20, after, false);
    assert_eq!(node.ne(), [1, 1, 1, 1]);
    assert!(reads(node, w));
    assert!(reads(node, after));
    // x through `after`, one level down; an unrelated tensor not at all.
    assert!(reads(node, x));
    assert!(!reads(node, ctx.new_tensor(types::F32, &[4])));
    // SAFETY: a node of the live context.
    let [first, n, side, ..] = external_params(unsafe { &*node.raw() });
    assert_eq!((first, n, side), (0, 2048, 0));
}

#[test]
fn a_side_node_and_its_join() {
    let ctx = Context::new(16, 0);
    let w = ctx.new_tensor(types::I8, &[5120, 6144]);
    let x = ctx.new_tensor(types::F32, &[16, 8]);
    let qkv = ctx.scale(x, 2.0);
    let node = ahead(&ctx, w, 0, 4 << 20, qkv, true);
    // SAFETY: a node of the live context.
    let [first, n, side, ..] = external_params(unsafe { &*node.raw() });
    assert_eq!((first, n, side), (0, 1024, 1));
    let out = ctx.scale(qkv, 0.5);
    let j = join(&ctx, node, out);
    assert_eq!(j.ne(), [1, 1, 1, 1]);
    // The layer's output first (its chain runs before the join), then the prefetch.
    // SAFETY: a node of the live context.
    let src = unsafe { (*j.raw()).src };
    assert!(std::ptr::eq(src[0], out.raw()));
    assert!(std::ptr::eq(src[1], node.raw()));
}

/// Each op's own module tells whether a node forks the side stream or joins it.
#[test]
fn forks_and_joins_are_told_by_the_node() {
    let ctx = Context::new(32, 0);
    let edge = |t: Tensor<'_>| {
        // SAFETY: a node of the live context.
        unsafe { edge_of(op_of(t.raw()).unwrap(), &*t.raw()) }
    };
    let w = ctx.new_tensor(types::I8, &[5120, 6144]);
    let x = ctx.new_tensor(types::F32, &[5120, 8]);
    for side in [false, true] {
        let pf = ahead(&ctx, w, 0, 8 << 20, x, side);
        let (fork, joined) = if side {
            (SideEdge::Fork, SideEdge::Join)
        } else {
            (SideEdge::Stay, SideEdge::Stay)
        };
        assert_eq!(edge(pf), fork);
        assert_eq!(edge(join(&ctx, pf, x)), joined);
    }
    let z = crate::model::fp8::mul_mat(&ctx, w, x, None);
    let z = crate::model::fp8::mm_node(&ctx, z).unwrap();
    assert_eq!(edge(z), SideEdge::Stay);
    // SAFETY: an FP8 matmul node of this context.
    unsafe { crate::ggml::set_external_param(z.raw(), crate::model::fp8::P_SIDE, 1) };
    assert_eq!(edge(z), SideEdge::Fork);
    assert_eq!(edge(side_join(&ctx, x, &[z])), SideEdge::Join);
    let r = ctx.new_tensor(types::F32, &[64, 8]);
    let h = ctx.new_tensor(types::F32, &[64, 2]);
    let (logits, ids, wts) = super::super::router_mv::router_mv(&ctx, r, h, 2, 0);
    assert_eq!(edge(wts), SideEdge::Stay);
    super::super::router_mv::set_side(wts);
    assert_eq!(edge(wts), SideEdge::Fork);
    assert_eq!(edge(logits), SideEdge::Stay);
    assert_eq!(edge(ids), SideEdge::Stay);
}

/// Whether every fork among `us` is joined among them, and every join follows its fork.
fn balanced(us: &[Unit], edge: impl Fn(&Unit) -> SideEdge) -> bool {
    let mut open = 0i32;
    us.iter().all(|u| {
        match edge(u) {
            SideEdge::Stay => {}
            SideEdge::Fork => open += 1,
            SideEdge::Join => open -= 1,
        }
        open >= 0
    }) && open == 0
}

/// #1452: every capture planned for the hybrid models' small steps joins each side stream it
/// forks, with the head split on. A cut that does not look at the forks (what `split_heads` did
/// before) lands between a DeltaNet layer's fork and its join.
#[test]
fn every_planned_capture_joins_what_it_forks() {
    type Write = fn(&Path);
    let models: [(&str, Write, bool); 5] = [
        (
            "qwen35",
            |p| qwen35::tiny::write(p, &Default::default()).unwrap(),
            true,
        ),
        (
            "qwen35, 24 layers",
            |p| {
                let cfg = qwen35::tiny::TinyConfig {
                    n_layer: 24,
                    ..Default::default()
                };
                qwen35::tiny::write(p, &cfg).unwrap()
            },
            true,
        ),
        (
            "qwen4exp",
            |p| qwen4::tiny::write(p, None, 1).unwrap(),
            true,
        ),
        (
            "nemochonk",
            |p| nemochonk::tiny::write(p, 3, 4096).unwrap(),
            false,
        ),
        (
            "nemotron_h",
            |p| nemotron_h::tiny::write(p, 1).unwrap(),
            false,
        ),
    ];
    // Cuts blind to the forks that leave one open, and cuts made, by model.
    let (mut blind_open, mut cuts) = ([0; 5], [0; 5]);
    for (m, (name, write, forks)) in models.iter().enumerate() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.gguf");
        write(&path);
        let gguf = GgufFile::open(&path).unwrap();
        let mut b = Backend::cpu().unwrap();
        b.set_threads(2);
        let model = Model::load(&gguf, |_| b.buffer_type()).unwrap();
        let mut st = model.new_state(b.buffer_type(), 256).unwrap();
        let prompt: Vec<u32> = (0..13).map(|i| 32 + i * 5).collect();
        model
            .forward(&mut b, &mut None, &mut st, &prompt, false)
            .unwrap();
        let mut forked = 0;
        for n_tok in [1, 2, 4, 8] {
            FORK_ANYWHERE.set(true);
            let built = model.step_graph(&st, &prompt[..n_tok], |g| {
                // SAFETY: a live graph, node indices in range.
                let (n, ext) = unsafe {
                    let n = ffi::ggml_graph_n_nodes(g);
                    let ext: Vec<i32> = (0..n)
                        .filter(|&i| op_of(ffi::ggml_graph_node(g, i)).is_some())
                        .collect();
                    (n, ext)
                };
                let us = units(n, &ext, None);
                // SAFETY: the graph above, its units.
                let edge = |u: &Unit| unsafe { unit_edge(g, u, edge_of) };
                forked += us.iter().filter(|u| edge(u) == SideEdge::Fork).count();
                let whole = pieces(&us, |_| true);
                // The tiny graphs are under the split's threshold: lowered too.
                for min in [1, SPLIT_MIN_NODES] {
                    let split = split_heads(whole.clone(), &us, min, edge);
                    cuts[m] += split.len() - whole.len();
                    for p in &split {
                        let Piece::Captured(r) = p else { continue };
                        assert!(
                            balanced(&us[r.clone()], edge),
                            "{name}, {n_tok} tokens, threshold {min}: units {r:?} of {}",
                            us.len()
                        );
                    }
                    let blind = split_heads(whole.clone(), &us, min, |_| SideEdge::Stay);
                    blind_open[m] += blind
                        .iter()
                        .filter(|p| match p {
                            Piece::Captured(r) => !balanced(&us[r.clone()], edge),
                            Piece::Direct(_) => false,
                        })
                        .count();
                }
            });
            FORK_ANYWHERE.set(false);
            built.unwrap();
        }
        assert_eq!(forked > 0, *forks, "{name}: {forked} forks");
    }
    eprintln!("blind cuts open {blind_open:?}, cuts {cuts:?} (at most 1/{HEAD_MAX_DIV})");
    assert!(
        blind_open[0] + blind_open[1] > 0,
        "no fork where a blind cut lands: the test shows nothing"
    );
    assert!(cuts[1] > 0, "the 24-layer model is never split");
}
