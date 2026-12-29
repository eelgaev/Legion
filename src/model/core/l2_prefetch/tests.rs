//! `l2_prefetch`: the node's shape and parameters, and its switches.

use std::path::Path;

use super::*;
use crate::ggml::stage_graph::{Piece, SPLIT_MIN_NODES, bonds, pieces, split_heads, units};
use crate::ggml::{Backend, op_of};
use crate::gguf::GgufFile;
use crate::model::core::Model;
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

/// A join names the node that forked its side stream, whichever op that is, and nothing where
/// that op stays on the compute stream.
#[test]
fn a_join_names_its_fork() {
    let ctx = Context::new(32, 0);
    let fork = |t: Tensor<'_>| {
        // SAFETY: a node of the live context.
        unsafe { fork_of(op_of(t.raw()).unwrap(), &*t.raw()).map(|f| f as usize) }
    };
    let at = |t: Tensor<'_>| Some(t.raw() as usize);
    let w = ctx.new_tensor(types::I8, &[5120, 6144]);
    let x = ctx.new_tensor(types::F32, &[5120, 8]);
    for side in [false, true] {
        let pf = ahead(&ctx, w, 0, 8 << 20, x, side);
        assert_eq!(fork(pf), None);
        assert_eq!(fork(join(&ctx, pf, x)), at(pf).filter(|_| side));
    }
    let z = crate::model::fp8::mul_mat(&ctx, w, x, None);
    let z = crate::model::fp8::mm_node(&ctx, z).unwrap();
    assert_eq!(fork(side_join(&ctx, x, &[z])), None);
    // SAFETY: an FP8 matmul node of this context.
    unsafe { crate::ggml::set_external_param(z.raw(), crate::model::fp8::P_SIDE, 1) };
    assert_eq!(fork(side_join(&ctx, x, &[z])), at(z));
    let r = ctx.new_tensor(types::F32, &[64, 8]);
    let h = ctx.new_tensor(types::F32, &[64, 2]);
    let (logits, ids, wts) = super::super::router_mv::router_mv(&ctx, r, h, 2, 0);
    let keep = [logits, ids, wts, h];
    assert_eq!(fork(side_join(&ctx, h, &keep)), None);
    super::super::router_mv::set_side(wts);
    assert_eq!(fork(side_join(&ctx, h, &keep)), at(wts));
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
        b.set_threads(1);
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
                let pairs = unsafe { bonds(g, &us, fork_of) };
                forked += pairs.len();
                // The pairs a capture ends inside of.
                let open = |split: &[Piece]| {
                    let ends = split.iter().filter_map(|p| match p {
                        Piece::Captured(r) => Some(r.end),
                        Piece::Direct(_) => None,
                    });
                    ends.flat_map(|e| pairs.iter().filter(move |&&(i, j)| i < e && e <= j))
                        .count()
                };
                let whole = pieces(&us, |_| true);
                // The tiny graphs are under the split's threshold: lowered too.
                for min in [1, SPLIT_MIN_NODES] {
                    let split = split_heads(whole.clone(), &us, min, &pairs);
                    cuts[m] += split.len() - whole.len();
                    assert_eq!(
                        open(&split),
                        0,
                        "{name}, {n_tok} tokens, threshold {min}: {split:?} of {}, {pairs:?}",
                        us.len()
                    );
                    blind_open[m] += open(&split_heads(whole.clone(), &us, min, &[]));
                }
            });
            FORK_ANYWHERE.set(false);
            built.unwrap();
        }
        assert_eq!(forked > 0, *forks, "{name}: {forked} forks");
    }
    eprintln!("blind cuts open {blind_open:?}, cuts {cuts:?}");
    assert!(
        blind_open[0] + blind_open[1] > 0,
        "no fork where a blind cut lands: the test shows nothing"
    );
    assert!(cuts[1] > 0, "the 24-layer model is never split");
}

/// A graph that fails leaves nothing running on the side stream, whether the launch on that stream
/// fails half way or a later node of the compute stream does before the join (#1456).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn a_failed_graph_waits_for_its_side_stream() {
    use std::os::raw::{c_int, c_void};
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

    unsafe extern "C" {
        fn cudaLaunchHostFunc(
            s: *mut c_void,
            f: unsafe extern "C" fn(*mut c_void),
            user: *mut c_void,
        ) -> c_int;
    }
    static RAN: AtomicBool = AtomicBool::new(false);
    /// Side work that takes a while: 300 ms.
    unsafe extern "C" fn slow(_: *mut c_void) {
        std::thread::sleep(std::time::Duration::from_millis(300));
        RAN.store(true, SeqCst);
    }
    unsafe fn cpu(_: &ffi::ggml_tensor, _: usize, _: usize) {}
    fn queue(s: *mut c_void) -> Result<(), String> {
        // SAFETY: a live stream and a function that takes nothing.
        match unsafe { cudaLaunchHostFunc(s, slow, std::ptr::null_mut()) } {
            0 => Ok(()),
            e => Err(format!("host function: CUDA error {e}")),
        }
    }
    unsafe fn side(_: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        on_side(stream, queue)
    }
    unsafe fn half(_: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        on_side(stream, |s| {
            queue(s)?;
            Err("refused".into())
        })
    }
    unsafe fn refused(_: &ffi::ggml_tensor, _: *mut c_void) -> Result<(), String> {
        Err("refused".into())
    }
    static SIDE: ExternalOp = ExternalOp {
        name: "test_side",
        cpu,
        cuda: Some(side),
    };
    static HALF: ExternalOp = ExternalOp {
        name: "test_half",
        cpu,
        cuda: Some(half),
    };
    static REFUSED: ExternalOp = ExternalOp {
        name: "test_refused",
        cpu,
        cuda: Some(refused),
    };

    let mut b = crate::ggml::gpu_device()
        .expect("a CUDA device")
        .init()
        .expect("the GPU's backend");
    for ops in [&[&HALF][..], &[&SIDE, &REFUSED]] {
        let ctx = Context::new(8, 16);
        let x = ctx.new_tensor(types::F32, &[16]).as_input();
        let last = (ops.iter()).fold(x, |t, op| ctx.external(op, types::F32, [16, 1, 1, 1], &[t]));
        let mut g = ctx.new_graph(16);
        g.expand(last);
        ctx.alloc_graph(&g, crate::ggml::ComputeAllocator::new(b.buffer_type()))
            .unwrap();
        x.set_f32(&[1.0; 16]);
        RAN.store(false, SeqCst);
        let e = b.compute_async(&g).expect_err("a refused launch");
        assert!(e.to_string().contains("refused"), "{e}");
        assert!(RAN.load(SeqCst), "{}: still running", ops[0].name);
    }
}
