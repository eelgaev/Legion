//! Small graphs with one trap each.

use super::super::lower::{Model, Split};
use super::super::record::{Trace, record};
use super::super::run::run;
use super::{cut, model};
use crate::engine::sampling::Rng;
use crate::ggml::{Backend, ComputeAllocator, Context, Tensor, ffi, types};
use crate::tp::Maps;
use crate::tp::search::Candidate;

/// The trace of `build` over the F32 input `x` `[8, 3]` and random weights of `shapes`, and the
/// weights' leaves.
fn toy(
    shapes: &[(ffi::ggml_type, [i64; 2])],
    build: impl for<'a> Fn(&'a Context, Tensor<'a>, &[Tensor<'a>]) -> Tensor<'a>,
) -> (Trace, Vec<usize>) {
    let mut b = Backend::cpu().unwrap();
    let mut rng = Rng::new(7);
    let mut random =
        |n: i64| -> Vec<f32> { (0..n).map(|_| rng.next_f64() as f32 * 2.0 - 1.0).collect() };
    let held = Context::new(shapes.len(), 0);
    let named: Vec<Tensor<'_>> = (shapes.iter().enumerate())
        .map(|(i, (ty, ne))| held.new_tensor(*ty, ne).named(&format!("w{i}")))
        .collect();
    held.alloc_tensors(b.buffer_type()).unwrap();
    for (w, (ty, ne)) in named.iter().zip(shapes) {
        let v = random(ne[0] * ne[1]);
        match *ty {
            types::F32 => w.set_f32(&v),
            _ => w.set_bytes(&crate::ggml::quantize(*ty, &v, ne[0] as usize)),
        }
    }
    let ctx = Context::new(64, 64);
    // SAFETY: the weights outlive the graph; a tensor of another context is only read.
    let ws: Vec<Tensor<'_>> = named.iter().map(|w| ctx.wrap(w.raw())).collect();
    let x = ctx.new_tensor(types::F32, &[8, 3]).as_input();
    let mut g = ctx.new_graph(64);
    g.expand(build(&ctx, x, &ws));
    ctx.alloc_graph(&g, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    x.set_f32(&random(24));
    let t = record(|| b.compute(&g).unwrap());
    let leaf = |i: usize| {
        t.nodes
            .iter()
            .position(|n| n.name == format!("w{i}"))
            .unwrap()
    };
    let ws = (0..shapes.len()).map(leaf).collect();
    (t, ws)
}

/// The cut of `t` over ranks of `speeds` that a sum costs `sum_ns`, after checking that it
/// computes what the whole graph does; and why others are none.
fn right(t: &Trace, ws: &[usize], speeds: &[u64]) -> (Model, Candidate, Vec<String>) {
    let m = model(t, ws);
    let none = Maps::new();
    let (_, whole) = run(t, &Split::new(&m, &none).unwrap(), None);
    let (best, refused) = cut(&m, speeds, 0);
    let (r, _) = run(t, &Split::new(&m, &best.maps).unwrap(), Some(&whole));
    assert!(r.worst.0 < 1e-5, "{r:?}");
    (m, best, refused)
}

const UP: (ffi::ggml_type, [i64; 2]) = (types::F32, [8, 16]);

/// A partial result with two readers of which one needs the value: one sum, and the other
/// reader goes on from the value (a second sum of what it makes would count it twice).
#[test]
fn a_partial_result_with_two_readers_is_summed_once() {
    let (t, ws) = toy(&[UP, (types::F32, [16, 8])], |c, x, w| {
        let y = c.mul_mat(w[1], c.silu(c.mul_mat(w[0], x)));
        let z = c.scale(y, 2.0);
        c.rms_norm(c.add(c.rms_norm(y, 1e-6), z), 1e-6)
    });
    for n in 2..6 {
        let (_, best, _) = right(&t, &ws, &vec![1; n]);
        assert_eq!((best.maps.len(), best.joins.len()), (1, 1));
    }
}

/// A projection over cut entries joined to entries every rank has would count the latter once
/// a rank: not cut.
#[test]
fn a_projection_over_cut_and_whole_entries_is_refused() {
    let (t, ws) = toy(&[UP, (types::F32, [24, 8])], |c, x, w| {
        let x = c.rms_norm(x, 1e-6);
        let y = c.concat(c.mul_mat(w[0], x), x, 0);
        c.rms_norm(c.mul_mat(w[1], y), 1e-6)
    });
    let (_, best, refused) = right(&t, &ws, &[1, 1]);
    assert!(best.maps.is_empty());
    assert!(refused[0].contains("more than one rank"), "{refused:?}");
}

/// The same with a second projection of the whole entries, added: only the cut term is summed.
#[test]
fn a_whole_term_is_added_after_the_sum() {
    let (t, ws) = toy(
        &[UP, (types::F32, [16, 8]), (types::F32, [8, 8])],
        |c, x, w| {
            let x = c.rms_norm(x, 1e-6);
            let y = c.mul_mat(w[1], c.silu(c.mul_mat(w[0], x)));
            c.rms_norm(c.add(y, c.mul_mat(w[2], x)), 1e-6)
        },
    );
    let (_, best, _) = right(&t, &ws, &[1, 1, 1]);
    assert_eq!((best.maps.len(), best.joins.len()), (1, 1));
}

/// Rows in blocks of 32 of which the parts are 16, 64 and 16 long: half of each part is 48 and
/// 48 entries but no whole blocks.
#[test]
fn every_run_of_a_cut_is_whole_blocks() {
    let shapes = [
        (types::F32, [8, 16]),
        (types::F32, [8, 64]),
        (types::Q8_0, [96, 8]),
    ];
    let (t, ws) = toy(&shapes, |c, x, w| {
        let (a, b) = (c.mul_mat(w[0], x), c.mul_mat(w[1], x));
        c.rms_norm(c.mul_mat(w[2], c.concat(c.concat(a, b, 0), a, 0)), 1e-6)
    });
    let (m, best, _) = right(&t, &ws, &[1, 1]);
    let s = Split::new(&m, &best.maps).unwrap();
    for r in 0..2 {
        let k = s.kept(&m.dims[ws[2]][0][0], r);
        assert!(
            k.chunks(32).all(|b| b.len() == 32 && b[0] % 32 == 0),
            "{k:?}"
        );
    }
}
