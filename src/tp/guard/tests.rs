use super::*;
use crate::ggml::{
    Backend, ComputeAllocator, Context, ExternalOp, GgmlError, Tensor, set_external_param, types,
};
use crate::model::core::pair::sum::{PairSum, all_reduce};
use crate::model::fp8;

/// What building and allocating a graph over the column-cut weight `w` (of type `ty`), its
/// input `x`, the residual `r` and the ranks' sum says.
fn build(
    ty: ffi::ggml_type,
    f: impl for<'a> Fn(&'a Context, [Tensor<'a>; 3], &dyn Fn(Tensor<'a>) -> Tensor<'a>) -> Tensor<'a>,
) -> Result<(), String> {
    let cpu = Backend::cpu().unwrap().buffer_type();
    let sum = PairSum::new([cpu, cpu], cpu, 64).unwrap();
    let ctx = Context::new(64, 64);
    let w = ctx.new_tensor(ty, &[64, 8]).as_input();
    let x = ctx.new_tensor(types::F32, &[64, 3]).as_input();
    let r = ctx.new_tensor(types::F32, &[8, 3]).as_input();
    let _guard = Guard::over([1; 32], vec![(w.raw() as usize, (true, "down".into()))]);
    let mut g = ctx.new_graph(64);
    g.expand(f(&ctx, [w, x, r], &|t| all_reduce(&ctx, &sum, 0, t)));
    match ctx.alloc_graph(&g, ComputeAllocator::new(cpu)) {
        Ok(()) => Ok(()),
        Err(GgmlError::Refused(e)) => Err(e),
        Err(e) => panic!("{e}"),
    }
}

#[track_caller]
fn refused(r: Result<(), String>, why: &str) {
    let e = r.unwrap_err();
    assert!(e.contains(why) && e.contains("down"), "{e}");
}

/// The residual is added to the sum, never to a rank's part of it, by whatever op.
#[test]
fn hidden_residual() {
    let f32s = types::F32;
    build(f32s, |c, [w, x, r], sum| {
        c.add(sum(c.reshape_2d(c.mul_mat(w, x), 8, 3)), r)
    })
    .unwrap();
    let before = build(f32s, |c, [w, x, r], sum| sum(c.add(c.mul_mat(w, x), r)));
    refused(before, "ADD reads a rank's part");
    // The op of FP8 matmuls with the add in its epilogue, and the same op without.
    let inside = build(types::I8, |c, [w, x, r], sum| {
        sum(fp8::mul_mat_dynamic_add(c, w, x, None, r))
    });
    refused(inside, "fp8_mm8 adds the residual");
    build(types::I8, |c, [w, x, r], sum| {
        c.add(sum(fp8::mul_mat_dynamic(c, w, x, None)), r)
    })
    .unwrap();
}

/// An op that is not known to only multiply is refused, and one that does more to its product.
#[test]
fn unknown_kernels() {
    unsafe fn nothing(_: &ffi::ggml_tensor, _: usize, _: usize) {}
    static NEW: ExternalOp = ExternalOp {
        name: "new_mm",
        cpu: nothing,
        cuda: None,
    };
    static FEW: ExternalOp = ExternalOp {
        name: "mmq_few_dense",
        cpu: nothing,
        cuda: None,
    };
    let with = |op: &'static ExternalOp, act: i32| {
        build(types::F32, move |c, [w, x, _], sum| {
            let y = c.external(op, types::F32, [8, 3, 1, 1], &[w, x]);
            // SAFETY: a fresh node of an external op.
            unsafe { set_external_param(y.raw(), 0, act) };
            sum(y)
        })
    };
    refused(with(&NEW, 0), "new_mm is not known");
    with(&FEW, 0).unwrap();
    refused(with(&FEW, 1), "puts an activation");
}

/// Every product is summed once, and nothing else is.
#[test]
fn one_sum() {
    let f32s = types::F32;
    refused(
        build(f32s, |c, [w, x, _], _| c.mul_mat(w, x)),
        "never summed",
    );
    let twice = build(f32s, |c, [w, x, _], sum| {
        let y = c.mul_mat(w, x);
        c.mul(sum(y), sum(y))
    });
    refused(twice, "summed twice");
    let again = build(f32s, |c, [w, x, _], sum| sum(sum(c.mul_mat(w, x))));
    assert!(again.unwrap_err().contains("no rank's part"));
}

#[test]
fn fused_post_norm_must_follow_the_sum() {
    use crate::model::gemma4::meta_ops;
    for next in [false, true] {
        let graph = |before: bool| {
            build(types::F32, |c, [w, x, r], sum| {
                let scale = c.new_tensor(types::F32, &[8]).as_input();
                let y = c.mul_mat(w, x);
                let y = if before { y } else { sum(y) };
                let z = if next {
                    let w2 = c.new_tensor(types::F32, &[8]).as_input();
                    meta_ops::norm_add_norm(c, y, scale, r, None, w2, (1e-8, 1e-5)).1
                } else {
                    meta_ops::norm_add(c, y, scale, r, 1e-8)
                };
                if before { sum(z) } else { z }
            })
        };
        graph(false).unwrap();
        let name = if next {
            "gemma_norm_add_norm"
        } else {
            "gemma_norm_add"
        };
        refused(graph(true), &format!("{name} reads a rank's part"));
    }
}

#[test]
fn steering_needs_the_complete_write() {
    use crate::model::core::cvec::{Mode, apply};
    let graph = |before| {
        build(types::F32, |c, [w, x, r], sum| {
            let dirs = c.new_tensor(types::F32, &[8]).as_input();
            let coef = c.new_tensor(types::F32, &[3]).as_input();
            let y = c.mul_mat(w, x);
            let y = if before { y } else { sum(y) };
            let out = apply(c, y, dirs, coef, Mode::Add);
            c.add(if before { sum(out) } else { out }, r)
        })
    };
    graph(false).unwrap();
    refused(graph(true), "cvec reads a rank's part");
}
