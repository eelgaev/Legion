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
    build_rank(0, ty, f)
}

fn build_rank(
    rank: usize,
    ty: ffi::ggml_type,
    f: impl for<'a> Fn(&'a Context, [Tensor<'a>; 3], &dyn Fn(Tensor<'a>) -> Tensor<'a>) -> Tensor<'a>,
) -> Result<(), String> {
    let cpu = Backend::cpu().unwrap().buffer_type();
    let sum = PairSum::new([cpu, cpu], cpu, 64).unwrap();
    let ctx = Context::new(64, 64);
    let w = ctx.new_tensor(ty, &[64, 8]).as_input();
    let x = ctx.new_tensor(types::F32, &[64, 3]).as_input();
    let r = ctx.new_tensor(types::F32, &[8, 3]).as_input();
    let _guard = Guard::over(
        [1; 32],
        vec![(w.raw() as usize, (true, "down".into()))],
        None,
    );
    let mut g = ctx.new_graph(64);
    g.expand(f(&ctx, [w, x, r], &|t| all_reduce(&ctx, &sum, rank, t)));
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
    static DENSE: ExternalOp = ExternalOp {
        name: "dense_mv",
        cpu: nothing,
        cuda: None,
    };
    let packed = build(types::F32, |c, [w, x, _], sum| {
        let other = c.new_tensor(types::F32, &[64, 8]).as_input();
        sum(c.external(&DENSE, types::F32, [48, 1, 1, 1], &[x, w, other]))
    });
    refused(packed, "mixes other products");
    refused(with(&NEW, 0), "new_mm is not known");
    with(&FEW, 0).unwrap();
    refused(with(&FEW, 1), "puts an activation");
}

#[test]
fn only_a_trial_runs_what_the_check_refuses() {
    let bad = || Err("down is never summed".to_string());
    assert!(verdict(bad(), false).is_err());
    assert!(verdict(bad(), true).is_ok());
    assert!(verdict(Ok(()), false).is_ok());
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

#[test]
fn nonlinear_before_sum() {
    let graph = build(types::F32, |c, [w, x, _], sum| {
        sum(c.rms_norm(c.mul_mat(w, x), 1e-5))
    });
    refused(graph, "RMS_NORM reads");
}

fn gathered(trailing: i32) -> Result<(), String> {
    build(types::F32, |c, [w, x, _], sum| {
        let projected = sum(c.mul_mat(w, x));
        let full = c.concat(
            projected,
            c.new_tensor(types::F32, &[8, trailing as i64]).as_input(),
            1,
        );
        let local = c.view_2d(full, [8, 3], 32, 0);
        sum(c.pad_ext(local, [0; 4], [0, trailing, 0, 0]))
    })
}

#[test]
fn token_ranges_cannot_overlap() {
    gathered(2).unwrap();
    assert!(gathered(1).unwrap_err().contains("token gather"));
}

#[test]
fn token_ranges_cannot_leave_a_hole() {
    gathered(3).unwrap();
    assert!(gathered(4).unwrap_err().contains("token gather"));
}

fn routed<'a>(c: &'a Context, w: Tensor<'a>, x: Tensor<'a>) -> Tensor<'a> {
    let ids = c.new_tensor(types::I32, &[2, 3]).as_input();
    let w = c.reshape_3d(w, 64, 4, 2);
    let down = c.mul_mat_id(w, c.reshape_3d(x, 64, 1, 3), ids);
    let weights = c.new_tensor(types::F32, &[1, 2, 3]).as_input();
    c.mul(down, weights)
}

#[test]
fn routed_choices_are_added_once() {
    let graph = |second| {
        build(types::F32, |c, [w, x, _], sum| {
            let y = routed(c, w, x);
            let choice = |i| c.view_2d(y, [4, 3], 32, i);
            let a = choice(0);
            sum(match second {
                Some(i) => c.add(a, choice(i)),
                None => a,
            })
        })
    };
    graph(Some(16)).unwrap();
    refused(graph(Some(0)), "ADD reads");
    // all_reduce makes a noncontiguous choice contiguous first.
    refused(graph(None), "CONT reads");
}

#[test]
fn packed_sum_has_two_distinct_products_and_views() {
    let graph = |repeat, offset| {
        build(types::F32, |c, [w, x, _], sum| {
            let a = c.reshape_1d(c.mul_mat(w, x), 24);
            let b = if repeat {
                a
            } else {
                c.reshape_1d(c.mul_mat(w, x), 24)
            };
            let joined = sum(c.concat(a, b, 0));
            let view = |at| c.view_2d(joined, [8, 3], 32, at);
            c.add(view(0), view(offset))
        })
    };
    graph(false, 96).unwrap();
    refused(graph(true, 96), "summed twice");
    assert!(graph(false, 92).unwrap_err().contains("packed sum"));
}

#[test]
fn expert_epilogues_and_weighted_rewrites() {
    use crate::model::core::{fused, mmq_few, node_fuse};
    let graph = |activate, gate: Option<bool>| {
        build(types::F32, |c, [w, x, _], sum| {
            let ids = c.new_tensor(types::I32, &[2, 3]).as_input();
            let w = c.reshape_3d(w, 64, 4, 2);
            let down = mmq_few::mul_mat_id(c, w, c.reshape_3d(x, 64, 1, 3), ids);
            if activate {
                assert!(mmq_few::fuse_relu_clamp_sqr(down, 0.5, 2.));
            }
            let weights = c.new_tensor(types::F32, &[1, 2, 3]).as_input();
            let y = match gate {
                None => fused::moe_combine(c, down, weights),
                Some(add) => {
                    let mut args = vec![c.mul(down, weights)];
                    if add {
                        args.push(c.new_tensor(types::F32, &[4, 3]).as_input());
                        args.push(c.new_tensor(types::F32, &[1, 3]).as_input());
                    }
                    c.external_with(
                        &node_fuse::MOE_SUM_GATE,
                        types::F32,
                        [4, 3, 1, 1],
                        &args,
                        &[0, i32::from(add), 2],
                    )
                }
            };
            sum(y)
        })
    };
    graph(false, None).unwrap();
    graph(false, Some(false)).unwrap();
    refused(graph(true, None), "mmq_few puts an activation");
    refused(graph(false, Some(true)), "moe_sum_gate reads");
}

/// The gate and up stacks of a rank's rows give its own part of the activation, by whatever
/// kernel. The same kernel over cut columns is unknown.
#[test]
fn a_gated_activation_of_cut_rows_needs_no_sum() {
    unsafe fn nothing(_: &ffi::ggml_tensor, _: usize, _: usize) {}
    static GLU: ExternalOp = ExternalOp {
        name: "new_glu_id",
        cpu: nothing,
        cuda: None,
    };
    let graph = |columns| {
        let cpu = Backend::cpu().unwrap().buffer_type();
        let sum = PairSum::new([cpu, cpu], cpu, 64).unwrap();
        let ctx = Context::new(64, 64);
        let up = ctx.new_tensor(types::F32, &[8, 64, 2]).as_input();
        let down = ctx.new_tensor(types::F32, &[64, 8, 2]).as_input();
        let x = ctx.new_tensor(types::F32, &[8, 1, 3]).as_input();
        let ids = ctx.new_tensor(types::I32, &[2, 3]).as_input();
        let _guard = Guard::over(
            [1; 32],
            vec![
                (up.raw() as usize, (columns, "up".into())),
                (down.raw() as usize, (true, "down".into())),
            ],
            None,
        );
        let act = ctx.external(&GLU, types::F32, [64, 2, 3, 1], &[up, x, ids]);
        let y = ctx.mul_mat_id(down, act, ids);
        let choice = |i| ctx.view_2d(y, [8, 3], y.nb()[2], i * y.nb()[1]);
        let mut g = ctx.new_graph(64);
        g.expand(all_reduce(&ctx, &sum, 0, ctx.add(choice(0), choice(1))));
        ctx.alloc_graph(&g, ComputeAllocator::new(cpu))
    };
    graph(false).unwrap();
    let e = graph(true).unwrap_err().to_string();
    assert!(
        e.contains("new_glu_id is not a known expert product"),
        "{e}"
    );
}

#[test]
fn routed_and_gated_products_share_one_sum() {
    use crate::model::core::node_fuse::MOE_SUM_GATE;
    let graph = |defer, twice| {
        build(types::F32, |c, [w, x, _], sum| {
            let sh = c.mul_mat(c.view_2d(w, [64, 4], w.nb()[1], 0), x);
            let gate = c.new_tensor(types::F32, &[1, 3]).as_input();
            let y = c.external_with(
                &MOE_SUM_GATE,
                types::F32,
                [4, 3, 1, 1],
                &[routed(c, w, x), sh, gate],
                &[0, 1, 2, 0, defer],
            );
            if twice {
                c.add(sum(y), sum(sh))
            } else {
                sum(y)
            }
        })
    };
    graph(0, false).unwrap();
    refused(graph(1, false), "moe_sum_gate reads");
    refused(graph(0, true), "summed twice");
}

#[test]
fn partial_rows_can_be_selected_before_the_sum() {
    let graph = |early| {
        build(types::F32, |c, [w, x, r], sum| {
            let ids = c.new_tensor(types::I32, &[2]).as_input();
            let select = |y| c.get_rows(y, ids);
            let (a, b) = (select(c.mul_mat(w, x)), select(r));
            if early {
                sum(c.add(a, b))
            } else {
                c.add(sum(a), b)
            }
        })
    };
    graph(false).unwrap();
    refused(graph(true), "ADD reads");
}

#[test]
fn correct_padding_does_not_prove_ownership() {
    let graph = |offset| {
        build_rank(1, types::F32, |c, [w, x, _], sum| {
            let y = sum(c.mul_mat(w, x));
            let full = c.concat(y, c.view_2d(y, [8, 2], 32, 0), 1);
            let slice = c.view_2d(full, [8, 2], 32, offset);
            sum(c.pad_ext(c.silu(slice), [0, 3, 0, 0], [0; 4]))
        })
    };
    graph(96).unwrap();
    assert!(graph(0).unwrap_err().contains("wrong input columns"));
}

#[test]
fn a_cache_view_and_its_views_still_need_a_sum() {
    let graph = |reduce| {
        build(types::F32, |c, [w, x, _], sum| {
            let cache = c.new_tensor(types::F32, &[64, 16]).as_input();
            let copy = c.view_2d(cache, [64, 8], 256, 2048);
            c.weight_sources
                .borrow_mut()
                .insert(copy.raw() as usize, w.raw() as usize);
            let y = c.mul_mat(c.view_2d(copy, [64, 8], 256, 0), x);
            let whole = c.mul_mat(c.view_2d(cache, [64, 8], 256, 0), x);
            c.add(if reduce { sum(y) } else { y }, whole)
        })
    };
    graph(true).unwrap();
    refused(graph(false), "ADD reads");
}

#[test]
fn a_partial_cannot_escape_through_an_output_view_or_in_place_write() {
    refused(
        build(types::F32, |c, [w, x, _], sum| {
            sum(c.mul_mat(w, x).as_output())
        }),
        "unsummed output",
    );
    refused(
        build(types::F32, |c, [w, x, _], sum| {
            sum(c.view_2d(c.mul_mat(w, x), [8, 2], 32, 0))
        }),
        "VIEW reads",
    );
    refused(
        build(types::F32, |c, [w, x, r], sum| {
            let out = c.mul(r, c.mul_mat(w, x));
            // SAFETY: model an in-place multiplication on a fresh node, never executed.
            unsafe { (*out.raw()).view_src = r.raw() };
            c.add(sum(out), r)
        }),
        "MUL reads",
    );
}

#[test]
fn only_plain_network_sums_discharge_a_partial() {
    use crate::tp_net;
    let mut peers = tp_net::tests::comms(2, std::time::Duration::from_secs(5));
    let c = tp_net::register(peers.pop().unwrap());
    let err = build(types::F32, |ctx, [w, x, _], _| {
        tp_net::all_reduce(ctx, -1, ctx.mul_mat(w, x))
    })
    .unwrap_err();
    assert!(err.contains("wrong communicator"), "{err}");
    refused(
        build(types::F32, |ctx, [w, x, _], sum| sum(ctx.mul_mat(x, w))),
        "no matmul",
    );
    build(types::F32, |ctx, [w, x, r], _| {
        ctx.add(tp_net::all_reduce(ctx, c.id(), ctx.mul_mat(w, x)), r)
    })
    .unwrap();
    refused(
        build(types::F32, |ctx, [w, x, r], _| {
            tp_net::all_reduce_add(ctx, c.id(), ctx.mul_mat(w, x), r)
        }),
        "tp_all_reduce",
    );
}
