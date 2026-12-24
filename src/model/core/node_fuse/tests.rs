//! The rewrite on CPU graphs: the chains it takes over against ggml's own nodes computing them.

use super::*;
use crate::ggml::{Backend, ComputeAllocator, Context, ffi, op_of, types};

/// Deterministic values in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// A MoE layer's tail as the models build it, for `n` tokens of `e` columns and `k` experts:
/// `mul(experts, w)`, a view per expert and their adds in order, then (with `gate`)
/// `add(sum, mul(sh, sigmoid(g)))`, computed on the CPU, rewritten first when `rewrite`:
/// (output, what the rewrite did).
fn tail(e: i64, k: i64, n: i64, gate: bool, rewrite: bool) -> (Vec<f32>, Counts) {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    let ctx = Context::new(256, 256);
    let experts = ctx.new_tensor(types::F32, &[e, k, n]).as_input();
    let w = ctx.new_tensor(types::F32, &[1, k, n]).as_input();
    let sh = ctx.new_tensor(types::F32, &[e, n]).as_input();
    // The gate logit a row of a wider matmul output, as in the models.
    let joined = ctx.new_tensor(types::F32, &[3, n]).as_input();
    let g = ctx.view_2d(joined, [1, n], joined.nb()[1], 4);
    let weighted = ctx.mul(experts, w);
    let nb = weighted.nb();
    let view = |j: i64| ctx.view_2d(weighted, [e, n], nb[2], j as usize * nb[1]);
    let mut sum = ctx.add(view(0), view(1));
    for j in 2..k {
        sum = ctx.add(sum, view(j));
    }
    let out = if gate {
        ctx.add(sum, ctx.mul(sh, ctx.sigmoid(g)))
    } else {
        sum
    }
    .as_output();
    let mut graph = ctx.new_graph(256);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // SAFETY: an allocated graph that has not run.
    let c = if rewrite {
        unsafe { rewrite_graph(graph.raw(), false) }
    } else {
        Counts::default()
    };
    if rewrite {
        // SAFETY: the output node is a valid tensor.
        let op = unsafe { op_of(out.raw()) }.map(|op| op.name);
        assert_eq!(op, Some("moe_sum_gate"), "the output is the op");
    }
    experts.set_f32(&noise((e * k * n) as usize, 11));
    w.set_f32(&noise((k * n) as usize, 12));
    // Without the gate its inputs are not in the graph and get no memory.
    if gate {
        sh.set_f32(&noise((e * n) as usize, 13));
        let l: Vec<f32> = noise((3 * n) as usize, 14)
            .iter()
            .map(|v| v * 8.0)
            .collect();
        joined.set_f32(&l);
    }
    backend.compute(&graph).unwrap();
    (out.to_f32(), c)
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn weighted_sum_rounds_as_ggml() {
    for (e, k, n) in [(64, 10, 1), (64, 10, 3), (33, 2, 5)] {
        let (want, _) = tail(e, k, n, false, false);
        let (got, c) = tail(e, k, n, false, true);
        assert_eq!(c.sum, 1, "{e}x{k}x{n}: {c:?}");
        assert_eq!(c.none, k as usize - 2, "{e}x{k}x{n}: the adds but the last");
        assert!(same_bits(&got, &want), "{e}x{k}x{n}");
    }
}

#[test]
fn weighted_sum_and_gate_as_ggml() {
    for (e, k, n) in [(64, 10, 1), (64, 10, 3), (33, 2, 5)] {
        let (want, _) = tail(e, k, n, true, false);
        let (got, c) = tail(e, k, n, true, true);
        // The inputs are graph inputs (never reused), so the whole tail is one op.
        assert_eq!(c.sum_gate, 1, "{e}x{k}x{n}: {c:?}");
        assert_eq!(
            c.none,
            k as usize + 2,
            "{e}x{k}x{n}: the mul, the other adds, the gate's two"
        );
        // The sum and the gate's mul and add round as ggml's; the CPU's sigmoid may differ from
        // the op's in the last bit (on CUDA both are ggml-cuda's expression).
        assert_eq!(got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-6 * (1.0 + b.abs()),
                "{e}x{k}x{n} [{i}]: {a} vs {b}"
            );
        }
    }
}

#[test]
fn a_sum_read_elsewhere_is_left_alone() {
    let backend = Backend::cpu().unwrap();
    let ctx = Context::new(64, 64);
    let experts = ctx.new_tensor(types::F32, &[8, 3, 2]).as_input();
    let w = ctx.new_tensor(types::F32, &[1, 3, 2]).as_input();
    let weighted = ctx.mul(experts, w);
    let nb = weighted.nb();
    let view = |j: usize| ctx.view_2d(weighted, [8, 2], nb[2], j * nb[1]);
    let partial = ctx.add(view(0), view(1));
    let sum = ctx.add(partial, view(2)).as_output();
    // The first add read outside the chain: the chain cannot go.
    let other = ctx.add(partial, partial).as_output();
    let mut graph = ctx.new_graph(64);
    graph.expand(sum);
    graph.expand(other);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // SAFETY: an allocated graph that has not run.
    let c = unsafe { rewrite_graph(graph.raw(), false) };
    assert_eq!(c, Counts::default());
}

#[test]
fn ids_remap_is_cont_and_get_rows() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(2);
    let (k, n, rows) = (10i64, 3i64, 64i64);
    let ctx = Context::new(64, 64);
    // The ids a strided view (the router's top-k of a wider tensor), so the cont copies.
    // Kept (an output) so the allocator cannot hand its memory to the get_rows, which then
    // overlaps the strided ids and is rightly left alone (so on aarch64).
    let wide = ctx
        .new_tensor(types::I32, &[k + 2, n])
        .as_input()
        .as_output();
    let ids = ctx.view_2d(wide, [k, n], wide.nb()[1], 4);
    let table = ctx.new_tensor(types::I32, &[1, rows]).as_input();
    let flat = ctx.reshape_1d(ctx.cont(ids), k * n);
    let out = ctx.get_rows(table, flat).as_output();
    let mut graph = ctx.new_graph(64);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // SAFETY: an allocated graph that has not run.
    let c = unsafe { rewrite_graph(graph.raw(), false) };
    assert_eq!((c.remap, c.none), (1, 1), "{c:?}");
    // SAFETY: the output node is a valid tensor.
    assert_eq!(
        unsafe { op_of(out.raw()) }.map(|op| op.name),
        Some("ids_remap")
    );
    let w: Vec<i32> = (0..(k + 2) * n)
        .map(|i| ((i * 37 + 5) % rows) as i32)
        .collect();
    let t: Vec<i32> = (0..rows).map(|i| (i * 7 + 1000) as i32).collect();
    wide.set_i32(&w);
    table.set_i32(&t);
    backend.compute(&graph).unwrap();
    let want: Vec<i32> = (0..k * n)
        .map(|i| {
            let (i0, i1) = (i % k, i / k);
            t[w[(i1 * (k + 2) + 1 + i0) as usize] as usize]
        })
        .collect();
    assert_eq!(out.to_i32(), want);
}

/// #836: the readers of each node (ascending, once per source slot, a node reading one twice
/// listed twice) as a scan of every node's sources finds them; tensors that are not nodes
/// have none.
#[test]
fn users_are_each_nodes_readers() {
    let ctx = Context::new(64, 64);
    let x = ctx.new_tensor(types::F32, &[8, 4]).as_input();
    let a = ctx.scale(x, 2.0);
    let b = ctx.add(a, a);
    let v = ctx.view_2d(a, [8, 2], a.nb()[1], 0);
    let c = ctx.mul(b, a);
    let d = ctx.add(ctx.cont(v), ctx.view_2d(c, [8, 2], c.nb()[1], 0));
    let mut graph = ctx.new_graph(64);
    graph.expand(d);
    // SAFETY: a live graph; its node array holds valid tensors.
    unsafe {
        let raw = graph.raw();
        let n = ffi::ggml_graph_n_nodes(raw) as usize;
        let nodes = std::slice::from_raw_parts(ffi::ggml_graph_nodes(raw), n).to_vec();
        let g = Graph::new(raw, nodes.clone());
        for &t in &nodes {
            let want: Vec<usize> = (0..n)
                .flat_map(|i| {
                    (*nodes[i])
                        .src
                        .iter()
                        .filter(move |&&s| s == t)
                        .map(move |_| i)
                })
                .collect();
            assert_eq!(g.users(t), want.as_slice());
        }
        let ia = nodes.iter().position(|&t| t == a.raw()).unwrap();
        assert!(g.users(a.raw()).len() >= 4, "{:?}", g.users(a.raw()));
        assert!(g.users(a.raw()).iter().all(|&i| i > ia));
        assert!(g.users(x.raw()).is_empty(), "x is a leaf");
    }
}

/// #1176: the op in its fused-sum form (`params[3]`) rounds as ggml-cuda's fused sum (the first
/// product, then one FMA per expert) and the shared expert's gate after it; with [`FMA_SKIP`]
/// (`--tp-moe-ep`) it does not read
/// the rows of zero router weights (NaN here: any read would show), and without it reads them
/// as ggml-cuda does (NaN times zero: NaN).
#[test]
fn fused_sum_skips_zero_weight_rows() {
    fused_sum_zero_weight_rows(FMA_SKIP);
}

#[test]
fn fused_sum_reads_zero_weight_rows_without_ep() {
    fused_sum_zero_weight_rows(1);
}

fn fused_sum_zero_weight_rows(fma: i32) {
    let (e, k, n) = (12usize, 6usize, 3usize);
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(2);
    let ctx = Context::new(64, 64);
    let experts = ctx
        .new_tensor(types::F32, &[e as i64, k as i64, n as i64])
        .as_input();
    let w = ctx
        .new_tensor(types::F32, &[1, k as i64, n as i64])
        .as_input();
    let sh = ctx.new_tensor(types::F32, &[e as i64, n as i64]).as_input();
    let g = ctx.new_tensor(types::F32, &[1, n as i64]).as_input();
    let out = ctx
        .external_with(
            &MOE_SUM_GATE,
            types::F32,
            [e as i64, n as i64, 1, 1],
            &[experts, w, sh, g],
            &[1, 1, k as i32, fma],
        )
        .as_output();
    let mut graph = ctx.new_graph(64);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // Every other expert another rank's: weight zero, its row never to be read.
    let wv: Vec<f32> = noise(k * n, 22)
        .iter()
        .enumerate()
        .map(|(i, v)| if i % 2 == 1 { 0.0 } else { v.abs() + 0.01 })
        .collect();
    let mut xv = noise(e * k * n, 21);
    for (r, row) in xv.chunks_mut(e).enumerate() {
        if wv[r] == 0.0 {
            row.fill(f32::NAN);
        }
    }
    let shv = noise(e * n, 23);
    let gv: Vec<f32> = noise(n, 24).iter().map(|v| v * 8.0).collect();
    experts.set_f32(&xv);
    w.set_f32(&wv);
    sh.set_f32(&shv);
    g.set_f32(&gv);
    backend.compute(&graph).unwrap();
    let got = out.to_f32();
    if fma != FMA_SKIP {
        assert!(got.iter().all(|v| v.is_nan()), "{got:?}");
        return;
    }
    for t in 0..n {
        let s = 1.0 / (1.0 + (-gv[t]).exp());
        for col in 0..e {
            let row = |j: usize| {
                let r = t * k + j;
                if wv[r] == 0.0 { 0.0 } else { xv[r * e + col] }
            };
            let wj = |j: usize| wv[t * k + j];
            let sum = (1..k).fold(row(0) * wj(0), |acc, j| row(j).mul_add(wj(j), acc));
            let want = sum + shv[t * e + col] * s;
            let have = got[t * e + col];
            assert_eq!(
                have.to_bits(),
                want.to_bits(),
                "[{t}, {col}]: {have} vs {want}"
            );
        }
    }
}

/// #1183: the op in its fused-sum form over BF16 rows (`fold`'s `fuse_tail` with
/// `--nvfp4-expert-rows-bf16`) gives the bits it gives over the F32 copy of those rows, which
/// is what the graph as built reads (the cast to F32 is exact).
#[test]
fn fused_sum_of_bf16_rows_is_the_f32_copys() {
    let (e, k, n) = (16usize, 5usize, 3usize);
    // Finite BF16 values (the top halves of F32 ones), and their exact F32 widening.
    let bits: Vec<u16> = noise(e * k * n, 31)
        .iter()
        .map(|v| ((v * 300.0).to_bits() >> 16) as u16)
        .collect();
    let wide: Vec<f32> = bits
        .iter()
        .map(|&b| f32::from_bits(u32::from(b) << 16))
        .collect();
    let wv: Vec<f32> = noise(k * n, 32).iter().map(|v| v.abs() + 0.01).collect();
    let shv = noise(e * n, 33);
    let gv: Vec<f32> = noise(n, 34).iter().map(|v| v * 8.0).collect();
    let run = |bf16: bool| {
        let mut backend = Backend::cpu().unwrap();
        backend.set_threads(2);
        let ctx = Context::new(64, 64);
        let ty = if bf16 { types::BF16 } else { types::F32 };
        let experts = ctx
            .new_tensor(ty, &[e as i64, k as i64, n as i64])
            .as_input();
        let w = ctx
            .new_tensor(types::F32, &[1, k as i64, n as i64])
            .as_input();
        let sh = ctx.new_tensor(types::F32, &[e as i64, n as i64]).as_input();
        let g = ctx.new_tensor(types::F32, &[1, n as i64]).as_input();
        let out = ctx
            .external_with(
                &MOE_SUM_GATE,
                types::F32,
                [e as i64, n as i64, 1, 1],
                &[experts, w, sh, g],
                &[1, 1, k as i32, 1],
            )
            .as_output();
        let mut graph = ctx.new_graph(64);
        graph.expand(out);
        ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
            .unwrap();
        if bf16 {
            let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
            experts.set_bytes(&bytes);
        } else {
            experts.set_f32(&wide);
        }
        w.set_f32(&wv);
        sh.set_f32(&shv);
        g.set_f32(&gv);
        backend.compute(&graph).unwrap();
        out.to_f32()
    };
    let (from16, from32) = (run(true), run(false));
    assert!(from32.iter().all(|v| v.is_finite()));
    assert!(same_bits(&from16, &from32), "{from16:?} vs {from32:?}");
}

/// The op with the weights and the gate (`fma`: its params[3]) on `backend` over `e` columns,
/// `k` experts and `n` tokens of finite BF16 rows, read as BF16 (`bf16`) or as their exact F32
/// widening (what the graph as built reads after ggml's copy to F32).
fn sum_gate_of_rows(backend: &mut Backend, e: usize, bf16: bool, fma: i32) -> Vec<f32> {
    let (k, n) = (10usize, 5usize);
    let bits: Vec<u16> = noise(e * k * n, 41)
        .iter()
        .map(|v| ((v * 300.0).to_bits() >> 16) as u16)
        .collect();
    let ctx = Context::new(64, 64);
    let ty = if bf16 { types::BF16 } else { types::F32 };
    let experts = ctx
        .new_tensor(ty, &[e as i64, k as i64, n as i64])
        .as_input();
    let w = ctx
        .new_tensor(types::F32, &[1, k as i64, n as i64])
        .as_input();
    let sh = ctx.new_tensor(types::F32, &[e as i64, n as i64]).as_input();
    let g = ctx.new_tensor(types::F32, &[1, n as i64]).as_input();
    let out = ctx
        .external_with(
            &MOE_SUM_GATE,
            types::F32,
            [e as i64, n as i64, 1, 1],
            &[experts, w, sh, g],
            &[1, 1, k as i32, fma],
        )
        .as_output();
    let mut graph = ctx.new_graph(64);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    if bf16 {
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        experts.set_bytes(&bytes);
    } else {
        let wide: Vec<f32> = bits
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();
        experts.set_f32(&wide);
    }
    w.set_f32(&noise(k * n, 42));
    sh.set_f32(&noise(e * n, 43));
    let gv: Vec<f32> = noise(n, 44).iter().map(|v| v * 8.0).collect();
    g.set_f32(&gv);
    backend.compute(&graph).unwrap();
    out.to_f32()
}

/// #1183: the op in its plain form over BF16 rows (`fold`'s `plain_tail`) gives the bits it
/// gives over their F32 copy (ggml's unfused chain's rounding), on the CPU.
#[test]
fn plain_sum_of_bf16_rows_is_the_f32_copys() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(2);
    for e in [64, 33] {
        let from16 = sum_gate_of_rows(&mut backend, e, true, 0);
        let from32 = sum_gate_of_rows(&mut backend, e, false, 0);
        assert!(from32.iter().all(|v| v.is_finite()));
        assert!(same_bits(&from16, &from32), "{e}: {from16:?} vs {from32:?}");
    }
}

/// #1183: on a GPU, the plain form over BF16 rows (the plain tail kernels, 4 columns a thread
/// and one) against the plain form over their F32 copy (`moe_sum_gate_kernel`, ggml's unfused
/// chain's rounding), and the fused form over BF16 rows against the fused form over F32, bit
/// for bit.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_sum_of_bf16_rows_is_the_f32_copys() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for fma in [0, 1] {
        for e in [2048, 64, 33] {
            let from16 = sum_gate_of_rows(&mut backend, e, true, fma);
            let from32 = sum_gate_of_rows(&mut backend, e, false, fma);
            assert!(from32.iter().all(|v| v.is_finite()));
            let i = from16
                .iter()
                .zip(&from32)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(i, None, "fma {fma}, {e} columns");
        }
    }
}

/// #1183: of two BF16 casts of one F32 node's values (one of a reshape of it), one read by FP8
/// codes made from BF16, the later becomes a reshape of the earlier, and the views of it views
/// of the earlier; a cast no such codes read, or of other values, stays; the undo puts every
/// node back.
#[test]
fn one_bf16_cast_of_a_layers_input() {
    let ctx = Context::new(64, 64);
    let x = ctx.new_tensor(types::F32, &[64, 8]).as_input();
    let h = ctx.scale(x, 2.0);
    let other = ctx.scale(x, 3.0);
    let experts = ctx.cast(ctx.reshape_4d(h, [64, 2, 4, 1]), types::BF16);
    let shexp = ctx.cast(h, types::BF16);
    let codes = crate::model::fp8_act::plain_bf16(&ctx, shexp);
    let view = ctx.reshape_4d(shexp, [64, 2, 4, 1]);
    let alone = ctx.cast(other, types::BF16);
    let twice = ctx.cast(other, types::BF16);
    let mut graph = ctx.new_graph(64);
    for t in [
        ctx.cast(experts, types::F32),
        codes,
        ctx.cast(view, types::F32),
    ] {
        graph.expand(t.as_output());
    }
    graph.expand(ctx.add(ctx.cast(alone, types::F32), ctx.cast(twice, types::F32)));
    // SAFETY: a live graph; its node array holds valid tensors.
    unsafe {
        let raw = graph.raw();
        let n = ffi::ggml_graph_n_nodes(raw) as usize;
        let nodes = std::slice::from_raw_parts(ffi::ggml_graph_nodes(raw), n).to_vec();
        let at = |t: Node| nodes.iter().position(|&u| u == t).unwrap();
        let (first, later) = if at(experts.raw()) < at(shexp.raw()) {
            (experts, shexp)
        } else {
            (shexp, experts)
        };
        let before: Vec<ffi::ggml_tensor> = nodes.iter().map(|&t| std::ptr::read(t)).collect();
        let mut g = Graph::new(raw, nodes.clone());
        let mut saved = Vec::new();
        assert_eq!(g.one_cast(&mut saved), 1);
        let t = &*later.raw();
        // A view node reading the earlier cast (not `GGML_OP_NONE`, which ggml's allocator does
        // not count as keeping it alive).
        assert_eq!(t.op, ffi::ggml_op_GGML_OP_RESHAPE);
        assert_eq!(t.view_src, first.raw());
        assert_eq!(t.view_offs, 0);
        assert_eq!(t.src[0], first.raw());
        assert!(t.src[1..].iter().all(|s| s.is_null()));
        assert_eq!((*first.raw()).op, ffi::ggml_op_GGML_OP_CPY);
        assert_eq!((*view.raw()).view_src, first.raw());
        for c in [alone, twice] {
            assert_eq!((*c.raw()).op, ffi::ggml_op_GGML_OP_CPY);
        }
        for (t, was) in &saved {
            std::ptr::copy_nonoverlapping(was, *t, 1);
        }
        for (&t, was) in nodes.iter().zip(&before) {
            assert_eq!((*t).op, was.op);
            assert_eq!((*t).src, was.src);
            assert_eq!((*t).view_src, was.view_src);
        }
    }
}

/// A MoE tail over the BF16 rows of grouped NVFP4 experts read back as F32, half of them another
/// rank's (`--tp-moe-ep`: ids of -1, router weights 0), on the CPU: the tail's values, with
/// `fuse` made by [`Graph::fuse_tail`] in a graph planned again. `a4`: the W4A4 ops, else the
/// W4A16 ones. `reader`: something else reads the experts' rows too. Checks what the rewrite did.
fn ep_tail_of_bf16_rows(a4: bool, reader: bool, fuse: bool) -> Vec<f32> {
    use crate::model::nvfp4_a4;
    use crate::model::nvfp4_mm::{self, Act};
    let (e, m, n_expert, k, n) = (128i64, 64i64, 8i64, 4i64, 6i64);
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    let weights = Context::new(4, 0);
    let [wg, wu, wd] =
        [(e, m), (e, m), (m, e)].map(|(a, b)| weights.new_tensor(types::NVFP4, &[a, b, n_expert]));
    weights.alloc_tensors(backend.buffer_type()).unwrap();
    for (seed, w) in [wg, wu, wd].into_iter().enumerate() {
        let bytes: Vec<u8> = (0..w.nbytes() / 36)
            .flat_map(|i| {
                let mut b = [0u8; 36];
                b[..4].copy_from_slice(&[0x30, 0x38, 0x28, 0x34]);
                for (j, v) in b[4..].iter_mut().enumerate() {
                    *v = (((i + 5 * seed) * 7 + j * 13) % 251) as u8;
                }
                b
            })
            .collect();
        w.set_bytes(&bytes);
    }
    let ctx = Context::new(256, 256);
    let x = ctx.new_tensor(types::F32, &[e, 1, n]).as_input();
    let ids = ctx.new_tensor(types::I32, &[k, n]).as_input();
    let w = ctx.new_tensor(types::F32, &[1, k, n]).as_input();
    let sh = ctx.new_tensor(types::F32, &[e, n]).as_input();
    let g = ctx.new_tensor(types::F32, &[1, n]).as_input();
    let (glu, rows) = if a4 {
        let glu = nvfp4_a4::swiglu_id_quantized(&ctx, wg, wu, x, ids, None, None);
        let glu = nvfp4_mm::skips(glu);
        let rows = nvfp4_a4::mul_mat_id_quantized(&ctx, wd, glu, ids, None, Act::Bf16);
        (glu, nvfp4_mm::skips(rows))
    } else {
        let glu = nvfp4_mm::skips(nvfp4_mm::swiglu_id(&ctx, wg, wu, x, ids, None, None));
        let rows = nvfp4_mm::mul_mat_id_act(&ctx, wd, glu, ids, None, Act::Bf16);
        (glu, nvfp4_mm::skips(rows))
    };
    let mut graph = ctx.new_graph(256);
    if reader {
        graph.expand(ctx.cont(rows).as_output());
    }
    let cast = ctx.cast(rows, types::F32);
    let weighted = ctx.mul(cast, w);
    let nb = weighted.nb();
    let view = |j: i64| ctx.view_2d(weighted, [e, n], nb[2], j as usize * nb[1]);
    let mut sum = ctx.add(view(0), view(1));
    for j in 2..k {
        sum = ctx.add(sum, view(j));
    }
    let out = ctx.add(sum, ctx.mul(sh, ctx.sigmoid(g))).as_output();
    graph.expand(out);
    let allocator = ComputeAllocator::new(backend.buffer_type());
    let allocator = if fuse {
        allocator.with_relayout(fold::FUSE_TAIL_RELAYOUT)
    } else {
        allocator
    };
    ctx.alloc_graph(&graph, allocator).unwrap();
    // SAFETY: the graph's nodes are valid tensors.
    unsafe {
        let node = |t: crate::ggml::Tensor<'_>| (*t.raw()).view_src;
        let unread = |t| nvfp4_mm::unread(&*node(t));
        if fuse {
            assert_eq!(op_of(out.raw()).map(|o| o.name), Some("moe_sum_gate"));
            assert_eq!(
                (*out.raw()).src[0],
                rows.raw(),
                "the op reads the BF16 rows"
            );
            for t in [cast, weighted, sum] {
                assert_eq!((*t.raw()).op, ffi::ggml_op_GGML_OP_NONE);
                assert!((*t.raw()).src.iter().all(|s| s.is_null()));
            }
            assert_eq!((unread(rows), unread(glu)), (!reader, !reader));
        } else {
            assert_eq!((*cast.raw()).op, ffi::ggml_op_GGML_OP_CPY);
            assert!(!unread(rows) && !unread(glu));
        }
    }
    x.set_f32(&noise((e * n) as usize, 51));
    let own = |i: usize| i % 2 == 0;
    let slots: Vec<i32> = (0..(k * n) as usize)
        .map(|i| if own(i) { (i % 7) as i32 } else { -1 })
        .collect();
    ids.set_i32(&slots);
    // Powers of two: a product is exact, so ggml's rounded one and the op's FMA agree bit for bit.
    let wv: Vec<f32> = (0..(k * n) as usize)
        .map(|i| if own(i) { [0.25, 0.5, 2.0][i % 3] } else { 0.0 })
        .collect();
    w.set_f32(&wv);
    sh.set_f32(&noise((e * n) as usize, 52));
    g.set_f32(&noise(n as usize, 53));
    backend.compute(&graph).unwrap();
    out.to_f32()
}

/// #1456: under `--tp-moe-ep` the fused tail over BF16 expert rows reads them itself, their cast
/// to F32 goes, the experts' nodes are marked as leaving the other rank's rows unwritten, and the
/// values are those of the graph as built. With another reader of the rows nothing is marked.
#[test]
fn ep_tail_reads_bf16_rows_and_marks_the_unread_ones() {
    for a4 in [false, true] {
        let want = ep_tail_of_bf16_rows(a4, false, false);
        assert!(want.iter().all(|v| v.is_finite()) && want.iter().any(|&v| v != 0.0));
        for reader in [false, true] {
            let got = ep_tail_of_bf16_rows(a4, reader, true);
            assert!(same_bits(&got, &want), "a4 {a4}, another reader {reader}");
        }
    }
}
