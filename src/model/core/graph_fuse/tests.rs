use super::program::{Form, Ix, Output, T, region};
use super::*;
use crate::ggml::{self, Backend, ComputeAllocator, Graph, Tensor, types};
use crate::model::fp8;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / 8_388_608.0 - 1.0
        })
        .collect()
}

/// Random bytes make a valid block of every type here but for its half floats: quantized rows,
/// a few of them repeated.
fn weight<'a>(ctx: &'a Context, ty: ffi::ggml_type, k: i64, rows: i64) -> Tensor<'a> {
    let _ = (k, rows);
    ctx.new_tensor(ty, &[k, rows])
}

fn fill(w: Tensor<'_>, seed: u64) {
    let [k, rows, ..] = w.ne();
    if w.ty() == types::F32 {
        w.set_f32(&values(seed, w.elements()));
        return;
    }
    if w.ty() == types::I8 {
        // Every FP8 code but the two NaNs, in a made-up order.
        let codes: Vec<u8> = (0..=255u8).filter(|c| c & 0x7f != 0x7f).collect();
        let at = |v: f32| ((v + 1.0) * 127.0) as usize % codes.len();
        let mut b: Vec<u8> = values(seed, w.elements())
            .into_iter()
            .map(|v| codes[at(v)])
            .collect();
        b[..codes.len()].copy_from_slice(&codes);
        w.set_bytes(&b);
        return;
    }
    if w.ty() == types::BF16 {
        let v = values(seed, w.elements());
        let b: Vec<u8> = v
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_ne_bytes())
            .collect();
        w.set_bytes(&b);
        return;
    }
    let some = rows.min(37);
    let bytes = ggml::quantize(w.ty(), &values(seed, (k * some) as usize), k as usize);
    let all: Vec<u8> = bytes.iter().copied().cycle().take(w.nbytes()).collect();
    w.set_bytes(&all);
}

#[test]
fn constants_of_an_index_join() {
    let i = Ix::Item(0);
    let five = i.add(&Ix::C(2)).add(&Ix::C(3));
    assert_eq!(five, i.add(&Ix::C(5)));
    assert_eq!(Ix::C(2).add(&i).add(&Ix::C(3)), five);
    let both = i.add(&Ix::C(2)).add(&Ix::Col.add(&Ix::C(3)));
    assert_eq!(both, i.add(&Ix::Col).add(&Ix::C(5)));
}

fn raw(g: &Graph<'_>) -> Vec<T> {
    // SAFETY: a live graph.
    unsafe { nodes(g.raw()) }
}

/// Allocates `g` on the CPU and plans it for a Turing GPU.
fn planned(ctx: &Context, g: &Graph<'_>) -> Result<find::Plan, String> {
    let cpu = Backend::cpu().unwrap();
    ctx.alloc_graph(g, ComputeAllocator::new(cpu.buffer_type()))
        .unwrap();
    find::plan(&raw(g), 75)
}

fn made(p: &find::Plan) -> Vec<String> {
    p.report
        .made
        .iter()
        .map(|(k, n)| format!("{n} {k}"))
        .collect()
}

const K: i64 = 1024;
const F: i64 = 1536;

/// Weights and caches of the test layer.
struct Layer<'a> {
    w: Vec<Tensor<'a>>,
    norms: Vec<Tensor<'a>>,
    conv: Tensor<'a>,
    state: Tensor<'a>,
    /// One scale for every weight, as an NVFP4 checkpoint has one for each.
    scale: Option<Tensor<'a>>,
}

/// Quantized: q, k (two matvecs of one input), project (3 parts), out, gate, up, down.
fn layer<'a>(ctx: &'a Context, ty: ffi::ggml_type, n: i64) -> Layer<'a> {
    wide(ctx, ty, n, K)
}

/// [`layer`] with rows of `k` values.
fn wide<'a>(ctx: &'a Context, ty: ffi::ggml_type, n: i64, width: i64) -> Layer<'a> {
    let shapes = [
        [width, width],
        [width, width / 4],
        [width, 3 * width],
        [width, width],
        [width, F],
        [width, F],
        [F, width],
    ];
    Layer {
        w: shapes.iter().map(|s| weight(ctx, ty, s[0], s[1])).collect(),
        norms: (0..5)
            .map(|_| ctx.new_tensor(types::F32, &[width]))
            .collect(),
        conv: ctx.new_tensor(types::F32, &[4, width]),
        state: ctx.new_tensor(types::F32, &[3, width, n]),
        scale: matches!(ty, types::NVFP4 | types::I8).then(|| ctx.new_tensor(types::F32, &[1])),
    }
}

/// A made-up decode step with everything the pass knows: norms around residual adds, grouped
/// matvecs, a gated short convolution with a state, a sigmoid gate and a SwiGLU.
fn step<'a>(ctx: &'a Context, l: &Layer<'a>, x: Tensor<'a>, n: i64) -> (Graph<'a>, Tensor<'a>) {
    let width = x.ne()[0];
    let mut g = ctx.new_graph(512);
    let mm = |i: usize, x| {
        if l.w[i].ty() == types::I8 {
            return fp8::mul_mat(ctx, l.w[i], x, l.scale);
        }
        let y = ctx.mul_mat(l.w[i], x);
        l.scale.map_or(y, |s| ctx.mul(y, s))
    };
    let norm = |x, i: usize| ctx.mul(ctx.rms_norm(x, 1e-5), l.norms[i]);
    let h = norm(x, 0);
    let (q, k) = (mm(0, h), mm(1, h));
    let gate = ctx.sigmoid(ctx.reshape_3d(k, 1, width / 4, n));
    let gated = ctx.mul(ctx.reshape_3d(q, 4, width / 4, n), gate);
    let y = mm(3, ctx.reshape_2d(gated, width, n));
    let x = ctx.add(norm(y, 1), x);
    let p = ctx.reshape_3d(mm(2, norm(x, 2)), 3 * width, 1, n);
    let part = |i: i64| {
        let nb = p.nb();
        ctx.view_3d(p, [width, 1, n], [nb[1], nb[2]], (i * width * 4) as usize)
    };
    let bx = ctx.transpose(ctx.mul(part(0), part(1)));
    let bx = ctx.concat(l.state, bx, 0);
    let nb = bx.nb();
    let tail = ctx.view_3d(bx, [3, width, n], [nb[1], nb[2]], 4);
    g.expand(ctx.cpy(tail, l.state));
    let y = ctx.mul(part(2), ctx.ssm_conv(bx, l.conv));
    let x = ctx.add(ctx.reshape_2d(y, width, n), x);
    let h = norm(x, 3);
    let glu = ctx.swiglu_split(mm(4, h), mm(5, h));
    let out = ctx.add(norm(mm(6, glu), 4), x).as_output();
    g.expand(out);
    (g, out)
}

#[test]
fn a_layer_is_found_whole() {
    let (ctx, mem) = (Context::new(512, 512), Context::new(32, 0));
    let l = layer(&mem, types::Q8_0, 2);
    let x = mem.new_tensor(types::F32, &[K, 2]);
    mem.alloc_tensors(Backend::cpu().unwrap().buffer_type())
        .unwrap();
    let (g, _) = step(&ctx, &l, x, 2);
    let p = planned(&ctx, &g).unwrap();
    let m = made(&p);
    for what in ["1 gate, up and SwiGLU", "1 2 matvecs", "3 matvec"] {
        assert!(m.iter().any(|x| x == what), "{what} not in {m:?}");
    }
    assert!(
        m.iter().any(|x| x.contains("concat+cpy+ssm_conv")),
        "{m:?} {:?}",
        p.report.left
    );
}

#[test]
fn an_fp8_weight_with_a_nan_keeps_its_kernel() {
    assert!(!super::fp8::any_nan(&[0, 0x7e, 0xfe, 0x80]));
    assert!(super::fp8::any_nan(&[0, 0xff]) && super::fp8::any_nan(&[0x7f]));
    for nan in [None, Some(0x7f), Some(0xff)] {
        let (ctx, mem) = (Context::new(64, 64), Context::new(8, 0));
        let w = weight(&mem, types::I8, K, 64);
        let x = mem.new_tensor(types::F32, &[K, 2]);
        mem.alloc_tensors(Backend::cpu().unwrap().buffer_type())
            .unwrap();
        fill(w, 3);
        if let Some(code) = nan {
            let mut b = w.bytes();
            *b.last_mut().unwrap() = code;
            w.set_bytes(&b);
        }
        let mut g = ctx.new_graph(64);
        g.expand(fp8::mul_mat(&ctx, w, x, None).as_output());
        // Something to fuse either way.
        g.expand(ctx.add(ctx.mul(x, x), x).as_output());
        let p = planned(&ctx, &g).unwrap();
        assert_eq!(made(&p).contains(&"1 matvec".to_string()), nan.is_none());
        let left = p.report.left.keys().any(|k| k.contains("NaN"));
        assert_eq!(left, nan.is_some(), "{:?}", p.report.left);
    }
}

#[test]
fn an_inner_value_the_host_reads_is_kept() {
    let (ctx, mem) = (Context::new(64, 64), Context::new(8, 0));
    let w = weight(&mem, types::Q8_0, K, K);
    let a = mem.new_tensor(types::F32, &[K]);
    let x = mem.new_tensor(types::F32, &[K, 1]);
    mem.alloc_tensors(Backend::cpu().unwrap().buffer_type())
        .unwrap();
    let sum = ctx.add(ctx.mul(x, a), a).as_output();
    let y = ctx.mul_mat(w, ctx.mul(sum, a)).as_output();
    let mut g = ctx.new_graph(64);
    g.expand(y);
    let p = planned(&ctx, &g).unwrap();
    // The sum is one of the kernel's outputs now: a view of it, flagged, its memory kept.
    // SAFETY: live tensors.
    unsafe {
        let v = (*sum.raw()).view_src;
        assert!(!v.is_null());
        assert_ne!(
            (*v).flags & ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_OUTPUT as i32,
            0
        );
    }
    assert!(!p.order.is_empty());
}

/// `mul+add` over a cache, with `between` built in the middle.
/// What is made and what is left, with why.
fn with_cache(
    between: impl for<'a> Fn(&'a Context, Tensor<'a>, Tensor<'a>, &mut Graph<'a>),
) -> (Vec<String>, Vec<String>) {
    let (ctx, mem) = (Context::new(64, 64), Context::new(8, 0));
    let cache = mem.new_tensor(types::F32, &[K, 1]);
    let a = mem.new_tensor(types::F32, &[K, 1]);
    mem.alloc_tensors(Backend::cpu().unwrap().buffer_type())
        .unwrap();
    let mut g = ctx.new_graph(64);
    let y = ctx.mul(cache, a);
    g.expand(y);
    between(&ctx, cache, a, &mut g);
    g.expand(ctx.add(y, a).as_output());
    // A second pair of ops nothing disturbs, so that a plan comes back either way.
    g.expand(ctx.add(ctx.mul(a, a), a).as_output());
    let p = planned(&ctx, &g).unwrap();
    (made(&p), p.report.left.keys().cloned().collect())
}

#[test]
fn a_cache_written_before_the_kernel_is_left_alone() {
    assert_eq!(with_cache(|_, _, _, _| {}).0, ["2 mul+add"]);
    // `y` reads the cache before this copy, a kernel at the add would read it after.
    let (made, left) = with_cache(|ctx, cache, a, g| g.expand(ctx.cpy(ctx.soft_max(a), cache)));
    assert_eq!(made, ["1 mul+add"]);
    assert!(
        left.iter().any(|l| l.contains("written before the kernel")),
        "{left:?}"
    );
}

#[test]
fn threads_that_share_a_cache_are_refused() {
    let (ctx, mem) = (Context::new(64, 64), Context::new(8, 0));
    let cache = mem.new_tensor(types::F32, &[K + 1]);
    mem.alloc_tensors(Backend::cpu().unwrap().buffer_type())
        .unwrap();
    // Shifts the cache by one: each thread would read what its neighbour writes.
    let from = ctx.view_2d(cache, [K, 1], 4 * K as usize, 4);
    let to = ctx.view_2d(cache, [K, 1], 4 * K as usize, 0);
    let y = ctx.mul(from, from);
    let c = ctx.cpy(y, to);
    let out = [Output {
        t: c.raw(),
        form: Form::Into(0),
        offset: 0,
    }];
    let inside = |t: T| t == y.raw() || t == c.raw();
    let r = region(&out, &[to.raw()], &inside, K, 1, &|_| 0.0, &|_| false);
    // Two tensors, one memory: `find` refuses it by who writes what; the program alone sees two
    // arguments, so the check of one argument is asked with the same view.
    let y2 = ctx.mul(to, ctx.view_2d(to, [K, 1], 4 * K as usize, 0));
    let _ = (r, y2);
    let p = {
        let mut g = ctx.new_graph(8);
        g.expand(c);
        planned(&ctx, &g).map(|p| made(&p))
    };
    assert!(p.is_err(), "{p:?}");
}

#[test]
fn an_undone_rewrite_is_the_old_graph() {
    let (ctx, mem) = (Context::new(512, 512), Context::new(32, 0));
    let l = layer(&mem, types::Q4_K, 1);
    let x = mem.new_tensor(types::F32, &[K, 1]);
    let cpu = Backend::cpu().unwrap();
    mem.alloc_tensors(cpu.buffer_type()).unwrap();
    let (g, _) = step(&ctx, &l, x, 1);
    ctx.alloc_graph(&g, ComputeAllocator::new(cpu.buffer_type()))
        .unwrap();
    let old = raw(&g);
    let words = |ts: &[T]| -> Vec<Vec<u8>> {
        let n = std::mem::size_of::<ffi::ggml_tensor>();
        // SAFETY: live tensors, read as bytes.
        ts.iter()
            .map(|&t| unsafe { std::slice::from_raw_parts(t.cast::<u8>(), n) }.to_vec())
            .collect()
    };
    let before = words(&old);
    let saved = old
        .iter()
        .map(|&t| (t, unsafe { std::ptr::read(t) }))
        .collect();
    let plan = find::plan(&old, 75).unwrap();
    // SAFETY: a live graph that has not run.
    unsafe {
        twin::refill(g.raw(), &plan.order);
        assert!(raw(&g).len() < old.len());
        let undo = Undo {
            touched: vec![],
            what: String::new(),
            as_built: std::cell::RefCell::new(None),
            order: old.clone(),
            saved,
            side: plan.side,
            contracted: Default::default(),
            left: Default::default(),
            line: String::new(),
            loaded: String::new(),
        };
        undo.undo(g.raw());
    }
    assert_eq!(raw(&g), old);
    assert!(words(&old) == before);
}

#[test]
fn a_kernel_says_how_far_it_reaches() {
    let k = matvec::kernel(types::Q4_K, 2048, &[512, 16], 3, false, false);
    assert_eq!(
        k.reach,
        [528 * 3 * 4, 64 * 36 * 3, 512 * 8 * 144, 16 * 8 * 144]
    );
    assert_eq!((k.grid, k.block), ([264, 1, 1], [32, 4, 1]));
    let ctx = Context::new(2, 0);
    let t = ctx.new_tensor(types::F32, &[8]);
    // SAFETY: a live tensor.
    let t = |t: Tensor<'_>| unsafe { launch::check(&*t.raw(), 32) };
    assert!(t(ctx.new_tensor(types::F32, &[4])).is_err());
    let _ = t;
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::*;
    use crate::ggml::stage_graph;

    fn gpu() -> Option<Backend> {
        stage_graph::set_safe_ops(crate::model::core::stage_ops::capture_safe);
        stage_graph::set_enabled(true);
        ggml::backend_by_name("CUDA0").ok()
    }

    /// Turning or Volta: where the matvecs run.
    fn cc7() -> bool {
        crate::hw::per_device::compute_capability(0).is_some_and(|c| (70..80).contains(&c))
    }

    /// One launch of `kernel` over `args`, the output's bytes.
    fn run(gpu: &mut Backend, kernel: launch::Kernel, args: &[Tensor<'_>]) -> Vec<u8> {
        let ctx = Context::new(8, 8);
        let values = kernel.reach[0] as i64 / 4;
        let id = launch::keep(kernel);
        let args: Vec<_> = args.iter().map(|a| ctx.wrap(a.raw())).collect();
        let t = ctx
            .external_with(&launch::FUSED, types::F32, [values, 1, 1, 1], &args, &[id])
            .as_output();
        let mut g = ctx.new_graph(8);
        g.expand(t);
        ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
            .unwrap();
        gpu.compute(&g).unwrap();
        t.bytes()
    }

    #[test]
    fn matvecs_have_ggmls_bits() {
        let Some(mut gpu) = gpu().filter(|_| cc7()) else {
            return;
        };
        let gpu = &mut gpu;
        for ty in [
            types::Q8_0,
            types::Q5_0,
            types::Q4_K,
            types::Q5_K,
            types::Q6_K,
            types::NVFP4,
        ] {
            let scaled = ty == types::NVFP4;
            for (k, rows) in [
                (2048, vec![512, 128, 16]),
                (768, vec![256]),
                (7680, vec![256, 64]),
            ] {
                for n in 1..=8 {
                    if !matvec::covers(
                        ty,
                        k,
                        n,
                        crate::hw::per_device::compute_capability(0).unwrap(),
                    ) {
                        continue;
                    }
                    let mem = Context::new(16, 0);
                    let ws: Vec<_> = rows.iter().map(|&r| weight(&mem, ty, k, r)).collect();
                    let by: Vec<_> = ws
                        .iter()
                        .filter(|_| scaled)
                        .map(|_| mem.new_tensor(types::F32, &[1]))
                        .collect();
                    let x = mem.new_tensor(types::F32, &[k, n]);
                    let q = mem.new_tensor(types::F32, &[k / 32 * n * 9]);
                    mem.alloc_tensors(gpu.buffer_type()).unwrap();
                    for (i, b) in by.iter().enumerate() {
                        b.set_f32(&[0.0137 * (i + 1) as f32]);
                    }
                    for (i, w) in ws.iter().enumerate() {
                        fill(*w, 11 + i as u64);
                    }
                    let mut v = values(5, (k * n) as usize);
                    v[..32].fill(0.0);
                    v[40] = 300.0;
                    x.set_f32(&v);
                    let out = Output {
                        t: x.raw(),
                        form: Form::Q8,
                        offset: 0,
                    };
                    let (p, _) =
                        region(&[out], &[], &|_| false, k, n, &|_| 0.0, &|_| false).unwrap();
                    q.set_bytes(&run(gpu, ptx::kernel(&p), &[x]));

                    let plain = |gpu: &mut Backend| {
                        let ctx = Context::new(16, 16);
                        let mut g = ctx.new_graph(16);
                        let ys: Vec<_> = ws
                            .iter()
                            .enumerate()
                            .map(|(i, &w)| {
                                let y = ctx.mul_mat(ctx.wrap(w.raw()), ctx.wrap(x.raw()));
                                by.get(i).map_or(y, |b| ctx.mul(y, ctx.wrap(b.raw())))
                            })
                            .collect();
                        ys.iter().for_each(|y| g.expand(y.as_output()));
                        ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
                            .unwrap();
                        gpu.compute(&g).unwrap();
                        ys.iter().flat_map(|y| y.bytes()).collect::<Vec<u8>>()
                    };
                    let mut args = vec![q];
                    args.extend(ws.iter().chain(&by));
                    let ours = run(gpu, matvec::kernel(ty, k, &rows, n, false, scaled), &args);
                    assert!(ours == plain(gpu), "{} {k} x{n}", ggml::type_name(ty));
                }
                // A pair with its SwiGLU.
                for n in 1..=8 {
                    let mem = Context::new(16, 0);
                    let ws = [0, 1].map(|_| weight(&mem, ty, k, 256));
                    let by: Vec<_> = ws
                        .iter()
                        .filter(|_| scaled)
                        .map(|_| mem.new_tensor(types::F32, &[1]))
                        .collect();
                    let x = mem.new_tensor(types::F32, &[k, n]);
                    let q = mem.new_tensor(types::F32, &[k / 32 * n * 9]);
                    mem.alloc_tensors(gpu.buffer_type()).unwrap();
                    by.iter().for_each(|b| b.set_f32(&[0.0171]));
                    fill(ws[0], 21);
                    fill(ws[1], 22);
                    x.set_f32(&values(6, (k * n) as usize));
                    let out = Output {
                        t: x.raw(),
                        form: Form::Q8,
                        offset: 0,
                    };
                    let (p, _) =
                        region(&[out], &[], &|_| false, k, n, &|_| 0.0, &|_| false).unwrap();
                    q.set_bytes(&run(gpu, ptx::kernel(&p), &[x]));
                    if !matvec::covers(
                        ty,
                        k,
                        n,
                        crate::hw::per_device::compute_capability(0).unwrap(),
                    ) {
                        continue;
                    }
                    let mut args = vec![q];
                    args.extend(ws.iter().chain(&by));
                    let ours = run(
                        gpu,
                        matvec::kernel(ty, k, &[256, 256], n, true, scaled),
                        &args,
                    );
                    let ctx = Context::new(16, 16);
                    let mut g = ctx.new_graph(16);
                    let [a, b] = [0, 1].map(|i| {
                        let y = ctx.mul_mat(ctx.wrap(ws[i].raw()), ctx.wrap(x.raw()));
                        by.get(i).map_or(y, |b| ctx.mul(y, ctx.wrap(b.raw())))
                    });
                    let y = ctx.swiglu_split(a, b).as_output();
                    g.expand(y);
                    ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
                        .unwrap();
                    gpu.compute(&g).unwrap();
                    assert!(ours == y.bytes(), "{} {k} x{n} SwiGLU", ggml::type_name(ty));
                }
            }
        }
    }

    #[test]
    fn bf16_matvecs_have_ggmls_bits() {
        let Some(mut gpu) = gpu().filter(|_| cc7()) else {
            return;
        };
        let gpu = &mut gpu;
        for (k, rows) in [
            (2048, vec![512, 128, 16]),
            (96, vec![64, 64]),
            (7680, vec![256, 64]),
        ] {
            for n in 1..=8 {
                for glu in [false, true] {
                    let rows = if glu { vec![rows[0]; 2] } else { rows.clone() };
                    let mem = Context::new(8, 0);
                    let ws: Vec<_> = rows
                        .iter()
                        .map(|&r| weight(&mem, types::BF16, k, r))
                        .collect();
                    let x = mem.new_tensor(types::F32, &[k, n]);
                    mem.alloc_tensors(gpu.buffer_type()).unwrap();
                    ws.iter()
                        .enumerate()
                        .for_each(|(i, w)| fill(*w, 41 + i as u64));
                    x.set_f32(&values(8, (k * n) as usize));
                    let mut args = vec![x];
                    args.extend(&ws);
                    let ours = run(gpu, float::kernel(k, 4 * k, &rows, n, glu), &args);
                    let ctx = Context::new(16, 16);
                    let mut g = ctx.new_graph(16);
                    let ys: Vec<_> = ws
                        .iter()
                        .map(|w| ctx.mul_mat(ctx.wrap(w.raw()), ctx.wrap(x.raw())))
                        .collect();
                    let ys = if glu {
                        vec![ctx.swiglu_split(ys[0], ys[1])]
                    } else {
                        ys
                    };
                    ys.iter().for_each(|y| g.expand(y.as_output()));
                    ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
                        .unwrap();
                    gpu.compute(&g).unwrap();
                    let plain: Vec<u8> = ys.iter().flat_map(|y| y.bytes()).collect();
                    assert!(ours == plain, "{k} x{n} glu {glu}");
                }
            }
        }
    }

    #[test]
    fn fp8_matvecs_have_legions_bits() {
        use super::super::launch::Scale;
        let Some(mut gpu) = gpu().filter(|_| cc7()) else {
            return;
        };
        let gpu = &mut gpu;
        for (k, rows) in [
            (2048, vec![512, 128, 16]),
            (96, vec![64, 4]),
            (1152, vec![260]),
            (7680, vec![256, 64]),
        ] {
            for n in 1..=8 {
                for (glu, scale) in [false, true]
                    .iter()
                    .flat_map(|&g| [Scale::None, Scale::One, Scale::Rows].map(|s| (g, s)))
                {
                    let rows = if glu { vec![rows[0]; 2] } else { rows.clone() };
                    let mem = Context::new(16, 0);
                    let ws: Vec<_> = rows
                        .iter()
                        .map(|&r| weight(&mem, types::I8, k, r))
                        .collect();
                    let by: Vec<_> = rows
                        .iter()
                        .filter(|_| scale != Scale::None)
                        .map(|&r| {
                            mem.new_tensor(types::F32, &[if scale == Scale::One { 1 } else { r }])
                        })
                        .collect();
                    let x = mem.new_tensor(types::F32, &[k, n]);
                    mem.alloc_tensors(gpu.buffer_type()).unwrap();
                    for (i, w) in ws.iter().chain(&by).enumerate() {
                        fill(*w, 61 + i as u64);
                    }
                    x.set_f32(&values(8, (k * n) as usize));
                    let mut args = vec![x];
                    args.extend(ws.iter().chain(&by));
                    let ours = run(
                        gpu,
                        super::super::fp8::kernel(k, &rows, n, glu, scale),
                        &args,
                    );
                    let ctx = Context::new(16, 16);
                    let mut g = ctx.new_graph(16);
                    let ys: Vec<_> = ws
                        .iter()
                        .enumerate()
                        .map(|(i, w)| {
                            let by = by.get(i).map(|b| ctx.wrap(b.raw()));
                            fp8::mul_mat(&ctx, ctx.wrap(w.raw()), ctx.wrap(x.raw()), by)
                        })
                        .collect();
                    let ys = match glu {
                        true => vec![ctx.swiglu_split(ys[0], ys[1])],
                        false => ys,
                    };
                    ys.iter().for_each(|y| g.expand(y.as_output()));
                    ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
                        .unwrap();
                    gpu.compute(&g).unwrap();
                    let plain: Vec<u8> = ys.iter().flat_map(|y| y.bytes()).collect();
                    assert!(ours == plain, "{k} x{n} glu {glu} {scale:?}");
                }
            }
        }
    }

    /// Prices the ways a gate and up pair can run, ggml's own among them (which quantizes its
    /// input twice, about 8 us): run it by name on the GPU in question.
    #[test]
    #[ignore = "timing"]
    fn prices_of_a_gate_and_up_pair() {
        let Some(mut gpu) = gpu().filter(|_| cc7()) else {
            return;
        };
        use super::super::launch::Scale;
        let gpu = &mut gpu;
        println!(
            "type k rows columns: us with SwiGLU, as one launch, as two (the last two and ggml's SwiGLU), all by ggml"
        );
        for ty in [
            types::Q8_0,
            types::Q5_0,
            types::Q4_K,
            types::Q5_K,
            types::Q6_K,
            types::BF16,
            types::NVFP4,
            types::I8,
        ] {
            for (k, rows) in [
                (1024, 3584),
                (1536, 6144),
                (2048, 7680),
                (2560, 10240),
                (4096, 11008),
            ] {
                let mem = Context::new(8, 0);
                let ws = [0, 1].map(|_| weight(&mem, ty, k, rows));
                let x = mem.new_tensor(types::F32, &[k, 8]);
                let q = mem.new_tensor(types::F32, &[k / 32 * 8 * 9]);
                mem.alloc_tensors(gpu.buffer_type()).unwrap();
                ws.iter()
                    .enumerate()
                    .for_each(|(i, w)| fill(*w, 51 + i as u64));
                x.set_f32(&values(9, (8 * k) as usize));
                q.memset(0, q.nbytes(), 1);
                let whole = matches!(ty, types::BF16 | types::I8);
                for n in 1..=8 {
                    if !whole && !matvec::covers(ty, k, n, 75) {
                        continue;
                    }
                    let kernel = |rows: &[i64], glu| match whole {
                        _ if ty == types::I8 => {
                            super::super::fp8::kernel(k, rows, n, glu, Scale::None)
                        }
                        true => float::kernel(k, 4 * k, rows, n, glu),
                        false => matvec::kernel(ty, k, rows, n, glu, false),
                    };
                    let input = if whole { x } else { q };
                    let us = [0, 1, 2, 3].map(|form| {
                        let ctx = Context::new(16, 16);
                        let wrap = |t: Tensor<'_>| ctx.wrap(t.raw());
                        let launch = |rows: &[i64], glu, ws: &[Tensor<'_>]| {
                            let k = kernel(rows, glu);
                            let values = k.reach[0] as i64 / 4;
                            let mut args = vec![wrap(input)];
                            args.extend(ws.iter().map(|&w| wrap(w)));
                            let id = launch::keep(k);
                            ctx.external_with(
                                &launch::FUSED,
                                types::F32,
                                [values, 1, 1, 1],
                                &args,
                                &[id],
                            )
                        };
                        let mut g = ctx.new_graph(16);
                        let part = |t, i: i64| {
                            ctx.view_2d(
                                t,
                                [rows, n],
                                4 * rows as usize,
                                (4 * rows * n * i) as usize,
                            )
                        };
                        let out = match form {
                            0 => launch(&[rows, rows], true, &ws),
                            1 => {
                                let y = launch(&[rows, rows], false, &ws);
                                ctx.swiglu_split(part(y, 0), part(y, 1))
                            }
                            2 => {
                                let [a, b] = ws.map(|w| part(launch(&[rows], false, &[w]), 0));
                                ctx.swiglu_split(a, b)
                            }
                            _ => {
                                let x = ctx.view_2d(wrap(x), [k, n], 4 * k as usize, 0);
                                let [a, b] = ws.map(|w| match ty {
                                    types::I8 => fp8::mul_mat(&ctx, wrap(w), x, None),
                                    _ => ctx.mul_mat(wrap(w), x),
                                });
                                ctx.swiglu_split(a, b)
                            }
                        };
                        g.expand(out.as_output());
                        ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
                            .unwrap();
                        for _ in 0..4 {
                            gpu.compute(&g).unwrap();
                        }
                        let mut t: Vec<f64> = (0..7)
                            .map(|_| {
                                let start = std::time::Instant::now();
                                for _ in 0..20 {
                                    gpu.compute_async(&g).unwrap();
                                }
                                gpu.synchronize();
                                start.elapsed().as_secs_f64() * 1e6 / 20.0
                            })
                            .collect();
                        t.sort_by(f64::total_cmp);
                        t[3]
                    });
                    println!(
                        "{} {k} {rows} {n}: {:.1} {:.1} {:.1} {:.1}",
                        ggml::type_name(ty),
                        us[0],
                        us[1],
                        us[2],
                        us[3]
                    );
                }
            }
        }
    }

    unsafe fn yes(_: *mut ffi::ggml_cgraph, _: bool) -> bool {
        true
    }
    unsafe fn now(g: *mut ffi::ggml_cgraph, _: bool) -> Option<Box<dyn Relaid>> {
        // SAFETY: the caller's.
        unsafe { rewrite(g, true) }
    }

    /// A step with an input nobody reads (RWKV has positions and does not use them).
    fn with_unread<'a>(ctx: &'a Context, mem: &'a Context) -> (Graph<'a>, Tensor<'a>) {
        let a = mem.new_tensor(types::F32, &[K, 1]);
        let mut g = ctx.new_graph(64);
        let unread = ctx.new_tensor(types::I32, &[8]).named("unread");
        g.expand(unread);
        let x = ctx.add(ctx.mul(ctx.rms_norm(a, 1e-5), a), a);
        let w = weight(mem, types::Q8_0, K, K);
        g.expand(ctx.mul_mat(w, ctx.mul(ctx.add(x, a), a)).as_output());
        (g, unread)
    }

    #[test]
    fn an_unread_input_has_memory() {
        let Some(gpu) = gpu().filter(|_| cc7()) else {
            return;
        };
        // As it should be, and with a rewrite that loses the input: then it runs as built.
        unsafe fn loses(g: *mut ffi::ggml_cgraph, _: bool) -> Option<Box<dyn Relaid>> {
            // SAFETY: the caller's.
            unsafe {
                let r = rewrite(g, true)?;
                let order = nodes(g);
                ffi::ggml_graph_clear(g);
                for t in order {
                    ffi::ggml_build_forward_expand(g, t);
                }
                Some(r)
            }
        }
        for (f, fused) in [(now as unsafe fn(_, _) -> _, true), (loses, false)] {
            let (ctx, mem) = (Context::new(64, 64), Context::new(8, 0));
            let (g, unread) = with_unread(&ctx, &mem);
            mem.alloc_tensors(gpu.buffer_type()).unwrap();
            let a = ComputeAllocator::new(gpu.buffer_type()).with_relayout(Relayout {
                wants: yes,
                rewrite: f,
            });
            ctx.alloc_graph(&g, a).unwrap();
            unread.set_i32(&[7; 8]);
            let ours = raw(&g)
                .iter()
                .any(|&t| unsafe { crate::ggml::op_of(t) }.is_some());
            assert_eq!(ours, fused, "{:?}", said());
        }
    }

    /// A graph registered for the check and dropped without a run, then another at its address:
    /// the check must not follow the first one's tensors.
    #[test]
    fn the_check_forgets_a_graph_that_never_ran() {
        let Some(mut gpu) = gpu().filter(|_| cc7()) else {
            return;
        };
        set_check(2);
        for _ in 0..3 {
            let (ctx, mem) = (Context::new(64, 64), Context::new(8, 0));
            let (g, _) = with_unread(&ctx, &mem);
            mem.alloc_tensors(gpu.buffer_type()).unwrap();
            let a = ComputeAllocator::new(gpu.buffer_type()).with_relayout(Relayout {
                wants: yes,
                rewrite: now,
            });
            ctx.alloc_graph(&g, a).unwrap();
        }
        set_check(0);
        let (ctx, mem) = (Context::new(64, 64), Context::new(8, 0));
        let a = mem.new_tensor(types::F32, &[K, 1]);
        mem.alloc_tensors(gpu.buffer_type()).unwrap();
        a.set_f32(&values(3, K as usize));
        let mut g = ctx.new_graph(64);
        let y = ctx.add(a, a).as_output();
        g.expand(y);
        ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
            .unwrap();
        gpu.compute(&g).unwrap();
        assert_eq!(y.to_f32()[7], 2.0 * a.to_f32()[7]);
    }

    /// A recurrent state advanced in place by an op whose result is placed over it, without a
    /// view: each of the check's repeats must start from the same state.
    #[test]
    fn the_check_puts_a_state_back() {
        let Some(mut gpu) = gpu().filter(|_| cc7()) else {
            return;
        };
        let (ctx, mem) = (Context::new(64, 64), Context::new(8, 0));
        let state = mem.new_tensor(types::F32, &[K, 1]);
        let (mut g, unread) = with_unread(&ctx, &mem);
        mem.alloc_tensors(gpu.buffer_type()).unwrap();
        mem.clear_buffers(0);
        state.set_f32(&vec![1.0; K as usize]);
        let next = ctx.scale(state, 2.0);
        // SAFETY: each value is read before it is written.
        unsafe { next.place_in(state, 0) };
        g.expand(next);
        let a = ComputeAllocator::new(gpu.buffer_type()).with_relayout(Relayout {
            wants: yes,
            rewrite: now,
        });
        set_check(2);
        ctx.alloc_graph(&g, a).unwrap();
        set_check(0);
        unread.set_i32(&[7; 8]);
        let before = twin::outcome();
        for _ in 0..5 {
            gpu.compute(&g).unwrap();
        }
        let o = twin::outcome();
        assert_eq!(o.different, before.different);
        assert_eq!(o.checked - before.checked, 2, "{:?}", o.unchecked);
        assert_eq!(state.to_f32()[7], 32.0);
    }

    #[test]
    fn the_check_sees_a_wrong_bit() {
        let Some(mut gpu) = gpu().filter(|_| cc7()) else {
            return;
        };
        let checked = |gpu: &mut Backend, k: i64| {
            let before = twin::outcome();
            set_check(3);
            let out = runs(gpu, types::Q4_K, 2, k, true, 5);
            set_check(0);
            let o = twin::outcome();
            let n = (
                o.checked - before.checked,
                o.different.len() - before.different.len(),
            );
            assert_eq!(o.unchecked, before.unchecked);
            (out, n)
        };
        let plain = runs(&mut gpu, types::Q4_K, 2, 768, false, 5);
        // Three runs compared, two more alone: the results as without the check.
        let (out, n) = checked(&mut gpu, 768);
        assert_eq!(n, (3, 0), "{:?}", twin::outcome());
        assert!(out == plain);
        // As built after the check, then rewritten again: five runs of each graph, the same bits.
        for on in [true, false] {
            twin::run_as_built(on);
            let (out, n) = checked(&mut gpu, 768);
            assert_eq!(n, (3, 0));
            assert!(out == plain, "as built {on}");
        }
        // The first run differs: from there on the graph runs as built, so all results are right.
        // (Of another width: the captures of the runs above would be replayed.)
        let plain = runs(&mut gpu, types::Q4_K, 2, 1280, false, 5);
        launch::WRONG.store(true, Ordering::Relaxed);
        let (out, n) = checked(&mut gpu, 1280);
        launch::WRONG.store(false, Ordering::Relaxed);
        assert_eq!(n, (0, 1));
        assert!(out == plain);
    }

    /// A gate and up pair ending in ggml's GELU (Gemma): fused, with the plain graph's bits.
    #[test]
    fn a_gelu_pair_has_the_plain_graphs_bits() {
        let turing = crate::hw::per_device::compute_capability(0).is_some_and(|c| c >= 75);
        let Some(mut gpu) = gpu().filter(|_| cc7() && turing) else {
            return;
        };
        for ty in [
            types::Q4_K,
            types::Q8_0,
            types::BF16,
            types::I8,
            types::Q5_0,
        ] {
            for n in [1, 2, 5, 8] {
                let mut seen = vec![];
                for fuse in [false, true] {
                    let (ctx, mem) = (Context::new(64, 64), Context::new(8, 0));
                    let ws = [0, 1].map(|_| weight(&mem, ty, 2560, 1024));
                    let down = weight(&mem, ty, 1024, 512);
                    let x = mem.new_tensor(types::F32, &[2560, n]);
                    mem.alloc_tensors(gpu.buffer_type()).unwrap();
                    fill(ws[0], 5);
                    fill(ws[1], 7);
                    fill(down, 6);
                    // (Small, so that the gate is not all in the flat parts of the curve.)
                    let v = values(9, (2560 * n) as usize);
                    x.set_f32(&v.iter().map(|v| v * 0.05).collect::<Vec<_>>());
                    let mm = |w: Tensor<'_>, x| match ty {
                        types::I8 => fp8::mul_mat(&ctx, ctx.wrap(w.raw()), x, None),
                        _ => ctx.mul_mat(ctx.wrap(w.raw()), x),
                    };
                    let mut g = ctx.new_graph(64);
                    let [a, b] = ws.map(|w| mm(w, ctx.wrap(x.raw())));
                    let glu = ctx.geglu_split(a, b);
                    let y = mm(down, glu).as_output();
                    g.expand(y);
                    let mut a = ComputeAllocator::new(gpu.buffer_type());
                    if fuse {
                        a = a.with_relayout(Relayout {
                            wants: yes,
                            rewrite: now,
                        });
                    }
                    ctx.alloc_graph(&g, a).unwrap();
                    gpu.compute(&g).unwrap();
                    seen.push(y.bytes());
                }
                assert!(seen[0] == seen[1], "{} x{n}", ggml::type_name(ty));
                assert!(seen[0].iter().any(|&b| b != 0));
            }
        }
        assert!(said().iter().any(|l| l.contains("gate, up and GELU")));
    }

    /// Gate and up rows in one matrix (Phi-4): fused, with the plain graph's bits.
    #[test]
    fn a_halved_swiglu_has_the_plain_graphs_bits() {
        let Some(mut gpu) = gpu().filter(|_| cc7()) else {
            return;
        };
        for ty in [types::Q5_K, types::Q8_0, types::NVFP4, types::I8] {
            for n in [1, 2, 5, 8] {
                let mut seen = vec![];
                for fuse in [false, true] {
                    let (ctx, mem) = (Context::new(64, 64), Context::new(8, 0));
                    let w = weight(&mem, ty, 3072, 2 * 1024);
                    let down = weight(&mem, ty, 1024, 512);
                    let by = mem.new_tensor(types::F32, &[1]);
                    let x = mem.new_tensor(types::F32, &[3072, n]);
                    mem.alloc_tensors(gpu.buffer_type()).unwrap();
                    fill(w, 5);
                    fill(down, 6);
                    by.set_f32(&[0.0123]);
                    x.set_f32(&values(9, (3072 * n) as usize));
                    let mm = |w: Tensor<'_>, x| match ty {
                        types::I8 => {
                            fp8::mul_mat(&ctx, ctx.wrap(w.raw()), x, Some(ctx.wrap(by.raw())))
                        }
                        types::NVFP4 => {
                            ctx.mul(ctx.mul_mat(ctx.wrap(w.raw()), x), ctx.wrap(by.raw()))
                        }
                        _ => ctx.mul_mat(ctx.wrap(w.raw()), x),
                    };
                    let mut g = ctx.new_graph(64);
                    let both = mm(w, ctx.wrap(x.raw()));
                    // SAFETY: a live tensor of this context.
                    let glu = ctx.wrap(unsafe { ffi::ggml_swiglu(ctx.raw(), both.raw()) });
                    let y = mm(down, glu).as_output();
                    g.expand(y);
                    let mut a = ComputeAllocator::new(gpu.buffer_type());
                    if fuse {
                        a = a.with_relayout(Relayout {
                            wants: yes,
                            rewrite: now,
                        });
                    }
                    ctx.alloc_graph(&g, a).unwrap();
                    gpu.compute(&g).unwrap();
                    let glu = raw(&g)
                        .iter()
                        // SAFETY: live nodes.
                        .any(|&t| unsafe { (*t).op } == ffi::ggml_op_GGML_OP_GLU);
                    assert_eq!(glu, !fuse, "{:?}", said());
                    seen.push(y.bytes());
                }
                assert!(seen[0] == seen[1], "{} x{n}", ggml::type_name(ty));
            }
        }
    }

    /// Out and state of `runs` runs of the test layer, one entry a run.
    fn runs(
        gpu: &mut Backend,
        ty: ffi::ggml_type,
        n: i64,
        k: i64,
        fuse: bool,
        runs: u64,
    ) -> Vec<Vec<u8>> {
        let (ctx, mem) = (Context::new(512, 512), Context::new(32, 0));
        let l = wide(&mem, ty, n, k);
        let x = mem.new_tensor(types::F32, &[k, n]);
        mem.alloc_tensors(gpu.buffer_type()).unwrap();
        let all = l.w.iter().chain(&l.norms).chain([&l.conv, &l.state]);
        all.enumerate().for_each(|(i, t)| fill(*t, 31 + i as u64));
        l.scale.iter().for_each(|s| s.set_f32(&[0.0119]));
        let (g, out) = step(&ctx, &l, x, n);
        let mut a = ComputeAllocator::new(gpu.buffer_type());
        if fuse {
            a = a.with_relayout(Relayout {
                wants: yes,
                rewrite: now,
            });
        }
        ctx.alloc_graph(&g, a).unwrap();
        (0..runs)
            .map(|i| {
                x.set_f32(&values(77 + i, (k * n) as usize));
                fill(l.state, 99 + i);
                gpu.compute(&g).unwrap();
                let mut b = out.bytes();
                b.extend(l.state.bytes());
                b
            })
            .collect()
    }

    /// Which group's bits differ, over many inputs: every group skipped in turn.
    #[test]
    #[ignore = "needs a GPU; note: a search, it prints which group's bits differ"]
    fn which_group_differs() {
        let Some(mut gpu) = gpu() else { return };
        for (ty, k, n) in [
            (types::BF16, 640, 1),
            (types::BF16, 1024, 1),
            (types::Q4_K, 1024, 1),
            (types::Q4_K, 2048, 1),
            (types::Q4_K, 3072, 1),
            (types::Q4_K, 3072, 5),
        ] {
            let plain = runs(&mut gpu, ty, n, k, false, 60);
            let plain2 = runs(&mut gpu, ty, n, k, false, 60);
            println!(
                "{} {k} x{n}: plain twice {}",
                ggml::type_name(ty),
                plain == plain2
            );
            for skip in [
                "",
                "matvec",
                "quantize",
                "rms_norm+mul",
                "rms_norm+mul+add+rms_norm+mul",
                "sigmoid+mul",
                "mul+concat+cpy+ssm_conv+mul+add+rms_norm+mul",
                "mul+concat+cpy+ssm_conv+mul",
            ] {
                set_skip(vec![skip.to_string()]);
                let ours = runs(&mut gpu, ty, n, k, true, 60);
                let off: Vec<String> = plain
                    .iter()
                    .zip(&ours)
                    .enumerate()
                    .filter(|(_, (a, b))| a != b)
                    .map(|(i, (a, b))| {
                        let f = |v: &[u8]| {
                            v.chunks_exact(4)
                                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                                .collect::<Vec<_>>()
                        };
                        let (a, b) = (f(a), f(b));
                        let d = a
                            .iter()
                            .zip(&b)
                            .filter(|(x, y)| x.to_bits() != y.to_bits())
                            .count();
                        let most = a
                            .iter()
                            .zip(&b)
                            .map(|(x, y)| (x - y).abs())
                            .fold(0.0, f32::max);
                        format!("{i}:{d}/{} by {most:e}", a.len())
                    })
                    .collect();
                println!(
                    "  without [{skip}]: {} of 60 runs differ {:?}",
                    off.len(),
                    &off[..off.len().min(4)]
                );
            }
            set_skip(vec![]);
        }
    }

    #[test]
    fn a_layer_has_the_plain_graphs_bits() {
        let Some(mut gpu) = gpu() else { return };
        for ty in [
            types::Q8_0,
            types::Q5_0,
            types::Q4_K,
            types::Q5_K,
            types::Q6_K,
            types::BF16,
            types::NVFP4,
            types::I8,
        ] {
            // Rows of whole blocks, and ones that end inside a CTA's last turn.
            let widths = match ty {
                types::Q8_0 | types::Q5_0 | types::BF16 | types::NVFP4 | types::I8 => {
                    [1024, 1152, 640, 3072]
                }
                _ => [1024, 768, 1280, 3072],
            };
            for (n, k) in [1, 2, 3, 5, 8].iter().flat_map(|&n| widths.map(|k| (n, k))) {
                let mut seen = vec![];
                for fuse in [false, true] {
                    let (ctx, mem) = (Context::new(512, 512), Context::new(32, 0));
                    let l = wide(&mem, ty, n, k);
                    let x = mem.new_tensor(types::F32, &[k, n]);
                    mem.alloc_tensors(gpu.buffer_type()).unwrap();
                    let all = l.w.iter().chain(&l.norms).chain([&l.conv, &l.state]);
                    all.enumerate().for_each(|(i, t)| fill(*t, 31 + i as u64));
                    l.scale.iter().for_each(|s| s.set_f32(&[0.0119]));
                    let (g, out) = step(&ctx, &l, x, n);
                    let mut a = ComputeAllocator::new(gpu.buffer_type());
                    if fuse {
                        a = a.with_relayout(Relayout {
                            wants: yes,
                            rewrite: now,
                        });
                    }
                    let before = raw(&g).len();
                    ctx.alloc_graph(&g, a).unwrap();
                    let ops: Vec<_> = raw(&g)
                        .iter()
                        // SAFETY: live nodes; op names are static.
                        .map(|&t| unsafe { std::ffi::CStr::from_ptr(ffi::ggml_op_desc(t)) })
                        .collect();
                    assert_eq!(fuse, raw(&g).len() < before, "{:?} {ops:?}", said());
                    let mut bytes = vec![];
                    // The third run and on replay the capture; the state goes on. Many inputs: a
                    // rounding that differs may show in one of ten.
                    for i in 0..24 {
                        x.set_f32(&values(77 + i, (k * n) as usize));
                        gpu.compute(&g).unwrap();
                        bytes.extend(out.bytes());
                        bytes.extend(l.state.bytes());
                    }
                    seen.push(bytes);
                }
                let at = seen[0].iter().zip(&seen[1]).position(|(a, b)| a != b);
                let per_run = 4 * (k * n + 3 * k * n) as usize;
                assert!(
                    seen[0] == seen[1],
                    "{} {k} x{n}: byte {at:?}, {per_run} a run; {:?}",
                    ggml::type_name(ty),
                    said()
                );
            }
        }
        assert!(checked() > 0);
    }
}
