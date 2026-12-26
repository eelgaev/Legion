//! What in a graph can run together, and whether it may: groups of ops, checked against
//! everything else in the graph. It knows ops, shapes, memory and who reads what, no model.
//!
//! - Quantized matvecs of one input become one launch per weight type ([`super::matvec`]), a
//!   gate and up pair with its SwiGLU where that is faster.
//! - The small ops between two big ones (a *region*: multiplies, adds, RMS norms, sigmoids,
//!   short convolutions with their state) become one kernel ([`super::program`]), which also
//!   writes the Q8_1 blocks the next matvec reads.
//!
//! A group is refused, and its nodes stay ggml's, whenever one of these is not certain:
//! nothing outside reads a value the kernel no longer writes; every reader runs after it; no
//! node between a value's old and new place writes the memory it reads, in place or through a
//! cache's view; a cache the kernel writes is read by nobody in between.

use super::launch::{Glu, Scale};
use super::program::{Form, Output, T, ne, op, region, src, structural};
use super::{float, fp8, launch, matvec, ptx};
use crate::ggml::{Context, Tensor, ffi, types};
use std::collections::{BTreeMap, HashMap, HashSet};

/// What [`plan`] made of a graph.
#[derive(Default)]
pub(super) struct Report {
    /// Launches made, by what they are.
    pub made: BTreeMap<String, usize>,
    /// Groups left to ggml, with why.
    pub left: BTreeMap<String, usize>,
    /// Columns of the matvecs taken.
    pub columns: i64,
}

/// A rewritten graph: its nodes in order, and the new tensors' memory for their metadata.
pub(super) struct Plan {
    pub order: Vec<T>,
    pub side: Context,
    pub report: Report,
    /// Old nodes no longer computed.
    pub gone: HashSet<T>,
    /// The new nodes' kernels, each once.
    pub kernels: Vec<i32>,
}

fn name(t: T) -> String {
    // SAFETY: a live tensor, here and in every function below that reads through a `T`; op
    // names are static.
    let s = unsafe { std::ffi::CStr::from_ptr(ffi::ggml_op_desc(t)) };
    s.to_string_lossy().to_lowercase()
}

fn ty(t: T) -> ffi::ggml_type {
    unsafe { (*t).type_ }
}

/// The node or leaf a chain of views and reshapes reads.
pub(super) fn base(mut t: T) -> T {
    while !t.is_null() && structural(t) {
        t = src(t, 0);
    }
    t
}

/// The tensor whose memory `t` is in.
fn root(t: T) -> T {
    let v = unsafe { (*t).view_src };
    if v.is_null() { t } else { v }
}

fn sources(t: T) -> impl Iterator<Item = T> {
    (0..ffi::GGML_MAX_SRC as usize)
        .map(move |i| src(t, i))
        .filter(|s| !s.is_null())
}

fn small(t: T) -> bool {
    let one = match op(t) {
        ffi::ggml_op_GGML_OP_MUL
        | ffi::ggml_op_GGML_OP_ADD
        | ffi::ggml_op_GGML_OP_RMS_NORM
        | ffi::ggml_op_GGML_OP_SSM_CONV
        | ffi::ggml_op_GGML_OP_CONCAT
        | ffi::ggml_op_GGML_OP_CONT
        | ffi::ggml_op_GGML_OP_CPY => true,
        ffi::ggml_op_GGML_OP_UNARY => matches!(
            unsafe { ffi::ggml_get_unary_op(t) },
            ffi::ggml_unary_op_GGML_UNARY_OP_SIGMOID | ffi::ggml_unary_op_GGML_UNARY_OP_SILU
        ),
        _ => false,
    };
    // An in-place form writes over what another node may hold: left alone.
    one && ty(t) == types::F32 && (op(t) == ffi::ggml_op_GGML_OP_CPY || root(t) == t)
}

/// The kind of a gated unit the matvecs ahead of it can end in, on `cc`: a SwiGLU or ggml's GELU
/// one, gate first.
fn glu_of(t: T, cc: i32) -> Option<Glu> {
    // SAFETY: a live tensor.
    let p = unsafe { (*t).op_params };
    if op(t) != ffi::ggml_op_GGML_OP_GLU || p[1] != 0 {
        return None;
    }
    if p[0] == ffi::ggml_glu_op_GGML_GLU_OP_SWIGLU as i32 {
        Some(Glu::Silu)
    } else if p[0] == ffi::ggml_glu_op_GGML_GLU_OP_GEGLU as i32 && cc >= 75 {
        Some(Glu::Gelu)
    } else {
        None
    }
}

/// Whether a gated unit has one input: gate values in the first half of its rows, up values in
/// the second (Phi-3 and 4 have both in one matrix).
fn halved(t: T) -> bool {
    src(t, 1).is_null()
}

fn flagged(t: T, flags: ffi::ggml_tensor_flag) -> bool {
    unsafe { (*t).flags & flags as i32 != 0 }
}

/// The adds ggml-cuda runs in one kernel with the norm and multiply just ahead of them (one
/// rounding for multiply and add): `ggml_can_fuse` on the three nodes and the shapes
/// `ggml_cuda_can_fuse` asks of them (ggml-cuda.cu; the memory they are in does not matter).
pub(super) fn contracted(nodes: &[T], readers: &HashMap<T, Vec<T>>) -> HashSet<T> {
    let alone = |t: T, by: T| {
        readers.get(&t).is_some_and(|r| r[..] == [by])
            && root(t) == t
            && !flagged(t, ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_OUTPUT)
    };
    let f32s = |t: T| ty(t) == types::F32;
    let rows = |t: T| unsafe { ffi::ggml_is_contiguous_rows(t) };
    nodes
        .windows(3)
        .filter(|w| {
            let [norm, mul, add] = w[..] else {
                return false;
            };
            let ops = [norm, mul, add].map(op)
                == [
                    ffi::ggml_op_GGML_OP_RMS_NORM,
                    ffi::ggml_op_GGML_OP_MUL,
                    ffi::ggml_op_GGML_OP_ADD,
                ];
            if !ops || !alone(norm, mul) || !alone(mul, add) {
                return false;
            }
            let (m, a) = ([src(mul, 0), src(mul, 1)], [src(add, 0), src(add, 1)]);
            m.contains(&norm)
                && a.contains(&mul)
                && ne(norm) == ne(mul)
                && ne(mul) == ne(add)
                && (m[1] != norm || ne(m[0]) == ne(norm))
                && [m[0], m[1], a[0], a[1], add].into_iter().all(f32s)
                && [m[0], m[1], a[1]].into_iter().all(rows)
                && unsafe { ffi::ggml_is_contiguous(a[0]) }
        })
        .map(|w| w[2])
        .collect()
}

/// Who reads each node, through views and reshapes.
pub(super) fn readers(nodes: &[T]) -> HashMap<T, Vec<T>> {
    let known: HashSet<T> = nodes.iter().copied().collect();
    let mut out: HashMap<T, Vec<T>> = HashMap::new();
    for &t in nodes.iter().filter(|&&t| !structural(t)) {
        for s in sources(t).map(base).filter(|s| known.contains(s)) {
            let r = out.entry(s).or_default();
            if r.last() != Some(&t) {
                r.push(t);
            }
        }
    }
    out
}

struct Work<'g> {
    /// The GPU's compute capability.
    cc: i32,
    /// The multiplications by a weight's own scale that its matvec does, by the matvec.
    scales: HashMap<T, T>,
    /// Nodes somebody outside the graph may read: flagged, or read by no other node.
    outputs: HashSet<T>,
    side: Context,
    nodes: &'g [T],
    at: HashMap<T, usize>,
    readers: &'g HashMap<T, Vec<T>>,
    /// Places of the nodes that write memory they do not own, by whose it is.
    writes: HashMap<T, Vec<usize>>,
    /// Places of the nodes that read each tensor's memory.
    reads: HashMap<T, Vec<usize>>,
    /// New nodes, by the old node's place they go to.
    placed: BTreeMap<usize, Vec<T>>,
    gone: HashSet<T>,
    kernels: Vec<i32>,
    report: Report,
}

impl Work<'_> {
    fn read_by(&self, t: T) -> &[T] {
        self.readers.get(&t).map_or(&[], Vec::as_slice)
    }

    /// Whether a node at a place in `from..=to`, but for those of `own`, writes the memory `t`
    /// is in.
    fn written(&self, t: T, from: usize, to: usize, own: &HashSet<T>) -> bool {
        self.touched(&self.writes, t, from, to, own)
    }

    fn touched(
        &self,
        by: &HashMap<T, Vec<usize>>,
        t: T,
        from: usize,
        to: usize,
        own: &HashSet<T>,
    ) -> bool {
        by.get(&root(t)).is_some_and(|at| {
            at.iter()
                .any(|&i| (from..=to).contains(&i) && !own.contains(&self.nodes[i]))
        })
    }

    fn node(&mut self, args: &[T], key: launch::Key, place: usize) -> T {
        let (kernel, bytes) = launch::known(key, |k| match k {
            launch::Key::Region(p) => ptx::kernel(p),
            launch::Key::Matvec {
                ty: types::BF16,
                k,
                stride,
                rows,
                n,
                glu,
                ..
            } => float::kernel(*k, *stride, rows, *n, *glu),
            launch::Key::Matvec {
                ty: types::I8,
                k,
                rows,
                n,
                glu,
                scale,
                ..
            } => fp8::kernel(*k, rows, *n, *glu, *scale),
            launch::Key::Matvec {
                ty,
                k,
                rows,
                n,
                glu,
                scale,
                ..
            } => matvec::kernel(*ty, *k, rows, *n, *glu, *scale != Scale::None),
        });
        self.kernels.push(kernel);
        let values = (bytes / 4).max(1) as i64;
        let args: Vec<Tensor<'_>> = args.iter().map(|&a| self.side.wrap(a)).collect();
        let t = self
            .side
            .external_with(
                &launch::FUSED,
                types::F32,
                [values, 1, 1, 1],
                &args,
                &[kernel],
            )
            .raw();
        self.placed.entry(place).or_default().push(t);
        t
    }

    /// Makes the old node `t` a view of `node` at `offset`, and what viewed `t` view `node`.
    fn become_view(&mut self, t: T, node: T, offset: usize, place: usize) {
        // SAFETY: tensors of a graph that is planned afresh after this; the view keeps `t`'s
        // shape and strides (contiguous), and views of `t` keep theirs from its new place.
        unsafe {
            (*t).op = ffi::ggml_op_GGML_OP_VIEW;
            (*t).op_params = [0; ffi::GGML_MAX_OP_PARAMS as usize / 4];
            (*t).src = [std::ptr::null_mut(); ffi::GGML_MAX_SRC as usize];
            (*t).src[0] = node;
            (*t).view_src = node;
            (*t).view_offs = offset;
            if self.outputs.contains(&t) {
                (*node).flags |= ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_OUTPUT as i32;
            }
            for &u in self.nodes {
                if (*u).view_src == t {
                    (*u).view_src = node;
                    (*u).view_offs += offset;
                }
            }
        }
        self.gone.insert(t);
        // Right behind the kernel, for the same reason (`plan`).
        self.placed.entry(place).or_default().push(t);
    }
}

/// The graph `nodes` rewritten, or why nothing was. `cc`: the GPU's compute capability. The
/// graph has memory and none of it has run. On an error the
/// nodes are as they were; on success the caller must plan the new order afresh.
pub(super) fn plan(nodes: &[T], cc: i32) -> Result<Plan, String> {
    let who = readers(nodes);
    let fused = contracted(nodes, &who);
    let at: HashMap<T, usize> = nodes.iter().enumerate().map(|(i, &t)| (t, i)).collect();
    let (mut writes, mut reads) = (HashMap::<T, Vec<usize>>::new(), HashMap::new());
    for (i, &t) in nodes.iter().enumerate().filter(|(_, t)| !structural(**t)) {
        if root(t) != t {
            writes.entry(root(t)).or_default().push(i);
        }
        for s in sources(t) {
            let r: &mut Vec<usize> = reads.entry(root(s)).or_default();
            r.push(i);
        }
    }
    let used: HashSet<T> = nodes.iter().flat_map(|&t| sources(t)).collect();
    let outputs = nodes
        .iter()
        .copied()
        .filter(|&t| {
            flagged(t, ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_OUTPUT) || !used.contains(&t)
        })
        .collect();
    let mut w = Work {
        cc,
        scales: HashMap::new(),
        outputs,
        side: Context::new(4 * nodes.len() + 16, 0),
        nodes,
        at,
        readers: &who,
        writes,
        reads,
        placed: BTreeMap::new(),
        gone: HashSet::new(),
        kernels: vec![],
        report: Report::default(),
    };
    let groups = matvec_groups(&mut w, cc);
    // Those that read Q8_1 blocks of their input instead of the input.
    let taken: HashSet<T> = groups
        .iter()
        .flat_map(|(_, _, m)| m.clone())
        .filter(|&m| !reads_floats(ty(src(m, 0))))
        .collect();
    let mut inputs: HashMap<T, T> = HashMap::new();
    let folded: HashSet<T> = w.scales.values().copied().collect();
    for r in regions(nodes, &who, &folded) {
        fuse_region(&mut w, r, &taken, &fused, &mut inputs);
    }
    for (place, x, muls) in groups {
        fuse_matvecs(&mut w, place, x, &muls, &inputs)?;
    }
    if w.report.made.is_empty() {
        let why = w.report.left.keys().next().cloned();
        return Err(why.unwrap_or_else(|| "no ops it knows".into()));
    }
    let mut order = vec![];
    for (i, &t) in nodes.iter().enumerate() {
        order.extend(w.placed.get(&i).into_iter().flatten());
        // Views stay where they were, or they would come up between nodes ggml-cuda joins only
        // side by side; not those of values nobody computes any more.
        if !w.gone.contains(&t) && (!structural(t) || !w.gone.contains(&base(t))) {
            order.push(t);
        }
    }
    w.kernels.sort_unstable();
    w.kernels.dedup();
    Ok(Plan {
        order,
        side: w.side,
        report: w.report,
        gone: w.gone,
        kernels: w.kernels,
    })
}

/// The quantized matvecs taken, by the input they read: the first one's place, the input, all.
fn matvec_groups(w: &mut Work<'_>, cc: i32) -> Vec<(usize, T, Vec<T>)> {
    let mut by: Vec<(usize, T, Vec<T>)> = vec![];
    for (i, &t) in w.nodes.iter().enumerate() {
        let weight = src(t, 0);
        // SAFETY: a type of a live tensor.
        let packed = weight.is_null() || unsafe { ffi::ggml_is_quantized(ty(weight)) };
        let ggmls = op(t) == ffi::ggml_op_GGML_OP_MUL_MAT;
        if !(ggmls && (packed || ty(weight) == types::BF16) || crate::model::fp8::is_mul_mat(t)) {
            continue;
        }
        match by.iter_mut().find(|(_, x, _)| *x == src(t, 1)) {
            Some((_, _, m)) => m.push(t),
            None => by.push((i, src(t, 1), vec![t])),
        }
    }
    let none = HashSet::new();
    by.retain(|(first, x, muls)| {
        let why = muls.iter().find_map(|&m| {
            let weight = src(m, 0);
            let ([k, rows, w2, w3], [xk, n, x2, x3]) = (ne(weight), ne(*x));
            let (wt, xt) = unsafe { (&*weight, &**x) };
            let known = match wt.type_ {
                types::BF16 => float::covers(k, n, cc) && xt.nb[1].is_multiple_of(8),
                types::I8 => {
                    // (ggml-cuda is asked nothing here: the op runs Legion's own kernel.)
                    let scale = src(m, 2);
                    fp8::covers(k, rows, n, cc)
                        && unsafe { ffi::ggml_is_contiguous(*x) }
                        && !crate::model::fp8::runs_on_side(m)
                        && (scale.is_null()
                            || op(scale) == ffi::ggml_op_GGML_OP_NONE && root(scale) == scale)
                }
                ty => matvec::covers(ty, k, n, cc) && rows % 2 == 0,
            };
            // One kernel has one kind of input: blocks, or floats of one weight type.
            let first_ty = ty(src(muls[0], 0));
            let mixed = wt.type_ != first_ty && (reads_floats(wt.type_) || reads_floats(first_ty));
            let fits = known
                && !mixed
                && w2 * w3 * x2 * x3 == 1
                && k == xk
                && xt.type_ == types::F32
                && xt.nb[0] == 4
                && root(m) == m;
            if super::skipped("matvec") {
                return Some("skipped".into());
            }
            if !fits {
                let what = match wt.type_ {
                    types::I8 => "fp8",
                    ty => crate::ggml::type_name(ty),
                };
                return Some(format!("{what} matmul of {n} columns"));
            }
            // SAFETY: a live weight.
            let on_gpu = cfg!(test) || unsafe { crate::ggml::cuda_device_of(weight) }.is_some();
            let here = wt.op == ffi::ggml_op_GGML_OP_NONE
                && wt.view_src.is_null()
                && unsafe { ffi::ggml_is_contiguous(weight) }
                && on_gpu;
            if !here {
                return Some("a weight that is not whole in GPU memory".into());
            }
            // SAFETY: a live weight in GPU memory.
            if wt.type_ == types::I8 && unsafe { fp8::has_nan(weight) } {
                return Some("an fp8 weight with a NaN in it".into());
            }
            w.written(*x, *first, w.at[&m], &none)
                .then(|| "an input written between its matvecs".into())
        });
        if let Some(why) = why {
            *w.report.left.entry(why).or_default() += muls.len();
            return false;
        }
        w.report.columns = w.report.columns.max(ne(*x)[1]);
        for &m in muls {
            if let Some(s) = scale_of(w, m) {
                w.scales.insert(m, s);
            }
        }
        true
    });
    by
}

/// Whether the matvecs of this weight type read their input as it is, not as Q8_1 blocks.
fn reads_floats(ty: ffi::ggml_type) -> bool {
    matches!(ty, types::BF16 | types::I8)
}

/// The node that multiplies an NVFP4 matvec by the scale of its weight, which ggml-cuda does in
/// the same launch (`get_mul_mat_scale`): one F32, and nobody reads the bare product.
fn scale_of(w: &Work<'_>, m: T) -> Option<T> {
    let &[s] = w.read_by(m) else { return None };
    if ty(src(m, 0)) != types::NVFP4 || op(s) != ffi::ggml_op_GGML_OP_MUL {
        return None;
    }
    let by = src(s, if src(s, 0) == m { 1 } else { 0 });
    // SAFETY: a live tensor.
    let on_gpu = cfg!(test) || unsafe { crate::ggml::cuda_device_of(by) }.is_some();
    (by != m
        && op(by) == ffi::ggml_op_GGML_OP_NONE
        && root(by) == by
        && ty(by) == types::F32
        && ne(by) == [1; 4]
        && on_gpu
        && ne(s) == ne(m)
        && root(s) == s
        && !w.outputs.contains(&m))
    .then_some(s)
}

fn fuse_matvecs(
    w: &mut Work<'_>,
    place: usize,
    x: T,
    muls: &[T],
    inputs: &HashMap<T, T>,
) -> Result<(), String> {
    let [k, n, ..] = ne(x);
    let whole = reads_floats(ty(src(muls[0], 0)));
    // ggml's own kernels, which one weight alone gains nothing over.
    let bf16 = ty(src(muls[0], 0)) == types::BF16;
    if bf16 && muls.len() == 1 {
        // The same launch as ggml's.
        return Ok(());
    }
    let q = match inputs.get(&x) {
        _ if whole => x,
        Some(&q) => q,
        None => {
            let out = Output {
                t: x,
                form: Form::Q8,
                offset: 0,
            };
            let (p, args) = region(&[out], &[], &|_| false, k, n, &|_| 0.0, &|_| false)?;
            *w.report.made.entry("quantize".into()).or_default() += 1;
            w.node(&args, launch::Key::Region(p), place)
        }
    };
    let weight = |m: T| src(m, 0);
    // What a matvec's launch writes: the product, or the product scaled.
    let end = |w: &Work<'_>, m: T| w.scales.get(&m).copied().unwrap_or(m);
    // The scale its launch applies: the weight's own F32s, if it has any, and how many.
    let scale = |w: &Work<'_>, m: T| {
        let by = match end(w, m) {
            s if s != m => src(s, if src(s, 0) == m { 1 } else { 0 }),
            _ if ty(weight(m)) == types::I8 => src(m, 2),
            _ => std::ptr::null_mut(),
        };
        let kind = match by {
            by if by.is_null() => Scale::None,
            by if ne(by) == [1; 4] => Scale::One,
            _ => Scale::Rows,
        };
        (by, kind)
    };
    let mut single = muls.to_vec();
    let mut launches: Vec<(Vec<T>, Option<(T, Glu)>)> = vec![];
    for &g in muls {
        let e = end(w, g);
        let &[glu] = w.read_by(e) else { continue };
        let Some(act) = glu_of(glu, w.cc) else {
            continue;
        };
        if halved(glu)
            && !bf16
            && ne(g)[0] % 8 == 0
            && scale(w, g).1 != Scale::Rows
            && root(glu) == glu
            && !w.outputs.contains(&e)
        {
            single.retain(|&m| m != g);
            launches.push((vec![g], Some((glu, act))));
            continue;
        }
        if halved(glu) || src(glu, 0) != e {
            continue;
        }
        let f = src(glu, 1);
        let Some(&up) = muls.iter().find(|&&m| end(w, m) == f) else {
            continue;
        };
        let pair = w.read_by(f) == [glu]
            && scale(w, up).1 == scale(w, g).1
            && ty(weight(up)) == ty(weight(g))
            && ne(up) == ne(g)
            && root(glu) == glu
            && [e, f].iter().all(|t| !w.outputs.contains(t));
        // One launch with the SwiGLU is the fastest way for every type, width and row length
        // measured (`tests::gpu::prices_of_a_gate_and_up_pair`: on a GTX 1660 Ti by 1-50%).
        // ggml does it itself for a BF16 pair at one column.
        if pair && (!bf16 || n > 1) {
            single.retain(|&m| m != g && m != up);
            launches.push((vec![g, up], Some((glu, act))));
        }
    }
    if bf16 && n == 1 && single.len() == 2 {
        let [a, b] = single[..] else { unreachable!() };
        let joined = |m: T| matches!(w.read_by(m), &[g] if !halved(g) && glu_of(g, w.cc).is_some());
        if joined(a) && joined(b) {
            return Ok(());
        }
    }
    while let Some(&first) = single.first() {
        let same: Vec<T> = single
            .iter()
            .copied()
            .filter(|&m| ty(weight(m)) == ty(weight(first)) && scale(w, m).1 == scale(w, first).1)
            .take(matvec::MAX_WEIGHTS)
            .collect();
        single.retain(|m| !same.contains(m));
        launches.push((same, None));
    }
    for (ms, glu) in launches {
        let mut rows: Vec<i64> = ms.iter().map(|&m| ne(m)[0]).collect();
        if bf16 && ms.len() == 1 {
            continue;
        }
        let mut args = vec![q];
        args.extend(ms.iter().map(|&m| weight(m)));
        // One matrix with the gate and the up rows: the kernel reads it as two.
        let halved = glu.is_some() && ms.len() == 1;
        if halved {
            rows = vec![rows[0] / 2; 2];
            // SAFETY: a live weight, whole in memory; the view is its second half.
            let row = unsafe { (*args[1]).nb[1] };
            let all = w.side.wrap(args[1]);
            let up = w
                .side
                .view_2d(all, [k, rows[0]], row, rows[0] as usize * row);
            args.push(up.raw());
        }
        let ends: Vec<T> = ms.iter().map(|&m| end(w, m)).collect();
        let kind = scale(w, ms[0]).1;
        if kind != Scale::None {
            args.extend(ms.iter().map(|&m| scale(w, m).0));
            if halved {
                args.push(scale(w, ms[0]).0);
            }
        }
        if ends[0] != ms[0] {
            w.gone.extend(&ms);
        }
        let key = launch::Key::Matvec {
            ty: ty(weight(ms[0])),
            k,
            // SAFETY: a live tensor. (Q8_1 blocks lie side by side whatever the input's rows do.)
            stride: if bf16 {
                unsafe { (*x).nb[1] as i64 }
            } else {
                0
            },
            rows: rows.clone(),
            n,
            glu: glu.map_or(Glu::No, |g| g.1),
            scale: kind,
        };
        let node = w.node(&args, key, place);
        let what = match (&glu, ms.len()) {
            (Some((_, Glu::Gelu)), _) => "gate, up and GELU".into(),
            (Some(_), _) => "gate, up and SwiGLU".into(),
            (None, 1) => "matvec".into(),
            (None, m) => format!("{m} matvecs"),
        };
        *w.report.made.entry(what).or_default() += 1;
        if let Some((g, _)) = glu {
            w.gone.extend(ms);
            w.gone.extend(ends);
            w.become_view(g, node, 0, place);
        } else {
            let mut offset = 0;
            for (&m, r) in ends.iter().zip(&rows) {
                w.become_view(m, node, offset, place);
                offset += (r * n * 4) as usize;
            }
        }
    }
    Ok(())
}

/// F32 values that hold the Q8_1 blocks of `n` columns of `k` values.
fn blocks(k: i64, n: i64) -> i64 {
    k / 32 * n * 9
}

/// The small nodes, grouped: neighbours with the same number of big ops ahead of them, so no
/// path leaves a group and comes back.
fn regions(nodes: &[T], readers: &HashMap<T, Vec<T>>, not: &HashSet<T>) -> Vec<Vec<T>> {
    let small = |t: T| small(t) && !not.contains(&t);
    let mut depth: HashMap<T, usize> = HashMap::new();
    for &t in nodes.iter().filter(|&&t| !structural(t)) {
        let d = sources(t)
            .map(base)
            .filter_map(|s| depth.get(&s).map(|d| d + usize::from(!small(s))))
            .max()
            .unwrap_or(0);
        depth.insert(t, d);
    }
    // A small op that only later small ops of one depth read runs with them.
    for &t in nodes.iter().rev().filter(|&&t| small(t)) {
        let Some(rs) = readers.get(&t) else { continue };
        let d = depth[&rs[0]];
        if rs.iter().all(|r| small(*r) && depth[r] == d) {
            depth.insert(t, d);
        }
    }
    let mut group: HashMap<T, usize> = HashMap::new();
    let mut out: Vec<Vec<T>> = vec![];
    for &t in nodes.iter().filter(|&&t| small(t)) {
        let mut near: Vec<usize> = sources(t)
            .map(base)
            .filter(|s| depth.get(s) == Some(&depth[&t]))
            .filter_map(|s| group.get(&s).copied())
            .collect();
        near.sort_unstable();
        near.dedup();
        let to = near.first().copied().unwrap_or(out.len());
        if to == out.len() {
            out.push(vec![]);
        }
        for &o in near.iter().skip(1) {
            for m in std::mem::take(&mut out[o]) {
                group.insert(m, to);
                out[to].push(m);
            }
        }
        group.insert(t, to);
        out[to].push(t);
    }
    out.retain(|r| !r.is_empty());
    out
}

fn fuse_region(
    w: &mut Work<'_>,
    mut r: Vec<T>,
    taken: &HashSet<T>,
    fused: &HashSet<T>,
    inputs: &mut HashMap<T, T>,
) {
    r.sort_by_key(|t| w.at[t]);
    let what = r.iter().map(|&t| name(t)).collect::<Vec<_>>().join("+");
    let made = match super::skipped(&what) {
        true => Err("skipped".into()),
        false => try_region(w, &r, taken, fused, inputs),
    };
    match made {
        Ok(()) => *w.report.made.entry(what).or_default() += 1,
        Err(e) => *w.report.left.entry(format!("{what} ({e})")).or_default() += 1,
    }
}

/// Every check comes before the first change.
fn try_region(
    w: &mut Work<'_>,
    r: &[T],
    taken: &HashSet<T>,
    fused: &HashSet<T>,
    inputs: &mut HashMap<T, T>,
) -> Result<(), String> {
    let set: HashSet<T> = r.iter().copied().collect();
    let (first, place) = (w.at[&r[0]], w.at[&r[r.len() - 1]]);
    let mut outputs: Vec<Output> = vec![];
    let mut into: Vec<T> = vec![];
    let mut offset = 0usize;
    let mut put = |t: T, form: Form, bytes: usize| {
        outputs.push(Output { t, form, offset });
        offset = (offset + bytes).next_multiple_of(128);
    };
    let (mut stored, mut quantized) = (vec![], vec![]);
    for &t in r {
        let outside = || w.read_by(t).iter().filter(|u| !set.contains(u));
        if op(t) == ffi::ggml_op_GGML_OP_CPY {
            let to = src(t, 1);
            let known = ty(to) == types::F32
                && op(root(to)) == ffi::ggml_op_GGML_OP_NONE
                && outside().next().is_none()
                && ne(to) == ne(t);
            if !known {
                return Err("a copy to something other than a cache".into());
            }
            // The write moves from the copy's place to the region's.
            let from = w.at[&t];
            if w.touched(&w.reads, to, from + 1, place, &HashSet::new())
                || w.written(to, first, place, &HashSet::from([t]))
            {
                return Err("a cache used between its write and the kernel".into());
            }
            put(t, Form::Into(into.len()), 0);
            into.push(to);
            continue;
        }
        if outside().any(|u| w.at[u] <= place) {
            return Err("read before its last op".into());
        }
        if w.outputs.contains(&t)
            || w.read_by(t).is_empty()
            || outside().any(|u| !taken.contains(u))
        {
            put(t, Form::F32, unsafe { ffi::ggml_nbytes(t) });
            stored.push(t);
        }
        for &u in outside().filter(|u| taken.contains(u)) {
            let x = src(u, 1);
            // (The matvecs of an input are taken all together, so nobody else needs `x`.)
            if !quantized.contains(&x) {
                quantized.push(x);
            }
        }
    }
    for &x in &quantized {
        let [k, n, ..] = ne(x);
        put(x, Form::Q8, blocks(k, n) as usize * 4);
    }
    // Views the host may read of nodes the kernel would not write.
    for &t in r {
        let seen = |v: &&T| structural(**v) && base(**v) == t;
        let kept = w.nodes.iter().filter(seen).any(|v| w.outputs.contains(v));
        if kept && !stored.contains(&t) {
            return Err("an output inside".into());
        }
    }
    let in_ggml = r
        .iter()
        .filter(|&&t| {
            let joined = op(t) == ffi::ggml_op_GGML_OP_MUL
                && set.contains(&src(t, 0))
                && op(src(t, 0)) == ffi::ggml_op_GGML_OP_RMS_NORM;
            !joined && !fused.contains(&t)
        })
        .count();
    if quantized.is_empty() && in_ggml < 2 {
        return Err("one launch in ggml too".into());
    }
    let main = match quantized.first() {
        Some(&x) => x,
        None => *stored.first().ok_or("nothing to write")?,
    };
    let k = ne(main)[0];
    let n = ne(main).iter().product::<i64>() / k;
    let eps = |t: T| f32::from_bits(unsafe { (*t).op_params[0] } as u32);
    let inside = |t: T| set.contains(&t);
    let one_rounding = |t: T| fused.contains(&t);
    let (p, args) = region(&outputs, &into, &inside, k, n, &eps, &one_rounding)?;
    // Every input is read at the kernel's place, not at its first reader's.
    for &a in &args {
        if w.written(a, first, place, &set) || w.gone.contains(&base(a)) && !structural(base(a)) {
            return Err("an input written before the kernel".into());
        }
    }
    let all: Vec<T> = into.iter().chain(&args).copied().collect();
    let node = w.node(&all, launch::Key::Region(p), place);
    for o in outputs {
        match o.form {
            Form::F32 => w.become_view(o.t, node, o.offset, place),
            Form::Q8 => {
                let [k, n, ..] = ne(o.t);
                let q = w
                    .side
                    .view_1d(w.side.wrap(node), blocks(k, n), o.offset)
                    .raw();
                inputs.insert(o.t, q);
            }
            Form::Into(_) => {}
        }
    }
    w.gone.extend(r);
    Ok(())
}
