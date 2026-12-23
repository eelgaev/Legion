//! Runs a planned trace on the CPU: every rank its own part of every tensor, op by op with
//! ggml's kernels, the sums where the plan has them. A rank can only read what the plan says it
//! holds, and every value is compared with the whole model's.

use std::collections::{BTreeSet, HashMap};

use super::lower::Split;
use super::record::{Node, Trace, op_name};
use super::rules::{Piece, viewed};
use crate::ggml::ffi;

/// What a run found.
#[derive(Debug, Default)]
pub struct Report {
    /// The largest difference from the whole model, relative to the node's largest value, and
    /// where.
    pub worst: (f32, String),
    /// The first node that is off by more than a thousandth.
    pub first: Option<String>,
    /// Ops a rank's share of which today's kernels cannot run in one launch: the heads it holds
    /// are not in groups of one size.
    pub uneven: BTreeSet<&'static str>,
    /// The other shares of attention heads: query and key/value heads of a rank.
    pub heads: BTreeSet<(usize, usize)>,
    /// Sums done, per rank.
    pub sums: usize,
}

/// The values of every node of the whole model.
pub type Values = Vec<Vec<u8>>;

struct Rank {
    /// Per node and piece, the indices held of each dim.
    kept: Vec<Vec<[Vec<i64>; 4]>>,
    /// Per node, its held entries without gaps, piece after piece.
    data: Vec<Vec<u8>>,
}

/// Bytes of a block of `n`'s type and its elements.
fn unit(n: &Node) -> (usize, i64) {
    (
        crate::ggml::row_size(n.ty, crate::ggml::block_size(n.ty)),
        crate::ggml::block_size(n.ty) as i64,
    )
}

fn count(k: &[Vec<i64>; 4]) -> usize {
    k.iter().map(Vec::len).product()
}

/// Calls `f` with every index of `k`, dim 0 the fastest, dim 0 in steps of `block`.
fn each(k: &[Vec<i64>; 4], block: i64, mut f: impl FnMut([i64; 4])) {
    for &d in &k[3] {
        for &c in &k[2] {
            for &b in &k[1] {
                for &a in k[0].iter().step_by(block as usize) {
                    f([a, b, c, d]);
                }
            }
        }
    }
}

/// Where each entry of `n`, as far as `kept` holds it, is in the entries `from` (kept as `have`)
/// holds, in bytes.
fn places(
    t: &Trace,
    n: &Node,
    kept: &[Vec<i64>; 4],
    from: usize,
    pieces: &[Piece],
    have: &[[Vec<i64>; 4]],
) -> Vec<usize> {
    let (_, block) = unit(n);
    let (size, per) = unit(&t.nodes[from]);
    if count(kept) == 0 {
        return vec![];
    }
    let (p, stride, off) = viewed(t, n, from, pieces);
    let i = pieces.iter().position(|x| std::ptr::eq(x, p)).unwrap();
    let before: usize = have[..i].iter().map(count).sum();
    let at: [HashMap<i64, usize>; 4] = std::array::from_fn(|d| {
        have[i][d]
            .iter()
            .enumerate()
            .map(|(j, &g)| (g, j))
            .collect()
    });
    let mut order: Vec<usize> = (0..4).filter(|&d| p.ne[d] > 1).collect();
    order.sort_by_key(|&d| std::cmp::Reverse((stride[d], d)));
    let mine = super::rules::strides(n);
    let mut out = Vec::with_capacity(count(kept));
    each(kept, block, |ix| {
        let mut left = off + (0..4).map(|d| ix[d] * mine[d]).sum::<i64>();
        let mut g = [0; 4];
        for &d in &order {
            g[d] = left / stride[d];
            left %= stride[d];
        }
        let (mut pos, mut step) = (0, 1);
        for d in 0..4 {
            let j = at[d].get(&g[d]).unwrap_or_else(|| {
                panic!(
                    "{} ({}) reads index {} of dim {d} of {:?}, which this rank does not hold",
                    op_name(n.op),
                    n.name,
                    g[d],
                    t.nodes[from].name
                )
            });
            pos += j * step;
            step *= have[i][d].len();
        }
        // What is left is inside an entry, read as narrower ones.
        out.push((before + pos) / per as usize * size + left as usize);
    });
    out
}

/// `size` bytes of `data` from each byte of `at` on.
fn take(data: &[u8], size: usize, at: &[usize]) -> Vec<u8> {
    let mut out = Vec::with_capacity(size * at.len());
    for &i in at {
        out.extend_from_slice(&data[i..i + size]);
    }
    out
}

/// The indices rank `r` holds of node `i`, per piece and dim.
fn kept(plan: &Split<'_>, i: usize, r: usize) -> Vec<[Vec<i64>; 4]> {
    let dims = plan.model.dims[i].iter();
    dims.map(|p| std::array::from_fn(|d| plan.kept(&p[d], r)))
        .collect()
}

/// Rank `r`'s part of the leaf `i`.
pub fn held(t: &Trace, plan: &Split<'_>, i: usize, r: usize) -> Vec<u8> {
    let pieces = &plan.model.flows[i].out;
    let all = [pieces[0].ne.map(|n| (0..n).collect())];
    let mine = kept(plan, i, r).swap_remove(0);
    let at = places(t, &t.nodes[i], &mine, i, pieces, &all);
    take(&t.leaves[&i], unit(&t.nodes[i]).0, &at)
}

/// A tensor as an op reads it on one rank.
struct Arg {
    ty: ffi::ggml_type,
    ne: [i64; 4],
    data: Vec<u8>,
}

impl Arg {
    /// Entries `at` of dim `d`, each as often as listed.
    fn pick(&mut self, d: usize, at: &[usize]) {
        let size = crate::ggml::row_size(self.ty, crate::ggml::block_size(self.ty));
        let block = crate::ggml::block_size(self.ty) as i64;
        let inner = (self.ne[..d].iter().product::<i64>() / block) as usize * size;
        let outer = self.data.len() / inner / self.ne[d] as usize;
        let mut out = Vec::new();
        for o in 0..outer {
            for &i in at {
                let s = (o * self.ne[d] as usize + i) * inner;
                out.extend_from_slice(&self.data[s..s + inner]);
            }
        }
        self.ne[d] = at.len() as i64;
        self.data = out;
    }

    /// Dim `d` must follow a dim of indices `of`, entry `i` going with the entry `f(i)` held of
    /// `have`. The kernel would take `kernel(position)`: where that is another one, the entries
    /// are written out one for each, and true returned.
    fn follow(
        &mut self,
        d: usize,
        have: &[i64],
        of: &[i64],
        f: impl Fn(i64) -> i64,
        kernel: impl Fn(usize) -> usize,
    ) -> bool {
        let want: Vec<usize> = (of.iter())
            .map(|&i| have.iter().position(|&h| h == f(i)).expect("an entry held"))
            .collect();
        if of.len() % have.len() == 0 && want.iter().enumerate().all(|(j, &w)| kernel(j) == w) {
            return false;
        }
        self.pick(d, &want);
        true
    }
}

/// One op of ggml's CPU backend: `n` with inputs `args`, into a tensor of shape `ne` that holds
/// `dst` before.
fn compute(n: &Node, args: &mut [Option<Arg>], ne: [i64; 4], dst: Vec<u8>) -> Vec<u8> {
    let bytes: usize = args.iter().flatten().map(|a| a.data.len()).sum();
    // SAFETY: a context of its own with room for the tensors (their data, padding and
    // headers), a graph of one node and its plan; the sources are filled with exactly their
    // sizes, and the node has the op, parameters and sources ggml gave the traced one.
    unsafe {
        let ctx = ffi::ggml_init(ffi::ggml_init_params {
            mem_size: 2 * (bytes + dst.len()) + (1 << 21),
            mem_buffer: std::ptr::null_mut(),
            no_alloc: false,
        });
        let tensor = |ty, ne: &[i64; 4], data: &[u8]| {
            let x = ffi::ggml_new_tensor(ctx, ty, 4, ne.as_ptr());
            assert_eq!(ffi::ggml_nbytes(x), data.len(), "{} {ne:?}", op_name(n.op));
            std::ptr::copy_nonoverlapping(data.as_ptr(), (*x).data as *mut u8, data.len());
            x
        };
        let out = tensor(n.ty, &ne, &dst);
        (*out).op = n.op;
        (*out).op_params.copy_from_slice(&n.params);
        for (i, a) in args.iter().enumerate() {
            if let Some(a) = a {
                (*out).src[i] = tensor(a.ty, &a.ne, &a.data);
            }
        }
        let g = ffi::ggml_new_graph_custom(ctx, 32, false);
        ffi::ggml_build_forward_expand(g, out);
        let mut plan = ffi::ggml_graph_plan(g, 1, std::ptr::null_mut());
        let mut work = vec![0u64; plan.work_size / 8 + 8];
        plan.work_data = work.as_mut_ptr() as *mut u8;
        assert_eq!(
            ffi::ggml_graph_compute(g, &mut plan),
            ffi::ggml_status_GGML_STATUS_SUCCESS
        );
        // Legion's ops may write into their inputs (a state).
        for (a, &x) in args.iter_mut().zip(&(*out).src) {
            if let Some(a) = a {
                let now = std::slice::from_raw_parts((*x).data as *const u8, a.data.len());
                a.data.copy_from_slice(now);
            }
        }
        let data = (*out).data as *const u8;
        let data = std::slice::from_raw_parts(data, dst.len()).to_vec();
        ffi::ggml_free(ctx);
        data
    }
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_ne_bytes(c))
        .collect()
}

/// `b` as numbers to compare, for the types an op computes.
fn numbers(ty: ffi::ggml_type, b: &[u8]) -> Vec<f32> {
    match ty {
        ffi::ggml_type_GGML_TYPE_F32 => f32s(b),
        ffi::ggml_type_GGML_TYPE_I32 => (b.as_chunks::<4>().0.iter())
            .map(|&c| i32::from_ne_bytes(c) as f32)
            .collect(),
        _ if crate::ggml::can_dequantize(ty) => {
            let (size, block) = (
                crate::ggml::row_size(ty, crate::ggml::block_size(ty)),
                crate::ggml::block_size(ty),
            );
            crate::ggml::dequantize(ty, b, b.len() / size * block)
        }
        _ => b.iter().map(|&x| x as f32).collect(),
    }
}

struct Run<'a> {
    t: &'a Trace,
    plan: &'a Split<'a>,
    ranks: Vec<Rank>,
    report: Report,
}

/// Runs `t` as `plan` cuts it and compares every value with `whole`; without, returns the
/// values.
pub fn run(t: &Trace, plan: &Split<'_>, whole: Option<&Values>) -> (Report, Values) {
    let ranks = (0..plan.ranks)
        .map(|r| Rank {
            kept: (0..t.nodes.len()).map(|i| kept(plan, i, r)).collect(),
            data: vec![Vec::new(); t.nodes.len()],
        })
        .collect();
    let mut run = Run {
        t,
        plan,
        ranks,
        report: Report::default(),
    };
    // A tensor another op writes into later is compared as it was here.
    let mut values = Values::new();
    for i in 0..t.nodes.len() {
        (0..plan.ranks).for_each(|r| run.node(i, r));
        let compare = |run: &mut Run, open| {
            if let Some(whole) = whole {
                run.compare(i, &whole[i], open);
            }
        };
        compare(&mut run, !plan.places[i].terms.is_empty());
        if plan.sums.contains(&i) {
            run.sum(i);
            compare(&mut run, false);
        }
        if whole.is_none() {
            values.push(run.ranks[0].data[i].clone());
        }
    }
    (run.report, values)
}

impl Run<'_> {
    /// The node whose memory `i` lives in, if that is a leaf's: read when it is used, for the
    /// writes before.
    fn leaf(&self, i: usize) -> Option<usize> {
        let root = self.t.nodes[i].view.map_or(i, |v| v.0);
        self.t.leaves.contains_key(&root).then_some(root)
    }

    fn places(&self, i: usize, from: usize, r: usize) -> Vec<usize> {
        let k = &self.ranks[r].kept;
        let pieces = &self.plan.model.flows[from].out;
        places(self.t, &self.t.nodes[i], &k[i][0], from, pieces, &k[from])
    }

    /// What rank `r` holds of node `i`.
    fn read(&self, i: usize, r: usize) -> Vec<u8> {
        match self.leaf(i) {
            Some(root) if root != i => {
                let size = unit(&self.t.nodes[i]).0;
                take(&self.ranks[r].data[root], size, &self.places(i, root, r))
            }
            _ => self.ranks[r].data[i].clone(),
        }
    }

    /// Computes node `i` on rank `r`.
    fn node(&mut self, i: usize, r: usize) {
        let (t, n) = (self.t, &self.t.nodes[i]);
        let size = unit(n).0;
        if t.leaves.contains_key(&i) {
            self.ranks[r].data[i] = held(t, self.plan, i, r);
            return;
        }
        if super::rules::shows(n) {
            if self.leaf(i).is_none() {
                let from = n.src[0].unwrap();
                let at = self.places(i, from, r);
                self.ranks[r].data[i] = take(&self.ranks[r].data[from], size, &at);
            }
            return;
        }
        let k = &self.ranks[r].kept[i];
        let entries: usize = k.iter().map(count).sum();
        let ne = match k.len() {
            1 => std::array::from_fn(|d| k[0][d].len() as i64),
            _ if n.ne[1] == 1 => [entries as i64, 1, 1, 1],
            _ => {
                let row = k[0][0].len().max(1);
                [row as i64, (entries / row) as i64, 1, 1]
            }
        };
        let into = n.view.map(|v| v.0);
        let before = match into {
            Some(root) => take(&self.ranks[r].data[root], size, &self.places(i, root, r)),
            None => vec![0; entries / unit(n).1 as usize * size],
        };
        let out = self.op(i, r, ne, before);
        if into.is_some() {
            self.write(i, r, &out);
        }
        self.ranks[r].data[i] = out;
    }

    /// Stores what rank `r` holds of the node `i` where the tensor it is a view of lives.
    fn write(&mut self, i: usize, r: usize, data: &[u8]) {
        let size = unit(&self.t.nodes[i]).0;
        let Some((root, _)) = self.t.nodes[i].view else {
            self.ranks[r].data[i].copy_from_slice(data);
            return;
        };
        let at = self.places(i, root, r);
        for (b, &p) in data.chunks_exact(size).zip(&at) {
            self.ranks[r].data[root][p..p + size].copy_from_slice(b);
        }
    }

    fn op(&mut self, i: usize, r: usize, ne: [i64; 4], before: Vec<u8>) -> Vec<u8> {
        let n = &self.t.nodes[i];
        let held = |s: usize| &self.ranks[r].kept[s][0];
        let mut args: Vec<Option<Arg>> = (n.src.iter())
            .map(|s| {
                s.map(|s| Arg {
                    ty: self.t.nodes[s].ty,
                    ne: std::array::from_fn(|d| held(s)[d].len() as i64),
                    data: self.read(s, r),
                })
            })
            .collect();
        // Nothing held: nothing to add to a sum.
        if before.is_empty() || args.iter().flatten().any(|a| a.data.is_empty()) {
            return before;
        }
        let whole = |s: usize, d: usize| self.t.nodes[n.src[s].unwrap()].ne[d];
        let kept = |s: usize, d: usize| &held(n.src[s].unwrap())[d][..];
        let (mut uneven, mut heads) = (false, BTreeSet::new());
        // Entry `i` of input `a`'s dim goes with entry `i / per` or `i % n` of input `b`'s.
        let mut pair = |args: &mut [Option<Arg>], a: (usize, usize), b: (usize, usize), entries| {
            let (na, nb) = (whole(a.0, a.1), whole(b.0, b.1));
            let (ka, kb) = (kept(a.0, a.1), kept(b.0, b.1));
            let per = (na / nb).max(1);
            let groups = (ka.len() / kb.len()).max(1);
            let f = |i: i64| if entries { i / per } else { i % nb };
            let kernel = |j: usize| if entries { j / groups } else { j % kb.len() };
            let own = args[b.0].as_mut().unwrap().follow(b.1, kb, ka, f, kernel);
            uneven |= own;
            if entries && !own && nb > 1 {
                heads.insert((ka.len(), kb.len()));
            }
        };
        let picks = !self.plan.model.flows[i].picks.is_empty();
        let (mut zero, mut alone) = (Vec::new(), false);
        match n.ext.unwrap_or(op_name(n.op)) {
            // Key/value heads side by side in a cache's rows.
            "ink_attn" => {
                let (q, k) = (kept(0, 1), kept(1, 0));
                let width = whole(0, 0);
                let kv: Vec<i64> = k
                    .iter()
                    .step_by(width as usize)
                    .map(|x| x / width)
                    .collect();
                let per = whole(0, 1) / (whole(1, 0) / width);
                let at = |h: &i64| kv.iter().position(|x| *x == h / per).unwrap();
                let want: Vec<usize> = q.iter().map(at).collect();
                let groups = q.len() / kv.len();
                let runs = q.len() % kv.len() == 0;
                if !runs || want.iter().enumerate().any(|(j, &w)| w != j / groups) {
                    let row = |&h: &usize| (0..width as usize).map(move |i| h * width as usize + i);
                    let row: Vec<usize> = want.iter().flat_map(row).collect();
                    (1..3).for_each(|s| args[s].as_mut().unwrap().pick(0, &row));
                    alone = true;
                }
            }
            "MUL_MAT" => (2..4).for_each(|d| pair(&mut args, (1, d), (0, d), true)),
            "FLASH_ATTN_EXT" => [1, 2]
                .iter()
                .for_each(|&s| pair(&mut args, (0, 2), (s, 2), true)),
            "SSM_SCAN" => [4, 5]
                .iter()
                .for_each(|&s| pair(&mut args, (1, 1), (s, 1), true)),
            "GATED_DELTA_NET" => [0, 1]
                .iter()
                .for_each(|&s| pair(&mut args, (2, 1), (s, 1), false)),
            "ADD" | "SUB" | "MUL" | "DIV" => {
                (0..4).for_each(|d| pair(&mut args, (0, d), (1, d), false))
            }
            "SOFT_MAX" if args[1].is_some() => {
                (0..4).for_each(|d| pair(&mut args, (0, d), (1, d), false))
            }
            // The picks of matrices this rank does not hold are left at zero.
            _ if picks => {
                let here = kept(self.plan.model.flows[i].stack, 2);
                let ids = args[self.plan.model.flows[i].ids].as_mut().unwrap();
                for (j, id) in ids.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let e = i32::from_ne_bytes(*id) as i64;
                    let at = here.iter().position(|&h| h == e);
                    // Legion's ops skip an index out of range; ggml's do not take one.
                    let skips = n.ext.is_some();
                    if at.is_none() && !skips {
                        zero.push(j);
                    }
                    *id = at.map_or(-i32::from(skips), |a| a as i32).to_ne_bytes();
                }
            }
            _ => {}
        }
        let mut n = n.clone();
        // One of several matrices left: Legion's builder makes a plain product of it.
        let shape = ne;
        let mut ne = ne;
        if n.ext == Some("glm_linear") && whole(0, 2) > 1 && kept(0, 2).len() == 1 {
            ne = [ne[0], ne[2], 1, 1];
            let x = args[1].as_mut().unwrap();
            x.ne = [x.ne[0], x.ne[2], 1, 1];
        }
        let model = &self.plan.model;
        for (&(p, _), dim) in model.flows[i].params.iter().zip(&model.indices[i]) {
            let held = self.plan.kept(dim, r);
            let below = held.iter().filter(|&&x| x < n.params[p] as i64).count();
            n.params[p] = below as i32;
        }
        let was: Vec<Vec<u8>> = args.iter().flatten().map(|a| a.data.clone()).collect();
        let mut out = compute(&n, &mut args, ne, before);
        let src: Vec<usize> = n.src.iter().flatten().copied().collect();
        for ((a, was), s) in args.iter().flatten().zip(was).zip(src) {
            if n.ext.is_some() && a.data != was {
                self.write(s, r, &a.data);
            }
        }
        let row = shape[0] as usize * 4;
        zero.iter()
            .for_each(|j| out[j * row..(j + 1) * row].fill(0));
        self.report.heads.extend(heads);
        if uneven || alone {
            self.report.uneven.insert(n.ext.unwrap_or(op_name(n.op)));
        }
        out
    }

    /// Adds up the ranks' partial values of node `s`.
    fn sum(&mut self, s: usize) {
        assert_eq!(
            self.t.nodes[s].ty,
            ffi::ggml_type_GGML_TYPE_F32,
            "a partial F32"
        );
        let mut all = vec![0f32; self.ranks[0].data[s].len() / 4];
        for r in &self.ranks {
            assert_eq!(
                r.data[s].len(),
                all.len() * 4,
                "partial sums of the same entries"
            );
            all.iter_mut()
                .zip(f32s(&r.data[s]))
                .for_each(|(a, x)| *a += x);
        }
        let all: Vec<u8> = all.iter().flat_map(|x| x.to_ne_bytes()).collect();
        self.ranks
            .iter_mut()
            .for_each(|r| r.data[s].clone_from(&all));
        self.report.sums += 1;
    }

    /// Compares node `i` on every rank with the `whole` model's; `open`: still to be summed.
    fn compare(&mut self, i: usize, whole: &[u8], open: bool) {
        let n = &self.t.nodes[i];
        if self.leaf(i).is_some() || whole.is_empty() {
            return;
        }
        let ty = stored(self.t, i);
        // Entries read as wider ones: compared as what they are.
        let per = crate::ggml::row_size(n.ty, crate::ggml::block_size(n.ty))
            / crate::ggml::row_size(ty, crate::ggml::block_size(ty))
            * crate::ggml::block_size(ty)
            / crate::ggml::block_size(n.ty);
        let per = per.max(1);
        let max = |v: &[f32]| {
            v.iter()
                .filter(|x| x.is_finite())
                .fold(0f32, |m, x| m.max(x.abs()))
        };
        let want = numbers(ty, whole);
        let scale = max(&want).max(1e-6);
        let mut diff = 0f32;
        if open {
            let mut got = vec![0f32; want.len()];
            for r in &self.ranks {
                let part = numbers(ty, &r.data[i]);
                assert_eq!(part.len(), got.len(), "{} {}", op_name(n.op), n.name);
                got.iter_mut().zip(part).for_each(|(g, x)| *g += x);
            }
            diff = far(&got, &want);
        } else {
            let pieces = &self.plan.model.flows[i].out;
            for r in &self.ranks {
                let (mut at, mut from) = (Vec::new(), 0);
                for (p, k) in pieces.iter().zip(&r.kept[i]) {
                    let s = super::rules::dense(&p.ne);
                    each(k, 1, |ix| {
                        at.push(from + (0..4).map(|d| ix[d] * s[d]).sum::<i64>())
                    });
                    from += p.ne.iter().product::<i64>();
                }
                let one = |&j: &i64| want[j as usize * per..][..per].to_vec();
                let part: Vec<f32> = at.iter().flat_map(one).collect();
                diff = diff.max(far(&numbers(ty, &r.data[i]), &part));
            }
        }
        let name = || format!("node {i} {} {}", n.ext.unwrap_or(op_name(n.op)), n.name);
        if diff / scale > 1e-3 && self.report.first.is_none() {
            let of = &self.plan.places[i];
            self.report.first = Some(format!("{} {} open {open} {of:?}", diff / scale, name()));
        }
        if diff / scale > self.report.worst.0 {
            self.report.worst = (diff / scale, name());
        }
    }
}

/// The type of the values in node `i`, which may be read as another one.
fn stored(t: &Trace, i: usize) -> ffi::ggml_type {
    let n = &t.nodes[i];
    let from = match op_name(n.op) {
        _ if n.ty != ffi::ggml_type_GGML_TYPE_I32 => None,
        "GET_ROWS" | "CONT" => n.src[0],
        _ if super::rules::shows(n) => n.src[0].or(n.view.map(|v| v.0)),
        _ => None,
    };
    from.map_or(n.ty, |s| stored(t, s))
}

/// The largest difference; entries that are the same infinity (a mask's) do not differ.
fn far(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0f32, |m, (x, y)| match x == y {
        true => m,
        false => match (x - y).abs() {
            d if d.is_nan() => f32::INFINITY,
            d => m.max(d),
        },
    })
}
