//! What a fused kernel of small ops computes (#1446): a region's outputs as straight-line code
//! over its inputs, one thread per value of the main dimension, with the arithmetic ggml-cuda's
//! own kernels use for each op, in the order they use it. [`super::ptx`] writes it as PTX.
//!
//! A region without a norm runs 256 threads a CTA, a CTA per 256 values. One with a norm runs
//! ggml's norm CTA (1,024 threads for rows of 1,024 or more, else 256) and its reduction order,
//! a phase per norm that reads another's result. Each thread's values are written out one
//! after the other ("items"), so what an earlier phase loaded stays in its registers.

use crate::ggml::ffi::{self, ggml_tensor};
use crate::ggml::types;
use std::collections::HashMap;

pub(super) type T = *mut ggml_tensor;

/// What an output is read as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Form {
    /// F32 values, contiguous.
    F32,
    /// Q8_1 blocks as ggml's `quantize_q8_1` writes them.
    Q8,
    /// F32 stored through the strides of this tensor (a cache; its memory is argument `.0`).
    Into(usize),
}

/// One output: the tensor it is the value of, and where in the region's node it goes.
#[derive(Clone, Copy, Debug)]
pub(super) struct Output {
    pub t: T,
    pub form: Form,
    pub offset: usize,
}

/// An index: constants, the thread's value (`Item(i)`: thread + block * i in a norm's CTA,
/// else thread + 256 * CTA) and the column.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(super) enum Ix {
    C(i64),
    Item(i64),
    Col,
    Add(Box<Ix>, Box<Ix>),
    Mul(Box<Ix>, i64),
    Div(Box<Ix>, i64),
    Rem(Box<Ix>, i64),
}

impl Ix {
    pub fn add(&self, o: &Ix) -> Ix {
        match (self, o) {
            (Ix::C(a), Ix::C(b)) => Ix::C(a + b),
            (Ix::C(0), x) | (x, Ix::C(0)) => x.clone(),
            // Constants last, together: they become address offsets.
            (Ix::Add(a, c), Ix::C(d)) if matches!(**c, Ix::C(_)) => {
                let Ix::C(c) = **c else { unreachable!() };
                a.add(&Ix::C(c + d))
            }
            (Ix::Add(a, c), b) if matches!(**c, Ix::C(_)) => a.add(b).add(c),
            (a, Ix::Add(b, c)) if matches!(**c, Ix::C(_)) => a.add(b).add(c),
            (Ix::C(_), x) => x.add(self),
            _ => Ix::Add(Box::new(self.clone()), Box::new(o.clone())),
        }
    }
    pub fn mul(&self, c: i64) -> Ix {
        match (self, c) {
            (Ix::C(a), _) => Ix::C(a * c),
            (_, 1) => self.clone(),
            (_, 0) => Ix::C(0),
            _ => Ix::Mul(Box::new(self.clone()), c),
        }
    }
    pub fn div(&self, c: i64) -> Ix {
        match (self, c) {
            (Ix::C(a), _) => Ix::C(a / c),
            (_, 1) => self.clone(),
            _ => Ix::Div(Box::new(self.clone()), c),
        }
    }
    fn rem(&self, c: i64) -> Ix {
        match (self, c) {
            (Ix::C(a), _) => Ix::C(a % c),
            (_, 1) => Ix::C(0),
            _ => Ix::Rem(Box::new(self.clone()), c),
        }
    }
}

impl Program {
    /// Bytes each argument (first the output) must have: one past the last byte any thread of
    /// the launch touches.
    pub fn reach(&self) -> Vec<usize> {
        let items = i64::from(self.block)
            * if self.norms == 0 {
                i64::from(self.grid[0])
            } else {
                1
            };
        let columns = i64::from(self.grid[usize::from(self.norms == 0)]);
        // Indices are sums and products of non-negative terms, so the largest is at the ends;
        // a remainder is at most the divisor less one.
        fn most(x: &Ix, thread: i64, block: i64, col: i64, k: i64) -> i64 {
            let m = |a: &Ix| most(a, thread, block, col, k);
            match x {
                Ix::C(c) => *c,
                Ix::Item(l) => (thread + l * block).min(k - 1),
                Ix::Col => col,
                Ix::Add(a, b) => m(a) + m(b),
                Ix::Mul(a, c) => m(a) * c,
                Ix::Div(a, c) => m(a) / c,
                Ix::Rem(a, c) => m(a).min(c - 1),
            }
        }
        let most = |x: &Ix| most(x, items - 1, i64::from(self.block), columns - 1, self.k) as usize;
        let mut out = vec![0; self.args + 1];
        for (_, op) in &self.code {
            let (arg, end) = match op {
                Op::Load(a, x) => (a + 1, 4 * most(x) + 4),
                Op::StoreF32 { arg, at, .. } => (arg.map_or(0, |a| a + 1), 4 * most(at) + 4),
                Op::StoreQ8 { offset, at, .. } => (0, offset + 36 * most(at) + 36),
                _ => continue,
            };
            out[arg] = out[arg].max(end);
        }
        out
    }
}

/// A value of the straight-line code, by number.
pub(super) type V = usize;

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Op {
    /// What follows, up to [`Op::All`], is item `.0`'s alone: threads past the end of the row
    /// skip it. (Whole warps do: rows are multiples of 32.)
    Only(i64),
    All,
    /// Argument `.0` (after the output) at an index.
    Load(usize, Ix),
    Zero,
    Mul(V, V),
    Add(V, V),
    /// `a * b + c`, rounded once.
    Fma(V, V, V),
    Sigmoid(V),
    Silu(V),
    /// Value times itself added to the running sum of norm `.0`, rounded once.
    Square(usize, V),
    /// Norm `.0`: the block's sum of squares over the row length, plus eps, to the power -1/2.
    Scale(usize, f32),
    StoreF32 {
        arg: Option<usize>,
        at: Ix,
        v: V,
    },
    /// Values of one block of 32 to the Q8_1 block `at` of the output at a byte offset.
    StoreQ8 {
        offset: usize,
        at: Ix,
        v: V,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Program {
    /// Each op with the value it makes (unused for the ones that make none).
    pub code: Vec<(V, Op)>,
    pub norms: usize,
    /// Arguments after the output; the first `written` are also written.
    pub args: usize,
    pub written: usize,
    pub grid: [u32; 3],
    pub block: u32,
    /// Values a row.
    pub k: i64,
    /// The same, which ggml divides by at run time: passed as an argument.
    pub count: f32,
}

type At = [Ix; 4];

pub(super) fn op(t: T) -> ffi::ggml_op {
    // SAFETY: live tensors of the graph being rewritten, here and below.
    unsafe { (*t).op }
}
pub(super) fn src(t: T, i: usize) -> T {
    unsafe { (*t).src[i] }
}
pub(super) fn ne(t: T) -> [i64; 4] {
    unsafe { (*t).ne }
}
fn nb(t: T) -> [usize; 4] {
    unsafe { (*t).nb }
}
pub(super) fn structural(t: T) -> bool {
    matches!(
        op(t),
        ffi::ggml_op_GGML_OP_VIEW
            | ffi::ggml_op_GGML_OP_RESHAPE
            | ffi::ggml_op_GGML_OP_PERMUTE
            | ffi::ggml_op_GGML_OP_TRANSPOSE
    )
}

/// Row-major position of an index in a shape, and back.
fn flat(at: &At, ne: [i64; 4]) -> Ix {
    let mut out = Ix::C(0);
    let mut size = 1;
    for d in 0..4 {
        if ne[d] > 1 {
            out = out.add(&at[d].mul(size));
        }
        size *= ne[d];
    }
    out
}
fn unflat(mut x: Ix, ne: [i64; 4]) -> At {
    let last = (0..4).rev().find(|&d| ne[d] > 1).unwrap_or(0);
    std::array::from_fn(|d| {
        if ne[d] == 1 {
            return Ix::C(0);
        }
        let i = if d == last { x.clone() } else { x.rem(ne[d]) };
        x = x.div(ne[d]);
        i
    })
}

struct Emit<'r> {
    inside: &'r dyn Fn(T) -> bool,
    /// Whether ggml-cuda runs this add in one kernel with the norm and multiply ahead of it,
    /// whose multiply and add then round once.
    contracted: &'r dyn Fn(T) -> bool,
    /// The kernel's arguments after the output: tensors read from memory.
    args: Vec<T>,
    seen: HashMap<(T, At), V>,
    code: Vec<(V, Op)>,
    /// Norm node -> its scale.
    scales: HashMap<T, V>,
}

impl Emit<'_> {
    fn arg(&mut self, t: T) -> usize {
        match self.args.iter().position(|&a| a == t) {
            Some(i) => i,
            None => {
                self.args.push(t);
                self.args.len() - 1
            }
        }
    }

    fn push(&mut self, op: Op) -> V {
        let v = self.code.len();
        self.code.push((v, op));
        v
    }

    /// The value of `t` at an index, through the region's ops down to its inputs.
    fn value(&mut self, t: T, at: At) -> Result<V, String> {
        if let Some(v) = self.seen.get(&(t, at.clone())) {
            return Ok(*v);
        }
        let v = if structural(t) && self.reaches(t) {
            let s = src(t, 0);
            let to = self.through(t, &at)?;
            self.value(s, to)?
        } else if !(self.inside)(t) {
            // SAFETY: as in `op`.
            if unsafe { (*t).type_ } != types::F32 {
                return Err("an input that is not F32".into());
            }
            let (i, x) = (self.arg(t), strided(t, &at));
            self.push(Op::Load(i, x))
        } else {
            self.compute(t, &at)?
        };
        self.seen.insert((t, at), v);
        Ok(v)
    }

    /// Whether a structural op leads to one of the region's nodes.
    fn reaches(&self, mut t: T) -> bool {
        while structural(t) {
            t = src(t, 0);
        }
        (self.inside)(t)
    }

    /// The index in `src[0]` of index `at` of the structural op `t`.
    fn through(&self, t: T, at: &At) -> Result<At, String> {
        let s = src(t, 0);
        if op(t) == ffi::ggml_op_GGML_OP_RESHAPE {
            // Only dimensions of one value more or fewer: the same indices in other places.
            let long = |ne: [i64; 4]| (0..4).filter(|&d| ne[d] > 1).collect::<Vec<_>>();
            let (from, to) = (long(ne(t)), long(ne(s)));
            let same = |f: &[usize], n: [i64; 4]| f.iter().map(|&d| n[d]).collect::<Vec<_>>();
            if same(&from, ne(t)) == same(&to, ne(s)) {
                let mut out: At = std::array::from_fn(|_| Ix::C(0));
                for (f, d) in from.into_iter().zip(to) {
                    out[d] = at[f].clone();
                }
                return Ok(out);
            }
            return Ok(unflat(flat(at, ne(t)), ne(s)));
        }
        // Views, permutes and transposes keep strides: each dimension is one of the source's.
        let mut to: At = std::array::from_fn(|_| Ix::C(0));
        // SAFETY: as in `op`.
        let mut offset = unsafe { (*t).view_offs - (*s).view_offs };
        for d in 0..4 {
            if ne(t)[d] == 1 {
                continue;
            }
            let from = (0..4)
                .find(|&e| nb(s)[e] == nb(t)[d] && ne(s)[e] >= ne(t)[d])
                .ok_or("a view across dimensions")?;
            to[from] = at[d].clone();
        }
        let mut dims: Vec<usize> = (0..4).filter(|&d| ne(s)[d] > 1).collect();
        dims.sort_by_key(|&d| std::cmp::Reverse(nb(s)[d]));
        for d in dims {
            to[d] = to[d].add(&Ix::C((offset / nb(s)[d]) as i64));
            offset %= nb(s)[d];
        }
        if offset != 0 {
            return Err("a view offset inside a value".into());
        }
        Ok(to)
    }

    /// The index in an operand of a multiply or add over `whole`.
    fn broadcast(t: T, at: &At) -> At {
        std::array::from_fn(|d| match ne(t)[d] {
            1 => Ix::C(0),
            _ => at[d].clone(),
        })
    }

    fn compute(&mut self, t: T, at: &At) -> Result<V, String> {
        let (a, b) = (src(t, 0), src(t, 1));
        if matches!(op(t), ffi::ggml_op_GGML_OP_MUL | ffi::ggml_op_GGML_OP_ADD)
            && (ne(a) != ne(t) || (0..4).any(|d| ne(b)[d] != 1 && ne(b)[d] != ne(t)[d]))
        {
            return Err("a repeating operand".into());
        }
        Ok(match op(t) {
            ffi::ggml_op_GGML_OP_RMS_NORM => {
                let scale = *self.scales.get(&t).ok_or("a norm before its scale")?;
                let x = self.value(a, at.clone())?;
                self.push(Op::Mul(scale, x))
            }
            ffi::ggml_op_GGML_OP_MUL => {
                let x = self.value(a, at.clone())?;
                let y = self.value(b, Self::broadcast(b, at))?;
                self.push(Op::Mul(x, y))
            }
            ffi::ggml_op_GGML_OP_ADD => {
                let pair = match (self.contracted)(t) {
                    true if (self.inside)(a) && op(a) == ffi::ggml_op_GGML_OP_MUL => Some((a, b)),
                    true => Some((b, a)),
                    false => None,
                };
                if let Some((m, r)) = pair {
                    let x = self.value(src(m, 0), at.clone())?;
                    let w = self.value(src(m, 1), Self::broadcast(src(m, 1), at))?;
                    let r = self.value(r, Self::broadcast(r, at))?;
                    self.push(Op::Fma(x, w, r))
                } else {
                    let x = self.value(a, at.clone())?;
                    let y = self.value(b, Self::broadcast(b, at))?;
                    self.push(Op::Add(x, y))
                }
            }
            ffi::ggml_op_GGML_OP_UNARY => {
                let x = self.value(a, at.clone())?;
                // SAFETY: as in `op`.
                match unsafe { ffi::ggml_get_unary_op(t) } {
                    ffi::ggml_unary_op_GGML_UNARY_OP_SIGMOID => self.push(Op::Sigmoid(x)),
                    ffi::ggml_unary_op_GGML_UNARY_OP_SILU => self.push(Op::Silu(x)),
                    u => return Err(format!("unary op {u}")),
                }
            }
            ffi::ggml_op_GGML_OP_CPY | ffi::ggml_op_GGML_OP_CONT => {
                let to = if ne(t) == ne(a) {
                    at.clone()
                } else {
                    unflat(flat(at, ne(t)), ne(a))
                };
                self.value(a, to)?
            }
            ffi::ggml_op_GGML_OP_CONCAT => {
                // SAFETY: as in `op`.
                let d = unsafe { (*t).op_params[0] } as usize;
                let Ix::C(i) = at[d] else {
                    return Err("a concat along the main dimension".into());
                };
                let mut to = at.clone();
                if i < ne(a)[d] {
                    self.value(a, to)?
                } else {
                    to[d] = Ix::C(i - ne(a)[d]);
                    self.value(b, to)?
                }
            }
            ffi::ggml_op_GGML_OP_SSM_CONV => {
                // [channel, token, sequence] from [window + token, channel, sequence].
                let Ix::C(token) = at[1] else {
                    return Err("a conv over many tokens".into());
                };
                let mut sum = self.push(Op::Zero);
                for j in 0..ne(b)[0] {
                    let x = self.value(
                        a,
                        [Ix::C(token + j), at[0].clone(), at[2].clone(), Ix::C(0)],
                    )?;
                    let w = self.value(b, [Ix::C(j), at[0].clone(), Ix::C(0), Ix::C(0)])?;
                    sum = self.push(Op::Fma(x, w, sum));
                }
                sum
            }
            o => return Err(format!("op {o}")),
        })
    }
}

/// The place of an index in `t`'s memory, in values.
fn strided(t: T, at: &At) -> Ix {
    let mut x = Ix::C(0);
    for d in 0..4 {
        if ne(t)[d] > 1 {
            x = x.add(&at[d].mul((nb(t)[d] / 4) as i64));
        }
    }
    x
}

/// The norms the value of `t` needs, inner ones first.
fn norms(t: T, inside: &dyn Fn(T) -> bool, out: &mut Vec<T>) {
    if t.is_null() || (!structural(t) && !inside(t)) {
        return;
    }
    let n = if structural(t) { 1 } else { 4 };
    for i in 0..n {
        norms(src(t, i), inside, out);
    }
    if op(t) == ffi::ggml_op_GGML_OP_RMS_NORM && inside(t) && !out.contains(&t) {
        out.push(t);
    }
}

/// `item * a + column * b + c` of an index that has this form.
fn linear(x: &Ix, block: i64) -> Option<(i64, i64, i64)> {
    Some(match x {
        Ix::C(c) => (0, 0, *c),
        Ix::Item(l) => (1, 0, l * block),
        Ix::Col => (0, 1, 0),
        Ix::Add(a, b) => {
            let ((a, b, c), (d, e, f)) = (linear(a, block)?, linear(b, block)?);
            (a + d, b + e, c + f)
        }
        Ix::Mul(a, m) => {
            let (a, b, c) = linear(a, block)?;
            (a * m, b * m, c * m)
        }
        Ix::Div(..) | Ix::Rem(..) => return None,
    })
}

/// Refuses a kernel that writes memory it also reads unless each thread touches values of its
/// own only (a conv state, one channel a thread): then its reads, which all come first, see
/// the old values, as the graph's order has it.
fn separate(code: &[(V, Op)], written: usize) -> Result<(), String> {
    for arg in 0..written {
        let mut steps = None;
        for (_, op) in code {
            let at = match op {
                Op::Load(a, x) if *a == arg => x,
                Op::StoreF32 {
                    arg: Some(a), at, ..
                } if *a == arg => at,
                _ => continue,
            };
            // The items' own blocks do not matter: `c` within one step of the item index.
            let (a, b, c) = linear(at, 0).ok_or("a cache index out of the ordinary")?;
            if a <= 0 || c < 0 || c >= a || *steps.get_or_insert((a, b)) != (a, b) {
                return Err("threads share a cache's values".into());
            }
        }
    }
    Ok(())
}

/// The program of a region: `k` values of the main dimension, `n` columns. `inside` says which
/// nodes the region computes, `into` are the cache tensors `Form::Into` indexes. Returns it and
/// the tensors the node reads (after `into`).
pub(super) fn region(
    outputs: &[Output],
    into: &[T],
    inside: &dyn Fn(T) -> bool,
    k: i64,
    n: i64,
    eps: &dyn Fn(T) -> f32,
    contracted: &dyn Fn(T) -> bool,
) -> Result<(Program, Vec<T>), String> {
    let mut e = Emit {
        inside,
        contracted,
        args: into.to_vec(),
        seen: HashMap::new(),
        code: vec![],
        scales: HashMap::new(),
    };
    let mut order = vec![];
    for o in outputs {
        norms(o.t, inside, &mut order);
    }
    let block = if !order.is_empty() && k >= 1024 {
        1024
    } else {
        256
    };
    let items = match order.is_empty() {
        true => 1,
        false => (k + block - 1) / block,
    };
    if k % 32 != 0 || items > 16 {
        return Err(format!("rows of {k}"));
    }
    // Whether some threads have no value in an item. (A kernel without a norm has one item,
    // a CTA per 256 values: the last CTA may be short.)
    let short = |item: i64| match order.is_empty() {
        true => k % block != 0,
        false => (item + 1) * block > k,
    };
    let column = || if n == 1 { Ix::C(0) } else { Ix::Col };
    let main = |t: T| -> Result<(usize, Option<usize>), String> {
        let d = (0..4).find(|&d| ne(t)[d] == k).ok_or("no main dimension")?;
        let c = (0..4).rev().find(|&c| c != d && ne(t)[c] == n && n > 1);
        Ok((d, c))
    };
    for (i, &norm) in order.iter().enumerate() {
        if ne(norm)[0] != k || ne(norm).iter().product::<i64>() != k * n {
            return Err("a norm over other rows".into());
        }
        let x = src(norm, 0);
        let (_, c) = main(x)?;
        for item in 0..items {
            let mut at: At = std::array::from_fn(|_| Ix::C(0));
            at[0] = Ix::Item(item);
            if let Some(c) = c {
                at[c] = column();
            }
            if short(item) {
                e.push(Op::Only(item));
            }
            let v = e.value(x, at)?;
            e.push(Op::Square(i, v));
            if short(item) {
                e.push(Op::All);
            }
        }
        let s = e.push(Op::Scale(i, eps(norm)));
        e.scales.insert(norm, s);
    }
    let mut stores = vec![];
    for item in 0..items {
        if short(item) {
            e.push(Op::Only(item));
            stores.push(Op::Only(item));
        }
        for o in outputs {
            let (d, c) = main(o.t)?;
            let mut free: Vec<At> = vec![std::array::from_fn(|_| Ix::C(0))];
            for x in 0..4 {
                let m = ne(o.t)[x];
                let choices: Vec<Ix> = if x == d {
                    vec![Ix::Item(item)]
                } else if Some(x) == c {
                    vec![column()]
                } else if m <= 8 {
                    (0..m).map(Ix::C).collect()
                } else {
                    return Err(format!("an output of shape {:?}", ne(o.t)));
                };
                free = free
                    .iter()
                    .flat_map(|at| {
                        choices.iter().map(move |v| {
                            let mut at = at.clone();
                            at[x] = v.clone();
                            at
                        })
                    })
                    .collect();
            }
            for at in free {
                let v = e.value(o.t, at.clone())?;
                stores.push(match o.form {
                    Form::F32 => Op::StoreF32 {
                        arg: None,
                        at: flat(&at, ne(o.t)).add(&Ix::C((o.offset / 4) as i64)),
                        v,
                    },
                    Form::Q8 => Op::StoreQ8 {
                        offset: o.offset,
                        at: Ix::Item(item).div(32).add(&column().mul(k / 32)),
                        v,
                    },
                    Form::Into(p) => {
                        let to = into[p];
                        // (`find` takes a copy only into a tensor of its own shape.)
                        let to_at = at;
                        Op::StoreF32 {
                            arg: Some(p),
                            at: strided(to, &to_at),
                            v,
                        }
                    }
                });
            }
        }
        if short(item) {
            e.push(Op::All);
            stores.push(Op::All);
        }
    }
    // Every store after every load: a cache is read and written by the same thread.
    for s in stores {
        e.push(s);
    }
    if e.args.len() > 9 {
        return Err(format!("{} inputs", e.args.len()));
    }
    separate(&e.code, into.len())?;
    let program = Program {
        norms: order.len(),
        args: e.args.len(),
        written: into.len(),
        grid: match order.is_empty() {
            true => [((k + 255) / 256) as u32, n as u32, 1],
            false => [n as u32, 1, 1],
        },
        block: block as u32,
        k,
        count: k as f32,
        code: e.code,
    };
    let args = e.args.split_off(into.len());
    Ok((program, args))
}
