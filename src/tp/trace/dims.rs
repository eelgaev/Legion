//! What a tensor's dimensions are made of: *factors*. The rows of a query projection are
//! `head width x heads`, those of a DeltaNet's joined projection `queries | keys | values` of
//! `width x heads` each. Ops say which factors of their inputs and outputs are the same thing
//! ([`Dims::unify`]) and which one device must have whole ([`Dims::keep_whole`]); what is left
//! can be cut. The factors are Shardy's, the grouping into classes that must be cut alike is
//! close to TOAST's (see the module docs of [`super`]).

/// A dimension, or a factor or part of one.
pub type Dim = usize;

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    /// Not (yet) known to consist of anything.
    Leaf,
    /// A product of factors, the fastest-varying first.
    Prod(Vec<Dim>),
    /// Parts one after another.
    Sum(Vec<Dim>),
    /// The same as another one.
    Same(Dim),
}

#[derive(Debug, Clone)]
struct Cell {
    size: i64,
    kind: Kind,
    whole: bool,
}

/// All dimensions of a trace.
#[derive(Default, Clone)]
pub struct Dims {
    cells: Vec<Cell>,
}

impl Dims {
    fn push(&mut self, size: i64, kind: Kind) -> Dim {
        self.cells.push(Cell {
            size,
            kind,
            whole: false,
        });
        self.cells.len() - 1
    }

    pub fn fresh(&mut self, size: i64) -> Dim {
        self.push(size, Kind::Leaf)
    }

    /// The product of `of`, the fastest-varying first.
    pub fn prod(&mut self, of: Vec<Dim>) -> Dim {
        match of[..] {
            [one] => one,
            _ => {
                let size = of.iter().map(|&d| self.size(d)).product();
                self.push(size, Kind::Prod(of))
            }
        }
    }

    /// `of` one after another.
    pub fn sum(&mut self, of: Vec<Dim>) -> Dim {
        let size = of.iter().map(|&d| self.size(d)).sum();
        self.push(size, Kind::Sum(of))
    }

    pub fn find(&self, mut d: Dim) -> Dim {
        while let Kind::Same(to) = self.cells[d].kind {
            d = to;
        }
        d
    }

    pub fn size(&self, d: Dim) -> i64 {
        self.cells[d].size
    }

    pub fn kind(&self, d: Dim) -> &Kind {
        &self.cells[self.find(d)].kind
    }

    /// The leaves of `d` larger than 1, the fastest-varying (or first) first.
    pub fn leaves(&self, d: Dim) -> Vec<Dim> {
        let d = self.find(d);
        match &self.cells[d].kind {
            Kind::Prod(of) | Kind::Sum(of) => of.iter().flat_map(|&x| self.leaves(x)).collect(),
            _ if self.cells[d].size == 1 => Vec::new(),
            _ => vec![d],
        }
    }

    /// One device needs all of `d`.
    pub fn keep_whole(&mut self, d: Dim) {
        for l in self.leaves(d) {
            self.cells[l].whole = true;
        }
    }

    pub fn is_whole(&self, leaf: Dim) -> bool {
        self.cells[self.find(leaf)].whole
    }

    /// `d`'s factors, products of products flattened, without those of size 1.
    pub fn factors(&self, d: Dim) -> Vec<Dim> {
        let d = self.find(d);
        match &self.cells[d].kind {
            Kind::Prod(of) => of.iter().flat_map(|&x| self.factors(x)).collect(),
            _ if self.cells[d].size == 1 => Vec::new(),
            _ => vec![d],
        }
    }

    /// Makes the leaf `d` consist of new leaves of `sizes`: factors, or parts one after another.
    fn refine(&mut self, d: Dim, sizes: &[i64], parts: bool) -> Vec<Dim> {
        let of: Vec<Dim> = sizes.iter().map(|&s| self.fresh(s)).collect();
        for &x in &of {
            self.cells[x].whole = self.cells[d].whole;
        }
        self.cells[d].kind = if parts {
            Kind::Sum(of.clone())
        } else {
            Kind::Prod(of.clone())
        };
        of
    }

    /// Index `i` of `a` and index `i` of `b` go to the same devices. Where the two cannot be
    /// matched factor by factor, both stay whole.
    pub fn unify(&mut self, a: Dim, b: Dim) {
        let (a, b) = (self.only(a), self.only(b));
        if a == b {
            return;
        }
        assert_eq!(self.size(a), self.size(b), "dims of different sizes");
        let (ka, kb) = (self.cells[a].kind.clone(), self.cells[b].kind.clone());
        match (ka, kb) {
            _ if self.size(a) == 1 => {}
            (Kind::Leaf, _) if !self.leaves(b).contains(&a) => self.join(a, b),
            (_, Kind::Leaf) if !self.leaves(a).contains(&b) => self.join(b, a),
            (Kind::Sum(x), Kind::Sum(y)) => self.align(x, y, true),
            _ => {
                let (x, y) = (self.factors(a), self.factors(b));
                self.align(x, y, false);
            }
        }
    }

    /// `d`, or its only factor larger than 1.
    fn only(&self, d: Dim) -> Dim {
        match self.factors(d)[..] {
            [one] => one,
            _ => self.find(d),
        }
    }

    /// The leaf `a` is `b`.
    fn join(&mut self, a: Dim, b: Dim) {
        if self.cells[a].whole {
            self.keep_whole(b);
        }
        self.cells[a].kind = Kind::Same(b);
    }

    /// Unifies two lists of factors (or of `parts`) of the same total size from the front,
    /// splitting leaves where the other list has a boundary.
    fn align(&mut self, mut x: Vec<Dim>, mut y: Vec<Dim>, parts: bool) {
        while let (Some(&a), Some(&b)) = (x.first(), y.first()) {
            // A factor another one was found to consist of factors since.
            for (list, d) in [(&mut x, a), (&mut y, b)] {
                match self.kind(d).clone() {
                    Kind::Prod(_) if !parts => drop(list.splice(..1, self.factors(d))),
                    Kind::Sum(of) if parts => drop(list.splice(..1, of)),
                    _ => {}
                }
            }
            let (a, b) = (x[0], y[0]);
            let (sa, sb) = (self.size(a), self.size(b));
            if sa == sb {
                self.unify(a, b);
                x.remove(0);
                y.remove(0);
                continue;
            }
            // Split the larger one so that its first piece matches the smaller one.
            let (big, small, list) = if sa > sb {
                (a, sb, &mut x)
            } else {
                (b, sa, &mut y)
            };
            let big = self.find(big);
            let fits = parts || self.size(big) % small == 0;
            if self.cells[big].kind != Kind::Leaf || !fits {
                for d in x.into_iter().chain(y) {
                    self.keep_whole(d);
                }
                return;
            }
            let size = self.size(big);
            let rest = if parts { size - small } else { size / small };
            let of = self.refine(big, &[small, rest], parts);
            list.splice(..1, of);
        }
    }

    /// Indices `start..start + len` of `d`, as a dim of its own.
    pub fn slice(&mut self, d: Dim, start: i64, len: i64) -> Dim {
        let d = self.find(d);
        let size = self.size(d);
        if len == size {
            return d;
        }
        match self.cells[d].kind.clone() {
            Kind::Leaf => {
                let sizes = [start, len, size - start - len];
                let some: Vec<i64> = sizes.into_iter().filter(|&s| s > 0).collect();
                self.refine(d, &some, true)[usize::from(start > 0)]
            }
            Kind::Sum(parts) => {
                let (mut at, mut out) = (0, Vec::new());
                for p in parts {
                    let n = self.size(p);
                    let (a, b) = (start.max(at), (start + len).min(at + n));
                    if a < b {
                        out.push(self.slice(p, a - at, b - a));
                    }
                    at += n;
                }
                match out[..] {
                    [one] => one,
                    _ => self.sum(out),
                }
            }
            _ => {
                let mut f = self.factors(d);
                let last = f.pop().expect("a product of factors");
                let unit = size / self.size(last);
                if start % unit == 0 && len % unit == 0 {
                    f.push(self.slice(last, start / unit, len / unit));
                    return self.prod(f);
                }
                self.keep_whole(d);
                let out = self.fresh(len);
                self.keep_whole(out);
                out
            }
        }
    }

    /// The dims of a tensor of shape `ne` whose element `i` is at `offset + sum(i * stride)` of
    /// a tensor with dims `base` of strides `base_stride`. Every view, reshape and permutation
    /// is this. A dimension of which the view takes one index only stays whole (all devices
    /// need that index), as does everything where the strides do not nest.
    pub fn view(
        &mut self,
        base: &[Dim; 4],
        base_stride: &[i64; 4],
        ne: &[i64; 4],
        stride: &[i64; 4],
        mut offset: i64,
    ) -> [Dim; 4] {
        // The base's dims, the slowest first, and the first index taken of each.
        let mut order: Vec<usize> = (0..4).filter(|&d| self.size(base[d]) > 1).collect();
        order.sort_by_key(|&d| std::cmp::Reverse((base_stride[d], d)));
        let mut first = [0; 4];
        for &d in &order {
            first[d] = offset / base_stride[d];
            offset %= base_stride[d];
        }
        // Per base dim, the view's pieces of it: (step, count, view dim).
        let mut pieces: [Vec<(i64, i64, usize)>; 4] = Default::default();
        let mut ok = offset == 0;
        for i in (0..4).filter(|&i| ne[i] > 1) {
            let (mut left, mut s) = (ne[i], stride[i]);
            while ok && left > 1 {
                let Some(&d) = order.iter().find(|&&d| base_stride[d] <= s) else {
                    ok = false;
                    break;
                };
                let step = s / base_stride[d];
                let room = self.size(base[d]) / step;
                ok &= s % base_stride[d] == 0;
                if left <= room {
                    pieces[d].push((step, left, i));
                    break;
                }
                // Past the end of `d`, into the next slower dim.
                ok &= room > 0 && step * room == self.size(base[d]) && left % room == 0;
                pieces[d].push((step, room, i));
                left /= room.max(1);
                s = base_stride[d] * self.size(base[d]);
            }
        }
        let mut out: [Vec<(i64, Dim)>; 4] = Default::default();
        for &d in &order {
            pieces[d].sort();
            ok = ok && self.take(base[d], first[d], &pieces[d], base_stride[d], &mut out);
        }
        if !ok {
            base.iter().for_each(|&d| self.keep_whole(d));
        }
        std::array::from_fn(|i| {
            let mut f = std::mem::take(&mut out[i]);
            f.sort_by_key(|x| x.0);
            let f: Vec<Dim> = f.into_iter().map(|x| x.1).collect();
            if ok && !f.is_empty() {
                return self.prod(f);
            }
            let d = self.fresh(ne[i]);
            self.keep_whole(d);
            d
        })
    }

    /// Gives `out` the factors of dim `d` that `pieces` (`(step, count, view dim)`, by step)
    /// take from index `first` on; false where they do not nest.
    fn take(
        &mut self,
        d: Dim,
        first: i64,
        pieces: &[(i64, i64, usize)],
        stride: i64,
        out: &mut [Vec<(i64, Dim)>; 4],
    ) -> bool {
        let Some(last) = pieces.last() else {
            self.keep_whole(d);
            return true;
        };
        // One run of consecutive indices, reshaped.
        let dense = pieces[0].0 == 1 && pieces.windows(2).all(|p| p[0].0 * p[0].1 == p[1].0);
        let total = last.0 * last.1;
        if dense {
            if first + total > self.size(d) {
                return false;
            }
            let run = self.slice(d, first, total);
            let f: Vec<Dim> = pieces.iter().map(|p| self.fresh(p.1)).collect();
            let shape = self.prod(f.clone());
            self.unify(run, shape);
            for (p, f) in pieces.iter().zip(f) {
                out[p.2].push((p.0 * stride, f));
            }
            return true;
        }
        // Some indices of each of the nested runs.
        let mut bounds: Vec<i64> = vec![1];
        bounds.extend(pieces.iter().map(|p| p.0).filter(|&s| s > 1));
        bounds.push(self.size(d));
        if bounds.windows(2).any(|b| b[1] % b[0] != 0) {
            return false;
        }
        let f: Vec<Dim> = (bounds.windows(2).map(|b| b[1] / b[0]))
            .map(|n| self.fresh(n))
            .collect();
        let shape = self.prod(f.clone());
        self.unify(d, shape);
        for (b, &f) in bounds.windows(2).zip(&f) {
            let at = first % b[1] / b[0];
            match pieces.iter().find(|p| p.0 == b[0]) {
                Some(p) if at + p.1 > b[1] / b[0] => return false,
                Some(p) => out[p.2].push((p.0 * stride, self.slice(f, at, p.1))),
                None => self.keep_whole(f),
            }
        }
        true
    }
}
