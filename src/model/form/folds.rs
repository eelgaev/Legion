//! Numbers a form computes from weights alone (`folds`): once, when the model loads.

use super::parts::Num;

/// One step: `op` of `args`, to `shape`.
#[derive(Debug, Clone, PartialEq)]
pub struct Fold {
    pub op: Op,
    pub args: Vec<Arg>,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Arg {
    /// Numbers, seen as a table of this shape.
    Num(Num, Vec<usize>),
    One(f32),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Above,
    /// The second where the first is not zero, else the third.
    Where,
    Neg,
    Abs,
    Exp,
    Log1p,
    Sqrt,
    Sigmoid,
    Tanh,
    /// No less than the first, no more than the second.
    Clamp(f32, f32),
    /// Over these dims.
    Sum(Vec<usize>),
    /// The numbers from here on, as many as the result has.
    From(usize),
    /// The rows from this number on; the last one again for each that is missing.
    Held(usize),
}

impl Op {
    /// How many arguments it takes.
    pub fn takes(&self) -> usize {
        match self {
            Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Above => 2,
            Op::Where => 3,
            _ => 1,
        }
    }

    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "add" => Op::Add,
            "sub" => Op::Sub,
            "mul" => Op::Mul,
            "div" => Op::Div,
            "gt" => Op::Above,
            "where" => Op::Where,
            "neg" => Op::Neg,
            "abs" => Op::Abs,
            "exp" => Op::Exp,
            "log1p" => Op::Log1p,
            "sqrt" => Op::Sqrt,
            "sigmoid" => Op::Sigmoid,
            "tanh" => Op::Tanh,
            _ => return None,
        })
    }
}

/// A table: its shape, and its numbers row by row.
pub type Table = (Vec<usize>, Vec<f32>);

/// The shape of what `op` makes of tables of these shapes; `None` if they don't fit together.
pub fn shape(op: &Op, args: &[Vec<usize>]) -> Option<Vec<usize>> {
    match op {
        Op::Sum(dims) => {
            let keep = |(i, d): (usize, &usize)| (!dims.contains(&i)).then_some(*d);
            Some(args[0].iter().enumerate().filter_map(keep).collect())
        }
        Op::From(_) | Op::Held(_) => None,
        _ => args.iter().try_fold(Vec::new(), |a, b| together(&a, b)),
    }
}

/// The shape two tables have together, dims of one repeated, aligned at the last.
fn together(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let n = a.len().max(b.len());
    let dim = |s: &[usize], i: usize| (i + s.len()).checked_sub(n).map_or(1, |i| s[i]);
    (0..n)
        .map(|i| match (dim(a, i), dim(b, i)) {
            (x, y) if x == y || y == 1 => Some(x),
            (1, y) => Some(y),
            _ => None,
        })
        .collect()
}

/// `t` with its dims of one repeated to `shape`.
fn spread(t: &Table, shape: &[usize]) -> Vec<f32> {
    let skip = shape.len() - t.0.len();
    let n: usize = shape.iter().product();
    (0..n)
        .map(|at| {
            let (mut rest, mut step, mut from) = (at, 1, 0);
            for i in (0..shape.len()).rev() {
                let here = rest % shape[i];
                rest /= shape[i];
                if i >= skip {
                    let d = t.0[i - skip];
                    from += if d == 1 { 0 } else { here * step };
                    step *= d;
                }
            }
            t.1[from]
        })
        .collect()
}

/// `op` of `args`, whose shapes [`shape`] found to fit; `to`: the shape the form states.
pub fn compute(op: &Op, args: &[Table], to: &[usize]) -> Vec<f32> {
    let one = |f: &dyn Fn(f32) -> f32| args[0].1.iter().map(|&x| f(x)).collect::<Vec<_>>();
    let all = || {
        let shapes: Vec<Vec<usize>> = args.iter().map(|a| a.0.clone()).collect();
        let s = shape(op, &shapes).expect("checked when the form was read");
        args.iter().map(|a| spread(a, &s)).collect::<Vec<_>>()
    };
    let two = |f: &dyn Fn(f32, f32) -> f32| {
        let x = all();
        x[0].iter().zip(&x[1]).map(|(&a, &b)| f(a, b)).collect()
    };
    match op {
        Op::Add => two(&|a, b| a + b),
        Op::Sub => two(&|a, b| a - b),
        Op::Mul => two(&|a, b| a * b),
        Op::Div => two(&|a, b| a / b),
        Op::Above => two(&|a, b| f32::from(a > b)),
        Op::Where => {
            let x = all();
            (0..x[0].len())
                .map(|i| if x[0][i] != 0.0 { x[1][i] } else { x[2][i] })
                .collect()
        }
        Op::Neg => one(&|x| -x),
        Op::Abs => one(&f32::abs),
        Op::Exp => one(&f32::exp),
        Op::Log1p => one(&f32::ln_1p),
        Op::Sqrt => one(&f32::sqrt),
        Op::Sigmoid => one(&|x| 1.0 / (1.0 + (-x).exp())),
        Op::Tanh => one(&f32::tanh),
        &Op::Clamp(low, high) => one(&|x| x.clamp(low, high)),
        Op::Sum(dims) => {
            let (from, x) = &args[0];
            let mut out = vec![0f64; to.iter().product::<usize>().max(1)];
            for (at, &x) in x.iter().enumerate() {
                let (mut rest, mut step, mut put) = (at, 1, 0);
                for i in (0..from.len()).rev() {
                    let here = rest % from[i];
                    rest /= from[i];
                    if !dims.contains(&i) {
                        put += here * step;
                        step *= from[i];
                    }
                }
                out[put] += f64::from(x);
            }
            out.into_iter().map(|x| x as f32).collect()
        }
        Op::From(at) => args[0].1[*at..*at + to.iter().product::<usize>()].to_vec(),
        Op::Held(at) => {
            let (own, n) = (&args[0].1[*at..], to.iter().product());
            let row = &own[own.len() - to[to.len() - 1]..];
            let all = own.iter().chain(row.iter().cycle());
            all.copied().take(n).collect()
        }
    }
}
