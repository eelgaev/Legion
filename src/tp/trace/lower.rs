//! A traced graph as a [`Program`]: every op a node, every leaf of the dims an axis. What
//! proves and searches the cuts a builder describes then does the same for the cuts its real
//! graph allows.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::dims::{Dim, Kind};
use super::record::Trace;
use super::rules::{Derived, Flow};
use crate::tp::program::{self, Axis, Id, Node, Param, Part, Program, Relation, Site, Variant};
use crate::tp::proof::{Dims, Held, Maps, Place, Ports, follow};

/// A trace, what the rules say of it, and that as a program whose nodes are the trace's.
pub struct Model {
    pub flows: Vec<Flow>,
    pub program: Program,
    /// Per node and piece, its dims in axes.
    pub dims: Vec<Vec<Dims>>,
    /// The dims of the parameters that are an index ([`Flow::params`]).
    pub indices: Vec<Vec<Vec<Vec<Id>>>>,
    /// The parameter of every weight's node.
    pub params: BTreeMap<usize, Id>,
}

/// A cut of a traced model.
pub struct Split<'a> {
    pub model: &'a Model,
    pub held: Held<'a>,
    pub ranks: usize,
    pub places: Vec<Place>,
    /// Nodes that are summed as soon as they are computed.
    pub sums: BTreeSet<usize>,
}

impl<'a> Split<'a> {
    pub fn new(model: &'a Model, maps: &'a Maps) -> program::Check<Self> {
        let (places, joins) = follow(&model.program, maps)?;
        let held = Held::new(&model.program.axes, maps)?;
        Ok(Split {
            model,
            ranks: held.ranks,
            held,
            places,
            sums: joins.iter().map(|j| j.producer as usize).collect(),
        })
    }

    /// The indices of the dim made of `segments` that rank `r` holds, in order.
    pub fn kept(&self, segments: &[Vec<Id>], r: usize) -> Vec<i64> {
        let runs = self.held.dim(segments, r);
        let all = runs.iter().flat_map(|x| x.at..x.at + x.len);
        all.map(|i| i as i64).collect()
    }
}

/// Numbers the leaves of the dims.
struct Axes {
    d: Derived,
    axes: Vec<Axis>,
    ids: HashMap<Dim, Id>,
    /// Query heads: the leaves of the heads per key/value head and of the latter, and the axis
    /// of both.
    heads: HashMap<(Dim, Dim), Id>,
}

impl Axes {
    fn axis(&mut self, size: i64, relation: Relation) -> Id {
        let id = self.axes.len() as Id;
        let size = size as u64;
        self.axes.push(Axis { id, size, relation });
        id
    }

    fn leaf(&mut self, l: Dim) -> Id {
        if let Some(&id) = self.ids.get(&l) {
            return id;
        }
        let relation = match self.d.dims.is_whole(l) {
            true => Relation::Whole,
            false => Relation::Free,
        };
        let id = self.axis(self.d.dims.size(l), relation);
        self.ids.insert(l, id);
        id
    }

    /// Keeps whole what a list of segments cannot say: parts of a dim inside a slower factor.
    fn plain(&mut self, d: Dim) {
        let kind = self.d.dims.kind(d).clone();
        if let Kind::Prod(of) = &kind
            && let Some((_, faster)) = of.split_last()
        {
            for &f in faster {
                if self.segmented(f) {
                    self.d.dims.keep_whole(f);
                }
            }
        }
        if let Kind::Prod(of) | Kind::Sum(of) = kind {
            of.into_iter().for_each(|x| self.plain(x));
        }
    }

    fn segmented(&self, d: Dim) -> bool {
        match self.d.dims.kind(d) {
            Kind::Sum(_) => true,
            Kind::Prod(of) => of.iter().any(|&x| self.segmented(x)),
            _ => false,
        }
    }

    fn segments(&mut self, d: Dim) -> Vec<Vec<Id>> {
        let d = self.d.dims.find(d);
        if self.d.dims.size(d) == 1 {
            return vec![vec![]];
        }
        match self.d.dims.kind(d).clone() {
            Kind::Sum(of) => of.into_iter().flat_map(|x| self.segments(x)).collect(),
            Kind::Prod(_) => {
                let of = self.d.dims.factors(d);
                let mut out: Vec<Vec<Id>> = vec![vec![]];
                let mut i = 0;
                while i < of.len() {
                    let pair = (of.get(i + 1)).and_then(|&k| self.heads.get(&(of[i], k)).copied());
                    let next = match pair {
                        Some(q) => vec![vec![q]],
                        // Its parts are whole (`plain`): one axis for all of it.
                        None if i + 1 < of.len() && self.segmented(of[i]) => {
                            vec![vec![self.whole(of[i])]]
                        }
                        None => self.segments(of[i]),
                    };
                    i += 1 + usize::from(pair.is_some());
                    out = (next.iter())
                        .flat_map(|n| out.iter().map(move |o| [&o[..], &n[..]].concat()))
                        .collect();
                }
                out
            }
            _ => vec![vec![self.leaf(d)]],
        }
    }

    fn whole(&mut self, d: Dim) -> Id {
        let id = self.axis(self.d.dims.size(d), Relation::Whole);
        *self.ids.entry(d).or_insert(id)
    }
}

/// `t` as a program. `weights`: the leaves that are tensors of a file, each with its file and
/// its place in it.
pub fn lower(t: &Trace, d: Derived, weights: &BTreeMap<usize, (u32, u32)>) -> Model {
    let flows = d.flows.clone();
    let mut a = Axes {
        d,
        axes: vec![],
        ids: HashMap::new(),
        heads: HashMap::new(),
    };
    let every = flows.iter().flat_map(|f| {
        let out = f.out.iter().flat_map(|p| p.dims);
        let rest = f.sums.iter().chain(&f.picks).copied();
        out.chain(rest).chain(f.params.iter().map(|p| p.1))
    });
    every.for_each(|x| a.plain(x));
    for h in a.d.heads.clone() {
        let g = &a.d.dims;
        if let ([per], [kv]) = (&g.leaves(h.per)[..], &g.leaves(h.kv)[..])
            && !g.is_whole(*per)
            && !g.is_whole(*kv)
            && !a.heads.contains_key(&(*per, *kv))
        {
            let (per, kv, n) = (*per, *kv, g.size(*per));
            let size = n * g.size(kv);
            let parent = a.leaf(kv);
            let q = a.axis(size, Relation::Group(parent, n as u64));
            a.heads.insert((per, kv), q);
            // On its own it is not cut.
            a.d.dims.keep_whole(per);
        }
    }
    let mut m = Model {
        program: Program::default(),
        dims: Vec::new(),
        indices: Vec::new(),
        params: BTreeMap::new(),
        flows,
    };
    let mut values: Vec<Vec<Id>> = Vec::new();
    let mut made = 0;
    for (i, n) in t.nodes.iter().enumerate() {
        let f = m.flows[i].clone();
        let dims: Vec<Dims> = (f.out.iter())
            .map(|p| p.dims.iter().map(|&x| a.segments(x)).collect())
            .collect();
        let sums = f.sums.iter().map(|&x| a.segments(x)).collect();
        // Picked stacks are cut along one axis or not at all.
        let picks = f
            .picks
            .iter()
            .flat_map(|&x| a.segments(x))
            .flatten()
            .collect();
        let indices = f.params.iter().map(|p| a.segments(p.1)).collect();
        m.indices.push(indices);
        let real = dims.len() - usize::from(f.scratch);
        let outputs: Vec<Id> = (made..).take(real).collect();
        made += real as Id;
        // A view reads the piece it starts in; no other op reads one with several.
        let read = |&s: &usize| {
            let k = match values[s].len() {
                1 => 0,
                _ => super::rules::piece_of(t, n, s, &m.flows[s].out),
            };
            (values[s][k], m.dims[s][k].clone())
        };
        let (inputs, ports) = n.src.iter().flatten().map(read).unzip();
        let mut parts = Vec::new();
        if let Some(&(file, tensor)) = weights.get(&i) {
            let param = m.program.params.len() as Id;
            m.params.insert(i, param);
            m.program.params.push(Param {
                file,
                tensor,
                name: n.name.clone(),
                shape: n.ne.map(|x| x as u64).to_vec(),
                ty: n.ty,
                offset: 0,
                bytes: t.leaves[&i].len() as u64,
            });
            for (dim, segments) in (0..).zip(&dims[0]) {
                let mut base = 0;
                for axes in segments {
                    let size = |&x: &Id| a.axes[x as usize].size;
                    let len: u64 = axes.iter().map(size).product();
                    parts.push(Part {
                        param,
                        dim,
                        base,
                        axes: axes.clone(),
                    });
                    base += len;
                }
            }
        }
        m.program.nodes.push(Node {
            site: Site {
                space: 0,
                slot: i as u32,
                op: 0,
                occurrence: 0,
            },
            inputs,
            outputs: outputs.clone(),
            parts,
            effects: vec![],
            variants: vec![Variant::full()],
            ports: Ports {
                inputs: ports,
                outputs: dims[..real].to_vec(),
                sums,
                picks,
                linear: f.linear,
                keeps_zeros: f.keeps_zeros,
                full: false,
            },
        });
        values.push(outputs);
        m.dims.push(dims);
    }
    m.program.axes = a.axes;
    m.program.dims = counts(&m.program);
    m
}

/// Layers of one shape have one count of heads or rows in a model's metadata. A graph does not
/// say so: axes that are in the same places of weights of the same shapes are taken to be one
/// count.
fn counts(p: &Program) -> Vec<program::Dim> {
    let mut places: BTreeMap<Id, BTreeSet<(&[u64], u8, u64)>> = BTreeMap::new();
    for part in p.nodes.iter().flat_map(|n| &n.parts) {
        let mut stride = 1;
        for &a in &part.axes {
            let place = (&p.params[part.param as usize].shape[..], part.dim, stride);
            places.entry(a).or_default().insert(place);
            stride *= p.axes[a as usize].size;
        }
    }
    let one = |(&a, s): (&Id, &BTreeSet<(&[u64], u8, u64)>)| program::Dim {
        file: 0,
        key: format!("{} at {s:?}", p.axes[a as usize].size),
        element: None,
        axes: vec![a],
        unit: 1,
    };
    let cut = |a: &Id| p.axes[*a as usize].relation != Relation::Whole;
    places.iter().filter(|x| cut(x.0)).map(one).collect()
}
