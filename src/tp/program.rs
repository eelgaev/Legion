//! What a builder says about its graph: parameters, axes and operations.

use std::collections::{BTreeMap, BTreeSet};

use super::codecs::Binding;
use super::proof::{Dims, Linear, Ports};
use crate::gguf::GgufFile;

#[cfg(test)]
mod tests;

/// A parameter, axis, value, state or node, each counted from 0 on its own.
pub type Id = u32;

/// An optional operand that is not there.
pub const NONE: Id = Id::MAX;

pub type Check<T> = Result<T, String>;

/// Where an operation is: the same in the description and in every graph built from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Site {
    /// The target model (0), its MTP head, an assistant or a drafter.
    pub space: u8,
    /// The layer as it is run (a looped layer has a slot per pass).
    pub slot: u32,
    /// The operation's role in the layer.
    pub op: u16,
    /// Counts operations of one role in a layer.
    pub occurrence: u16,
}

impl std::fmt::Display for Site {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Site {
            space,
            slot,
            op,
            occurrence,
        } = self;
        write!(f, "{space}:{slot}:{op}.{occurrence}")
    }
}

/// How the entries of an axis belong to those of another one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Relation {
    /// Can be cut on its own.
    Free,
    /// Entry `i` goes with entry `i`.
    Same(Id),
    /// Entry `i` goes with entry `i / n` (query heads with their key/value head).
    Group(Id, u64),
    /// Entry `i` goes with entry `i % n` (DeltaNet's value heads with their key head).
    Mod(Id, u64),
    /// `n` copies of the axis one after another (a projection for each of `n` steps).
    Repeat(Id, u64),
    /// Never cut.
    Whole,
}

impl Relation {
    fn parent(self) -> Option<Id> {
        match self {
            Relation::Same(p)
            | Relation::Group(p, _)
            | Relation::Mod(p, _)
            | Relation::Repeat(p, _) => Some(p),
            Relation::Free | Relation::Whole => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Axis {
    pub id: Id,
    pub size: u64,
    pub relation: Relation,
}

/// A tensor of a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Param {
    /// The file: the model's own (0), or a head's or drafter's.
    pub file: u32,
    /// Its place among the file's tensors.
    pub tensor: u32,
    pub name: String,
    pub shape: Vec<u64>,
    /// The ggml type.
    pub ty: u32,
    pub offset: u64,
    pub bytes: u64,
}

/// A run of entries of one dimension of a parameter: the product of `axes`, the
/// fastest-varying first, from entry `base` on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    pub param: Id,
    pub dim: u8,
    pub base: u64,
    pub axes: Vec<Id>,
}

/// What an operation does to a state (a cache, a recurrent state, a history).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    Read(Id),
    Write(Id),
    /// The second state is the first one's memory.
    Alias(Id, Id),
    Save(Id),
    Commit(Id),
}

impl Effect {
    /// The states it names.
    fn states(self) -> [Option<Id>; 2] {
        match self {
            Effect::Read(s) | Effect::Write(s) | Effect::Save(s) | Effect::Commit(s) => {
                [Some(s), None]
            }
            Effect::Alias(a, b) => [Some(a), Some(b)],
        }
    }
}

/// What a way of running an operation leaves on a rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    /// Its share of the entries.
    Local,
    /// A partial sum over the axis.
    Project(Id),
    /// Everything.
    Full,
    /// Its share of a state's entries along the axis.
    State(Id),
    /// Everything on the one rank that owns the axis' entry, zeros elsewhere.
    Owner(Id),
}

/// A way of running an operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Variant {
    /// The predicate that says whether a kernel takes it.
    pub name: String,
    /// Variants of one alternative place their results alike.
    pub alternative: u16,
    pub boundary: Boundary,
    /// The kinds of steps it runs in, a bit each.
    pub modes: u32,
    /// Constants the predicate reads (a float as its bits).
    pub attrs: Vec<u64>,
}

/// An operation of a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    pub site: Site,
    /// Values of earlier nodes; [`NONE`] for an optional one that is not there.
    pub inputs: Vec<Id>,
    /// Its own values. A graph input or a constant is a node without inputs.
    pub outputs: Vec<Id>,
    pub parts: Vec<Part>,
    pub effects: Vec<Effect>,
    pub variants: Vec<Variant>,
    /// What its inputs and outputs are made of.
    pub ports: Ports,
}

/// A count in a file's metadata: the entries of `axes` times `unit`. A rank's model has one
/// number there, so everything that reads it is cut alike or not at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dim {
    pub file: u32,
    pub key: String,
    /// The place in an array, for a count per layer.
    pub element: Option<usize>,
    pub axes: Vec<Id>,
    pub unit: u64,
}

/// A model as its builder describes it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Program {
    pub params: Vec<Param>,
    pub axes: Vec<Axis>,
    pub nodes: Vec<Node>,
    pub dims: Vec<Dim>,
    /// Query axis to KV axis and head width, one entry per attention layer.
    pub attention: BTreeMap<Id, (Id, u64)>,
    /// Tensors that go with another one.
    pub companions: Vec<Binding>,
    /// Inputs of computed checkpoint weights, by parameter.
    pub sources: BTreeMap<Id, std::sync::Arc<crate::gguf::SourceRecipe>>,
    /// Metadata a reader would work out from a count that is cut, by file and key: written out.
    pub facts: Vec<(u32, String, u64)>,
}

/// A description being written.
pub struct Describe<'a> {
    pub file: &'a GgufFile,
    pub space: u8,
    pub graph: Program,
    pub(crate) steer: bool,
    pub(crate) separate_head: bool,
    index: BTreeMap<String, u32>,
    names: BTreeMap<(u32, u32), Id>,
    sites: BTreeSet<Site>,
    /// The dims of every value.
    values: Vec<Dims>,
}

impl<'a> Describe<'a> {
    pub fn new(file: &'a GgufFile, space: u8) -> Self {
        let mut d = Describe {
            file,
            space,
            graph: Program::default(),
            steer: false,
            separate_head: false,
            index: BTreeMap::new(),
            names: BTreeMap::new(),
            sites: BTreeSet::new(),
            values: Vec::new(),
        };
        d.read(file);
        d
    }

    /// Goes on with another file (a head's), in space `space`.
    pub fn next_file(&mut self, file: &'a GgufFile, space: u8) {
        (self.file, self.space) = (file, space);
        self.read(file);
    }

    fn read(&mut self, file: &GgufFile) {
        let names = file.tensors().into_iter().map(|t| t.name).zip(0..);
        self.index = names.collect();
    }

    /// The parameter `name` of the current file, which is file `file` of the model. A tensor
    /// described twice (tied weights, a looped layer) is one parameter.
    pub fn param(&mut self, file: u32, name: &str) -> Check<Id> {
        let missing = || format!("no tensor {name}");
        let tensor = *self.index.get(name).ok_or_else(missing)?;
        if let Some(&id) = self.names.get(&(file, tensor)) {
            return Ok(id);
        }
        let t = self.file.tensor(name).ok_or_else(missing)?;
        let id = next(self.graph.params.len(), "parameters")?;
        if self.file.checkpoint().is_some() {
            use crate::gguf::{FileRange, Recipe, SourceRecipe};
            let recipe = match self.file.recipe(name) {
                None => Some(SourceRecipe::Ranges(vec![FileRange {
                    file: t.file_index,
                    offset: t.offset,
                    len: t.size,
                }])),
                Some(Recipe::Gather(parts)) => Some(SourceRecipe::Ranges(parts.clone())),
                Some(Recipe::Computed(_)) => self.file.source_recipe(name).cloned(),
            };
            if let Some(recipe) = recipe {
                self.graph.sources.insert(id, std::sync::Arc::new(recipe));
            }
        }
        self.graph.params.push(Param {
            file,
            tensor,
            name: t.name.clone(),
            shape: t.shape.clone(),
            ty: t.ggml_type,
            offset: t.offset,
            bytes: t.size,
        });
        self.names.insert((file, tensor), id);
        Ok(id)
    }

    /// [`Self::param`] for a tensor a model may not have.
    pub fn optional(&mut self, file: u32, name: &str) -> Check<Option<Id>> {
        match self.index.contains_key(name) {
            true => self.param(file, name).map(Some),
            false => Ok(None),
        }
    }

    /// An axis of `size` entries.
    pub fn axis(&mut self, size: u64, relation: Relation) -> Check<Id> {
        let id = next(self.graph.axes.len(), "axes")?;
        let axis = Axis { id, size, relation };
        check_axis(&self.graph.axes, &axis)?;
        self.graph.axes.push(axis);
        Ok(id)
    }

    /// A new value with dims `dims`, for a node's outputs.
    pub fn value(&mut self, dims: Dims) -> Check<Id> {
        let id = next(self.values.len(), "values")?;
        self.values.push(dims);
        Ok(id)
    }

    /// The dims of value `v` (of [`NONE`]: none).
    pub fn dims(&self, v: Id) -> Dims {
        self.values.get(v as usize).cloned().unwrap_or_default()
    }

    /// A graph input or a constant with dims of `sizes`, whole on every rank.
    pub fn leaf(&mut self, site: Site, sizes: &[u64]) -> Check<Id> {
        let dims = (sizes.iter())
            .map(|&n| Ok(vec![vec![self.axis(n, Relation::Whole)?]]))
            .collect::<Check<Dims>>()?;
        self.node(site, &[], dims, vec![], vec![])
    }

    /// Adds `node`; returns its place.
    pub fn push(&mut self, node: Node) -> Check<Id> {
        let id = next(self.graph.nodes.len(), "nodes")?;
        if !self.sites.insert(node.site) {
            return Err(format!("{}: described twice", node.site));
        }
        self.graph.nodes.push(node);
        Ok(id)
    }

    /// An operation that needs all of `args` and `params` and gives all of its one output,
    /// which is returned and has the dims of the first of `args`: a norm, a residual add.
    pub fn whole(
        &mut self,
        site: Site,
        args: &[Id],
        params: &[Id],
        effects: Vec<Effect>,
    ) -> Check<Id> {
        let mut parts = Vec::new();
        for &param in params.iter().filter(|&&p| p != NONE) {
            let shape = self.graph.params[param as usize].shape.clone();
            for (dim, size) in (0..).zip(shape) {
                let axes = vec![self.axis(size, Relation::Whole)?];
                parts.push(Part {
                    param,
                    dim,
                    base: 0,
                    axes,
                });
            }
        }
        let dims = args.first().map(|&a| self.dims(a)).unwrap_or_default();
        self.node(site, args, dims, parts, effects)
    }

    /// Adds a node that reads all of `args` and makes all of a value with dims `dims`.
    pub fn node(
        &mut self,
        site: Site,
        args: &[Id],
        dims: Dims,
        parts: Vec<Part>,
        effects: Vec<Effect>,
    ) -> Check<Id> {
        let ports = Ports {
            inputs: args.iter().map(|&a| self.dims(a)).collect(),
            outputs: vec![dims.clone()],
            linear: Linear::No,
            full: true,
            ..Ports::default()
        };
        let out = self.value(dims)?;
        self.push(Node {
            site,
            inputs: args.to_vec(),
            outputs: vec![out],
            parts,
            effects,
            variants: vec![Variant::full()],
            ports,
        })?;
        Ok(out)
    }

    /// The finished description, checked ([`Program::check`]).
    pub fn finish(self) -> Check<Program> {
        self.graph.check()?;
        Ok(self.graph)
    }
}

impl Variant {
    /// The operation run whole on every rank, in every kind of step.
    pub fn full() -> Self {
        Variant {
            name: "full".into(),
            alternative: 0,
            boundary: Boundary::Full,
            modes: u32::MAX,
            attrs: Vec::new(),
        }
    }
}

fn next(len: usize, what: &str) -> Check<Id> {
    (Id::try_from(len).ok())
        .filter(|&i| i != NONE)
        .ok_or_else(|| format!("too many {what}"))
}

/// Whether `axis` fits what it is related to, an earlier one of `axes`.
fn check_axis(axes: &[Axis], axis: &Axis) -> Check<()> {
    let Axis { id, size, relation } = *axis;
    let bad = |why: String| Err(format!("axis {id} of {size}: {why}"));
    if size == 0 {
        return bad("no entries".into());
    }
    let Some(p) = relation.parent() else {
        return Ok(());
    };
    let Some(parent) = axes[..axes.len().min(id as usize)].get(p as usize) else {
        return bad(format!("related to axis {p}, which is not before it"));
    };
    let of = parent.size;
    let want = match relation {
        Relation::Group(_, n) | Relation::Repeat(_, n) => of.checked_mul(n),
        Relation::Mod(_, n) if n != of => return bad(format!("modulo {n} of axis {p} of {of}")),
        // Any whole number of tiles.
        Relation::Mod(..) => (size % of == 0).then_some(size),
        _ => Some(of),
    };
    if want != Some(size) {
        return bad(format!("{relation:?} of {of} entries"));
    }
    Ok(())
}

impl Program {
    /// Whether the description holds together: every axis fits its parent; every node reads
    /// values that are there before it, writes values of its own, has a site of its own and a
    /// way to run; the parts of a parameter's dimension cover it once; states that share memory
    /// were known before.
    pub fn check(&self) -> Check<()> {
        for (i, a) in self.axes.iter().enumerate() {
            if a.id as usize != i {
                return Err(format!("axis {} in place {i}", a.id));
            }
            check_axis(&self.axes, a)?;
        }
        for (&q, &(kv, width)) in &self.attention {
            let query = self.axes.get(q as usize).ok_or("no query axis")?;
            let key = self.axes.get(kv as usize).ok_or("no KV axis")?;
            let valid = match query.relation {
                Relation::Group(parent, _) => parent == kv && key.relation == Relation::Free,
                Relation::Free => key.size == 1 && key.relation == Relation::Whole,
                _ => false,
            };
            if !valid || width == 0 {
                return Err(format!(
                    "invalid attention axes {q} and {kv}, width {width}"
                ));
            }
        }
        let (mut sites, mut made, mut states) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for n in &self.nodes {
            let bad = |why: String| Err(format!("{}: {why}", n.site));
            if !sites.insert(n.site) {
                return bad("described twice".into());
            }
            if let Some(v) = (n.inputs.iter()).find(|v| **v != NONE && !made.contains(*v)) {
                return bad(format!("reads value {v} before it is made"));
            }
            if n.outputs.is_empty() && n.effects.is_empty() {
                return bad("neither a value nor an effect".into());
            }
            if let Some(v) = n.outputs.iter().find(|&&v| v == NONE || !made.insert(v)) {
                return bad(format!("makes value {v}, which is not its own"));
            }
            let ports = (n.ports.inputs.len(), n.ports.outputs.len());
            if ports != (n.inputs.len(), n.outputs.len()) {
                return bad(format!("dims of {ports:?} inputs and outputs"));
            }
            if n.variants.is_empty() {
                return bad("no way to run it".into());
            }
            for e in &n.effects {
                if let Effect::Alias(of, s) = *e
                    && (of == s || !states.contains(&of))
                {
                    return bad(format!(
                        "state {s} shares the memory of {of}, unknown or itself"
                    ));
                }
                states.extend(e.states().into_iter().flatten());
            }
            self.check_parts(n).or_else(bad)?;
        }
        Ok(())
    }

    /// The entries of `part`.
    pub fn len(&self, part: &Part) -> Check<u64> {
        part.axes.iter().try_fold(1u64, |n, &a| {
            let a = self.axes.get(a as usize);
            let a = a.ok_or_else(|| format!("no axis {:?}", part.axes))?;
            n.checked_mul(a.size)
                .ok_or_else(|| "too many entries".into())
        })
    }

    fn check_parts(&self, n: &Node) -> Check<()> {
        let mut dims: BTreeMap<(Id, u8), Vec<(u64, u64)>> = BTreeMap::new();
        for p in &n.parts {
            dims.entry((p.param, p.dim))
                .or_default()
                .push((p.base, self.len(p)?));
        }
        for ((param, dim), mut parts) in dims {
            let p = self.params.get(param as usize);
            let p = p.ok_or_else(|| format!("no parameter {param}"))?;
            // A vector read as a matrix of one column has dims of 1 past its own.
            let size = p.shape.get(dim as usize).copied().unwrap_or(1);
            parts.sort_unstable();
            let mut at = 0u64;
            for (base, len) in parts {
                if base != at {
                    return Err(format!("{} dim {dim}: a part at {base}, not {at}", p.name));
                }
                at = base.checked_add(len).ok_or("too many entries")?;
            }
            if at != size {
                return Err(format!("{} dim {dim}: {at} of {size} described", p.name));
            }
        }
        Ok(())
    }
}
