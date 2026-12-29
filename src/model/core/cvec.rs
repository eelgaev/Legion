//! Control vectors (activation steering): per-layer directions from a small GGUF, applied to
//! what each sub-layer writes to the residual stream while the weights stay as they are
//! (`legion serve --control-vector`, #1435).
//!
//! The file format is llama.cpp's (`general.architecture = controlvector`, F32 tensors
//! `direction.<L>`; `--control-vector*`, MIT), with `L` the 0-based block whose output the
//! direction applies to (llama.cpp's own numbering: it names the output of block `L`, and never
//! writes a `direction.0`, which this reader takes). Beyond llama.cpp's rank-1 `[n_embd]`, a
//! layer may hold `r` directions, `[n_embd, r]` (ggml order: each direction contiguous).
//!
//! Two modes ([`Mode`]):
//!
//! - **add**: `h += c · v` (representation engineering, llama.cpp's meaning), rank 1 only;
//! - **project**: `h -= c · Σ αᵢ (h · uᵢ) uᵢ`, `uᵢ` the unit direction and `αᵢ` the stored
//!   vector's norm: directional ablation (Arditi et al. 2024, arXiv:2406.11717) applied
//!   where a block writes, as XeStrata's `block-project` does. The directions of a layer must be orthogonal, so the sum is a
//!   projection.
//!
//! `c` is the file's scale (`FILE:SCALE`) times the sequence's own ([`Executor::set_steer`]), a value
//! per token in an input of the step ([`Inputs::steer`]): sequences with different settings
//! share a batch, and a token with `c = 0` passes through bit for bit. A step in which no
//! sequence is steered has neither the input nor the op: its graph is the one of a model
//! without a vector.
//!
//! An architecture opts in ([`Arch::control_vectors`]) and calls [`Pass::sublayer_out`] on each
//! sub-layer's output before writing it, or [`Pass::added`] on the residual right after, where one
//! kernel norms and adds the output.
//!
//! Under tensor parallelism with one executor per rank (`--tp-per-gpu`, `--tp-rank`) every rank
//! loads the whole vector ([`Model::control_vector_id`]: checked at the hello), rank 0 sends each
//! sequence's factor with the step ([`crate::node::WireSeq::steer`]) and both build the same steered
//! graph. All an architecture does is call [`Pass::sublayer_out`] on the *summed* output, after
//! [`Model::tp_sum`]: `add` on each rank's part would count once per rank. Both ranks then steer
//! the same bits the same way. Where a rank sums its share of the tokens only (`--tp-seq-par`,
//! `--tp-prefill tokens`), [`Pass::sublayer_split`] takes that share's factors. Steered steps leave out what adds and
//! norms inside the exchange, and `--tp-overlap`.
//!
//! With `--control-vector-override` the change is made to the weights at load instead ([`weights`]).
//!
//! [`Executor::set_steer`]: super::Executor::set_steer
//! [`Inputs::steer`]: super::Inputs::steer
//! [`Arch::control_vectors`]: super::Arch::control_vectors
//! [`Pass::sublayer_out`]: super::Pass::sublayer_out
//! [`Pass::added`]: super::Pass::added

use std::collections::BTreeMap;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use super::{Hparams, Model, Pass};
use crate::ggml::{BufferType, Context, ExternalOp, Tensor, ffi, types};
use crate::gguf::GgufFile;

#[cfg(feature = "cuda")]
use std::os::raw::c_void;

pub mod weights;

#[cfg(test)]
mod tests;

/// The file's `general.architecture`.
pub const ARCH: &str = "controlvector";

/// Most directions a layer may hold (`MAX_RANK` in src/cuda/cvec.cu).
pub const MAX_RANK: usize = 16;

/// Largest |cosine| between two directions of a layer that still count as orthogonal.
const ORTHOGONAL: f64 = 1e-3;

/// What a direction does to a sub-layer's output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// `h += c · v`.
    Add,
    /// `h -= c · Σ αᵢ (h · uᵢ) uᵢ`.
    Project,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Add => "add",
            Mode::Project => "project",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "add" => Some(Mode::Add),
            "project" => Some(Mode::Project),
            _ => None,
        }
    }
}

/// How `legion serve` applies a control vector file.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    pub path: PathBuf,
    /// Strength of the whole file (`FILE:SCALE`).
    pub scale: f32,
    /// First and last layer (inclusive) it applies to; `None`: every layer it has.
    pub layers: Option<(usize, usize)>,
    /// In place of the file's `controlvector.mode_hint`.
    pub mode: Option<Mode>,
    /// Requests that do not say are steered.
    pub default_on: bool,
    /// Applied to the weights at load, for every request ([`weights`]).
    pub override_weights: bool,
}

/// One layer's directions as the op reads them, `[n_embd, rank]`.
#[derive(Debug, Clone, PartialEq)]
struct Directions {
    rank: usize,
    /// `add`: the vector. `project`: `√α · u` per direction, so that `(h · v) v` is
    /// `α (h · u) u`.
    values: Vec<f32>,
}

/// A control vector file, checked against a model.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlVector {
    pub mode: Mode,
    pub scale: f32,
    pub default_on: bool,
    n_embd: usize,
    layers: BTreeMap<usize, Directions>,
}

impl ControlVector {
    /// Reads `o.path` for the model of `hp` (`general.architecture` `model_arch`).
    pub fn open(o: &Options, hp: &Hparams, model_arch: &str) -> Result<Self, String> {
        let g = GgufFile::open(&o.path).map_err(|e| e.to_string())?;
        Self::from_gguf(&g, o, hp, model_arch)
            .map_err(|e| format!("control vector {}: {e}", o.path.display()))
    }

    fn from_gguf(g: &GgufFile, o: &Options, hp: &Hparams, model: &str) -> Result<Self, String> {
        if !hp.arch.control_vectors() {
            return Err(hp.arch.no_control_vectors());
        }
        match g.architecture().as_deref() {
            Some(ARCH) => {}
            a => {
                return Err(format!(
                    "general.architecture is {}, not {ARCH}",
                    a.unwrap_or("missing")
                ));
            }
        }
        if !o.scale.is_finite() {
            return Err(format!("scale {} is not finite", o.scale));
        }
        if let Some(hint) = g.get_str("controlvector.model_hint")
            && hint != model
        {
            return Err(format!("made for {hint}, the model is {model}"));
        }
        // The count llama.cpp's generator writes is the vectors', other tools' the model's: only
        // one past the model's says the file is for another model.
        if let Some(n) = g.get_u64("controlvector.layer_count")
            && n > hp.n_layer as u64
        {
            return Err(format!("made for {n} layers, the model has {}", hp.n_layer));
        }
        // Several directions meant for different phases of a reply: which applies when is not
        // in the file, and applying them all is a guess.
        if g.get("decensor.modes").is_some() {
            return Err(
                "its directions are per reply phase (decensor.modes) and the file does not say \
                 how they combine: not supported; store the directions to apply as \
                 direction.<L> without that key"
                    .into(),
            );
        }
        let hint = match g.get_str("controlvector.mode_hint") {
            Some(s) => Some(
                Mode::parse(&s)
                    .ok_or_else(|| format!("mode_hint {s:?} is neither add nor project"))?,
            ),
            None => None,
        };
        let mode = o.mode.or(hint).unwrap_or(Mode::Add);
        if let Some((a, b)) = o.layers
            && (a > b || b >= hp.n_layer)
        {
            return Err(format!(
                "layer range {a}-{b}: the model's layers are 0-{}",
                hp.n_layer - 1
            ));
        }
        let n_embd = hp.n_embd as usize;
        let mut layers = BTreeMap::new();
        if g.tensors().iter().any(|t| t.file_index > 0) {
            return Err("split over several GGUF files; a control vector is one file".into());
        }
        let file = std::fs::File::open(g.path()).map_err(|e| e.to_string())?;
        for t in g.tensors() {
            let il = t
                .name
                .strip_prefix("direction.")
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(|| format!("unexpected tensor {}", t.name))?;
            if il >= hp.n_layer {
                return Err(format!(
                    "{}: the model's layers are 0-{}",
                    t.name,
                    hp.n_layer - 1
                ));
            }
            if t.ggml_type != types::F32 {
                return Err(format!("{}: {}, not F32", t.name, t.type_name()));
            }
            let rank = match t.shape[..] {
                [e] if e == n_embd as u64 => 1,
                [e, r, ref rest @ ..] if e == n_embd as u64 && rest.iter().all(|&x| x == 1) => {
                    r as usize
                }
                _ => {
                    return Err(format!(
                        "{}: shape {:?}, the model needs [{n_embd}] or [{n_embd}, rank]",
                        t.name, t.shape
                    ));
                }
            };
            if rank == 0 || rank > MAX_RANK {
                return Err(format!("{}: rank {rank}, at most {MAX_RANK}", t.name));
            }
            let mut bytes = vec![0u8; n_embd * rank * 4];
            file.read_exact_at(&mut bytes, t.offset)
                .map_err(|e| format!("{}: {e}", t.name))?;
            let mut values: Vec<f32> = (bytes.as_chunks::<4>().0.iter())
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            if values.iter().any(|v| !v.is_finite()) {
                return Err(format!("{}: not finite", t.name));
            }
            match mode {
                Mode::Add if rank > 1 => {
                    return Err(format!(
                        "{}: rank {rank}; add mode takes one direction a layer",
                        t.name
                    ));
                }
                Mode::Add => {}
                Mode::Project => {
                    to_projector(&mut values, n_embd).map_err(|e| format!("{}: {e}", t.name))?
                }
            }
            if o.layers.is_none_or(|(a, b)| (a..=b).contains(&il)) {
                layers.insert(il, Directions { rank, values });
            }
        }
        if layers.is_empty() {
            return Err("no direction.<L> tensor for the layers asked for".into());
        }
        Ok(Self {
            mode,
            scale: o.scale,
            default_on: o.default_on,
            n_embd,
            layers,
        })
    }

    /// The layers it applies to, ascending.
    pub fn layers(&self) -> impl Iterator<Item = usize> + '_ {
        self.layers.keys().copied()
    }

    /// The largest rank of a layer.
    pub fn rank(&self) -> usize {
        self.layers.values().map(|d| d.rank).max().unwrap_or(0)
    }

    /// Everything but the scale that decides what the vector does, as bytes for a hash: the
    /// mode and each applied layer's directions.
    pub fn identity(&self, mut feed: impl FnMut(&[u8])) {
        feed(self.mode.name().as_bytes());
        for (il, d) in &self.layers {
            feed(&(*il as u64).to_le_bytes());
            feed(&(d.rank as u64).to_le_bytes());
            for v in &d.values {
                feed(&v.to_le_bytes());
            }
        }
    }
}

/// A `project` layer's directions as the op reads them ([`Directions::values`]); an error if one
/// is zero or two are not orthogonal.
fn to_projector(values: &mut [f32], n_embd: usize) -> Result<(), String> {
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum()
    };
    let rows: Vec<&[f32]> = values.chunks_exact(n_embd).collect();
    let norms: Vec<f64> = rows.iter().map(|r| dot(r, r).sqrt()).collect();
    if let Some(i) = norms.iter().position(|&n| n == 0.0) {
        return Err(format!("direction {i} is zero"));
    }
    for i in 0..rows.len() {
        for j in 0..i {
            let cos = dot(rows[i], rows[j]) / (norms[i] * norms[j]);
            if cos.abs() > ORTHOGONAL {
                return Err(format!(
                    "directions {j} and {i} are not orthogonal (cosine {cos:.4}): not a projection"
                ));
            }
        }
    }
    // α = |v|, u = v / α, so √α · u = v / √α.
    for (row, n) in values.chunks_exact_mut(n_embd).zip(&norms) {
        for v in row {
            *v = (f64::from(*v) / n.sqrt()) as f32;
        }
    }
    Ok(())
}

/// A [`ControlVector`]'s tensors beside a model's weights.
pub(crate) struct Loaded {
    mode: Mode,
    /// [`Model::control_vector_id`].
    id: u64,
    /// One context per buffer type, tensors named `cvec.<L>`.
    ctxs: Vec<Context>,
}

impl Loaded {
    fn layer(&self, il: usize) -> Option<Tensor<'_>> {
        let name = format!("cvec.{il}");
        self.ctxs.iter().find_map(|c| c.tensor(&name))
    }
}

impl Model {
    /// Loads `v` next to the layers it applies to (each in its layer's norm weight's buffer
    /// type); `None` drops the vector. Graphs built from now on read it in the steps that steer.
    pub fn set_control_vector(
        &mut self,
        v: Option<&ControlVector>,
    ) -> Result<(), super::ModelError> {
        self.cvec = None;
        let Some(v) = v else { return Ok(()) };
        type Rows<'v> = Vec<(usize, &'v Directions)>;
        let mut by_buft: Vec<(BufferType, Rows<'_>)> = Vec::new();
        for (&il, d) in &v.layers {
            // A small weight every layer has where the layer runs.
            let w = ["attn_norm.weight", "hc_attn_up.weight", "attn_norm.bias"]
                .iter()
                .find_map(|name| self.lw(il, name).ok())
                .or_else(|| {
                    let names = self.hp.arch.weights_at(il);
                    names.iter().find_map(|name| self.w(name).ok())
                })
                .map_or_else(|| self.w("output_norm.weight"), Ok)?;
            // SAFETY: a loaded weight's buffer; reads its type.
            let buft = unsafe {
                std::ptr::NonNull::new(ffi::ggml_backend_buffer_get_type((*w.raw()).buffer))
                    .map(BufferType)
            }
            .ok_or_else(|| super::ModelError::Tensor(format!("blk.{il}.attn_norm.weight")))?;
            match by_buft.iter_mut().find(|(b, _)| b.0 == buft.0) {
                Some((_, rows)) => rows.push((il, d)),
                None => by_buft.push((buft, vec![(il, d)])),
            }
        }
        let mut ctxs = Vec::new();
        for (buft, rows) in by_buft {
            let ctx = Context::new(rows.len(), 0);
            for (il, d) in &rows {
                ctx.new_tensor(types::F32, &[v.n_embd as i64, d.rank as i64])
                    .named(&format!("cvec.{il}"));
            }
            ctx.alloc_tensors(buft)?;
            for (il, d) in &rows {
                ctx.tensor(&format!("cvec.{il}"))
                    .expect("created above")
                    .set_f32(&d.values);
            }
            ctx.index_names();
            ctxs.push(ctx);
        }
        // FNV-1a, to tell files apart (the caches' keys use SHA-256); never 0.
        let mut id = 0xcbf2_9ce4_8422_2325u64;
        v.identity(|b| {
            for &b in b {
                id = (id ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
        });
        self.cvec = Some(Loaded {
            mode: v.mode,
            id: id.max(1),
            ctxs,
        });
        Ok(())
    }

    /// What the loaded control vector does ([`ControlVector::identity`]; its scale is part of
    /// each sequence's factor) as a number the ranks compare; 0 without one.
    pub fn control_vector_id(&self) -> u64 {
        self.cvec.as_ref().map_or(0, |v| v.id)
    }

    /// Whether a control vector is loaded ([`Self::set_control_vector`]).
    pub fn has_control_vector(&self) -> bool {
        self.cvec.is_some()
    }
}

impl<'a> Pass<'a> {
    /// The directions layer `il`'s sub-layer outputs are steered by in this step, if they are.
    fn steering(&self, m: &'a Model, il: usize) -> Option<(Tensor<'a>, Tensor<'a>, Mode)> {
        let (coef, v) = (self.steer?, m.cvec.as_ref()?);
        Some((v.layer(il)?, coef, v.mode))
    }

    /// Whether a sub-layer's output is needed on its own, before the residual add: the step
    /// steers, or its outputs are recorded ([`Model::prompt_writes`]).
    pub(crate) fn needs_write(&self) -> bool {
        self.steer.is_some() || self.tap.last.is_some()
    }

    /// [`Self::sublayer_out`] of `out` added to `residual`, for stacks with one residual stream.
    /// The plain `add` in a step that neither steers nor records.
    pub(crate) fn add_write(
        &self,
        m: &'a Model,
        il: usize,
        sub: &str,
        out: Tensor<'a>,
        residual: Tensor<'a>,
    ) -> Tensor<'a> {
        if !self.needs_write() {
            return self.ctx.add(out, residual);
        }
        let x = self.ctx.add(self.sublayer_out(m, il, sub, out), residual);
        if self.tap.last.is_some() && sub == "ffn" {
            self.tap.sublayer("resid", il, x);
        }
        x
    }

    /// What sub-layer `sub` (`attn`, `ffn`) of layer `il` writes to the residual stream: `out`
    /// (`[n_embd, n]`), steered by the model's control vector in a step that steers and a layer
    /// the vector has. Under tensor parallelism the ranks' sum, not one rank's part of it.
    pub(crate) fn sublayer_out(
        &self,
        m: &'a Model,
        il: usize,
        sub: &str,
        out: Tensor<'a>,
    ) -> Tensor<'a> {
        let out = self.steered(m, il, out);
        self.tap.sublayer(sub, il, out);
        out
    }

    /// [`Self::sublayer_out`] where `out` holds the step's output rows `rows` only.
    pub(crate) fn sublayer_rows(
        &self,
        m: &'a Model,
        il: usize,
        sub: &str,
        out: Tensor<'a>,
        rows: Option<Tensor<'a>>,
    ) -> Tensor<'a> {
        if rows.is_none() || self.steering(m, il).is_none() {
            return self.sublayer_out(m, il, sub, out);
        }
        self.steered_rows(m, il, out, rows)
    }

    /// The factors `coef` of the rows `rows` only.
    fn coef_of(&self, coef: Tensor<'a>, rows: Option<Tensor<'a>>) -> Tensor<'a> {
        let ctx = self.ctx;
        let Some(rows) = rows else { return coef };
        let coef = ctx.get_rows(ctx.reshape_2d(coef, 1, coef.ne()[0]), rows);
        ctx.reshape_1d(coef, coef.ne()[1])
    }

    /// [`Self::steered`] where `out` may hold the step's output rows `rows` only.
    pub(crate) fn steered_rows(
        &self,
        m: &'a Model,
        il: usize,
        out: Tensor<'a>,
        rows: Option<Tensor<'a>>,
    ) -> Tensor<'a> {
        match (self.steering(m, il), rows) {
            (Some((dirs, coef, mode)), Some(_)) => {
                apply(self.ctx, out, dirs, self.coef_of(coef, rows), mode, None)
            }
            _ => self.steered(m, il, out),
        }
    }

    /// [`Self::sublayer_out`] where `out` holds one rank's share of the step's tokens only:
    /// rank `r` of `n`'s with `Some((r, n))` ([`crate::tp_net::seq_par::share`]).
    pub(crate) fn sublayer_split(
        &self,
        m: &'a Model,
        il: usize,
        sub: &str,
        out: Tensor<'a>,
        share: Option<(usize, usize)>,
    ) -> Tensor<'a> {
        let (Some((rank, ranks)), Some((dirs, coef, mode))) = (share, self.steering(m, il)) else {
            return self.sublayer_out(m, il, sub, out);
        };
        let (a, n) = crate::tp_net::seq_par::share(self.n as usize, rank, ranks);
        let coef = self.ctx.view_1d(coef, n as i64, a * coef.nb()[0]);
        apply(self.ctx, out, dirs, coef, mode, None)
    }

    /// In a recording, [`Self::sublayer_out`]; every other pass of an architecture that calls it
    /// steers after the residual sum ([`Self::added`]).
    pub(crate) fn recorded(
        &self,
        m: &'a Model,
        il: usize,
        sub: &str,
        out: Tensor<'a>,
    ) -> Tensor<'a> {
        if self.tap.last.is_some() {
            self.sublayer_out(m, il, sub, out)
        } else {
            out
        }
    }

    /// [`Self::sublayer_out`] of an output recordings do not list.
    pub(crate) fn steered(&self, m: &'a Model, il: usize, out: Tensor<'a>) -> Tensor<'a> {
        match self.steering(m, il) {
            Some((dirs, coef, mode)) => {
                // (Some sub-layers give their rows per sequence, `[n_embd, tokens, sequences]`.)
                let [e, n, seqs, _] = out.ne();
                let out = match (seqs, out.is_contiguous()) {
                    (1, _) => out,
                    (_, true) => self.ctx.reshape_2d(out, e, n * seqs),
                    (_, false) => self.ctx.cont_2d(out, e, n * seqs),
                };
                apply(self.ctx, out, dirs, coef, mode, None)
            }
            None => out,
        }
    }

    /// Whether [`Self::added`] changes layer `il`'s residual: its reader then comes after it, not
    /// in the kernel that makes the sum.
    pub(crate) fn steers(&self, m: &'a Model, il: usize) -> bool {
        self.steering(m, il).is_some()
    }

    /// [`Self::sublayer_out`] for an architecture whose sub-layer output `out` is added to the
    /// residual `x` in one kernel with its norm: from the sum `r = x + out` (`[n_embd, n]`, read
    /// by nothing else yet), the residual with the steered output. `out` is taken as `r - x`, so
    /// the kernel stays and unsteered rows keep their bits. A recording reads the output itself
    /// ([`Tap::last`]) and steers it before the sum instead.
    ///
    /// [`Tap::last`]: super::Tap
    pub(crate) fn added(
        &self,
        m: &'a Model,
        il: usize,
        x: Tensor<'a>,
        r: Tensor<'a>,
    ) -> Tensor<'a> {
        self.added_rows(m, il, x, r, None)
    }

    /// [`Self::added`] where `x` and `r` may hold the step's output rows `rows` only.
    pub(crate) fn added_rows(
        &self,
        m: &'a Model,
        il: usize,
        x: Tensor<'a>,
        r: Tensor<'a>,
        rows: Option<Tensor<'a>>,
    ) -> Tensor<'a> {
        match self.steering(m, il).filter(|_| self.tap.last.is_none()) {
            Some((dirs, coef, mode)) => {
                let coef = self.coef_of(coef, rows);
                apply(self.ctx, r, dirs, coef, mode, Some(x))
            }
            None => r,
        }
    }
}

static CVEC: ExternalOp = ExternalOp {
    name: "cvec",
    cpu: cpu_cvec,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_cvec),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// `x` (F32 `[e, n]`, contiguous columns) with `dirs` (F32 `[e, r]`) applied to every column `t`
/// by `mode` with factor `coef[t]` (F32 `[n]`), in place: columns with factor 0 are not touched.
/// In place so that the step's other tensors keep the memory they have in the plain step: where
/// buffers overlap decides which chains ggml-cuda fuses, and with it the rounding of every row
/// ([`super::stable_fusions`]). Only for an `x` nothing else reads. With `base` (`x`'s shape) the
/// column a projection is taken of is `x - base`, the change still made to `x`.
pub(crate) fn apply<'a>(
    ctx: &'a Context,
    x: Tensor<'a>,
    dirs: Tensor<'a>,
    coef: Tensor<'a>,
    mode: Mode,
    base: Option<Tensor<'a>>,
) -> Tensor<'a> {
    let [e, n, n2, n3] = x.ne();
    assert!(
        x.ty() == types::F32 && n2 * n3 == 1 && x.nb()[0] == 4,
        "cvec: an F32 [e, n] input"
    );
    assert!(
        dirs.ne()[0] == e && dirs.ne()[1] <= MAX_RANK as i64 && coef.ne()[0] == n,
        "cvec: operands"
    );
    let mut args = vec![dirs, coef];
    // Adding a vector does not read the output.
    if let Some(b) = base.filter(|_| mode == Mode::Project) {
        assert!(
            b.ty() == types::F32 && b.ne() == x.ne() && b.nb()[0] == 4,
            "cvec: the base is not of the output's shape"
        );
        args.push(b);
    }
    ctx.external_inplace(&CVEC, x, &args, &[i32::from(mode == Mode::Project)])
}

unsafe fn cpu_cvec(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `apply`, host tensors; the threads write disjoint columns.
    unsafe {
        let (x, dirs, coef) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let project = crate::ggml::external_params(dst)[0] != 0;
        let (e, n, r) = (x.ne[0] as usize, x.ne[1] as usize, dirs.ne[1] as usize);
        let v = std::slice::from_raw_parts(dirs.data as *const f32, e * r);
        let mut h = vec![0f32; e];
        for t in (ith..n).step_by(nth) {
            let c = *(coef.data as *const f32).add(t);
            if c == 0.0 {
                continue;
            }
            let out = std::slice::from_raw_parts_mut(
                (dst.data as *mut u8).add(t * dst.nb[1]) as *mut f32,
                e,
            );
            h.copy_from_slice(out);
            if let Some(b) = dst.src[3].as_ref() {
                let row = (b.data as *const u8).add(t * b.nb[1]) as *const f32;
                for (h, b) in h.iter_mut().zip(std::slice::from_raw_parts(row, e)) {
                    *h -= b;
                }
            }
            for v in v.chunks_exact(e) {
                let f = if project {
                    -c * h.iter().zip(v).map(|(a, b)| a * b).sum::<f32>()
                } else {
                    c
                };
                for (o, v) in out.iter_mut().zip(v) {
                    *o += f * v;
                }
            }
        }
    }
}

/// `legion_cvec` (`src/cuda/cvec.cu`).
#[cfg(feature = "cuda")]
#[repr(C)]
struct Args {
    x: *mut f32,
    dirs: *const f32,
    coef: *const f32,
    base: *const f32,
    x_ld: i64,
    base_ld: i64,
    e: i32,
    r: i32,
    project: i32,
}

/// `dim3`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Dim3 {
    x: u32,
    y: u32,
    z: u32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    static legion_cvec_kernel: *const c_void;
    fn cudaLaunchKernel(
        func: *const c_void,
        grid: Dim3,
        block: Dim3,
        args: *mut *mut c_void,
        shared: usize,
        stream: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "cuda")]
unsafe fn cuda_cvec(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `apply`, device tensors of the stream's device.
    unsafe {
        let (x, dirs, coef) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let base = dst.src[3].as_ref();
        let mut a = Args {
            x: dst.data as *mut f32,
            dirs: dirs.data as *const f32,
            coef: coef.data as *const f32,
            base: base.map_or(std::ptr::null(), |b| b.data as *const f32),
            x_ld: x.nb[1] as i64 / 4,
            base_ld: base.map_or(0, |b| b.nb[1] as i64 / 4),
            e: x.ne[0] as i32,
            r: dirs.ne[1] as i32,
            project: crate::ggml::external_params(dst)[0],
        };
        let mut args = [(&raw mut a).cast::<c_void>()];
        let grid = Dim3 {
            x: x.ne[1] as u32,
            y: 1,
            z: 1,
        };
        let block = Dim3 { x: 512, y: 1, z: 1 };
        match cudaLaunchKernel(
            legion_cvec_kernel,
            grid,
            block,
            args.as_mut_ptr(),
            0,
            stream,
        ) {
            0 => Ok(()),
            e => Err(format!("cvec: CUDA error {e}")),
        }
    }
}

/// `FILE` or `FILE:SCALE` (`--control-vector`): the scale is what follows the last colon when
/// that is a number.
pub fn parse_spec(s: &str) -> (PathBuf, f32) {
    match s.rsplit_once(':') {
        Some((p, n)) if !p.is_empty() && n.parse::<f32>().is_ok() => {
            (Path::new(p).to_path_buf(), n.parse().expect("checked"))
        }
        _ => (Path::new(s).to_path_buf(), 1.0),
    }
}
