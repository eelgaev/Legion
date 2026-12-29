//! `--dense-fp8` (#1183): decode and verify steps read the FP8 copies of a Qwen3.8-Flash-Next
//! checkpoint's dense projections ([`crate::hf::dense_fp8`]) in place of their BF16 weights.
//!
//! [`super::Model::w`] gives the copy's codes for the weight's name, and its row scales for
//! the weight's `.scale` (which a BF16 weight has none of), while the graph of a step without
//! prompt rows and of at most [`STEP_MAX_TOKENS`] tokens is built ([`DenseTwins::step`]).
//! Every path that reads a weight by name then sees an FP8 weight with a per-row scale, as for
//! a channel-wise FP8 checkpoint: the BF16 paths step aside and the FP8 matmul's W8A16 route
//! runs it ([`super::linear::Linear::mul_mat`]). Steps with prompt rows (any length, alone or
//! batched with decode rows, which then read BF16 too: a weight is one matrix per graph), larger
//! steps and everything outside a graph build read the BF16 weights, so they keep every kernel,
//! joined run and fusion they take without the flag. Without copies in the file nothing
//! changes.
//!
//! Prompt rows: a group of more than one token per sequence that is not a verify group
//! ([`prompt_rows`]). A prompt chunk of one token per sequence has a decode step's shape, whose
//! graph it shares (graphs are reused by shape), and reads the copies.
//!
//! `--dense-fp8-prompt` ([`DenseTwins::set_prompt`]): prompt steps read the copies too, as
//! W8A8 GEMMs on E4M3 tensor cores with per-token activation scales (twice BF16's rate on a
//! GB10). The activations' codes come from BF16 rows the step's ops write already where it has
//! them ([`super::linear::Linear::mul_mat`]), and a joined run's copies, stored back to back
//! ([`dense_fp8::RUNS`]), are one GEMM as the BF16 run is ([`Runs`]). The BF16 weights then
//! stay out of the load ([`dense_fp8::left_out`]), and every read of them by name, in a graph
//! build or not, gives the copy ([`DenseTwins::from_gguf`]): the graphs are the ones
//! the flag builds with the originals loaded, which no step read.
//!
//! The copies of the output head (`--head-fp8`) and of the hyper-connection mixers (`--hc-fp8`)
//! are read in the steps that read the projections' ([`DenseTwins::reads_copies`]). In a file
//! with those copies and none of the projections' every step reads them, prompt steps too: their
//! BF16 weights are in no joined run and no fusion of a prompt step, so nothing is lost there,
//! and a token's logits do not depend on whether a prompt shares its step.

use std::cell::Cell;
use std::collections::HashMap;

use crate::ggml::{Context, Tensor, types};
use crate::gguf::GgufFile;
use crate::hf::dense_fp8;

/// The largest steps that read the copies: decode and verify steps (16 sequences of 4 tokens),
/// [`super::linear::NVFP4_A4_MIN_N`], the size up to which FP8 matmuls without a static input
/// scale take 16-bit activations.
pub(crate) const STEP_MAX_TOKENS: i64 = super::linear::NVFP4_A4_MIN_N;

/// Whether graphs being built read the FP8 copies ([`Self::step`]).
#[derive(Debug, Default)]
pub(crate) struct DenseTwins {
    /// The file has copies ([`dense_fp8::KEY`]).
    on: bool,
    /// Per weight with a copy, and per name its row scales would have, the copy's tensor.
    names: HashMap<String, String>,
    /// Prompt steps read the copies too ([`Self::set_prompt`]).
    prompt: bool,
    /// The weights with copies were left out of the load (`--dense-fp8-prompt`,
    /// [`dense_fp8::left_out`]): every read gives the copy, in a graph build or not.
    bare: bool,
    /// The file has copies of the output head or the mixers and none of the projections
    /// (`--head-fp8` or `--hc-fp8` without `--dense-fp8`): every step reads them.
    alone: bool,
    /// The copies are `--dense-int8`'s, which steps of up to 16 tokens read.
    int8: bool,
    /// A graph of a step that reads the copies is being built.
    active: Cell<bool>,
}

impl DenseTwins {
    /// The state for a model loaded from `g`, whose weights `loaded` tells by name: bare (every
    /// read gives the copy) when `g` lists weights with copies and none of them loaded
    /// ([`originals_left_out`]).
    pub(crate) fn from_gguf(g: &GgufFile, loaded: impl Fn(&str) -> bool) -> Self {
        let on = g.get(dense_fp8::KEY).is_some();
        let listed = dense_fp8::listed(g);
        let mixer = |t: &crate::gguf::TensorInfo| t.name.ends_with("_up.fp8.weight");
        let has_head = g
            .tensor(&dense_fp8::copy_names(dense_fp8::HEAD).0)
            .is_some();
        Self {
            on,
            prompt: false,
            int8: g.get(dense_fp8::INT8_KEY).is_some(),
            alone: !on && (has_head || g.tensors().iter().any(mixer)),
            bare: on && originals_left_out(&listed, loaded),
            names: listed.iter().flat_map(|n| copy_entries(n)).collect(),
            active: Cell::new(false),
        }
    }

    /// Sets whether graphs built from now on read the copies in prompt steps too
    /// (`--dense-fp8-prompt`); whether they do (the file has copies).
    pub(crate) fn set_prompt(&mut self, on: bool) -> bool {
        self.prompt = on && !self.int8;
        self.on && self.prompt
    }

    /// Which steps read the copies, which every rank of tensor parallelism over machines must
    /// agree on (#1183): 0 none (no copies), 1 decode and verify steps ([`takes_step`]), 3
    /// prompt steps too ([`Self::set_prompt`]).
    pub(crate) fn mode(&self) -> u32 {
        match (self.on, self.prompt) {
            (false, _) => 0,
            (true, false) => 1,
            (true, true) => 3,
        }
    }

    /// While the guard lives, weights of a step of `n` tokens, with prompt rows or not
    /// ([`prompt_rows`]): the copies where the file has them and the step is a decode or verify
    /// step that [`takes_step`], or any step under [`Self::set_prompt`]; with copies of the head
    /// or the mixers only, any step. The guard puts back the previous state.
    pub(crate) fn step(&self, n: i64, prompt_rows: bool) -> StepGuard<'_> {
        let dense =
            self.on && (self.prompt || (!prompt_rows && takes_step(n) && self.takes_int8(n)));
        let prev = self.active.replace(self.alone || dense);
        StepGuard {
            active: &self.active,
            prev,
        }
    }

    /// Whether the copies' matmul takes `n` tokens: int8 ones' up to its limit.
    fn takes_int8(&self, n: i64) -> bool {
        !self.int8 || n <= crate::model::dense_i8::MAX_TOKENS
    }

    /// Whether the graph being built reads the copies ([`Self::step`]): the steps whose head
    /// reads the output head's copy (`--head-fp8`, [`super::Model::head_twin`]) and whose mixers
    /// read theirs (`--hc-fp8`, [`super::Model::mixer_twin`]). Not [`Self::from_gguf`]'s bare
    /// state, which concerns the projections only.
    pub(crate) fn reads_copies(&self) -> bool {
        self.active.get()
    }

    /// The tensor to read for `name` now: its copy's ([`copy_entries`]) in the graph of a step
    /// that reads them, or always where the originals were left out ([`Self::from_gguf`]), else
    /// `None` (the tensor itself). A name the file has no copy of (the MTP layer's) is then
    /// looked up as itself.
    pub(crate) fn copy_of(&self, name: &str) -> Option<String> {
        if !(self.on && self.active.get() || self.bare) {
            return None;
        }
        self.names.get(name).cloned()
    }
}

/// Restores [`DenseTwins`]' state when a graph build ends ([`DenseTwins::step`]).
pub(crate) struct StepGuard<'a> {
    active: &'a Cell<bool>,
    prev: bool,
}

impl Drop for StepGuard<'_> {
    fn drop(&mut self) {
        self.active.set(self.prev);
    }
}

/// The copies of [`dense_fp8::RUNS`]' runs read as one matrix by `--dense-fp8-prompt`'s prompt
/// steps: per layer and run, a tensor placed over the members' codes (I8 `[k, sum(m)]`, named
/// as the first member's codes with a `+`) and one over their row scales (F32 `[sum(m)]`), as
/// [`super::joined`] reads the BF16 runs. Nothing is copied.
pub(crate) struct Runs {
    ctx: Context,
    /// How many runs are joined.
    runs: usize,
}

/// The address of `t`'s bytes.
fn addr(t: Tensor<'_>) -> usize {
    // SAFETY: a live tensor; reads a field.
    unsafe { (*t.raw()).data as usize }
}

/// Whether `ts` (two or more, in storage order) lie back to back in device memory (`host`: host
/// memory too, for tests), each of type `ty`, contiguous, 2-D (codes, with one row length) or
/// 1-D (scales).
fn adjacent(ts: &[Tensor<'_>], ty: crate::ggml::ffi::ggml_type, codes: bool, host: bool) -> bool {
    let fits = |t: &Tensor<'_>| {
        let shape = if codes {
            t.ne()[0] == ts[0].ne()[0]
        } else {
            t.ne()[1] == 1
        };
        t.ty() == ty
            && t.is_contiguous()
            && (host || !t.is_host())
            && !t.is_meta()
            && t.ne()[2..] == [1, 1]
            && shape
    };
    ts.len() >= 2
        && ts.iter().all(fits)
        && ts
            .windows(2)
            .all(|w| addr(w[0]) + w[0].nbytes() == addr(w[1]))
}

impl Runs {
    /// Joins every one of `layers`' [`dense_fp8::RUNS`] runs whose copies `get` finds back to
    /// back in GPU memory (`host`: host memory too, for tests), codes and scales each; `None`
    /// if none.
    pub(crate) fn build<'w>(
        layers: usize,
        get: impl Fn(&str) -> Option<Tensor<'w>>,
        host: bool,
    ) -> Option<Self> {
        let mut found: Vec<(Vec<Tensor<'w>>, Vec<Tensor<'w>>)> = Vec::new();
        for il in 0..layers {
            for run in dense_fp8::RUNS {
                let names: Vec<(String, String)> = run
                    .iter()
                    .map(|p| dense_fp8::copy_names(&format!("blk.{il}.{p}.weight")))
                    .collect();
                let codes: Option<Vec<_>> = names.iter().map(|n| get(&n.0)).collect();
                let scales: Option<Vec<_>> = names.iter().map(|n| get(&n.1)).collect();
                let (Some(codes), Some(scales)) = (codes, scales) else {
                    continue;
                };
                if adjacent(&codes, types::I8, true, host)
                    && adjacent(&scales, types::F32, false, host)
                {
                    found.push((codes, scales));
                }
            }
        }
        if found.is_empty() {
            return None;
        }
        let ctx = Context::new(2 * found.len(), 0);
        let mut runs = 0;
        for (codes, scales) in found {
            let rows: i64 = codes.iter().map(|t| t.ne()[1]).sum();
            let c = ctx
                .new_tensor(types::I8, &[codes[0].ne()[0], rows])
                .named(&joined_name(&codes[0].name()));
            let s = ctx
                .new_tensor(types::F32, &[rows])
                .named(&joined_name(&scales[0].name()));
            // SAFETY: weights, which graphs only read, and live: the model drops the joined
            // tensors before its weights.
            if unsafe { c.place_over(&codes) && s.place_over(&scales) } {
                runs += 1;
            }
        }
        ctx.index_names();
        (runs > 0).then_some(Self { ctx, runs })
    }

    /// How many runs are joined.
    pub(crate) fn len(&self) -> usize {
        self.runs
    }

    /// The joined codes and scales of the run whose members' copies are `codes` and `scales`
    /// (in storage order), if they are the very tensors the joined ones were placed over.
    pub(crate) fn get(
        &self,
        codes: &[Tensor<'_>],
        scales: &[Tensor<'_>],
    ) -> Option<(Tensor<'_>, Tensor<'_>)> {
        let joined = |ts: &[Tensor<'_>]| {
            let j = self.ctx.tensor(&joined_name(&ts.first()?.name()))?;
            let same = addr(j) == addr(ts[0])
                && ts.len() >= 2
                && ts
                    .windows(2)
                    .all(|w| addr(w[0]) + w[0].nbytes() == addr(w[1]))
                && j.nbytes() == ts.iter().map(|t| t.nbytes()).sum::<usize>();
            same.then_some(j)
        };
        Some((joined(codes)?, joined(scales)?))
    }
}

/// The name of the tensor joining a run that starts with `first`.
fn joined_name(first: &str) -> String {
    format!("{first}+")
}

/// Whether a step of groups of `(tokens per sequence, verify)` has prompt rows: a group of
/// several tokens per sequence that is not a verify group (a decode step's groups have one
/// token per sequence, a verify step's are marked).
pub(crate) fn prompt_rows(groups: impl IntoIterator<Item = (usize, bool)>) -> bool {
    groups
        .into_iter()
        .any(|(n_tok, verify)| n_tok > 1 && !verify)
}

/// Whether a decode or verify step of `n` tokens reads the copies ([`STEP_MAX_TOKENS`]).
pub(crate) fn takes_step(n: i64) -> bool {
    n <= STEP_MAX_TOKENS
}

/// Whether the weights of `listed` (those with copies, [`dense_fp8::KEY`]) were left out of
/// the load: there are some and `loaded` finds none of them. A load that dropped only some of
/// them (another machine's layers) keeps reading the rest as the steps choose.
pub(crate) fn originals_left_out(listed: &[String], loaded: impl Fn(&str) -> bool) -> bool {
    !listed.is_empty() && !listed.iter().any(|n| loaded(n.as_str()))
}

/// What reads of the copied weight `<base>.weight` and of its `<base>.scale` give: the copy's codes
/// and its row scales ([`dense_fp8::copy_names`]).
fn copy_entries(name: &str) -> [(String, String); 2] {
    let (codes, scale) = dense_fp8::copy_names(name);
    let base = name.strip_suffix(".weight").unwrap_or(name);
    [(name.to_string(), codes), (format!("{base}.scale"), scale)]
}

#[cfg(test)]
mod tests;
