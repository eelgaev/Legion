//! A control vector applied to the weights at load (`--control-vector-override`, #1457), in
//! memory only: no op in any step, and neither the model's nor the vector's file is written.
//!
//! The hook ([`Pass::sublayer_out`]) changes a sub-layer's output `o` to `o - c Σ (v · o) v`.
//! Where `o` is a sum of products `Σₖ Wₖ xₖ` and nothing but the sum follows them, that is
//! `Σₖ (Wₖ - c Σ v (vᵀ Wₖ)) xₖ`: the same change made once to every matrix that writes `o`
//! ([`Arch::residual_writers`]), each layer's by its own directions. A bias would need the same
//! change; no model covered has one. A norm between the products and the residual breaks it
//! (its scale depends on the token), so those architectures refuse.
//!
//! The changed tensors become [`Recipe::Computed`] ones of the opened model, before anything
//! plans or cuts it: every placement and every tensor-parallel share is made of the changed
//! whole matrix.
//!
//! [`Pass::sublayer_out`]: super::super::Pass::sublayer_out
//! [`Arch::residual_writers`]: super::super::Arch::residual_writers

use std::sync::Arc;

use super::{ControlVector, Mode};
use crate::ggml::{block_size, dequantize, ffi, quantize, row_size, type_name, types};
use crate::gguf::{GgufFile, Recipe, TensorInfo};
use crate::model::core::Hparams;
use crate::weights::{Fp16Load, fp16};

#[cfg(test)]
pub(crate) mod tests;

/// [`Arch::residual_writers`] of an architecture with post-norms.
///
/// [`Arch::residual_writers`]: super::super::Arch::residual_writers
pub(crate) const NORMED_AFTER: &str = "it norms each sub-layer's output before adding it to the \
     residual stream, and that norm's scale depends on the token, so no fixed change to the \
     weights does the same";

/// What [`change_weights`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Changed {
    pub matrices: usize,
    pub bytes_before: u64,
    pub bytes_after: u64,
}

/// Whether the architecture's weights can take a vector at all, or why not.
pub fn check_arch(hp: &Hparams) -> Result<(), String> {
    writers(hp, 0).map(|_| ())
}

fn writers(hp: &Hparams, il: usize) -> Result<Vec<&'static str>, String> {
    hp.arch.residual_writers(hp, il).map_err(|why| {
        // Only where the per-request vector runs.
        let instead = if hp.arch.control_vectors() {
            "; --control-vector works without the override"
        } else {
            ""
        };
        format!(
            "--control-vector-override is not possible for {} models: {why}{instead}",
            hp.arch.name()
        )
    })
}

/// Makes `gguf`'s matrices that write to the residual stream those with `v` applied, computed as
/// they load. `fp16`: the load's conversions, which leave computed tensors alone, so a matrix
/// they would convert is computed in their type.
pub fn change_weights(
    gguf: &mut GgufFile,
    hp: &Hparams,
    v: &ControlVector,
    fp16: Fp16Load,
) -> Result<Changed, String> {
    if v.mode == Mode::Add {
        return Err(
            "--control-vector-override takes a project vector: adding a vector needs a bias, \
             which the model's matrices have no room for"
                .into(),
        );
    }
    if v.scale == 0.0 {
        return Err("--control-vector-override with scale 0 changes nothing".into());
    }
    let paths: Vec<_> = gguf.shard_paths().map(|p| p.to_path_buf()).collect();
    let copies = crate::hf::dense_fp8::listed(gguf);
    let mut changed = Vec::new();
    let mut sum = Changed {
        matrices: 0,
        bytes_before: 0,
        bytes_after: 0,
    };
    for (&il, d) in &v.layers {
        for writer in writers(hp, il)? {
            let name = format!("blk.{il}.{writer}.weight");
            let t = (gguf.tensor(&name)).ok_or_else(|| format!("{name} is not in the model"))?;
            // Matrices with a scale tensor, or a second copy steps read instead.
            let scaled = ["scale", "input_scale"]
                .iter()
                .any(|s| gguf.tensor(&format!("blk.{il}.{writer}.{s}")).is_some());
            let to = target_type(&t, fp16)
                .filter(|_| !scaled && !copies.contains(&name))
                .ok_or_else(|| {
                    format!(
                        "--control-vector-override cannot change {name} as stored ({}{}) yet",
                        type_name(t.ggml_type),
                        if scaled { ", with its own scale" } else { "" }
                    )
                })?;
            let rows = t.shape.get(1).copied().unwrap_or(1) as usize;
            if rows != v.n_embd || t.shape.len() > 2 {
                return Err(format!(
                    "{name}: shape {:?} does not write to a residual stream of {}",
                    t.shape, v.n_embd
                ));
            }
            let n_in = t.shape[0] as usize;
            let mut info = t.clone();
            info.ggml_type = to;
            info.size = (row_size(to, n_in) * rows) as u64;
            sum.matrices += 1;
            sum.bytes_before += t.size;
            sum.bytes_after += info.size;
            let whole = crate::tp_net::shard::whole_bytes(gguf, &paths, &t);
            let (dirs, scale, from) = (Arc::new(d.values.clone()), v.scale, t.ggml_type);
            let make = move || {
                let mut w = values(from, &whole()?, n_in * rows);
                project(&mut w, n_in, &dirs, scale);
                match to {
                    types::F16 => fp16::to_f16(&w)
                        .ok_or_else(|| "a changed value is out of F16's range".to_string()),
                    _ => Ok(quantize(to, &w, n_in)),
                }
            };
            changed.push((info, Recipe::Computed(Arc::new(make))));
        }
    }
    gguf.replace_tensors(changed).map_err(|e| e.to_string())?;
    Ok(sum)
}

/// `n` stored values as F32 (ggml's `to_float` has no F32 of its own).
fn values(ty: ffi::ggml_type, bytes: &[u8], n: usize) -> Vec<f32> {
    if ty == types::F32 {
        (bytes.as_chunks::<4>().0.iter())
            .map(|b| f32::from_ne_bytes(*b))
            .collect()
    } else {
        dequantize(ty, bytes, n)
    }
}

/// The type a changed matrix is kept in: its own where that rounds finely (Q8_0, 16 and 32 bits:
/// the same kernels run at the same size), Q8_0 for coarser ggml types, whose second rounding
/// would cost as much precision as the file's own. `None`: a format not covered.
fn target_type(t: &TensorInfo, load: Fp16Load) -> Option<ffi::ggml_type> {
    if let Some(to) = load.target(t) {
        return Some(to);
    }
    match t.ggml_type {
        types::F32 | types::F16 | types::BF16 | types::Q8_0 => Some(t.ggml_type),
        // Codes of FP8 and packed formats, whose meaning is not in the tensor alone.
        types::I8 | types::I32 | types::NVFP4 | types::MXFP4 => None,
        ty => (block_size(ty) > 1
            && crate::ggml::can_dequantize(ty)
            && t.shape[0].is_multiple_of(block_size(types::Q8_0) as u64))
        .then_some(types::Q8_0),
    }
}

/// `W -= c Σ v (vᵀ W)` for the directions `dirs` (each of `W`'s rows long), `w` being `W` by
/// rows of `n_in`. Every product is with `W` as it was, as the hook's are with `o`.
fn project(w: &mut [f32], n_in: usize, dirs: &[f32], c: f32) {
    let rows = w.len() / n_in;
    // vᵀ W of every direction, one value a column.
    let along: Vec<Vec<f64>> = (dirs.chunks_exact(rows))
        .map(|v| {
            let mut a = vec![0f64; n_in];
            for (row, &v) in w.chunks_exact(n_in).zip(v) {
                for (a, x) in a.iter_mut().zip(row) {
                    *a += f64::from(v) * f64::from(*x);
                }
            }
            a
        })
        .collect();
    for (v, along) in dirs.chunks_exact(rows).zip(&along) {
        for (row, &v) in w.chunks_exact_mut(n_in).zip(v) {
            let f = f64::from(c) * f64::from(v);
            for (x, a) in row.iter_mut().zip(along) {
                *x = (f64::from(*x) - f * a) as f32;
            }
        }
    }
}
