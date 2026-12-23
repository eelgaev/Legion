//! Requests' control-vector settings (`--control-vector`, [`crate::model::core::cvec`]): how
//! strongly each sequence is steered, and cache keys that never match across settings.
//!
//! Everything the engine keeps of a computed prefix (the radix tree's blocks, saved recurrent
//! states, warm sequences, the conversation tier's files) is found by the prefix's tokens, so a
//! steered sequence is known by a key whose first tokens are mixed with a hash of the vector (its
//! mode, layers and values) and the factor: one to one for a setting, so prompts stay as different
//! as they were, and apart from every other setting's. A sequence that is not steered keeps its plain
//! tokens and shares caches with a server that has no vector.

use super::conv_tier::Sha256;
use crate::model::core::cvec::ControlVector;

#[cfg(test)]
pub(super) mod tests;

/// The loaded vector as requests see it.
#[derive(Debug, Clone)]
pub(super) struct Vector {
    /// SHA-256 of [`ControlVector::identity`].
    pub(super) digest: [u8; 32],
    scale: f32,
    default_on: bool,
}

impl Vector {
    pub(super) fn new(v: &ControlVector) -> Self {
        let mut h = Sha256::new();
        v.identity(|b| h.update(b));
        Self {
            digest: h.finish(),
            scale: v.scale,
            default_on: v.default_on,
        }
    }

    /// A request's setting: `ask` times the vector (0: off), or the server's default.
    fn steering(&self, ask: Option<f32>) -> Steering {
        let coef = self.scale * ask.unwrap_or(if self.default_on { 1.0 } else { 0.0 });
        if coef == 0.0 {
            return Steering::default();
        }
        let mut h = Sha256::new();
        h.update(&self.digest);
        h.update(&coef.to_bits().to_le_bytes());
        let d = h.finish();
        let salt =
            std::array::from_fn(|i| u32::from_le_bytes(std::array::from_fn(|j| d[4 * i + j])));
        Steering { coef, salt }
    }
}

/// What `/props`, `/v1/models` and the startup log say of the vector `v` read from `path`.
pub(super) fn describe(
    path: &std::path::Path,
    v: &ControlVector,
) -> crate::engine::model_meta::ControlVector {
    let mut layers = v.layers();
    let first = layers.next().unwrap_or(0);
    crate::engine::model_meta::ControlVector {
        file: crate::engine::model_meta::file_name(path).unwrap_or_default(),
        mode: v.mode.name().into(),
        // The shortest decimal of the F32, not its F64 widening (0.8, not 0.800000011920929).
        scale: v.scale.to_string().parse().unwrap_or(f64::from(v.scale)),
        default: if v.default_on { "on" } else { "off" }.into(),
        layers: [first, layers.last().unwrap_or(first)],
    }
}

/// The setting `ask` (the request's `control_vector`) gives with vector `v` loaded, or why it
/// cannot be served.
pub(super) fn resolve(
    v: Option<&Vector>,
    ask: Option<&serde_json::Value>,
) -> Result<Steering, String> {
    use serde_json::Value;
    let ask = match ask {
        None | Some(Value::Null) => None,
        Some(Value::Bool(on)) => Some(f32::from(u8::from(*on))),
        Some(x) => Some(
            (x.as_f64().map(|x| x as f32))
                .filter(|x| x.is_finite())
                .ok_or("control_vector must be true, false or a number")?,
        ),
    };
    match v {
        Some(v) => {
            let s = v.steering(ask);
            if !s.coef.is_finite() {
                return Err("control_vector is too large".into());
            }
            Ok(s)
        }
        None if ask.is_some_and(|x| x != 0.0) => {
            Err("control_vector: the server has no control vector loaded (--control-vector)".into())
        }
        None => Ok(Steering::default()),
    }
}

impl super::Worker {
    /// Tells the executor the settings of `seqs`, in state slots `slot..`, for the step about to
    /// run them.
    pub(super) fn steer_slots(&mut self, slot: usize, seqs: &[super::Seq<'_>]) {
        if self.exec.model().has_control_vector() {
            for (i, s) in seqs.iter().enumerate() {
                self.exec.set_steer(slot + i, s.steering.coef);
            }
        }
    }
}

/// One sequence's setting.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(super) struct Steering {
    /// What its tokens are steered with ([`crate::model::core::Executor::set_steer`]); 0: nothing.
    pub(super) coef: f32,
    salt: [u32; 8],
}

impl Steering {
    /// Mixes the setting into the first tokens of `key` (plain tokens from position 0); nothing
    /// when not steered. Each token maps to one above any vocabulary (as an image's stand-ins,
    /// `vision::image_key`), different tokens to different ones.
    fn salt(&self, key: &mut [u32]) {
        if self.coef != 0.0 {
            for (k, s) in key.iter_mut().zip(self.salt) {
                *k = 0x8000_0000 | (*k ^ s);
            }
        }
    }

    /// The cache key of `prompt`, whose images gave it `key` (`None`: no images); `None` when it
    /// is the prompt itself.
    pub(super) fn key(&self, prompt: &[u32], key: Option<Vec<u32>>) -> Option<Vec<u32>> {
        if self.coef == 0.0 {
            return key;
        }
        let mut key = key.unwrap_or_else(|| prompt.to_vec());
        self.salt(&mut key);
        Some(key)
    }

    /// `tokens` as the caches know them.
    pub(super) fn keyed(&self, tokens: &[u32]) -> Vec<u32> {
        let mut key = tokens.to_vec();
        self.salt(&mut key);
        key
    }
}
