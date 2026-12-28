//! The control vector's default for requests without a `control_vector` field, changed while the
//! server runs (`POST /v1/control_vector`, #1442).
//!
//! It lives in the server, in front of the engine: a request gets it once, when it is converted
//! (`convert::steering_kwargs`), as if the client had sent it. Replicas, TP ranks and pipeline
//! groups behind the engine see an explicit setting, and so do the cache keys made from it. Kept
//! in memory only: a restart is back at `--control-vector-default`.

use std::sync::{Arc, Mutex};

use super::convert::check_factor;
use super::error::ApiError;
use crate::api::ControlVector;
use crate::engine::{ModelInfo, model_meta};

/// The default an admin set; `None`: as the server was started.
#[derive(Debug, Clone, Default)]
pub(crate) struct SteeringDefault(Arc<Mutex<Option<ControlVector>>>);

/// How strongly `ask` steers, as a factor of the vector's own scale; 0: not.
fn factor(ask: ControlVector) -> f32 {
    match ask {
        ControlVector::On(on) => f32::from(u8::from(on)),
        ControlVector::Scale(x) => x,
    }
}

/// `ask` as `/props` words it.
fn on_off(ask: ControlVector) -> &'static str {
    if factor(ask) == 0.0 { "off" } else { "on" }
}

impl SteeringDefault {
    pub(super) fn get(&self) -> Option<ControlVector> {
        *self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// What a request that doesn't say gets with vector `v` loaded.
    pub(super) fn current(&self, v: &model_meta::ControlVector) -> ControlVector {
        self.get().unwrap_or(ControlVector::On(v.default == "on"))
    }

    /// [`Self::current`], with `v.default` from the same read of it.
    pub(super) fn snapshot(&self, v: &mut model_meta::ControlVector) -> ControlVector {
        let ask = self.current(v);
        v.default = on_off(ask).into();
        ask
    }

    /// Makes `ask` the default for requests from now on, or says why the vector `v` cannot take
    /// it: what the engine refuses in a request, so that no later request fails by it.
    pub(super) fn set(
        &self,
        v: &model_meta::ControlVector,
        ask: ControlVector,
    ) -> Result<(), ApiError> {
        let refuse = |why: &str| Err(ApiError::invalid_param("control_vector", why));
        check_factor(ask)?;
        if v.fixed && factor(ask) != 1.0 {
            return refuse(
                "the server's control vector is part of the weights (--control-vector-override) \
                 and cannot be turned off or scaled",
            );
        }
        if !(v.scale as f32 * factor(ask)).is_finite() {
            return refuse("control_vector is too large");
        }
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(ask);
        Ok(())
    }

    /// Puts the current default where `/v1/models` and `/props` read it.
    pub(super) fn show(&self, m: &mut ModelInfo) {
        let Some(ask) = self.get() else { return };
        if m.meta.control_vector.is_some()
            && let Some(v) = &mut Arc::make_mut(&mut m.meta).control_vector
        {
            v.default = on_off(ask).into();
        }
    }
}
