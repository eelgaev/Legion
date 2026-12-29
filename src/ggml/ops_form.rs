//! Element-wise ops of imported models ([`crate::model::form`]). Thin wrappers, as in `ops.rs`.

use super::context::{Context, Tensor};
use super::ffi;

impl Context {
    pub fn exp<'a>(&'a self, a: Tensor<'a>) -> Tensor<'a> {
        self.wrap(unsafe { ffi::ggml_exp(self.raw(), a.raw()) })
    }

    pub fn log<'a>(&'a self, a: Tensor<'a>) -> Tensor<'a> {
        self.wrap(unsafe { ffi::ggml_log(self.raw(), a.raw()) })
    }

    /// `exp(a) - 1`, also right for a small `a`.
    pub fn expm1<'a>(&'a self, a: Tensor<'a>) -> Tensor<'a> {
        self.wrap(unsafe { ffi::ggml_expm1(self.raw(), a.raw()) })
    }

    /// 1 where `a` is above 0, else 0.
    pub fn step<'a>(&'a self, a: Tensor<'a>) -> Tensor<'a> {
        self.wrap(unsafe { ffi::ggml_step(self.raw(), a.raw()) })
    }
}
