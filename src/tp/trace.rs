//! What a model's real graph says about how it can be cut: a test only, to check the
//! descriptions ([`super::roles`]) and the hand-written splits ([`crate::tp_net::shard`])
//! against. Nothing here is in a build.
//!
//! 1. [`record`] copies the graphs that Legion's builders make for a tiny model as the CPU
//!    backend is about to run them, after every fusion and rewrite: ops, shapes, strides,
//!    weights, states. Nothing in a builder is marked or switched for it.
//! 2. [`rules`] follows every op once, with one rule per kind of op, and leaves each dimension
//!    as products and rows of factors ([`dims`]): those that must be cut alike are one, those
//!    that an op needs whole are marked. No rule names an architecture or a weight. An op
//!    without a rule has all it touches whole on every rank, which is right and saves nothing.
//! 3. [`lower`] writes that as a [`super::Program`], which the planner proves and searches as
//!    it does a described one.
//! 4. [`run`] computes every rank's part with ggml's and Legion's own CPU kernels, sums where
//!    the proof says so, and compares each value with the whole model's. A rank that reads what
//!    it does not hold fails.
//! 5. [`audit`] holds a builder's description against that: every cut it allows must be one the
//!    real graph allows, with the same sums.
//!
//! Beyond what [`super`] builds on: grouping the dimensions that must be cut alike and
//! resolving the conflicts between them is TOAST's (<https://arxiv.org/abs/2508.15010>), and
//! the cuts this finds for attention and FFNs are Megatron-LM's
//! (<https://arxiv.org/abs/1909.08053>). llama.cpp's meta backend (MIT) delays sums alike.

mod audit;
mod dims;
mod lower;
pub(crate) mod record;
mod rules;
mod run;
mod tests;
