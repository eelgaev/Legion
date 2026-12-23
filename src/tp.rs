//! Tensor parallelism planned from what a model's builder says about its graph (#1444), for any
//! number of ranks and without split rules per model. Nothing here changes how a model runs.
//!
//! An architecture describes its layers once ([`crate::model::core::Arch::describe`]) as a
//! [`Program`]: which parameters each operation reads, which of their dimensions are the same
//! thing, what must stay whole, and what the operation writes. No weight is allocated for it.
//!
//! The parts of a description follow what others found to be enough: factors of dimensions
//! rather than dimensions (Shardy, <https://openxla.org/shardy/propagation>), relations carried
//! from operation to operation (GSPMD, <https://arxiv.org/abs/2105.04663>).

pub(crate) mod program;
pub(crate) mod proof;

pub use program::{
    Axis, Boundary, Check, Describe, Effect, Id, NONE, Node, Param, Part, Program, Relation, Site,
    Variant,
};
pub use proof::{Dims, Join, Linear, Maps, Place, Ports, Run, Use, cover, derive};
