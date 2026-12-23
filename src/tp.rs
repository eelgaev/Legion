//! Tensor parallelism planned from what a model's builder says about its graph (#1444), for any
//! number of ranks and without split rules per model. `--tp-plan` prints or serves from one.
//!
//! An architecture describes its layers once ([`crate::model::core::Arch::describe`]) as a
//! [`Program`]: which parameters each operation reads, which of their dimensions are the same
//! thing, what must stay whole, and what the operation writes. No weight is allocated for it.
//!
//! The parts of a description follow what others found to be enough: factors of dimensions
//! rather than dimensions (Shardy, <https://openxla.org/shardy/propagation>), relations carried
//! from operation to operation (GSPMD, <https://arxiv.org/abs/2105.04663>), and searched by cost without hints from the model's
//! author (Alpa, <https://arxiv.org/abs/2201.12023>).

mod attention;
pub(crate) mod binding;
pub(crate) mod codecs;
pub(crate) mod guard;
pub(crate) mod program;
pub(crate) mod proof;
pub(crate) mod ranges;
pub(crate) mod roles;
pub(crate) mod search;
pub(crate) mod serve;
#[cfg(test)]
pub(crate) mod trace;

pub use binding::{Plan, RankPlan, bind, canonical, compile, view};
pub use codecs::{Binding, Companion, companion, repack};
pub use guard::Guard;
pub use program::{
    Axis, Boundary, Check, Describe, Dim, Effect, Id, NONE, Node, Param, Part, Program, Relation,
    Site, Variant,
};
pub use proof::{Dims, Join, Linear, Maps, Place, Ports, Run, Use, cover, derive};
pub use ranges::{Bytes, Cut, materialize, slices};
pub use roles::{Delta, Gate, Heads, Layer, Role};
pub use search::{Candidate, Cost, Limit, candidates, choose, partitions};
pub use serve::{Mode, plan, report, short};
