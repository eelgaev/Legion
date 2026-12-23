//! The rules of Legion's own ops ([`crate::ggml::ExternalOp`]) that plain graphs are made of,
//! by what they compute. A rule belongs next to its kernel; they are together here while only a
//! test reads them.

use super::{Flow, Heads};
use crate::tp::proof::Linear;
use crate::tp::trace::dims::{Dim, Dims};
use crate::tp::trace::record::Node;

/// Ops that need all of what they read, and why cutting them is not worth a rule: they norm or
/// weigh whole residual rows, pick the best of a row, or look up what every device has.
const WHOLE: &[&str] = &[
    // Mixers of residual streams, depth attention, loop controllers, MTP inputs.
    "glm_hc_pre",
    "glm_hc_post",
    "glm_hc_head",
    "ds4_collapse",
    "ds4_engram",
    "ink_mix",
    "ink_ctrl_in",
    "ink_ctrl_out",
    "ink_ctrl_gate",
    "glm_nextn_in",
    "qwen4_hc_mix",
    "nc_hc",
    "hc_norm",
    // Sparse attention's indexers.
    "glm_pool_keys",
    "ds4_pool",
    "ds4_index_scores",
    "ds4_cand_mask",
    "ds4_topk",
    "qsa_pool_mask",
    "qsa_select",
    "qsa_select_into",
    "qsa_select_all",
    "qsa_select_vis",
    "qsa_scores",
    "qsa_topk",
    // Routers and picks of a token.
    "glm_router_ids",
    "glm_router_w",
    "ds4_router_ids",
    "ds4_router_w",
    "router_topk",
    "router_weights",
    "nc_router_ids",
    "nc_router_w",
    "glm_argmax",
    "glm_pmax",
    "ink_softcap",
    "glm_embed",
];

pub(super) fn known(name: &str) -> bool {
    WHOLE.contains(&name)
}

/// The rule of the op `name`: `src` the dims of its inputs, `flow` a [`Flow`] of its output from
/// the output's dims. `None`: none.
pub(super) fn rule(
    _name: &str,
    _n: &Node,
    _src: &[[Dim; 4]],
    _g: &mut Dims,
    _heads: &mut Vec<Heads>,
    _flow: impl Fn([Dim; 4], Linear) -> Flow,
) -> Option<Flow> {
    None
}
