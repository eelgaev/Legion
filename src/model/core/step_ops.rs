//! Tests only: a one-sequence step's graph walked for its external ops (#1221), to check
//! which of them a stage graph's capture holds.

use crate::ggml::{Context, ExternalOp, ffi, op_of};

use super::state::SeqState;
use super::{
    GRAPH_SIZE, Group, Logits, Model, ModelError, SeqInput, StepOpts, Traced, batch_shape,
};

impl Model {
    /// Builds the graph of `tokens` at `state`'s next positions (as [`Model::forward`] would
    /// run them, last logits only) and calls `f` with each external op node, in graph order.
    pub(crate) fn step_external_ops(
        &self,
        state: &SeqState,
        tokens: &[u32],
        mut f: impl FnMut(&ExternalOp, &ffi::ggml_tensor),
    ) -> Result<(), ModelError> {
        self.step_graph(state, tokens, |g| {
            // SAFETY: a live graph, node indices in range; `op_of` reads a node's params.
            unsafe {
                for i in 0..ffi::ggml_graph_n_nodes(g) {
                    let node = ffi::ggml_graph_node(g, i);
                    if let Some(op) = op_of(node) {
                        f(op, &*node);
                    }
                }
            }
        })
    }

    /// [`Self::step_external_ops`]' graph itself, live (and not allocated) while `f` runs.
    pub(crate) fn step_graph(
        &self,
        state: &SeqState,
        tokens: &[u32],
        f: impl FnOnce(*mut ffi::ggml_cgraph),
    ) -> Result<(), ModelError> {
        let groups = [Group {
            slot: 0,
            seqs: vec![SeqInput {
                tokens,
                n_past: state.n_past(),
                blocks: &state.blocks,
                ring: 0,
                logits: Logits::Last,
                media: None,
                tree: None,
            }],
            verify: false,
        }];
        let table = self
            .paged_for(&state.kv, &groups)
            .then_some(state.blocks.len());
        let shape = batch_shape(&groups, table, Some(&*self.hp.arch));
        let ctx = Context::new(GRAPH_SIZE, GRAPH_SIZE);
        let (graph, _, _) = self.build(
            &ctx,
            &state.kv,
            &state.rec,
            StepOpts::default(),
            &shape,
            Traced::Nothing,
        )?;
        f(graph.raw());
        Ok(())
    }
}
