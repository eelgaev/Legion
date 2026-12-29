//! NemoChonk's multi-token-prediction (MTP) head, block `n_layer` of a GGUF of its own (unsloth
//! ships it as `mtp-*.gguf`), following llama.cpp's `llama_model_nemochonk::graph::build_mtp`
//! (MIT; the head as a draft model by Xuan-Son Nguyen, ggml-org/llama.cpp#35028 and #35052):
//!
//! - at position `p` the head takes the embedding of the token at `p` and the target's output
//!   at `p - 1` after the head's stream read and the final norm (or, drafting on, its own
//!   output), each RMS-normed (`enorm`, `hnorm`), joined (`[embedding ; hidden]`) and projected
//!   by `eh_proj`; no hyper-connection streams;
//! - one multi-query attention sub-layer (its own KV cache) and the latent MoE, whose router
//!   and latent projection read `eh_proj`'s output (`ffn_pre_exp_norm`) and whose shared expert
//!   reads the attention's residual (`ffn_norm`), each with its residual;
//! - a final RMS norm (`shared_head_norm`): the draft's logits through the target's output
//!   head, and the hidden fed with the draft for the next one.
//!
//! The head's attention is dense at every length: llama.cpp's head also keeps indexer keys and
//! selects past the indexer's budget, which only moves its drafts (every token is verified by
//! the full model).

use crate::ggml::{Context, Graph, types};
use crate::gguf::GgufFile;
use crate::model::core::mtp::MtpGraph;
use crate::model::core::state::KvPool;
use crate::model::core::{
    GroupShape, Hparams, Model, ModelError, Pass, StatePool, Tap, graph_size,
};

use super::ARCH;

/// Checks that `gguf` is an MTP head of its own for the NemoChonk model of `hp`: the same
/// architecture and width, one block past the model's, and that block is the head.
pub(super) fn check_head(hp: &Hparams, gguf: &GgufFile) -> Result<(), ModelError> {
    let arch = gguf.architecture().unwrap_or_default();
    let u = |k: &str| gguf.get_u64(&format!("{arch}.{k}")).unwrap_or(0);
    let (blocks, nextn, n_embd) = (
        u("block_count"),
        u("nextn_predict_layers"),
        u("embedding_length"),
    );
    let il = hp.n_layer;
    if arch != ARCH
        || n_embd != hp.n_embd as u64
        || nextn != 1
        || blocks.saturating_sub(nextn) != il as u64
    {
        return Err(ModelError::Metadata(format!(
            "{arch}: not an MTP head for this model ({} + {nextn} blocks of {n_embd}, want {il} + 1 \
             of {} for {ARCH})",
            blocks.saturating_sub(nextn),
            hp.n_embd
        )));
    }
    if gguf
        .tensor(&format!("blk.{il}.nextn.eh_proj.weight"))
        .is_none()
    {
        return Err(ModelError::Tensor(format!("blk.{il}.nextn.eh_proj.weight")));
    }
    Ok(())
}

impl Model {
    /// Builds one pass of NemoChonk's MTP head over `shape` in `ctx` (see the module): per
    /// token, its embedding and the hidden row in `h`; logits (argmax and its probability) and
    /// the output hidden for the output rows.
    pub(super) fn build_mtp_nemochonk<'a>(
        &'a self,
        ctx: &'a Context,
        kv: &'a KvPool,
        rec: &'a StatePool,
        shape: &'a [GroupShape],
    ) -> Result<(Graph<'a>, MtpGraph<'a>), ModelError> {
        let hp = &self.hp;
        let (e, il) = (hp.n_embd, hp.n_layer);
        let n: i64 = shape.iter().map(|g| g.tokens() as i64).sum();
        let n_out: i64 = shape.iter().map(|g| g.out_rows() as i64).sum();
        let mut inputs = self.new_inputs(ctx, shape, false);
        let h = ctx
            .new_tensor(types::F32, &[e, n])
            .named("mtp_h")
            .as_input();
        let pass = Pass {
            ctx,
            graph: std::cell::RefCell::new(ctx.new_graph(graph_size(shape.len()))),
            tap: Tap {
                ctx,
                on: false,
                last: None,
                taps: Default::default(),
            },
            kv,
            rec,
            saved: None,
            spec: None,
            shape,
            tokens: None,
            pos: inputs.pos,
            cells: inputs.cells,
            ring_cells: inputs.ring_cells,
            attn: inputs.attn.clone(),
            out_rows: inputs.out_rows,
            ple: None,
            group: Vec::new(),
            seq_ids: None,
            n,
            exclusive: false,
            split: None,
            mtp: false,
            final_norm: Default::default(),
            early: Default::default(),
            steer: None,
        };
        // No RoPE reads the positions; keep them in the graph so the input gets memory.
        pass.graph.borrow_mut().expand(inputs.pos);
        let w = |name: &str| self.lw(il, name);
        let normed = |x, name: &str| -> Result<_, ModelError> {
            Ok(ctx.mul(ctx.rms_norm(x, hp.rms_eps), w(name)?))
        };
        let tok = ctx.get_rows(self.w("token_embd.weight")?, inputs.tokens);
        // Image tokens take their vision rows, as in the target's step (#1489).
        let tok = match inputs.img {
            Some((rows, idx)) => ctx.set_rows(tok, rows, idx),
            None => tok,
        };
        let en = normed(tok, "nextn.enorm.weight")?;
        let hn = normed(h, "nextn.hnorm.weight")?;
        let x = self.lmm(ctx, il, "nextn.eh_proj.weight", ctx.concat(en, hn, 0))?;
        let cur = normed(x, "attn_norm.weight")?;
        if n_out == 0 {
            // No row gives an output (a prompt's take-in before its last piece): the head is
            // one layer, so its K/V rows are all the pass leaves behind.
            self.nemochonk_write_kv(&pass, il, cur, None)?;
            let mut graph = pass.graph.into_inner();
            // The attention inputs the pass does not read, allocated all the same: the step
            // fills them (as a dependency node's sources: the mask grows with the context).
            let attn: Vec<_> = inputs.attn.iter().flat_map(|a| a.list()).collect();
            graph.expand_unread(&attn);
            return Ok((
                graph,
                MtpGraph {
                    inputs,
                    h,
                    pmax: None,
                    h_out: None,
                    conv: None,
                },
            ));
        }
        let attn = self.nemochonk_attention(&pass, il, cur, false)?;
        // Under `--tp`: each rank's part of the attention, then of the experts, summed.
        let residual = ctx.add(x, self.tp_sum(ctx, attn));
        // The take-in rows only had to write their K/V (the attention above did): the FFN and
        // the head run on the output rows alone. Every op from here is per token.
        let (residual, x, n) = match inputs.out_rows {
            Some(rows) => (ctx.get_rows(residual, rows), ctx.get_rows(x, rows), n_out),
            None => (residual, x, n),
        };
        let shared_in = normed(residual, "ffn_norm.weight")?;
        let routed = normed(x, "ffn_pre_exp_norm.weight")?;
        let sum = self.tp_sum(ctx, self.nemochonk_routed(&pass, il, routed, n)?);
        let ffn = self.nemochonk_moe_out(&pass, il, shared_in, sum, n)?;
        let cur = normed(ctx.add(residual, ffn), "nextn.shared_head_norm.weight")?;

        let mut graph = pass.graph.into_inner();
        let h_out = cur.as_output();
        // `--spec-draft-vocab`: drafts over the head's first rows only (the Q8_0 output head is
        // ~0.8 GB a pass). Verification stays exact; only acceptance can change.
        let part = match self.draft_vocab() {
            _ if self.draft_head().is_some() => None,
            v if v > 0 && (v as i64) < hp.n_vocab => {
                self.mm_rows(ctx, "output.weight", v as i64, cur)?
            }
            _ => None,
        };
        // `--spec-draft-lm-head q4`: a 4-bit copy of those rows, the scale folded in.
        let logits = match (self.draft_head(), part) {
            (Some(h), _) => ctx.mul_mat(h, cur),
            (None, Some(l)) => l,
            (None, None) => self.mm(ctx, "output.weight", cur)?,
        };
        let vocab = logits.ne()[0];
        let argmax = ctx.argmax(logits).as_output();
        let probs = ctx.soft_max(logits);
        let pmax = ctx.get_rows(
            ctx.reshape_3d(probs, 1, vocab, n_out),
            ctx.reshape_2d(argmax, 1, n_out),
        );
        let pmax = ctx.reshape_1d(pmax, n_out).as_output();
        graph.expand(h_out);
        graph.expand(argmax);
        graph.expand(pmax);
        inputs.logits = Some(logits);
        inputs.argmax = Some(argmax);
        Ok((
            graph,
            MtpGraph {
                inputs,
                h,
                pmax: Some(pmax),
                h_out: Some(h_out),
                conv: None,
            },
        ))
    }
}
