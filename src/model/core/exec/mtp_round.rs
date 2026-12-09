//! A draft round of an MTP head that reads the target's cache as one graph (#1361).
//!
//! Gemma 4's assistant drafts every token of a round at the same position (the bonus token's,
//! see `crate::model::gemma4::assistant`): its passes differ only in the token and residual
//! they take, the pass before's pick and output residual. Run one by one, each pass set its
//! inputs, launched its graph and waited for its picks, ~1.1 ms a pass on two V100s with
//! `--tp 2` (a meta device, whose transfers are synchronous), most of it host time with the
//! GPUs idle. Here the `k` passes of a sequence's round are one graph whose further passes
//! take the picks and residuals on the device: one fill, one launch, one wait.
//!
//! The passes are the same nodes over the same bytes as the separate ones, so the picks are
//! too. A row whose pick misses the confidence floor stops the round as before; the passes
//! after it ran for nothing and their outputs are dropped. One drafting sequence only: rows
//! of several stop at different passes, and a pass of fewer rows is not the same computation.
//! Opt-in: `--mtp-round`.

use super::{
    Executor, GgmlError, Group, Inputs, KeptGraph, KeptParts, Logits, ModelError, Stage,
    graph_size, mtp_window,
};
use crate::ggml::Context;
use crate::ggml::model_bytes::Kind;
use crate::model::core::GroupShape;
use crate::model::core::mtp::MtpOutput;

#[cfg(test)]
mod tests;

/// The key of a round of `k` passes over `shape` among the kept draft graphs: the shape, then
/// a group of no sequences carrying `k` (no pass has one, and it adds no tokens).
pub(super) fn round_key(shape: &[GroupShape], k: usize) -> Vec<GroupShape> {
    let mut key = shape.to_vec();
    if let Some(g) = shape.first() {
        let mut mark = g.clone();
        mark.slot = usize::MAX;
        mark.n_seqs = 0;
        mark.n_tok = k;
        key.push(mark);
    }
    key
}

/// The drafts of a round from its passes' `(pick, probability)`s, as passes run one by one
/// take them: up to `room` drafts, ending at the first pick under `p_min`. Also the passes
/// that would have run (the one with the missed pick included).
pub(crate) fn round_drafts(
    picks: impl IntoIterator<Item = (u32, f32)>,
    p_min: f32,
    room: usize,
) -> (Vec<(u32, f32)>, usize) {
    let mut drafts = Vec::new();
    let mut passes = 0;
    for (t, p) in picks {
        if drafts.len() >= room {
            break;
        }
        passes += 1;
        if p < p_min {
            break;
        }
        drafts.push((t, p));
    }
    (drafts, passes)
}

impl Executor {
    /// Runs a draft round of one sequence as one graph where it can (`--mtp-round`, see the
    /// module docs); off by default.
    pub fn set_mtp_round(&mut self, on: bool) {
        self.mtp_round = on;
    }

    /// Whether a round of `k` passes over `groups` (one sequence's first draft pass, as
    /// [`Self::mtp_step`] takes it) runs as one graph ([`Self::mtp_round`]).
    pub fn mtp_round_fits(&self, groups: &[Group<'_>], k: usize) -> bool {
        let arch = &self.model.hp.arch;
        let one_row = matches!(groups, [g] if g.seqs.len() == 1
            && g.seqs.iter().all(|s| s.tokens.len() == 1
                && matches!(s.logits, Logits::Last)
                && s.media.is_none()));
        self.mtp_round
            && k > 1
            && one_row
            && self.mtp_enabled
            && arch.mtp_round()
            && arch.mtp_shares_kv()
            && !arch.mtp_sparse()
            && self.model.experts().is_none()
            && self.tp.is_none()
            && self.model.tp_comm.is_none()
            && self.model.tp_pair.is_none()
            && self.remote.is_none()
            && !self.par.every_step
            && self.stages.len() == 1
            && self.held_commit.is_empty()
            && self.mtp_rows_in.is_none()
            && !self.mtp_overlap()
            && !self.mtp_runs_par(groups)
            && self.budget_chunks(groups).len() <= 1
    }

    /// `k` draft passes of `groups` with residual rows `h` as one graph (see
    /// [`Self::mtp_round_fits`]): per pass, what [`Self::mtp_step`] would return for it had
    /// every pass before drafted on.
    pub fn mtp_round(
        &mut self,
        groups: &[Group<'_>],
        h: &[f32],
        k: usize,
    ) -> Result<Vec<MtpOutput>, ModelError> {
        let t = std::time::Instant::now();
        self.mtp_staged = None;
        let shape = self.mtp_shape(groups);
        let key = round_key(&shape, k);
        let n: usize = shape.iter().map(GroupShape::tokens).sum();
        let n_layer = self.model.hp.n_layer;
        self.flush_deferred_mtp()?;
        // The target step's cache work beside the round: none without an expert cache
        // (`mtp_round_fits`), its kind still credited as a single pass credits it.
        let credit = self.take_target_work()?.map(|(_, kind, _, _)| kind);
        self.begin_pass(n, |il| il == n_layer, Kind::Draft)?;
        // Captured behind its first run, as a draft pass's graphs are.
        let _early = crate::ggml::stage_graph::EarlyScope::enter(true);
        let last_stage = self.stages.len() - 1;
        let Stage {
            kv: stage_kv,
            rec,
            backend,
            mtp_io,
            ..
        } = &mut self.stages[last_stage];
        // The head reads the target's cache (`mtp_round_fits`): the last stage's pool.
        let kv = &*stage_kv;
        let built = !self.mtp_decode.touch(&key);
        if built {
            let t_build = std::time::Instant::now();
            self.mtp_decode.evict_for_one();
            let size = graph_size(shape.len()) * k;
            let (ctx, parts) = loop {
                let ctx = Context::new(size, size);
                let parts = {
                    let (graph, g, more) = self
                        .model
                        .build_mtp_round(&ctx, kv, rec, &shape, k)
                        .ok_or_else(|| {
                        ModelError::Unsupported("an MTP round of this head".into())
                    })??;
                    match self.mtp_decode.alloc(&ctx, &graph, backend.buffer_type()) {
                        Err(GgmlError::Alloc { .. }) if self.freeing.wait() => continue,
                        r => r?,
                    }
                    let mut list = g.inputs.list();
                    list.push(g.h);
                    list.extend(g.pmax);
                    list.extend(g.h_out);
                    list.extend(more.into_iter().flatten());
                    KeptParts::new(&graph, &list)
                };
                break (ctx, parts);
            };
            // SAFETY: as for the single passes' graphs (`mtp_pass_run`): the graph references
            // the weights and the last stage's pool, which only `resize_kv` replaces, and it
            // drops the kept MTP graphs first.
            let mut kept = unsafe { KeptGraph::new(ctx, parts) };
            Self::count_bytes(&mut self.weight_addrs, &self.model, &mut kept);
            tracing::debug!(
                k,
                ms = t_build.elapsed().as_secs_f64() * 1e3,
                "mtp round graph built"
            );
            self.mtp_decode.push(key.clone(), kept);
        }
        let kept = self.mtp_decode.get(&key).expect("kept above");
        backend.ready_kept(kept)?;
        let swa = self.model.swa_window();
        let mut inputs = Inputs::from_list(&shape, 0, false, 0, false, swa, |i| kept.tensor(i));
        inputs.exclusive = !self.model.hp.arch.mtp_sees_own_position();
        let n_in = inputs.list().len();
        mtp_io.begin_packed(backend, mtp_window::PINNED_MAX);
        inputs.fill_into(
            groups,
            &shape,
            &mut mtp_window::Queued {
                io: mtp_io,
                backend,
            },
        );
        mtp_io.write_f32_parts(backend, kept.tensor(n_in), &[h]);
        mtp_io.flush(backend);
        if let Err(e) = backend.compute_kept_async(kept) {
            mtp_io.finish(backend);
            return Err(e.into());
        }
        let argmax = inputs.argmax.expect("a round has output rows");
        let mut reads = vec![
            [argmax, kept.tensor(n_in + 1), kept.tensor(n_in + 2)].map(|t| mtp_io.read(backend, t)),
        ];
        for j in 1..k {
            let at = n_in + 3 * j;
            reads.push([at, at + 1, at + 2].map(|i| mtp_io.read(backend, kept.tensor(i))));
        }
        mtp_io.finish(backend);
        let model_bytes = kept.model_bytes();
        self.front_clock.picked();
        let outs = reads
            .into_iter()
            .map(|[a, p, hid]| MtpOutput {
                argmax: mtp_io.take_i32(a).into_iter().map(|x| x as u32).collect(),
                pmax: mtp_io.take_f32(p),
                hidden: mtp_io.take_f32(hid),
            })
            .collect();
        self.bytes.draft.add(model_bytes, t.elapsed().as_secs_f64());
        self.mtp_pass_after(credit, n)?;
        self.front_clock.returned();
        tracing::debug!(
            k,
            fresh = built,
            ms = t.elapsed().as_secs_f64() * 1e3,
            "mtp round ms"
        );
        Ok(outs)
    }
}
