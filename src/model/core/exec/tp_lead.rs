//! Rank 0 of tensor parallelism over machines (#619, [`crate::tp_net`]): every step this
//! executor runs (and every MTP pass), every other rank runs too, at once, with its own share of
//! the heads and FFN rows; the graphs' all-reduces meet over the data connections. Rank 0 sends
//! each step (and each state change the others must mirror) on its control connection to each
//! rank before it runs the step itself, and reads the answers later: a rank's failure shows in
//! the communicator at once (the all-reduces stop), and in its answer at the next step.
//!
//! The same lead runs tensor parallelism over the two GPUs of a pair in one process
//! (`--tp-per-gpu`, #691): rank 1 is an executor on another thread of this process, reached
//! over a [`LocalLink`], and the graphs sum through the pair's NVLink all-reduce
//! ([`crate::model::core::pair::sum`]).

use std::sync::Arc;

use super::Executor;
use super::tp_media::SentMedia;
use crate::model::core::pair::sum::PairSum;
use crate::model::core::{Group, ModelError, MtpOutput, StepOutput, head_draws, head_split};
use crate::node::local::LocalLink;
use crate::node::{Link, Reply, Request, RowsPart, WireGroup};
use crate::tp_net::{CommHandle, StepProfile};

#[cfg(test)]
mod tests;

/// Steps sent before rank 0 reads the answers (the others finish each step with rank 0: their
/// answers are there by then).
const STEPS_AHEAD: usize = 2;

/// Answers left unread before a mirrored state change reads the oldest ones.
const MIRRORS_AHEAD: usize = 16;

/// How long rank 0 waits for a pair's rank 1 to change its KV pools ([`TpLead::call_kv`]): most
/// of a second at most, unless its GPU no longer answers.
const KV_WAIT: std::time::Duration = std::time::Duration::from_secs(60);

/// The prompt tokens before a read-ahead chunk sent with it ([`Executor::tp_prefetch_rows`]).
const PREFETCH_BEFORE: usize = 32;

/// [`Executor::tp_prefetch_rows`] sends the other ranks a prompt's next chunk to read ahead;
/// `LEGION_DEBUG_TP_ROW_HINT=0` turns that off (for A/B runs only: then they read each
/// chunk's rows in its own step).
fn row_hint() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGION_DEBUG_TP_ROW_HINT").is_none_or(|v| v != "0"))
}

/// Whether an empty [`Executor::copy_states`] (every step's end calls one) still goes to the
/// other ranks; `LEGION_DEBUG_TP_EMPTY_COPIES=1` sends it (the way before, for A/B runs only).
/// Sent, its answer was the one the next step's send waited for in [`TpLead::settle`]: it went
/// out just before, so every decode round waited a round trip there (#1176).
pub(super) fn mirror_empty_copies() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGION_DEBUG_TP_EMPTY_COPIES").is_some_and(|v| v == "1"))
}

/// Whether a step's (or pass's) send leaves unread the answers of the last one sent and of the
/// state changes after it ([`settle_left`]); `LEGION_DEBUG_TP_SEND_AHEAD=0` reads every answer
/// once two are owed, as before (for A/B runs only). Before, a verify step after a draft round
/// waited there for the round's answer (the commit's and the round's were owed), so rank 1
/// got the step a round trip after it finished the round (#1176).
fn send_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGION_DEBUG_TP_SEND_AHEAD").is_none_or(|v| v != "0"))
}

/// Whether [`Executor::mirror_commit`] sends a verify step's commit to the other ranks as soon
/// as the engine knows its counts, before the step's text is made (#1176);
/// `LEGION_DEBUG_TP_EARLY_COMMIT=0` sends it with the commit, after the text, as before (for
/// A/B runs only). The same commit either way.
fn early_commit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGION_DEBUG_TP_EARLY_COMMIT").is_none_or(|v| v != "0"))
}

/// Before a step (or pass) goes out with `owed` answers unread, `sent` requests sent since
/// (and with) the last step: the answers to leave unread after reading the others, `None` to
/// read none. With `ahead` the last step's answer and those of the state changes after it
/// (rank 1 may still be running that step; the older answers are in, it answers in order);
/// else every answer once [`STEPS_AHEAD`] are owed (the way before).
pub(super) fn settle_left(owed: usize, sent: usize, ahead: bool) -> Option<usize> {
    if ahead {
        (owed > sent).then_some(sent)
    } else {
        (owed >= STEPS_AHEAD).then_some(0)
    }
}

/// [`Executor::commit`]'s `(slot, keep)` pairs as the other ranks mirror them.
pub(super) fn commit_wire(commits: &[(usize, usize)]) -> Request {
    Request::TpCommit {
        commits: commits
            .iter()
            .map(|&(slot, keep)| (slot as u32, keep as u32))
            .collect(),
    }
}

/// A control connection to another rank: over the network, or to a thread of this process.
enum RankLink {
    Net(Link),
    Local(LocalLink),
}

impl RankLink {
    fn send(&mut self, req: Request) -> Result<(), String> {
        match self {
            Self::Net(l) => l.send(req),
            Self::Local(l) => l.send(req),
        }
    }

    fn wait(&mut self) -> Result<Reply, String> {
        match self {
            Self::Net(l) => l.wait(),
            Self::Local(l) => l.wait(),
        }
    }

    fn wait_older(&mut self, left: usize) -> Result<(), String> {
        match self {
            Self::Net(l) => l.wait_older(left),
            Self::Local(l) => l.wait_older(left),
        }
    }

    fn owed(&self) -> usize {
        match self {
            Self::Net(l) => l.owed(),
            Self::Local(l) => l.owed(),
        }
    }
}

/// What the ranks' graphs sum through.
enum LeadComm {
    /// The network communicator of tensor parallelism over machines.
    Net(CommHandle),
    /// The NVLink all-reduce of a pair of GPUs in this process.
    Pair(Arc<PairSum>),
}

impl LeadComm {
    fn is_pair(&self) -> bool {
        matches!(self, Self::Pair(_))
    }

    fn error(&self) -> Option<String> {
        match self {
            Self::Net(c) => c.comm().error(),
            Self::Pair(s) => s.error(),
        }
    }

    /// After a failed step here: the other rank of a pair may still run it, and must not take
    /// this rank's next step for the rest of it ([`PairSum::abort`]).
    fn abort_pair(&self, e: &ModelError) {
        if let Self::Pair(s) = self {
            s.abort(format!("rank 0: {e}"));
        }
    }

    /// The network communicator, which `--tp-profile` reads.
    fn net(&self) -> Option<&CommHandle> {
        match self {
            Self::Net(c) => Some(c),
            Self::Pair(_) => None,
        }
    }
}

/// Rank 0's control connections to the other ranks, and the communicator its graphs use.
pub struct TpLead {
    links: Vec<RankLink>,
    comm: LeadComm,
    profile: StepProfile,
    /// A pair's rank 1 thread: joined once its link is closed.
    follower: Option<std::thread::JoinHandle<()>>,
    /// Draft rounds go to the other ranks as one request each (`--tp-mtp-chain`,
    /// [`Executor::mtp_chain`]).
    chains: bool,
    /// MTP passes name the rows of the last step's output instead of sending them
    /// (`--tp-mtp-local-rows`): the other ranks read their own copy.
    local_rows: bool,
    /// With `local_rows`: where the last step's captured layers are (address and floats, per
    /// layer of [`StepOutput::hidden`]) while the engine reads them; empty once handed back
    /// ([`Executor::recycle_rows`]) or before a step returned.
    step_rows: Vec<(usize, usize)>,
    /// The last step's rows, kept by the engine past its step ([`Executor::hold_rows`]).
    held: Option<Arc<Vec<Vec<f32>>>>,
    /// Where the rows of the step before the last are while `prev_held` keeps them.
    prev_rows: Vec<(usize, usize)>,
    prev_held: Option<Arc<Vec<Vec<f32>>>>,
    /// The last step's first captured layer where it left it on the device
    /// ([`StepOutput::hidden_dev`]) for the MTP head's take-in, which every other rank did too
    /// (#1176): its pieces name their rows in it ([`RowsPart::Device`]).
    step_dev: Option<crate::ggml::RowsAt>,
    /// The images the other ranks hold, which steps name by id (#1195).
    media: SentMedia,
    /// Every rank holds a share of the DFlash drafter's FFN and runs each draft round
    /// (`--tp-draft-split`, [`Executor::tp_draft`]).
    draft_split: bool,
    /// Requests sent since (and with) the last step, pass or draft round ([`settle_left`]).
    since_run: usize,
}

/// The MTP head's take-in of a prompt chunk copies its pieces' rows on the device on every rank
/// ([`Executor::mtp_rows_device`], #1176); `LEGION_DEBUG_TP_DEVICE_ROWS=0` on rank 0 turns that
/// off (for A/B runs only: every rank then reads the step's rows back, and the pieces go
/// through the host).
pub(super) fn device_rows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGION_DEBUG_TP_DEVICE_ROWS").is_none_or(|v| v != "0"))
}

/// A DFlash prompt step over machines reads its captured rows back from the first row the
/// drafter takes in on every rank ([`Executor::set_hidden_from`], `TpStep`'s `rows_from`,
/// #1133), as one GPU does; `LEGION_DEBUG_TP_ROWS_FROM=0` on rank 0 turns that off (for A/B
/// runs only: every rank then reads all of them back, as before).
pub(super) fn rows_from() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEGION_DEBUG_TP_ROWS_FROM").is_none_or(|v| v != "0"))
}

/// Under `--tp-draft-split` a decode or verify step leaves its captured rows on the device on
/// every rank, where each rank's share of the DFlash drafter takes them in (`TpStep`'s
/// `draft_dev`, #1133), as one GPU does (#1181); `LEGION_DEBUG_TP_DRAFT_DEVICE_ROWS=0` on rank
/// 0 turns that off (for A/B runs only: every rank then reads them back and its drafter
/// uploads the rows it takes in, as before).
pub(super) fn draft_device_rows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LEGION_DEBUG_TP_DRAFT_DEVICE_ROWS").is_none_or(|v| v != "0")
    })
}

impl Drop for TpLead {
    fn drop(&mut self) {
        // Rank 1 stops when its link closes; wait for it to free its GPU's memory, which it
        // cannot do once the process has begun to exit.
        self.links.clear();
        if let Some(h) = self.follower.take() {
            let _ = h.join();
        }
    }
}

fn err(e: String) -> ModelError {
    ModelError::Node(format!("tensor parallel: {e}"))
}

/// `parts` as [`RowsPart`]s: the ones within one of `steps[back]` (address and floats of each
/// captured layer of the last step, `back` 0, and the step before it) as a range of it, the
/// others sent (their values appended to `h`).
fn rows_parts(steps: &[&[(usize, usize)]], parts: &[&[f32]], h: &mut Vec<f32>) -> Vec<RowsPart> {
    const F: usize = std::mem::size_of::<f32>();
    parts
        .iter()
        .map(|p| {
            let (a, len) = (p.as_ptr() as usize, p.len());
            let within = (steps.iter().enumerate()).find_map(|(back, rows)| {
                (rows.iter().enumerate())
                    .find(|&(_, &(base, n))| len > 0 && a >= base && a + len * F <= base + n * F)
                    .map(|(layer, &(base, _))| (back, layer, base))
            });
            match within {
                Some((back, layer, base)) => RowsPart::Step {
                    back: back as u32,
                    layer: layer as u32,
                    start: ((a - base) / F) as u64,
                    len: len as u64,
                    check: if cfg!(debug_assertions) {
                        crate::node::rows_check(p)
                    } else {
                        0
                    },
                },
                None => {
                    h.extend_from_slice(p);
                    RowsPart::Sent { len: len as u64 }
                }
            }
        })
        .collect()
}

impl TpLead {
    /// `links`: to ranks 1.. in order, past their hello. `profile`: log the steps' timing
    /// every this many steps (0: never; `--tp-profile`).
    pub fn new(links: Vec<Link>, comm: CommHandle, profile: usize) -> Self {
        Self {
            links: links.into_iter().map(RankLink::Net).collect(),
            comm: LeadComm::Net(comm),
            profile: StepProfile::new(profile),
            follower: None,
            chains: false,
            local_rows: false,
            step_rows: Vec::new(),
            held: None,
            prev_rows: Vec::new(),
            prev_held: None,
            step_dev: None,
            media: SentMedia::default(),
            draft_split: false,
            since_run: 0,
        }
    }

    /// The lead of a pair of GPUs in this process: `link` to rank 1 (on the other GPU, past
    /// its hello), `sum` the all-reduce both ranks' graphs use, `follower` rank 1's thread.
    pub fn pair(
        link: LocalLink,
        sum: Arc<PairSum>,
        follower: Option<std::thread::JoinHandle<()>>,
    ) -> Self {
        Self {
            links: vec![RankLink::Local(link)],
            comm: LeadComm::Pair(sum),
            profile: StepProfile::new(0),
            follower,
            chains: false,
            local_rows: false,
            step_rows: Vec::new(),
            held: None,
            prev_rows: Vec::new(),
            prev_held: None,
            step_dev: None,
            media: SentMedia::default(),
            draft_split: false,
            since_run: 0,
        }
    }

    /// Every rank runs each DFlash draft round with its share of the drafter's FFN
    /// (`--tp-draft-split`, [`Executor::tp_draft`]).
    pub fn set_draft_split(&mut self, on: bool) {
        self.draft_split = on;
    }

    /// Sends each draft round to the other ranks as one request, whose further passes every
    /// rank runs on its own (`--tp-mtp-chain`, [`Executor::mtp_chain`]).
    pub fn set_mtp_chains(&mut self, on: bool) {
        self.chains = on;
    }

    /// See [`Self::set_mtp_chains`].
    pub(super) fn chains(&self) -> bool {
        self.chains
    }

    /// An MTP pass's residual rows that are a range of the last step's output (a prompt
    /// chunk's take-in) go to the other ranks as that range, not as values: every rank
    /// captured the same bits in that step (the layer is after the last sum, which adds the
    /// partials in rank order), so each reads its own copy (`--tp-mtp-local-rows`, #780).
    pub fn set_mtp_local_rows(&mut self, on: bool) {
        self.local_rows = on;
    }

    /// Queues `req` to every other rank.
    fn send(&mut self, req: &Request) -> Result<(), ModelError> {
        self.since_run += 1;
        for (i, l) in self.links.iter_mut().enumerate() {
            l.send(req.clone())
                .map_err(|e| err(format!("rank {}: {e}", i + 1)))?;
        }
        Ok(())
    }

    /// Before a step, pass or draft round goes out ([`Self::send_run`]): reads the answers
    /// [`settle_left`] says to.
    fn settle_runs(&mut self) -> Result<(), ModelError> {
        if !send_ahead() {
            return self.settle(STEPS_AHEAD);
        }
        let sent = self.since_run;
        for (i, l) in self.links.iter_mut().enumerate() {
            if let Some(left) = settle_left(l.owed(), sent, true) {
                l.wait_older(left)
                    .map_err(|e| err(format!("rank {}: {e}", i + 1)))?;
            }
        }
        Ok(())
    }

    /// Queues a step, pass or draft round to every other rank ([`Self::settle_runs`] first).
    fn send_run(&mut self, req: &Request) -> Result<(), ModelError> {
        self.since_run = 0;
        self.send(req)
    }

    /// `groups` as the other ranks read them. Images they do not hold yet go out first, on
    /// the same connection (#1195), and the ones no sequence here holds any more are forgotten
    /// there: nothing more without images.
    fn wire(&mut self, groups: &[Group<'_>]) -> Result<Vec<WireGroup>, ModelError> {
        if let Some(gone) = self.media.gone() {
            self.send(&gone)?;
        }
        let mut new = Vec::new();
        let media = &mut self.media;
        let wire = super::remote::to_wire_with(groups, |m| {
            let (id, req) = media.id(m);
            new.extend(req);
            id
        });
        for req in &new {
            self.send(req)?;
        }
        Ok(wire)
    }

    /// Reads every answer owed by ranks with at least `owed` of them.
    fn settle(&mut self, owed: usize) -> Result<(), ModelError> {
        for (i, l) in self.links.iter_mut().enumerate() {
            if l.owed() >= owed.max(1) {
                l.wait().map_err(|e| err(format!("rank {}: {e}", i + 1)))?;
            }
        }
        Ok(())
    }

    /// Sends `req` to every other rank and waits for all the answers.
    pub fn call(&mut self, req: &Request) -> Result<Vec<Reply>, ModelError> {
        self.settle(1)?;
        self.send(req)?;
        self.links
            .iter_mut()
            .enumerate()
            .map(|(i, l)| l.wait().map_err(|e| err(format!("rank {}: {e}", i + 1))))
            .collect()
    }

    /// [`Self::call`] for a change of the KV pools' blocks or a lend for whole experts, which this
    /// rank makes (or uses) only once the others have. A pair's rank 1 that does not answer within [`KV_WAIT`] stops the pair, and
    /// nothing asks it again.
    fn call_kv(&mut self, req: &Request) -> Result<Vec<Reply>, ModelError> {
        self.failed()?;
        let (LeadComm::Pair(sum), [RankLink::Local(l)]) = (&self.comm, &mut self.links[..]) else {
            return self.call(req);
        };
        self.since_run += 1;
        let r = l.call_within(req.clone(), KV_WAIT).map_err(|e| {
            if l.owed() > 0 {
                sum.abort(format!(
                    "rank 1, at a change of its KV pool or expert cache: {e}"
                ));
            }
            err(format!("rank 1: {e}"))
        })?;
        Ok(vec![r])
    }

    /// Queues a state change the others mirror; its answers are read with a later step's.
    fn mirror(&mut self, req: &Request) {
        // A step reads one answer before it sends: mirrors (one per new sequence on a model
        // with recurrent states) would leave answers behind for good. Old ones are read here,
        // never the last steps' (which keeps the steps sent ahead).
        for (i, l) in self.links.iter_mut().enumerate() {
            while l.owed() > MIRRORS_AHEAD {
                if let Err(e) = l.wait() {
                    tracing::error!(error = %e, rank = i + 1, "tensor parallel: a rank failed");
                    break;
                }
            }
        }
        if let Err(e) = self.send(req) {
            tracing::error!(error = %e, "tensor parallel: a state change was not sent");
        }
    }

    /// The communicator's failure, if any.
    fn failed(&self) -> Result<(), ModelError> {
        match self.comm.error() {
            Some(e) => Err(err(e)),
            None => Ok(()),
        }
    }
}

impl Executor {
    /// Makes this executor rank 0 of tensor parallelism over machines: the other ranks run its
    /// steps from now on. Each rank has one stage, or over two GPU pairs (`--tp 2 --gpus 4`) the same
    /// stages as this one.
    pub fn set_tp_lead(&mut self, lead: TpLead) {
        assert!(
            self.stages.len() == 1 || lead.comm.is_pair(),
            "tensor parallelism over machines: one stage per rank"
        );
        self.tp = Some(lead);
    }

    /// The other ranks of tensor parallelism over machines, if this executor leads them.
    pub fn tp_lead(&mut self) -> Option<&mut TpLead> {
        self.tp.as_mut()
    }

    /// `groups` as the other ranks read them, their images sent to them first where they do
    /// not hold them yet ([`TpLead::wire`]).
    pub(super) fn tp_wire(&mut self, groups: &[Group<'_>]) -> Result<Vec<WireGroup>, ModelError> {
        (self.tp.as_mut().expect("tensor-parallel lead")).wire(groups)
    }

    /// Writes the control vector's factor of every sequence, its slot's here, into the step the
    /// other ranks run ([`Self::take_steer`] there).
    fn steer_wire(&self, wire: &mut [WireGroup]) {
        if self.model.has_control_vector() {
            let rec = &self.stages[0].rec;
            for g in wire {
                for (slot, s) in (g.slot as usize..).zip(&mut g.seqs) {
                    s.steer = rec.steer(slot).to_bits();
                }
            }
        }
    }

    /// Steers this rank's slots as rank 0's step says, before it runs: the graph's key
    /// ([`GroupShape::steer`](crate::model::core::GroupShape)) and the factors every token reads
    /// are then the same on both.
    pub fn take_steer(&mut self, wire: &[WireGroup]) {
        if self.model.has_control_vector() {
            for g in wire {
                for (slot, s) in (g.slot as usize..).zip(&g.seqs) {
                    self.set_steer(slot, f32::from_bits(s.steer));
                }
            }
        }
    }

    /// [`Self::step`] on every rank (see the module docs).
    pub(super) fn tp_step(&mut self, groups: &[Group<'_>]) -> Result<StepOutput, ModelError> {
        // A decode or verify step's output head, half the vocabulary on each of two
        // ranks (`--tp-head-split`).
        let split = self.head_split
            && self.tp.as_ref().is_some_and(|l| l.links.len() == 1)
            && head_split::fits(
                groups,
                crate::ggml::model_bytes::DECODE_MAX_TOKENS,
                !self.model.hp.arch.argmax_first_of_ties(),
            )
            && head_split::rows(groups) <= self.model.hp.arch.head_split_max_rows();
        let asks = if split {
            head_draws::asks(groups)
        } else {
            Vec::new()
        };
        // The MTP head's take-in's rows left on the device ([`Executor::step`]).
        let rows_dev = match (self.hidden_on_device, self.hidden_dev_from) {
            (Some(_), Some(from)) => from as u64 + 1,
            _ => 0,
        };
        let mut wire = self.tp_wire(groups)?;
        self.steer_wire(&mut wire);
        let req = Request::TpStep {
            groups: wire,
            micro: self.pipeline_micro as u32,
            taper: self.micro_taper as u32,
            riders: self.pipeline_riders,
            gather_budget: self.gather_budget as u64,
            head: if split { 2 } else { 0 },
            asks: asks.iter().map(|a| a.wire()).collect(),
            rows_dev,
            // Kept by [`Executor::step`] only with [`rows_from`] on.
            rows_from: self.hidden_from as u64,
            // Kept by [`Executor::step`] only for the drafter's split ([`draft_device_rows`]).
            draft_dev: self.hidden_on_device.is_some() && self.hidden_dev_from.is_none(),
        };
        let lead = self.tp.as_mut().expect("tensor-parallel lead");
        lead.step_dev = None;
        // The last step's rows become the step before's while the engine holds them (the
        // other ranks keep theirs too); the older ones go back to the spare rows.
        let older = lead.prev_held.take();
        lead.prev_rows.clear();
        if let Some(held) = lead.held.take() {
            lead.prev_rows = std::mem::take(&mut lead.step_rows);
            lead.prev_held = Some(held);
        }
        lead.step_rows.clear();
        if let Some(rows) = older.and_then(|o| Arc::try_unwrap(o).ok()) {
            self.spare_rows.keep(rows, super::BOUNCE_MIN_BYTES);
        }
        self.set_head_half(u8::from(split), asks);
        let out = self.tp_run(&req, |e| e.step_here(groups));
        self.head_half = 0;
        let mut out = out?;
        if split {
            self.tp_join_head(groups, &mut out)?;
        }
        let lead = self.tp.as_mut().expect("tensor-parallel lead");
        lead.step_dev = out.hidden_dev.first().copied();
        // Rows asked to stay on the device that this rank read back after all: the others
        // may have read back only the last ones, so MTP passes send these rows instead of
        // naming the others' copies.
        let partial = rows_dev != 0 && lead.step_dev.is_none();
        if lead.local_rows && !partial {
            lead.step_rows = (out.hidden.iter())
                .map(|v| (v.as_ptr() as usize, v.len()))
                .collect();
        }
        Ok(out)
    }

    /// [`Self::mtp_step_rows`] on every rank as one pass: `first` from the host, then `rows`
    /// of the last step's first captured layer on this rank's device, which every other rank
    /// copies from its own ([`RowsPart::Device`]; one that read its rows back after all, from
    /// those). The same floats on every rank as when they go through the host.
    pub(super) fn tp_mtp_rows(
        &mut self,
        groups: &[Group<'_>],
        first: &[f32],
        rows: crate::ggml::RowsAt,
    ) -> Result<MtpOutput, ModelError> {
        let lead = self.tp.as_ref().expect("tensor-parallel lead");
        let Some(start) = lead.step_dev.and_then(|d| rows.first_row_in(&d)) else {
            // Not rows the others can name: from the host, as before.
            let ctx = crate::ggml::Context::new(1, 0);
            // SAFETY: the engine's rows of the last step, untouched until its next step.
            let host = unsafe { ctx.over_rows(&rows) }.to_f32();
            return self.mtp_step_parts(groups, &[first, &host]);
        };
        let (mut parts, h) = if first.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            self.tp_rows_wire(&[first])
        };
        parts.push(RowsPart::Device {
            start: start as u64,
            rows: rows.rows as u64,
        });
        let req = Request::TpMtpRows {
            groups: self.tp_wire(groups)?,
            gather_budget: self.gather_budget as u64,
            parts,
            h,
        };
        self.tp_run(&req, |e| e.mtp_rows_here(groups, first, rows))
    }

    /// After this rank's share of a split head ([`head_split`]): waits for rank 1's answer to
    /// the step (the last request sent: state changes go out between steps) and puts each
    /// row's pick over both shares in `out`'s argmaxes, and of each sampled row of `groups` what
    /// it is drawn from ([`head_draws`]) in `out`'s rows: a part of it, or where that is not
    /// certain the whole row, for which rank 1 is asked before anything else runs.
    fn tp_join_head(
        &mut self,
        groups: &[Group<'_>],
        out: &mut StepOutput,
    ) -> Result<(), ModelError> {
        let mine = self.take_head_vals();
        let first_of_ties = self.model.hp.arch.argmax_first_of_ties();
        let lead = self.tp.as_mut().expect("tensor-parallel lead");
        let reply = lead.links[0]
            .wait()
            .map_err(|e| err(format!("rank 1: {e}")))?;
        let Reply::Step { argmax, rows, .. } = reply else {
            return Err(err("rank 1 answered a split step without its share".into()));
        };
        let other = || err("rank 1's share of a split step has other rows".into());
        let (theirs, lists) = rows.split_first().ok_or_else(other)?;
        let (cols, words) = (argmax.split_at_checked(out.argmax.len())).ok_or_else(other)?;
        out.argmax = head_split::join(
            (&out.argmax[..], &mine[..]),
            (cols, &theirs[..]),
            first_of_ties,
        )
        .ok_or_else(other)?;
        if self.draws.asks.is_empty() {
            return Ok(());
        }
        let drawn = (self.draws.join(groups, words, lists, theirs)).ok_or_else(other)?;
        let sampled = drawn.len();
        let mut whole = Vec::new();
        out.kept.resize(out.rows.len(), Vec::new());
        for (r, kept) in drawn {
            match kept {
                Some(kept) => (out.kept[r], out.rows[r]) = kept,
                None => whole.push(r),
            }
        }
        head_draws::count(sampled, whole.len());
        if whole.is_empty() {
            return Ok(());
        }
        let rows = whole.iter().map(|&r| r as u32).collect();
        lead.send(&Request::TpHeadRows { rows })?;
        let halves = self.head_rows(&whole);
        let lead = self.tp.as_mut().expect("tensor-parallel lead");
        let reply = lead.links[0]
            .wait()
            .map_err(|e| err(format!("rank 1: {e}")))?;
        let n_vocab = self.model.hp.n_vocab as usize;
        match reply {
            Reply::Step { rows, .. } if rows.len() == whole.len() => {
                for ((r, mut row), rest) in whole.into_iter().zip(halves?).zip(rows) {
                    row.extend(rest);
                    if row.len() != n_vocab {
                        return Err(other());
                    }
                    out.rows[r] = row;
                }
                Ok(())
            }
            _ => Err(other()),
        }
    }

    /// The last step's rows are handed back ([`Self::recycle_rows`]): MTP passes send their
    /// rows from now on, until the next step.
    pub(super) fn tp_rows_gone(&mut self) {
        if let Some(lead) = self.tp.as_mut() {
            lead.step_rows.clear();
            lead.held = None;
        }
    }

    /// [`Self::hold_rows`]: keeps `rows` if they are the last step's (named by MTP passes until
    /// the step after the next), forgets the last step's otherwise.
    pub(super) fn tp_hold_rows(&mut self, rows: Arc<Vec<Vec<f32>>>) {
        let Some(lead) = self.tp.as_mut() else {
            return;
        };
        let same = !lead.step_rows.is_empty()
            && rows.len() == lead.step_rows.len()
            && (rows.iter().zip(&lead.step_rows))
                .all(|(v, &(a, n))| v.as_ptr() as usize == a && v.len() == n);
        if same {
            lead.held = Some(rows);
        } else {
            lead.step_rows.clear();
            lead.held = None;
        }
    }

    /// [`Self::mtp_step_parts`] on every rank: the head is split like the target
    /// (`tp_net::shard::assistant_view`), its attention reading each rank's share of the cache.
    pub(super) fn tp_mtp(
        &mut self,
        groups: &[Group<'_>],
        parts: &[&[f32]],
    ) -> Result<MtpOutput, ModelError> {
        let wire = self.tp_wire(groups)?;
        let lead = self.tp.as_ref().expect("tensor-parallel lead");
        let req = if lead.local_rows {
            let (parts, h) = self.tp_rows_wire(parts);
            Request::TpMtpRows {
                groups: wire,
                gather_budget: self.gather_budget as u64,
                parts,
                h,
            }
        } else {
            Request::TpMtp {
                groups: wire,
                gather_budget: self.gather_budget as u64,
                h: parts.concat(),
            }
        };
        self.tp_run(&req, |e| e.mtp_step_here(groups, parts))
    }

    /// An MTP pass's residual rows `parts` as the other ranks read them: with
    /// `--tp-mtp-local-rows` the ones within the last two steps' rows as ranges of their own
    /// copies, the rest sent (the floats to send second); else all sent, as one part.
    pub(super) fn tp_rows_wire(&self, parts: &[&[f32]]) -> (Vec<RowsPart>, Vec<f32>) {
        let lead = self.tp.as_ref().expect("tensor-parallel lead");
        if lead.local_rows {
            let mut h = Vec::new();
            let parts = rows_parts(&[&lead.step_rows, &lead.prev_rows], parts, &mut h);
            (parts, h)
        } else {
            let h = parts.concat();
            let parts = vec![RowsPart::Sent {
                len: h.len() as u64,
            }];
            (parts, h)
        }
    }

    /// Sends `req` to the other ranks, then runs it here with `run` (a pass of `--tp-profile`).
    pub(super) fn tp_run<T>(
        &mut self,
        req: &Request,
        run: impl FnOnce(&mut Self) -> Result<T, ModelError>,
    ) -> Result<T, ModelError> {
        let lead = self.tp.as_mut().expect("tensor-parallel lead");
        lead.failed()?;
        lead.settle_runs()?;
        let t0 = std::time::Instant::now();
        let profiling = lead.profile.enabled();
        if profiling && let Some(c) = lead.comm.net() {
            c.comm().mark_step();
        }
        lead.send_run(req)?;
        let send = t0.elapsed();
        let out = run(self);
        let lead = self.tp.as_mut().expect("tensor-parallel lead");
        if profiling && let Some(c) = lead.comm.net() {
            let comm = c.comm().clone();
            let laps = self.step_laps.take();
            lead.profile.record(&comm, t0.elapsed(), send, laps);
        }
        #[cfg(test)]
        let out = match &lead.comm {
            LeadComm::Pair(s) if s.fail_step.load(std::sync::atomic::Ordering::Acquire) => {
                Err(err("a step failed by the test".into()))
            }
            _ => out,
        };
        if let Err(e) = &out {
            lead.comm.abort_pair(e);
            return out;
        }
        lead.failed()?;
        out
    }

    /// Whether this is rank 0 of two GPUs of this machine that run as ranks (`--tp-per-gpu`)
    /// without peer access.
    pub fn is_far_pair(&self) -> bool {
        (self.tp.as_ref()).is_some_and(|l| matches!(&l.comm, LeadComm::Pair(s) if s.over_host()))
    }

    /// Whether the next step leaves its captured rows on the device for the DFlash drafter as
    /// asked ([`Executor::set_hidden_on_device`] without [`Executor::set_hidden_on_device_from`],
    /// a decode or verify step's), every rank alike: with `--tp-draft-split`, where every
    /// rank's share of the drafter takes them in ([`draft_device_rows`], #1133), and on a pair
    /// of GPUs, where the drafter sits on rank 0's and reads them there (#1467). Over machines
    /// without the split they are read back, as before.
    pub(super) fn tp_keeps_draft_rows(&self) -> bool {
        self.hidden_on_device.is_some()
            && self.hidden_dev_from.is_none()
            && (self.tp.as_ref()).is_some_and(|l| l.draft_split || l.comm.is_pair())
            && draft_device_rows()
    }

    /// Sends a DFlash draft round to the other ranks before this rank runs it, when each holds
    /// a share of the drafter's FFN (`--tp-draft-split`): the pass's sums wait for every rank.
    /// Nothing otherwise. Its answer is read with a later step's.
    pub fn tp_draft(
        &mut self,
        reqs: impl FnOnce() -> Vec<crate::node::WireDraft>,
    ) -> Result<(), ModelError> {
        let Some(lead) = self.tp.as_mut().filter(|l| l.draft_split) else {
            return Ok(());
        };
        lead.failed()?;
        lead.settle_runs()?;
        lead.send_run(&Request::TpDraft { reqs: reqs() })
    }

    /// The other ranks' mirror of a drafter's release of `seq` under `--tp-draft-split`.
    pub fn tp_draft_release(&mut self, seq: u64) {
        if let Some(lead) = self.tp.as_mut().filter(|l| l.draft_split) {
            lead.mirror(&Request::TpDraftRelease { seq });
        }
    }

    /// The other ranks' mirror of [`Self::save_ring`].
    pub(super) fn tp_save_ring(&mut self, r: usize, slot: usize, n: usize, restore: bool) {
        if let Some(lead) = self.tp.as_mut() {
            lead.mirror(&Request::SaveRing {
                ring: r as u32,
                slot: slot as u32,
                n: n as u32,
                restore,
            });
        }
    }

    /// The other ranks' mirror of a change to the recurrent states (clearing a slot, copying
    /// slots, a commit), queued before this rank makes it: their next step runs after it.
    pub(super) fn tp_mirror_states(&mut self, req: impl FnOnce() -> Request) {
        if let Some(lead) = self.tp.as_mut() {
            lead.mirror(&req());
        }
    }

    /// The other ranks' mirror of a change to the expert cache's state, queued before this rank
    /// makes it: each rank's cache holds its share of the experts (#1439), and a step's graphs
    /// must be the same kind on every rank.
    pub(super) fn tp_mirror_experts(&mut self, op: crate::node::ExpertsOp) {
        if let Some(lead) = self.tp.as_mut() {
            lead.mirror(&Request::TpExperts(op));
        }
    }

    /// Asks the other rank whether its expert cache is lent for whole experts too, and waits for
    /// the answer ([`Executor::whole_experts_agreed`]).
    pub(super) fn tp_whole_agreed(&mut self) -> Result<(), ModelError> {
        self.tp_call_all(&Request::TpExperts(crate::node::ExpertsOp::Whole))
            .map_err(err)
    }

    /// Before this rank maps the KV pool's lent tail (`--kv-vmm-keep`): the other ranks map
    /// theirs, waited for, since the next step writes blocks there. An error: one could not (and
    /// mapped none of it); nothing without other ranks.
    pub fn tp_kv_grow(&mut self, reserve: usize) -> Result<(), String> {
        self.tp_call_all(&Request::TpKvGrow {
            reserve: reserve as u64,
        })
    }

    /// Before this rank pins more of its KV host tier: the other ranks do, waited for, since the
    /// next step writes blocks there. Keeps the fewest blocks any of them has memory for
    /// ([`Self::kv_backed_blocks`]): their pieces end at other blocks than this rank's. An error
    /// leaves that number as it was.
    pub(super) fn tp_kv_back(&mut self, blocks: usize) -> Result<(), String> {
        let Some(lead) = self.tp.as_mut() else {
            return Ok(());
        };
        let blocks = blocks.min(self.stages.first().map_or(0, |s| s.kv.n_blocks()));
        let req = Request::TpKvBack {
            blocks: blocks as u64,
        };
        let got = lead.call_kv(&req).map_err(|e| e.to_string())?;
        self.kv_ranks.backed = Some(least_backed(&got, blocks)?);
        Ok(())
    }

    /// Before this rank gives that tail back: the other ranks do, their pieces with blocks
    /// `held` kept in host memory.
    pub fn tp_kv_shrink(&mut self, held: Vec<u32>) -> Result<(), String> {
        self.tp_call_all(&Request::TpKvShrink { held })
    }

    /// Before this rank copies KV blocks ([`Self::copy_kv_blocks`]): the other ranks copy the same
    /// pairs, waited for, so that the caller uses the copies only once every rank has them.
    pub(super) fn tp_kv_copy(&mut self, pairs: &[(u32, u32)]) -> Result<(), ModelError> {
        let Some(lead) = self.tp.as_mut() else {
            return Ok(());
        };
        lead.call_kv(&Request::TpKvCopy {
            pairs: pairs.to_vec(),
        })?;
        #[cfg(test)]
        if let LeadComm::Pair(s) = &lead.comm
            && s.fails_copy(0)
        {
            return Err(err("a block copy failed by the test".into()));
        }
        Ok(())
    }

    fn tp_call_all(&mut self, req: &Request) -> Result<(), String> {
        match self.tp.as_mut() {
            Some(lead) => lead.call_kv(req).map(|_| ()).map_err(|e| e.to_string()),
            None => Ok(()),
        }
    }

    /// Whether [`Self::mirror_commit`] sends: rank 0 of tensor parallelism over machines (not
    /// also a model split by layers) with recurrent states, unless
    /// `LEGION_DEBUG_TP_EARLY_COMMIT=0`.
    pub fn early_commits(&self) -> bool {
        self.tp.is_some()
            && self.remote.is_none()
            && self.model.hp.has_slot_state()
            && early_commit()
    }

    /// Sends the other ranks the mirror of the verify step's commit of `commits` now, ahead of
    /// [`Self::commit_mirrored`] of the same pairs here (#1176): they start their commit while
    /// the engine makes the step's text. Whether it was sent ([`Self::early_commits`]); if not,
    /// [`Self::commit`] sends it as before. The engine sends nothing to the other ranks in
    /// between that reads or writes those slots' states.
    pub fn mirror_commit(&mut self, commits: &[(usize, usize)]) -> bool {
        if !self.early_commits() {
            return false;
        }
        self.tp_mirror_states(|| commit_wire(commits));
        true
    }

    /// The other ranks' read-ahead of a prompt's next chunk's table rows (`tokens`, after
    /// `before`, the prompt's tokens before them), as this rank reads its own while the
    /// current chunk's step computes: without it every other rank read each prompt step's
    /// rows from the SSD inside that step, which rank 0 then waited for at the sums (#1176).
    /// Not a first chunk's on its arrival: the step follows at once, and its fill would wait
    /// for those reads where its own late reads run beside the first layers (30 to 60 ms more
    /// on a cold first step). Nothing without a table read through a store.
    pub fn tp_prefetch_rows(&mut self, before: &[u32], tokens: &[u32]) {
        if tokens.is_empty() || self.model.ngram.is_none() || !row_hint() {
            return;
        }
        if let Some(lead) = self.tp.as_mut() {
            // A row's n-gram reaches back a few tokens: 32 is more than any table's, and too
            // few would only read other rows (it is a hint).
            let before = &before[before.len().saturating_sub(PREFETCH_BEFORE)..];
            lead.mirror(&Request::TpPrefetch {
                before: before.to_vec(),
                tokens: tokens.to_vec(),
            });
        }
    }

    /// The other ranks' [`Self::resize_kv`], before this rank's.
    pub(super) fn tp_resize_kv(&mut self, n_blocks: usize) -> Result<(), ModelError> {
        match self.tp.as_mut() {
            Some(lead) => lead
                .call(&Request::Resize {
                    n_blocks: n_blocks as u32,
                })
                .map(|_| ()),
            None => Ok(()),
        }
    }

    /// The other ranks' [`Self::enable_ring_saves`], before this rank's: the copies every rank
    /// makes, at most `slots` ([`agree_ring_copies`]).
    pub(super) fn tp_enable_ring_saves(&mut self, slots: usize) -> Result<usize, ModelError> {
        match self.tp.as_mut() {
            Some(lead) => agree_ring_copies(slots, |req| lead.call(req)),
            None => Ok(slots),
        }
    }
}

/// The fewest KV blocks with memory of the ranks' answers to a [`Request::TpKvBack`] of `asked`
/// blocks. An error where one has fewer than asked, or does not say.
fn least_backed(answers: &[Reply], asked: usize) -> Result<usize, String> {
    let mut least = usize::MAX;
    for (r, rank) in answers.iter().zip(1..) {
        match r {
            Reply::Backed { blocks } if *blocks as usize >= asked => {
                least = least.min(*blocks as usize);
            }
            r => {
                return Err(format!(
                    "rank {rank}: asked for memory for {asked} KV blocks, it answered {r:?}"
                ));
            }
        }
    }
    Ok(least)
}

/// Of `slots` copies of rings, those every rank `call` asks has room for: agreed on before any
/// rank makes one, so none holds more than are used (#1490). The other ranks then make them;
/// none where one has no room.
fn agree_ring_copies(
    slots: usize,
    mut call: impl FnMut(&Request) -> Result<Vec<Reply>, ModelError>,
) -> Result<usize, ModelError> {
    let room = call(&Request::RingRoom {
        slots: slots as u32,
    })?;
    let agreed = room.into_iter().try_fold(slots, |least, r| match r {
        Reply::RingRoom { slots } => Ok(least.min(slots as usize)),
        r => Err(err(format!("a rank answered its ring room with {r:?}"))),
    })?;
    if agreed > 0 {
        call(&Request::EnableRingSaves {
            slots: agreed as u32,
        })?;
    }
    Ok(agreed)
}
