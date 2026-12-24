//! What a benchmark file says about this server (#1470): `GET /v1/setup`, an admin route that
//! `legion bench --submit` asks. The CLI hands over the [`Facts`] once the model is loaded; the
//! machine is read when somebody asks ([`crate::hw::machine`]).
//!
//! [`Setup`] is a fixed list of fields and the only thing that leaves the server. Paths in
//! [`Facts`] are there to find a disk and are never sent.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::engine::EngineStats;
use crate::hw::machine::{self, gpus};
use crate::submission::{Machine, Software};

/// What the server knows about itself, set once at start.
#[derive(Debug, Clone, Default)]
pub struct Facts {
    pub model: Weights,
    /// A drafter with a file of its own (`--spec-draft`).
    pub drafter: Option<Weights>,
    /// Speculative decoding is on, whatever drafts.
    pub drafting: bool,
    /// The command rebuilt from the options that may be shown.
    pub command: String,
    /// Options of the command that could not be shown: names only.
    pub left_out: Vec<String>,
    pub changes_output: Vec<String>,
    /// `None` for a dense model.
    pub experts: Option<Experts>,
    pub max_seqs: u32,
    pub ctx_size: u32,
    pub in_use: machine::InUse,
}

/// Weights, as far as the server can name them without going online.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Weights {
    /// `org/name`, only from a Hugging Face cache path.
    pub name: String,
    /// The GGUF's file name; empty for safetensors.
    pub file: String,
    /// The exact files on Hugging Face, or empty.
    pub link: String,
}

/// Where the routed experts are.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Experts {
    /// All of them in GPU memory (or in the one memory a GPU shares with the CPU).
    All,
    /// None: the GPU reads them from the host's memory.
    None,
    /// As many as fit, of `all` the model has. The slots are in [`EngineStats`], whose
    /// `expert_cache_slots` adds up `replicas`.
    Cached { all: u32, replicas: u32 },
    /// A fixed share, the rest on the disk.
    Share(f64),
}

impl Experts {
    /// The share in GPU memory now, to 1/1000.
    pub fn on_gpu(self, stats: &EngineStats) -> Option<f64> {
        let share = match self {
            Self::All => 1.0,
            Self::None => 0.0,
            Self::Cached { all, replicas } => {
                if all == 0 {
                    return None;
                }
                let slots = f64::from(stats.expert_cache_slots) / f64::from(replicas.max(1));
                (slots / f64::from(all)).min(1.0)
            }
            Self::Share(s) => s,
        };
        Some((share * 1000.0).round() / 1000.0)
    }
}

/// The answer of `GET /v1/setup`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Setup {
    /// [`crate::submission::FORMAT`] of this server.
    pub format: u32,
    pub model: Weights,
    pub drafter: Option<Weights>,
    pub drafting: bool,
    pub command: String,
    pub left_out: Vec<String>,
    pub changes_output: Vec<String>,
    pub experts_on_gpu: Option<f64>,
    pub max_seqs: u32,
    pub ctx_size: u32,
    pub machine: Machine,
    pub software: Software,
    /// The PCIe links of the GPUs in use at this moment, in order. They only show their real speed
    /// while the GPUs work, so the client asks during the test and keeps the fastest of each.
    pub pcie_now: Vec<gpus::Pcie>,
    /// Machines (counted from 1) that work with this one and did not describe themselves.
    pub silent_machines: Vec<u32>,
}

/// One machine of a group, as it describes itself to the first one.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RankSetup {
    pub machine: Machine,
    pub software: Software,
}

impl RankSetup {
    /// This machine, `gpus` of its GPUs in use (0: all).
    pub fn collect(gpus: usize) -> Self {
        let used = machine::InUse {
            machines: 1,
            gpus: if gpus == 0 { u32::MAX } else { gpus as u32 },
            ..Default::default()
        };
        let (machine, software, _) = local(&used);
        Self { machine, software }
    }
}

fn local(used: &machine::InUse) -> (Machine, Software, Vec<gpus::Pcie>) {
    let root = Path::new("/");
    let (cards, driver) = gpus::detect(used.gpus);
    (
        machine::collect(root, &cards, used),
        machine::software(root, env!("LEGION_GIT_HASH"), &driver),
        gpus::used_pcie(&cards),
    )
}

impl Setup {
    /// Reads this machine and puts the answer together. `others`: the other machines in order,
    /// `None` for one that did not answer.
    pub fn collect(facts: &Facts, stats: &EngineStats, others: &[Option<RankSetup>]) -> Self {
        let (machine, software, pcie_now) = local(&facts.in_use);
        Self::assemble(facts, stats, (machine, software, pcie_now), others)
    }

    fn assemble(
        facts: &Facts,
        stats: &EngineStats,
        (mut machine, software, pcie_now): (Machine, Software, Vec<gpus::Pcie>),
        others: &[Option<RankSetup>],
    ) -> Self {
        let mut silent_machines = Vec::new();
        for number in 2..=facts.in_use.machines {
            match others.get(number as usize - 2).and_then(Option::as_ref) {
                Some(o) => {
                    let first = (&machine, &software);
                    let differs = machine::differences(number, first, (&o.machine, &o.software));
                    machine.other.extend(differs);
                }
                None => silent_machines.push(number),
            }
        }
        Self {
            format: crate::submission::FORMAT,
            model: facts.model.clone(),
            drafter: facts.drafter.clone(),
            drafting: facts.drafting,
            command: facts.command.clone(),
            left_out: facts.left_out.clone(),
            changes_output: facts.changes_output.clone(),
            experts_on_gpu: facts.experts.and_then(|e| e.on_gpu(stats)),
            max_seqs: facts.max_seqs,
            ctx_size: facts.ctx_size,
            machine,
            software,
            pcie_now,
            silent_machines,
        }
    }
}

#[cfg(test)]
mod tests;
