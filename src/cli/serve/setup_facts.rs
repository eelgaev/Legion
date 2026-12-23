//! What `/v1/setup` needs from the command line and the load (#1470).

use std::path::{Path, PathBuf};

use legion::engine::lm::report::LoadReport;
use legion::hw::machine;
use legion::server::setup::{Experts, Facts, Weights};
use legion::submission::HfSource;

use super::public_command;

/// What the options say; the load adds the rest ([`Given::facts`]).
#[derive(Debug, Clone, Default)]
pub(super) struct Given {
    pub model: Option<PathBuf>,
    pub drafter: Option<PathBuf>,
    pub drafting: bool,
    pub numa: String,
    /// Machines that run the model together.
    pub machines: u32,
    pub conv_disk: Option<PathBuf>,
    pub max_seqs: u32,
    pub replicas: u32,
}

/// Names the weights at `path` as far as the path itself says who made them.
fn weights(path: &Path) -> Weights {
    let is_dir = path.is_dir();
    let source = HfSource::of(path, is_dir);
    Weights {
        name: source.as_ref().map(|s| s.repo.clone()).unwrap_or_default(),
        file: if is_dir {
            String::new()
        } else {
            public_command::weights_name(path, false).unwrap_or_default()
        },
        link: source.map(|s| s.link()).unwrap_or_default(),
    }
}

impl Given {
    pub(super) fn facts(self, load: Option<&LoadReport>) -> Facts {
        let command = public_command::of(std::env::args_os().collect());
        let mut facts = Facts {
            model: self.model.as_deref().map(weights).unwrap_or_default(),
            drafter: self.drafter.as_deref().map(weights),
            drafting: self.drafting,
            command: command.line,
            left_out: command.left_out,
            changes_output: command.changes_output,
            max_seqs: self.max_seqs,
            in_use: machine::InUse {
                machines: self.machines,
                numa: Some(self.numa).filter(|n| !n.is_empty()),
                // A pipeline over two machines has only TCP; tensor parallelism says itself.
                network: legion::tp_net::network()
                    .or_else(|| (self.machines > 1).then_some(machine::network::InUse::Tcp(None))),
                ..Default::default()
            },
            ..Default::default()
        };
        let Some(load) = load else {
            return facts;
        };
        let on_gpu = load.stages.iter().filter(|s| s.device.starts_with("CUDA"));
        facts.in_use.gpus = load.tp.max(on_gpu.count()) as u32 * self.replicas.max(1);
        facts.ctx_size = load.kv.ctx_size as u32;
        let shared = facts.in_use.gpus > 0 && legion::engine::lm::integrated_gpu();
        facts.experts = experts(load, shared, self.replicas);
        let mut disk = |used_for, path: &Option<PathBuf>| {
            facts
                .in_use
                .disks
                .extend(path.clone().map(|p| (used_for, p)));
        };
        if load.experts.as_ref().is_some_and(|e| e.on_disk) {
            disk("experts", &self.model);
        }
        if self.conv_disk.is_some() {
            disk("chats", &self.conv_disk);
        }
        let table = load.ngram.as_ref().or(load.engram.as_ref());
        if table.is_some_and(|t| t.io != "ram") {
            disk("ngram-table", &self.model);
        }
        facts
    }
}

/// `shared`: the GPU has no memory of its own (GB10), so what is in memory is in its memory.
fn experts(load: &LoadReport, shared: bool, replicas: u32) -> Option<Experts> {
    let mode = load.expert_mode.as_deref()?;
    let e = load.experts.as_ref()?;
    if let Some(slots) = e.ssd_slots {
        return Some(Experts::Share(
            (slots as f64 / e.n_expert.max(1) as f64).min(1.0),
        ));
    }
    Some(match mode {
        "device" => Experts::All,
        _ if shared => Experts::All,
        "cache" if e.cached_layers > 0 => Experts::Cached {
            all: (e.cached_layers * e.n_expert) as u32,
            replicas,
        },
        _ => Experts::None,
    })
}

#[cfg(test)]
mod tests;
