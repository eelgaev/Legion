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
    /// `--max-seqs`, of one replica.
    pub max_seqs: u32,
    pub replicas: u32,
    /// `--tp`: GPUs of one replica. With a rank per GPU (`--tp-per-gpu`, or a dense Qwen3.5) the
    /// load report only knows the first rank's.
    pub tp: u32,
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
            max_seqs: self.max_seqs.saturating_mul(self.replicas.max(1)),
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
        // A stage's own GPU, or the group's under the meta device (whose own name says nothing).
        let cuda = |name: &str| name.starts_with("CUDA");
        let gpus: usize = (load.stages.iter())
            .map(|s| {
                let group = s.tp_devices.iter().filter(|d| cuda(&d.0)).count();
                group.max(usize::from(cuda(&s.device)))
            })
            .sum();
        facts.in_use.gpus = match gpus as u32 {
            0 => 0,
            n => n.max(self.tp) * self.replicas.max(1),
        };
        facts.in_use.peer_access = peer_access(facts.in_use.gpus as usize);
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

/// Whether any of the first `gpus` CUDA devices reaches another one's memory. Not all of them have
/// to: on an AC922 only the two GPUs of a socket do.
#[cfg(feature = "cuda")]
fn peer_access(gpus: usize) -> Option<bool> {
    use legion::model::core::pair::link::can_access;
    let mut pairs = (0..gpus).flat_map(|a| (0..gpus).map(move |b| (a, b)));
    (gpus > 1).then(|| pairs.any(|(a, b)| a != b && can_access(a, b)))
}

#[cfg(not(feature = "cuda"))]
fn peer_access(_gpus: usize) -> Option<bool> {
    None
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
