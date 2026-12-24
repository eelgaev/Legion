//! What a benchmark file says about the machine the server runs on (#1470, [`crate::submission`]):
//! one module per source, each reading the kernel's files under a root folder that the tests
//! replace with recorded ones (`tests/data/machines`). The GPUs come from the driver ([`gpus`]).
//!
//! No root rights, no other programs. What cannot be found is left out. Serial numbers, UUIDs and
//! names of hosts, network interfaces and folders are never read into the result.

pub mod board;
pub mod cpu;
pub mod disk;
pub mod gpus;
pub mod network;
pub mod os;
pub mod ram;

use std::fs;
use std::path::{Path, PathBuf};

use crate::submission::{Machine, OtherMachine, Software};
use gpus::GpuFacts;

/// What the server knows about its own use of the machine.
#[derive(Debug, Clone, Default)]
pub struct InUse {
    /// Machines that run the model together.
    pub machines: u32,
    /// GPUs the server uses on this machine.
    pub gpus: u32,
    /// `--numa`.
    pub numa: Option<String>,
    /// What is read from or written to a disk now, and a path on it. The path itself never leaves
    /// the server. Empty: no look at any disk.
    pub disks: Vec<(&'static str, PathBuf)>,
    /// Whether any GPU in use can reach another one's memory; `None`: one GPU, or not known.
    pub peer_access: Option<bool>,
    /// The link to the other machines.
    pub network: Option<network::InUse>,
}

/// A small text file under `root`, trimmed (NUL bytes too, which device-tree strings end in).
fn read(root: &Path, file: &str) -> Option<String> {
    let text = fs::read(root.join(file)).ok()?;
    let text = String::from_utf8_lossy(&text);
    let text = text.trim_matches(|c: char| c == '\0' || c.is_whitespace());
    (!text.is_empty()).then(|| text.to_string())
}

/// The machine under `root` (`/`) with the driver's `gpus`.
pub fn collect(root: &Path, gpus: &[GpuFacts], used: &InUse) -> Machine {
    let board = board::read(root);
    let cpu = cpu::read(root);
    let ram = ram::read(root);
    let nodes = ram::cpu_nodes(root);
    let first = gpus.iter().find(|g| g.used).or(gpus.first());
    let machines = used.machines.max(1);
    let shared = first.is_some_and(|g| g.unified);
    let mut m = Machine {
        name: String::new(),
        vendor: board.vendor,
        product: board.product,
        family: board.family,
        machines,
        gpu: first.and_then(|g| crate::submission::clean(&g.name)),
        gpus: gpus.len() as u32,
        gpus_used: used.gpus.min(gpus.len() as u32),
        // One memory for both: its size is the RAM's.
        vram_gb: first.and_then(|g| if shared { ram.gb } else { g.vram_gb() }),
        memory: first.map(|_| if shared { "shared" } else { "separate" }.into()),
        power_w: first.and_then(|g| g.power_w),
        cpu: cpu.name,
        sockets: cpu.sockets,
        cores: cpu.cores,
        smt: cpu.smt,
        smt_max: cpu.smt_max,
        numa: used.numa.clone().filter(|_| nodes > 1),
        ram_gb: ram.gb,
        ram_type: ram.kind,
        ram_mts: ram.mts,
        gpu_link: gpus::link(gpus, used.peer_access),
        network: (used.network.as_ref())
            .filter(|_| machines > 1)
            .map(|n| network::read(root, n)),
        disk: disk::read(root, &used.disks),
        ..Default::default()
    };
    m.name = name(&m);
    m
}

/// This machine's software; `legion` is the commit of this build.
pub fn software(root: &Path, legion: &str, driver: &gpus::Driver) -> Software {
    let os = os::read(root);
    let version = |v: &Option<String>| v.as_deref().and_then(crate::submission::clean);
    Software {
        legion: legion.to_string(),
        distro: os.distro,
        kernel: os.kernel,
        arch: match std::env::consts::ARCH {
            // As `uname -m` says it.
            "powerpc64" => "ppc64le".into(),
            a => a.into(),
        },
        container: os.container,
        virtual_machine: os.virtual_machine,
        driver: version(&driver.version),
        cuda_driver: version(&driver.cuda),
        cuda_build: cuda_build(),
    }
}

/// `2x GB10`, `AC922, 4x V100 16GB`, `RTX 4090`: the GPUs of all machines, after the machine's own
/// name where that says more.
fn name(m: &Machine) -> String {
    let gpus = m.machines * m.gpus;
    let gpu = m.gpu.as_deref().map(|g| {
        let short = gpus::short_name(g);
        if gpus > 1 {
            format!("{gpus}x {short}")
        } else {
            short
        }
    });
    let family = m.family.as_deref().filter(|f| *f == board::AC922);
    match (family, gpu) {
        (Some(f), Some(g)) => format!("{f}, {g}"),
        (None, Some(g)) => g,
        (Some(f), None) => f.into(),
        (None, None) => m.cpu.clone().unwrap_or_else(|| "unknown".into()),
    }
}

/// What differs on machine `number` (counted from 1) from the first one; `None` when nothing does.
pub fn differences(
    number: u32,
    first: (&Machine, &Software),
    other: (&Machine, &Software),
) -> Option<OtherMachine> {
    fn diff<T: PartialEq + Clone>(a: &Option<T>, b: &Option<T>) -> Option<T> {
        (a != b).then(|| b.clone()).flatten()
    }
    let ((a, sa), (b, sb)) = (first, other);
    let o = OtherMachine {
        machine: number,
        vendor: diff(&a.vendor, &b.vendor),
        product: diff(&a.product, &b.product),
        gpu: diff(&a.gpu, &b.gpu),
        gpus: (a.gpus != b.gpus).then_some(b.gpus),
        vram_gb: diff(&a.vram_gb, &b.vram_gb),
        cpu: diff(&a.cpu, &b.cpu),
        ram_gb: diff(&a.ram_gb, &b.ram_gb),
        ram_type: diff(&a.ram_type, &b.ram_type),
        ram_mts: diff(&a.ram_mts, &b.ram_mts),
        driver: diff(&sa.driver, &sb.driver),
        legion: (sa.legion != sb.legion).then(|| sb.legion.clone()),
    };
    let same = OtherMachine {
        machine: number,
        ..Default::default()
    };
    (o != same).then_some(o)
}

/// The CUDA runtime this binary was built with (linked statically).
#[cfg(feature = "cuda")]
fn cuda_build() -> Option<String> {
    unsafe extern "C" {
        fn cudaRuntimeGetVersion(version: *mut std::ffi::c_int) -> std::ffi::c_int;
    }
    let mut v = 0;
    // SAFETY: a plain query that needs no device.
    let ok = unsafe { cudaRuntimeGetVersion(&mut v) } == 0;
    (ok && v > 0).then(|| format!("{}.{}", v / 1000, v % 1000 / 10))
}

#[cfg(not(feature = "cuda"))]
fn cuda_build() -> Option<String> {
    None
}

#[cfg(test)]
mod tests;
