//! The CPU: its name from `/proc/cpuinfo`, sockets, cores and threads from sysfs.

use std::collections::BTreeSet;
use std::path::Path;

use super::read as file;
use crate::hw::numa::parse_cpulist;
use crate::submission::clean;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Cpu {
    pub name: Option<String>,
    pub sockets: Option<u32>,
    pub cores: Option<u32>,
    /// Threads per core switched on now, and the most the CPU has.
    pub smt: Option<u32>,
    pub smt_max: Option<u32>,
}

pub fn read(root: &Path) -> Cpu {
    let info = file(root, "proc/cpuinfo").unwrap_or_default();
    let dir = "sys/devices/system/cpu";
    let list = |name: &str| {
        file(root, &format!("{dir}/{name}")).map_or_else(Vec::new, |s| parse_cpulist(&s))
    };
    // A CPU that is switched off has no topology folder.
    let (mut sockets, mut cores) = (BTreeSet::new(), BTreeSet::new());
    let mut smt = 0;
    let present = list("present");
    for cpu in &present {
        let topology = |name: &str| file(root, &format!("{dir}/cpu{cpu}/topology/{name}"));
        let Some(siblings) = topology("thread_siblings_list") else {
            continue;
        };
        let siblings = parse_cpulist(&siblings);
        smt = smt.max(siblings.len() as u32);
        cores.insert(siblings);
        sockets.extend(topology("physical_package_id"));
    }
    let count = |n: usize| (n > 0).then_some(n as u32);
    let cores = count(cores.len());
    let smt = (smt > 0).then_some(smt);
    Cpu {
        name: name(&info),
        sockets: count(sockets.len()),
        cores,
        smt,
        // All threads the CPU has, over its cores (rounded up: some cores may have only one).
        smt_max: smt
            .zip(cores)
            .map(|(now, cores)| now.max((present.len() as u32).div_ceil(cores))),
    }
}

/// The CPU's name in `/proc/cpuinfo`: `model name` (x86), `cpu` (POWER), or the core types on ARM,
/// which the kernel gives as numbers only.
pub fn name(cpuinfo: &str) -> Option<String> {
    let values = |key: &str| {
        cpuinfo
            .lines()
            .filter_map(|l| l.split_once(':'))
            .filter(|(k, _)| k.trim() == key)
            .map(|(_, v)| v.trim().to_string())
            .collect::<Vec<_>>()
    };
    if let Some(model) = values("model name").first() {
        return x86(model);
    }
    if let Some(cpu) = values("cpu").first() {
        return clean(cpu.split(',').next()?);
    }
    let maker = values("CPU implementer").first()?.clone();
    let parts: BTreeSet<&str> = values("CPU part")
        .iter()
        .filter_map(|p| arm(&maker, p))
        .collect();
    // The big cores (Cortex-X) first.
    let names: Vec<&str> = parts.into_iter().rev().collect();
    clean(&names.join(" / "))
}

/// `Intel(R) Core(TM) i7-3770 CPU @ 3.40GHz` is a `Intel Core i7-3770`.
fn x86(model: &str) -> Option<String> {
    let model = model.split('@').next()?;
    let model = clean(model)?;
    let words: Vec<&str> = model
        .split(' ')
        .filter(|w| !w.ends_with("-Core") && !["CPU", "Processor"].contains(w))
        .collect();
    clean(&words.join(" "))
}

/// The core types this project has met or expects next to an NVIDIA GPU (the numbers `lscpu` and
/// the kernel's `cputype.h` use).
fn arm(maker: &str, part: &str) -> Option<&'static str> {
    if maker != "0x41" {
        return None;
    }
    Some(match part {
        "0xd0c" => "Neoverse-N1",
        "0xd40" => "Neoverse-V1",
        "0xd49" => "Neoverse-N2",
        "0xd4f" => "Neoverse-V2",
        "0xd83" => "Neoverse-V3AE",
        "0xd84" => "Neoverse-V3",
        "0xd8e" => "Neoverse-N3",
        "0xd42" => "Cortex-A78AE",
        "0xd81" => "Cortex-A720",
        "0xd82" => "Cortex-X4",
        "0xd85" => "Cortex-X925",
        "0xd87" => "Cortex-A725",
        _ => return None,
    })
}
