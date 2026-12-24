//! Main memory: its size from `/proc/meminfo`, type and speed from what udev read out of the
//! firmware's tables at boot (`/run/udev/data/+dmi:id`; not on POWER, not inside a container).

use std::path::Path;

use super::read as file;
use crate::hw::numa::Topology;

const GIB: u64 = 1 << 30;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Ram {
    pub gb: Option<u32>,
    pub kind: Option<String>,
    /// Configured speed in MT/s.
    pub mts: Option<u32>,
}

pub fn read(root: &Path) -> Ram {
    let udev = file(root, "run/udev/data/+dmi:id").unwrap_or_default();
    let modules = modules(&udev);
    let seen = usable(root);
    let installed: u64 = modules.iter().map(|m| m.size).sum();
    Ram {
        // The modules' own sizes, unless they do not cover what the kernel has.
        gb: if installed >= seen.unwrap_or(1) {
            u32::try_from(installed / GIB).ok()
        } else {
            seen.map(installed_gb)
        },
        kind: (modules.iter())
            .find_map(|m| m.kind.clone())
            .and_then(|k| crate::submission::clean(&k)),
        // Mixed modules all run at the slowest one's speed.
        mts: modules.iter().filter_map(|m| m.mts).min(),
    }
}

#[derive(Debug, Default)]
struct Module {
    size: u64,
    kind: Option<String>,
    mts: Option<u32>,
}

/// The filled slots. Only these three properties are looked at: the same file has the modules'
/// serial numbers.
fn modules(udev: &str) -> Vec<Module> {
    let mut out: std::collections::BTreeMap<u32, Module> = Default::default();
    for line in udev.lines() {
        let Some((n, (key, value))) = line
            .strip_prefix("E:MEMORY_DEVICE_")
            .and_then(|l| l.split_once('_'))
            .and_then(|(n, l)| Some((n.parse().ok()?, l.split_once('=')?)))
        else {
            continue;
        };
        let m = out.entry(n).or_default();
        match key {
            "SIZE" => m.size = value.parse().unwrap_or(0),
            "TYPE" => m.kind = Some(value.to_string()),
            "CONFIGURED_SPEED_MTS" => m.mts = value.parse().ok().filter(|&v| v > 0),
            _ => {}
        }
    }
    out.into_values().filter(|m| m.size > 0).collect()
}

/// The memory the kernel manages. On an AC922 `MemTotal` counts the GPUs' memory too (memory nodes
/// without CPUs), so there the nodes with CPUs are added up.
fn usable(root: &Path) -> Option<u64> {
    let total = file(root, "proc/meminfo").and_then(|t| {
        let line = t.lines().find_map(|l| l.strip_prefix("MemTotal:"))?;
        let kb: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
        Some(kb * 1024)
    })?;
    let nodes = nodes(root);
    let gpu_nodes = nodes.iter().any(|n| n.0 == 0 && n.1 > 0);
    let with_cpus: u64 = nodes.iter().filter(|n| n.0 > 0).map(|n| n.1).sum();
    Some(if gpu_nodes && with_cpus > 0 {
        with_cpus.min(total)
    } else {
        total
    })
}

/// Each memory node's CPUs and bytes.
fn nodes(root: &Path) -> Vec<(usize, u64)> {
    let dir = root.join("sys/devices/system/node");
    if !dir.is_dir() {
        return Vec::new();
    }
    Topology::from_sysfs(&dir).map_or_else(
        |_| Vec::new(),
        |t| {
            (t.nodes.iter())
                .map(|n| (n.cpus.len(), n.mem_total))
                .collect()
        },
    )
}

/// How many memory nodes have CPUs (sockets, mostly).
pub fn cpu_nodes(root: &Path) -> usize {
    nodes(root).iter().filter(|n| n.0 > 0).count()
}

/// The installed size behind what the kernel has left after firmware and its own tables: the next
/// size modules come in.
fn installed_gb(bytes: u64) -> u32 {
    let gb = bytes.div_ceil(GIB);
    let step = match gb {
        0..=16 => 2,
        17..=64 => 8,
        65..=256 => 16,
        _ => 32,
    };
    (gb.div_ceil(step) * step) as u32
}
