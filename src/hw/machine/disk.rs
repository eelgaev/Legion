//! The disks something is streamed from or stored on. Only those are looked at, starting from a
//! path the server uses; without one, nothing here runs.

use std::path::{Path, PathBuf};

use super::read as file;
use crate::hw::disk::{Disk as Device, device_of};
use crate::submission::{Disk, clean};

pub fn read(root: &Path, used: &[(&'static str, PathBuf)]) -> Vec<Disk> {
    let sys = root.join("sys");
    (used.iter())
        .map(|(used_for, path)| match device_of(path, &sys) {
            Some(d) => describe(root, used_for, &d),
            // Btrfs and network folders have no block device of their own to follow.
            None => Disk {
                used_for: (*used_for).into(),
                ..Default::default()
            },
        })
        .collect()
}

/// One disk (`/sys/block/<name>`), or a volume over several.
pub fn describe(root: &Path, used_for: &str, d: &Device) -> Disk {
    let names: Vec<&str> = match d.members.as_slice() {
        [] => vec![&d.name],
        m => m.iter().map(|m| m.2.as_str()).collect(),
    };
    let at = |name: &str, f: &str| file(root, &format!("sys/block/{name}/{f}"));
    let model = at(names[0], "device/model").and_then(|m| clean(&m));
    // Sectors of 512 bytes whatever the disk's own; sizes on the box are in 10^9 bytes.
    let sectors: u64 = (names.iter())
        .filter_map(|n| at(n, "size")?.parse::<u64>().ok())
        .sum();
    Disk {
        used_for: used_for.into(),
        model: model.map(|m| match names.len() {
            1 => m,
            n => format!("{n}x {m}"),
        }),
        size_gb: Some((sectors * 512 / 1_000_000_000) as u32).filter(|&s| s > 0),
        link: link(root, names[0]),
    }
}

/// `PCIe 4.0 x4` for NVMe; `SATA` or `USB` from the device's place in sysfs.
fn link(root: &Path, name: &str) -> Option<String> {
    let at = |f: &str| file(root, &format!("sys/block/{name}/device/device/{f}"));
    if name.starts_with("nvme") {
        let speed = at("current_link_speed")?;
        let gen_ = pcie_gen(&speed)?;
        let lanes: u32 = at("current_link_width")?.parse().ok()?;
        return Some(format!("PCIe {gen_}.0 x{lanes}"));
    }
    let place = std::fs::canonicalize(root.join("sys/block").join(name)).ok()?;
    let place = place.to_string_lossy();
    if place.contains("/usb") {
        Some("USB".into())
    } else if place.contains("/ata") {
        Some("SATA".into())
    } else {
        None
    }
}

/// The PCIe generation of a sysfs link speed, `16.0 GT/s PCIe`.
pub fn pcie_gen(speed: &str) -> Option<u32> {
    Some(match speed.split_whitespace().next()? {
        "2.5" => 1,
        "5.0" | "5" => 2,
        "8.0" | "8" => 3,
        "16.0" | "16" => 4,
        "32.0" | "32" => 5,
        "64.0" | "64" => 6,
        _ => return None,
    })
}
