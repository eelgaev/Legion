//! The block device a directory lives on, and the kernel's byte counters for it: what the
//! cold tier's panel (#1198) reads to show where the tier's bytes actually go. The device is
//! resolved once per path (`st_dev` through `/sys/dev/block`, walking up to the whole disk);
//! the counters are a line of `/proc/diskstats` per snapshot. sysfs and procfs queries only.

use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// A whole block device: what [`device_of`] resolves a directory to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Disk {
    /// The device's name (`nvme0n1`, `sda`).
    pub name: String,
    /// The model the vendor string carries (`Dell Express Flash PM1725b`), `None` where sysfs
    /// does not say; a roofline's key for the disk, alongside [`crate::hw::roofline::lookup`].
    pub model: Option<String>,
    /// Major and minor, as `/proc/diskstats`'s first two fields name the row.
    pub dev: (u32, u32),
    /// Whether the queue says the device spins. `None` when sysfs does not say.
    pub rotational: Option<bool>,
    /// The members of a striped volume (`md`/`dm` over several disks): every member's
    /// `(major, minor, name)` diskstats row, added up by [`counters_of`] to put the bytes on
    /// the media. Empty for a plain disk, a partition, or a volume that resolves to one disk
    /// - then the row named by `dev`/`name` stands alone.
    pub members: Vec<(u32, u32, String)>,
}

/// The block device `path` (a file or a directory) sits on, or `None` when the path does not
/// exist, lives on a filesystem with no backing block device (tmpfs, overlay), or the device
/// node is not under `/sys/dev/block`. `sysroot` is `/sys` (a fixture in tests).
pub fn device_of(path: &Path, sysroot: &Path) -> Option<Disk> {
    let meta = fs::metadata(path).ok()?;
    let (major, minor) = split_dev(meta.dev());
    let link = sysroot.join("dev/block").join(format!("{major}:{minor}"));
    let node = fs::canonicalize(link).ok()?;
    Some(whole_disk(&node))
}

/// The whole disk a `/sys/block/...` node stands for: a partition gives way to its parent
/// disk, a logical volume (`dm-2`) gives way to the slaves whose diskstats rows count the
/// bytes on the media rather than the mapped request. A volume over several disks (md, dm
/// stripes) keeps every member in [`Disk::members`], so one member's traffic never reads as
/// the volume idle; one member, and it stands as the disk itself. The AC922 tier sits on a
/// bare NVMe namespace, where there is one disk and no members.
pub fn whole_disk(node: &Path) -> Disk {
    let mut node = node.to_path_buf();
    loop {
        if fs::metadata(node.join("partition")).is_ok() {
            if let Some(p) = node.parent() {
                node = p.to_path_buf();
                continue;
            }
            break;
        }
        let slaves: Vec<std::path::PathBuf> = fs::read_dir(node.join("slaves"))
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .map(|e| e.path().canonicalize().unwrap_or_else(|_| e.path()))
            .collect();
        match slaves.len() {
            0 => break,
            // A striped volume: resolve every member up from a partition to its disk, and
            // keep the whole set. The rows live under `/sys/block`, so take that root from
            // a member's own path rather than the caller's node, which sits deeper.
            n if n > 1 => {
                let mut members: Vec<(u32, u32, String)> = Vec::new();
                let mut disks: Vec<PathBuf> = Vec::new();
                for s in &slaves {
                    let s = if fs::metadata(s.join("partition")).is_ok() {
                        s.parent()
                            .map(|p| p.to_path_buf())
                            .unwrap_or_else(|| s.clone())
                    } else {
                        s.clone()
                    };
                    let Some(name) = s.file_name().map(|n| n.to_string_lossy().into_owned()) else {
                        continue;
                    };
                    let dev = fs::read_to_string(s.join("dev"))
                        .ok()
                        .and_then(|x| {
                            let (a, b) = x.trim().split_once(':')?;
                            Some((a.parse().ok()?, b.parse().ok()?))
                        })
                        .unwrap_or((0, 0));
                    disks.push(s);
                    members.push((dev.0, dev.1, name));
                }
                members.sort();
                members.dedup();
                if members.len() > 1 {
                    let mut disk = disk_at(&node);
                    disk.members = members;
                    return disk;
                }
                // One whole disk under the volume (two of its partitions, say): step onto the
                // member's own resolved disk node. Deriving it from a slave again could join
                // the disk name onto the disk (`block/sda/sda`), which matches nothing.
                node = disks.into_iter().next().unwrap_or_default();
                continue;
            }
            _ => {
                node = slaves.into_iter().next().unwrap_or(node);
                continue;
            }
        }
    }
    disk_at(&node)
}

/// The disk a resolved `/sys/block/<name>` node describes.
fn disk_at(node: &Path) -> Disk {
    let name = node
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    // The model hangs off the PCI device directory: beside the disk for SCSI (`sd`) and an
    // AIC card, one level up for a bare NVMe namespace whose node is `block/nvme0n1`.
    let model = ["device/model", "../device/model"]
        .iter()
        .find_map(|f| fs::read_to_string(node.join(f)).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    // The disk's own device number: diskstats names its row by it, not by the partition's or
    // the dm's `st_dev` the caller entered with.
    let dev = fs::read_to_string(node.join("dev"))
        .ok()
        .and_then(|s| {
            let (a, b) = s.trim().split_once(':')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .unwrap_or((0, 0));
    let rotational = fs::read_to_string(node.join("queue/rotational"))
        .ok()
        .map(|s| s.trim() == "1");
    Disk {
        name,
        model,
        dev,
        rotational,
        members: Vec::new(),
    }
}

/// Kernel `huge_encode_dev` in reverse: the major sits in bits 8-11 and 32-63, the minor
/// in bits 0-7 and 12-31. A plain shift would put an `nvme0n1p1`'s minor out of reach.
fn split_dev(dev: u64) -> (u32, u32) {
    let major = (((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff)) as u32;
    let minor = (((dev & 0xff) | ((dev >> 12) & !0xff)) as u32) & 0xffff_ffff;
    (major, minor)
}

/// A device's cumulative IO, as `/proc/diskstats` reports it (sectors of 512 bytes since
/// boot; the kernel's own accounting, so it covers every writer of the device, not just
/// this process).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counters {
    pub reads_completed: u64,
    pub sectors_read: u64,
    pub writes_completed: u64,
    pub sectors_written: u64,
}

impl Counters {
    pub fn read_bytes(&self) -> u64 {
        self.sectors_read.saturating_mul(512)
    }

    pub fn write_bytes(&self) -> u64 {
        self.sectors_written.saturating_mul(512)
    }
}

/// The diskstats for `disk`: its whole-device row, or every member row summed for a striped
/// volume. `None` when no row answers - absent or malformed. `procroot` is `/proc` (a fixture
/// in tests). A member row missing from the text still lets the others stand; none found
/// reads as no counters rather than as zero traffic.
pub fn counters_of(disk: &Disk, procroot: &Path) -> Option<Counters> {
    let stats = fs::read_to_string(procroot.join("diskstats")).ok()?;
    stats_of(&stats, disk)
}

/// The parsing of [`counters_of`], over the diskstats text.
pub fn stats_of(stats: &str, disk: &Disk) -> Option<Counters> {
    if !disk.members.is_empty() {
        let mut out: Option<Counters> = None;
        for m in &disk.members {
            if let Some(c) = stats_of_row(stats, m.0, &m.2) {
                let o = out.get_or_insert(Counters::default());
                o.reads_completed += c.reads_completed;
                o.sectors_read += c.sectors_read;
                o.writes_completed += c.writes_completed;
                o.sectors_written += c.sectors_written;
            }
        }
        return out;
    }
    stats_of_row(stats, disk.dev.0, &disk.name)
}

/// One diskstats row, keyed by major and the name diskstats carries (two disks of the same
/// major are told apart by the name; the minor of a whole disk is 0 on every scheme worth
/// reading, so the pair pins the row without needing it).
fn stats_of_row(stats: &str, major: u32, name: &str) -> Option<Counters> {
    for line in stats.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 10 || f[0].parse::<u32>() != Ok(major) {
            continue;
        }
        // The whole disk: the name diskstats carries for our major:minor, or the one under
        // the partition's device directory (multipath and md keep their own rows; the sum
        // over a device's rows would double-count, so only the disk's row is read).
        if f[2] != name {
            continue;
        }
        let n = |i: usize| f.get(i).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        return Some(Counters {
            reads_completed: n(3),
            sectors_read: n(5),
            writes_completed: n(7),
            sectors_written: n(9),
        });
    }
    None
}

#[cfg(test)]
mod tests;
