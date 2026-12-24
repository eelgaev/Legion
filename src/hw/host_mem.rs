//! Host RAM: what each memory node holds in total, and what is free on it. The host memory
//! panel (#1198) draws this against the engine's own ledger to show who fills the machine's
//! memory. sysfs and procfs reads only; a host without either reports nothing.

use std::fs;
use std::path::Path;

/// One memory node's size, in bytes. `node` is `None` for the whole host as `/proc/meminfo`
/// reports it (a single-node machine, or one where sysfs lists no nodes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeMem {
    pub node: Option<u32>,
    pub total: u64,
    /// Free to hand out now: `MemFree` per node, `MemAvailable` for the whole host (where the
    /// reclaimable page cache counts as free, so `cache` reads 0 there).
    pub free: u64,
    /// The page cache (`FilePages`), `0` where the row does not report it.
    pub cache: u64,
}

/// The host's memory nodes, in node order: one row per node where sysfs reports two or more,
/// else the whole host from `/proc/meminfo`, else nothing (a host without procfs, or a
/// container that hides it).
pub fn sample() -> Vec<NodeMem> {
    sample_in(Path::new("/"))
}

/// [`sample`] under a fixture root (`root/sys/...`, `root/proc/meminfo`).
pub fn sample_in(root: &Path) -> Vec<NodeMem> {
    let nodes = nodes_in(root);
    if nodes.len() > 1 {
        return nodes;
    }
    match fs::read_to_string(root.join("proc/meminfo"))
        .ok()
        .and_then(|text| proc_meminfo(&text))
    {
        Some(host) => vec![host],
        None => nodes,
    }
}

/// `/proc/meminfo`'s totals: the whole host as one unnumbered row, free read as
/// `MemAvailable` (a machine's true headroom is reclaimable cache, not just `MemFree`).
fn proc_meminfo(text: &str) -> Option<NodeMem> {
    let total = kbytes(text, "MemTotal:")?;
    let free = kbytes(text, "MemAvailable:")
        .or_else(|| kbytes(text, "MemFree:"))
        .unwrap_or(0);
    Some(NodeMem {
        node: None,
        total,
        free,
        cache: 0,
    })
}

/// The node directories sysfs lists, each one's `meminfo` read. A node whose `meminfo` cannot
/// be read (or says no `MemTotal`) drops out; with fewer than two left [`sample_in`] falls
/// back to the whole host.
fn nodes_in(root: &Path) -> Vec<NodeMem> {
    let dir = root.join("sys/devices/system/node");
    let mut ids: Vec<u32> = match fs::read_dir(&dir) {
        Ok(rd) => rd
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                name.strip_prefix("node")?.parse().ok()
            })
            .collect(),
        Err(_) => return Vec::new(),
    };
    ids.sort_unstable();
    ids.into_iter()
        .filter_map(|id| {
            let text = fs::read_to_string(dir.join(format!("node{id}")).join("meminfo")).ok()?;
            node_meminfo(&text, id)
        })
        .collect()
}

/// One node's `meminfo`: the rows are prefixed `Node {id} `, the values are kB.
fn node_meminfo(text: &str, id: u32) -> Option<NodeMem> {
    let key = |what: &str| format!("Node {id} {what}:");
    let total = kbytes(text, &key("MemTotal"))?;
    let free = kbytes(text, &key("MemFree")).unwrap_or(0);
    let cache = kbytes(text, &key("FilePages")).unwrap_or(0);
    Some(NodeMem {
        node: Some(id),
        total,
        free,
        cache,
    })
}

/// The value of a `Key:  N kB` line, in bytes.
fn kbytes(text: &str, key: &str) -> Option<u64> {
    text.lines()
        .find_map(|l| l.strip_prefix(key))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
        .map(|v| v << 10)
}

#[cfg(test)]
mod tests;
