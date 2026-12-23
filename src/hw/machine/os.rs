//! Distribution, kernel version and whether this is a container.

use std::path::Path;

use super::read as file;
use crate::submission::clean;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Os {
    pub distro: Option<String>,
    pub kernel: Option<String>,
    pub container: bool,
}

pub fn read(root: &Path) -> Os {
    let release = file(root, "etc/os-release")
        .or_else(|| file(root, "usr/lib/os-release"))
        .unwrap_or_default();
    let field = |key: &str| {
        release
            .lines()
            .filter_map(|l| l.split_once('='))
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v.trim_matches(['"', '\'']).to_string())
            .filter(|v| !v.is_empty())
    };
    let distro = field("NAME").map(|name| match field("VERSION_ID") {
        Some(v) => format!("{name} {v}"),
        None => name,
    });
    Os {
        distro: distro.and_then(|d| clean(&d)),
        kernel: file(root, "proc/sys/kernel/osrelease").and_then(|v| version(&v)),
        container: [
            ".dockerenv",
            "run/.containerenv",
            "run/systemd/container",
            "run/host/container-manager",
        ]
        .iter()
        .any(|f| root.join(f).exists()),
    }
}

/// `6.17.0` of `6.17.0-1018-nvidia`: what follows is up to whoever built the kernel, and may be
/// their name.
fn version(release: &str) -> Option<String> {
    let end = release
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(release.len());
    let v = release[..end].trim_end_matches('.');
    (!v.is_empty()).then(|| v.to_string())
}
