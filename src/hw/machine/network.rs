//! The network between the machines: what the server's connection really runs over, then that one
//! card's type and speed from sysfs. The interface's name and address stay here.

use std::net::IpAddr;
use std::path::Path;

use super::read as file;
use crate::submission::Network;

/// The connection the server made to the other machines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InUse {
    /// The RDMA devices (`/sys/class/infiniband/<name>`), the second one of `--tp-rails 2` too.
    Rdma(Vec<String>),
    /// TCP over this network interface (`/sys/class/net/<name>`), where it is known.
    Tcp(Option<String>),
}

pub fn read(root: &Path, used: &InUse) -> Network {
    match used {
        InUse::Rdma(devices) => rdma(root, devices),
        InUse::Tcp(interface) => tcp(root, interface.as_deref()),
    }
}

fn rdma(root: &Path, devices: &[String]) -> Network {
    let mut n = Network {
        used: "rdma".into(),
        ..Default::default()
    };
    let Some(first) = devices.first() else {
        return n;
    };
    let dir = format!("sys/class/infiniband/{first}");
    n.kind = match file(root, &format!("{dir}/ports/1/link_layer")).as_deref() {
        Some("Ethernet") => Some("roce".into()),
        Some("InfiniBand") => Some("infiniband".into()),
        _ => None,
    };
    // `200 Gb/sec (2X NDR)`
    n.gbit = file(root, &format!("{dir}/ports/1/rate"))
        .and_then(|r| r.split_whitespace().next()?.parse::<f64>().ok())
        .map(|r| r as u32);
    n.card = card(root, &dir);
    // Both rails of `--tp-rails 2` are one port and one cable ([`crate::tp_net`]).
    n.links = Some(1);
    n
}

fn tcp(root: &Path, interface: Option<&str>) -> Network {
    let mut n = Network {
        used: "tcp".into(),
        ..Default::default()
    };
    let Some(dir) = interface.map(|i| format!("sys/class/net/{i}")) else {
        return n;
    };
    // ARPHRD_INFINIBAND
    n.kind = match file(root, &format!("{dir}/type")).as_deref() {
        Some("32") => Some("infiniband".into()),
        Some("1") => Some("ethernet".into()),
        _ => None,
    };
    // Mbit/s; -1 without a cable, nothing on Wi-Fi.
    n.gbit = file(root, &format!("{dir}/speed"))
        .and_then(|s| s.parse::<i64>().ok())
        .filter(|&s| s >= 1000)
        .map(|s| (s / 1000) as u32);
    n.card = card(root, &dir);
    n.links = Some(1);
    n
}

/// The card's name by its PCI ids (NVIDIA/Mellanox ConnectX, the ones people link machines with).
fn card(root: &Path, dir: &str) -> Option<String> {
    let id = |f: &str| file(root, &format!("{dir}/device/{f}"));
    if id("vendor")? != "0x15b3" {
        return None;
    }
    let name = match id("device")?.as_str() {
        "0x1013" | "0x1014" => "ConnectX-4",
        "0x1015" | "0x1016" => "ConnectX-4 Lx",
        "0x1017" | "0x1018" => "ConnectX-5",
        "0x1019" | "0x101a" => "ConnectX-5 Ex",
        "0x101b" | "0x101c" => "ConnectX-6",
        "0x101d" | "0x101e" => "ConnectX-6 Dx",
        "0x101f" => "ConnectX-6 Lx",
        "0x1021" => "ConnectX-7",
        "0x1023" => "ConnectX-8",
        "0xa2d6" => "BlueField-2",
        "0xa2dc" => "BlueField-3",
        _ => return None,
    };
    Some(name.into())
}

/// The name of the interface with address `ip`.
pub fn interface_of(ip: IpAddr) -> Option<String> {
    nix::ifaddrs::getifaddrs().ok()?.find_map(|i| {
        let a = i.address?;
        let have = (a.as_sockaddr_in().map(|a| IpAddr::V4(a.ip())))
            .or_else(|| a.as_sockaddr_in6().map(|a| IpAddr::V6(a.ip())))?;
        (have == ip).then_some(i.interface_name)
    })
}
