//! The GPUs from the driver (NVML): memory, power limit, and what connects them to the CPU and to
//! each other. [`GpuFacts`] holds no UUID or bus address, so a recorded one can be a test file.

use nvml_wrapper::{Device, Nvml};
use serde::{Deserialize, Serialize};

use crate::hw::counters::{live, visible_gpus};
use crate::submission::GpuLink;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuFacts {
    pub name: String,
    /// The server may use it (`CUDA_VISIBLE_DEVICES`).
    pub used: bool,
    pub vram_mib: Option<u64>,
    pub power_w: Option<u32>,
    pub pcie: Option<Pcie>,
    /// Shares its memory with the CPU (GB10).
    pub unified: bool,
    /// NVLink links to the CPU, and to each other GPU: `(its number, links)`.
    pub cpu_links: u32,
    pub peer_links: Vec<(u32, u32)>,
    /// One NVLink link's speed, one direction, in MB/s.
    pub link_mb_s: Option<u64>,
    pub c2c: bool,
    pub c2c_links: Option<u32>,
    pub c2c_link_mb_s: Option<u32>,
    /// `ats`, `hmm` or `none`.
    pub addressing: Option<String>,
}

/// A card's PCIe link. A card at rest drops to generation 1 to save power, so `gen` and `lanes`
/// only mean something while it works.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pcie {
    #[serde(rename = "gen")]
    pub generation: u32,
    pub lanes: u32,
    /// The most the card and its slot can do together.
    pub gen_max: u32,
    pub lanes_max: u32,
}

impl Pcie {
    /// GB/s, about: lanes times 0.25 GB/s, doubled with each generation.
    fn speed(&self) -> u64 {
        u64::from(self.lanes) << self.generation.min(16)
    }

    /// The faster of two readings of one card.
    pub fn best(self, other: Self) -> Self {
        if other.speed() > self.speed() {
            other
        } else {
            self
        }
    }
}

/// Of several cards' links, the slowest.
pub fn slowest(links: impl IntoIterator<Item = Pcie>) -> Option<Pcie> {
    links.into_iter().min_by_key(Pcie::speed)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Driver {
    pub version: Option<String>,
    pub cuda: Option<String>,
}

impl GpuFacts {
    pub fn vram_gb(&self) -> Option<u32> {
        self.vram_mib.map(|m| (m as f64 / 1024.0).round() as u32)
    }

    /// Whether PCIe is this GPU's way to the CPU.
    pub fn on_pcie(&self) -> bool {
        !self.c2c && !self.unified && self.cpu_links == 0
    }
}

/// `RTX 4090` of `NVIDIA GeForce RTX 4090`, `V100 16GB` of `Tesla V100-SXM2-16GB`.
pub fn short_name(gpu: &str) -> String {
    let mut s = gpu;
    for brand in ["NVIDIA ", "GeForce ", "Tesla "] {
        s = s.strip_prefix(brand).unwrap_or(s);
    }
    s.split('-')
        .filter(|p| !["SXM2", "SXM3", "SXM4", "SXM5", "PCIE", "PCIe"].contains(p))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The `[machine.gpu_link]` section; `None` without a GPU. `peer_access`: whether any GPU
/// in use reaches another one's memory, as CUDA says; if not, their links are of no use.
pub fn link(gpus: &[GpuFacts], peer_access: Option<bool>) -> Option<GpuLink> {
    let first = gpus.iter().find(|g| g.used).or(gpus.first())?;
    // As vendors count: 3 links of 25.781 GB/s are 77.
    let gb = |links: u32, mb: Option<u64>| mb.map(|mb| (u64::from(links) * mb / 1000) as u32);
    let mut l = GpuLink {
        addressing: first.addressing.clone(),
        ..Default::default()
    };
    if gpus.len() > 1 {
        let peers = first.peer_links.iter().map(|p| p.1).max().unwrap_or(0);
        let how = match peer_access {
            Some(false) => "none",
            _ if peers > 0 => "nvlink",
            _ => "pcie",
        };
        l.gpu_to_gpu = Some(how.into());
        if how == "nvlink" {
            l.gpu_to_gpu_links = Some(peers);
            l.gpu_to_gpu_gb_s = gb(peers, first.link_mb_s);
            l.gpu_pairs = pairs(gpus);
        }
    }
    if first.c2c || first.unified {
        l.gpu_to_cpu = Some("nvlink-c2c".into());
        l.gpu_to_cpu_links = first.c2c_links.filter(|&n| n > 0);
        l.gpu_to_cpu_gb_s =
            (l.gpu_to_cpu_links).and_then(|n| gb(n, first.c2c_link_mb_s.map(u64::from)));
    } else if first.cpu_links > 0 {
        l.gpu_to_cpu = Some("nvlink".into());
        l.gpu_to_cpu_links = Some(first.cpu_links);
        l.gpu_to_cpu_gb_s = gb(first.cpu_links, first.link_mb_s);
    } else {
        l.gpu_to_cpu = Some("pcie".into());
        set_pcie(&mut l, slowest(used_pcie(gpus)));
    }
    Some(l)
}

/// The PCIe links of the cards the server uses (all, if it uses none), in order.
pub fn used_pcie(gpus: &[GpuFacts]) -> Vec<Pcie> {
    let any = gpus.iter().any(|g| g.used);
    (gpus.iter())
        .filter(|g| (g.used || !any) && g.on_pcie())
        .filter_map(|g| g.pcie)
        .collect()
}

/// Fills the four `pcie_*` fields.
pub fn set_pcie(l: &mut GpuLink, p: Option<Pcie>) {
    let some = |v: u32| (v > 0).then_some(v);
    l.pcie_gen = p.and_then(|p| some(p.generation));
    l.pcie_lanes = p.and_then(|p| some(p.lanes));
    l.pcie_gen_max = p.and_then(|p| some(p.gen_max));
    l.pcie_lanes_max = p.and_then(|p| some(p.lanes_max));
}

/// The GPUs that have one NVLink partner each, two by two.
fn pairs(gpus: &[GpuFacts]) -> Vec<[u32; 2]> {
    let partner = |i: usize| match gpus[i].peer_links.as_slice() {
        [(p, _)] => Some(*p as usize),
        _ => None,
    };
    (0..gpus.len())
        .filter_map(|i| {
            let p = partner(i)?;
            (i < p && p < gpus.len() && partner(p) == Some(i)).then_some([i as u32, p as u32])
        })
        .collect()
}

/// Every GPU the driver has, in its order; the first `in_use` visible ones are `used`. Without a
/// driver: none.
pub fn detect(in_use: u32) -> (Vec<GpuFacts>, Driver) {
    let Ok(nvml) = Nvml::init() else {
        return Default::default();
    };
    let driver = Driver {
        version: nvml.sys_driver_version().ok(),
        cuda: nvml.sys_cuda_driver_version().ok().map(|v| {
            format!(
                "{}.{}",
                nvml_wrapper::cuda_driver_version_major(v),
                nvml_wrapper::cuda_driver_version_minor(v)
            )
        }),
    };
    let devices: Vec<Device<'_>> = (0..nvml.device_count().unwrap_or(0))
        .filter_map(|i| nvml.device_by_index(i).ok())
        .collect();
    let bus_ids: Vec<String> = devices
        .iter()
        .map(|d| {
            d.pci_info()
                .map(|p| p.bus_id.to_ascii_lowercase())
                .unwrap_or_default()
        })
        .collect();
    let uuids: Vec<String> = devices
        .iter()
        .map(|d| d.uuid().unwrap_or_default())
        .collect();
    let spec = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let used: Vec<u32> = visible_gpus(spec.as_deref(), &uuids)
        .into_iter()
        .take(in_use as usize)
        .collect();
    let gpus = devices
        .iter()
        .enumerate()
        .map(|(i, d)| facts(&nvml, d, &bus_ids, used.contains(&(i as u32))))
        .collect();
    (gpus, driver)
}

fn facts(nvml: &Nvml, d: &Device<'_>, bus_ids: &[String], used: bool) -> GpuFacts {
    use nvml_wrapper_sys::bindings::field_id::{
        NVML_FI_DEV_NVLINK_SPEED_MBPS_COMMON, NVML_FI_DEV_NVLINK_SPEED_MBPS_L0,
    };
    let links = live::link_count(d);
    let info = live::probe(nvml, d, links, bus_ids);
    let mut peer_links: Vec<(u32, u32)> = Vec::new();
    for l in 0..links {
        let remote = d.link_wrapper_for(l).remote_pci_info().ok();
        let peer = remote.and_then(|p| {
            let id = p.bus_id.to_ascii_lowercase();
            bus_ids.iter().position(|b| *b == id)
        });
        if let Some(p) = peer.map(|p| p as u32) {
            match peer_links.iter_mut().find(|x| x.0 == p) {
                Some(x) => x.1 += 1,
                None => peer_links.push((p, 1)),
            }
        }
    }
    let field = |f: u32| live::field_u64(nvml, d, f, 0).filter(|&v| v > 0);
    GpuFacts {
        used,
        vram_mib: d.memory_info().ok().map(|m| m.total >> 20),
        power_w: d.power_management_limit().ok().map(|mw| mw / 1000),
        pcie: d
            .current_pcie_link_gen()
            .ok()
            .zip(d.current_pcie_link_width().ok())
            .map(|(generation, lanes)| Pcie {
                generation,
                lanes,
                gen_max: info.pcie_max_gen.unwrap_or(0),
                lanes_max: info.pcie_max_width.unwrap_or(0),
            }),
        unified: info.unified,
        cpu_links: info.cpu_links(),
        peer_links,
        link_mb_s: (links > 0)
            .then(|| {
                field(NVML_FI_DEV_NVLINK_SPEED_MBPS_L0)
                    .or_else(|| field(NVML_FI_DEV_NVLINK_SPEED_MBPS_COMMON))
            })
            .flatten(),
        c2c: info.has_c2c(),
        c2c_links: info.c2c_links,
        c2c_link_mb_s: info.c2c_max_mb_s,
        addressing: addressing(nvml, d).or_else(|| {
            // An older driver does not say; POWER9 with NVLink to the CPU has ATS.
            (info.cpu_links() > 0).then(|| "ats".into())
        }),
        name: info.name,
    }
}

/// How the GPU reads the host's own memory (`Addressing Mode` in `nvidia-smi -q`).
fn addressing(nvml: &Nvml, d: &Device<'_>) -> Option<String> {
    use nvml_wrapper_sys::bindings::{
        nvmlDeviceAddressingMode_t,
        nvmlDeviceAddressingModeType_t_NVML_DEVICE_ADDRESSING_MODE_ATS as ATS,
        nvmlDeviceAddressingModeType_t_NVML_DEVICE_ADDRESSING_MODE_HMM as HMM,
        nvmlDeviceAddressingModeType_t_NVML_DEVICE_ADDRESSING_MODE_NONE as NONE,
    };
    let f = nvml.lib().nvmlDeviceGetAddressingMode.as_ref().ok()?;
    let mut mode = nvmlDeviceAddressingMode_t {
        // NVML_STRUCT_VERSION(DeviceAddressingMode, 1)
        version: size_of::<nvmlDeviceAddressingMode_t>() as u32 | (1 << 24),
        value: 0,
    };
    // SAFETY: a versioned struct NVML fills in place; the handle is the live device's.
    if unsafe { f(d.handle(), &mut mode) } != 0 {
        return None;
    }
    match mode.value {
        ATS => Some("ats".into()),
        HMM => Some("hmm".into()),
        NONE => Some("none".into()),
        _ => None,
    }
}

/// Only the PCIe links of the cards in use, for a look while a test runs.
pub fn pcie_now(in_use: u32) -> Vec<Pcie> {
    used_pcie(&detect(in_use).0)
}
