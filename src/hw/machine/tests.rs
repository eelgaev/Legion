//! The recorded machines of `tests/data/machines`, unpacked into a folder that stands in for `/`.

use std::path::PathBuf;

use super::gpus::{Driver, Pcie, link, set_pcie, slowest};
use super::*;
use crate::hw::disk::Disk as Device;
use crate::submission::{Disk, GpuLink, Network, private};

struct Recorded {
    dir: tempfile::TempDir,
    gpus: Vec<GpuFacts>,
}

impl Recorded {
    fn root(&self) -> &Path {
        self.dir.path()
    }

    fn write(&self, file: &str, text: &str) {
        let path = self.root().join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }
}

/// `a{0-3}/b` as four paths.
fn expand(path: &str) -> Vec<String> {
    let Some((before, rest)) = path.split_once('{') else {
        return vec![path.into()];
    };
    let (range, after) = rest.split_once('}').unwrap();
    let (a, b) = range.split_once('-').unwrap();
    (a.parse::<u32>().unwrap()..=b.parse().unwrap())
        .map(|i| format!("{before}{i}{after}"))
        .collect()
}

fn recorded(name: &str) -> Recorded {
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/machines");
    let gpus = fs::read_to_string(data.join(format!("{name}.gpus.json"))).unwrap();
    let r = Recorded {
        dir: tempfile::tempdir().unwrap(),
        gpus: serde_json::from_str(&gpus).unwrap(),
    };
    let text = fs::read_to_string(data.join(format!("{name}.txt"))).unwrap();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if let Some(path) = line.strip_suffix(" <<") {
            let long: Vec<&str> = lines.by_ref().take_while(|l| *l != ">>").collect();
            r.write(path, &long.join("\n"));
        } else if let Some((path, target)) = line.split_once(" -> ") {
            let link = r.root().join(path);
            fs::create_dir_all(link.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(r.root().join(target), link).unwrap();
        } else {
            let (path, text) = line.split_once(": ").unwrap();
            for p in expand(path) {
                r.write(&p, &text.replace("\\n", "\n"));
            }
        }
    }
    r
}

fn alone(gpus: u32) -> InUse {
    InUse {
        machines: 1,
        gpus,
        numa: Some("auto".into()),
        ..Default::default()
    }
}

fn some(s: &str) -> Option<String> {
    Some(s.into())
}

#[test]
fn a_self_built_pc_with_an_rtx_4090() {
    let r = recorded("rtx4090-pc");
    let m = collect(r.root(), &r.gpus, &alone(1));
    let want = Machine {
        name: "RTX 4090".into(),
        // The system's own name is a placeholder, so this is the mainboard.
        vendor: some("ASUSTeK COMPUTER INC."),
        product: some("ROG STRIX X670E-E GAMING WIFI"),
        machines: 1,
        gpu: some("NVIDIA GeForce RTX 4090"),
        gpus: 1,
        gpus_used: 1,
        vram_gb: Some(24),
        memory: some("separate"),
        power_w: Some(450),
        cpu: some("AMD Ryzen 9 7950X3D"),
        sockets: Some(1),
        cores: Some(16),
        smt: Some(2),
        smt_max: Some(2),
        ram_gb: Some(128),
        gpu_link: Some(GpuLink {
            gpu_to_cpu: some("pcie"),
            // At rest; `legion bench` asks again under load.
            pcie_gen: Some(1),
            pcie_lanes: Some(16),
            pcie_gen_max: Some(4),
            pcie_lanes_max: Some(16),
            addressing: some("hmm"),
            ..Default::default()
        }),
        ..Default::default()
    };
    assert_eq!(m, want);
    let s = software(r.root(), "a49f607b", &Driver::default());
    assert_eq!(s.distro, some("Ubuntu 26.04"));
    // Without the builder's suffix.
    assert_eq!(s.kernel, some("7.3.6"));
    assert!(s.container);
}

#[test]
fn a_gb10_has_one_memory() {
    let r = recorded("gb10");
    let m = collect(r.root(), &r.gpus, &alone(1));
    assert_eq!(m.name, "GB10");
    assert_eq!(m.vendor, some("GIGABYTE"));
    assert_eq!(m.product, some("AI TOP ATOM"));
    assert_eq!(m.family, some("DGX Spark"));
    assert_eq!(m.memory, some("shared"));
    assert_eq!((m.vram_gb, m.ram_gb), (Some(128), Some(128)));
    assert_eq!((m.ram_type, m.ram_mts), (some("LPDDR5"), Some(8533)));
    assert_eq!(m.cpu, some("Cortex-X925 / Cortex-A725"));
    assert_eq!((m.sockets, m.cores), (Some(1), Some(20)));
    assert_eq!((m.smt, m.smt_max), (Some(1), Some(1)));
    assert_eq!(m.power_w, None);
    // NVML's PCIe figures mean nothing for a GPU inside the chip.
    let l = m.gpu_link.unwrap();
    assert_eq!(l.gpu_to_cpu, some("nvlink-c2c"));
    assert_eq!((l.pcie_gen, l.pcie_gen_max), (None, None));
    assert_eq!(l.addressing, some("ats"));
    assert_eq!((m.network, m.disk), (None, vec![]));
}

/// Two GIGABYTE AI TOP ATOM with one cable, RoCE 200 Gbit/s.
#[test]
fn two_gb10_and_their_network() {
    let r = recorded("gb10");
    let over = |n| InUse {
        machines: 2,
        network: Some(n),
        ..alone(1)
    };
    let two_rails = network::InUse::Rdma(vec!["rocep1s0f1".into(), "roceP2p1s0f1".into()]);
    let m = collect(r.root(), &r.gpus, &over(two_rails));
    assert_eq!((m.name.as_str(), m.machines, m.gpus), ("2x GB10", 2, 1));
    let rdma = Network {
        used: "rdma".into(),
        kind: some("roce"),
        card: some("ConnectX-7"),
        gbit: Some(200),
        // Two RDMA devices, one port, one cable.
        links: Some(1),
    };
    assert_eq!(m.network, Some(rdma.clone()));
    let tcp = network::InUse::Tcp(some("enp1s0f1np1"));
    let want = Network {
        used: "tcp".into(),
        kind: some("ethernet"),
        ..rdma
    };
    let m = collect(r.root(), &r.gpus, &over(tcp));
    assert_eq!(m.network, Some(want));
    // The slow port; the interface is not known.
    let n = network::read(r.root(), &network::InUse::Tcp(some("enP7s7")));
    assert_eq!((n.gbit, n.card), (Some(1), None));
    let n = network::read(r.root(), &network::InUse::Tcp(None));
    assert_eq!((n.used.as_str(), n.gbit, n.links), ("tcp", None, None));
}

#[test]
fn an_ac922_with_four_v100() {
    let r = recorded("ac922");
    let m = collect(r.root(), &r.gpus, &alone(2));
    assert_eq!(m.name, "AC922, 4x V100 16GB");
    assert_eq!((m.vendor, m.product), (some("IBM"), some("8335-GTH")));
    assert_eq!((m.gpus, m.gpus_used), (4, 2));
    assert_eq!((m.vram_gb, m.power_w), (Some(16), Some(300)));
    assert_eq!(m.cpu, some("POWER9"));
    assert_eq!((m.sockets, m.cores), (Some(2), Some(40)));
    assert_eq!((m.smt, m.smt_max), (Some(4), Some(4)));
    assert_eq!(m.numa, some("auto"));
    // MemTotal has the GPUs' 64 GB in it as well.
    assert_eq!((m.ram_gb, m.ram_type), (Some(512), None));
    let want = GpuLink {
        gpu_to_gpu: some("nvlink"),
        gpu_to_gpu_links: Some(3),
        gpu_to_gpu_gb_s: Some(77),
        gpu_to_cpu: some("nvlink"),
        gpu_to_cpu_links: Some(3),
        gpu_to_cpu_gb_s: Some(77),
        gpu_pairs: vec![[0, 1], [2, 3]],
        addressing: some("ats"),
        ..Default::default()
    };
    assert_eq!(m.gpu_link, Some(want));
    let s = software(r.root(), "x", &Driver::default());
    assert_eq!(s.distro, some("Red Hat Enterprise Linux 8.10"));
    assert_eq!((s.kernel, s.container), (some("6.12.112"), false));
}

/// NVLink that CUDA doesn't let the cards use counts for nothing.
#[test]
fn blocked_nvlink_is_none() {
    let cards = recorded("ac922").gpus;
    let l = link(&cards, Some(false)).unwrap();
    assert_eq!(l.gpu_to_gpu, some("none"));
    let gone = (l.gpu_to_gpu_links, l.gpu_to_gpu_gb_s, l.gpu_pairs.len());
    assert_eq!(gone, (None, None, 0));
    // The links to the CPU are another matter.
    assert_eq!(l.gpu_to_cpu, some("nvlink"));
    assert_eq!(link(&cards, Some(true)), link(&cards, None));
}

/// SMT is what is switched on now; a core's other threads then have no topology folder.
#[test]
fn smt_follows_the_switch() {
    let r = recorded("ac922");
    for core in 0..40 {
        for thread in 1..4 {
            let cpu = core * 4 + thread;
            let dir = format!("sys/devices/system/cpu/cpu{cpu}/topology");
            fs::remove_dir_all(r.root().join(dir)).unwrap();
        }
        let cpu = core * 4;
        let list = format!("sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        r.write(&list, &format!("{cpu}\n"));
    }
    let c = cpu::read(r.root());
    assert_eq!((c.cores, c.smt, c.smt_max), (Some(40), Some(1), Some(4)));
}

#[test]
fn an_old_slot_and_the_link_under_load() {
    let r = recorded("old-pc");
    let m = collect(r.root(), &r.gpus, &alone(1));
    assert_eq!(m.name, "GTX 1660 Ti");
    assert_eq!(m.cpu, some("Intel Core i7-3770"));
    assert_eq!(m.ram_gb, Some(16));
    let mut l = m.gpu_link.unwrap();
    let idle = r.gpus[0].pcie.unwrap();
    let busy = Pcie {
        generation: 3,
        ..idle
    };
    assert_eq!((idle.best(busy), busy.best(idle)), (busy, busy));
    set_pcie(&mut l, slowest([busy]));
    let pcie = (l.pcie_gen, l.pcie_lanes, l.pcie_gen_max, l.pcie_lanes_max);
    assert_eq!(pcie, (Some(3), Some(8), Some(3), Some(8)));
    // Generation 1 with 16 lanes has half the speed of generation 3 with 8.
    let p = |generation, lanes| Pcie {
        generation,
        lanes,
        ..idle
    };
    assert_eq!(slowest([p(3, 8), p(1, 16), p(4, 16)]), Some(p(1, 16)));
}

#[test]
fn several_cards_without_nvlink() {
    let r = recorded("rtx4090-pc");
    let mut cards = vec![r.gpus[0].clone(), r.gpus[0].clone()];
    cards[1].pcie = Some(Pcie {
        generation: 3,
        lanes: 8,
        gen_max: 4,
        lanes_max: 8,
    });
    let l = link(&cards, None).unwrap();
    assert_eq!(l.gpu_to_gpu, some("pcie"));
    assert_eq!((l.gpu_to_gpu_links, l.gpu_pairs.len()), (None, 0));
    assert_eq!((l.pcie_gen, l.pcie_lanes), (Some(1), Some(16)));
    let how = |access| link(&cards, access).unwrap().gpu_to_gpu;
    assert_eq!(
        (how(Some(true)), how(Some(false))),
        (some("pcie"), some("none"))
    );
    // A card the server does not use does not count.
    cards[0].used = false;
    let l = link(&cards, None).unwrap();
    assert_eq!((l.pcie_gen, l.pcie_lanes), (Some(3), Some(8)));
    assert_eq!(link(&[], None), None);
}

#[test]
fn disks_from_sysfs() {
    let pc = recorded("rtx4090-pc");
    let named = |name: &str| Device {
        name: name.into(),
        ..Default::default()
    };
    let want = Disk {
        used_for: "experts".into(),
        model: some("Samsung SSD 990 PRO 4TB"),
        size_gb: Some(4000),
        link: some("PCIe 3.0 x4"),
    };
    let d = disk::describe(pc.root(), "experts", &named("nvme1n1"));
    assert_eq!(d, want);
    let ac = recorded("ac922");
    let d = disk::describe(ac.root(), "chats", &named("sda"));
    assert_eq!((d.model, d.size_gb), (some("MTFDDAK960TCB"), Some(960)));
    assert_eq!(d.link, some("SATA"));
    // A folder without a block device of its own still says that a disk is in use.
    let used = [("chats", PathBuf::from("/nowhere/at/all"))];
    let d = disk::read(pc.root(), &used);
    assert_eq!((d.len(), d[0].used_for.as_str()), (1, "chats"));
}

/// Two cards in one machine under tensor parallelism: one machine, no network, no other machines.
#[test]
fn two_l40s_in_a_virtual_machine() {
    let r = recorded("rtx4090-pc");
    let mut card = r.gpus[0].clone();
    card.name = "NVIDIA L40S".into();
    let used = InUse {
        peer_access: Some(false),
        network: None,
        ..alone(2)
    };
    let m = collect(r.root(), &[card.clone(), card], &used);
    assert_eq!((m.name.as_str(), m.machines), ("2x L40S", 1));
    assert_eq!((m.gpus, m.gpus_used), (2, 2));
    assert_eq!(m.gpu_link.unwrap().gpu_to_gpu, some("none"));
    assert_eq!((m.network, m.other.len()), (None, 0));

    let vm = || software(r.root(), "x", &Driver::default()).virtual_machine;
    assert!(!vm());
    r.write(
        "proc/cpuinfo",
        "model name\t: AMD EPYC\nflags\t\t: fpu hypervisor sse\n",
    );
    assert!(vm());
    r.write(
        "proc/cpuinfo",
        "model name\t: AMD EPYC\nflags\t\t: fpu sse\n",
    );
    assert!(!vm());
    r.write("sys/class/dmi/id/sys_vendor", "QEMU");
    assert!(vm());
}

#[test]
fn an_empty_root_leaves_everything_out() {
    let dir = tempfile::tempdir().unwrap();
    let m = collect(dir.path(), &[], &InUse::default());
    let want = Machine {
        name: "unknown".into(),
        machines: 1,
        ..Default::default()
    };
    assert_eq!(m, want);
}

#[test]
fn only_what_differs_is_listed() {
    let r = recorded("gb10");
    let a = collect(r.root(), &r.gpus, &alone(1));
    let s = software(r.root(), "a49f607b", &Driver::default());
    // The first one has more fields of its own (name, machines, network): no difference.
    let first = Machine {
        name: "2x GB10".into(),
        machines: 2,
        ..a.clone()
    };
    assert_eq!(differences(2, (&first, &s), (&a, &s)), None);
    let b = Machine {
        ram_mts: Some(8000),
        ..a
    };
    let old = Software {
        legion: "1234567".into(),
        ..s.clone()
    };
    let want = OtherMachine {
        machine: 2,
        ram_mts: Some(8000),
        legion: some("1234567"),
        ..Default::default()
    };
    assert_eq!(differences(2, (&first, &s), (&b, &old)), Some(want));
}

/// Serial numbers, host names, addresses and disks nobody uses lie right beside what is read.
#[test]
fn nothing_private_comes_out() {
    let r = recorded("gb10");
    let secrets = [
        "SN12345678",
        "550e8400-e29b-41d4-a716-446655440000",
        "johns-box",
        "192.0.2.17",
        "02:00:5e:10:00:01",
        "WD Elements 1234",
        "John",
    ];
    r.write("sys/class/dmi/id/product_serial", secrets[0]);
    r.write("sys/class/dmi/id/board_serial", secrets[0]);
    r.write("sys/class/dmi/id/product_uuid", secrets[1]);
    r.write("etc/hostname", secrets[2]);
    r.write("proc/sys/kernel/hostname", secrets[2]);
    r.write("proc/sys/kernel/osrelease", "6.17.0-johns-box");
    r.write("sys/class/net/enp1s0f1np1/address", secrets[4]);
    r.write("sys/block/sdc/device/model", secrets[5]);
    r.write("sys/block/sdc/size", "7814037168");
    // Someone put an address and a path where the vendor's name belongs.
    r.write("sys/class/dmi/id/sys_vendor", "John 192.0.2.17");
    r.write("sys/class/dmi/id/product_family", "/home/John/box");
    let mut udev = fs::read_to_string(r.root().join("run/udev/data/+dmi:id")).unwrap();
    udev.push_str("\nE:MEMORY_DEVICE_0_SERIAL_NUMBER=SN12345678\nE:MEMORY_DEVICE_0_ASSET_TAG=John");
    r.write("run/udev/data/+dmi:id", &udev);
    let used = InUse {
        machines: 2,
        network: Some(network::InUse::Tcp(some("enp1s0f1np1"))),
        ..alone(1)
    };
    let m = collect(r.root(), &r.gpus, &used);
    let s = software(r.root(), "a49f607b", &Driver::default());
    let text = serde_json::to_string(&(&m, &s)).unwrap();
    for secret in secrets.iter().chain(&["enp1s0f1np1", "/home"]) {
        assert!(!text.contains(secret), "{secret} in {text}");
    }
    assert_eq!((m.vendor, m.family), (None, None));
    assert_eq!(m.disk, vec![]);
    assert_eq!(m.ram_mts, Some(8533));
}

#[test]
fn the_recordings_hold_nothing_private() {
    for name in ["rtx4090-pc", "gb10", "ac922", "old-pc"] {
        let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/machines");
        for file in [format!("{name}.txt"), format!("{name}.gpus.json")] {
            let text = fs::read_to_string(data.join(file)).unwrap();
            let lower = text.to_ascii_lowercase();
            assert!(!lower.contains("serial") && !lower.contains("uuid"));
            for value in text.lines().filter_map(|l| l.split_once(": ")) {
                let value = value.1.replace("\\n", " ").replace('\t', " ");
                assert!(private(value.trim()).is_none(), "{name}: {value}");
            }
        }
    }
}
