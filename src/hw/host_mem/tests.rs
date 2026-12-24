use super::*;

fn node(dir: &Path, id: u32, rows: &[(&str, u64)]) {
    let n = dir.join(format!("node{id}"));
    fs::create_dir_all(&n).unwrap();
    let text = rows
        .iter()
        .map(|(k, v)| format!("Node {id} {k}:  {v} kB\n"))
        .collect::<String>();
    fs::write(n.join("meminfo"), text).unwrap();
}

#[test]
fn two_nodes_come_back_per_node() {
    let dir = tempfile::tempdir().unwrap();
    let nodes = dir.path().join("sys/devices/system/node");
    node(
        &nodes,
        0,
        &[
            ("MemTotal", 536870912),
            ("MemFree", 33554432),
            ("FilePages", 8388608),
        ],
    );
    node(
        &nodes,
        8,
        &[
            ("MemTotal", 536870912),
            ("MemFree", 1048576),
            ("FilePages", 2097152),
        ],
    );
    let got = sample_in(dir.path());
    assert_eq!(
        got,
        vec![
            NodeMem {
                node: Some(0),
                total: 512 << 30,
                free: 32 << 30,
                cache: 8 << 30,
            },
            NodeMem {
                node: Some(8),
                total: 512 << 30,
                free: 1 << 30,
                cache: 2 << 30,
            },
        ]
    );
}

#[test]
fn one_node_falls_back_to_proc_with_available() {
    // A single-node host: /proc/meminfo's MemAvailable is the honest free (it counts the
    // reclaimable cache), so it wins over the one node row.
    let dir = tempfile::tempdir().unwrap();
    node(
        &dir.path().join("sys/devices/system/node"),
        0,
        &[("MemTotal", 67108864), ("MemFree", 1024)],
    );
    fs::create_dir_all(dir.path().join("proc")).unwrap();
    fs::write(
        dir.path().join("proc/meminfo"),
        "MemTotal:       67108864 kB\nMemFree:        1048576 kB\nMemAvailable:   33554432 kB\n",
    )
    .unwrap();
    assert_eq!(
        sample_in(dir.path()),
        vec![NodeMem {
            node: None,
            total: 64 << 30,
            free: 32 << 30,
            cache: 0,
        }]
    );
}

#[test]
fn proc_without_available_reads_mem_free() {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join("proc")).unwrap();
    fs::write(
        dir.path().join("proc/meminfo"),
        "MemTotal:  2048 kB\nMemFree:   1024 kB\n",
    )
    .unwrap();
    assert_eq!(
        sample_in(dir.path()),
        vec![NodeMem {
            node: None,
            total: 2 << 20,
            free: 1 << 20,
            cache: 0,
        }]
    );
}

#[test]
fn a_host_without_either_reports_nothing() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(sample_in(dir.path()), Vec::new());
}

#[test]
fn a_node_without_memtotal_drops_out() {
    // A memory-only node whose meminfo says nothing usable: the host row answers instead.
    let dir = tempfile::tempdir().unwrap();
    let nodes = dir.path().join("sys/devices/system/node");
    node(&nodes, 0, &[("MemTotal", 1048576), ("MemFree", 512)]);
    node(&nodes, 1, &[("MemFree", 512)]);
    fs::create_dir_all(dir.path().join("proc")).unwrap();
    fs::write(
        dir.path().join("proc/meminfo"),
        "MemTotal: 1048576 kB\nMemAvailable: 512 kB\n",
    )
    .unwrap();
    assert_eq!(sample_in(dir.path()).len(), 1);
    assert_eq!(sample_in(dir.path())[0].node, None);
}
