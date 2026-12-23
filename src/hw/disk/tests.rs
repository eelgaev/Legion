use super::*;

#[test]
fn stats_of_reads_the_whole_disk_row() {
    let disk = Disk {
        name: "nvme0n1".into(),
        model: Some("nvme".into()),
        dev: (259, 0),
        rotational: Some(false),
        members: Vec::new(),
    };
    let stats = "\
 259 0 nvme0n1 100 1 2000 300 50 2 4000 60 0 7 8 9 10 11 12 13
 259 1 nvme0n1p1 90 1 1800 280 40 2 3500 50 0 6 7 8 9 10 11
   8 0 sda 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
";
    let c = stats_of(stats, &disk).unwrap();
    assert_eq!(c.reads_completed, 100);
    assert_eq!(c.sectors_read, 2000);
    assert_eq!(c.writes_completed, 50);
    assert_eq!(c.sectors_written, 4000);
    assert_eq!(c.read_bytes(), 2000 * 512);
    assert_eq!(c.write_bytes(), 4000 * 512);
    let other = Disk {
        name: "sda".into(),
        model: None,
        dev: (8, 0),
        rotational: Some(true),
        members: Vec::new(),
    };
    assert_eq!(stats_of(stats, &other).unwrap().reads_completed, 1);
    assert!(
        stats_of(
            stats,
            &Disk {
                name: "md0".into(),
                model: None,
                dev: (9, 0),
                rotational: None,
                members: Vec::new(),
            }
        )
        .is_none()
    );
    // A short row is malformed, not zero.
    assert!(stats_of("259 0 nvme0n1 1 2", &disk).is_none());
}

#[test]
fn stats_of_adds_the_members_of_a_striped_volume() {
    // An md raid0 over two disks: each member carries its own diskstats row, and the tier's
    // traffic splits across them. Reading one row would call the other member idle.
    let stripe = Disk {
        name: "md0".into(),
        model: None,
        dev: (9, 0),
        rotational: Some(false),
        members: vec![(8, 0, "sda".into()), (8, 16, "sdb".into())],
    };
    let stats = "\
   9 0 md0 40 1 3000 20 20 1 1500 10 0 3 4
   8 0 sda 25 1 2000 12 12 1 1000 6 0 2 3
   8 16 sdb 15 1 1000 8 8 1 500 4 0 1 2
";
    let c = stats_of(stats, &stripe).unwrap();
    assert_eq!(c.sectors_read, 3000); // 2000 + 1000, not md0's own row
    assert_eq!(c.sectors_written, 1500); // 1000 + 500
    assert_eq!(c.reads_completed, 40);
    assert_eq!(c.writes_completed, 20);
    // One member missing from the text: the other's bytes still stand.
    let one = stats_of("8 0 sda 25 1 2000 12 12 1 1000 6 0 2 3\n", &stripe).unwrap();
    assert_eq!(one.sectors_read, 2000);
    assert!(stats_of(" 8 99 sdz 1 1 1 1 1 1 1 1\n", &stripe).is_none());
}

#[cfg(target_os = "linux")]
#[test]
fn device_of_resolves_the_host_root() {
    // The running host's own root: `/` sits on a real disk (or has no device node, both of
    // which the function must answer without panicking).
    let _ = device_of(Path::new("/"), Path::new("/sys"));
}

#[test]
fn split_dev_matches_the_kernel_encoding() {
    // huge_encode_dev: nvme0n1's (259, 0) and a dm's (253, 2) as st_dev would carry them.
    assert_eq!(split_dev((259 << 8) | 0), (259, 0));
    assert_eq!(split_dev(64770), (253, 2)); // the AC922's /data: st_dev 64770 = 253:2
    // A minor above 255 lives in the (dev >> 12) half.
    let dev: u64 = (253 << 8) | 3 | ((5 << 8) << 12); // minor 1283 = 3 | (5 << 8)
    assert_eq!(split_dev(dev), (253, 1283));
}

#[test]
fn whole_disk_walks_a_dm_to_its_slave() {
    // A fixture shaped like the AC922's /data: an ext4 on dm-2, whose slave is the NVMe.
    let tmp = tempfile::tempdir().unwrap();
    let dm = tmp.path().join("block/dm-2");
    fs::create_dir_all(&dm).unwrap();
    fs::write(dm.join("dev"), "253:2\n").unwrap();
    let nvme = tmp.path().join("block/nvme0n1");
    fs::create_dir_all(dm.join("slaves")).unwrap();
    std::os::unix::fs::symlink(&nvme, dm.join("slaves/nvme0n1")).unwrap();
    fs::create_dir_all(nvme.join("device")).unwrap();
    fs::write(nvme.join("dev"), "259:0\n").unwrap();
    fs::create_dir_all(nvme.join("queue")).unwrap();
    fs::write(
        nvme.join("device/model"),
        "Dell Express Flash PM1725b 6.4TB AIC\n",
    )
    .unwrap();
    fs::write(nvme.join("queue/rotational"), "0\n").unwrap();
    let d = whole_disk(&dm);
    assert_eq!(d.name, "nvme0n1");
    assert_eq!(d.dev, (259, 0));
    assert_eq!(
        d.model.as_deref(),
        Some("Dell Express Flash PM1725b 6.4TB AIC")
    );
    assert_eq!(d.rotational, Some(false));
    // A partition walks up to its disk the same way.
    let part = tmp.path().join("block/nvme0n1/nvme0n1p1");
    fs::create_dir_all(&part).unwrap();
    fs::write(part.join("partition"), "1\n").unwrap();
    assert_eq!(whole_disk(&part).name, "nvme0n1");
    // And the diskstats reader picks the physical row over the mapped one.
    let stats = " 253 2 dm-2 10 0 160 5 20 0 320 9 0 3 14\n 259 0 nvme0n1 100 1 2000 300 50 2 4000 60 0 7 8\n";
    let c = stats_of(stats, &d).unwrap();
    assert_eq!(c.sectors_read, 2000);
}

#[test]
fn stats_of_names_members_by_their_own_row_major() {
    // The re-review's mislabel worry, pinned: rows whose majors differ are picked by the
    // member's major plus a name the member itself carries, and a same-name row under a
    // foreign major (the first line) never answers for the member.
    let stripe = Disk {
        name: "md0".into(),
        model: None,
        dev: (9, 0),
        rotational: None,
        members: vec![(259, 0, "nvme0n1".into()), (259, 1, "nvme1n1".into())],
    };
    let stats = " 8 0 nvme0n1 9 9 999 9 9 9 999 9 0 1 1\n 259 0 nvme0n1 1 0 10 2 0 0 20 3 0 1 4\n 259 1 nvme1n1 1 0 40 2 0 0 80 3 0 1 4\n";
    let c = stats_of(stats, &stripe).unwrap();
    assert_eq!(c.sectors_read, 50);
    assert_eq!(c.sectors_written, 100);
}

#[test]
fn device_of_maps_st_dev_through_the_sysroot() {
    // The sysroot seam the whole module tests around: a (major:minor) symlink under
    // `dev/block` resolves the st_dev to its `/sys/block` node. The link is named from the
    // fixture directory's own st_dev as the module decodes it, so the mapping is pinned on
    // any host, not only where a chosen number happens to collide.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("tier");
    fs::create_dir_all(&dir).unwrap();
    let (major, minor) = split_dev(fs::metadata(&dir).unwrap().dev());
    let link = tmp
        .path()
        .join("dev/block")
        .join(format!("{major}:{minor}"));
    fs::create_dir_all(link.parent().unwrap()).unwrap();
    let nvme = tmp.path().join("block/nvme0n1");
    fs::create_dir_all(nvme.join("queue")).unwrap();
    fs::write(nvme.join("dev"), "259:0\n").unwrap();
    fs::write(nvme.join("queue/rotational"), "0\n").unwrap();
    std::os::unix::fs::symlink(&nvme, &link).unwrap();
    let d = device_of(&dir, tmp.path()).unwrap();
    assert_eq!(d.name, "nvme0n1");
    assert_eq!(d.dev, (259, 0));
    assert_eq!(d.rotational, Some(false));
}

#[test]
fn whole_disk_collapses_two_partitions_of_one_disk_onto_the_disk() {
    // A volume whose slaves are two partitions of the same physical disk: the member set
    // must dedup to one and the walk must land on the disk itself, never on a phantom
    // `block/sda/sda` path.
    let tmp = tempfile::tempdir().unwrap();
    let dm = tmp.path().join("block/dm-0");
    fs::create_dir_all(&dm).unwrap();
    fs::write(dm.join("dev"), "253:0\n").unwrap();
    let sda = tmp.path().join("block/sda");
    fs::create_dir_all(sda.join("queue")).unwrap();
    fs::write(sda.join("dev"), "8:0\n").unwrap();
    fs::write(sda.join("queue/rotational"), "1\n").unwrap();
    fs::create_dir_all(dm.join("slaves")).unwrap();
    for (part, pdev) in [("sda1", "8:1"), ("sda2", "8:2")] {
        let p = sda.join(part);
        fs::create_dir_all(&p).unwrap();
        fs::write(p.join("partition"), "1\n").unwrap();
        fs::write(p.join("dev"), format!("{pdev}\n")).unwrap();
        std::os::unix::fs::symlink(&p, dm.join("slaves").join(part)).unwrap();
    }
    let d = whole_disk(&dm);
    assert_eq!(d.name, "sda");
    assert_eq!(d.dev, (8, 0));
    assert!(d.members.is_empty());
    assert_eq!(d.rotational, Some(true));
}
