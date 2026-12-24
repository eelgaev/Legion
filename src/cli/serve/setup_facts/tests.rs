use legion::engine::lm::report::{ExpertSummary, KvSummary, NgramPlacement, StageMemory};

use super::*;

fn load(mode: &str) -> LoadReport {
    let gpu = |i: usize| StageMemory {
        device: format!("CUDA{i}"),
        ..Default::default()
    };
    LoadReport {
        expert_mode: Some(mode.into()),
        stages: vec![gpu(0), gpu(1)],
        kv: KvSummary {
            ctx_size: 65536,
            ..Default::default()
        },
        experts: Some(ExpertSummary {
            n_expert: 128,
            cached_layers: 40,
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[test]
fn where_the_experts_are() {
    let cached = Experts::Cached {
        all: 5120,
        replicas: 1,
    };
    assert_eq!(experts(&load("device"), false, 1), Some(Experts::All));
    assert_eq!(experts(&load("cache"), false, 1), Some(cached));
    assert_eq!(experts(&load("host"), false, 1), Some(Experts::None));
    // One memory for CPU and GPU.
    assert_eq!(experts(&load("host"), true, 1), Some(Experts::All));
    let mut ssd = load("host");
    ssd.experts.as_mut().unwrap().ssd_slots = Some(64);
    assert_eq!(experts(&ssd, true, 1), Some(Experts::Share(0.5)));
    assert_eq!(experts(&LoadReport::default(), false, 1), None);
}

#[test]
fn every_rank_and_replica_counts() {
    // `--tp 2` with a rank per GPU: the report is the first rank's, one stage on one GPU.
    let mut one = load("device");
    one.stages.truncate(1);
    let used = |tp, replicas, r: &LoadReport| {
        let given = Given {
            tp,
            replicas,
            max_seqs: 8,
            ..Default::default()
        };
        let f = given.facts(Some(r));
        (f.in_use.gpus, f.max_seqs)
    };
    assert_eq!(used(1, 1, &one), (1, 8));
    assert_eq!(used(2, 1, &one), (2, 8));
    assert_eq!(used(2, 2, &one), (4, 16));
    // The layer split over two GPUs, and the meta device's `--tp 2`, whose one stage is on both.
    assert_eq!(used(1, 1, &load("device")), (2, 8));
    let mut meta = one.clone();
    meta.tp = 2;
    meta.stages[0].device = "Meta".into();
    meta.stages[0].tp_devices = vec![("CUDA0".into(), 0, 0), ("CUDA1".into(), 0, 0)];
    assert_eq!(used(2, 1, &meta), (2, 8));
    // On the CPU no GPU is in use, whatever --tp says.
    one.stages[0].device = "CPU".into();
    assert_eq!(used(2, 1, &one), (0, 8));
}

#[test]
fn a_disk_is_named_only_when_one_is_used() {
    let given = Given {
        model: Some("/data/model.gguf".into()),
        machines: 1,
        max_seqs: 4,
        replicas: 1,
        ..Default::default()
    };
    let f = given.clone().facts(Some(&load("cache")));
    assert_eq!(f.in_use.disks, vec![]);
    assert_eq!((f.in_use.gpus, f.ctx_size, f.max_seqs), (2, 65536, 4));
    assert_eq!(
        (f.model.file.as_str(), f.model.link.as_str()),
        ("model.gguf", "")
    );

    let mut r = load("cache");
    r.experts.as_mut().unwrap().on_disk = true;
    r.ngram = Some(NgramPlacement {
        io: "direct".into(),
        ..Default::default()
    });
    let with_chats = Given {
        conv_disk: Some("/chats".into()),
        ..given.clone()
    };
    let used: Vec<_> = (with_chats.facts(Some(&r)).in_use.disks.into_iter())
        .map(|d| d.0)
        .collect();
    assert_eq!(used, ["experts", "chats", "ngram-table"]);
    // A table in memory needs no disk.
    r.experts.as_mut().unwrap().on_disk = false;
    r.ngram.as_mut().unwrap().io = "ram".into();
    assert_eq!(given.facts(Some(&r)).in_use.disks, vec![]);
}
