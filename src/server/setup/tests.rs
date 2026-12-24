use super::*;
use crate::hw::machine::InUse;

fn facts(machines: u32) -> Facts {
    Facts {
        command: "legion serve --max-seqs 4".into(),
        in_use: InUse {
            machines,
            disks: vec![("chats", "/home/johndoe/chats".into())],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gb10(driver: &str) -> RankSetup {
    RankSetup {
        machine: Machine {
            vendor: Some("GIGABYTE".into()),
            product: Some("AI TOP ATOM".into()),
            gpu: Some("NVIDIA GB10".into()),
            gpus: 1,
            ram_gb: Some(128),
            ..Default::default()
        },
        software: Software {
            legion: "a49f607b".into(),
            driver: Some(driver.into()),
            ..Default::default()
        },
    }
}

fn two(first: RankSetup, others: &[Option<RankSetup>]) -> Setup {
    let local = (first.machine, first.software, Vec::new());
    Setup::assemble(&facts(2), &EngineStats::default(), local, others)
}

#[test]
fn two_machines_alike_are_one() {
    let s = two(gb10("580.1"), &[Some(gb10("580.1"))]);
    assert!(s.machine.other.is_empty() && s.silent_machines.is_empty());
}

#[test]
fn a_second_machine_that_differs_or_is_silent() {
    let s = two(gb10("580.2"), &[Some(gb10("580.1"))]);
    let o = &s.machine.other[0];
    assert_eq!((o.machine, o.driver.as_deref()), (2, Some("580.1")));
    assert_eq!((&o.product, &o.legion), (&None, &None));
    assert_eq!(two(gb10("580.2"), &[None]).silent_machines, [2]);
    // A pipeline over two machines has nobody to ask.
    assert_eq!(two(gb10("580.2"), &[]).silent_machines, [2]);
}

#[test]
fn the_share_of_experts_on_the_gpu() {
    let stats = EngineStats {
        expert_cache_slots: 1000,
        ..Default::default()
    };
    let cached = |all, replicas| Experts::Cached { all, replicas }.on_gpu(&stats);
    assert_eq!((cached(3000, 1), cached(1000, 2)), (Some(0.333), Some(0.5)));
    assert_eq!((cached(500, 1), cached(0, 1)), (Some(1.0), None));
    assert_eq!(Experts::All.on_gpu(&stats), Some(1.0));
    assert_eq!(Experts::None.on_gpu(&stats), Some(0.0));
}

/// The answer survives its way to `legion bench`, and the folder that led to a disk is not in it.
#[test]
fn the_answer_has_no_paths() {
    let s = two(gb10("580.1"), &[None]);
    let text = serde_json::to_string(&s).unwrap();
    assert!(
        !text.contains("johndoe") && !text.contains("chats"),
        "{text}"
    );
    assert_eq!(serde_json::from_str::<Setup>(&text).unwrap(), s);
}

#[test]
fn this_machine_can_be_read() {
    let mut f = facts(1);
    f.in_use.disks.clear();
    let s = Setup::collect(&f, &EngineStats::default(), &[]);
    assert_eq!(s.machine.machines, 1);
    assert!(!s.machine.name.is_empty() && !s.software.arch.is_empty());
}
