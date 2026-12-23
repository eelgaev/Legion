use super::*;

fn step(back: u32, layer: u32, start: u64, len: u64, check: u64) -> RowsPart {
    RowsPart::Step {
        back,
        layer,
        start,
        len,
        check,
    }
}

#[test]
fn mtp_rows_come_from_the_request_and_the_last_steps() {
    let last = vec![(0..10).map(|i| i as f32).collect::<Vec<f32>>()];
    let before = vec![vec![-1.0f32; 4], vec![7.0f32, 8.0, 9.0]];
    let steps = [last, before];
    let h = [0.5f32, 0.25, -1.0];
    let parts = [
        RowsPart::Sent { len: 2 },
        step(0, 0, 3, 4, crate::node::rows_check(&steps[0][0][3..7])),
        step(1, 1, 1, 2, crate::node::rows_check(&steps[1][1][1..])),
        RowsPart::Sent { len: 1 },
        step(0, 0, 0, 10, 0),
    ];
    let got = rows_of(&parts, &h, &steps).unwrap();
    assert_eq!(
        got,
        vec![
            &h[..2],
            &steps[0][0][3..7],
            &steps[1][1][1..],
            &h[2..],
            &steps[0][0][..]
        ]
    );
}

#[test]
fn mtp_rows_outside_the_steps_or_the_request_fail() {
    let steps = [vec![vec![1.0f32; 8]], vec![]];
    let h = [2.0f32; 3];
    // Past the captured rows, another layer, an overflowing range, a step without rows, a step
    // not kept.
    for p in [
        step(0, 0, 5, 4, 0),
        step(0, 1, 0, 1, 0),
        step(0, 0, u64::MAX, 2, 0),
        step(1, 0, 0, 1, 0),
        step(2, 0, 0, 1, 0),
    ] {
        assert!(rows_of(&[p], &[], &steps).is_err(), "{p:?}");
    }
    // More sent than the request holds, or fewer used.
    assert!(rows_of(&[RowsPart::Sent { len: 4 }], &h, &steps).is_err());
    assert!(rows_of(&[RowsPart::Sent { len: 2 }], &h, &steps).is_err());
    // No step yet.
    assert!(rows_of(&[step(0, 0, 0, 1, 0)], &[], &[vec![], vec![]]).is_err());
}

#[test]
fn mtp_rows_whose_bits_differ_from_rank_0s_fail() {
    let steps = [vec![vec![0.0f32, 1.0, 2.0]], vec![]];
    let theirs = crate::node::rows_check(&[-0.0, 1.0, 2.0]);
    let e = rows_of(&[step(0, 0, 0, 3, theirs)], &[], &steps).unwrap_err();
    assert!(e.contains("differ from rank 0's"), "{e}");
}

#[test]
fn a_take_ins_device_rows_are_its_last_part_only() {
    let dev = RowsPart::Device { start: 7, rows: 3 };
    let parts = [RowsPart::Sent { len: 2 }, dev];
    let (before, on) = split_device(&parts).unwrap();
    assert_eq!(before, &parts[..1]);
    assert_eq!(on, Some((7, 3)));
    // None: all parts go to `rows_of`.
    let host = [RowsPart::Sent { len: 2 }, step(0, 0, 0, 1, 0)];
    assert_eq!(split_device(&host).unwrap(), (&host[..], None));
    assert_eq!(split_device(&[]).unwrap(), (&[][..], None));
    // Anywhere but last, `rows_of` refuses it.
    let steps = [vec![vec![0.0f32; 4]], vec![]];
    let e = rows_of(&[dev, RowsPart::Sent { len: 0 }], &[], &steps).unwrap_err();
    assert!(e.contains("last part"), "{e}");
}

fn take_in(seq: u64, off: u32, start: u32, ran: u32) -> crate::node::WireDraft {
    crate::node::WireDraft {
        seq,
        base: start + ran,
        tokens: vec![1],
        start,
        ran,
        off,
        max: 0,
        blocks: Vec::new(),
        ring: 0,
    }
}

#[test]
fn a_draft_round_reading_rows_its_step_skipped_is_named() {
    // A 32K prompt's second 16K chunk: rank 0 read back from row 12,288 on.
    let reqs = [take_in(4, 0, 16_384, 16_384)];
    // This rank's drafter reads the same rows (the same ring): nothing to say.
    assert_eq!(first_unread(&reqs, 12_288, |_| 12_288), None);
    assert_eq!(first_unread(&reqs, 12_288, |_| 14_336), None);
    // A bigger ring here reads rows the step did not read back.
    assert_eq!(first_unread(&reqs, 12_288, |_| 8_192), Some(4));
    // A chunk the ring overwrites: nothing read back, nothing taken in.
    let first = [take_in(4, 0, 0, 16_384)];
    assert_eq!(first_unread(&first, 16_384, |r| r.ran as usize), None);
    // Every row read back (decode steps, or the switch off): never.
    assert_eq!(first_unread(&reqs, 0, |_| 0), None);
    // A request that takes nothing in reads no rows.
    let none = [take_in(9, 0, 16_384, 0)];
    assert_eq!(first_unread(&none, 12_288, |_| 0), None);
}

#[test]
fn a_step_hands_back_the_rows_no_request_names() {
    let rows = |x: f32| vec![vec![x; 4], vec![x; 2]];
    let mut r = FollowRows::default();
    // MTP passes name the last two steps' rows: the step before the last's go back.
    r.host[0] = rows(1.0);
    assert!(r.start_step(false).is_empty());
    r.host[0] = rows(2.0);
    assert_eq!(r.start_step(false), rows(1.0));
    assert_eq!(r.host[1], rows(2.0));
    // A draft round reads the last step's only (`--tp-draft-split`): those go back too.
    r.host[0] = rows(3.0);
    let gone = r.start_step(true);
    assert_eq!(gone, [rows(3.0), rows(2.0)].concat());
    assert!(r.host.iter().all(Vec::is_empty));
    r.host[0] = rows(4.0);
    assert_eq!(r.start_step(true), rows(4.0));
    assert!(r.host.iter().all(Vec::is_empty));
}

#[test]
fn a_released_sequence_leaves_the_held_rounds() {
    let step = |x: f32| vec![vec![x; 4]];
    let mut held: Vec<HeldRound> = vec![
        (
            vec![take_in(1, 0, 4_096, 4_096), take_in(2, 4_096, 0, 9)],
            step(1.0),
        ),
        (vec![take_in(1, 0, 8_192, 9)], step(2.0)),
    ];
    // A sequence no round names: nothing changes.
    release_held(&mut held, 7);
    assert_eq!(held.len(), 2);
    // Its requests go, and the round it alone was in.
    release_held(&mut held, 1);
    assert_eq!(held.len(), 1);
    assert_eq!(held[0].0.len(), 1);
    assert_eq!(held[0].0[0].seq, 2);
    assert_eq!(held[0].1, step(1.0));
    release_held(&mut held, 2);
    assert!(held.is_empty());
}

#[test]
fn ranks_agree_on_the_mapped_kv_prefix_before_resizing() {
    let tail = Some((4, false));
    assert!(check_lend(None, tail, true).is_err());
    assert!(check_lend(tail, None, true).is_err());
    assert!(check_lend(tail, Some((2, false)), true).is_err());
    assert!(check_lend(tail, Some((4, true)), true).is_err());
    assert!(check_lend(tail, tail, false).is_err());
    check_lend(tail, tail, true).unwrap();
    check_lend(None, None, false).unwrap();
}

use super::super::{DeviceChoice, LmEngine, tp_pair};
use crate::model::core::{Group, Logits, SeqInput, cvec};
use crate::model::qwen35::tiny;
use crate::tp::Mode;

fn network(base: &LmConfig, n: usize) -> Vec<LmConfig> {
    let peers = tp_net::tests::free_ports(n);
    (0..n)
        .map(|rank| LmConfig {
            tp: 1,
            tp_net: Some(TpNetConfig {
                peers: peers.clone(),
                rank,
                timeout: Duration::from_secs(20),
                transport: tp_net::Transport::Tcp,
                ..Default::default()
            }),
            ..base.clone()
        })
        .collect()
}

fn preview(ranks: Vec<LmConfig>) -> Vec<Result<String, String>> {
    let workers: Vec<_> = ranks
        .into_iter()
        .rev()
        .map(|cfg| {
            std::thread::spawn(move || LmEngine::tp_plan_report(&cfg).map_err(|e| e.to_string()))
        })
        .collect();
    workers.into_iter().map(|w| w.join().unwrap()).collect()
}

#[test]
fn preview_agrees_before_loading_weights() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    tiny::write_groups::<2, 8>(&path, &Default::default()).unwrap();
    let cfg = LmConfig {
        tp: 3,
        tp_plan: Some(Mode::Check),
        ..LmConfig::new(&path, DeviceChoice::Cpu)
    };
    let local = LmEngine::tp_plan_report(&cfg).unwrap();
    assert_eq!(preview(network(&cfg, 3)), vec![Ok(local); 3]);

    let mut other = network(&cfg, 3);
    other[2].model_path = dir.path().join("other.gguf");
    let changed = tiny::TinyConfig {
        extra_tokens: 1,
        ..Default::default()
    };
    tiny::write_groups::<2, 8>(&other[2].model_path, &changed).unwrap();
    for r in preview(other) {
        let e = r.unwrap_err();
        assert!(e.contains("rank 2") && e.contains("GGUF headers"), "{e}");
    }
    let mut unsupported = network(&cfg, 2).pop().unwrap();
    unsupported.model_path = dir.path().into();
    assert!(
        check_config(&unsupported)
            .unwrap_err()
            .to_string()
            .contains("GGUF")
    );
}

#[test]
fn build_mismatch_reaches_every_rank() {
    let cfg = LmConfig::new("unused", DeviceChoice::Cpu);
    std::thread::scope(|s| {
        for c in network(&cfg, 3) {
            s.spawn(move || {
                let t = c.tp_net.unwrap();
                let mut mesh = tp_net::connect_data(&t, t.timeout, true).unwrap();
                let mut ids = [[1; 32]; 5];
                if t.rank == 1 {
                    ids[2][31] ^= 1;
                }
                let e = agree(&mut mesh, ids).unwrap_err().to_string();
                assert!(e.contains("rank 1") && e.contains("build"), "{e}");
            });
        }
    });
}

fn executor(mut cfg: LmConfig) -> (Executor, Start, Option<[u8; 32]>) {
    let g = GgufFile::open(&cfg.model_path).unwrap();
    let (n, rank) = ranks(&cfg).unwrap();
    let (mesh, vector) = if let Some(t) = &cfg.tp_net {
        let p = prepare(&cfg, t, &g).unwrap();
        cfg.tp_planned = p.planned.map(|x| Arc::new(x.0));
        (Some(p.mesh), p.vector)
    } else {
        if cfg.tp_plan.is_some() {
            cfg.tp_planned = Some(Arc::new(plan(&cfg, &g, n).unwrap().0));
        }
        let hp = crate::model::core::Hparams::from_gguf(&g).unwrap();
        (
            None,
            cfg.control_vector
                .as_ref()
                .map(|o| cvec::ControlVector::open(o, &hp, hp.arch.name()).unwrap()),
        )
    };
    let (g, start) = start(&cfg, g, mesh).unwrap();
    let start = start.unwrap();
    let mut b = crate::ggml::Backend::cpu().unwrap();
    b.set_threads(1);
    b.set_use_ref(true);
    let mut m = Model::load(&g, |_| b.buffer_type()).unwrap();
    if n > 2 {
        m.set_attention(crate::model::core::Attention::Paged);
    }
    start.set_sums(&mut m);
    if let Some(p) = cfg.tp_planned {
        m.set_tp_plan(&p, rank);
    }
    m.set_control_vector(vector.as_ref()).unwrap();
    let digest = vector.map(|v| super::super::steering::Vector::new(&v).digest);
    let e = Executor::new(m, b, 12, 3, 0).unwrap();
    assert!(!e.conv_tiers_addressable());
    (e, start, digest)
}

fn logits(mut ranks: Vec<LmConfig>, lose_peer: bool) -> Vec<u32> {
    let first = ranks.remove(0);
    let (send, recv) = std::sync::mpsc::channel();
    let (done, ended) = std::sync::mpsc::channel();
    let workers: Vec<_> = ranks
        .into_iter()
        .map(|cfg| {
            let send = send.clone();
            let done = done.clone();
            std::thread::spawn(move || {
                let (e, start, digest) = executor(cfg);
                if start.rank == 1
                    && let Via::Net { comm, .. } = &start.via
                {
                    send.send(comm.comm().clone()).unwrap();
                }
                follow(e, start, (12, None), vec![], None, 1, digest);
                done.send(()).unwrap();
            })
        })
        .collect();
    let (mut e, start, digest) = executor(first);
    lead(&mut e, start, 12, None, false, digest).unwrap();
    let blocks = [vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10, 11]];
    let batch = |tokens, n_past| Group {
        slot: 0,
        verify: false,
        seqs: blocks
            .iter()
            .map(|blocks| SeqInput {
                tokens,
                n_past,
                blocks,
                ring: 0,
                logits: Logits::All,
                media: None,
            })
            .collect(),
    };
    let mut bits = Vec::new();
    for factors in [[0.; 3], [1., 0., -0.5], [0., -0.5, 1.]] {
        for (slot, factor) in factors.into_iter().enumerate() {
            e.clear_slot(slot);
            if digest.is_some() {
                e.set_steer(slot, factor);
            }
        }
        for g in [batch(&[3, 5, 7, 11], 0), batch(&[13], 4)] {
            let out = e.step(&[g]).unwrap();
            assert!(!out.rows.is_empty());
            bits.extend(out.rows.into_iter().flatten().map(f32::to_bits));
        }
    }
    if lose_peer {
        recv.recv().unwrap().abort("lost peer".into());
        assert!(e.step(&[batch(&[17], 5)]).is_err());
        assert!(e.step(&[batch(&[17], 5)]).is_err());
        for _ in &workers {
            ended.recv_timeout(Duration::from_secs(25)).unwrap();
        }
    }
    drop(e);
    for worker in workers {
        worker.join().unwrap();
    }
    bits
}

#[test]
fn loopback_matches_local_mixed_logits_and_stops_on_failure() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    let vector = dir.path().join("vector.gguf");
    let cpu = crate::ggml::Backend::cpu().unwrap().buffer_type();
    use crate::model::{gemma4, muse, nemochonk, qwen4};
    for (model, n, planned, steer) in [
        ("qwen", 2, true, false),
        ("qwen", 2, false, true),
        ("qwen", 3, true, true),
        ("muse", 2, true, true),
        ("gemma", 2, true, true),
        ("qwen4", 2, true, true),
        ("nemo", 2, true, true),
    ] {
        match model {
            "muse" => muse::tiny::write_heads(&path, 11, 8, 2).unwrap(),
            "gemma" => gemma4::tiny::write_dense(&path, 11).unwrap(),
            "qwen4" => qwen4::tiny::write_tp(&path, None, 11).unwrap(),
            "nemo" => nemochonk::tiny::write(&path, 13, 4096).unwrap(),
            _ => tiny::write_groups::<2, 8>(&path, &Default::default()).unwrap(),
        }
        let hp = crate::model::core::Hparams::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
        super::super::steering::tests::write_vector(&vector, hp.n_layer);
        let mut cfg = LmConfig::new(&path, DeviceChoice::Cpu);
        cfg.tp = n;
        cfg.tp_plan = planned.then_some(Mode::Run);
        cfg.control_vector = steer.then(|| cvec::Options {
            path: vector.clone(),
            scale: 1.,
            layers: None,
            mode: None,
            default_on: false,
        });
        let sum = PairSum::group(&vec![cpu; n], &vec![cpu; 2 * (n - 1)], cpu, 4096).unwrap();
        let local = logits(tp_pair::rank_configs(&cfg, Arc::new(sum), 0), false);
        let net = logits(network(&cfg, n), n == 3);
        assert!(
            net == local,
            "{model}, ranks {n}, planned {planned}, vector {steer}"
        );
        let len = net.len() / 3;
        assert_eq!(net[..len] != net[len..2 * len], steer);
    }
}
