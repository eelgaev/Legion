use super::*;
use legion::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use legion::model::core::{cvec::ControlVector, pair::sum::PairSum};
use legion::{tp, tp_net::shard};
use std::sync::Arc;

#[path = "../tp_checkpoint/tests.rs"]
mod network;

#[tokio::test(flavor = "multi_thread")]
async fn flash_rank_conversion_and_mixed_scores() {
    let dir = tempfile::tempdir().unwrap();
    checkpoint_split::<128>(dir.path(), SHUFFLED, true, None);
    network::run(dir.path()).await;
}

#[test]
fn planned_flash_target_and_head() {
    let dir = tempfile::tempdir().unwrap();
    checkpoint_split::<128>(dir.path(), SHUFFLED, true, Some(3));
    let mut cfg = LmConfig::new(dir.path(), DeviceChoice::Cpu);
    cfg.tp = 2;
    cfg.tp_plan = Some(tp::Mode::Check);
    cfg.spec.kind = legion::spec::SpecKind::Mtp;
    let said = LmEngine::tp_plan_report(&cfg).unwrap();
    for line in [
        "file 0, hand splitter: same ranges",
        "file 1, hand splitter: refused",
        "2 a drafted token",
    ] {
        assert!(said.contains(line), "{said}");
    }

    let g = GgufFile::open(dir.path()).unwrap();
    let h = legion::hf::open_mtp(dir.path(), &Default::default()).unwrap();
    let p = tp::plan(&[&g, &h], 2).unwrap();
    let cpu = Backend::cpu().unwrap().buffer_type();
    let sums = [(); 3].map(|()| Arc::new(PairSum::new([cpu; 2], cpu, 4096).unwrap()));
    // The target's logits and hidden rows, and the head's after `rows` (else its own target's).
    // `nudge` moves every layer's writes by about the last bit of an F32, as another order of
    // its sums does.
    let nudge = network::vector(dir.path(), LAYERS.len());
    let run =
        |g: &GgufFile, h: &GgufFile, rank: Option<(usize, bool)>, by: f32, rows: Option<&[f32]>| {
            use legion::model::core::{Executor, Group, Logits, SeqInput};
            let mut b = Backend::cpu().unwrap();
            b.set_threads(1);
            b.set_use_ref(true);
            let mut m = Model::load(g, |_| cpu).unwrap();
            m.load_mtp(h, |_| cpu).unwrap();
            if let Some((rank, planned)) = rank {
                m.set_tp_pair(Some((sums[usize::from(planned)].clone(), rank)));
                if planned {
                    m.set_tp_plan(&p, rank);
                }
            }
            if by != 0. {
                let v = ControlVector::open(&nudge, &m.hp, m.hp.arch.name()).unwrap();
                m.set_control_vector(Some(&v)).unwrap();
            }
            let mut e = Executor::new(m, b, 4, 1, 0).unwrap();
            if by != 0. {
                e.set_steer(0, by);
            }
            e.enable_mtp().unwrap();
            e.capture_hidden(vec![LAYERS.len() - 1]);
            let group = || Group {
                slot: 0,
                verify: false,
                seqs: vec![SeqInput {
                    tokens: PROMPT,
                    n_past: 0,
                    blocks: &[0, 1, 2, 3],
                    ring: 0,
                    logits: Logits::All,
                    media: None,
                }],
            };
            let out = e.step(&[group()]).unwrap();
            let own = [
                &vec![0.; e.mtp_width()][..],
                &out.hidden[0][..out.hidden[0].len() - e.mtp_width()],
            ]
            .concat();
            let mtp = e.mtp_step(&[group()], rows.unwrap_or(&own)).unwrap();
            let logits: Vec<f32> = out.rows.into_iter().flatten().collect();
            [logits, mtp.hidden, own]
        };
    let whole = run(&g, &h, None, 0., None);
    // Each layer's input (after the first), then the last mixer's output.
    let taps = |g: &GgufFile, rank: Option<usize>| {
        use legion::model::core::{Executor, Group, Logits, SeqInput};
        let mut b = Backend::cpu().unwrap();
        b.set_threads(1);
        b.set_use_ref(true);
        let mut m = Model::load(g, |_| cpu).unwrap();
        if let Some(rank) = rank {
            m.set_tp_pair(Some((sums[2].clone(), rank)));
        }
        let mut e = Executor::new(m, b, 4, 1, 0).unwrap();
        e.capture_hidden((0..LAYERS.len()).collect());
        let seq = SeqInput {
            tokens: PROMPT,
            n_past: 0,
            blocks: &[0, 1, 2, 3],
            ring: 0,
            logits: Logits::All,
            media: None,
        };
        let group = Group {
            slot: 0,
            verify: false,
            seqs: vec![seq],
        };
        e.step(&[group]).unwrap().hidden
    };
    let rows = Some(&whole[2][..]);
    let rank = |r| {
        let mine = tp::view(&g, 0, &p, r).unwrap();
        assert_eq!(Model::ngram_table_info(&mine).unwrap().len(), 2);
        let hand = shard::view(&g, r, 2).unwrap();
        let a = Weights::load(&mine, |_| cpu).unwrap();
        let b = Weights::load(&hand, |_| cpu).unwrap();
        for t in hand.tensors() {
            assert_eq!(t.shape, mine.tensor(&t.name).unwrap().shape);
            assert_eq!(
                a.get(&t.name).unwrap().bytes(),
                b.get(&t.name).unwrap().bytes(),
                "{}",
                t.name
            );
        }
        let head = tp::view(&h, 1, &p, r).unwrap();
        let name = "blk.4.ffn_down_exps.scale";
        assert_eq!(head.tensor(name).unwrap().shape, [2, 2, 8]);
        let all = Weights::load(&h, |_| cpu).unwrap();
        let part = Weights::load(&head, |_| cpu).unwrap();
        let expected: Vec<_> = all
            .get(name)
            .unwrap()
            .bytes()
            .chunks_exact(16)
            .flat_map(|row| row[8 * r..8 * r + 8].iter().copied())
            .collect();
        assert_eq!(part.get(name).unwrap().bytes(), expected);
        let ours = run(&mine, &head, Some((r, true)), 0., rows);
        // The hand split's target has the same bytes, so the plan's graphs give the same bits.
        // Its splitter takes no block-scaled head: the plan's here too.
        let theirs = run(&hand, &head, Some((r, false)), 0., rows);
        assert_eq!(ours, theirs, "plan and hand split");
        ours
    };
    let two = std::thread::scope(|s| {
        let other = s.spawn(|| rank(1));
        let got = rank(0);
        assert_eq!(got, other.join().unwrap());
        got
    });
    let by_token = |x: &[f32], y: &[f32]| -> String {
        assert_eq!(x.len(), y.len());
        let n = y.len() / PROMPT.len();
        let rows = x.chunks(n).zip(y.chunks(n));
        rows.map(|(a, b)| format!("{:.0e} ", rel_rmse(a, b)))
            .collect()
    };
    let parts = std::thread::scope(|s| {
        let share = |r| shard::view(&g, r, 2).unwrap();
        let other = s.spawn(move || taps(&share(1), Some(1)));
        let got = taps(&share(0), Some(0));
        assert_eq!(got, other.join().unwrap());
        got
    });
    for (il, (a, b)) in parts.iter().zip(taps(&g, None)).enumerate() {
        println!("after layer {il}, two ranks: {}", by_token(a, &b));
    }
    println!("target, two ranks: {}", by_token(&two[0], &whole[0]));
    println!("head, two ranks:   {}", by_token(&two[1], &whole[1]));
    let mut floor = [1e-3f64; 2];
    for by in [1e-6f32, -1e-6, 4e-6, -4e-6, 2e-5, -2e-5] {
        let near: Vec<f32> = whole[2].iter().map(|x| x * (1. + by)).collect();
        let noise = run(&g, &h, None, by, Some(&near));
        println!(
            "target, nudge {by:+.0e}: {}",
            by_token(&noise[0], &whole[0])
        );
        println!(
            "head, nudge {by:+.0e}:   {}",
            by_token(&noise[1], &whole[1])
        );
        for i in 0..2 {
            floor[i] = floor[i].max(rel_rmse(&noise[i], &whole[i]));
        }
    }
    for (what, i) in [("target", 0), ("head", 1)] {
        let err = rel_rmse(&two[i], &whole[i]);
        assert!(
            err < 3. * floor[i],
            "{what}: two ranks {err} from one, rounding alone {}",
            floor[i]
        );
    }
}
