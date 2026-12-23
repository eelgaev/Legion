use super::*;
use legion::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use legion::model::core::pair::sum::PairSum;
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
    let sum = Arc::new(PairSum::new([cpu; 2], cpu, 4096).unwrap());
    let run = |g: &GgufFile, h: &GgufFile, rank: Option<usize>| {
        use legion::model::core::{Executor, Group, Logits, SeqInput};
        let mut b = Backend::cpu().unwrap();
        b.set_threads(1);
        b.set_use_ref(true);
        let mut m = Model::load(g, |_| cpu).unwrap();
        m.load_mtp(h, |_| cpu).unwrap();
        if let Some(rank) = rank {
            m.set_tp_pair(Some((sum.clone(), rank)));
            m.set_tp_plan(&p, rank);
        }
        let mut e = Executor::new(m, b, 4, 1, 0).unwrap();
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
        let mut rows = vec![0.; e.mtp_width()];
        rows.extend_from_slice(&out.hidden[0][..out.hidden[0].len() - e.mtp_width()]);
        let mtp = e.mtp_step(&[group()], &rows).unwrap();
        [
            out.rows.into_iter().flatten().collect::<Vec<_>>(),
            mtp.hidden,
        ]
    };
    let whole = run(&g, &h, None);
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
        run(&mine, &head, Some(r))
    };
    let two = std::thread::scope(|s| {
        let other = s.spawn(|| rank(1));
        let got = rank(0);
        assert_eq!(got, other.join().unwrap());
        got
    });
    for (a, b) in whole.iter().zip(&two) {
        assert!(!a.is_empty());
        assert_eq!(a.len(), b.len());
        let err = rel_rmse(a, b);
        assert!(err < 5e-3, "relative error {err}");
    }
}
