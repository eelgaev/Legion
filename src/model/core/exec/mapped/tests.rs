use std::sync::Arc;

use super::super::tp_lead::TpLead;
use super::super::{Executor, Group, KV_BLOCK, Logits, SeqInput};
use super::{first_past, listed};
use crate::ggml::Backend;
use crate::kv::BlockPool;
use crate::model::core::pair::sum::PairSum;
use crate::node::{Reply, Request};

/// The blocks with memory on a rank with `fast` blocks in VRAM once `asked` are asked for: whole
/// pieces of `piece` past those.
fn pieces(fast: usize, piece: usize, asked: usize) -> usize {
    fast + asked.saturating_sub(fast).div_ceil(piece) * piece
}

/// Rank 0 on the CPU with `n_blocks` KV blocks, all with memory, and a rank 1 that answers with
/// `rank1`.
fn pair(n_blocks: usize, mut rank1: impl FnMut(usize) -> Reply + Send + 'static) -> Executor {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    crate::model::nemochonk::tiny::write(&path, 11, 8).unwrap();
    let g = crate::gguf::GgufFile::open(&path).unwrap();
    let cpu = Backend::cpu().unwrap();
    let buft = cpu.buffer_type();
    let model = crate::model::core::Model::load(&g, |_| buft).unwrap();
    let mut exec = Executor::new(model, cpu, n_blocks, 1, 0).unwrap();
    let sum = Arc::new(PairSum::new([buft, buft], buft, 64).unwrap());
    let (link, serve) = crate::node::local::local_link();
    let rank1 = std::thread::spawn(move || {
        serve.serve(&mut |req| match req {
            Request::TpKvBack { blocks } => rank1(blocks as usize),
            r => panic!("a step or another request was sent: {r:?}"),
        })
    });
    exec.set_tp_lead(TpLead::pair(link, sum, Some(rank1)));
    exec
}

fn backed(n: usize) -> Reply {
    Reply::Backed { blocks: n as u64 }
}

/// #1528: rank 1's pieces end at other blocks than rank 0's (here rank 0 has all of its memory at
/// once). The scheduler's limit is what both have, however many blocks a step asks for.
#[test]
fn no_block_is_handed_out_that_a_rank_has_no_memory_for() {
    let (n, fast, piece) = (200, 22, 16);
    for step in [1, 3, 7, 16, 40] {
        let has = Arc::new(std::sync::atomic::AtomicUsize::new(fast));
        let seen = has.clone();
        let mut exec = pair(n, move |asked| {
            let to = pieces(fast, piece, asked).min(n);
            backed(
                seen.fetch_max(to, std::sync::atomic::Ordering::SeqCst)
                    .max(to),
            )
        });
        exec.back_kv_host(1).unwrap();
        assert_eq!(exec.kv_backed_blocks(), pieces(fast, piece, 1));
        let mut pool = BlockPool::with_fast(n as u32, KV_BLOCK as u32, 9);
        pool.set_slow_limit(exec.kv_backed_blocks() as u32);
        let mut taken = 0;
        while taken < n {
            // As `Worker::back_kv_host` does.
            let need = step.min(n - taken);
            if need > pool.allocatable() as usize {
                exec.back_kv_host(pool.limit_for(need as u32) as usize)
                    .unwrap();
                pool.set_slow_limit(exec.kv_backed_blocks() as u32);
            }
            for _ in 0..need {
                let b = pool.allocate().expect("asked for").0 as usize;
                let on_rank1 = has.load(std::sync::atomic::Ordering::SeqCst);
                assert!(b < on_rank1, "block {b}, rank 1 has {on_rank1}");
            }
            taken += need;
        }
        assert_eq!(exec.kv_backed_blocks(), n);
    }
}

/// A rank that cannot grow keeps the limit where every rank has memory, and so does one that has
/// fewer blocks than asked for.
#[test]
fn a_rank_that_cannot_grow_stops_the_blocks_of_all() {
    for bad in [Reply::Error("no memory".into()), backed(20), Reply::Done] {
        let mut exec = pair(100, move |asked| match asked {
            0..=16 => backed(16),
            _ => bad.clone(),
        });
        exec.back_kv_host(10).unwrap();
        assert_eq!(exec.kv_backed_blocks(), 16);
        let e = exec.back_kv_host(40).unwrap_err();
        assert!(e.contains("rank 1"), "{e}");
        assert_eq!(exec.kv_backed_blocks(), 16);
    }
}

/// Before the first block is handed out rank 1 has what rank 0 has: its share in VRAM may be the
/// smaller one.
#[test]
fn the_ranks_are_levelled_before_the_first_block() {
    let mut exec = pair(64, |asked| backed(asked.max(5)));
    exec.level_kv().unwrap();
    assert_eq!(exec.kv_backed_blocks(), 64);
}

/// A step whose blocks lack memory on some rank fails before any rank gets it (the pair's rank 1
/// panics on a step here).
#[test]
fn a_step_past_the_blocks_with_memory_is_not_run() {
    let mut exec = pair(8, |_| backed(4));
    exec.back_kv_host(4).unwrap();
    let tokens = [1u32; 10];
    let mut step = |blocks: &[u32]| {
        let seq = SeqInput {
            tokens: &tokens,
            n_past: (blocks.len() - 1) * KV_BLOCK,
            blocks,
            ring: 0,
            logits: Logits::Last,
            media: None,
            tree: None,
        };
        let groups = [Group {
            slot: 0,
            seqs: vec![seq],
            verify: false,
        }];
        assert_eq!(
            exec.blocks_mapped(&groups).is_ok(),
            blocks.iter().all(|&b| b < 4)
        );
        exec.blocks_mapped(&groups).err().map(|_| {
            let e = exec.step(&groups).unwrap_err().to_string();
            let _ = exec.mtp_step(&groups, &[]).unwrap_err();
            e
        })
    };
    assert_eq!(step(&[0, 3]), None);
    let e = step(&[0, 3, 4]).unwrap();
    assert!(e.contains("KV block 4 has no memory on every GPU"), "{e}");
}

/// So does a copy of KV blocks, whichever side lacks the memory (the pair's rank 1 panics on a copy
/// here).
#[test]
fn a_copy_past_the_blocks_with_memory_is_not_made() {
    let mut exec = pair(8, |_| backed(4));
    exec.back_kv_host(4).unwrap();
    assert!(exec.copies_mapped(&[(0, 3), (2, 1)]).is_ok());
    for pairs in [[(0, 1), (2, 4)], [(5, 1), (2, 3)]] {
        let e = exec.copy_kv_blocks(&pairs).unwrap_err().to_string();
        assert!(e.contains("has no memory on every GPU"), "{e}");
        assert!(e.contains("nothing was copied"), "{e}");
    }
}

#[test]
fn the_first_block_past_the_memory_is_named() {
    let seqs: [&[u32]; 3] = [&[0, 9, 2], &[], &[3, 12, 30]];
    assert_eq!(first_past(seqs.into_iter(), 31), None);
    assert_eq!(first_past(seqs.into_iter(), 12), Some(12));
    assert_eq!(first_past(seqs.into_iter(), 9), Some(9));
}

/// What the check costs a step of 16 chats of 4,096 blocks (262,144 tokens) each:
/// `cargo test --release -- --ignored --nocapture the_check_of_a_big_step`.
#[test]
#[ignore = "timing"]
fn the_check_of_a_big_steps_blocks_takes_microseconds() {
    let blocks: Vec<Vec<u32>> = (0..16)
        .map(|i| (i * 4096..(i + 1) * 4096).collect())
        .collect();
    let t = std::time::Instant::now();
    for _ in 0..1000 {
        let seqs = blocks.iter().map(Vec::as_slice);
        assert_eq!(first_past(std::hint::black_box(seqs), 1 << 20), None);
    }
    eprintln!("{:.2} us a step", t.elapsed().as_secs_f64() * 1e3);
}

#[test]
fn address_ranges_are_listed_by_address_and_joined() {
    let all = vec![
        ("KV", 0x4000, 0x5000),
        ("compute", 0x9000, 0xa000),
        ("KV", 0x3000, 0x4000),
        ("KV without memory", 0x5000, 0x6000),
        ("KV", 0x7000, 0x7000),
    ];
    assert_eq!(
        listed(all),
        "KV 0x3000-0x5000, KV without memory 0x5000-0x6000, compute 0x9000-0xa000"
    );
}
