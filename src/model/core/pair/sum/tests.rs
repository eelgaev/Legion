//! The pair all-reduce on two CPU "GPUs" (a thread with a graph each): sums layer after layer,
//! in one piece and in several, over repeated runs of the same graphs.

use super::*;
use crate::ggml::{Backend, ComputeAllocator, Context};

const E: i64 = 12;
const LAYERS: usize = 4;

/// Deterministic values in [-1, 1).
pub(super) fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// Rank `me`'s graph: per layer, its part `x * (me + 2) + bias` summed with the other's; the
/// sum is the next layer's input. Runs `runs` times; returns each run's output.
fn rank(sum: &PairSum, me: usize, n: i64, x0: &[f32], runs: usize) -> Vec<Vec<f32>> {
    let mut backend = Backend::cpu().unwrap();
    let ctx = Context::new(256, 256);
    let x_in = ctx.new_tensor(types::F32, &[E, n]).as_input();
    let bias = ctx.new_tensor(types::F32, &[E, n]).as_input();
    let mut x = x_in;
    for _ in 0..LAYERS {
        let part = ctx.add(ctx.scale(x, me as f32 + 2.0), bias);
        x = all_reduce(&ctx, sum, me, part);
    }
    let out = x.as_output();
    let mut graph = ctx.new_graph(256);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    (0..runs)
        .map(|_| {
            // The allocator may reuse the inputs' memory for the graph's own tensors.
            x_in.set_f32(x0);
            bias.set_f32(&noise((E * n) as usize, 7 + me as u64));
            backend.compute(&graph).unwrap();
            out.to_f32()
        })
        .collect()
}

fn expected(x0: &[f32]) -> Vec<f32> {
    let b: Vec<Vec<f32>> = (0..2).map(|r| noise(x0.len(), 7 + r)).collect();
    let mut x = x0.to_vec();
    for _ in 0..LAYERS {
        x = (0..x.len())
            .map(|i| {
                let p0 = x[i] * 2.0 + b[0][i];
                let p1 = x[i] * 3.0 + b[1][i];
                p0 + p1
            })
            .collect();
    }
    x
}

pub(super) fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn check(slot_bytes: usize, n: i64) {
    let cpu = Backend::cpu().unwrap().buffer_type();
    let sum = PairSum::new([cpu, cpu], cpu, slot_bytes).unwrap();
    let x0 = noise((E * n) as usize, 1);
    let want = expected(&x0);
    let (a, b) = std::thread::scope(|s| {
        let h = s.spawn(|| rank(&sum, 1, n, &x0, 3));
        let a = rank(&sum, 0, n, &x0, 3);
        (a, h.join().unwrap())
    });
    assert!(!sum.failed(), "a wait timed out");
    for (run, (a, b)) in a.iter().zip(&b).enumerate() {
        assert_eq!(bits(a), bits(&want), "slot {slot_bytes}, run {run}: rank 0");
        assert_eq!(bits(b), bits(&want), "slot {slot_bytes}, run {run}: rank 1");
    }
    // One message per piece per sum on each rank.
    let per_sum = ((E * n * 4) as usize).div_ceil(slot_bytes) as u64;
    for r in 0..2 {
        assert_eq!(
            sum.sent[r].load(Ordering::Relaxed),
            per_sum * LAYERS as u64 * 3
        );
    }
}

#[test]
fn both_ranks_get_the_same_sums() {
    check(SLOT_BYTES, 5);
}

#[test]
fn a_sum_bigger_than_a_slot_goes_in_pieces() {
    // 12 x 7 values = 336 bytes in slots of 64: six pieces, the last short.
    check(64, 7);
}

#[test]
fn pieces_cover_the_sum() {
    let cpu = Backend::cpu().unwrap().buffer_type();
    let sum = PairSum::new([cpu, cpu], cpu, 32).unwrap();
    let same = |v: &[(usize, usize)]| v.iter().map(|&p| [p, p]).collect::<Vec<_>>();
    let p: Vec<_> = sum.pieces(100, 100).collect();
    assert_eq!(p, same(&[(0, 32), (32, 32), (64, 32), (96, 4)]));
    assert_eq!(sum.pieces(32, 32).count(), 1);
    // A longer share on one side: both GPUs count the same messages, the last without bytes.
    let p: Vec<_> = sum.pieces(20, 40).collect();
    assert_eq!(p, vec![[(0, 20), (0, 32)], [(20, 0), (32, 8)]]);
    let q: Vec<_> = sum.pieces(40, 20).map(|[a, b]| [b, a]).collect();
    assert_eq!(p, q);
    assert_eq!(sum.slot_bytes(), 32);
}

/// Each rank keeps its share of a sum's columns, works on it, and both gather all of them: the
/// bits of the same work on the whole sum. With even and uneven shares, in one message and in
/// several, the shorter share's last ones empty.
#[test]
fn shares_scatter_and_gather_the_sums_bits() {
    let cpu = Backend::cpu().unwrap().buffer_type();
    for (slot, n, cut) in [(SLOT_BYTES, 6, 3), (64, 7, 3), (64, 9, 1), (48, 9, 8)] {
        let sum = PairSum::new([cpu, cpu], cpu, slot).unwrap();
        let part = |r: usize| noise((E * n) as usize, 21 + r as u64);
        let ids: Vec<i32> = (0..2 * n as i32).map(|i| i * 7 - 5).collect();
        let run = |me: usize| {
            let mut backend = Backend::cpu().unwrap();
            let ctx = Context::new(64, 64);
            let x = ctx.new_tensor(types::F32, &[E, n]).as_input();
            let mine = [0..cut, cut..n as usize][me].clone();
            let i = ctx
                .new_tensor(types::I32, &[2, mine.len() as i64])
                .as_input();
            let own = ctx.scale(reduce_scatter(&ctx, &sum, me, x, cut), 3.0);
            let all = all_gather(&ctx, &sum, me, own, n, cut).as_output();
            let picks = all_gather(&ctx, &sum, me, i, n, cut).as_output();
            let mut graph = ctx.new_graph(64);
            graph.expand(all);
            graph.expand(picks);
            ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
                .unwrap();
            let mut out = Vec::new();
            for _ in 0..2 {
                x.set_f32(&part(me));
                i.set_i32(&ids[2 * mine.start..2 * mine.end]);
                backend.compute(&graph).unwrap();
                out.push((bits(&all.to_f32()), picks.to_i32()));
            }
            out
        };
        let (a, b) = std::thread::scope(|s| {
            let h = s.spawn(|| run(1));
            (run(0), h.join().unwrap())
        });
        assert!(!sum.failed(), "a wait timed out");
        let want: Vec<f32> = (part(0).iter().zip(&part(1)))
            .map(|(a, b)| (a + b) * 3.0)
            .collect();
        for r in a.iter().chain(&b) {
            assert_eq!(r.0, bits(&want), "slot {slot}, {cut} of {n}");
            assert_eq!(r.1, ids, "slot {slot}, {cut} of {n}");
        }
        assert_eq!(
            sum.sent[0].load(Ordering::Relaxed),
            sum.sent[1].load(Ordering::Relaxed)
        );
    }
}

#[test]
fn threads_meet_at_the_same_sum() {
    let cpu = Backend::cpu().unwrap().buffer_type();
    let sum = PairSum::new([cpu, cpu], cpu, 32).unwrap();
    std::thread::scope(|s| {
        let h = s.spawn(|| {
            for k in 1..=50 {
                sum.meet(&sum.arrived, 1, k).unwrap();
                sum.meet(&sum.queued, 1, k).unwrap();
            }
        });
        for k in 1..=50 {
            sum.meet(&sum.arrived, 0, k).unwrap();
            // Rank 1 reached sum k: never further than k + 1 while this one is at k.
            assert!(sum.queued[1].load(Ordering::Acquire) <= k);
            sum.meet(&sum.queued, 0, k).unwrap();
        }
        h.join().unwrap();
    });
    assert!(!sum.failed());
}

#[test]
fn chunks_of_a_host_sum() {
    // Both slots' flags, one per chunk, never shared between the slots.
    assert_eq!(host_hdr(SLOT_BYTES), 2 * 1024 * HOST_FLAG_STRIDE);
    assert_eq!(host_hdr(HOST_CHUNK + 16), 2 * 2 * HOST_FLAG_STRIDE);
    // One Flash-Next token is one block, 16 are ten, a prompt step takes the most.
    assert_eq!(host_blocks(16, MAX_BLOCKS), 1);
    assert_eq!(host_blocks(2560 * 4, MAX_BLOCKS), 1);
    assert_eq!(host_blocks(16 * 2560 * 4, MAX_BLOCKS), 10);
    assert_eq!(host_blocks(SLOT_BYTES, MAX_BLOCKS), MAX_BLOCKS as u32);
}

#[test]
fn a_host_pair_keeps_its_counters_apart() {
    let cpu = Backend::cpu().unwrap().buffer_type();
    let near = PairSum::new([cpu, cpu], cpu, 64).unwrap();
    assert!(!near.over_host());
    assert!(near.inbox.iter().all(|i| i.own == i.hdr));
    let far = PairSum::through_host([cpu, cpu], cpu, 64).unwrap();
    assert!(far.over_host());
    assert!(far.inbox.iter().all(|i| i.own != i.hdr));
}

/// A launch that failed counts for nothing and stops the pair: the other thread, which got to
/// the same sums already, neither waits nor goes on as if they had been queued.
#[test]
fn a_failed_launch_never_counts_as_sent() {
    let cpu = Backend::cpu().unwrap().buffer_type();
    let sum = PairSum::new([cpu, cpu], cpu, 32).unwrap();
    let ctx = Context::new(8, 0);
    let node = all_reduce(&ctx, &sum, 0, ctx.new_tensor(types::F32, &[4]));
    sum.arrived[1].store(1, Ordering::Release);
    sum.queued[1].store(3, Ordering::Release);
    // SAFETY: a node of a live sum; nothing is launched.
    unsafe {
        (MEETING.before)(&*node.raw(), 3).unwrap();
        assert!((MEETING.after)(&*node.raw(), 3, false).is_err());
    }
    assert!(sum.failed());
    assert_eq!(sum.queued[0].load(Ordering::Acquire), 0);
    // Rank 0 did reach sum 1, but nobody passes a sum once the pair gave up.
    assert!(sum.meet(&sum.arrived, 1, 1).is_err());
}

/// The CPU twin of the kernel's rule: what the other rank never sent is not added.
#[test]
fn a_slot_that_was_never_sent_is_not_added() {
    let cpu = Backend::cpu().unwrap().buffer_type();
    let sum = PairSum::new([cpu, cpu], cpu, 64).unwrap();
    // SAFETY: rank 0's inbox, host memory of two slots; no rank runs yet.
    unsafe { std::ptr::write_bytes(sum.slot_of(0, 0) as *mut u8, 0x40, 2 * 64) };
    sum.abort("test");
    let out = rank(&sum, 0, 7, &noise((E * 7) as usize, 1), 1);
    assert_eq!(out, vec![vec![0.0; (E * 7) as usize]]);
}

/// The same of the kernel, alone on one GPU.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn the_kernel_does_not_add_a_slot_that_was_never_sent() {
    let mut b = crate::ggml::backend_by_name("CUDA0").unwrap();
    let gpu = b.buffer_type();
    let host = b.device().host_buffer_type().unwrap();
    let sum = PairSum::new([gpu; 2], host, 32).unwrap();
    let c = Context::new(8, 0);
    let x = c.new_tensor(types::F32, &[4]);
    let y = all_reduce(&c, &sum, 0, x);
    c.alloc_tensors(gpu).unwrap();
    x.set_f32(&[1.0; 4]);
    y.set_f32(&[2.0; 4]);
    sum.abort("test");
    // SAFETY: both inboxes on this GPU; nobody sends to rank 0.
    unsafe { launch(&*y.raw(), b.cuda_launch_stream().unwrap()).unwrap() };
    b.synchronize();
    assert_eq!(y.to_f32(), [0.0; 4]);
}

/// The three exchanges between two GPUs, with a step's shapes (8,192 tokens of 2,048 values, and an
/// odd number): the exact sums and columns on both, and the time of each.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs two GPUs (peer access)"]
fn two_gpus_exchange_shares() {
    crate::model::core::pair::link::enable_peers(&[(0, 1)]).unwrap();
    let gpu = |i: usize| crate::ggml::backend_by_name(&format!("CUDA{i}")).unwrap();
    let host = gpu(0).device().host_buffer_type().unwrap();
    const ROW: i64 = 2048;
    for (n, cut) in [(8192i64, 4096usize), (611, 305), (8192, 5001)] {
        let inboxes = [0, 1].map(|i| gpu(i).buffer_type());
        let sum = PairSum::new(inboxes, host, SLOT_BYTES).unwrap();
        let part = |r: usize| noise((ROW * n) as usize, 31 + r as u64);
        let run = |me: usize| {
            let mut backend = gpu(me);
            let inputs = Context::new(4, 0);
            let x = inputs.new_tensor(types::F32, &[ROW, n]);
            inputs.alloc_tensors(backend.buffer_type()).unwrap();
            x.set_f32(&part(me));
            let ctx = Context::new(16, 16);
            let whole = all_reduce(&ctx, &sum, me, x).as_output();
            let mine = reduce_scatter(&ctx, &sum, me, x, cut).as_output();
            let all = all_gather(&ctx, &sum, me, mine, n, cut).as_output();
            let graphs = [whole, mine, all].map(|t| {
                let mut g = ctx.new_graph(16);
                g.expand(t);
                g
            });
            // One graph's allocation holds all three nodes.
            let mut every = ctx.new_graph(16);
            every.expand(whole);
            every.expand(all);
            ctx.alloc_graph(&every, ComputeAllocator::new(backend.buffer_type()))
                .unwrap();
            let mut ms = [0.0; 3];
            for (g, ms) in graphs.iter().zip(&mut ms) {
                backend.compute(g).unwrap();
                let t0 = Instant::now();
                for _ in 0..20 {
                    backend.compute(g).unwrap();
                }
                *ms = t0.elapsed().as_secs_f64() * 50.0;
            }
            (bits(&whole.to_f32()), bits(&all.to_f32()), ms)
        };
        let (a, b) = std::thread::scope(|s| {
            let h = s.spawn(|| run(1));
            (run(0), h.join().unwrap())
        });
        assert!(!sum.failed(), "{:?}", sum.error());
        println!(
            "{n} columns cut at {cut}: sum, scatter, scatter + gather {:.3?} ms",
            a.2
        );
        let want: Vec<f32> = part(0).iter().zip(&part(1)).map(|(a, b)| a + b).collect();
        for r in [&a, &b] {
            assert!(r.0 == bits(&want), "the sum of {n}");
            assert!(r.1 == bits(&want), "the shares of {n} cut at {cut}");
        }
    }
}

/// Two pairs in one (`--tp 2 --gpus 4`): each counts its own sums, and either's failure stops both.
#[test]
fn a_later_pair_sums_and_fails_with_the_first() {
    let cpu = Backend::cpu().unwrap().buffer_type();
    let one = || PairSum::new([cpu, cpu], cpu, 4096).unwrap();
    let sum = one().with_later(vec![one()]);
    assert_eq!((sum.pairs(), one().pairs()), (2, 1));
    let x0 = noise((E * 3) as usize, 5);
    std::thread::scope(|s| {
        // The ranks run the pairs one after the other, as a decode step does.
        for me in 0..2 {
            let (sum, x0) = (&sum, &x0);
            s.spawn(move || {
                assert_eq!(rank(sum.pair(0), me, 3, x0, 1)[0], expected(x0));
                assert_eq!(rank(sum.pair(1), me, 3, x0, 2)[1], expected(x0));
            });
        }
    });
    for me in 0..2 {
        assert_eq!(sum.pair(0).all_reduces(me), LAYERS as u64);
        assert_eq!(sum.pair(1).all_reduces(me), 2 * LAYERS as u64);
    }
    assert!(sum.error().is_none());
    sum.pair(1).abort("the second pair");
    assert!(sum.failed() && sum.error().unwrap().contains("the second pair"));
    let sum = one().with_later(vec![one()]);
    sum.abort("rank 0");
    assert!(sum.pair(1).error().unwrap().contains("rank 0"));
}

/// Ranks that wait for each other's sums on two pairs, each at the other one, are told from slow ones,
/// with the place each waits at.
#[test]
fn stuck_ranks_say_where_they_wait() {
    let cpu = Backend::cpu().unwrap().buffer_type();
    let one = || PairSum::new([cpu, cpu], cpu, 4096).unwrap();
    let sum = std::sync::Arc::new(one().with_later(vec![one()]));
    let x0 = noise((E * 3) as usize, 5);
    let ranks: Vec<_> = (0..2)
        .map(|me| {
            let (sum, x0) = (sum.clone(), x0.clone());
            std::thread::spawn(move || {
                let _at = watch::At::new(sum.clone(), me, "step");
                rank(sum.pair(me), me, 3, &x0, 1);
            })
        })
        .collect();
    let limit = std::time::Duration::from_millis;
    let e = watch::limited(Some(&*sum), || false, limit(1500), limit(60_000)).unwrap_err();
    assert!(e.starts_with("STUCK"), "{e}");
    for want in [
        "rank 0: in run 1, a step; stage 0: WAITS in sum 1 for message 1; stage 1: 0 sums",
        "rank 1: in run 1, a step; stage 0: 0 sums begun, waits for none; stage 1: WAITS in sum 1",
    ] {
        assert!(e.contains(want), "{want}: {e}");
    }
    // Given up: both ranks come back.
    ranks.into_iter().for_each(|r| r.join().unwrap());
    let e = watch::limited(None, || false, limit(10), limit(50)).unwrap_err();
    assert!(e.starts_with("SLOW"), "{e}");
}
