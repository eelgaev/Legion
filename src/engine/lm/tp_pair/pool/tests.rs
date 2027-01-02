use super::*;
use crate::engine::lm::{auto_kv_want, kv_fit, kv_floor, vram};
use crate::model::core::KV_BLOCK;

fn device(device: usize) -> Size {
    Size { device, host: 0 }
}

/// What both ranks make of the sizes they would take alone, asked in either order.
fn both(sizes: [Size; 2]) -> [(Size, Agreed); 2] {
    let answers = [0, 1].map(|first: usize| {
        let p = PoolSize::default();
        std::thread::scope(|s| {
            let early = s.spawn(|| p.agree(first, sizes[first]));
            let late = p.agree(1 - first, sizes[1 - first]);
            let early = early.join().unwrap();
            if first == 0 {
                [early, late]
            } else {
                [late, early]
            }
        })
    });
    assert_eq!(answers[0], answers[1], "who came first must not matter");
    answers[0]
}

/// A rank's pool alone, as a load over an expert cache sizes it: `free` bytes beside the states and
/// the reserve, `block` bytes a block, a context of `ctx` tokens with `spec_k` drafts past its end.
fn alone(free: usize, block: usize, ctx: usize, spec_k: usize) -> Size {
    let (fit, _) = vram::kv_fit(free, block, vram::CacheShare::Half);
    let want = auto_kv_want(16, kv_fit::context_blocks(ctx, spec_k), true, false);
    let types = Default::default();
    let floor = ctx.div_ceil(KV_BLOCK);
    device(kv_floor(want.min(fit), floor, false, false, false, types).unwrap())
}

/// NemoChonk with DFlash on two V100s (#1475): the drafter leaves the first GPU 3.5 GiB, the second
/// has 7.5, a token takes 12 KiB. At 262,144 tokens only the second holds the drafts' block too.
#[test]
fn a_drafter_on_one_gpu_leaves_both_the_same_pool() {
    let gib = |g: f64| (g * (1u64 << 30) as f64) as usize;
    let block = 12_288 * KV_BLOCK;
    let sizes = [3.52, 7.5].map(|g| alone(gib(g), block, 262_144, 3));
    assert_eq!(sizes, [device(4096), device(4097)]);
    for (size, agreed) in both(sizes) {
        assert_eq!(size, device(4096));
        assert!(!agreed.one_tier);
    }
    // A context both GPUs hold: the drafts' block stays.
    let sizes = [3.52, 7.5].map(|g| alone(gib(g), block, 65_536, 3));
    assert_eq!(both(sizes).map(|a| a.0), [device(1025); 2]);
    // Nearly equal GPUs (MTP, no drafter) can stand on two sides of the same edge.
    let edge = 2 * 4097 * block;
    let sizes = [edge - (1 << 20), edge].map(|free| alone(free, block, 262_144, 2));
    assert_eq!(sizes, [device(4096), device(4097)]);
    assert_eq!(both(sizes).map(|a| a.0), [device(4096); 2]);
}

/// One GPU holds its context in host memory in part: the other gets as many blocks in all, and both
/// know that no tail is lent.
#[test]
fn a_host_tier_on_one_gpu_counts() {
    let tiered = Size {
        device: 3000,
        host: 1096,
    };
    let got = both([tiered, device(4097)]);
    assert_eq!(got.map(|a| a.0), [tiered, device(4096)]);
    assert!(got.iter().all(|(_, a)| a.one_tier && a.total == 4096));
    // The smaller pool cuts the tier, not the device's blocks.
    let got = both([tiered, device(3500)]);
    let cut = Size {
        device: 3000,
        host: 500,
    };
    assert_eq!(got.map(|a| a.0), [cut, device(3500)]);
}

/// With a tier on both GPUs its blocks start at the same one: rank 0 names them, and on a roomier
/// rank 1 its first ones were the lent tail, with no memory behind them (a crash).
#[test]
fn two_host_tiers_start_at_the_same_block() {
    let [a, b] = [(1110, 32_776), (1113, 32_776)].map(|(device, host)| Size { device, host });
    for sizes in [[a, b], [b, a]] {
        let got = both(sizes);
        assert_eq!(got.map(|g| g.0), [a; 2]);
        assert!(got.iter().all(|(_, g)| !g.one_tier));
    }
}

/// A rank whose load failed, with an error or a panic, leaves nobody waiting.
#[test]
fn a_rank_that_is_gone_is_not_waited_for() {
    for panics in [false, true] {
        let p = PoolSize::default();
        let other = p.loading(1);
        let rank1 = std::thread::spawn(move || {
            let _other = other;
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(!panics, "rank 1's load panics");
        });
        assert_eq!(p.agree(0, device(7)).0, device(7));
        assert_eq!(rank1.join().is_err(), panics);
    }
}

/// A rank that loads again keeps the size the other one has made by then.
#[test]
fn a_second_try_keeps_the_agreed_size() {
    let p = PoolSize::default();
    std::thread::scope(|s| {
        let rank1 = s.spawn(|| p.agree(1, device(9)));
        assert_eq!(p.agree(0, device(5)).0, device(5));
        assert_eq!(rank1.join().unwrap().0, device(5));
    });
    drop(p.loading(1));
    assert_eq!(p.agree(0, device(8)).0, device(5));
}
